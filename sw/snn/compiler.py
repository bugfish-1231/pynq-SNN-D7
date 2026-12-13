"""SNN -> tile compiler for hw/rtl/snn_core.v (numpy only, runs on PC and on the PYNQ A9).

Follows the tiling scheme of Fan & Levy (arXiv 2507.07284, Sec. 3.1, Fig. 1b):
the network is cut into 16x16 tiles, tiles are sorted by the post-synaptic
(output) block, weights are int8.

Two front ends:
  * compile_mlp(weights)      fully connected layers, e.g. 784-128-10
  * compile_graph(n, edges)   any-to-any SNN given as (src, dst, w) edges

Tile entry bit layout (must match snn_core.v):
  [11:0] in_blk (0xFFF = null tile)  [23:12] out_blk  [24] last  [25] is_out
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

N = 16                  # neurons per tile side
MAX_TILES = 512
MAX_BLOCKS = 64         # 1024 neurons
NULL_BLK = 0xFFF
THRESH = 64             # hardware threshold (float threshold 1.0 * QUANT_SCALE)
QUANT_SCALE = 64        # w_int = round(w_float * 64), x_int = round(x_float * 64)


@dataclass
class CompiledNet:
    tiles: np.ndarray            # (T,) uint32 tile entries
    weights: np.ndarray          # (T, 16, 16) int8, [j=post, k=pre]
    n_neurons: int               # padded to a multiple of 16
    input_neurons: np.ndarray    # neuron ids that receive the external input
    output_neurons: np.ndarray   # neuron ids of the output layer (<= 16, one block)
    meta: dict = field(default_factory=dict)

    @property
    def thresh(self) -> int:
        return int(self.meta.get("thresh", THRESH))

    # ---------------- views for the hardware ----------------
    @property
    def num_tiles(self) -> int:
        return int(len(self.tiles))

    def weight_words(self) -> np.ndarray:
        """(T*64,) uint32: tile i occupies words i*64 .. i*64+63, little-endian bytes."""
        return self.weights.reshape(-1).view(np.uint8).view("<u4").copy()

    def ext_words(self, ext: np.ndarray) -> np.ndarray:
        """int8 external input per neuron (len <= 1024) -> (256,) uint32 words."""
        buf = np.zeros(MAX_BLOCKS * N, dtype=np.int8)
        buf[: len(ext)] = ext
        return buf.view(np.uint8).view("<u4").copy()

    def make_ext(self, x_int: np.ndarray) -> np.ndarray:
        """Place a quantized input vector on the input neurons."""
        ext = np.zeros(self.n_neurons, dtype=np.int8)
        ext[self.input_neurons] = x_int.astype(np.int8)
        return ext

    def dense_weight(self) -> np.ndarray:
        """Rebuild the full (post, pre) int matrix from the tiles (used by golden.py)."""
        W = np.zeros((self.n_neurons, self.n_neurons), dtype=np.int32)
        for e, w in zip(self.tiles, self.weights):
            i_blk, o_blk = int(e & 0xFFF), int((e >> 12) & 0xFFF)
            if i_blk == NULL_BLK:
                continue
            W[o_blk * N:(o_blk + 1) * N, i_blk * N:(i_blk + 1) * N] += w
        return W

    # ---------------- file export ----------------
    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "snn_net.npz", tiles=self.tiles, weights=self.weights,
                 n_neurons=self.n_neurons, input_neurons=self.input_neurons,
                 output_neurons=self.output_neurons)
        _write_hex(out / "tile.hex", self.tiles)
        _write_hex(out / "weight.hex", self.weight_words())
        meta = dict(self.meta, num_tiles=self.num_tiles, n_neurons=self.n_neurons,
                    n_inputs=int(len(self.input_neurons)),
                    n_outputs=int(len(self.output_neurons)),
                    output_block=int(self.output_neurons[0] // N) if len(self.output_neurons) else -1)
        (out / "meta.json").write_text(json.dumps(meta, indent=2))

    @staticmethod
    def load(out_dir: str | Path) -> "CompiledNet":
        d = np.load(Path(out_dir) / "snn_net.npz")
        meta_p = Path(out_dir) / "meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        return CompiledNet(d["tiles"], d["weights"], int(d["n_neurons"]),
                           d["input_neurons"], d["output_neurons"], meta)


def _write_hex(path: Path, words: np.ndarray) -> None:
    path.write_text("".join(f"{int(w) & 0xFFFFFFFF:08x}\n" for w in words))


def _entry(in_blk: int, out_blk: int, last: bool, is_out: bool) -> int:
    return (in_blk & 0xFFF) | ((out_blk & 0xFFF) << 12) | (int(last) << 24) | (int(is_out) << 25)


def quantize_weight(w_float: np.ndarray, scale: int = QUANT_SCALE, bits: int = 8) -> np.ndarray:
    """w_int = clip(round(w * scale), b-bit signed range). Threshold becomes 1.0 * scale."""
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return np.clip(np.round(w_float * scale), lo, hi).astype(np.int8)


def quantize_input(x_float: np.ndarray, scale: int = QUANT_SCALE) -> np.ndarray:
    return np.clip(np.round(x_float * scale), -128, 127).astype(np.int8)


def compile_mlp(weights: list[np.ndarray], skip_zero_tiles: bool = False) -> CompiledNet:
    """weights[l] is an int8 matrix of shape (n_{l+1}, n_l) (PyTorch Linear layout).

    Layer 0 neurons are IF input neurons driven by direct current injection;
    each layer starts on a 16-neuron block boundary.
    """
    sizes = [weights[0].shape[1]] + [w.shape[0] for w in weights]
    blocks = [-(-s // N) for s in sizes]
    base = np.cumsum([0] + blocks)                 # first block of each layer
    n_blocks = int(base[-1])
    if n_blocks > MAX_BLOCKS:
        raise ValueError(f"network needs {n_blocks} blocks > {MAX_BLOCKS}")
    if sizes[-1] > N:
        raise ValueError("output layer must fit in one block (<= 16 neurons)")

    tiles, wts = [], []
    zero = np.zeros((N, N), dtype=np.int8)
    # input layer: one null tile per block so the neurons integrate their input
    for b in range(blocks[0]):
        tiles.append(_entry(NULL_BLK, int(base[0] + b), True, False)); wts.append(zero)
    for l, W in enumerate(weights):
        W = np.asarray(W, dtype=np.int8)
        pad = np.zeros((blocks[l + 1] * N, blocks[l] * N), dtype=np.int8)
        pad[: W.shape[0], : W.shape[1]] = W
        is_out = (l == len(weights) - 1)
        for ob in range(blocks[l + 1]):
            row = []
            for ib in range(blocks[l]):
                blk = pad[ob * N:(ob + 1) * N, ib * N:(ib + 1) * N]
                if skip_zero_tiles and not blk.any():
                    continue
                row.append((ib, blk))
            if not row:                              # keep one tile so the block updates
                row = [(None, zero)]
            for t, (ib, blk) in enumerate(row):
                in_blk = NULL_BLK if ib is None else int(base[l] + ib)
                tiles.append(_entry(in_blk, int(base[l + 1] + ob), t == len(row) - 1, is_out))
                wts.append(blk)
    if len(tiles) > MAX_TILES:
        raise ValueError(f"{len(tiles)} tiles > {MAX_TILES}")

    return CompiledNet(
        tiles=np.array(tiles, dtype=np.uint32),
        weights=np.stack(wts).astype(np.int8),
        n_neurons=n_blocks * N,
        input_neurons=np.arange(sizes[0]),
        output_neurons=int(base[-2]) * N + np.arange(sizes[-1]),
        meta={"type": "mlp", "sizes": sizes, "layer_base_block": base.tolist()},
    )


def compile_graph(n_neurons: int, edges: list[tuple[int, int, int]],
                  input_neurons: list[int], output_neurons: list[int]) -> CompiledNet:
    """Any-to-any SNN (paper Sec. 4.3). edges = (src, dst, int8 weight).

    Recurrent edges are allowed: every synapse has a delay of one timestep.
    output_neurons must lie in one 16-neuron block.
    """
    nb = -(-n_neurons // N)
    W = np.zeros((nb * N, nb * N), dtype=np.int32)
    for s, d, w in edges:
        W[d, s] += w
    W = np.clip(W, -128, 127).astype(np.int8)
    out_blks = {o // N for o in output_neurons}
    if len(out_blks) != 1:
        raise ValueError("output neurons must be in a single block")
    tiles, wts = [], []
    zero = np.zeros((N, N), dtype=np.int8)
    for ob in range(nb):
        row = [(ib, W[ob*N:(ob+1)*N, ib*N:(ib+1)*N]) for ib in range(nb)
               if W[ob*N:(ob+1)*N, ib*N:(ib+1)*N].any()]
        if not row:
            row = [(NULL_BLK, zero)]
        for t, (ib, blk) in enumerate(row):
            tiles.append(_entry(ib, ob, t == len(row) - 1, ob in out_blks)); wts.append(blk)
    return CompiledNet(np.array(tiles, dtype=np.uint32), np.stack(wts).astype(np.int8),
                       nb * N, np.array(input_neurons), np.array(sorted(output_neurons)),
                       meta={"type": "graph"})
