"""Make RTL test vectors (tile.hex, weight.hex, input.hex, expected.txt) for hw/tb/tb_snn_axi.v.

Modes:
  --random      random 784-128-10 int8 network + random input (no training needed)
  --parity      the paper's any-to-any toy problem style recurrent net (Sec. 4.3)
  (default)     the compiled trained network in build/compiled + MNIST test image --idx

Usage:
    python3 sw/scripts/make_test_vectors.py --random --out build/sim
    python3 sw/scripts/make_test_vectors.py --idx 0 --out build/sim
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snn import golden  # noqa: E402
from snn.compiler import CompiledNet, compile_graph, compile_mlp  # noqa: E402


def write_vectors(net: CompiledNet, ext: np.ndarray, steps: int, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    (out / "tile.hex").write_text("".join(f"{int(w):08x}\n" for w in net.tiles))
    (out / "weight.hex").write_text("".join(f"{int(w):08x}\n" for w in net.weight_words()))
    (out / "input.hex").write_text("".join(f"{int(w):08x}\n" for w in net.ext_words(ext)))
    counts = golden.run(net, ext[None, :], steps)[0]
    full = np.zeros(16, dtype=int)
    full[net.output_neurons % 16] = counts
    (out / "expected.txt").write_text(" ".join(str(c) for c in full) + "\n")
    (out / "params.vh").write_text(
        f"localparam NUM_TILES = {net.num_tiles};\nlocalparam NUM_STEPS = {steps};\n"
        f"localparam NUM_WWORDS = {net.num_tiles * 64};\n"
        f"localparam EXP_CYCLES = {golden.expected_cycles(net, steps)};\n"
        f"localparam THRESH = {net.thresh};\n")
    print(f"tiles={net.num_tiles} steps={steps} expected counts={full.tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--net", default="build/compiled")
    ap.add_argument("--idx", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="build/sim")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    if args.random:
        w1 = rng.integers(-20, 24, size=(128, 784)).astype(np.int8)
        w2 = rng.integers(-40, 48, size=(10, 128)).astype(np.int8)
        net = compile_mlp([w1, w2])
        x = rng.integers(0, 65, size=784).astype(np.int8)
        write_vectors(net, net.make_ext(x), args.steps or 25, Path(args.out))
    elif args.parity:
        # small recurrent any-to-any net spread over two blocks (output neuron 16)
        edges = [(0, 1, 70), (1, 2, 70), (2, 3, 70), (3, 2, 70), (2, 16, 40), (0, 16, 40), (3, 1, -100)]
        net = compile_graph(17, edges, input_neurons=[0], output_neurons=[16])
        ext = np.zeros(net.n_neurons, dtype=np.int8); ext[0] = 33   # input neuron fires every 2nd step
        write_vectors(net, ext, args.steps or 16, Path(args.out))
    else:
        net = CompiledNet.load(args.net)
        d = np.load(Path(args.net) / "mnist_test_int8.npz")
        write_vectors(net, net.make_ext(d["x"][args.idx]),
                      args.steps or net.meta.get("num_steps", 25), Path(args.out))
        print("label =", int(d["y"][args.idx]))


if __name__ == "__main__":
    main()
