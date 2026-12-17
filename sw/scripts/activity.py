"""Week 3: spike activity and the latency a tile-skipping scheduler could save (model only).

For each timestep, a non-null tile whose input block had no spike at t-1 contributes nothing.
A scheduler that skips it would need: 49 null (input) tiles + active tiles + 1 placeholder
per output block with no active tile (to update/reset its neurons) + 8 drain cycles.
This is an analytical estimate on the bit-exact golden model, NOT measured hardware.

Usage: .venv/bin/python sw/scripts/activity.py --net build/compiled_w8 --n 1000
Writes results/sweep/activity.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snn.compiler import CompiledNet  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=str(ROOT / "build/compiled_w8"))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--steps", default="25,50,100")
    args = ap.parse_args()

    net = CompiledNet.load(args.net)
    d = np.load(Path(args.net) / "mnist_test_int8.npz")
    x = d["x"][: args.n]
    tiles = np.asarray(net.tiles, dtype=np.int64)
    in_blk, out_blk = tiles & 0xFFF, (tiles >> 12) & 0xFFF
    null = in_blk == 0xFFF
    nn_in, nn_out = in_blk[~null], out_blk[~null]
    out_blocks = np.unique(nn_out)
    W = net.dense_weight().T.astype(np.float32)
    sizes = net.meta["sizes"]
    bounds = np.cumsum([0] + sizes)            # neuron index ranges per layer (inputs first)
    res = dict(n=int(len(x)), num_tiles=net.num_tiles, null_tiles=int(null.sum()), points=[])

    for T in [int(s) for s in args.steps.split(",")]:
        ext = np.zeros((len(x), net.n_neurons), dtype=np.int64)
        ext[:, net.input_neurons] = x
        mem = np.zeros_like(ext)
        spk = np.zeros((len(x), net.n_neurons), dtype=np.float32)
        rate = np.zeros(len(sizes))
        cyc = np.full(len(x), 64.0)
        active_frac = []
        for _ in range(T):
            blk_active = spk.reshape(len(x), -1, 16).any(axis=2)            # (B, n_blocks) at t-1
            act = blk_active[:, nn_in]                                        # (B, non-null tiles)
            n_act = act.sum(axis=1)
            # output blocks with no active tile still need one placeholder entry
            has = np.zeros((len(x), len(out_blocks)), dtype=bool)
            for k, ob in enumerate(out_blocks):
                has[:, k] = act[:, nn_out == ob].any(axis=1)
            cyc += null.sum() + n_act + (~has).sum(axis=1) + 8
            active_frac.append(n_act / len(nn_in))
            v = mem + (spk @ W).astype(np.int64) + ext
            fire = v > net.thresh
            mem = np.where(fire, 0, v)
            spk = fire.astype(np.float32)
            for l in range(len(sizes)):
                rate[l] += fire[:, bounds[l]:bounds[l + 1]].mean()
        dense = 64 + T * (net.num_tiles + 8)
        pt = dict(steps=T, spike_rate_per_layer=[round(float(r / T), 4) for r in rate],
                  active_tile_frac=round(float(np.mean(active_frac)), 4),
                  dense_cycles=dense, skip_cycles_mean=round(float(cyc.mean())),
                  skip_speedup=round(dense / float(cyc.mean()), 2))
        print(json.dumps(pt), flush=True)
        res["points"].append(pt)
    (ROOT / "results/sweep/activity.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
