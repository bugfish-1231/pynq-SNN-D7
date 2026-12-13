"""Week 2: accuracy of the bit-exact integer model ("simulation accuracy").

Also used as the A9 software baseline when run on the PYNQ board (numpy only):
    python3 sw/scripts/eval_golden.py --n 1000 --batch 1      # per-image latency on the A9

Usage:
    .venv/bin/python sw/scripts/eval_golden.py --n 10000
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snn import golden  # noqa: E402
from snn.compiler import CompiledNet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="build/compiled")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--steps", type=int, default=None, help="default: value used in training")
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--out", default="results/golden/golden_eval.json")
    args = ap.parse_args()

    net = CompiledNet.load(args.net)
    steps = args.steps or net.meta.get("num_steps", 25)
    d = np.load(Path(args.net) / "mnist_test_int8.npz")
    x, y = d["x"][: args.n], d["y"][: args.n]
    W = net.dense_weight()

    preds = []
    t0 = time.perf_counter()
    for i in range(0, len(x), args.batch):
        preds.append(golden.predict(net, x[i:i + args.batch], steps, W))
    dt = time.perf_counter() - t0
    preds = np.concatenate(preds)
    acc = 100.0 * (preds == y).mean()
    cyc = golden.expected_cycles(net, steps)
    res = dict(n=int(len(x)), steps=int(steps), golden_acc=acc, float_acc=net.meta.get("float_acc"),
               sw_ms_per_img=1000 * dt / len(x), batch=args.batch, num_tiles=net.num_tiles,
               model_hw_cycles=cyc, model_hw_ms_at_100MHz=cyc / 1e5)
    print(json.dumps(res, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    np.save(Path(args.out).with_suffix(".preds.npy"), preds)


if __name__ == "__main__":
    main()
