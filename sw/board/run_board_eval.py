"""Week 2 check-in: on-board accuracy vs simulation (golden) + latency.

Run on the PYNQ-Z2 (as root, PYNQ needs it):
    sudo -i python3 /home/xilinx/snn/sw/board/run_board_eval.py --n 1000
Writes results/board/board_eval.json and results/board/board_preds.npy
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sw"))
from board.snn_driver import F_CLK_HZ, SNNAccel  # noqa: E402
from snn import golden  # noqa: E402
from snn.compiler import CompiledNet  # noqa: E402


def sha256(p):
    return subprocess.run(["sha256sum", str(p)], capture_output=True, text=True).stdout.split()[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bit", default=str(ROOT / "hw/overlays/snn.bit"))
    ap.add_argument("--net", default=str(ROOT / "build/compiled"))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--slow", action="store_true", help="per-word MMIO writes instead of bulk copy")
    ap.add_argument("--out", default=str(ROOT / "results/board"))
    args = ap.parse_args()

    net = CompiledNet.load(args.net)
    steps = args.steps or net.meta.get("num_steps", 25)
    d = np.load(Path(args.net) / "mnist_test_int8.npz")
    x, y = d["x"][: args.n], d["y"][: args.n]

    print(f"[1/3] loading overlay {args.bit}", flush=True)
    acc = SNNAccel(args.bit)
    t_load = acc.load_network(net, steps, fast=not args.slow)
    print(f"      weights loaded in {t_load:.2f} s; [2/3] FPGA inference on {len(x)} images", flush=True)

    hw_pred, cyc, e2e = [], [], []
    for i in range(len(x)):
        t0 = time.perf_counter()
        p, _, c = acc.predict(x[i], fast=not args.slow)
        e2e.append(time.perf_counter() - t0)
        hw_pred.append(p); cyc.append(c)
        if (i + 1) % 200 == 0:
            print(f"      {i + 1}/{len(x)}  acc so far {100 * np.mean(np.array(hw_pred) == y[:i + 1]):.2f}%", flush=True)
    hw_pred = np.array(hw_pred)

    # golden model on the A9 = simulation reference + software baseline (batch 1)
    print("[3/3] golden integer model on the A9 (software baseline)", flush=True)
    W = net.dense_weight()
    t0 = time.perf_counter()
    sw_pred = np.array([int(np.argmax(golden.run_event(net, net.make_ext(x[i]), steps, W)))
                        for i in range(len(x))])
    sw_ms = 1000 * (time.perf_counter() - t0) / len(x)
    t0 = time.perf_counter()
    dense_n = min(50, len(x))   # dense-matrix version, for reference only
    for i in range(dense_n):
        golden.predict(net, x[i:i + 1], steps, W)
    sw_dense_ms = 1000 * (time.perf_counter() - t0) / dense_n

    res = dict(
        timestamp=datetime.now(timezone.utc).isoformat(), bit_sha256=sha256(args.bit),
        kernel=os.uname().release, n=int(len(x)), steps=int(steps), num_tiles=net.num_tiles,
        board_acc=100 * float((hw_pred == y).mean()), sim_acc=100 * float((sw_pred == y).mean()),
        hw_sim_agreement=100 * float((hw_pred == sw_pred).mean()),
        pl_cycles=int(np.median(cyc)), pl_latency_ms=float(np.median(cyc)) / F_CLK_HZ * 1e3,
        e2e_latency_ms=1000 * float(np.median(e2e)), throughput_img_s=1.0 / float(np.median(e2e)),
        a9_sw_latency_ms=sw_ms, a9_sw_dense_latency_ms=sw_dense_ms,
        speedup_pl_vs_a9=sw_ms / (float(np.median(cyc)) / F_CLK_HZ * 1e3),
        speedup_e2e_vs_a9=sw_ms / (1000 * float(np.median(e2e))), weight_load_s=t_load,
    )
    print(json.dumps(res, indent=2))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "board_eval.json").write_text(json.dumps(res, indent=2))
    np.save(out / "board_preds.npy", hw_pred)
    if res["hw_sim_agreement"] < 100:
        print("WARNING: board and golden disagree -> rerun with --slow to rule out bulk-copy issues")


if __name__ == "__main__":
    main()
