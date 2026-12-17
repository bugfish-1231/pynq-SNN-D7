"""Week 3: WBITS x NUM_STEPS sweep on the board (same bitstream, no rebuild).

Only the weight memory (re-compiled net) and the NUM_STEPS register change between points.
Run on the PYNQ-Z2 as root:
    sudo -i python3 /home/xilinx/snn/sw/board/run_sweep.py --n 1000
Writes results/board/sweep.json and results/board/sweep_preds_w<b>_t<T>.npy
(host side compares the preds with the golden model: sw/scripts/sweep_report.py).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bit", default=str(ROOT / "hw/overlays/snn.bit"))
    ap.add_argument("--wbits", default="8,6,4,3,2")
    ap.add_argument("--steps", default="25,50,100")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--a9-n", type=int, default=100, help="images for the A9 software timing (wbits=8 only)")
    ap.add_argument("--out", default=str(ROOT / "results/board"))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    acc = SNNAccel(args.bit)
    sha = subprocess.run(["sha256sum", args.bit], capture_output=True, text=True).stdout.split()[0]
    points = []
    for b in [int(v) for v in args.wbits.split(",")]:
        net = CompiledNet.load(ROOT / f"build/compiled_w{b}")
        d = np.load(ROOT / f"build/compiled_w{b}/mnist_test_int8.npz")
        x, y = d["x"][: args.n], d["y"][: args.n]
        for t in [int(v) for v in args.steps.split(",")]:
            acc.load_network(net, t)
            pred, cyc, e2e = [], [], []
            for i in range(len(x)):
                t0 = time.perf_counter()
                p, _, c = acc.predict(x[i])
                e2e.append(time.perf_counter() - t0)
                pred.append(p); cyc.append(c)
            pred = np.array(pred)
            np.save(out / f"sweep_preds_w{b}_t{t}.npy", pred)
            pt = dict(wbits=b, steps=t, n=int(len(x)), board_acc=100 * float((pred == y).mean()),
                      pl_cycles=int(np.median(cyc)), pl_latency_ms=float(np.median(cyc)) / F_CLK_HZ * 1e3,
                      e2e_latency_ms=1000 * float(np.median(e2e)))
            if b == 8 and args.a9_n > 0:      # A9 event-driven software baseline at this T
                W = net.dense_weight()
                t0 = time.perf_counter()
                for i in range(args.a9_n):
                    golden.run_event(net, net.make_ext(x[i]), t, W)
                pt["a9_sw_latency_ms"] = 1000 * (time.perf_counter() - t0) / args.a9_n
                pt["speedup_pl_vs_a9"] = pt["a9_sw_latency_ms"] / pt["pl_latency_ms"]
                pt["speedup_e2e_vs_a9"] = pt["a9_sw_latency_ms"] / pt["e2e_latency_ms"]
            print(json.dumps(pt), flush=True)
            points.append(pt)

    res = dict(timestamp=datetime.now(timezone.utc).isoformat(), bit_sha256=sha,
               kernel=os.uname().release, points=points)
    (out / "sweep.json").write_text(json.dumps(res, indent=2))
    print(f"wrote {out / 'sweep.json'}")


if __name__ == "__main__":
    main()
