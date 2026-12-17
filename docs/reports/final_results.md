# Final results — due Mon Dec 21, 2026

Team: Group G8_A (Chang Tsung-Yu 1121420, Chan Yi-Hsuan 1133343, Cheng Chia-En 1131420) · Topic: D7 Spiking NN with an open-source compiler · Clock: 100 MHz · Input size: 28×28 MNIST (784 int8)

Network 784-128-10 IF SNN, int8 weights (PTQ), bitstream sha256 65fc2322…d8da7f9.
Power/energy: **Vivado post-route vectorless estimate × measured latency** (no USB power meter; PYNQ-Z2 has no rail monitors).
The reference paper used the same method (0.381 W × 0.52 ms = 0.198 mJ).

| Metric | A9 software (T=25) | Your PL design (T=25) | Your PL design (T=100) | Reference paper (T=100) |
|---|---|---|---|---|
| Accuracy (%) | 95.8 (1k) / 95.72 (10k golden) | 95.8 (1k), 100% = golden | 95.5 (1k) / 96.04 (10k golden) | not reported |
| Latency per inference (ms) | 48.0 (event-driven numpy) | 0.115 PL / 0.845 e2e | 0.458 PL / 1.40 e2e | 0.52 (simulated) |
| Throughput (inferences/s) | 20.8 | 8,704 PL / 1,184 e2e | 2,185 PL / 714 e2e | 1,923 |
| LUT / DSP / BRAM (%) | — | 12.2 / 0 / 28.6 | 12.2 / 0 / 28.6 | 30.6 / — / 81.0 (SNN only, XC7A35T) |
| Board power (W) | 1.526 (PS7, est.) | 0.230 (PL, est.) | 0.230 (PL, est.) | 0.381 (est.) |
| Energy per inference (mJ) | 73.2 (est.) | 0.026 (est.) | 0.105 (est.) | 0.198 (est.) |

Sources: results/board/board_eval.json (T=25 1k run), results/board/sweep.json + results/sweep/summary.md (sweep, T=100),
results/utilization/*.rpt, results/power/power_vivado.rpt, docs/references/2507.07284v2.pdf Fig. 3.

Also shown at the demo: accuracy-vs-cost plot `report/figures/acc_vs_latency.png` (15 points, one bitstream);
QNN baseline `qnn_d3/results/` (software-only Brevitas QAT, no FINN build); sparsity estimate `results/sweep/activity.json`.
