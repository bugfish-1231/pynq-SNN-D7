# Week 2 progress report — due Mon Dec 14, 2026

Team: [ ] · Topic: D7 Spiking NN with an open-source compiler · Status: [On track / At risk / Behind]

## Done this week
- Full design status: snnTorch 784-128-10 IF SNN → int8 tile compiler (16×16 tiles, 449 tiles) →
  RTL accelerator (synaptic crossbar + 16 IF neurons, 1 tile/clock) behind AXI4-Lite on the Zynq PS.
  RTL is bit-exact with the integer golden model (iverilog: random net, recurrent any-to-any net, 6 MNIST images).
- Bitstream built: yes (rev 2). 100 MHz, post-route WNS = +0.213 ns. sha256 65fc2322…d8da7f9.
  rev 1 missed timing (WNS -14.3 ns: crossbar synthesized as a 16-adder serial chain) -> rev 2 uses a 2-stage balanced adder tree and a 2-stage neuron update (+2 cycles/timestep).
- Demo on the board (results/board/board_eval.json, 2026-12-13): run_board_eval.py on 1000 MNIST test images; board predictions identical to the bit-exact simulation for 1000/1000 images.

## Numbers so far
| Metric | Value |
|---|---|
| Float accuracy (snnTorch, T=25, 3 epochs) | 95.77% (10k test) |
| Simulation accuracy (int8 golden) | 95.72% (10k test) |
| On-board accuracy | 95.8% (sim: 95.8%, first 1k images), agreement 100% |
| Latency per inference (PL, CYCLES reg) | 0.115 ms = 11,489 cycles @100 MHz (model: 64 + T·(449+8)) |
| End-to-end latency (Python) | 0.845 ms (≈1,184 img/s) |
| A9 software (numpy, batch 1, event-driven) | 48.0 ms (dense-matrix version: 340.5 ms) |
| Speed-up vs A9 | PL: 418× · end-to-end: 57× |
| LUT / DSP / BRAM used (SNN IP) | 6,099 (11.5%) / 0 (0%) / 40 tiles (28.6%) — paper: 6,358 LUT / 40.5 BRAM |

## Plan for Week 3
- Sweep: weight bit-width 8/6/4 and timesteps 25/50/100 (same bitstream; THRESH/NUM_STEPS registers) → accuracy-vs-latency plot.
- Reproduce paper Fig. 3 point (784-128-10, T=100, 0.52 ms) and measure board power → energy/inference.
- D3 comparison: equal-size 784-128-10 QNN with Brevitas + FINN (qnn_d3/).
- Report sections: [who writes what].

## Problems and help needed
[What blocked you, what you tried, what you need]
