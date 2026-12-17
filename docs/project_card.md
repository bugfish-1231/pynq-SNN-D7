# Tier D project card

| Field | Answer |
|---|---|
| Team name and members | Group G8_A · Chang Tsung-Yu (1121420) · Chan Yi-Hsuan (1133343) · Cheng Chia-En (1131420) |
| Roles | Hardware (RTL + Vivado): [ ] · Python driver / compiler: [ ] · Evaluation and report: [ ] |
| Topic | D7 — Spiking NN with an open-source compiler |
| Reference paper | A. Fan, S. D. Levy, "A Robust, Open-Source Framework for Spiking Neural Networks on Low-End FPGAs," arXiv:2507.07284, 2025 |
| Result to reproduce | Fig. 3: 784-128-10 SNN, int8, 100 MHz, 0.52 ms/img, 6358 LUT / 40.5 BRAM, 0.198 mJ/img |
| Toolflow | snnTorch (training) + open-source tile compiler (sw/snn/compiler.py, snn-fpga format) + custom RTL accelerator (Vivado 2022.2) |
| Software baseline on the A9 | numpy integer SNN (sw/snn/golden.py), 784-pixel MNIST, batch 1 |
| Success target | on-board accuracy = simulation (100% agreement); ≤ 0.52 ms/img at T=100; ≥ [10]× faster than the A9 |
| Git repository | https://github.com/bugfish-1231/pynq-SNN-D7 |
