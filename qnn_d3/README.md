# Week 3 — equal-size QNN baseline (topic D3 toolflow)

D7 要求：把 SNN 跟「同尺寸」的 QNN 比 accuracy 與 energy。

* 網路：784-128-10 全連接（與 SNN 同），Brevitas QuantLinear + QuantReLU，權重/激活 [W]/[A] bit
  （建議 W4A4 或 W8A8 兩組）。
* 流程：Brevitas QAT → export QONNX → FINN (Docker) streamline / fold / build → PYNQ-Z2 overlay。
  FINN 的 `tfc` (TFC-w1a1, 784-64-64-64-10) end-to-end 範例可當起點，把層數改成 784-128-10。
* 量測：與 SNN 用同一套方法（1000 張 MNIST、PL latency、USB 電表 ΔP、E/img）。
* 檔案規劃：
  - `train_qnn.py`      Brevitas 訓練
  - `build_finn.py`     FINN dataflow build 設定（folding）
  - `overlay/`          FINN 產出的 bit/hwh
  - `results/`          qnn_eval.json
* 比較表（報告用）：accuracy、latency、throughput、LUT/DSP/BRAM、power、energy/img —— SNN vs QNN vs A9。

## Week 3 實際做法（software-only，2026-12-17）

這台機器沒有 Docker 和 Linux Vivado/Vitis HLS，所以**沒有做 FINN build**，只比 accuracy；
`build_finn.py` 與 `overlay/` 沒有產出。

```bash
.venv/bin/python -m pip install brevitas
.venv/bin/python qnn_d3/train_qnn.py                                                  # 3 epochs（與 SNN 相同）
.venv/bin/python qnn_d3/train_qnn.py --epochs 10 --out qnn_d3/results/qnn_eval_10ep.json
```

| 784-128-10, 10k test | 3 epochs | 10 epochs |
|---|---|---|
| MLP float | 94.92 | 97.40 |
| QNN W8A8 (QAT) | 94.96 | 97.36 |
| QNN W4A4 (QAT) | 94.64 | 97.24 |
| QNN W2A2 (QAT) | 92.18 | 95.83 |
| SNN T=25 W8 (PTQ) | 95.72 | — |

同樣 3 epochs 時 SNN 與 QNN 相當；MLP 在 3 epochs 只是還沒收斂，不能說 SNN 比較好。
低位元差距（QNN W2A2 95.8% vs SNN W2 PTQ 9.9–75.9%）主要是 QAT vs PTQ 的差別。
