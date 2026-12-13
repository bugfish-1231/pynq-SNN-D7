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
