# pynq-SNN-D7 — D7 Spiking NN with an open-source compiler (PYNQ-Z2)

CS379 Group_G8_A Final Project

CS379 / IN303 Tier D。用 snnTorch 訓練 SNN → 開源 tile compiler（依 Fan & Levy 2025 的格式）→
自寫 RTL 加速器部署在 PYNQ-Z2 PL → Week 3 與 D3 同尺寸 QNN (FINN) 比較 accuracy / energy。
設計細節見 [docs/architecture.md](docs/architecture.md)。

## 資料夾

```
Spiking_NN/
├── Makefile                 所有步驟的入口（在 WSL 執行）
├── docs/
│   ├── architecture.md      設計架構、資料格式、pipeline、位址表
│   ├── project_card.md      Tier D project card
│   ├── references/          論文與課程 PDF
│   └── reports/             week1/2/3 報告草稿
├── sw/
│   ├── snn/                 Python package（PC 與板子共用）
│   │   ├── model.py         snnTorch 訓練模型（IF、ATan surrogate、1-step delay）
│   │   ├── compiler.py      int8 量化 + 16×16 tiling + 匯出 hex/npz（MLP 與 any-to-any）
│   │   └── golden.py        與 RTL bit-exact 的整數模型（= 模擬精度、A9 baseline）
│   ├── scripts/             train / compile_model / eval_golden / make_test_vectors
│   ├── board/               snn_driver.py (PYNQ MMIO)、run_board_eval.py
│   └── notebooks/           snn_pynq_demo.ipynb（板上 demo）
├── hw/
│   ├── rtl/                 snn_synapse_array / snn_neuron_array / snn_core / snn_axi (.v)
│   ├── tb/                  tb_snn_axi.v（經 AXI-Lite 載入、跟 golden 比對）
│   ├── vivado/              create_project.tcl、bd/system_bd.tcl、constraints/
│   └── overlays/            snn.bit / snn.hwh（make hw 產生）
├── models/                  訓練好的 .pt
├── build/                   compiled/（tile.hex, weight.hex, snn_net.npz, mnist_test_int8.npz）、sim_*/
├── results/                 golden/ sim/ board/ utilization/ power/ plots/
├── qnn_d3/                  Week 3：同尺寸 784-128-10 QNN (Brevitas + FINN) 對照組
├── third_party/             git clone 原始 snn-fpga（參考用，不 commit）
├── scripts/                 deploy.sh、sim_many.sh
└── report/                  IEEE 6–8 頁報告、figures/
```

## 0. 一次性環境設定（WSL）

```bash
cd ~/eda/Spiking_NN
make venv                                   # 已建好 .venv（torch CPU + snntorch）可略過
git init && git add -A && git commit -m "chore: D7 skeleton"   # 建議
git clone https://github.com/im-afan/snn-fpga third_party/snn-fpga   # 參考原始碼
```
Vivado 2022.2 在 Windows `C:\Xilinx`，Makefile 透過 `cmd.exe` 呼叫（同 pynq-mem-interference 專案）。

## 1. 訓練 → 編譯 → 模擬（PC 端，約 2 分鐘）

```bash
make train EPOCHS=3 STEPS=25     # float SNN，存 models/snn_784_128_10.pt
make compile                     # int8 (scale 64, threshold 64) → build/compiled/
make golden                      # 整數 bit-exact 模型在 10k test 上的 accuracy → results/golden/
make sim IDX=0                   # RTL (iverilog) 跑第 0 張測試圖，PASS = 與 golden 完全一致
make sim-random sim-parity       # 隨機網路 / any-to-any 遞迴網路回歸測試
bash scripts/sim_many.sh 1 2 3 4 5
```
已驗證（1 epoch 模型）：float 93.35%，整數 golden 93.35%，RTL 6 張圖全部 PASS，
CYCLES = 11489 = 0.115 ms @100 MHz（T=25，449 tiles，rev 2 pipeline），與 cycle model 完全相同。

## 2. Bitstream（Windows Vivado，約 20–40 分鐘，早點開始）

```bash
make hw          # → hw/overlays/snn.bit, snn.hwh, snn.bit.sha256
                 #   results/utilization/util_total.rpt, util_hier.rpt, timing_summary.rpt
                 #   results/power/power_vivado.rpt
```
檢查：timing 沒過（WNS < 0）時 Tcl 會直接報錯、不複製 overlay；util_hier 裡 snn_axi_0 的 LUT / BRAM / DSP 填進 Week 2 報告。
不 fit 或 timing 不過：先看第 6 節。

## 3. 上板

```bash
make check-board                 # ssh xilinx@192.168.2.99
make deploy                      # overlay + sw + build/compiled → /home/xilinx/snn
make board-eval                  # 1000 張：board acc、sim acc、agreement、PL/e2e latency、A9 latency
```
或在 Jupyter (http://192.168.2.99:9090) 開 `snn/sw/notebooks/snn_pynq_demo.ipynb`。
**Week 2 的合格條件：`hw_sim_agreement` = 100%**（硬體與 golden 是 bit-exact，不是「差不多」）。
若 <100%：先 `run_board_eval.py --slow`（逐 word MMIO 寫入）排除 bulk copy 問題。

## 4. 量測方法

* PL latency：讀 `CYCLES` 暫存器（PL 端計數，主要數據），/100 MHz。
* End-to-end：Python `perf_counter`（含寫 input 與 polling，只當參考）。
* A9 baseline：同一份 `golden.py` 在 A9 上跑 batch=1（numpy）。
* Power（Week 3）：USB 電表量板子總功耗（idle vs 連續推論），E/img = ΔP × latency；
  另附 Vivado `report_power` 當估計值。

## 5. Week 3 sweep（不需重建 bitstream）

```bash
make compile SCALE=127 WBITS=8 && make golden    # 精度 vs 量化 scale
make compile WBITS=4 && make golden              # 4-bit 權重
make train STEPS=100 && make compile             # 重現論文 T=100（理論 0.458 ms vs 論文 0.52 ms）
.venv/bin/python sw/scripts/compile_model.py --skip-zero-tiles   # 略過全 0 tile → 少 cycle
```
板上改 `NUM_STEPS`/`THRESH` 即可，同一個 bitstream。

## 6. 常見問題

* **Timing 不過 100 MHz**：rev 2 已把 crossbar 改成 2 級平衡樹、neuron 拆 2 級。若仍不過，看 timing_summary
  最差路徑在哪一級再加暫存器（cycle model 的 drain 要跟著 +1），或 FCLK0 降到 75 MHz。
* **BRAM 太多**：MAX_TILES 512→256（`TA=8`），784-128-10 需要 449 tiles，所以要配合 `--skip-zero-tiles`
  或縮小網路。先調參數，最後才縮模型。
* **Vivado 讀不到 UNC 路徑**：create_project.tcl 已把 RTL 複製到 `%TEMP%\snn_hw`。
* **numpy bulk 寫入出錯**：`fast=False`。
