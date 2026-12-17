# D7 Final Demo 步驟（Mon Dec 21, 2026）

Group G8_A · Spiking NN on PYNQ-Z2 · 手繪數字 live demo（課程要求的 "streamed data" live demo）

課程規定 demo 要展示：**Live demo · accuracy-vs-cost plot · energy per inference**。

---

## 0. 要帶的東西

| 項目 | 說明 |
|---|---|
| PYNQ-Z2 + 目前的 microSD | PYNQ 3.1.1，程式已部署在 `/home/xilinx/snn` |
| 板子電源 | 平常用的 USB 線 / 變壓器 |
| 網路線 | 筆電直連板子（板子 IP 固定 `192.168.2.99`） |
| 筆電 | WSL + ssh（啟動 server）、瀏覽器（操作 demo） |
| 滑鼠（或平板） | 觸控板很難畫；平板可連同一個網址 |
| 板子 sudo 密碼 | 啟動 server 時要輸入 |

不需要相機、USB 電表或其他量測儀器（能耗用 Vivado 估計值，與論文同方法）。

## 1. 事前（前一天在家做一次）

1. 筆電有線網卡設固定 IP：`192.168.2.1`，遮罩 `255.255.255.0`。
2. 接上板子電源與網路線，等約 1 分鐘開機（綠色 LED 亮 = 開機完成）。
3. 確認連線：
   ```bash
   wsl.exe -d Ubuntu -- bash -lc "cd ~/eda/Spiking_NN && make check-board"
   ```
   印出 `pynq 3.1.1 numpy ...` 即正常。
4. 若程式有改過才需要重新部署：`make deploy`。
5. 跑一次完整 demo（第 2 節），確認瀏覽器畫面正常。

## 2. Demo 當天

### 2.1 啟動 server（約 10 秒）
```bash
wsl.exe -d Ubuntu -- bash -lc "cd ~/eda/Spiking_NN && make demo-start"
```
輸入板子 sudo 密碼。server 在背景載入 bitstream 與網路（log：`/tmp/snn_demo.log`）。

確認 server 已就緒（可選）：
```bash
wsl.exe -d Ubuntu -- bash -lc "cd ~/eda/Spiking_NN && .venv/bin/python scripts/demo_smoke.py"
```
每行都應是 `agree=True`，最後一行為 `/predict empty: {'error': 'empty drawing'}`。

### 2.2 開網頁
瀏覽器開 **http://192.168.2.99:8080**

### 2.3 展示流程（建議 3–4 分鐘）

| 步驟 | 操作 | 講解重點 |
|---|---|---|
| 1 | 在黑色畫布畫一個數字，放開滑鼠自動辨識 | 畫的圖即時送到板子，在 PL 上的 SNN 加速器推論 |
| 2 | 指右側長條圖 | 10 個輸出神經元在 T 個 timestep 內的 spike 數，最多的就是答案 |
| 3 | 指 28×28 小圖 | 跟 MNIST 一樣的前處理：裁切、縮到 20×20、以質心置中 |
| 4 | 指綠色徽章「board = golden model」 | 每次都同時在 ARM 上跑 bit-exact 軟體模型，硬體結果逐 spike 完全一致 |
| 5 | 指四個數字 | PL 0.115 ms vs ARM A9 約 50 ms → PL 快 400× 以上；端到端約 1 ms（Python 驅動開銷） |
| 6 | 切換 T = 25 / 50 / 100 | 同一個 bitstream，只改 NUM_STEPS 暫存器；延遲線性成長 0.115 → 0.229 → 0.458 ms |
| 7 | 按「MNIST test image」幾次 | 隨機測試集圖片，顯示真實 label，示範官方資料的準確率 |
| 8 | 切到報告圖 `report/figures/acc_vs_latency.png` | accuracy-vs-cost：15 個 (bit 寬, T) 點、全部 board = golden；W8≡W6，W2 靠更多 timestep 補回 |
| 9 | 講能耗（`docs/reports/final_results.md`） | T=25：0.026 mJ/img；T=100：0.105 mJ vs 論文 0.198 mJ（都是 Vivado 估計 × 實測延遲） |

### 2.4 手繪小技巧
- 數字畫**大**、畫在**中間**，筆畫連續。
- 4、7、9 照 MNIST 的寫法（7 不加橫槓，4 上方開口）辨識率較高。
- 畫錯按「Clear」；辨識錯也是正常的（模型錯誤率約 4%），可順勢說明。

### 2.5 結束
```bash
wsl.exe -d Ubuntu -- bash -lc "cd ~/eda/Spiking_NN && make demo-stop"
```

## 3. 出問題時

| 狀況 | 處理 |
|---|---|
| 網頁打不開 | `ssh xilinx@192.168.2.99 "pgrep -af demo_server; cat /tmp/snn_demo.log"`；沒有 process 就重新 `make demo-start` |
| `ssh` 連不上 | 檢查網路線、筆電 IP 是否 `192.168.2.x`；板子重開機 |
| 頁面顯示 Error | 看 `/tmp/snn_demo.log`；`make demo-stop` 後再 `make demo-start` |
| 手繪一直辨識錯 | 改用「MNIST test image」按鈕示範 |
| 整個 web demo 不能用 | 備案：Jupyter `http://192.168.2.99:9090` → `snn/sw/notebooks/snn_pynq_demo.ipynb`；再不行就用 `make board-eval` 現場跑 1000 張 |
| 板子時間錯（記錄新數據前） | `bash scripts/board_sweep.sh` 會自動校正；或 `ssh -t xilinx@192.168.2.99 "sudo date -u -s '<UTC 時間>'"` |

## 4. 常被問的問題（備答）

- **為什麼是 bit-exact？** 訓練模型、golden 模型與 RTL 用同一套整數語意（嚴格 `>` 比較、1 timestep 突觸延遲、reset-to-zero）。
- **和論文差在哪？** 用 Zynq 的 ARM 取代 MicroBlaze（省 7k LUT）；24-bit membrane；T/threshold 是暫存器。T=100 時 0.458 ms vs 論文 0.52 ms。
- **能耗是量的嗎？** 不是，是 Vivado 估計 × 實測延遲；論文也是同樣方法。
- **量化？** 訓練後量化（PTQ），不是 QAT。
- **和 QNN 比？** 同尺寸 784-128-10 QNN 只做了軟體（Brevitas QAT），沒有 FINN build；同樣 3 epochs 準確率相當。
- **還能更快嗎？** 每個 timestep 只有約 31% tile 有輸入 spike，做 tile skipping 估計可再快約 2.4×（模型估計，未實作）。
