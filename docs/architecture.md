# D7 設計架構：Spiking NN with an open-source compiler (PYNQ-Z2)

參考論文：A. Fan, S. D. Levy, "A Robust, Open-Source Framework for Spiking Neural Networks on
Low-End FPGAs," arXiv:2507.07284v2, 2025.  原始程式：https://github.com/im-afan/snn-fpga

## 1. 要重現的結果（論文 Fig. 3）

| 項目 | 論文 (Basys3, Artix-7, MicroBlaze) | 本設計 (PYNQ-Z2, XC7Z020, Zynq PS) |
|---|---|---|
| 網路 | 784-128-10 全連接，IF neuron (無 leak) | 同 |
| 權重精度 | int8 | int8（可降到 2–8 bit，Week 3 sweep） |
| Clock | 100 MHz | 100 MHz (FCLK0) |
| Timesteps | 100 | 可調（暫存器 NUM_STEPS），訓練預設 25 |
| T/img | 0.52 ms | 理論 64 + T×(449+8) cycles → T=100 時 0.458 ms |
| LUT (SNN) | 6358 | rev 1 實測 8166（含 AXI wrapper，rev 2 待重測） |
| BRAM (SNN) | 40.5 | rev 1 實測 40 tiles（5 RAMB36 + 70 RAMB18） |
| Power / Energy | 0.381 W / 0.198 mJ | Week 3 量測 |

## 2. 系統架構

```
           PC / WSL                                          PYNQ-Z2
 ┌──────────────────────────────┐          ┌───────────────────────────────────────────────┐
 │ train.py  (snnTorch, BPTT,   │          │ PS: Cortex-A9, Linux, Python/PYNQ             │
 │            ATan surrogate)   │          │   snn_driver.py ── MMIO ── M_AXI_GP0          │
 │   ↓ float weights            │  deploy  │                              │                 │
 │ compile_model.py             │ ───────► │ PL: ┌─────────── snn_axi (AXI4-Lite) ───────┐ │
 │   quantize int8 (×64)        │          │     │ regs: CTRL STATUS NUM_TILES NUM_STEPS │ │
 │   compiler.py → 16×16 tiles  │          │     │       CYCLES THRESH OUT_CNT[16]       │ │
 │   → snn_net.npz/tile/weight  │          │     │ ┌──────────── snn_core ─────────────┐ │ │
 │ golden.py (bit-exact model)  │          │     │ │ tile RAM  weight RAM(64 banks)    │ │ │
 │ iverilog testbench           │          │     │ │ ext RAM   membrane RAM  spike ping│ │ │
 └──────────────────────────────┘          │     │ │ S0→S1→S2 crossbar→S3 acc→S4 IF    │ │ │
                                           │     │ └───────────────────────────────────┘ │ │
                                           │     └───────────────────────────────────────┘ │
                                           └───────────────────────────────────────────────┘
```

跟論文的差異（報告裡要寫）：
1. **MicroBlaze + UART → Zynq PS + AXI4-Lite**：PS 直接寫 BRAM、讀 spike counter，不需要軟核 CPU（省掉論文的 7106 LUT / 4 BRAM）。
2. **membrane 24 bit**（論文 8 bit）：避免累加溢位，golden model 會檢查溢位。
3. **threshold 變成 runtime 暫存器**：不重建 bitstream 就能掃 quantization scale / bit-width。
4. 輸入層每個 block 用一個 **null tile**（in_blk = 0xFFF）讓輸入神經元也走同一條 pipeline，等效論文的 direct voltage injection。

## 3. 資料格式（compiler ↔ RTL 的合約）

* Neuron 以 16 個為一個 block；784-128-10 → 49 + 8 + 1 = 58 blocks（928 neurons，上限 1024）。
* Tile entry 32 bit：`[11:0] in_blk`（0xFFF=null）`[23:12] out_blk` `[24] last` `[25] is_out`
* Tile 依 out_blk 排序；784-128-10 共 49 (input null) + 8×49 + 8 = **449 tiles**（上限 512）。
* Weight：每個 tile 256 byte = 64 個 32-bit word，byte `j*16+k` = 第 j 個 post neuron ← 第 k 個 pre neuron。
* Input：每個 neuron 1 byte int8，4 個一個 word（little-endian）。

## 4. 每個 timestep 的語意（硬體 = golden.py = model.py）

```
v      = mem + Σ_tiles W_tile · spk_{t-1}[in_blk] + ext      (突觸延遲 1 timestep)
spk_t  = v > THRESH                                            (snnTorch ATan forward 為 '>')
mem    = spk_t ? 0 : v                                         (reset-to-zero, 無 leak)
OUT_CNT[j] += spk_t[output neuron j]
```

## 5. Pipeline（1 tile / clock，rev 2）

| Stage | 動作 |
|---|---|
| S0 | issue tile i：同步讀 tile RAM、64 個 weight bank（2048 bit） |
| S1 | 依 in_blk 從 ping-pong spike buffer 選 16-bit spike 向量 |
| S2 | crossbar 第 1 級：每個 column 4 組 4 項部分和（平衡樹） |
| S2b | crossbar 第 2 級：4 個部分和 → column sum（12 bit） |
| S3 | 累加到同一 out_blk 的 acc；`last` 時送出，並讀 membrane / ext RAM |
| S4 | v = mem + syn + ext（24 bit） |
| S5 | v > THRESH 判斷 fire、reset、寫回 membrane / spike buffer / output counter |

rev 1 的 crossbar 用循序累加迴圈 → 合成成 16 個加法器串接（37 logic levels，WNS −14.3 ns），rev 2 改成 2 級平衡加法樹並把 neuron 拆成 2 級。

每個 timestep 結束後 drain pipeline（8 cycles）並交換 ping-pong。
Latency = 64 (clear) + T × (num_tiles + 8) cycles —— testbench 量到的 CYCLES 與此公式完全一致。

## 6. AXI4-Lite 位址表（base 0x43C0_0000，256 KB）

| Offset | 名稱 | R/W | 說明 |
|---|---|---|---|
| 0x00000 | CTRL | W | bit0 = start |
| 0x00004 | STATUS | R | bit0 done（start 清除）、bit1 busy |
| 0x00008 | NUM_TILES | RW | |
| 0x0000C | NUM_STEPS | RW | |
| 0x00010 | CYCLES | R | 上一次推論的 PL cycle 數（用這個當主要 latency） |
| 0x00014 | VERSION | R | 0x534E4E01 |
| 0x00018 | THRESH | RW | 預設 64 |
| 0x00040–0x0007C | OUT_CNT[0..15] | R | 輸出層 spike count |
| 0x01000 | TILE[512] | W | |
| 0x02000 | INPUT[256 words] | W | |
| 0x20000 | WEIGHT[32768 words] | W | |
