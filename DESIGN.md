# Pixel-Flow 設計文件（64×64 Text-to-Pixel-Art）

本文件記錄本專案在實作前拍板的架構決策、硬體資源預算、資料管線格式與訓練驗證策略。

---

## 1. 專案目標與硬體邊界

- **目標能力**：從頭訓練一個支援英文文字提示詞（Text-to-Image）的原生 **`64×64` RGB 像素畫生成模型**。
- **目標開發／訓練硬體**：
  - GPU：NVIDIA **RTX 3060 12GB VRAM**
  - 系統記憶體：**32GB RAM**
- **核心原則**：
  1. **不使用 VAE**：在 `64×64×3 = 12,288` 維像素空間直接建模，避免潛空間壓縮／解碼破壞 1px 銳利邊界。
  2. **生成器從零訓練、文字編碼器凍結**：UNet 權重 100% 隨機初始化從頭訓練；文字理解使用凍結的 `openai/clip-vit-base-patch32`（Text Tower）。
  3. **可重現與可驗證優先**：在投入長訓練前，先以小規模 Smoke Test（Overfit 驗證）確保梯度、Loss、EMA 與採樣鏈路正確。

---

## 2. 資料集與 `64×64` 網格清洗管線

### 2.1 資料來源
- **主力資料集**：Hugging Face `Chan-Y/pixelart-308k`（CC BY 4.0，約 308,765 筆 `256×256` RGB 合成像素風格圖片與英文描述，含 `prompt` / `caption` / `text` 欄位）。

### 2.2 為什麼不能直接用 `bilinear` 縮圖？
一般雙線性／雙立方縮放會在相鄰色塊邊界產生半透明灰階混色，讓模型學到抗鋸齒糊邊。本專案對每個 `4×4` 區塊（`256 ÷ 64 = 4`）提供四種網格降採樣模式，預設採用 **`medoid`（區塊中位代表色）**：
- 對每個 `4×4` 區塊的 16 個真實像素，計算彼此與該區塊中位（加上中心 `2×2` 微小 tie-break 權重）的 L1 色距，選出**最能代表該區塊的原始真實像素**。
- **性質**：
  - 若該 `4×4` 區塊本來就是純色，輸出 100% 等於該原色；
  - 若區塊邊界有 1～2 像素壓縮雜點，可自動被多數決過濾；
  - **永遠不會捏造出原本不存在的混色中間值**。

### 2.3 儲存與記憶體預算（Sharded Binary Format）
為讓 32GB RAM 主機幾乎零序列化開銷讀取 30.8 萬筆樣本，資料前處理後存成固定分片二進位檔（每片預設 `10,000` 筆）：
- `images_XXXXX.bin`：`uint8` 陣列，形狀 `(N, 64, 64, 3)`。全量 308,765 筆僅約 **3.79 GB**，可由作業系統 Page Cache 自動快取於 32GB RAM。
- `tokens_XXXXX.bin`：`uint16` 陣列，形狀 `(N, 77)`，存放 CLIP tokenizer 的 `input_ids`（詞彙上限 49,407 遠小於 65,535）。全量僅約 **47.5 MB**。
- `manifest.json`：記錄總筆數、分片檔名、train/val 切分索引、降採樣方法與 CLIP 模型 ID。

> **為何預存 `input_ids` 而非預存 `77×512` 浮點特徵？**
> 若預存 30.8 萬筆完整序列特徵（FP16），磁碟會暴增至 ~24.3 GB；改為預存 `uint16` token ID（47.5 MB）並在訓練時於 GPU 上以 `torch.no_grad()` + `FP16/BF16` 即時推論凍結的 CLIP Text Tower（約 63M 參數、僅佔約 130 MB VRAM），同時兼顧低磁碟開銷與完整的 Token Cross-Attention。

---

## 3. 模型架構：Pixel-Space UNet + Token Cross-Attention

### 3.1 為何選擇 UNet + Cross-Attention？
- 卷積核（`3×3`）天然具備空間鄰域歸納偏置，在 `64×64` 解析度上能穩定維持 1px 銳利邊界與線條連續性，不易出現大塊 Patch 切塊感。
- 透過多尺度 Token Cross-Attention，圖像特徵可直接對齊 CLIP 的 77 個詞元序列，有助於多物件與屬性描述（例如顏色搭配特定部位）。

### 3.2 網路結構規格（預設 ~60M 級距）
- **輸入／輸出**：`(B, 3, 64, 64)`，數值正規化至 `[-1.0, 1.0]`。
- **通道倍率**：`base_channels = 96`，`channel_mults = (1, 2, 3, 4)` → `[96, 192, 288, 384]`（全部整除 `GroupNorm(32)`）。
- **解析度層級**：
  - `64×64` (`96ch`)：純 ResBlock（不放 Attention，節省記憶體並保留高頻 1px 細節）。
  - `32×32` (`192ch`)：ResBlock（可選啟用 Attention）。
  - `16×16` (`288ch`)：ResBlock + **SpatialTransformer（2D 正弦位置編碼 + Self-Attention + CLIP Text Cross-Attention + FFN）**。
  - `8×8` (`384ch`)：ResBlock + **SpatialTransformer**，含同寬度 Bottleneck。
- **條件注入（雙軌）**：
  1. **全域條件（AdaGN / FiLM）**：正弦時間嵌入 `t` 與 CLIP `pooler_output`（512 維）相加投影後，在每個 ResBlock 對 `GroupNorm` 輸出做 `scale` 與 `shift` 調控。
  2. **序列條件（Cross-Attention）**：CLIP `last_hidden_state` `(B, 77, 512)` 經投影後供 `16×16` 與 `8×8` 層級進行交叉注意力查詢。
- **上採樣細節**：採用 `Nearest-Neighbor ×2` + `3×3 Conv`，避免 `ConvTranspose2d` 產生棋盤格偽影。
- **零初始化殘差**：每個 ResBlock 最後一層卷積、Attention 輸出投影與 UNet 最終 `out_conv` 採零初始化，讓訓練初期梯度平穩啟動。

---

## 4. 生成範式：Rectified Flow（Flow Matching）

- **時間定義**：`t = 0` 為標準高斯雜訊 $x_0 \sim \mathcal{N}(0, I)$，`t = 1` 為乾淨像素圖 $x_1 \in [-1, 1]$。
- **線性插值軌跡**：
  $$x_t = (1 - t) x_0 + t x_1$$
- **速度場回歸目標**：
  $$v^*(x_t, t) = x_1 - x_0$$
- **時間步採樣**：採用 **Logit-Normal**（`t = sigmoid(z), z ~ N(0, 1)`，限制於 `[1e-5, 1 - 1e-5]`），將訓練算力集中於中段關鍵降噪／成形區間。
- **Classifier-Free Guidance (CFG)**：
  - 訓練時以 `10%` 機率將提示詞替換為真正空字串 `""` 的 CLIP 嵌入（`null_seq`, `null_pool`）。
  - 推論時支援 **Euler** 與二階 **Heun** 常微分方程採樣器（預設 30 步），計算：
    $$v_{\text{cfg}} = v_{\text{uncond}} + s \cdot (v_{\text{cond}} - v_{\text{uncond}})$$

---

## 5. RTX 3060 12GB 訓練配置與VRAM預算

| 項目 | 估算佔用（BF16 / FP16 混合精度） |
|---|---|
| UNet 權重 + AdamW 狀態 + 梯度（~60M 參數） | ~1.0 GB |
| EMA 權重（可放 GPU 或 CPU） | ~0.25 GB |
| 凍結 CLIP Text Tower（FP16） | ~0.13 GB |
| 前向／反向激活值（`batch_size = 64`） | ~2.5–3.5 GB |
| **總計** | **約 4.0–5.0 GB / 12 GB** |

---

## 6. 推論後處理

- **調色盤量化（選用）**：可指定輸出限制色數（如 `16`、`32`、`64` 色，使用無抖動 Median-Cut 或指定標準十六進位調色盤），消除擴散採樣殘留的微小鄰近色差。
- **匯出格式**：同時保留原生 **`64×64` PNG** 與 **`8×`（`512×512`）Nearest-Neighbor 放大預覽 PNG**。
