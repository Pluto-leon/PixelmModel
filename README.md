# Pixel-Flow（64×64 從零訓練像素畫生成實驗）

一個在單張消費級 GPU（RTX 3060 12GB + 32GB RAM）上，從零實作與嘗試訓練 **`64×64` RGB 文字生像素圖（Text-to-Pixel-Art）** 的個人學習與實驗專案。

> **實測狀態說明（先看這裡）**
> - **程式管線可正常運作**：資料下載與網格清洗、二進位分片、Pixel-Space UNet 訓練、斷點續訓、Stage-2 微調、CLI / Gradio 推論與單元測試皆已實作並跑通。
> - **目前模型生成結果尚不實用**：本倉庫未附帶預訓練權重；實際以輕量設定（`configs/train_64_fast.toml`，約 `32.75M` 參數）在 `Chan-Y/pixelart-308k` 跑完 80,000 步主訓練與 15,000 步邊緣微調後，**生出來的圖依然明顯偏糊、結構常常歪斜，且對提示詞的還原度不高**。
> - 若你需要的是「能穩定生出好看像素圖的工具」，建議直接使用現成預訓練大模型搭配 Pixel Art LoRA；本專案目前主要作為從零實作 Rectified Flow 的程式與實驗檢討紀錄。

---

## 實驗設計與實作架構

- **直接在像素空間建模（不使用 VAE）**：直接在 `64×64×3` 像素空間進行 **Rectified Flow（Flow Matching）**。當初設計動機是想避開潛空間編解碼造成的模糊，但實測顯示小模型在像素空間直接回歸仍會產生明顯的平均化糊邊。
- **視覺模型從頭訓練 + 凍結文字理解**：自建 **Pixel-Space Conv UNet + Token Cross-Attention** 從隨機權重訓練（提供 `base_channels = 96` 預設版與 `base_channels = 64` / `32.75M` 輕量版），搭配凍結的 `openai/clip-vit-base-patch32`（Text Tower）解析英文提示詞。
- **網格對齊清洗**：將 Hugging Face `Chan-Y/pixelart-308k`（`256×256`）以區塊 L1 **Medoid** 降採樣至 `64×64`，減少前處理階段因雙線性縮圖先混入的抗鋸齒半透明邊界（僅能維持輸入資料整潔，無法保證模型學會清晰輸出）。

---

## 實驗紀錄與失敗檢討（RTX 3060 12GB 實測）

### 1. 實際執行配置
- **Stage-1 主訓練（`configs/train_64_fast.toml`）**：使用輕量版架構（`base_channels = 64, num_heads = 4`，約 `32.75M` 參數），以 `batch_size = 32` 訓練 `80,000` 步（約瀏覽資料集 `8.3` 遍）。
- **Stage-2 銳化微調（`configs/finetune_64_sharp.toml`）**：從 `step_0080000.pt` 初始化，啟用時間門控 Edge L1 損失（`edge_loss_weight = 0.5`、`logit_normal_mean = 0.5`），以等效 `batch_size = 64` 再訓練 `15,000` 步（約 `3.1` 遍）。

### 2. 實測結果
- 訓練與驗證 Loss 可正常下降，整套資料讀取、EMA、存檔與採樣鏈路運作正常。
- **主觀生圖品質未達可用水準**：模型僅能學到大致色調與模糊輪廓；面對具體物件與場景描述時，成圖仍容易發糊、細節崩壞，且文字提示詞對齊不穩定。

### 3. 原因檢討
1. **資料集難度遠超過小模型容量**：`Chan-Y/pixelart-308k` 內含大量多角色、互動動作與複雜背景描述（例如多物件場景），`32.75M` 參數與 ~`11.4` 遍的總訓練量不足以讓模型從純雜訊學會語意與空間結構的對應。
2. **提示詞句型高度單一**：該資料集描述詞普遍固定為 `"<subject/action> on <color> background, pixel art"`。從頭訓練的小模型對此句型有強依賴，不使用該結構更容易失準；但即使套用原句型，畫質與結構依然受限。
3. **像素空間平均化與微調侷限**：容量與訓練量不足時，直接回歸像素空間速度場容易把高頻邊界平均成霧狀；Stage-2 的邊緣 L1 懲罰也無法修補本就沒有成形的物體結構。

### 4. 後續若要繼續改進的方向（尚未實作）
- **改用單一物件的純遊戲圖示資料集**：例如原圖即為低解析度的 `32×32` 遊戲 Sprite 資料集，問題單純許多，在消費級 GPU 上從零訓練較有機會得到硬邊、對題的成品。
- **放大模型與拉長訓練量**：改用完整版 `configs/train_64_unet.toml`（`base_channels = 96, num_heads = 8`）或全圖層注意力架構（如 DiT），並將訓練量提高至 `20+` 遍以上。
- **改走實用路線**：若目的只是產出可用的像素畫，直接以預訓練擴散大模型（如 SD1.5 / SDXL）外掛 Pixel Art LoRA 會實際得多。

---

## 專案結構

```text
pixel/
├── DESIGN.md                  # 初期架構設計與 VRAM 預算筆記
├── configs/
│   ├── smoke_test.toml        # 幾分鐘快速驗證管線（Smoke Test）設定
│   ├── train_64_unet.toml     # 較大模型版（base_channels = 96）訓練設定
│   ├── train_64_fast.toml     # 實測使用的輕量版（base_channels = 64, 32.75M）設定
│   └── finetune_64_sharp.toml # Stage-2 時間門控邊緣 L1 微調設定
├── src/pixel_flow/
│   ├── config.py              # TOML 設定讀取與驗證
│   ├── downscale.py           # 256×256 → 64×64 網格對齊降採樣（medoid / center / nearest / box）
│   ├── dataset.py             # 二進位分片資料集與 Memmap DataLoader
│   ├── flow.py                # Rectified Flow 插值、Logit-Normal 時間採樣、邊緣 L1 損失與 Euler/Heun CFG 採樣器
│   ├── text_encoder.py        # 凍結 CLIP ViT-B/32 與 CFG 空字串快取
│   ├── unet.py                # 64×64 UNet + 2D 位置編碼 + Token Cross-Attention + AdaGN
│   ├── ema.py                 # Exponential Moving Average (EMA) 權重管理
│   ├── palette.py             # 調色盤量化（PICO-8 / GameBoy / ENDESGA-32 / Median-Cut）與 Nearest 放大
│   └── inference.py           # CLI 與 WebUI 共用推論載入器
├── scripts/
│   ├── prepare_data.py        # 下載資料集、網格降採樣、預先 CLIP 分詞並寫入分片
│   ├── train.py               # 訓練主程式（BF16/FP16、EMA、驗證評估、預覽圖、斷點續訓與 --init-from 微調）
│   └── generate.py            # CLI 文字生圖腳本
├── app.py                     # 本機輕量 Gradio 互動介面
└── tests/                     # 單元測試
```

---

## 復現與執行方式（供驗證或自行接續實驗）

### 1. 建立虛擬環境並安裝套件

建議依本機 CUDA 版本安裝對應 PyTorch（例如 CUDA 12.4）：

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .
```

### 2. Smoke Test（幾分鐘內驗證整條訓練／採樣管線）

```bash
python scripts/prepare_data.py --config configs/smoke_test.toml --max-samples 512 --streaming
python scripts/train.py --config configs/smoke_test.toml
```

### 3. 全量資料前處理與訓練

全量預處理後約佔硬碟 **3.85 GB**（308,765 筆）：

```bash
# 若想減少 Hugging Face 快取佔用可加上 --streaming
python scripts/prepare_data.py --config configs/train_64_unet.toml

# 本次實測使用的輕量版設定（num_workers = 0，避免 Windows 多進程卡頓）
python scripts/train.py --config configs/train_64_fast.toml

# 若改跑完整版（base_channels = 96），在 Windows 建議先將 num_workers 改為 0
python scripts/train.py --config configs/train_64_unet.toml

# 斷點續訓
python scripts/train.py --config configs/train_64_fast.toml --resume auto

# Stage-2 邊緣微調（從既有權重初始化）
python scripts/train.py --config configs/finetune_64_sharp.toml --init-from checkpoints/unet_64_fast/step_0080000.pt
```

### 4. 推論測試（CLI 或 Gradio）

推論時若使用自訓練權重，沿用資料集常見句型（`"... on <color> background, pixel art"`）並搭配 `--sampler heun` 相對較穩，但畫質仍受限於模型本身：

```bash
python scripts/generate.py \
  --checkpoint checkpoints/unet_64_fast/ema_weights.safetensors \
  --prompt "a purple wizard on dark background, pixel art" \
  --steps 40 \
  --cfg 5.5 \
  --sampler heun \
  --seed 42

# 選用調色盤量化（例如 ENDESGA-32 或 PICO-8）
python scripts/generate.py \
  --checkpoint checkpoints/unet_64_fast/ema_weights.safetensors \
  --prompt "a cute orange cat on dark background, pixel art" \
  --palette-preset endesga32

# 啟動本機 Gradio 介面
python app.py --checkpoint checkpoints/unet_64_fast/ema_weights.safetensors
```

---

## 執行單元測試

```bash
python -m unittest discover -s tests -v
```

---

## 資料來源與授權說明

本倉庫僅包含專案程式碼、設定檔與實驗文件，**未包含訓練資料集、預訓練模型權重或自行訓練產生的權重檔**。相關第三方資源之來源與授權如下：

- **訓練資料集（`Chan-Y/pixelart-308k`）**：採用 **CC BY 4.0** 授權（依規範需保留來源署名；該資料集為合成資料，實際應用亦須留意資料集頁面所述之上游生成模型條款）。
- **文字編碼器（`openai/clip-vit-base-patch32`）**：採用 **MIT License**，僅於執行訓練／推論時由使用者端從 Hugging Face 載入。
- **內建調色盤預設（`src/pixel_flow/palette.py`）**：收錄 `pico8`（PICO-8）、`gameboy`（Game Boy）與 `endesga32`（ENDESGA-32）等常見公開調色盤色碼供量化對齊測試使用。
- **本專案程式碼**：目前根目錄尚未附加 `LICENSE` 檔（依預設保留相關權利）；若後續希望開放他人依開源條款使用或修改，可於倉庫根目錄補上 `MIT` 等開源授權檔。

