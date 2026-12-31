# Pixel-Flow (`64×64` Text-to-Pixel-Art)

從零訓練的 **`64×64` RGB 像素畫文字生圖模型**，專為 **RTX 3060 12GB + 32GB RAM** 消費級本機環境設計。

- **不使用 VAE**：直接在 `64×64×3` 像素空間進行 **Rectified Flow（Flow Matching）**，保留 1px 銳利邊界。
- **視覺模型從頭訓練 + 凍結文字理解**：自建 **Pixel-Space Conv UNet + Token Cross-Attention** 從零隨機權重訓練（提供 `base_channels = 96` 完整版與 `base_channels = 64` / `32.75M` 輕量快速版），搭配凍結的 `openai/clip-vit-base-patch32`（Text Tower）解析英文提示詞。
- **網格對齊清洗**：將 Hugging Face `Chan-Y/pixelart-308k`（256×256）以 **區塊 L1 Medoid** 降採樣至 64×64，避免傳統雙線性縮圖產生的抗鋸齒糊邊。

---

## 專案結構

```text
pixel/
├── DESIGN.md                  # 完整架構設計與 VRAM 預算文件
├── configs/
│   ├── smoke_test.toml        # 幾分鐘快速驗證管線（Smoke Test）設定
│   ├── train_64_unet.toml     # 完整版（base_channels = 96）正式訓練設定
│   ├── train_64_fast.toml     # 輕量快速版（base_channels = 64, 32.75M）訓練設定
│   └── finetune_64_sharp.toml # Stage-2 時間門控邊緣 L1 銳化微調設定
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

## 本機快速開始（RTX 3060 12GB）

### 1. 建立虛擬環境並安裝套件

建議先依本機 CUDA 版本安裝對應的 PyTorch（例如 CUDA 12.4）：

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .
```

### 2. 先跑 Smoke Test（強烈建議，約數分鐘驗證全管線）

先抓 512 筆樣本確認網格縮圖、分詞、UNet 訓練與預覽生圖都正常，再開始抓全量資料：

```bash
python scripts/prepare_data.py --config configs/smoke_test.toml --max-samples 512 --streaming
python scripts/train.py --config configs/smoke_test.toml
```

跑完可在 `checkpoints/smoke_unet_64/samples/` 看到預覽圖隨步數收斂的變化。

### 3. 準備全量 64×64 資料集並開始正式訓練

全量預處理後約佔硬碟 **3.85 GB**（308,765 筆）：

```bash
# 若希望減少下載快取佔用空間可加 --streaming
python scripts/prepare_data.py --config configs/train_64_unet.toml

# 開始訓練（輕量快速版 32.75M；Windows 建議 num_workers = 0，如本設定檔所示）
python scripts/train.py --config configs/train_64_fast.toml

# 若改跑完整版（base_channels = 96），在 Windows 上建議先將 num_workers 改為 0
python scripts/train.py --config configs/train_64_unet.toml

# 若中途關閉電腦，之後接續訓練：
python scripts/train.py --config configs/train_64_fast.toml --resume auto

# （選用）Stage-2 邊緣銳化微調：從既有的 checkpoint 初始化權重並啟用時間門控 Edge L1 損失
python scripts/train.py --config configs/finetune_64_sharp.toml --init-from checkpoints/unet_64_fast/step_0080000.pt
```

### 4. 文字生圖（CLI 或本機 WebUI）

```bash
# CLI 生圖（同時輸出原生 64x64 與 8x 放大圖；改用 --sampler heun 與較高步數通常邊緣更穩）
python scripts/generate.py \
  --checkpoint checkpoints/unet_64_fast/ema_weights.safetensors \
  --prompt "a purple wizard on dark background, pixel art" \
  --steps 40 \
  --cfg 5.5 \
  --sampler heun \
  --seed 42

# 套用 PICO-8 16 色或 ENDESGA-32 調色盤量化
python scripts/generate.py \
  --checkpoint checkpoints/unet_64_fast/ema_weights.safetensors \
  --prompt "a cute orange cat on dark background, pixel art" \
  --palette-preset endesga32

# 啟動本機 Gradio 互動預覽介面
python app.py --checkpoint checkpoints/unet_64_fast/ema_weights.safetensors
```

---

## 實驗紀錄與已知限制（RTX 3060 12GB 實測心得）

1. **提示詞格式對齊**：`Chan-Y/pixelart-308k` 訓練集中的描述詞普遍採用 `"<subject/action> on <color> background, pixel art"` 句型。從頭訓練的小模型對此格式有較強的條件依賴，推論時沿用該結構較容易分離主體與背景。
2. **輕量版（`32.75M`）容量與訓練量上限**：在實際於 RTX 3060 12GB 跑完 `train_64_fast.toml`（`80,000` 步 × `batch_size = 32`，約 `8.3` 遍資料）加上 `finetune_64_sharp.toml`（`15,000` 步 × 等效 `64`，約 `3.1` 遍）後，模型能學到基礎色調與粗略輪廓，但面對多物件、動作複雜的 `64×64` 場景仍會出現模糊與語意對齊不足的問題。
3. **後續可延伸方向（V2 建議）**：
   - 使用完整版 `train_64_unet.toml`（`base_channels = 96, num_heads = 8`）或全圖層注意力架構（如 DiT），並將訓練量拉高至 `20+` 遍以上。
   - 若目標為硬邊遊戲道具圖示，改用單一物件且原圖即為低解析度的 Sprite 資料集（如 `32×32` 遊戲圖示），在相同消費級 GPU 預算下更容易獲得清晰銳利的線條與準確物件結構。
   - 若僅需高畫質像素風格成圖而不要求從零訓練，建議於本機使用預訓練擴散大模型搭配 Pixel Art LoRA。

---

## 執行單元測試

```bash
python -m unittest discover -s tests -v
```
