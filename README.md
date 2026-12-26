# PawFund Studio & CarePool — Zero-API Client-Side ML Fundraising Engine

> Open-source submission for **[PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good)**  
> **Live Web App & Widget Demo**: [https://lukaslabs.top/pawfund/](https://lukaslabs.top/pawfund/) · **Static CDN Mirror**: [https://oneguo-boop.github.io/pawfund-studio-carepool/](https://oneguo-boop.github.io/pawfund-studio-carepool/)  
> **Video Walkthrough (2m 33s)**: [https://youtu.be/Rx2Bg7FHdec](https://youtu.be/Rx2Bg7FHdec)  
> **Reproducible Kaggle Notebook**: [ahuiguo/pawfund-studio-carepool-ai-fur-good](https://www.kaggle.com/code/ahuiguo/pawfund-studio-carepool-ai-fur-good)  
> **Code License**: MIT · **Documentation License**: CC BY 4.0 · **Model Backbones**: MIT (`ConvNeXt-Tiny`) & Apache-2.0 (`MobileNetV3-Small`)

PawFund Studio & CarePool turns everyday pet-lover moments into steady, high-margin digital funding for **PetFinder.my**, animal shelters, and individual rescuers — with **100% client-side browser ML inference ($0.00 server GPU/API cost)** and **$0.00–$0.35/month hosting cost per 1,000 MAU** on Cloudflare Pages/Workers.

---

## Architecture Overview

| Component | Model / Backbone | License | Validation Strategy | Browser Footprint | Product Role |
|---|---|---|---|---|---|
| **Model A** (`Adoption Urgency & Care Gap`) | LightGBM (`110 trees`, depth 5) + Subgroup-Aware Platt Calibration | MIT | 5-Fold `StratifiedGroupKFold(RescuerID)` | `9.6 KB` + `8.6 KB` gzipped JSON (`<1 ms` JS) | Prioritizes long-stay (`≥100d`) & injured rescues for CarePool micro-grants (`2.03×` lift vs random) |
| **Model B** (`Pawpularity, 12-Attr Coach & Rescue Twin`) | `ConvNeXt-Tiny` Teacher → distilled `MobileNetV3-Small` Multi-Task Student | MIT / Apache-2.0 | 5-Fold Stratified CV on 9,912 photos | `6.36 MB` FP32 ONNX (`onnxruntime-web/wasm`, `2.61 ms` CPU; dynamic INT8 audited & rejected due to `+4.02` RMSE drop) | Live pet photo rating, 12-flag Photo Coach, 128-d Rescue Twin matching & RM 9 Studio Pack |
| **Model C** (`Anti-Bot Guard & Fraud Shield`) | LightGBM (`40 trees`) + 64-bit `dHash` & 128-d Cosine | MIT | 5-Fold Stratified CV + 5 real-photo tampering attacks | `8.7 KB` JSON (`<0.2 ms` JS) | Protects free daily sponsor micro-pledges (*Paw Battle*) & flags stolen listing photos |

### Dual Deployment Surface
1. **Standalone Web App** (`web/`): Static React + Vite + Tailwind SPA with `onnxruntime-web/wasm`.
2. **1-Line Drop-In PetFinder.my Widget** (`web/public/pawfund-widget.js`): `<4 KB` Shadow DOM embed demonstrated on our self-hosted mock listing page (zero live scraping of `petfinder.my`).

---

## Reproducing Training & Retraining on Fresh Shelter Data

PetFinder.my and shelters can retrain all models on fresh adoption and photo data using standard open-source Python packages (no proprietary frameworks, no paid external APIs):

### 1. Environment Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy pandas scipy scikit-learn lightgbm xgboost catboost torch torchvision timm onnx onnxruntime pillow
```

### 2. Retrain Model A (Adoption Wait-Time & Care-Gap Urgency — CPU, ~90s)
Place fresh PetFinder-format `train.csv`, `breed_labels.csv`, and `state_labels.csv` in `data/adoption/`, then run:
```bash
python3 ml/train_model_a.py
```
Outputs:
- `artifacts/model_a/model_a_slow_cls.json` & `model_a_speed_reg.json` (drop straight into `web/public/models/`)
- `artifacts/model_a/metrics_report.json` (leakage audit, ablations, subgroup calibration, CarePool lift)

### 3. Retrain Model B (Vision Pawpularity KD + ONNX Export — Single T4/L4 GPU, ~12 min)
```bash
python3 ml/train_model_b_colab.py         # 5-fold ConvNeXt-Tiny teacher + MobileNetV3-Large mid-teacher
python3 ml/train_model_b_stage2_colab.py  # 5-fold MobileNetV3-Small KD student + ONNX + fraud benchmark + 48-pet catalog
```
Outputs:
- `artifacts/model_b/pawpularity_multitask_fp32.onnx` (verified `6.36 MB` production browser model)
- `artifacts/model_b/mobilenetv3_small_kd_best.pt` (PyTorch weights for future fine-tuning without retraining from scratch)
- `artifacts/model_b/rescue_catalog.json` & `metrics_report.json`

### 4. Retrain Model C (Anti-Bot Sponsor Guard & Unit Economics — CPU, ~3s)
```bash
python3 ml/train_model_c.py
```

### 5. Build & Deploy Static Web App (Zero-Backend CDN: Cloudflare Pages / GitHub Pages / Nginx)
```bash
cd web
npm install
npm run build   # automatically stages onnxruntime-web WASM files into public/ort/ and builds dist/
# Deploy static dist/ to any static CDN ($0/mo free tier, <=$0.35/1k MAU paid marginal cost):
npx wrangler pages deploy dist --project-name pawfund-studio
```

---

## Data Attribution & Compliance
- Demo rescue profiles and resized thumbnails (`web/public/thumbs/`) are adapted from the PetFinder.my Kaggle starter datasets with explicit attribution to **PetFinder.my**. Raw datasets are never offered for download, and user-downloadable trading cards only operate on user-uploaded photos.
- **Zero scraping** of `petfinder.my` production endpoints.
- All checkout, FPX/DuitNow, and sponsor payout hooks in the live demo are simulated so judges can test every flow safely with zero real charges.
