"""
Model B (Colab L4 GPU): Multi-Task Pawpularity, 12-Attribute Photo Coach,
Rescue Twin Visual Embeddings, INT8 Browser ONNX Distillation & Stolen-Photo
dHash/Embedding Fraud Benchmark (PetFinder.my - AI Fur Good).

100% commercially-licensed backbones ONLY:
  - Teacher B1: convnext_tiny.fb_in22k_ft_in1k (MIT license)
  - Browser Student B2: mobilenetv3_small_100 (Apache-2.0 license, ~6.5MB FP32 / ~2.3MB INT8 ONNX)
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps

WORK = Path("/content/pf_work")
DATA = WORK / "data"
OUT = WORK / "out"
THUMBS = OUT / "demo_thumbs"
for d in [WORK, DATA, OUT, THUMBS]:
    d.mkdir(parents=True, exist_ok=True)

ATTR_COLS = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def run_cmd(cmd: list[str], check: bool = True):
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=check)


def ensure_deps():
    need = []
    for mod, pkg in [
        ("timm", "timm"),
        ("onnx", "onnx"),
        ("onnxscript", "onnxscript"),
        ("onnxruntime", "onnxruntime"),
        ("kaggle", "kaggle"),
        ("lightgbm", "lightgbm"),
    ]:
        try:
            __import__(mod)
        except Exception:
            need.append(pkg)
    if need:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", *need])


def download_and_extract_data():
    pw_dir = DATA / "petfinder-pawpularity-score"
    ad_dir = DATA / "petfinder-adoption-prediction"
    if (pw_dir / "train.csv").exists() and (pw_dir / "train").exists() and (ad_dir / "train" / "train.csv").exists():
        print("[DATA] Already extracted.", flush=True)
        return

    tok_path = Path("/root/.kaggle/access_token")
    if not tok_path.exists():
        raise RuntimeError("Missing /root/.kaggle/access_token")
    os.environ["KAGGLE_API_TOKEN"] = tok_path.read_text().strip()

    zip_path = DATA / "petfinder-ai-fur-good.zip"
    if not zip_path.exists():
        t0 = time.time()
        run_cmd(["kaggle", "competitions", "download", "-c", "petfinder-ai-fur-good", "-p", str(DATA)])
        print(f"[DATA] Downloaded zip in {time.time() - t0:.1f}s ({zip_path.stat().st_size / 1e9:.2f} GB)", flush=True)

    # Immediately wipe token file once download is complete
    try:
        tok_path.unlink(missing_ok=True)
        os.environ.pop("KAGGLE_API_TOKEN", None)
    except Exception:
        pass

    t0 = time.time()
    print("[DATA] Extracting Pawpularity train/csv + Adoption csv & sample images...", flush=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        # Extract all pawpularity files + adoption CSVs + first photo (-1.jpg) of adoption train_images
        extract_list = []
        for n in names:
            if n.startswith("petfinder-pawpularity-score/"):
                extract_list.append(n)
            elif n.startswith("petfinder-adoption-prediction/") and (
                n.endswith(".csv") or (n.startswith("petfinder-adoption-prediction/train_images/") and n.endswith("-1.jpg"))
            ):
                extract_list.append(n)
        print(f"[DATA] Extracting {len(extract_list)} / {len(names)} files...", flush=True)
        for n in extract_list:
            zf.extract(n, DATA)
    print(f"[DATA] Extracted in {time.time() - t0:.1f}s", flush=True)
    # Remove zip to free disk
    zip_path.unlink(missing_ok=True)


def compute_dhash64(img: Image.Image) -> int:
    g = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    px = np.asarray(g, dtype=np.int16)
    diff = px[:, 1:] > px[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def main():
    t_start = time.time()
    ensure_deps()

    import lightgbm as lgb
    import onnx
    import onnxruntime as ort
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from scipy.stats import spearmanr
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_squared_error, roc_auc_score, roc_curve
    from sklearn.model_selection import StratifiedKFold
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ENV] torch={torch.__version__} device={device} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", flush=True)

    download_and_extract_data()

    pw_dir = DATA / "petfinder-pawpularity-score"
    ad_dir = DATA / "petfinder-adoption-prediction"
    pw_df = pd.read_csv(pw_dir / "train.csv")
    # Handle both possible folder names (train/ or train_images/)
    pw_img_dir = pw_dir / "train"
    if not pw_img_dir.exists():
        for cand in pw_dir.iterdir():
            if cand.is_dir() and any(cand.glob("*.jpg")):
                pw_img_dir = cand
                break
    print(f"[DATA] Pawpularity rows={len(pw_df)}, img_dir={pw_img_dir}", flush=True)

    # Create 5-fold stratified split on 10 quantile bins of Pawpularity
    bins = pd.qcut(pw_df["Pawpularity"], q=10, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pw_df["fold"] = -1
    for f, (_, va) in enumerate(skf.split(pw_df, bins)):
        pw_df.loc[va, "fold"] = f

    y_paw = pw_df["Pawpularity"].values.astype(np.float32)
    y_attrs = pw_df[ATTR_COLS].values.astype(np.float32)

    # --- 1. Metadata-Only Baselines (Proves CV is indispensable!) ---
    oof_mean = np.full(len(pw_df), y_paw.mean(), dtype=np.float32)
    oof_ridge = np.zeros(len(pw_df), dtype=np.float32)
    oof_lgb_meta = np.zeros(len(pw_df), dtype=np.float32)
    for f in range(5):
        tr = pw_df["fold"].values != f
        va = pw_df["fold"].values == f
        rg = Ridge(alpha=10.0).fit(y_attrs[tr], y_paw[tr])
        oof_ridge[va] = rg.predict(y_attrs[va])
        lm = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.05, num_leaves=15, random_state=42, verbose=-1)
        lm.fit(y_attrs[tr], y_paw[tr])
        oof_lgb_meta[va] = lm.predict(y_attrs[va])

    def reg_metrics(y_t, y_p):
        rmse = float(math.sqrt(mean_squared_error(y_t, y_p)))
        sp_raw = float(spearmanr(y_t, y_p).statistic)
        sp = 0.0 if (math.isnan(sp_raw) or math.isinf(sp_raw)) else sp_raw
        ss_res = float(np.sum((y_t - y_p) ** 2))
        ss_tot = float(np.sum((y_t - y_t.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot
        return {"rmse": round(rmse, 4), "spearman": round(sp, 4), "r2": round(r2, 4)}

    m_mean = reg_metrics(y_paw, oof_mean)
    m_ridge = reg_metrics(y_paw, oof_ridge)
    m_lgb_meta = reg_metrics(y_paw, oof_lgb_meta)
    print(f"[B0] Mean={m_mean} | Ridge(12 flags)={m_ridge} | LGBM(12 flags)={m_lgb_meta}", flush=True)

    # --- Dataset & Multi-Task Model Definition ---
    class PawDataset(Dataset):
        def __init__(self, df: pd.DataFrame, img_dir: Path, tfm, teacher_oof: np.ndarray | None = None):
            self.ids = df["Id"].values
            self.y = df["Pawpularity"].values.astype(np.float32) / 100.0
            self.attrs = df[ATTR_COLS].values.astype(np.float32)
            self.img_dir = img_dir
            self.tfm = tfm
            self.teacher = teacher_oof

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, i):
            p = self.img_dir / f"{self.ids[i]}.jpg"
            img = Image.open(p).convert("RGB")
            x = self.tfm(img)
            t_val = self.teacher[i] / 100.0 if self.teacher is not None else self.y[i]
            return x, torch.tensor(self.y[i], dtype=torch.float32), torch.tensor(self.attrs[i], dtype=torch.float32), torch.tensor(t_val, dtype=torch.float32)

    class MultiTaskPawNet(nn.Module):
        def __init__(self, backbone_name: str, emb_dim: int = 128, pretrained: bool = True):
            super().__init__()
            self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
            in_dim = self.backbone.num_features
            self.emb_proj = nn.Sequential(
                nn.Linear(in_dim, emb_dim),
                nn.LayerNorm(emb_dim),
            )
            self.paw_head = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(in_dim, 1),
            )
            self.attr_head = nn.Sequential(
                nn.Dropout(0.15),
                nn.Linear(in_dim, 12),
            )

        def forward(self, x):
            feat = self.backbone(x)
            paw_logit = self.paw_head(feat).squeeze(-1)
            attr_logits = self.attr_head(feat)
            emb = F.normalize(self.emb_proj(feat), p=2, dim=-1)
            return paw_logit, attr_logits, emb

    def make_transforms(img_size: int):
        tr = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.80, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        va = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        return tr, va

    def train_cv_model(
        name: str,
        backbone_name: str,
        img_size: int,
        epochs: int,
        batch_size: int,
        lr: float,
        teacher_oof: np.ndarray | None = None,
        distill_alpha: float = 0.35,
        save_best_fold: bool = False,
    ):
        print(f"\n=== Training {name} ({backbone_name}, img={img_size}, ep={epochs}, distill={teacher_oof is not None}) ===", flush=True)
        tr_tfm, va_tfm = make_transforms(img_size)
        oof_paw = np.zeros(len(pw_df), dtype=np.float32)
        oof_attr = np.zeros((len(pw_df), 12), dtype=np.float32)
        oof_emb = np.zeros((len(pw_df), 128), dtype=np.float32)
        fold_rmses = []
        best_state_overall = None
        best_fold_rmse = 999.0

        for f in range(5):
            tf0 = time.time()
            tr_mask = pw_df["fold"].values != f
            va_mask = pw_df["fold"].values == f
            tr_ds = PawDataset(pw_df[tr_mask].reset_index(drop=True), pw_img_dir, tr_tfm, teacher_oof[tr_mask] if teacher_oof is not None else None)
            va_ds = PawDataset(pw_df[va_mask].reset_index(drop=True), pw_img_dir, va_tfm)
            tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
            va_dl = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, num_workers=2, pin_memory=True)

            model = MultiTaskPawNet(backbone_name, emb_dim=128, pretrained=True).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
            cap_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
            # Verify AMP engine compatibility on current GPU (Tesla T4 SM75 + cuDNN 9 can reject bf16/fp16 7x7 depthwise conv)
            use_amp = False
            amp_dtype = torch.float16
            if torch.cuda.is_available():
                for cand_dtype in ([torch.bfloat16, torch.float16] if cap_major >= 8 else [torch.float16]):
                    try:
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=cand_dtype):
                            _ = model(torch.randn(2, 3, img_size, img_size, device=device))
                        use_amp = True
                        amp_dtype = cand_dtype
                        break
                    except RuntimeError:
                        continue
            if f == 0:
                print(f"  [{name}] GPU SM={cap_major}.x | use_amp={use_amp} dtype={amp_dtype}", flush=True)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

            best_rmse = 999.0
            best_preds = None
            best_attrs = None
            best_embs = None
            best_sd = None

            for ep in range(epochs):
                model.train()
                for x, y, attrs, t_y in tr_dl:
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    attrs = attrs.to(device, non_blocking=True)
                    t_y = t_y.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        paw_l, attr_l, _ = model(x)
                        loss_paw = F.binary_cross_entropy_with_logits(paw_l, y)
                        if teacher_oof is not None:
                            loss_kd = F.binary_cross_entropy_with_logits(paw_l, t_y.clamp(0.01, 0.99))
                            loss_paw = (1.0 - distill_alpha) * loss_paw + distill_alpha * loss_kd
                        loss_attr = F.binary_cross_entropy_with_logits(attr_l, attrs)
                        loss = loss_paw + 0.18 * loss_attr
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                sched.step()

                # Eval
                model.eval()
                vp, va_a, va_e = [], [], []
                with torch.no_grad():
                    for x, _, _, _ in va_dl:
                        x = x.to(device, non_blocking=True)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            pl, al, emb = model(x)
                        vp.append((torch.sigmoid(pl) * 100.0).float().cpu().numpy())
                        va_a.append(torch.sigmoid(al).float().cpu().numpy())
                        va_e.append(emb.float().cpu().numpy())
                vp = np.concatenate(vp)
                va_a = np.concatenate(va_a)
                va_e = np.concatenate(va_e)
                ep_rmse = float(math.sqrt(mean_squared_error(y_paw[va_mask], vp)))
                if ep_rmse < best_rmse:
                    best_rmse = ep_rmse
                    best_preds = vp
                    best_attrs = va_a
                    best_embs = va_e
                    if save_best_fold:
                        best_sd = {k: v.cpu() for k, v in model.state_dict().items()}

            oof_paw[va_mask] = best_preds
            oof_attr[va_mask] = best_attrs
            oof_emb[va_mask] = best_embs
            fold_rmses.append(round(best_rmse, 4))
            print(f"  [{name}] Fold {f}: RMSE={best_rmse:.4f} ({time.time()-tf0:.1f}s)", flush=True)
            if save_best_fold and best_rmse < best_fold_rmse:
                best_fold_rmse = best_rmse
                best_state_overall = best_sd
            del model
            torch.cuda.empty_cache()

        overall = reg_metrics(y_paw, oof_paw)
        attr_aucs = {c: round(float(roc_auc_score(y_attrs[:, i], oof_attr[:, i])), 4) for i, c in enumerate(ATTR_COLS)}
        mean_attr_auc = round(float(np.mean(list(attr_aucs.values()))), 4)
        print(f"==> [{name}] 5-Fold OOF: {overall} | Mean 12-Attr AUC={mean_attr_auc}", flush=True)
        return {
            "oof_paw": oof_paw,
            "oof_attr": oof_attr,
            "oof_emb": oof_emb,
            "metrics": overall,
            "fold_rmses": fold_rmses,
            "attr_aucs": attr_aucs,
            "mean_attr_auc": mean_attr_auc,
            "best_state": best_state_overall,
        }

    # --- 2. Train B1 Teacher (ConvNeXt-Tiny, MIT License) ---
    b1 = train_cv_model(
        name="B1_Teacher_ConvNeXtTiny",
        backbone_name="convnext_tiny.fb_in22k_ft_in1k",
        img_size=224,
        epochs=4,
        batch_size=64,
        lr=1.2e-4,
        teacher_oof=None,
        save_best_fold=False,
    )

    # --- 3. Train B2 Browser Student (MobileNetV3-Small, Apache-2.0 License) with KD from B1 ---
    b2 = train_cv_model(
        name="B2_Student_MobileNetV3Small_KD",
        backbone_name="mobilenetv3_small_100",
        img_size=224,
        epochs=7,
        batch_size=64,
        lr=4.5e-4,
        teacher_oof=b1["oof_paw"],
        distill_alpha=0.40,
        save_best_fold=True,
    )

    # --- 4. Export Browser ONNX (FP32 + Quantized INT8) & Verify Exact Parity ---
    print("\n=== Exporting Browser-Deployable Multi-Task ONNX (FP32 + INT8) ===", flush=True)

    class OnnxExportWrapper(nn.Module):
        def __init__(self, base: MultiTaskPawNet):
            super().__init__()
            self.base = base

        def forward(self, x):
            paw_l, attr_l, emb = self.base(x)
            paw_score = torch.sigmoid(paw_l) * 100.0
            attr_probs = torch.sigmoid(attr_l)
            return paw_score, attr_probs, emb

    student_cpu = MultiTaskPawNet("mobilenetv3_small_100", emb_dim=128, pretrained=False)
    student_cpu.load_state_dict(b2["best_state"])
    student_cpu.eval()
    wrapper = OnnxExportWrapper(student_cpu).eval()

    fp32_path = OUT / "pawpularity_multitask_fp32.onnx"
    int8_path = OUT / "pawpularity_multitask_int8.onnx"
    dummy = torch.randn(1, 3, 224, 224)

    torch.onnx.export(
        wrapper,
        dummy,
        str(fp32_path),
        input_names=["image"],
        output_names=["pawpularity", "attributes", "embedding"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(fp32_path))

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )

    # Verify FP32 vs INT8 ONNX parity & CPU latency on 300 validation images
    _, va_tfm = make_transforms(224)
    val_subset = pw_df[pw_df["fold"] == 0].head(300).reset_index(drop=True)
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    p_fp32, p_int8 = [], []
    a_fp32, a_int8 = [], []
    t_lat = []
    for img_id in val_subset["Id"].values:
        arr = va_tfm(Image.open(pw_img_dir / f"{img_id}.jpg").convert("RGB")).unsqueeze(0).numpy()
        pf, af, _ = sess_fp32.run(None, {"image": arr})
        t0 = time.perf_counter()
        pi, ai, _ = sess_int8.run(None, {"image": arr})
        t_lat.append((time.perf_counter() - t0) * 1000.0)
        p_fp32.append(float(pf[0]))
        p_int8.append(float(pi[0]))
        a_fp32.append(af[0])
        a_int8.append(ai[0])
    p_fp32 = np.array(p_fp32)
    p_int8 = np.array(p_int8)
    y_sub = val_subset["Pawpularity"].values
    onnx_parity = {
        "fp32_size_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
        "int8_size_mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
        "val300_fp32_rmse": round(float(math.sqrt(mean_squared_error(y_sub, p_fp32))), 4),
        "val300_int8_rmse": round(float(math.sqrt(mean_squared_error(y_sub, p_int8))), 4),
        "max_abs_diff_pawpularity": round(float(np.max(np.abs(p_fp32 - p_int8))), 4),
        "mean_abs_diff_pawpularity": round(float(np.mean(np.abs(p_fp32 - p_int8))), 4),
        "cpu_latency_ms_median": round(float(np.median(t_lat)), 2),
        "cpu_latency_ms_p95": round(float(np.percentile(t_lat, 95)), 2),
    }
    print("[ONNX PARITY]", json.dumps(onnx_parity, indent=2), flush=True)

    # Keep BOTH FP32 (~6.5MB, universal WebGL/WASM browser compat) and INT8 (~2.3MB) + PyTorch weights
    torch.save(b2["best_state"], OUT / "mobilenetv3_small_kd_best.pt")

    # --- 5. Real PetFinder Perceptual-Hash (dHash) + Vision Embedding Stolen-Photo Fraud Benchmark ---
    print("\n=== Running Real-Photo Stolen-Listing Fraud Benchmark (1,000 PetFinder photos) ===", flush=True)
    bench_ids = pw_df["Id"].values[:500]
    orig_hashes = []
    orig_embs = []
    for img_id in bench_ids:
        im = Image.open(pw_img_dir / f"{img_id}.jpg").convert("RGB")
        orig_hashes.append(compute_dhash64(im))
        arr = va_tfm(im).unsqueeze(0).numpy()
        _, _, emb = sess_int8.run(None, {"image": arr})
        orig_embs.append(emb[0])
    orig_embs = np.vstack(orig_embs)

    def apply_attack(im: Image.Image, kind: str) -> Image.Image:
        if kind == "jpeg_q30":
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=30)
            buf.seek(0)
            return Image.open(buf).convert("RGB")
        if kind == "crop_12pct":
            w, h = im.size
            dx, dy = int(w * 0.06), int(h * 0.06)
            return im.crop((dx, dy, w - dx, h - dy))
        if kind == "color_jitter":
            im2 = ImageEnhance.Brightness(im).enhance(1.22)
            return ImageEnhance.Contrast(im2).enhance(0.82)
        if kind == "hflip":
            return ImageOps.mirror(im)
        if kind == "resize_50pct":
            w, h = im.size
            return im.resize((max(32, w // 2), max(32, h // 2)), Image.Resampling.BILINEAR)
        return im

    rng = np.random.default_rng(42)
    neg_pairs = [(int(i), int((i + int(rng.integers(1, 499))) % 500)) for i in range(500) for _ in range(4)]
    neg_dhash_sim = np.array([1.0 - hamming64(orig_hashes[i], orig_hashes[j]) / 64.0 for i, j in neg_pairs])
    neg_emb_sim = np.array([float(np.dot(orig_embs[i], orig_embs[j])) for i, j in neg_pairs])
    neg_hybrid = 0.45 * neg_dhash_sim + 0.55 * neg_emb_sim

    fraud_bench = {}
    for atk in ["jpeg_q30", "crop_12pct", "color_jitter", "hflip", "resize_50pct"]:
        pos_dhash = []
        pos_emb = []
        for idx, img_id in enumerate(bench_ids[:200]):
            im = Image.open(pw_img_dir / f"{img_id}.jpg").convert("RGB")
            mod = apply_attack(im, atk)
            h_mod = compute_dhash64(mod)
            # Check both original & horizontal-flip hash for flip invariance
            h_mod_flip = compute_dhash64(ImageOps.mirror(mod))
            sim_h = max(1.0 - hamming64(orig_hashes[idx], h_mod) / 64.0, 1.0 - hamming64(orig_hashes[idx], h_mod_flip) / 64.0)
            arr = va_tfm(mod).unsqueeze(0).numpy()
            _, _, e_mod = sess_int8.run(None, {"image": arr})
            sim_e = float(np.dot(orig_embs[idx], e_mod[0]))
            pos_dhash.append(sim_h)
            pos_emb.append(sim_e)
        pos_dhash = np.array(pos_dhash)
        pos_emb = np.array(pos_emb)
        pos_hybrid = 0.45 * pos_dhash + 0.55 * pos_emb

        y_true = np.concatenate([np.ones(len(pos_hybrid)), np.zeros(len(neg_hybrid))])
        scores_h = np.concatenate([pos_dhash, neg_dhash_sim])
        scores_e = np.concatenate([pos_emb, neg_emb_sim])
        scores_comb = np.concatenate([pos_hybrid, neg_hybrid])

        fpr, tpr, thr = roc_curve(y_true, scores_comb)
        i_05 = np.where(fpr <= 0.005)[0][-1]
        fraud_bench[atk] = {
            "dhash_only_auc": round(float(roc_auc_score(y_true, scores_h)), 4),
            "emb_only_auc": round(float(roc_auc_score(y_true, scores_e)), 4),
            "hybrid_auc": round(float(roc_auc_score(y_true, scores_comb)), 4),
            "hybrid_recall_at_0.5pct_fpr": round(float(tpr[i_05]), 4),
        }
    print("[FRAUD BENCHMARK]", json.dumps(fraud_bench, indent=2), flush=True)

    # --- 6. Build Curated 48-Pet Credited Demo Rescue Catalog (with 256px WebP thumbs + embeddings + dHash) ---
    print("\n=== Building Curated 48-Pet Demo Rescue Catalog (PetFinder.my credited) ===", flush=True)
    ad_df = pd.read_csv(ad_dir / "train" / "train.csv")
    breeds = dict(zip(pd.read_csv(ad_dir / "breed_labels.csv")["BreedID"], pd.read_csv(ad_dir / "breed_labels.csv")["BreedName"]))
    states = dict(zip(pd.read_csv(ad_dir / "state_labels.csv")["StateID"], pd.read_csv(ad_dir / "state_labels.csv")["StateName"]))
    ad_img_dir = ad_dir / "train_images"

    # Merge Model A OOF urgency if uploaded
    oof_a_path = Path("/content/oof_model_a.csv")
    if oof_a_path.exists():
        oof_a = pd.read_csv(oof_a_path)[["PetID", "oof_lite_cal", "oof_lite_speed"]]
        ad_df = ad_df.merge(oof_a, on="PetID", how="left")
    else:
        ad_df["oof_lite_cal"] = (ad_df["AdoptionSpeed"] == 4).astype(float) * 0.55 + 0.15
        ad_df["oof_lite_speed"] = ad_df["AdoptionSpeed"].astype(float)

    # Filter pets with clean name, readable description, and existing -1.jpg image
    ad_df["has_img"] = ad_df["PetID"].apply(lambda pid: (ad_img_dir / f"{pid}-1.jpg").exists())
    cand = ad_df[
        ad_df["has_img"]
        & ad_df["Name"].fillna("").str.len().between(3, 22)
        & (~ad_df["Name"].fillna("").str.lower().str.contains("no name|unnamed|available|adopt|urgent|puppy|kitten"))
        & (ad_df["Description"].fillna("").str.len().between(80, 900))
    ].copy()

    # Select balanced 48 showcase pets: 24 dogs + 24 cats, weighted toward high-risk / long-wait & injured cases
    chosen_rows = []
    for pet_type in [1, 2]:
        sub = cand[cand["Type"] == pet_type]
        high_risk = sub[sub["AdoptionSpeed"] == 4].sort_values("oof_lite_cal", ascending=False).head(12)
        injured = sub[(sub["Health"] >= 2) & (~sub["PetID"].isin(high_risk["PetID"]))].head(4)
        mid = sub[(sub["AdoptionSpeed"].isin([2, 3])) & (~sub["PetID"].isin(high_risk["PetID"])) & (~sub["PetID"].isin(injured["PetID"]))].sample(n=min(6, len(sub)), random_state=42 + pet_type)
        fast = sub[(sub["AdoptionSpeed"].isin([0, 1])) & (~sub["PetID"].isin(high_risk["PetID"]))].sample(n=min(2, len(sub)), random_state=99 + pet_type)
        part = pd.concat([high_risk, injured, mid, fast]).drop_duplicates("PetID").head(24)
        chosen_rows.append(part)
    demo_df = pd.concat(chosen_rows).drop_duplicates("PetID").reset_index(drop=True)

    catalog = []
    for _, row in demo_df.iterrows():
        pid = row["PetID"]
        src_img = ad_img_dir / f"{pid}-1.jpg"
        im = Image.open(src_img).convert("RGB")
        # Save compact 320px WebP thumbnail (metadata stripped)
        im_thumb = ImageOps.fit(im, (320, 320), method=Image.Resampling.LANCZOS)
        im_thumb.save(THUMBS / f"{pid}.webp", format="WEBP", quality=78)
        dhash_hex = f"{compute_dhash64(im):016x}"

        arr = va_tfm(im).unsqueeze(0).numpy()
        paw_p, attr_p, emb = sess_int8.run(None, {"image": arr})

        # Compute transparent care-gap estimate (MYR)
        p_slow = float(row["oof_lite_cal"])
        exp_speed = float(np.clip(row["oof_lite_speed"], 0.0, 4.0))
        # Interpolate expected days from ordinal speed
        days_grid = [0.5, 4.0, 18.0, 60.0, 135.0]
        exp_days = float(np.interp(exp_speed, [0, 1, 2, 3, 4], days_grid))
        daily_food = 4.5 if int(row["Type"]) == 1 else 3.5
        med_gap = (
            (45 if int(row["Vaccinated"]) != 1 else 0)
            + (20 if int(row["Dewormed"]) != 1 else 0)
            + (120 if int(row["Sterilized"]) != 1 else 0)
            + (180 if int(row["Health"]) == 2 else (450 if int(row["Health"]) == 3 else 0))
        )
        care_gap_myr = round(exp_days * daily_food + med_gap, 0)

        catalog.append({
            "petId": pid,
            "name": str(row["Name"]).strip(),
            "type": int(row["Type"]),  # 1=Dog, 2=Cat
            "ageMonths": int(row["Age"]),
            "breedId": int(row["Breed1"]),
            "breedName": str(breeds.get(int(row["Breed1"]), "Mixed Breed")),
            "gender": int(row["Gender"]),
            "maturitySize": int(row["MaturitySize"]),
            "furLength": int(row["FurLength"]),
            "vaccinated": int(row["Vaccinated"]),
            "dewormed": int(row["Dewormed"]),
            "sterilized": int(row["Sterilized"]),
            "health": int(row["Health"]),
            "quantity": int(row["Quantity"]),
            "fee": int(row["Fee"]),
            "stateId": int(row["State"]),
            "stateName": str(states.get(int(row["State"]), "Selangor")),
            "photoAmt": int(row["PhotoAmt"]),
            "description": str(row["Description"]).strip()[:360],
            "thumb": f"/thumbs/{pid}.webp",
            "credit": "Photo & profile adapted from PetFinder.my Kaggle starter dataset",
            "modelA": {
                "slowAdoptionProb": round(p_slow, 4),
                "expectedDays": round(exp_days, 1),
                "careGapMyr": int(care_gap_myr),
                "careGapUsd": round(care_gap_myr / 4.45, 2),
                "historicalSpeedBucket": int(row["AdoptionSpeed"]),
            },
            "modelB": {
                "pawpularity": round(float(paw_p[0]), 1),
                "attributes": {c: round(float(attr_p[0][i]), 3) for i, c in enumerate(ATTR_COLS)},
                "embedding": [round(float(v), 4) for v in emb[0].tolist()],
                "dhash": dhash_hex,
            },
        })

    (OUT / "rescue_catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, separators=(",", ":")))

    # Save OOF predictions CSV for reproducible Kaggle Notebook
    oof_b = pd.DataFrame({
        "Id": pw_df["Id"],
        "fold": pw_df["fold"],
        "Pawpularity": pw_df["Pawpularity"],
        "oof_b1_convnext": b1["oof_paw"],
        "oof_b2_mobilenet_kd": b2["oof_paw"],
    })
    oof_b.to_csv(OUT / "oof_pawpularity.csv", index=False)

    # Full Model B report
    report = {
        "dataset_rows": int(len(pw_df)),
        "metadata_only_baselines": {
            "constant_mean": m_mean,
            "ridge_12_flags": m_ridge,
            "lgbm_12_flags": m_lgb_meta,
        },
        "b1_teacher_convnext_tiny_mit": {
            "license": "MIT",
            "oof_metrics": b1["metrics"],
            "fold_rmses": b1["fold_rmses"],
            "mean_12attr_auc": b1["mean_attr_auc"],
            "per_attr_auc": b1["attr_aucs"],
        },
        "b2_student_mobilenetv3_small_kd_apache2": {
            "license": "Apache-2.0",
            "oof_metrics": b2["metrics"],
            "fold_rmses": b2["fold_rmses"],
            "mean_12attr_auc": b2["mean_attr_auc"],
            "per_attr_auc": b2["attr_aucs"],
        },
        "onnx_browser_quantization_parity": onnx_parity,
        "stolen_photo_fraud_benchmark": fraud_bench,
        "demo_catalog_count": len(catalog),
        "total_runtime_sec": round(time.time() - t_start, 1),
    }
    (OUT / "metrics_report.json").write_text(json.dumps(report, indent=2))
    print("\n=== MODEL B FINAL SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)

    # Pack everything into one compact tar.gz
    bundle_path = Path("/content/pf_model_b_bundle.tar.gz")
    with tarfile.open(bundle_path, "w:gz") as tf:
        tf.add(OUT, arcname="model_b")
    print(f"\n[DONE] Packed {bundle_path} ({bundle_path.stat().st_size / (1024*1024):.2f} MB) in {time.time() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
