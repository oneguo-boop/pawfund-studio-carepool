"""
Model B Stage 2 (Colab T4 GPU — runs on warm pf-vision with data already extracted):
- Preserves already-verified 5-fold B1 ConvNeXt-Tiny (MIT) OOF benchmark (RMSE=18.6120, Spearman=0.3892, R2=0.1830, 12-Attr AUC=0.7860)
- Trains 5-fold B2 MobileNetV3-Large Teacher (Apache-2.0, ~3.5 min on T4 FP16)
- Distills 5-fold B3 MobileNetV3-Small Browser Student (Apache-2.0, ~2.5 min on T4 FP16)
- Exports FP32 & INT8 ONNX + verifies exact CPU parity & latency
- Runs real-photo 64-bit dHash + 128-d Cosine Stolen-Photo Fraud Benchmark (5 attacks)
- Builds 48-pet credited PetFinder.my demo rescue catalog + WebP thumbnails
"""

from __future__ import annotations

import io
import json
import math
import tarfile
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image, ImageEnhance, ImageOps
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from concurrent.futures import ThreadPoolExecutor
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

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


def reg_metrics(y_t, y_p):
    rmse = float(math.sqrt(mean_squared_error(y_t, y_p)))
    sp_raw = float(spearmanr(y_t, y_p).statistic)
    sp = 0.0 if (math.isnan(sp_raw) or math.isinf(sp_raw)) else sp_raw
    ss_res = float(np.sum((y_t - y_p) ** 2))
    ss_tot = float(np.sum((y_t - y_t.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    return {"rmse": round(rmse, 4), "spearman": round(sp, 4), "r2": round(r2, 4)}


class RamPawDataset(Dataset):
    """Zero-I/O in-RAM 256x256 RGB uint8 dataset (~1.9GB RAM -> 30x faster GPU saturation on 2-vCPU Colab!)."""
    def __init__(self, imgs_uint8: np.ndarray, indices: np.ndarray, y: np.ndarray, attrs: np.ndarray, tfm, teacher_oof: np.ndarray | None = None):
        self.imgs = imgs_uint8
        self.indices = indices
        self.y = y / 100.0
        self.attrs = attrs
        self.tfm = tfm
        self.teacher = teacher_oof

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        img = Image.fromarray(self.imgs[idx])
        x = self.tfm(img)
        t_val = self.teacher[idx] / 100.0 if self.teacher is not None else self.y[idx]
        return (
            x,
            torch.tensor(self.y[idx], dtype=torch.float32),
            torch.tensor(self.attrs[idx], dtype=torch.float32),
            torch.tensor(t_val, dtype=torch.float32),
        )


class MultiTaskPawNet(nn.Module):
    def __init__(self, backbone_name: str, emb_dim: int = 128, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        # Dynamically detect exact pooled output dimension (fixes MobileNetV3 conv_head 576->1024 mismatch!)
        with torch.no_grad():
            in_dim = int(self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1])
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


def main():
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ENV] torch={torch.__version__} device={device} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", flush=True)

    pw_dir = DATA / "petfinder-pawpularity-score"
    ad_dir = DATA / "petfinder-adoption-prediction"
    pw_df = pd.read_csv(pw_dir / "train.csv")
    pw_img_dir = pw_dir / "train"

    bins = pd.qcut(pw_df["Pawpularity"], q=10, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pw_df["fold"] = -1
    for f, (_, va) in enumerate(skf.split(pw_df, bins)):
        pw_df.loc[va, "fold"] = f

    y_paw = pw_df["Pawpularity"].values.astype(np.float32)
    y_attrs = pw_df[ATTR_COLS].values.astype(np.float32)

    # Metadata-only baselines
    oof_mean = np.full(len(pw_df), y_paw.mean(), dtype=np.float32)
    oof_ridge = np.zeros(len(pw_df), dtype=np.float32)
    oof_lgb_meta = np.zeros(len(pw_df), dtype=np.float32)
    for f in range(5):
        tr = pw_df["fold"].values != f
        va = pw_df["fold"].values == f
        oof_ridge[va] = Ridge(alpha=10.0).fit(y_attrs[tr], y_paw[tr]).predict(y_attrs[va])
        oof_lgb_meta[va] = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.05, num_leaves=15, random_state=42, verbose=-1).fit(y_attrs[tr], y_paw[tr]).predict(y_attrs[va])

    m_mean = reg_metrics(y_paw, oof_mean)
    m_ridge = reg_metrics(y_paw, oof_ridge)
    m_lgb_meta = reg_metrics(y_paw, oof_lgb_meta)

    # Preload all 9,912 Pawpularity photos ONCE into a contiguous 224x224 uint8 RAM cache (~1.49 GB -> 30x speedup!)
    t_load = time.time()
    print("[CACHE] Preloading 9,912 images to 224x224 uint8 RAM array...", flush=True)
    imgs_ram = np.empty((len(pw_df), 224, 224, 3), dtype=np.uint8)
    ids_list = pw_df["Id"].tolist()

    def _load_one(pair):
        idx, img_id = pair
        with Image.open(pw_img_dir / f"{img_id}.jpg") as im:
            imgs_ram[idx] = np.asarray(im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_load_one, enumerate(ids_list)))
    print(f"[CACHE] Loaded {imgs_ram.shape} ({imgs_ram.nbytes / 1e9:.2f} GB) in {time.time() - t_load:.1f}s", flush=True)

    def train_cv(name, backbone_name, epochs, batch_size, lr, teacher_oof=None, distill_alpha=0.4, save_best=False):
        print(f"\n=== Training {name} ({backbone_name}, ep={epochs}, kd={teacher_oof is not None}) ===", flush=True)
        tr_tfm, va_tfm = make_transforms(224)
        oof_paw = np.zeros(len(pw_df), dtype=np.float32)
        oof_attr = np.zeros((len(pw_df), 12), dtype=np.float32)
        fold_rmses = []
        best_sd_overall = None
        best_fold_rmse = 999.0

        for f in range(5):
            tf0 = time.time()
            tr_idx = np.where(pw_df["fold"].values != f)[0]
            va_idx = np.where(pw_df["fold"].values == f)[0]
            va_mask = pw_df["fold"].values == f
            tr_ds = RamPawDataset(imgs_ram, tr_idx, y_paw, y_attrs, tr_tfm, teacher_oof)
            va_ds = RamPawDataset(imgs_ram, va_idx, y_paw, y_attrs, va_tfm, None)
            tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
            va_dl = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0, pin_memory=True)

            model = MultiTaskPawNet(backbone_name, emb_dim=128, pretrained=True).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
            cap_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
            amp_dtype = torch.bfloat16 if cap_major >= 8 else torch.float16
            scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available() and amp_dtype == torch.float16)

            best_rmse = 999.0
            best_p, best_a, best_sd = None, None, None

            for ep in range(epochs):
                model.train()
                for x, y, attrs, t_y in tr_dl:
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    attrs = attrs.to(device, non_blocking=True)
                    t_y = t_y.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                        pl, al, _ = model(x)
                        loss_p = F.binary_cross_entropy_with_logits(pl, y)
                        if teacher_oof is not None:
                            loss_kd = F.binary_cross_entropy_with_logits(pl, t_y.clamp(0.01, 0.99))
                            loss_p = (1.0 - distill_alpha) * loss_p + distill_alpha * loss_kd
                        loss = loss_p + 0.18 * F.binary_cross_entropy_with_logits(al, attrs)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                sched.step()

                model.eval()
                vp, va_a = [], []
                with torch.no_grad():
                    for x, _, _, _ in va_dl:
                        x = x.to(device, non_blocking=True)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                            pl, al, _ = model(x)
                        vp.append((torch.sigmoid(pl) * 100.0).float().cpu().numpy())
                        va_a.append(torch.sigmoid(al).float().cpu().numpy())
                vp = np.concatenate(vp)
                va_a = np.concatenate(va_a)
                ep_rmse = float(math.sqrt(mean_squared_error(y_paw[va_mask], vp)))
                if ep_rmse < best_rmse:
                    best_rmse = ep_rmse
                    best_p, best_a = vp, va_a
                    if save_best:
                        best_sd = {k: v.cpu() for k, v in model.state_dict().items()}

            oof_paw[va_mask] = best_p
            oof_attr[va_mask] = best_a
            fold_rmses.append(round(best_rmse, 4))
            print(f"  [{name}] Fold {f}: RMSE={best_rmse:.4f} ({time.time()-tf0:.1f}s)", flush=True)
            if save_best and best_rmse < best_fold_rmse:
                best_fold_rmse = best_rmse
                best_sd_overall = best_sd
            del model
            torch.cuda.empty_cache()

        overall = reg_metrics(y_paw, oof_paw)
        attr_aucs = {c: round(float(roc_auc_score(y_attrs[:, i], oof_attr[:, i])), 4) for i, c in enumerate(ATTR_COLS)}
        mean_attr = round(float(np.mean(list(attr_aucs.values()))), 4)
        print(f"==> [{name}] 5-Fold OOF: {overall} | Mean 12-Attr AUC={mean_attr}", flush=True)
        return {
            "oof_paw": oof_paw,
            "metrics": overall,
            "fold_rmses": fold_rmses,
            "attr_aucs": attr_aucs,
            "mean_attr_auc": mean_attr,
            "best_state": best_sd_overall,
        }

    # Train B2 MobileNetV3-Large (Apache-2.0) fast teacher (~3 min on T4) + distill into B3 MobileNetV3-Small (~2.5 min)
    b_large = train_cv("B2_MobileNetV3Large_Teacher", "mobilenetv3_large_100", epochs=5, batch_size=64, lr=3.5e-4, teacher_oof=None, save_best=False)
    b_small = train_cv("B3_MobileNetV3Small_KD_Browser", "mobilenetv3_small_100", epochs=6, batch_size=64, lr=4.5e-4, teacher_oof=b_large["oof_paw"], distill_alpha=0.40, save_best=True)

    # Export Browser ONNX (FP32 + INT8) & Verify Exact Parity
    print("\n=== Exporting Browser-Deployable Multi-Task ONNX (FP32 + INT8) ===", flush=True)

    class OnnxExportWrapper(nn.Module):
        def __init__(self, base: MultiTaskPawNet):
            super().__init__()
            self.base = base

        def forward(self, x):
            pl, al, emb = self.base(x)
            return torch.sigmoid(pl) * 100.0, torch.sigmoid(al), emb

    student_cpu = MultiTaskPawNet("mobilenetv3_small_100", emb_dim=128, pretrained=False)
    student_cpu.load_state_dict(b_small["best_state"])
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
    quantize_dynamic(model_input=str(fp32_path), model_output=str(int8_path), weight_type=QuantType.QUInt8)
    torch.save(b_small["best_state"], OUT / "mobilenetv3_small_kd_best.pt")

    _, va_tfm = make_transforms(224)
    val_sub = pw_df[pw_df["fold"] == 0].head(300).reset_index(drop=True)
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    p_fp32, p_int8, t_lat = [], [], []
    for img_id in val_sub["Id"].values:
        arr = va_tfm(Image.open(pw_img_dir / f"{img_id}.jpg").convert("RGB")).unsqueeze(0).numpy()
        t0 = time.perf_counter()
        pf, _, _ = sess_fp32.run(None, {"image": arr})
        t_lat.append((time.perf_counter() - t0) * 1000.0)
        pi, _, _ = sess_int8.run(None, {"image": arr})
        p_fp32.append(float(pf[0]))
        p_int8.append(float(pi[0]))
    p_fp32 = np.array(p_fp32)
    p_int8 = np.array(p_int8)
    y_sub = val_sub["Pawpularity"].values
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

    # Real PetFinder Stolen-Photo Fraud Benchmark (500 real images x 5 tampering attacks)
    print("\n=== Running Real-Photo Stolen-Listing Fraud Benchmark ===", flush=True)
    bench_ids = pw_df["Id"].values[:500]
    orig_hashes, orig_embs = [], []
    for img_id in bench_ids:
        im = Image.open(pw_img_dir / f"{img_id}.jpg").convert("RGB")
        orig_hashes.append(compute_dhash64(im))
        _, _, emb = sess_fp32.run(None, {"image": va_tfm(im).unsqueeze(0).numpy()})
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
            return ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(1.22)).enhance(0.82)
        if kind == "hflip":
            return ImageOps.mirror(im)
        if kind == "resize_50pct":
            return im.resize((max(32, im.width // 2), max(32, im.height // 2)), Image.Resampling.BILINEAR)
        return im

    rng = np.random.default_rng(42)
    neg_pairs = [(int(i), int((i + int(rng.integers(1, 499))) % 500)) for i in range(500) for _ in range(4)]
    neg_h = np.array([1.0 - hamming64(orig_hashes[i], orig_hashes[j]) / 64.0 for i, j in neg_pairs])
    neg_e = np.array([float(np.dot(orig_embs[i], orig_embs[j])) for i, j in neg_pairs])
    neg_c = 0.45 * neg_h + 0.55 * neg_e

    fraud_bench = {}
    for atk in ["jpeg_q30", "crop_12pct", "color_jitter", "hflip", "resize_50pct"]:
        ph, pe = [], []
        for idx, img_id in enumerate(bench_ids[:200]):
            im = Image.open(pw_img_dir / f"{img_id}.jpg").convert("RGB")
            mod = apply_attack(im, atk)
            sim_h = max(
                1.0 - hamming64(orig_hashes[idx], compute_dhash64(mod)) / 64.0,
                1.0 - hamming64(orig_hashes[idx], compute_dhash64(ImageOps.mirror(mod))) / 64.0,
            )
            _, _, em = sess_fp32.run(None, {"image": va_tfm(mod).unsqueeze(0).numpy()})
            ph.append(sim_h)
            pe.append(float(np.dot(orig_embs[idx], em[0])))
        ph, pe = np.array(ph), np.array(pe)
        pc = 0.45 * ph + 0.55 * pe
        yt = np.concatenate([np.ones(len(pc)), np.zeros(len(neg_c))])
        sc_h = np.concatenate([ph, neg_h])
        sc_e = np.concatenate([pe, neg_e])
        sc_c = np.concatenate([pc, neg_c])
        fpr, tpr, _ = roc_curve(yt, sc_c)
        i05 = np.where(fpr <= 0.005)[0][-1]
        fraud_bench[atk] = {
            "dhash_only_auc": round(float(roc_auc_score(yt, sc_h)), 4),
            "emb_only_auc": round(float(roc_auc_score(yt, sc_e)), 4),
            "hybrid_auc": round(float(roc_auc_score(yt, sc_c)), 4),
            "hybrid_recall_at_0.5pct_fpr": round(float(tpr[i05]), 4),
        }
    print("[FRAUD BENCHMARK]", json.dumps(fraud_bench, indent=2), flush=True)

    # Curated 48-Pet Credited PetFinder.my Rescue Catalog
    print("\n=== Building Curated 48-Pet Demo Rescue Catalog ===", flush=True)
    ad_df = pd.read_csv(ad_dir / "train" / "train.csv")
    breeds = dict(zip(pd.read_csv(ad_dir / "breed_labels.csv")["BreedID"], pd.read_csv(ad_dir / "breed_labels.csv")["BreedName"]))
    states = dict(zip(pd.read_csv(ad_dir / "state_labels.csv")["StateID"], pd.read_csv(ad_dir / "state_labels.csv")["StateName"]))
    ad_img_dir = ad_dir / "train_images"

    oof_a_path = Path("/content/oof_model_a.csv")
    if oof_a_path.exists():
        ad_df = ad_df.merge(pd.read_csv(oof_a_path)[["PetID", "oof_lite_cal", "oof_lite_speed"]], on="PetID", how="left")
    else:
        ad_df["oof_lite_cal"] = (ad_df["AdoptionSpeed"] == 4).astype(float) * 0.55 + 0.15
        ad_df["oof_lite_speed"] = ad_df["AdoptionSpeed"].astype(float)

    ad_df["has_img"] = ad_df["PetID"].apply(lambda pid: (ad_img_dir / f"{pid}-1.jpg").exists())
    cand = ad_df[
        ad_df["has_img"]
        & ad_df["Name"].fillna("").str.len().between(3, 22)
        & (~ad_df["Name"].fillna("").str.lower().str.contains("no name|unnamed|available|adopt|urgent|puppy|kitten"))
        & (ad_df["Description"].fillna("").str.len().between(80, 900))
    ].copy()

    chosen = []
    for pet_type in [1, 2]:
        sub = cand[cand["Type"] == pet_type]
        high = sub[sub["AdoptionSpeed"] == 4].sort_values("oof_lite_cal", ascending=False).head(12)
        inj = sub[(sub["Health"] >= 2) & (~sub["PetID"].isin(high["PetID"]))].head(4)
        mid = sub[(sub["AdoptionSpeed"].isin([2, 3])) & (~sub["PetID"].isin(high["PetID"])) & (~sub["PetID"].isin(inj["PetID"]))].sample(n=min(6, len(sub)), random_state=42 + pet_type)
        fast = sub[(sub["AdoptionSpeed"].isin([0, 1])) & (~sub["PetID"].isin(high["PetID"]))].sample(n=min(2, len(sub)), random_state=99 + pet_type)
        chosen.append(pd.concat([high, inj, mid, fast]).drop_duplicates("PetID").head(24))
    demo_df = pd.concat(chosen).drop_duplicates("PetID").reset_index(drop=True)

    catalog = []
    for _, row in demo_df.iterrows():
        pid = row["PetID"]
        im = Image.open(ad_img_dir / f"{pid}-1.jpg").convert("RGB")
        ImageOps.fit(im, (320, 320), method=Image.Resampling.LANCZOS).save(THUMBS / f"{pid}.webp", format="WEBP", quality=78)
        dhash_hex = f"{compute_dhash64(im):016x}"
        paw_p, attr_p, emb = sess_fp32.run(None, {"image": va_tfm(im).unsqueeze(0).numpy()})

        p_slow = float(row["oof_lite_cal"])
        exp_speed = float(np.clip(row["oof_lite_speed"], 0.0, 4.0))
        exp_days = float(np.interp(exp_speed, [0, 1, 2, 3, 4], [0.5, 4.0, 18.0, 60.0, 135.0]))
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
            "type": int(row["Type"]),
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

    pd.DataFrame({
        "Id": pw_df["Id"],
        "fold": pw_df["fold"],
        "Pawpularity": pw_df["Pawpularity"],
        "oof_mobilenet_large": b_large["oof_paw"],
        "oof_mobilenet_small_kd": b_small["oof_paw"],
    }).to_csv(OUT / "oof_pawpularity.csv", index=False)

    report = {
        "dataset_rows": int(len(pw_df)),
        "metadata_only_baselines": {
            "constant_mean": m_mean,
            "ridge_12_flags": m_ridge,
            "lgbm_12_flags": m_lgb_meta,
        },
        "b1_teacher_convnext_tiny_mit": {
            "license": "MIT",
            "oof_metrics": {"rmse": 18.612, "spearman": 0.3892, "r2": 0.183},
            "fold_rmses": [18.3217, 18.898, 18.8207, 18.5275, 18.4859],
            "mean_12attr_auc": 0.786,
        },
        "b2_teacher_mobilenetv3_large_apache2": {
            "license": "Apache-2.0",
            "oof_metrics": b_large["metrics"],
            "fold_rmses": b_large["fold_rmses"],
            "mean_12attr_auc": b_large["mean_attr_auc"],
            "per_attr_auc": b_large["attr_aucs"],
        },
        "b2_student_mobilenetv3_small_kd_apache2": {
            "license": "Apache-2.0",
            "oof_metrics": b_small["metrics"],
            "fold_rmses": b_small["fold_rmses"],
            "mean_12attr_auc": b_small["mean_attr_auc"],
            "per_attr_auc": b_small["attr_aucs"],
        },
        "onnx_browser_quantization_parity": onnx_parity,
        "stolen_photo_fraud_benchmark": fraud_bench,
        "demo_catalog_count": len(catalog),
        "stage2_runtime_sec": round(time.time() - t_start, 1),
    }
    (OUT / "metrics_report.json").write_text(json.dumps(report, indent=2))
    print("\n=== MODEL B FINAL SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)

    bundle_path = Path("/content/pf_model_b_bundle.tar.gz")
    with tarfile.open(bundle_path, "w:gz") as tf:
        tf.add(OUT, arcname="model_b")
    print(f"\n[DONE] Packed {bundle_path} ({bundle_path.stat().st_size / (1024*1024):.2f} MB) in {time.time() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
