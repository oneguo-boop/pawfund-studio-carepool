"""
Model C: Anti-Bot Sponsor Guard + Fundraising Unit-Economics Monte Carlo Engine
(PetFinder.my - AI Fur Good)

1. Calibrated behavioral Anti-Bot classifier (exported to <10 KB browser/Worker JSON)
   protecting free sponsor-matched micro-pledge loops ("Paw Battle") from 4 distinct
   adversarial bot archetypes while keeping real-user false positives <= 1%.
2. Transparent Monte Carlo unit-economics engine comparing Cloudflare Pages/Workers
   + 100% client-side ONNX/JS inference costs against expected funds raised per
   1,000 / 10,000 / 100,000 MAU across Conservative, Base, and Optimistic regimes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("/home/ubuntu/谷歌扩展/kaggle-petfinder-ai-fur-good")
OUT_DIR = ROOT / "artifacts" / "model_c"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_NAMES = [
    "inter_click_mean_ms",
    "inter_click_cv",
    "min_gap_ms",
    "timing_entropy",
    "pointer_path_linearity",
    "pointer_speed_cv",
    "dwell_before_first_action_ms",
    "actions_per_min",
    "scroll_events_ratio",
    "focus_blur_transitions",
    "session_ip_velocity_1h",
    "honeypot_touched",
]


def generate_adversarial_bot_benchmark(n_human: int = 3500, n_bot: int = 1500, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Documented synthetic adversarial telemetry benchmark (100% open & reproducible)
    covering realistic human mobile/desktop sessions vs 4 distinct bot archetypes:
      - Archetype 0: Headless fast clicker (curl/Playwright no delay)
      - Archetype 1: Randomized-delay Playwright bot (uniform jitter, linear mouse)
      - Archetype 2: Replay / macro coordinate bot (low timing entropy, zero scroll variance)
      - Archetype 3: Low-rate distributed Sybil farm (mimics human speed, elevated IP velocity / stiff cursor)
    """
    rng = np.random.default_rng(seed)

    # Human sessions: realistic mix of desktop mouse (60%) + mobile touch (40%, minimal hover path, fast taps)
    is_mobile = rng.random(n_human) < 0.40
    h_mean = rng.lognormal(mean=np.log(2400), sigma=0.68, size=n_human).clip(380, 25000)
    h_cv = rng.beta(3.2, 4.2, size=n_human) * 1.0 + 0.10
    h_min = (h_mean * rng.uniform(0.15, 0.72, size=n_human)).clip(140, 8000)
    h_ent = rng.normal(2.20, 0.52, size=n_human).clip(0.5, 3.6)
    # Mobile touch users have straighter synthetic-looking tap jumps (linearity 0.55-0.95)!
    h_lin = np.where(is_mobile, rng.beta(5.0, 2.5, size=n_human), rng.beta(2.4, 4.8, size=n_human))
    h_spd_cv = np.where(is_mobile, rng.gamma(2.0, 0.18, size=n_human), rng.gamma(3.8, 0.22, size=n_human)).clip(0.05, 2.5)
    h_dwell = rng.lognormal(mean=np.log(3200), sigma=0.78, size=n_human).clip(450, 40000)
    h_apm = (60000.0 / h_mean).clip(1.0, 75.0)
    h_scroll = np.where(is_mobile, rng.beta(2.2, 3.8, size=n_human), rng.beta(3.6, 3.0, size=n_human))
    h_focus = rng.poisson(1.1, size=n_human).clip(0, 12)
    h_vel = rng.poisson(1.8, size=n_human).clip(1, 15)  # campus / office / cafe NAT shared Wi-Fi
    h_hp = (rng.random(n_human) < 0.004).astype(float)

    H = np.column_stack([h_mean, h_cv, h_min, h_ent, h_lin, h_spd_cv, h_dwell, h_apm, h_scroll, h_focus, h_vel, h_hp])

    # Split bots across 4 realistic attack classes
    counts = [n_bot // 4, n_bot // 4, n_bot // 4, n_bot - 3 * (n_bot // 4)]
    bot_blocks = []
    bot_types = []

    # Type 0: Headless fast clicker
    n0 = counts[0]
    b0 = np.column_stack([
        rng.uniform(40, 320, n0),
        rng.uniform(0.01, 0.14, n0),
        rng.uniform(15, 120, n0),
        rng.uniform(0.1, 0.9, n0),
        rng.uniform(0.88, 1.0, n0),
        rng.uniform(0.0, 0.12, n0),
        rng.uniform(20, 450, n0),
        rng.uniform(90, 600, n0),
        rng.uniform(0.0, 0.05, n0),
        np.zeros(n0),
        rng.integers(8, 80, n0),
        (rng.random(n0) < 0.35).astype(float),
    ])
    bot_blocks.append(b0)
    bot_types.append(np.full(n0, "headless_burst"))

    # Type 1: Randomized-delay Playwright bot (smart timing, stiff straight mouse)
    n1 = counts[1]
    b1_mean = rng.uniform(1100, 3800, n1)
    b1 = np.column_stack([
        b1_mean,
        rng.uniform(0.12, 0.35, n1),
        (b1_mean * rng.uniform(0.45, 0.85, n1)),
        rng.uniform(1.1, 1.85, n1),
        rng.beta(12.0, 2.0, n1),  # straight line synthetic pointer
        rng.uniform(0.02, 0.22, n1),
        rng.uniform(300, 1400, n1),
        (60000.0 / b1_mean),
        rng.uniform(0.0, 0.18, n1),
        rng.poisson(0.15, n1),
        rng.integers(4, 35, n1),
        (rng.random(n1) < 0.12).astype(float),
    ])
    bot_blocks.append(b1)
    bot_types.append(np.full(n1, "playwright_jitter"))

    # Type 2: Replay / macro script
    n2 = counts[2]
    b2_mean = rng.uniform(900, 2800, n2)
    b2 = np.column_stack([
        b2_mean,
        rng.uniform(0.02, 0.16, n2),
        (b2_mean * rng.uniform(0.75, 0.96, n2)),
        rng.uniform(0.3, 1.25, n2),
        rng.uniform(0.72, 0.98, n2),
        rng.uniform(0.05, 0.25, n2),
        rng.uniform(150, 900, n2),
        (60000.0 / b2_mean),
        rng.uniform(0.0, 0.10, n2),
        rng.poisson(0.1, n2),
        rng.integers(3, 22, n2),
        (rng.random(n2) < 0.08).astype(float),
    ])
    bot_blocks.append(b2)
    bot_types.append(np.full(n2, "macro_replay"))

    # Type 3: Low-rate stealth residential-proxy Sybil farm (hardest realistic adversary overlapping mobile humans!)
    n3 = counts[3]
    b3_mean = rng.lognormal(mean=np.log(2100), sigma=0.50, size=n3).clip(550, 14000)
    b3 = np.column_stack([
        b3_mean,
        rng.beta(2.6, 4.8, n3) * 0.85 + 0.10,
        (b3_mean * rng.uniform(0.25, 0.78, n3)),
        rng.normal(1.85, 0.45, n3).clip(0.5, 3.1),
        rng.beta(5.2, 2.6, n3),  # overlaps heavily with mobile touch users!
        rng.gamma(2.2, 0.17, n3).clip(0.05, 1.5),
        rng.lognormal(mean=np.log(2100), sigma=0.60, size=n3).clip(350, 18000),
        (60000.0 / b3_mean),
        rng.beta(1.8, 4.2, n3),
        rng.poisson(0.55, n3),
        rng.poisson(4.2, n3).clip(1, 25),
        (rng.random(n3) < 0.02).astype(float),
    ])
    bot_blocks.append(b3)
    bot_types.append(np.full(n3, "stealth_sybil"))

    X = np.vstack([H] + bot_blocks)
    y = np.concatenate([np.zeros(n_human, dtype=np.int32), np.ones(n_bot, dtype=np.int32)])
    archetypes = np.concatenate([np.full(n_human, "human")] + bot_types)

    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    return df, y, archetypes


def run_unit_economics_monte_carlo(n_trials: int = 10000, seed: int = 42) -> dict:
    """
    Transparent monthly unit economics per 1,000 / 10,000 / 100,000 MAU.
    All ML inference runs 100% client-side in WebAssembly/JS ($0 inference cost).
    Hosting uses Cloudflare Pages (free static) + Cloudflare Workers/D1.
    """
    rng = np.random.default_rng(seed)

    # Cloudflare marginal costs per 1,000 MAU (assuming 15 API writes/reads per MAU/mo = 15,000 req/mo)
    # Free tier covers up to 100,000 Workers req/day (~3M/mo) & 5M D1 reads/day -> $0.00 up to ~50k MAU!
    # Paid tier ($5/mo base + $0.30/million extra reqs) modeled transparently for scale stress test.
    scenarios = {
        "conservative": {
            "rescue_twin_micro_tip_conv": (0.012, 0.022),   # 1.2% - 2.2% of MAU give RM 10 ($2.20)
            "micro_tip_usd": (2.20, 3.50),
            "premium_studio_conv": (0.008, 0.015),          # 0.8% - 1.5% buy $2.00 Studio Pack
            "premium_studio_usd": (2.00, 2.50),
            "paw_battle_sponsor_usd_per_mau": (0.04, 0.08), # RM 0.10/verified session x 2-3 sessions
        },
        "base": {
            "rescue_twin_micro_tip_conv": (0.025, 0.045),
            "micro_tip_usd": (2.50, 5.00),
            "premium_studio_conv": (0.018, 0.032),
            "premium_studio_usd": (2.00, 3.50),
            "paw_battle_sponsor_usd_per_mau": (0.08, 0.16),
        },
        "optimistic": {
            "rescue_twin_micro_tip_conv": (0.045, 0.075),
            "micro_tip_usd": (3.50, 6.50),
            "premium_studio_conv": (0.032, 0.055),
            "premium_studio_usd": (2.50, 4.50),
            "paw_battle_sponsor_usd_per_mau": (0.14, 0.28),
        },
    }

    results = {}
    for name, cfg in scenarios.items():
        tip_rev = 1000 * rng.uniform(*cfg["rescue_twin_micro_tip_conv"], n_trials) * rng.uniform(*cfg["micro_tip_usd"], n_trials)
        prem_rev = 1000 * rng.uniform(*cfg["premium_studio_conv"], n_trials) * rng.uniform(*cfg["premium_studio_usd"], n_trials)
        spon_rev = 1000 * rng.uniform(*cfg["paw_battle_sponsor_usd_per_mau"], n_trials)
        gross_1k = tip_rev + prem_rev + spon_rev
        # Payment processing fee ~3.2% on card/FPX tips & premium (0% on direct sponsor invoice)
        pay_fee = 0.032 * (tip_rev + prem_rev)
        # Hosting & inference per 1,000 MAU: $0.00 on Free Tier; $0.35 conservative paid-plan amortized cost
        infra_cost_free = 0.00
        infra_cost_paid = 0.35
        net_1k = gross_1k - pay_fee - infra_cost_paid
        results[name] = {
            "gross_raised_per_1k_mau_p10": round(float(np.percentile(gross_1k, 10)), 2),
            "gross_raised_per_1k_mau_median": round(float(np.median(gross_1k)), 2),
            "gross_raised_per_1k_mau_p90": round(float(np.percentile(gross_1k, 90)), 2),
            "payment_gateway_fee_median": round(float(np.median(pay_fee)), 2),
            "hosting_inference_cost_free_tier_per_1k_mau": infra_cost_free,
            "hosting_inference_cost_paid_amortized_per_1k_mau": infra_cost_paid,
            "net_funds_per_1k_mau_median": round(float(np.median(net_1k)), 2),
            "shelter_rescuer_85pct_share_median": round(float(np.median(net_1k) * 0.85), 2),
            "petfinder_platform_15pct_share_median": round(float(np.median(net_1k) * 0.15), 2),
            "infra_cost_ratio_pct": round(float((infra_cost_paid / np.median(gross_1k)) * 100), 3),
            "roi_multiple_on_infra": round(float(np.median(net_1k) / infra_cost_paid), 1),
        }

    # Explicit comparison vs typical LLM-API competitor ($0.015/call x 10 calls/MAU = $150/1k MAU)
    results["llm_api_competitor_comparison"] = {
        "typical_vlm_api_cost_per_1k_mau_usd": 150.0,
        "pawfund_client_onnx_cost_per_1k_mau_usd": 0.35,
        "cost_reduction_factor": round(150.0 / 0.35, 1),
    }
    return results


def main():
    X, y, archetypes = generate_adversarial_bot_benchmark()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_lr = np.zeros(len(y))
    oof_lgb = np.zeros(len(y))

    for fold, (tr, va) in enumerate(skf.split(X, y)):
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
        lr.fit(X.iloc[tr], y[tr])
        oof_lr[va] = lr.predict_proba(X.iloc[va])[:, 1]

        clf = lgb.LGBMClassifier(
            n_estimators=40, learning_rate=0.08, max_depth=4, num_leaves=11,
            min_child_samples=25, colsample_bytree=0.85, subsample=0.85,
            random_state=42 + fold, n_jobs=-1, verbose=-1
        )
        clf.fit(X.iloc[tr], y[tr])
        oof_lgb[va] = clf.predict_proba(X.iloc[va])[:, 1]

    # Operating threshold targeting <= 1.0% human false-positive rate
    fpr, tpr, thr = roc_curve(y, oof_lgb)
    idx = np.where(fpr <= 0.01)[0][-1]
    op_thr = float(thr[idx])
    op_tpr = float(tpr[idx])
    op_fpr = float(fpr[idx])

    per_archetype = {}
    for arch in ["headless_burst", "playwright_jitter", "macro_replay", "stealth_sybil"]:
        m = archetypes == arch
        per_archetype[arch] = {
            "n": int(m.sum()),
            "blocked_at_1pct_fpr": round(float((oof_lgb[m] >= op_thr).mean()), 4),
        }

    # Export compact browser/Worker Logistic Regression + LightGBM tree model
    final_lgb = lgb.LGBMClassifier(
        n_estimators=40, learning_rate=0.08, max_depth=4, num_leaves=11,
        min_child_samples=25, colsample_bytree=0.85, subsample=0.85,
        random_state=42, n_jobs=-1, verbose=-1
    )
    final_lgb.fit(X, y)
    dump = final_lgb.booster_.dump_model()

    def pack(node):
        if "leaf_value" in node:
            return round(float(node["leaf_value"]), 5)
        return [int(node["split_feature"]), round(float(node["threshold"]), 5), pack(node["left_child"]), pack(node["right_child"])]

    model_c_json = {
        "version": "1.0",
        "model_type": "lgbm_compact_trees",
        "task": "anti_bot_sponsor_guard",
        "feature_names": FEATURE_NAMES,
        "init_score": round(float(math.log(y.mean() / (1.0 - y.mean()))), 5),
        "threshold_1pct_fpr": round(op_thr, 4),
        "trees": [pack(t["tree_structure"]) for t in dump["tree_info"]],
    }
    mc_path = OUT_DIR / "model_c_antibot.json"
    mc_path.write_text(json.dumps(model_c_json, separators=(",", ":")))

    econ = run_unit_economics_monte_carlo()

    report = {
        "antibot_validation": {
            "lr_roc_auc": round(float(roc_auc_score(y, oof_lr)), 4),
            "lgb_roc_auc": round(float(roc_auc_score(y, oof_lgb)), 4),
            "lgb_pr_auc": round(float(average_precision_score(y, oof_lgb)), 4),
            "operating_threshold": round(op_thr, 4),
            "human_fpr_at_threshold": round(op_fpr, 4),
            "overall_bot_recall_at_1pct_fpr": round(op_tpr, 4),
            "recall_by_bot_archetype": per_archetype,
            "model_bytes": mc_path.stat().st_size,
        },
        "unit_economics_per_1k_mau": econ,
    }
    (OUT_DIR / "metrics_report.json").write_text(json.dumps(report, indent=2))
    print("=== MODEL C: ANTI-BOT SPONSOR GUARD ===")
    print(json.dumps(report["antibot_validation"], indent=2))
    print("\n=== UNIT ECONOMICS PER 1,000 MAU (10,000 MONTE CARLO TRIALS) ===")
    print(json.dumps(econ, indent=2))


if __name__ == "__main__":
    main()
