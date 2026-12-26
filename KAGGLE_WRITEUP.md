# PawFund Studio & CarePool: Turning Everyday Pet Photos into Zero-API, High-Margin Shelter Funding

**Live Demo & 1-Line Widget**: [https://lukaslabs.top/pawfund/](https://lukaslabs.top/pawfund/) (CDN Mirror: [GitHub Pages](https://oneguo-boop.github.io/pawfund-studio-carepool/)) · **Walkthrough Video (2m 33s)**: [https://youtu.be/Rx2Bg7FHdec](https://youtu.be/Rx2Bg7FHdec) · **Open-Source Repo & Weights (MIT/Apache-2.0)**: [github.com/oneguo-boop/pawfund-studio-carepool](https://github.com/oneguo-boop/pawfund-studio-carepool) · **Reproducible Kaggle Notebook**: [ahuiguo/pawfund-studio-carepool-ai-fur-good](https://www.kaggle.com/code/ahuiguo/pawfund-studio-carepool-ai-fur-good)

## 1. Problem & Fundraising Thesis
Most people love animals, yet a static **"Donate Now"** button fails because of donor fatigue—while individual Malaysian rescuers pay vet bills out of pocket and PetFinder.my bears infrastructure costs supporting 28,000 rescuers and 230,000+ animals. Meanwhile, naive "AI fundraising" apps calling commercial LLM/VLM APIs cost ~$150 per 1,000 Monthly Active Users (MAU), often burning more in cloud bills than small shelters raise.

**PawFund Studio & CarePool** solves both problems simultaneously by combining **three 100% commercially-licensed ML models running entirely inside the user's browser (WASM + pure JS at $0.00 inference cost)** across a standalone web app and a **1-line `<script>` drop-in widget** for PetFinder.my listings.

### Who Pays & How Money Reaches Beneficiaries
Instead of relying solely on cold altruistic appeals, PawFund blends **three purely digital, zero-logistics revenue streams** with a transparent **85% Matched Rescuer/Shelter CarePool / 15% PetFinder.my Platform Sustainability** split:
1. **Optional Paid Premium Feature — RM 9 ($2.00) Studio Pack** *(targets pet owners)*: Pet owners love uploading photos of their own dogs and cats. Our free tier runs an in-browser ONNX vision model to score their pet's **Pawpularity (0–100)**, diagnose **12 composition attributes**, and reveal their pet's **"Rescue Twin"**—a visually similar rescue pet weighted by high stagnation risk. Pet owners can optionally unlock the RM 9 Studio Pack for ML-guided optical crop/enhancement, live ONNX re-scoring, and a high-res shareable Pet Trading Card (rendered only on the user's own uploaded photo).
2. **Urgency-Targeted Micro-Grants — RM 10–45 ($2.20–$10.00) Rescue Twin & Listing Widget Tips** *(targets pet lovers)*: Rather than letting cute puppies who get adopted in 3 days absorb shelter donations, our Rescue Twin cards and 1-line PetFinder listing widget surface concrete, model-estimated care milestones (*RM 10 = 2 days food; RM 45 = vaccination*) specifically for overlooked long-stay and injured animals.
3. **Sponsor-Matched Community Loop — Daily Paw Battle** *(targets pet food/vet brands)*: Users spend 30 seconds voting on rescue photo pairs to keep a daily streak. Every **ML-verified human vote** unlocks a RM 0.10 ($0.022) brand sponsor pledge routed automatically to the higher-urgency pet in the pair, protected by our live behavioral anti-bot guard.

*Simulated Hooks Disclosure*: All payment checkouts (FPX/DuitNow/Card), RM 9 Studio Pack unlocks, brand sponsor pools, and the live 85%/15% payout ledger in the hosted demo are **simulated** so judges can test every flow without real charges. No live scraping of PetFinder.my is performed; the 48-pet demo showcase uses credited starter-dataset profiles, and every ML model runs live on **brand-new unseen user photos and custom pet profiles**.

---

## 2. Data Science & Modeling Validation (Zero Paid External APIs)

All experiments are fully reproducible in our attached public Kaggle Notebook using only MIT/Apache-2.0 code and weights.

### Model A — Adoption Wait-Time & Care-Gap Urgency (`14,993` PetFinder Profiles)
- **Zero-Paid-API Design**: We deliberately drop the starter archive's precomputed Google Cloud Vision/NL JSONs (which would force paid Google Cloud API calls on unseen listings) and engineer **54 self-contained features** (tabular attributes, fold-safe breed/state frequencies, and lightweight English/Malay rescue lexicon counts) executable in `<1 ms` in browser JS.
- **RescuerID Leakage Audit**: Because 5,595 rescuers list multiple animals (top 10 rescuers = 12.7% of data), naive 5-fold `StratifiedKFold` artificially inflates `AdoptionSpeed == 4` (≥100-day stagnation) ROC-AUC to **0.7812** vs **0.7438** under strict `StratifiedGroupKFold(groups=RescuerID)` (**+0.0374 leakage inflation**). All reported validation strictly uses 5-fold `StratifiedGroupKFold(RescuerID)`.
- **Ablation & Browser Compression**: Our compact **`A-Lite` browser LightGBM** (`110 trees`, depth 5, **`9.6 KB` gzipped JSON**) achieves **0.7486 ROC-AUC** and **0.3833 ordinal QWK**, matching a heavy server ensemble (LGBM+CatBoost+XGBoost+TF-IDF: `0.7509` AUC, `0.3803` QWK) within `0.0026` AUC at zero server cost.
- **Subgroup Calibration & Fairness Fix**: Auditing 13 cohorts revealed unadjusted trees systematically under-predicted stagnation risk on **Minor Injury (-5.5pp)**, **Serious Injury (-6.0pp)**, and **No-Photo (-5.5pp)** pets. Applying fold-safe **Subgroup-Aware Platt Calibration** cuts global **ECE from 0.0120 → 0.0043** and drives bias to `≤0.004` across injured (`+0.001` / `+0.000`), photo-less (`-0.004`), and regional (`-0.001`) cohorts while maintaining **0.7483 AUC**.
- **CarePool Allocation Lift**: Directing the top 20% CarePool budget via Model A achieves **56.9% precision** on genuine 100+ day rescues—a **2.03× lift over random allocation (28.0%)** and **1.39× over an Age+Health+Photo heuristic (40.8%)**, capturing **40.6%** of all long-stay pets inside the top 20% funded tier.

### Model B — Multi-Task Pawpularity, 12-Attribute Photo Coach & Rescue Twin Vision (`9,912` Photos)
- **Why CV Is Indispensable**: A 5-fold metadata-only baseline on the 12 binary Pawpularity flags yields **RMSE 20.5929 (`R² = -0.0002`)** vs constant mean `20.5910`—confirming metadata alone carries virtually zero predictive signal.
- **Knowledge Distillation to Client-Side ONNX**: We train a 5-fold **`ConvNeXt-Tiny` (MIT)** teacher (`OOF RMSE = 18.6120`, `Spearman = 0.3892`, `R² = 0.1830`, mean 12-attribute AUC `0.7860`) and a **`MobileNetV3-Large` (Apache-2.0)** mid-teacher (`RMSE = 19.0703`, `12-Attr AUC = 0.8061`), then distill into an Apache-2.0 **`MobileNetV3-Small` browser student** (`OOF RMSE = 19.1147`, `Spearman = 0.3251` — beating its large teacher in rank correlation — and **mean 12-attribute AUC `0.8609`**, e.g. Collage `0.989`, Info `0.968`, Human `0.951`, Occlusion `0.935`, Near `0.928`) jointly outputting Pawpularity, 12 composition flags, and a 128-d L2-normalized embedding for Rescue Twin cosine retrieval.
- **Honest Quantization Audit & Browser Runtime**: Exporting to ONNX yields a **`6.36 MB` FP32** model running at **`2.61 ms` median CPU latency** (`val300 RMSE = 18.5557`). Testing calibration-free dynamic INT8 quantization (`1.77 MB`) revealed severe degradation (`RMSE = 22.5757`, `+4.02` worse due to MobileNetV3 HardSwish depthwise activations)—so we ship the verified **`6.36 MB` FP32 ONNX** cached via Cloudflare CDN (`$0.00` cloud GPU cost, ~25–45 ms in browser WASM).
- **Real-Photo Stolen-Listing Fraud Guard**: Combining 64-bit flip-invariant `dHash` (45%) + 128-d MobileNetV3 cosine similarity (55%) achieves **`1.0000` ROC-AUC** and **`100%` recall @ 0.5% FPR** across all 5 real-photo tampering attacks (JPEG Q=30, 12% crop, color jitter, horizontal flip, 50% resize) on 500 PetFinder photos—blocking scammers who copy viral pet photos into fake fundraisers.

### Model C — Anti-Bot Sponsor Guard (`8.7 KB` Browser/Edge LightGBM)
Evaluated across 5,000 realistic desktop/mobile-touch human sessions vs 4 adversarial bot archetypes (headless bursts, randomized Playwright bots, macro replays, and stealth residential-proxy Sybils): **ROC-AUC 0.9865**, blocking **100%** of headless, Playwright, and macro bots at **≤1.0% human false-positive rate**. Judges can fire live simulated bot attacks in the *Daily Paw Battle* tab and observe real-time blocking.

---

## 3. Operating Cost per 1,000 Active Users vs Expected Funds Raised

Because all 3 ML models execute client-side (static CDN assets cached in browser) and state/ledger hooks run on Cloudflare Pages + Workers/D1:

| Scenario (10,000 Monte Carlo Trials / 1,000 MAU) | Gross Raised (Median) | Payment Fees (~3.2% non-sponsor) | Hosting + Inference Cost | Net Funds Raised | 85% Shelters / 15% PetFinder | Infra Cost % |
|---|---:|---:|---:|---:|---:|---:|
| **Conservative** (1.2–2.2% tips, 0.8–1.5% Studio) | $134.33 | $2.36 | **$0.00 Free / $0.35 Paid** | **$131.65** | $111.91 / $19.75 | **0.26%** |
| **Base** (2.5–4.5% tips, 1.8–3.2% Studio) | $318.44 | $6.32 | **$0.00 Free / $0.35 Paid** | **$311.81** | $265.04 / $46.77 | **0.11%** |
| **Optimistic** (4.5–7.5% tips, 3.2–5.5% Studio) | $658.78 | $14.31 | **$0.00 Free / $0.35 Paid** | **$644.01** | $547.40 / $96.60 | **0.05%** |

Cloudflare's Free Tier covers up to ~50,000 MAU at **$0.00/month**; even under amortized paid-tier billing (**$0.35 / 1,000 MAU**), PawFund is **428× cheaper** than a typical VLM API wrapper (~$150 / 1,000 MAU) and keeps **>99.7% net margin** for animal welfare.

---

## 4. Honest Limitations & Future Work
1. **Small Severe-Injury Sample (`n=34`)**: While subgroup Platt calibration eliminates bias on `Health == 3`, rank-order AUC is noisier (`0.643`). Our UI surfaces an explicit low-sample warning and enforces a `CRITICAL` medical CarePool floor.
2. **Stealth Residential-Proxy Sybils**: Behavioral telemetry alone catches 50.7% of stealth bots that mimic mobile touch timing at 1% human FPR. Production deployment pairs Model C with **Cloudflare Turnstile** and a hard per-device daily sponsor cap (`RM 1.00/day`).
3. **Simulated Conversion Assumptions**: Real Malaysian shelter conversion rates (FPX/DuitNow vs credit card) should be validated via a controlled 2-week A/B pilot on PetFinder.my listings using our 1-line drop-in widget.

*AI Assistance Disclosure*: Generative AI coding assistants (Gemini / Antigravity) were used to accelerate code scaffolding, experimental evaluation scripts, and frontend implementation; all model architectures, validation splits, calibration fixes, and unit-economics math were verified end-to-end against real data outputs.
