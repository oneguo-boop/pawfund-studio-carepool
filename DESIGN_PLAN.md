# PetFinder.my - AI Fur Good ($50,000) — Winning Architecture & Execution Plan

- **Competition**: `https://www.kaggle.com/competitions/petfinder-ai-fur-good`
- **Deadline**: `2027-02-28 23:59:59 UTC` (Judging announcement: `2027-04-30`)
- **Prizes**: `$50,000 USD` via **Payoneer** — Main Track (`$20k / $10k / $5k`) + 3 Category Awards (`$5k` Budget Deployment, `$5k` Community Engagement, `$5k` Premium Feature). All entries automatically compete for all awards.
- **Compliance & Constraints**:
  - Faceless ≤3 min screen-recorded YouTube walkthrough video (clear English TTS voiceover, zero camera needed).
  - Purely online judging & Payoneer payout (no in-person attendance).
  - **Commercial-compatible licenses ONLY** (`CC0`, `CC BY`, `MIT`, `Apache 2.0`) for all code, external datasets, and pretrained weights.
  - **Zero scraping** of live `petfinder.my` endpoints. Credit `PetFinder.my` on any small starter-dataset demo subset; user-downloadable share cards use user-uploaded or CC0/synthetic photos.
  - **Zero conflict with Colab L4 GPU** (reserved for DrivenData speech competition): train lightweight classical + vision models locally on CPU / DevTop 32-vCPU (or Kaggle CPU/T4 if needed later without touching Colab L4).

---

## 1. Rubric-First Product Design: **PawFund Studio & CarePool**

Designed directly for the 5 judges (**Andy Koh** PetFinder.my CEO, **Martyna Plomecka** Google DeepMind, **Kelvin Cheah** SPCA Selangor GM, **TP Lim** Jane Goodall Roots & Shoots MY, **Benjamin Minixhofer** PetFinder.my AI Task Force):

### Dual Deployment Surface (Explicitly encouraged by Host FAQ)
1. **Standalone Web App** (`Cloudflare Pages + Workers`): Consumer viral pet-photo tool + Rescue Twin matcher + CarePool shelter dashboard + anti-bot sponsor arena.
2. **1-Line Drop-In PetFinder.my Widget** (`<script src=".../pawfund-widget.js">`): Demonstrated on a self-hosted simulated PetFinder listing page (no scraping!) so Andy Koh immediately sees how it embeds directly into PetFinder.my's 230k+ listings.

### The 3 Tightly Coupled, 100% Self-Contained ML Models (Zero Paid APIs!)
1. **Model A — Adoption Wait-Time & Care-Need Urgency Model** (trained on 14,993 PetFinder Adoption Prediction profiles)
   - **Validation rigor (DeepMind standard)**: Strictly `GroupKFold(n_splits=5)` grouped by `RescuerID` (plus explicit leakage audit vs naive `StratifiedKFold`), out-of-fold QWK, macro-F1, `P(AdoptionSpeed == 4 | >=100 days)` ROC-AUC/PR-AUC, Expected Calibration Error (ECE) + Isotonic/Platt calibration, and subgroup error analysis (species, age, health/injury, Malaysian states, fee).
   - **Zero paid-API ablation**: Prove we **drop** the precomputed Google Cloud Vision/NL JSONs (which would force paid API calls on brand-new listings!) and match/exceed performance with 100% free open-source features (tabular + TF-IDF/SVD + fast open image stats/embeddings).
   - **Product role**: Computes every pet's calibrated **Slow-Adoption Risk `P(>=100d)`**, **Expected Days in Care**, and **Estimated Vet/Food Care Gap (MYR / USD)** -> automatically directs CarePool micro-donations & sponsor matching to high-risk/long-waiting pets instead of fast-adopted puppies.
   - **Browser export**: Compact pure-JSON GBDT tree ensemble (`<80 KB` gzipped) running natively in browser JS in `<2 ms`.

2. **Model B — Client-Side Pawpularity & 12-Attribute Photo Coach + Rescue Twin Vision Model** (trained on 9,912 PetFinder Pawpularity photos)
   - **Backbone**: Commercially licensed lightweight CNN (`MobileNetV3-Small`, Apache-2.0 / BSD-3-Clause) fine-tuned multi-task to jointly predict:
     - Normalized **Pawpularity Score** (RMSE, Spearman ρ, R² with 5-fold CV + baseline comparison against linear/tabular-only models)
     - **12 binary composition flags** (`Subject Focus`, `Eyes`, `Face`, `Near`, `Action`, `Accessory`, `Group`, `Collage`, `Human`, `Occlusion`, `Info`, `Blur` — per-attribute ROC-AUC)
     - Compact 128-d L2-normalized **visual embedding** for instant **"Rescue Twin" cosine matching**.
   - **Product role**:
     - **Consumer Viral Loop (Community Engagement $5k)**: Any pet owner uploads their own pet's photo in-browser -> gets instant Pawpularity Score + 12-attribute composition radar + counterfactual fix suggestions (*"Tighter eye crop -> predicted +8.7 pts"*) + **"Meet Your Pet's Rescue Twin"** (matched by visual + breed similarity weighted by Model A's Care Urgency!).
     - **Optional Paid Upgrade (Premium Feature $5k)**: Free basic score; **RM 9 ($2.00) Studio Pack / RM 15 ($3.50)/mo PawClub** (simulated FPX/DuitNow/Stripe checkout) unlocks client-side ML-guided optical crop/enhance studio + high-res shareable Pet Trading Card / Adoption Poster + multi-photo A/B ranker, with **85% routed to the matched high-urgency rescuer/shelter CarePool + 15% to PetFinder.my operations**.
     - **Shelter Mode**: Rescuers upload candidate photos of a new stray and instantly pick the highest-Pawpularity shot + auto-generated care-gap micro-goal before publishing.
   - **Browser export**: Quantized **INT8 ONNX (`~2.5 MB`)** running 100% client-side via `onnxruntime-web` (zero server GPU cost!).

3. **Model C — Anti-Bot Sponsor Guard & Perceptual-Hash Duplicate Fraud Detector + Fundraising Unit-Economics Optimizer**
   - **Anti-Bot Guard** (for the free daily "Paw Battle / Cutest Duo" sponsor-pledge micro-game where brand sponsors fund RM 0.10 per verified human vote): Client-side interaction telemetry (inter-click timing entropy, pointer trajectory variance, session velocity, honeypot + Cloudflare Turnstile-compatible risk score) trained/evaluated on documented open behavioral & synthetic adversarial attack benchmarks (precision/recall/FPR at 99% bot block rate).
   - **Listing Photo Fraud Guard**: Client-side perceptual hash (`dHash`/`pHash`) + embedding similarity check flags reused/stolen pet photos submitted to fake rescue campaigns.
   - **Transparent Unit Economics (Operating Cost & Margin 10% + Budget Deployment $5k)**:
     - Hosting: Cloudflare Pages (static SPA + cached ONNX) + Cloudflare Workers/D1 (Free Tier covers 100k req/day; Paid marginal cost `< $0.35 / 1,000 MAU`).
     - Inference cost per 1,000 MAU: **`$0.00`** (100% client-side WASM/JS inference!).
     - Expected funds raised per 1,000 MAU (explicit conservative / base / optimistic sensitivity table in Notebook & Writeup): `$180 – $850 / 1,000 MAU` -> **>99.8% net margin**.

---

## 2. Deliverables Checklist (Before `2027-02-28 23:59 UTC`)
- [ ] **Public Kaggle Notebook** (end-to-end reproducible EDA, GroupKFold validation, ablations vs Google-API baseline, Model A/B/C training, calibration & error analysis, unit-economics simulation, ONNX/JSON weight export).
- [ ] **Live Web App + Drop-In PetFinder Widget Simulator** hosted permanently on Cloudflare Pages (tested on fresh unseen inputs + rate-limited/zero-API-cost).
- [ ] **Public GitHub Repo** (`MIT` / `Apache-2.0` license + clear retraining/deployment docs per Host FAQ).
- [ ] **Faceless ≤3-Min YouTube Walkthrough Video** (crisp screen capture of live app on fresh inputs + Notebook highlights + TTS voiceover, zero face).
- [ ] **Kaggle Writeup (≤1,500 words)** + Cover Image + Screenshots + explicit cost per 1,000 users & money-flow transparency.
