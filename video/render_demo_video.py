"""
Produces:
1. Crisp 1600x900 Kaggle Writeup Cover Image (`media/cover_image.png`)
2. Faceless <=3-minute 1920x1080 YouTube Walkthrough Video (`video/pawfund_demo_walkthrough.mp4`)
   combining live Playwright browser interaction (real in-browser ONNX vision, Model A,
   Model C anti-bot attack block, Drop-In Widget, and Unit Economics) with scene-synced
   English TTS narration (`en-US-AndrewNeural`).
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import edge_tts
from playwright.sync_api import sync_playwright

ROOT = Path("/home/ubuntu/谷歌扩展/kaggle-petfinder-ai-fur-good")
DIST = ROOT / "web" / "dist"
MEDIA = ROOT / "media"
VID = ROOT / "video"
SEG_DIR = VID / "segments"
for d in [MEDIA, VID, SEG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

VOICE = "en-US-AndrewNeural"

# 6 tight scenes (~145 seconds total — strictly under the 3:00 hard cap!)
SCENES = [
    {
        "id": "01_hook",
        "text": (
            "People love animals, yet a static Donate Now button rarely sparks action, "
            "while pricey cloud LLM wrappers cost shelters more than they raise. "
            "Meet PawFund Studio and CarePool: a purely digital fundraising engine where "
            "three commercially licensed machine learning models run one hundred percent inside the visitor's browser, "
            "keeping server GPU cost at zero dollars per thousand active users."
        ),
    },
    {
        "id": "02_studio_onnx",
        "text": (
            "On the consumer side, any pet owner can upload a photo of their own dog or cat. "
            "Right inside the browser via ONNX WebAssembly, our distilled MobileNetV3 Small model "
            "predicts Pawpularity appeal, diagnoses twelve photo composition attributes with zero point eight six one mean AUC, "
            "and runs our hybrid perceptual hash plus embedding stolen-photo fraud shield. "
            "Notice how a brand-new upload is verified original, while a reused shelter photo is immediately flagged."
        ),
    },
    {
        "id": "03_studio_twins",
        "text": (
            "Next, our visual embedding matches the user's pet to its Rescue Twins, weighted by each rescue pet's "
            "calibrated slow-adoption risk so overlooked long-stay animals receive funding first. "
            "Pet owners can send a simulated ten ringgit meal tip or unlock the optional nine ringgit Studio Pack "
            "for ML-guided optical framing, live ONNX re-scoring, and a shareable card — routing eighty-five percent "
            "to the matched rescuer CarePool and fifteen percent to PetFinder dot my operations."
        ),
    },
    {
        "id": "04_carepool",
        "text": (
            "In CarePool and Shelter mode, Model A — a nine point six kilobyte pure-JavaScript LightGBM trained with strict "
            "Rescuer ID group validation and zero paid Google APIs — scores brand-new unseen rescue profiles in under one millisecond. "
            "Subgroup-aware Platt calibration eliminates under-prediction bias on injured and photo-less rescues, "
            "delivering a two point zero three times targeting lift on long-stay animals waiting one hundred days or more."
        ),
    },
    {
        "id": "05_battle_antibot",
        "text": (
            "To drive repeat daily engagement without donor fatigue, Daily Paw Battle lets pet lovers vote on rescue pairs "
            "to unlock simulated brand-sponsor micro-pledges for the higher-urgency animal. "
            "Every vote is screened by Model C, an eight point seven kilobyte behavioral anti-bot guard. "
            "Human visits pass cleanly, while simulated headless click-farms and Playwright jitter bots are blocked in real time."
        ),
    },
    {
        "id": "06_widget_science",
        "text": (
            "Finally, PawFund ships as a single-line four-kilobyte Shadow DOM widget demonstrated here on a mock listing page "
            "with zero live scraping of PetFinder dot my. Across ten thousand Monte Carlo trials, "
            "Cloudflare Pages hosting and client-side ONNX inference cost zero dollars on the free tier "
            "or thirty-five cents amortized per thousand monthly active users — over four hundred times cheaper than VLM API wrappers, "
            "keeping over ninety-nine point seven percent net margin for the animals. Thank you."
        ),
    },
]


async def synth_all_audio():
    durations = {}
    for sc in SCENES:
        mp3 = SEG_DIR / f"{sc['id']}.mp3"
        comm = edge_tts.Communicate(sc["text"], voice=VOICE, rate="+4%")
        await comm.save(str(mp3))
        probe = subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(mp3)
        ]).decode().strip()
        durations[sc["id"]] = float(probe)
        print(f"[TTS] {sc['id']}: {durations[sc['id']]:.2f}s")
    print(f"[TTS] Total narration duration: {sum(durations.values()):.1f}s")
    return durations


def render_cover_image(page):
    html = """<!doctype html><html><head><meta charset="utf-8"><style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@700&family=JetBrains+Mono:wght@600&family=Plus+Jakarta+Sans:wght@500;700&display=swap');
    body{margin:0;width:1600px;height:900px;background:linear-gradient(135deg,#FAF7F2 0%,#EFE8DA 100%);font-family:'Plus Jakarta Sans',sans-serif;color:#1C241E;display:flex;align-items:center;justify-content:center;overflow:hidden}
    .wrap{width:1440px;height:760px;background:#fff;border:2px solid #E3DACB;border-radius:36px;padding:64px 72px;box-sizing:border-box;display:flex;flex-direction:column;justify-content:space-between;box-shadow:0 28px 80px -28px rgba(27,67,50,.18)}
    .pill{display:inline-flex;align-items:center;gap:12px;background:#E8F3EC;color:#1B4332;font-weight:700;font-size:20px;padding:10px 22px;border-radius:999px;letter-spacing:.03em;width:fit-content}
    h1{font-family:'Fraunces',serif;font-size:80px;line-height:1.05;margin:24px 0 18px;color:#1B4332}
    .sub{font-size:28px;line-height:1.45;color:#4A594E;max-width:1100px;margin:0}
    .grid{display:grid;grid-template-columns:repeat(4,1fr);gap:24px;margin-top:36px}
    .card{background:#FAF7F2;border:1.5px solid #E5DEC9;border-radius:22px;padding:26px 28px}
    .card.accent{background:#1B4332;border-color:#1B4332;color:#fff}
    .k{font-size:16px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;opacity:.75}
    .v{font-family:'JetBrains Mono',monospace;font-size:44px;font-weight:700;margin:10px 0 6px}
    .d{font-size:17px;opacity:.85}
    .foot{display:flex;justify-content:space-between;align-items:center;font-size:20px;color:#5B685E;border-top:1.5px solid #EFEAE0;padding-top:22px}
    </style></head><body><div class="wrap">
      <div>
        <div class="pill">PETFINDER.MY · AI FUR GOOD HACKATHON</div>
        <h1>PawFund Studio &amp; CarePool</h1>
        <p class="sub">Zero-API, 100% Client-Side ML Fundraising Engine turning everyday pet photos into sustained funding for shelters, rescuers &amp; PetFinder.my</p>
      </div>
      <div class="grid">
        <div class="card accent"><div class="k">Hosting + Inference</div><div class="v">$0.00–$0.35</div><div class="d">per 1k MAU · 428× cheaper than VLM APIs</div></div>
        <div class="card"><div class="k">CarePool Targeting</div><div class="v" style="color:#1B4332">2.03× Lift</div><div class="d">GroupKFold AUC 0.748 · ECE 0.0043</div></div>
        <div class="card"><div class="k">In-Browser ONNX</div><div class="v" style="color:#D96B43">0.861 AUC</div><div class="d">6.36 MB Apache-2.0 · 12-Attr Coach</div></div>
        <div class="card"><div class="k">Fraud &amp; Bot Shield</div><div class="v" style="color:#1B4332">100% Catch</div><div class="d">Stolen-photo dHash + 8.7KB Anti-Bot</div></div>
      </div>
      <div class="foot">
        <span><strong>85%</strong> Matched Shelter / Rescuer CarePool · <strong>15%</strong> PetFinder.my Operations</span>
        <span>MIT / Apache-2.0 Open Source · Live Cloudflare Pages Demo + 1-Line Widget</span>
      </div>
    </div></body></html>"""
    page.set_viewport_size({"width": 1600, "height": 900})
    page.set_content(html, wait_until="networkidle")
    time.sleep(0.5)
    page.screenshot(path=str(MEDIA / "cover_image.png"))
    print("[COVER] Saved", MEDIA / "cover_image.png")


def record_scene(browser, base_url: str, sc_id: str, target_dur: float, actions_fn):
    raw_dir = SEG_DIR / f"raw_{sc_id}"
    raw_dir.mkdir(exist_ok=True)
    ctx = browser.new_context(
        viewport={"width": 1920, "height": 1080},
        record_video_dir=str(raw_dir),
        record_video_size={"width": 1920, "height": 1080},
    )
    page = ctx.new_page()
    t0 = time.monotonic()
    actions_fn(page, base_url, target_dur)
    elapsed = time.monotonic() - t0
    if elapsed < target_dur + 0.4:
        time.sleep(max(0.0, target_dur + 0.4 - elapsed))
    vid_path = Path(page.video.path())
    ctx.close()
    # Mux exact scene video + scene TTS audio to clean 30fps h264 mp4
    out_mp4 = SEG_DIR / f"{sc_id}.mp4"
    mp3_path = SEG_DIR / f"{sc_id}.mp3"
    subprocess.run([
        "ffmpeg", "-y", "-i", str(vid_path), "-i", str(mp3_path),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-r", "30",
        "-c:a", "aac", "-b:a", "128k", "-shortest", str(out_mp4)
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"[VIDEO] Rendered segment {out_mp4.name} (audio={target_dur:.2f}s)")
    return out_mp4


def main():
    durations = asyncio.run(synth_all_audio())
    fresh_pet = MEDIA / "fresh_test_pet.jpg"

    srv = subprocess.Popen(
        [sys.executable, "-m", "http.server", "18890", "--bind", "127.0.0.1", "--directory", str(DIST)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    time.sleep(1.2)
    base_url = "http://127.0.0.1:18890"
    seg_mp4s = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            # 1. Cover image
            c_page = browser.new_page(viewport={"width": 1600, "height": 900})
            render_cover_image(c_page)
            c_page.close()

            # Scene 1: Overview & Hook
            def act1(page, url, dur):
                page.goto(url, wait_until="networkidle")
                page.wait_for_selector("text=Pawpularity Appeal Score", timeout=25000)
                time.sleep(max(2.0, dur * 0.45))
                page.evaluate("window.scrollTo({top: 260, behavior: 'smooth'})")
                time.sleep(max(2.0, dur * 0.35))
                page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")

            # Scene 2: Live ONNX Upload + Original vs Duplicate Fraud Shield
            def act2(page, url, dur):
                page.goto(url, wait_until="networkidle")
                page.wait_for_selector("text=Pawpularity Appeal Score", timeout=25000)
                time.sleep(3.5)
                page.set_input_files("input[type=file]", str(fresh_pet))
                page.wait_for_selector("text=Original Photo Verified", timeout=15000)
                time.sleep(5.5)
                # Click PetFinder sample to show Duplicate Fraud Shield catching it live!
                page.locator("button:has-text('Iris')").first.click()
                page.wait_for_selector("text=Duplicate Photo Flagged", timeout=15000)
                time.sleep(4.5)

            # Scene 3: Rescue Twin Match + Studio Pack ONNX re-score
            def act3(page, url, dur):
                page.goto(url, wait_until="networkidle")
                page.wait_for_selector("text=Pawpularity Appeal Score", timeout=25000)
                page.set_input_files("input[type=file]", str(fresh_pet))
                page.wait_for_selector("text=Original Photo Verified", timeout=15000)
                time.sleep(2.0)
                page.evaluate("window.scrollTo({top: 720, behavior: 'smooth'})")
                time.sleep(5.0)
                page.locator("button:has-text('RM 10 Meal')").first.click()
                time.sleep(3.5)
                page.evaluate("window.scrollTo({top: 320, behavior: 'smooth'})")
                time.sleep(1.5)
                page.click("text=Unlock Studio Pack (Simulated RM 9)")
                time.sleep(4.5)

            # Scene 4: CarePool & Model A Live Unseen Pet Intake
            def act4(page, url, dur):
                page.goto(url, wait_until="networkidle")
                page.wait_for_selector("text=Pawpularity Appeal Score", timeout=25000)
                page.click("button:has-text('CarePool & Shelter')")
                page.wait_for_selector("text=Shelter Intake & CarePool Urgency Scorer", timeout=10000)
                time.sleep(4.0)
                # Toggle Health to Serious Injury to demonstrate live <1ms Model A + honesty notice
                page.locator("select").nth(3).select_option("3")
                time.sleep(4.0)
                page.evaluate("window.scrollTo({top: 560, behavior: 'smooth'})")
                time.sleep(3.0)
                page.locator("button:has-text('Boost CarePool +RM 15')").first.click()
                time.sleep(3.0)

            # Scene 5: Daily Paw Battle + Live Model C Anti-Bot Guard
            def act5(page, url, dur):
                page.goto(url, wait_until="networkidle")
                page.wait_for_selector("text=Pawpularity Appeal Score", timeout=25000)
                page.click("button:has-text('Daily Paw Battle')")
                page.wait_for_selector("text=Daily Paw Battle", timeout=10000)
                time.sleep(2.5)
                page.mouse.move(320, 480)
                page.mouse.move(520, 620, steps=15)
                time.sleep(1.5)
                page.locator("button:has-text('Vote & Unlock RM 0.10')").first.click()
                time.sleep(4.5)
                page.click("text=Simulate Headless Click-Farm Attack")
                time.sleep(4.5)
                page.click("text=Simulate Randomized Playwright Bot")
                time.sleep(3.0)

            # Scene 6: 1-Line PetFinder Widget + Science & $0.35/1k MAU Costs
            def act6(page, url, dur):
                page.goto(url, wait_until="networkidle")
                page.wait_for_selector("text=Pawpularity Appeal Score", timeout=25000)
                page.click("button:has-text('PetFinder Widget')")
                page.wait_for_selector("text=Drop-In PetFinder.my Add-On Simulator", timeout=10000)
                time.sleep(4.0)
                page.click("text=RM 45 · Vaccination")
                time.sleep(3.0)
                page.click("button:has-text('Science & Costs')")
                page.wait_for_selector("text=Operating Cost & Fundraising Unit Economics", timeout=10000)
                time.sleep(4.5)
                page.evaluate("window.scrollTo({top: 420, behavior: 'smooth'})")
                time.sleep(5.5)

            acts = [act1, act2, act3, act4, act5, act6]
            for sc, fn in zip(SCENES, acts):
                seg_mp4s.append(record_scene(browser, base_url, sc["id"], durations[sc["id"]], fn))

            browser.close()
    finally:
        srv.terminate()
        srv.wait()

    # Concatenate all 6 segments cleanly into final <=3:00 walkthrough MP4
    concat_list = SEG_DIR / "concat.txt"
    concat_list.write_text("\n".join(f"file '{p.resolve()}'" for p in seg_mp4s))
    final_mp4 = VID / "pawfund_demo_walkthrough.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c", "copy", str(final_mp4)
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    final_dur = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(final_mp4)
    ]).decode().strip())
    sz_mb = final_mp4.stat().st_size / (1024 * 1024)
    print(f"\n[FINAL VIDEO] {final_mp4} | duration={final_dur:.1f}s (must be <=180s) | size={sz_mb:.2f} MB")
    assert final_dur <= 180.0, f"Video too long: {final_dur}s!"


if __name__ == "__main__":
    main()
