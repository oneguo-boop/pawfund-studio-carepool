import React, { useEffect, useRef, useState } from "react";
import { Activity, Bot, CheckCircle2, Flame, ShieldAlert, ShieldCheck, Trophy } from "lucide-react";
import { RescuePetRecord } from "../ml/modelB";
import {
  AntiBotDecision,
  BrowserTelemetryTracker,
  ModelCAntiBotBundle,
  SIMULATED_BOT_PROFILES,
  evaluateAntiBot,
} from "../ml/modelC";

interface Props {
  catalog: RescuePetRecord[];
  antiBotModel: ModelCAntiBotBundle;
  onDonate: (entry: { source: string; petName: string; grossMyr: number; channel: string }) => void;
}

export const PawBattleTab: React.FC<Props> = ({ catalog, antiBotModel, onDonate }) => {
  const trackerRef = useRef<BrowserTelemetryTracker>(new BrowserTelemetryTracker());
  const [pairIdx, setPairIdx] = useState<[number, number]>([0, 1]);
  const [streak, setStreak] = useState<number>(0);
  const [verifiedVotes, setVerifiedVotes] = useState<number>(0);
  const [blockedBots, setBlockedBots] = useState<number>(0);
  const [savedSponsorMyr, setSavedSponsorMyr] = useState<number>(0);
  const [lastDecision, setLastDecision] = useState<AntiBotDecision | null>(null);
  const [lastWinner, setLastWinner] = useState<string | null>(null);

  useEffect(() => {
    const t = trackerRef.current;
    const onMove = (e: MouseEvent) => t.recordPointer(e.clientX, e.clientY);
    const onScroll = () => t.recordScroll();
    const onVis = () => t.recordFocusBlur();
    window.addEventListener("mousemove", onMove, { passive: true });
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("blur", onVis);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("blur", onVis);
    };
  }, []);

  if (catalog.length < 2) return null;
  const petA = catalog[pairIdx[0] % catalog.length];
  const petB = catalog[pairIdx[1] % catalog.length];

  const nextPair = () => {
    const n = catalog.length;
    const a = (pairIdx[0] + 2) % n;
    const b = (pairIdx[1] + 3) % n === a ? (a + 1) % n : (pairIdx[1] + 3) % n;
    setPairIdx([a, b]);
  };

  const handleVote = (chosen: RescuePetRecord) => {
    const tel = trackerRef.current.recordVoteAction();
    const decision = evaluateAntiBot(tel, antiBotModel);
    setLastDecision(decision);
    if (decision.allowed) {
      setVerifiedVotes((v) => v + 1);
      setStreak((s) => s + 1);
      // Route the RM 0.10 sponsor match to whichever pet in the pair has HIGHER Model A slow-adoption urgency!
      const beneficiary =
        petA.modelA.slowAdoptionProb >= petB.modelA.slowAdoptionProb ? petA : petB;
      setLastWinner(
        `Verified human vote for ${chosen.name}! Sponsor unlocked RM 0.10 -> ${beneficiary.name} (higher CarePool urgency: ${Math.round(
          beneficiary.modelA.slowAdoptionProb * 100
        )}% 100d+ risk).`
      );
      onDonate({
        source: "Daily Paw Battle Sponsor Match",
        petName: `${beneficiary.name} (${beneficiary.stateName})`,
        grossMyr: 0.1,
        channel: "Simulated Brand Sponsor Pool",
      });
      nextPair();
    } else {
      setBlockedBots((b) => b + 1);
      setSavedSponsorMyr((m) => Math.round((m + 0.1) * 100) / 100);
      setLastWinner("Vote held by Anti-Bot Sponsor Guard — RM 0.00 sponsor budget released.");
    }
  };

  const simulateBotAttack = (kind: "headless_burst" | "playwright_jitter") => {
    const profile = SIMULATED_BOT_PROFILES[kind];
    const decision = evaluateAntiBot(profile, antiBotModel);
    setLastDecision(decision);
    if (!decision.allowed) {
      setBlockedBots((b) => b + 10);
      setSavedSponsorMyr((m) => Math.round((m + 1.0) * 100) / 100);
      setLastWinner(
        `Simulated 10-vote ${kind === "headless_burst" ? "Headless Click-Farm" : "Playwright Jitter Bot"} attack BLOCKED (bot score ${(
          decision.botProbability * 100
        ).toFixed(1)}% >= threshold ${(decision.threshold * 100).toFixed(1)}%). RM 1.00 sponsor pool protected!`
      );
    }
  };

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-[#1B4332] bg-gradient-to-r from-[#1B4332] to-[#285943] p-5 text-white shadow-sm">
        <div>
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#B7E4C7]">
            <Flame className="h-4 w-4 text-[#F4A261]" /> Community Engagement Loop · Zero Donor Fatigue
          </div>
          <h2 className="mt-1 text-xl font-bold">Daily Paw Battle — Play 30 Seconds, Unlock Real Sponsor Meals</h2>
          <p className="mt-1 max-w-2xl text-xs text-[#D8F3DC]">
            Users compare rescue photos in fun daily rounds. Each <strong>Model C human-verified vote</strong> releases
            a simulated RM 0.10 ($0.022) pet-brand sponsor pledge directly to the higher-urgency pet's CarePool — while
            crowdsourced pairwise preferences continuously improve Pawpularity rankings!
          </p>
        </div>
        <div className="flex gap-3">
          <div className="rounded-xl bg-white/10 px-4 py-2 text-center backdrop-blur-sm">
            <p className="text-[10px] uppercase text-[#B7E4C7]">Human Streak</p>
            <p className="font-mono-num flex items-center justify-center gap-1 text-xl font-bold">
              {streak} <Flame className="h-4 w-4 text-[#F4A261]" />
            </p>
          </div>
          <div className="rounded-xl bg-white/10 px-4 py-2 text-center backdrop-blur-sm">
            <p className="text-[10px] uppercase text-[#B7E4C7]">Sponsor Unlocked</p>
            <p className="font-mono-num text-xl font-bold">RM {(verifiedVotes * 0.1).toFixed(2)}</p>
          </div>
          <div className="rounded-xl bg-[#D96B43]/30 px-4 py-2 text-center backdrop-blur-sm">
            <p className="text-[10px] uppercase text-[#FFD6C4]">Bot Drain Blocked</p>
            <p className="font-mono-num text-xl font-bold">{blockedBots} (RM {savedSponsorMyr.toFixed(2)})</p>
          </div>
        </div>
      </div>

      {/* Main Arena + Live Model C Anti-Bot Inspector */}
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Pairwise Battle Cards */}
        <div className="paper-card rounded-2xl p-5 lg:col-span-8">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="flex items-center gap-2 text-base font-bold text-[#1B4332]">
              <Trophy className="h-4 w-4 text-[#E09F3E]" /> Which rescue photo makes you stop scrolling?
            </h3>
            <span className="text-xs text-[#5B685E]">Tap either card to unlock +RM 0.10 sponsor pledge</span>
          </div>

          {/* Invisible Honeypot Trap (only bots touch this hidden DOM control) */}
          <button
            type="button"
            tabIndex={-1}
            aria-hidden="true"
            onClick={() => trackerRef.current.recordHoneypot()}
            className="sr-only"
          >
            Claim instant free bonus
          </button>

          <div className="grid gap-4 sm:grid-cols-2">
            {[petA, petB].map((pet) => (
              <button
                key={pet.petId}
                onClick={() => handleVote(pet)}
                className="group overflow-hidden rounded-2xl border-2 border-[#E7E1D6] bg-[#FAF7F2] text-left transition hover:-translate-y-0.5 hover:border-[#D96B43] hover:shadow-md"
              >
                <div className="relative aspect-square overflow-hidden">
                  <img
                    src={pet.thumb}
                    alt={pet.name}
                    className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
                  />
                  <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/75 via-black/25 to-transparent p-3 text-white">
                    <div className="flex items-baseline justify-between">
                      <span className="text-lg font-bold">{pet.name}</span>
                      <span className="font-mono-num rounded-full bg-white/20 px-2 py-0.5 text-[11px] backdrop-blur-xs">
                        Pawpularity {pet.modelB.pawpularity}
                      </span>
                    </div>
                    <p className="text-xs text-white/85">
                      {pet.breedName} · {pet.ageMonths}m · {pet.stateName}
                    </p>
                  </div>
                </div>
                <div className="flex items-center justify-between px-3.5 py-2.5 text-xs">
                  <span className="font-mono-num font-semibold text-[#B54C26]">
                    {Math.round(pet.modelA.slowAdoptionProb * 100)}% 100d+ risk
                  </span>
                  <span className="font-semibold text-[#1B4332] group-hover:text-[#D96B43]">
                    Vote & Unlock RM 0.10 →
                  </span>
                </div>
              </button>
            ))}
          </div>

          {lastWinner && (
            <div className="mt-4 flex items-center gap-2 rounded-xl border border-[#E7E1D6] bg-[#FAF7F2] px-3.5 py-2.5 text-xs text-[#1C241E]">
              <CheckCircle2 className="h-4 w-4 shrink-0 text-[#1B4332]" />
              <span>{lastWinner}</span>
            </div>
          )}
        </div>

        {/* Live Model C Anti-Bot Guard Telemetry Inspector */}
        <div className="paper-card flex flex-col justify-between rounded-2xl p-5 lg:col-span-4">
          <div>
            <div className="flex items-center justify-between">
              <h3 className="flex items-center gap-1.5 text-sm font-bold text-[#1B4332]">
                <Activity className="h-4 w-4" /> Model C: Live Anti-Bot Guard
              </h3>
              <span className="font-mono-num rounded bg-[#FAF7F2] px-2 py-0.5 text-[10px] font-semibold text-[#5B685E]">
                8.7 KB LightGBM
              </span>
            </div>
            <p className="mt-1 text-xs text-[#5B685E]">
              Scores every vote in &lt;0.2 ms before releasing brand sponsor funds. Protects against headless scripts,
              Playwright jitter bots &amp; macro click-farms.
            </p>

            {/* Verdict Badge */}
            <div
              className={`mt-4 rounded-xl border p-3.5 ${
                !lastDecision
                  ? "border-[#E7E1D6] bg-[#FAF7F2] text-[#4F5B52]"
                  : lastDecision.allowed
                  ? "border-emerald-300 bg-emerald-50 text-emerald-950"
                  : "border-red-300 bg-red-50 text-red-950"
              }`}
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-1.5 text-xs font-bold">
                  {!lastDecision ? (
                    <span>Cast a vote or simulate a bot below</span>
                  ) : lastDecision.allowed ? (
                    <>
                      <ShieldCheck className="h-4 w-4 text-emerald-600" />
                      <span>HUMAN VERIFIED — Sponsor Released</span>
                    </>
                  ) : (
                    <>
                      <ShieldAlert className="h-4 w-4 text-red-600" />
                      <span>BOT BLOCKED — Pool Protected</span>
                    </>
                  )}
                </div>
              </div>
              {lastDecision && (
                <div className="font-mono-num mt-2 grid grid-cols-2 gap-1.5 text-[11px]">
                  <div>Bot Prob: {(lastDecision.botProbability * 100).toFixed(1)}%</div>
                  <div>Threshold: {(lastDecision.threshold * 100).toFixed(1)}%</div>
                  <div>Mean Gap: {lastDecision.telemetry.inter_click_mean_ms} ms</div>
                  <div>Timing CV: {lastDecision.telemetry.inter_click_cv}</div>
                  <div>Linearity: {lastDecision.telemetry.pointer_path_linearity}</div>
                  <div>Entropy: {lastDecision.telemetry.timing_entropy} bits</div>
                  <div>Speed CV: {lastDecision.telemetry.pointer_speed_cv}</div>
                  <div>IP Vel/1h: {lastDecision.telemetry.session_ip_velocity_1h}</div>
                </div>
              )}
            </div>
          </div>

          {/* Judge Test Buttons: Fire Synthetic Bot Attacks Live! */}
          <div className="mt-5 space-y-2 border-t border-[#E7E1D6] pt-4">
            <p className="text-[11px] font-semibold uppercase tracking-wide text-[#5B685E]">
              Judge Live Abuse Stress-Test
            </p>
            <button
              onClick={() => simulateBotAttack("headless_burst")}
              className="flex w-full items-center justify-center gap-1.5 rounded-xl border border-red-300 bg-red-50 px-3 py-2 text-xs font-semibold text-red-900 transition hover:bg-red-100"
            >
              <Bot className="h-4 w-4" /> Simulate Headless Click-Farm Attack
            </button>
            <button
              onClick={() => simulateBotAttack("playwright_jitter")}
              className="flex w-full items-center justify-center gap-1.5 rounded-xl border border-amber-300 bg-amber-50 px-3 py-2 text-xs font-semibold text-amber-950 transition hover:bg-amber-100"
            >
              <Bot className="h-4 w-4" /> Simulate Randomized Playwright Bot
            </button>
            <p className="text-[10px] text-[#6B756D]">
              In production, Model C pairs with Cloudflare Turnstile + daily per-device sponsor cap (max RM 1.00/day)
              so even stealth residential-proxy Sybils have hard bounded impact.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
