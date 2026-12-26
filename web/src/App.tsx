import React, { useEffect, useState } from "react";
import {
  BarChart3,
  Camera,
  Code2,
  Flame,
  HeartHandshake,
  PawPrint,
  Sparkles,
} from "lucide-react";
import { ModelAClsBundle, ModelARegBundle } from "./ml/modelA";
import { RescuePetRecord } from "./ml/modelB";
import { ModelCAntiBotBundle } from "./ml/modelC";
import { StudioAndTwinTab } from "./components/StudioAndTwinTab";
import { CarePoolShelterTab, LedgerEntry } from "./components/CarePoolShelterTab";
import { PawBattleTab } from "./components/PawBattleTab";
import { WidgetSimulatorTab } from "./components/WidgetSimulatorTab";
import { ScienceEconomicsTab, ScienceReports } from "./components/ScienceEconomicsTab";

type TabKey = "studio" | "carepool" | "battle" | "widget" | "science";

const INITIAL_LEDGER: LedgerEntry[] = [
  {
    id: "seed-1",
    ts: "Demo Seed",
    source: "Premium Studio Pack (RM 9)",
    petName: "High-Urgency Rescue Twin",
    grossMyr: 9.0,
    shelterMyr: 7.65,
    platformMyr: 1.35,
    channel: "Simulated FPX / DuitNow",
  },
  {
    id: "seed-2",
    ts: "Demo Seed",
    source: "Rescue Twin Vet Boost (RM 25)",
    petName: "Senior Rescuer CarePool",
    grossMyr: 25.0,
    shelterMyr: 21.25,
    platformMyr: 3.75,
    channel: "Simulated Card",
  },
  {
    id: "seed-3",
    ts: "Demo Seed",
    source: "Daily Paw Battle (10 verified votes)",
    petName: "Priority Shelter Pool",
    grossMyr: 1.0,
    shelterMyr: 0.85,
    platformMyr: 0.15,
    channel: "Simulated Sponsor Pool",
  },
];

export default function App() {
  const [tab, setTab] = useState<TabKey>("studio");
  const [clsModel, setClsModel] = useState<ModelAClsBundle | null>(null);
  const [regModel, setRegModel] = useState<ModelARegBundle | null>(null);
  const [antiBotModel, setAntiBotModel] = useState<ModelCAntiBotBundle | null>(null);
  const [labels, setLabels] = useState<{ breeds: Record<string, string>; states: Record<string, string> }>({
    breeds: {},
    states: {},
  });
  const [catalog, setCatalog] = useState<RescuePetRecord[]>([]);
  const [reports, setReports] = useState<ScienceReports | null>(null);
  const [loadErr, setLoadErr] = useState<string | null>(null);
  const [ledger, setLedger] = useState<LedgerEntry[]>(INITIAL_LEDGER);

  useEffect(() => {
    const resolveAsset = (p: string) => new URL(p.replace(/^\/+/, ""), document.baseURI).href;
    Promise.all([
      fetch(resolveAsset("models/model_a_slow_cls.json")).then((r) => r.json()),
      fetch(resolveAsset("models/model_a_speed_reg.json")).then((r) => r.json()),
      fetch(resolveAsset("models/model_c_antibot.json")).then((r) => r.json()),
      fetch(resolveAsset("models/labels.json")).then((r) => r.json()),
      fetch(resolveAsset("models/rescue_catalog.json")).then((r) => r.json()),
      fetch(resolveAsset("models/science_reports.json")).then((r) => r.json()),
    ])
      .then(([cls, reg, ab, lbl, cat, rep]) => {
        setClsModel(cls);
        setRegModel(reg);
        setAntiBotModel(ab);
        setLabels(lbl);
        setCatalog(
          (cat as RescuePetRecord[]).map((rec) => ({
            ...rec,
            thumb: resolveAsset(rec.thumb),
          }))
        );
        setReports(rep);
      })
      .catch((e) => setLoadErr(String(e)));
  }, []);

  const handleDonate = (entry: { source: string; petName: string; grossMyr: number; channel: string }) => {
    const shelterMyr = Math.round(entry.grossMyr * 0.85 * 100) / 100;
    const platformMyr = Math.round((entry.grossMyr - shelterMyr) * 100) / 100;
    const now = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    setLedger((prev) => [
      {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        ts: now,
        source: entry.source,
        petName: entry.petName,
        grossMyr: entry.grossMyr,
        shelterMyr,
        platformMyr,
        channel: entry.channel,
      },
      ...prev.slice(0, 29),
    ]);
  };

  const totalMyr = ledger.reduce((s, r) => s + r.grossMyr, 0);
  const shelterMyr = ledger.reduce((s, r) => s + r.shelterMyr, 0);
  const platformMyr = ledger.reduce((s, r) => s + r.platformMyr, 0);

  const navItems: { key: TabKey; label: string; sub: string; icon: React.ReactNode }[] = [
    { key: "studio", label: "Studio & Rescue Twin", sub: "In-Browser ONNX · RM 9 Pack", icon: <Camera className="h-4 w-4" /> },
    { key: "carepool", label: "CarePool & Shelter", sub: "Model A Urgency · 9.6KB JS", icon: <HeartHandshake className="h-4 w-4" /> },
    { key: "battle", label: "Daily Paw Battle", sub: "Sponsor Loop · Anti-Bot", icon: <Flame className="h-4 w-4" /> },
    { key: "widget", label: "PetFinder Widget", sub: "1-Line Drop-In Add-On", icon: <Code2 className="h-4 w-4" /> },
    { key: "science", label: "Science & Costs", sub: "Validation · $0.35/1k MAU", icon: <BarChart3 className="h-4 w-4" /> },
  ];

  return (
    <div className="min-h-screen bg-[#FAF7F2] text-[#1C241E]">
      {/* Sticky Header + Live Impact Ticker */}
      <header className="sticky top-0 z-30 border-b border-[#E7E1D6] bg-[#FAF7F2]/92 backdrop-blur-md">
        <div className="mx-auto max-w-7xl px-4 py-3 sm:px-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#1B4332] text-white shadow-xs">
                <PawPrint className="h-5 w-5" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h1 className="text-lg font-bold tracking-tight text-[#1B4332]">PawFund Studio &amp; CarePool</h1>
                  <span className="hidden rounded-full bg-[#D96B43]/15 px-2 py-0.5 text-[10px] font-bold uppercase tracking-wide text-[#B54C26] sm:inline-block">
                    PetFinder.my · AI Fur Good
                  </span>
                </div>
                <p className="text-[11px] text-[#5B685E]">
                  Client-side ML fundraising engine turning everyday pet photos into sustained shelter &amp; platform care
                </p>
              </div>
            </div>

            {/* Live Simulated Money Flow Bar */}
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <div className="rounded-xl border border-[#DCE6DF] bg-white px-3 py-1.5">
                <span className="text-[10px] text-[#5B685E]">Simulated Pool</span>
                <p className="font-mono-num font-bold text-[#1B4332]">
                  RM {totalMyr.toFixed(2)}{" "}
                  <span className="font-normal text-[#6B756D]">(${(totalMyr / 4.45).toFixed(2)})</span>
                </p>
              </div>
              <div className="hidden rounded-xl border border-[#DCE6DF] bg-white px-3 py-1.5 md:block">
                <span className="text-[10px] text-[#5B685E]">Split (85% Rescuer / 15% Ops)</span>
                <p className="font-mono-num font-semibold text-[#2D6A4F]">
                  RM {shelterMyr.toFixed(2)} / RM {platformMyr.toFixed(2)}
                </p>
              </div>
              <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-1.5">
                <span className="flex items-center gap-1 text-[10px] font-semibold text-emerald-800">
                  <Sparkles className="h-3 w-3" /> Server GPU Bill
                </span>
                <p className="font-mono-num font-bold text-emerald-900">$0.0000</p>
              </div>
            </div>
          </div>

          {/* Tab Navigation */}
          <nav className="mt-3 flex gap-1.5 overflow-x-auto pb-0.5">
            {navItems.map((item) => {
              const active = tab === item.key;
              return (
                <button
                  key={item.key}
                  onClick={() => setTab(item.key)}
                  className={`flex shrink-0 items-center gap-2 rounded-xl px-3.5 py-2 text-left transition ${
                    active
                      ? "bg-[#1B4332] text-white shadow-xs"
                      : "bg-white/80 text-[#3C4940] ring-1 ring-[#E7E1D6] hover:bg-white"
                  }`}
                >
                  {item.icon}
                  <div>
                    <div className="text-xs font-bold leading-tight">{item.label}</div>
                    <div className={`text-[10px] leading-tight ${active ? "text-[#B7E4C7]" : "text-[#6B756D]"}`}>
                      {item.sub}
                    </div>
                  </div>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {loadErr ? (
          <div className="rounded-2xl border border-red-200 bg-red-50 p-6 text-sm text-red-900">
            Error loading client-side model assets: {loadErr}
          </div>
        ) : !clsModel || !regModel || !antiBotModel || !reports ? (
          <div className="flex flex-col items-center justify-center py-20 text-center">
            <div className="h-9 w-9 animate-spin rounded-full border-2 border-[#1B4332] border-t-transparent" />
            <p className="mt-3 text-sm font-semibold text-[#1B4332]">Loading local ML models &amp; rescue catalog...</p>
          </div>
        ) : (
          <>
            {tab === "studio" && <StudioAndTwinTab catalog={catalog} onDonate={handleDonate} />}
            {tab === "carepool" && (
              <CarePoolShelterTab
                clsModel={clsModel}
                regModel={regModel}
                labels={labels}
                catalog={catalog}
                ledger={ledger}
                onDonate={handleDonate}
              />
            )}
            {tab === "battle" && (
              <PawBattleTab catalog={catalog} antiBotModel={antiBotModel} onDonate={handleDonate} />
            )}
            {tab === "widget" && <WidgetSimulatorTab catalog={catalog} onDonate={handleDonate} />}
            {tab === "science" && <ScienceEconomicsTab reports={reports} />}
          </>
        )}
      </main>

      <footer className="mt-10 border-t border-[#E7E1D6] bg-white/70 py-6 text-center text-xs text-[#5B685E]">
        <div className="mx-auto max-w-7xl px-4">
          <p className="font-medium text-[#1C241E]">
            PawFund Studio &amp; CarePool — Open-Source Submission for PetFinder.my AI Fur Good (MIT / Apache-2.0)
          </p>
          <p className="mt-1 text-[11px]">
            Demo rescue pet photos &amp; attributes credited to PetFinder.my Kaggle starter datasets • Zero live
            scraping • All payment &amp; sponsor hooks are simulated for judging safety.
          </p>
        </div>
      </footer>
    </div>
  );
}
