import React, { useMemo, useState } from "react";
import { AlertTriangle, Calculator, HeartHandshake, Sliders, Zap } from "lucide-react";
import {
  ModelAClsBundle,
  ModelARegBundle,
  PetProfileInput,
  predictModelA,
} from "../ml/modelA";
import { RescuePetRecord } from "../ml/modelB";

export interface LedgerEntry {
  id: string;
  ts: string;
  source: string;
  petName: string;
  grossMyr: number;
  shelterMyr: number;
  platformMyr: number;
  channel: string;
}

interface Props {
  clsModel: ModelAClsBundle;
  regModel: ModelARegBundle;
  labels: { breeds: Record<string, string>; states: Record<string, string> };
  catalog: RescuePetRecord[];
  ledger: LedgerEntry[];
  onDonate: (entry: { source: string; petName: string; grossMyr: number; channel: string }) => void;
}

const DEFAULT_PET: PetProfileInput = {
  type: 1,
  name: "Kopi",
  ageMonths: 24,
  breed1: 307, // Mixed Breed
  breed2: 0,
  gender: 1,
  color1: 1, // Black
  color2: 2,
  color3: 0,
  maturitySize: 2,
  furLength: 1,
  vaccinated: 2, // No
  dewormed: 2,
  sterilized: 2,
  health: 2, // Minor injury
  quantity: 1,
  fee: 0,
  state: 41326, // Selangor
  photoAmt: 1,
  videoAmt: 0,
  description:
    "Rescued stray dog found near Klang industrial area with a minor leg wound. Gentle with volunteers, needs vet dressing and vaccination while waiting for a home.",
};

export const CarePoolShelterTab: React.FC<Props> = ({
  clsModel,
  regModel,
  labels,
  catalog,
  ledger,
  onDonate,
}) => {
  const [form, setForm] = useState<PetProfileInput>(DEFAULT_PET);
  const [speciesFilter, setSpeciesFilter] = useState<"all" | "1" | "2">("all");
  const [fundedByPet, setFundedByPet] = useState<Record<string, number>>({});

  const pred = useMemo(() => predictModelA(form, clsModel, regModel), [form, clsModel, regModel]);

  // What-if intervention simulation: add 4 photos + complete medical care
  const whatIfPred = useMemo(() => {
    const improved: PetProfileInput = {
      ...form,
      photoAmt: Math.max(5, form.photoAmt),
      vaccinated: 1,
      dewormed: 1,
      sterilized: 1,
    };
    return predictModelA(improved, clsModel, regModel);
  }, [form, clsModel, regModel]);

  const sortedCatalog = useMemo(() => {
    return catalog
      .filter((p) => speciesFilter === "all" || String(p.type) === speciesFilter)
      .sort((a, b) => b.modelA.slowAdoptionProb - a.modelA.slowAdoptionProb);
  }, [catalog, speciesFilter]);

  const topStates = [
    ["41326", "Selangor"],
    ["41401", "Kuala Lumpur"],
    ["41327", "Pulau Pinang"],
    ["41336", "Johor"],
    ["41330", "Perak"],
    ["41324", "Melaka"],
    ["41332", "Negeri Sembilan"],
    ["41342", "Sarawak"],
    ["41345", "Sabah"],
  ];

  const commonBreeds =
    form.type === 1
      ? [
          [307, "Mixed Breed"],
          [109, "Golden Retriever"],
          [141, "Labrador Retriever"],
          [179, "Poodle"],
          [205, "Shih Tzu"],
          [218, "Terrier"],
          [78, "Doberman Pinscher"],
        ]
      : [
          [266, "Domestic Short Hair"],
          [265, "Domestic Medium Hair"],
          [264, "Domestic Long Hair"],
          [292, "Siamese"],
          [285, "Persian"],
          [299, "Tabby"],
        ];

  const tierStyle = {
    CRITICAL: "bg-red-100 text-red-900 border-red-300",
    HIGH: "bg-amber-100 text-amber-900 border-amber-300",
    MODERATE: "bg-sky-100 text-sky-900 border-sky-300",
    LOW: "bg-emerald-100 text-emerald-900 border-emerald-300",
  }[pred.urgencyTier];

  return (
    <div className="space-y-6">
      {/* Top: Brand-New Unseen Pet Intake Scorer (Live Model A Browser JS Inference) */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="paper-card rounded-2xl p-5 lg:col-span-7">
          <div className="mb-4 flex items-center justify-between gap-2">
            <div>
              <h2 className="flex items-center gap-2 text-lg font-bold text-[#1B4332]">
                <Calculator className="h-5 w-5" /> Shelter Intake & CarePool Urgency Scorer
              </h2>
              <p className="text-xs text-[#5B685E]">
                Test Model A (9.6 KB gzipped LightGBM + Subgroup-Aware Platt Calibration) on any brand-new unseen pet profile
              </p>
            </div>
            <span className="font-mono-num rounded-full bg-[#E8F3EC] px-2.5 py-1 text-[11px] font-semibold text-[#1B4332]">
              {pred.inferenceMs} ms · 54 features
            </span>
          </div>

          <div className="grid gap-3 sm:grid-cols-3">
            <label className="text-xs">
              <span className="font-semibold text-[#3C4940]">Species</span>
              <select
                value={form.type}
                onChange={(e) => {
                  const t = Number(e.target.value);
                  setForm({ ...form, type: t, breed1: t === 1 ? 307 : 266 });
                }}
                className="mt-1 w-full rounded-lg border border-[#DCD5C8] bg-[#FAF7F2] px-2.5 py-2 text-xs"
              >
                <option value={1}>Dog</option>
                <option value={2}>Cat</option>
              </select>
            </label>

            <label className="text-xs">
              <span className="font-semibold text-[#3C4940]">Breed</span>
              <select
                value={form.breed1}
                onChange={(e) => setForm({ ...form, breed1: Number(e.target.value) })}
                className="mt-1 w-full rounded-lg border border-[#DCD5C8] bg-[#FAF7F2] px-2.5 py-2 text-xs"
              >
                {commonBreeds.map(([id, name]) => (
                  <option key={id} value={id}>
                    {name}
                  </option>
                ))}
              </select>
            </label>

            <label className="text-xs">
              <span className="font-semibold text-[#3C4940]">State (Malaysia)</span>
              <select
                value={form.state}
                onChange={(e) => setForm({ ...form, state: Number(e.target.value) })}
                className="mt-1 w-full rounded-lg border border-[#DCD5C8] bg-[#FAF7F2] px-2.5 py-2 text-xs"
              >
                {topStates.map(([id, name]) => (
                  <option key={id} value={id}>
                    {labels.states[id] || name}
                  </option>
                ))}
              </select>
            </label>

            <label className="text-xs">
              <span className="flex justify-between font-semibold text-[#3C4940]">
                <span>Age (months)</span>
                <span className="font-mono-num">{form.ageMonths}m</span>
              </span>
              <input
                type="range"
                min={0}
                max={120}
                value={form.ageMonths}
                onChange={(e) => setForm({ ...form, ageMonths: Number(e.target.value) })}
                className="mt-2 w-full accent-[#1B4332]"
              />
            </label>

            <label className="text-xs">
              <span className="flex justify-between font-semibold text-[#3C4940]">
                <span>Photos Uploaded</span>
                <span className="font-mono-num">{form.photoAmt}</span>
              </span>
              <input
                type="range"
                min={0}
                max={12}
                value={form.photoAmt}
                onChange={(e) => setForm({ ...form, photoAmt: Number(e.target.value) })}
                className="mt-2 w-full accent-[#1B4332]"
              />
            </label>

            <label className="text-xs">
              <span className="font-semibold text-[#3C4940]">Health Condition</span>
              <select
                value={form.health}
                onChange={(e) => setForm({ ...form, health: Number(e.target.value) })}
                className="mt-1 w-full rounded-lg border border-[#DCD5C8] bg-[#FAF7F2] px-2.5 py-2 text-xs"
              >
                <option value={1}>Healthy</option>
                <option value={2}>Minor Injury</option>
                <option value={3}>Serious Injury</option>
              </select>
            </label>

            <label className="text-xs">
              <span className="font-semibold text-[#3C4940]">Vaccinated</span>
              <select
                value={form.vaccinated}
                onChange={(e) => setForm({ ...form, vaccinated: Number(e.target.value) })}
                className="mt-1 w-full rounded-lg border border-[#DCD5C8] bg-[#FAF7F2] px-2.5 py-2 text-xs"
              >
                <option value={1}>Yes</option>
                <option value={2}>No</option>
                <option value={3}>Not Sure</option>
              </select>
            </label>

            <label className="text-xs">
              <span className="font-semibold text-[#3C4940]">Sterilized</span>
              <select
                value={form.sterilized}
                onChange={(e) => setForm({ ...form, sterilized: Number(e.target.value) })}
                className="mt-1 w-full rounded-lg border border-[#DCD5C8] bg-[#FAF7F2] px-2.5 py-2 text-xs"
              >
                <option value={1}>Yes</option>
                <option value={2}>No</option>
                <option value={3}>Not Sure</option>
              </select>
            </label>

            <label className="text-xs">
              <span className="font-semibold text-[#3C4940]">Adoption Fee (RM)</span>
              <input
                type="number"
                min={0}
                max={1000}
                value={form.fee}
                onChange={(e) => setForm({ ...form, fee: Number(e.target.value) })}
                className="font-mono-num mt-1 w-full rounded-lg border border-[#DCD5C8] bg-[#FAF7F2] px-2.5 py-1.5 text-xs"
              />
            </label>
          </div>

          <label className="mt-3 block text-xs">
            <span className="font-semibold text-[#3C4940]">Rescuer Profile Description (Zero-API bilingual NLP features)</span>
            <textarea
              rows={2}
              value={form.description}
              onChange={(e) => setForm({ ...form, description: e.target.value })}
              className="mt-1 w-full rounded-lg border border-[#DCD5C8] bg-[#FAF7F2] px-3 py-2 text-xs"
            />
          </label>
        </div>

        {/* Right: Calibrated Output + What-If Counterfactual */}
        <div className="paper-card flex flex-col justify-between rounded-2xl p-5 lg:col-span-5">
          <div>
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wide text-[#5B685E]">
                Calibrated CarePool Priority
              </span>
              <span className={`rounded-full border px-2.5 py-0.5 text-[11px] font-bold ${tierStyle}`}>
                {pred.urgencyTier} PRIORITY
              </span>
            </div>

            <div className="mt-3 grid grid-cols-3 gap-2.5">
              <div className="rounded-xl bg-[#FAF7F2] p-3">
                <p className="text-[11px] text-[#5B685E]">P(Wait ≥100d)</p>
                <p className="font-mono-num mt-1 text-2xl font-bold text-[#1B4332]">
                  {(pred.slowAdoptionProb * 100).toFixed(1)}%
                </p>
              </div>
              <div className="rounded-xl bg-[#FAF7F2] p-3">
                <p className="text-[11px] text-[#5B685E]">Expected Care</p>
                <p className="font-mono-num mt-1 text-2xl font-bold text-[#1C241E]">{pred.expectedDays}d</p>
              </div>
              <div className="rounded-xl bg-[#FFF4EE] p-3">
                <p className="text-[11px] text-[#8E4326]">Care Gap Target</p>
                <p className="font-mono-num mt-1 text-xl font-bold text-[#B54C26]">RM {pred.careGapMyr}</p>
                <p className="font-mono-num text-[10px] text-[#8E4326]">(${pred.careGapUsd})</p>
              </div>
            </div>

            {pred.lowSampleWarning && (
              <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-300 bg-amber-50 p-2.5 text-[11px] text-amber-950">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                <span>
                  <strong>Honest uncertainty notice:</strong> Training data has only n=34 Serious Injury profiles (AUC
                  0.643). Subgroup Platt calibration removes under-prediction bias (0.000), and CarePool assigns a
                  CRITICAL medical priority floor.
                </span>
              </div>
            )}

            <div className="mt-4 space-y-1.5">
              <p className="text-[11px] font-semibold uppercase tracking-wide text-[#5B685E]">Key Drivers</p>
              {pred.drivers.map((d, i) => (
                <div key={i} className="flex items-start justify-between gap-2 rounded-lg bg-[#FAF7F2] px-2.5 py-1.5 text-xs">
                  <span className="font-semibold text-[#1C241E]">{d.label}</span>
                  <span className={d.impact === "risk" ? "text-right text-[#B54C26]" : "text-right text-[#2D6A4F]"}>
                    {d.detail}
                  </span>
                </div>
              ))}
            </div>
          </div>

          {/* What-if simulation */}
          <div className="mt-4 rounded-xl border border-[#1B4332]/20 bg-[#E8F3EC] p-3.5 text-xs">
            <div className="flex items-center gap-1.5 font-bold text-[#1B4332]">
              <Sliders className="h-3.5 w-3.5" />
              <span>Counterfactual What-If: Upload ≥5 Photos + Complete Vet Care</span>
            </div>
            <p className="mt-1 text-[#2A4C3B]">
              Predicted 100-day stagnation risk shifts from{" "}
              <strong className="font-mono-num">{(pred.slowAdoptionProb * 100).toFixed(1)}%</strong> →{" "}
              <strong className="font-mono-num">{(whatIfPred.slowAdoptionProb * 100).toFixed(1)}%</strong> (
              <span className="font-mono-num font-bold">
                {whatIfPred.slowAdoptionProb - pred.slowAdoptionProb >= 0 ? "+" : ""}
                {((whatIfPred.slowAdoptionProb - pred.slowAdoptionProb) * 100).toFixed(1)} pp
              </span>
              ), and remaining CarePool gap drops from{" "}
              <strong className="font-mono-num">RM {pred.careGapMyr}</strong> to{" "}
              <strong className="font-mono-num">RM {whatIfPred.careGapMyr}</strong>.
            </p>
          </div>
        </div>
      </div>

      {/* CarePool Priority Queue (48 Credited PetFinder.my Rescue Pets) */}
      <div className="paper-card rounded-2xl p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-lg font-bold text-[#1B4332]">
              <HeartHandshake className="h-5 w-5" /> Priority CarePool Queue (2.03× Long-Stay Targeting Lift)
            </h2>
            <p className="text-xs text-[#5B685E]">
              Top 20% ML-ranked pets capture 40.6% of all 100+ day rescues vs 28.0% random — preventing fast-adopted
              puppies from absorbing shelter vet funds.
            </p>
          </div>
          <div className="flex gap-1.5 rounded-xl bg-[#FAF7F2] p-1 text-xs">
            {(["all", "1", "2"] as const).map((f) => (
              <button
                key={f}
                onClick={() => setSpeciesFilter(f)}
                className={`rounded-lg px-3 py-1.5 font-semibold transition ${
                  speciesFilter === f ? "bg-[#1B4332] text-white" : "text-[#5B685E] hover:text-[#1C241E]"
                }`}
              >
                {f === "all" ? `All (${catalog.length})` : f === "1" ? "Dogs" : "Cats"}
              </button>
            ))}
          </div>
        </div>

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {sortedCatalog.slice(0, 12).map((pet) => {
            const raised = (fundedByPet[pet.petId] || 0) + Math.round(pet.modelA.careGapMyr * 0.28);
            const pct = Math.min(100, Math.round((raised / Math.max(1, pet.modelA.careGapMyr)) * 100));
            return (
              <div key={pet.petId} className="flex flex-col overflow-hidden rounded-xl border border-[#E7E1D6] bg-[#FAF7F2]">
                <div className="relative aspect-[4/3]">
                  <img src={pet.thumb} alt={pet.name} className="h-full w-full object-cover" />
                  <span className="font-mono-num absolute right-2 top-2 rounded-full bg-[#D96B43] px-2 py-0.5 text-[10px] font-bold text-white">
                    {Math.round(pet.modelA.slowAdoptionProb * 100)}% risk
                  </span>
                </div>
                <div className="flex flex-1 flex-col p-3 text-xs">
                  <div className="flex justify-between font-bold text-[#1C241E]">
                    <span className="truncate">{pet.name}</span>
                    <span className="font-mono-num text-[#5B685E]">{pet.ageMonths}m</span>
                  </div>
                  <p className="truncate text-[11px] text-[#5B685E]">
                    {pet.breedName} · {pet.stateName}
                  </p>
                  <div className="mt-2.5">
                    <div className="flex justify-between text-[10px]">
                      <span className="font-mono-num font-semibold text-[#1B4332]">RM {raised}</span>
                      <span className="font-mono-num text-[#6B756D]">goal RM {pet.modelA.careGapMyr}</span>
                    </div>
                    <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-[#E3DDD1]">
                      <div className="h-full rounded-full bg-[#2D6A4F]" style={{ width: `${pct}%` }} />
                    </div>
                  </div>
                  <button
                    onClick={() => {
                      setFundedByPet((prev) => ({ ...prev, [pet.petId]: (prev[pet.petId] || 0) + 15 }));
                      onDonate({
                        source: "CarePool Direct Micro-Grant",
                        petName: `${pet.name} (${pet.stateName})`,
                        grossMyr: 15,
                        channel: "Simulated FPX / Card",
                      });
                    }}
                    className="mt-3 inline-flex items-center justify-center gap-1 rounded-lg bg-[#1B4332] py-1.5 text-[11px] font-semibold text-white hover:bg-[#133225]"
                  >
                    <Zap className="h-3 w-3" /> Boost CarePool +RM 15
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Live Transparent Rescuer & Platform Payout Ledger */}
      <div className="paper-card rounded-2xl p-5">
        <h3 className="text-base font-bold text-[#1B4332]">Live Simulated CarePool Payout Ledger (85% Rescuer / 15% PetFinder.my)</h3>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[#E7E1D6] text-[11px] uppercase text-[#6B756D]">
                <th className="py-2 pr-3">Time</th>
                <th className="py-2 pr-3">Source</th>
                <th className="py-2 pr-3">Beneficiary Pet</th>
                <th className="py-2 pr-3">Channel</th>
                <th className="py-2 pr-3 text-right">Gross (RM)</th>
                <th className="py-2 pr-3 text-right">Rescuer 85%</th>
                <th className="py-2 text-right">PetFinder 15%</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F0EBE1]">
              {ledger.map((row) => (
                <tr key={row.id}>
                  <td className="font-mono-num py-2 pr-3 text-[#6B756D]">{row.ts}</td>
                  <td className="py-2 pr-3 font-medium">{row.source}</td>
                  <td className="py-2 pr-3">{row.petName}</td>
                  <td className="py-2 pr-3 text-[#5B685E]">{row.channel}</td>
                  <td className="font-mono-num py-2 pr-3 text-right font-semibold">RM {row.grossMyr.toFixed(2)}</td>
                  <td className="font-mono-num py-2 pr-3 text-right font-semibold text-[#1B4332]">
                    RM {row.shelterMyr.toFixed(2)}
                  </td>
                  <td className="font-mono-num py-2 text-right text-[#B54C26]">RM {row.platformMyr.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
