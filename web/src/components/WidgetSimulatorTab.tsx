import React, { useEffect, useState } from "react";
import { Code2, Copy, Check, ExternalLink, Heart } from "lucide-react";
import { RescuePetRecord } from "../ml/modelB";

interface Props {
  catalog: RescuePetRecord[];
  onDonate: (entry: { source: string; petName: string; grossMyr: number; channel: string }) => void;
}

export const WidgetSimulatorTab: React.FC<Props> = ({ catalog, onDonate }) => {
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [copied, setCopied] = useState(false);
  const [widgetPledged, setWidgetPledged] = useState<number>(0);

  const pet = catalog[selectedIdx] || catalog[0];

  useEffect(() => {
    setWidgetPledged(0);
  }, [selectedIdx]);

  if (!pet) return null;

  const widgetBaseUrl =
    typeof window !== "undefined" &&
    window.location.hostname !== "127.0.0.1" &&
    window.location.hostname !== "localhost"
      ? new URL("pawfund-widget.js", document.baseURI).href
      : "https://lukaslabs.top/pawfund/pawfund-widget.js";

  const snippet = `<div
  data-pawfund-widget
  data-pet-id="${pet.petId}"
  data-pet-name="${pet.name}"
  data-species="${pet.type === 1 ? "dog" : "cat"}"
  data-age-months="${pet.ageMonths}"
  data-health="${pet.health}"
  data-photo-amt="${pet.photoAmt}"
  data-state="${pet.stateName}"
  data-slow-prob="${pet.modelA.slowAdoptionProb}"
  data-care-gap-myr="${pet.modelA.careGapMyr}"
></div>
<script src="${widgetBaseUrl}" defer></script>`;

  const handleCopy = () => {
    navigator.clipboard?.writeText(snippet);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const baseRaised = Math.round(pet.modelA.careGapMyr * 0.35) + widgetPledged;
  const pct = Math.min(100, Math.round((baseRaised / Math.max(1, pet.modelA.careGapMyr)) * 100));

  return (
    <div className="space-y-6">
      <div className="paper-card rounded-2xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-bold text-[#1B4332]">
              Drop-In PetFinder.my Add-On Simulator (1-Line &lt;script&gt; Embed)
            </h2>
            <p className="text-xs text-[#5B685E]">
              Demonstrated on our own self-hosted mock listing page using credited starter data (zero live PetFinder.my
              scraping). PetFinder.my engineers can embed CarePool on 230,000+ pet profiles in under 5 minutes.
            </p>
          </div>
          <select
            value={selectedIdx}
            onChange={(e) => setSelectedIdx(Number(e.target.value))}
            className="rounded-xl border border-[#DCD5C8] bg-[#FAF7F2] px-3 py-2 text-xs font-semibold text-[#1C241E]"
          >
            {catalog.slice(0, 15).map((p, idx) => (
              <option key={p.petId} value={idx}>
                {p.name} — {p.breedName} ({Math.round(p.modelA.slowAdoptionProb * 100)}% 100d+ risk)
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Simulated PetFinder Listing Card with Embedded PawFund Widget */}
        <div className="paper-card overflow-hidden rounded-2xl lg:col-span-7">
          <div className="flex items-center justify-between border-b border-[#E7E1D6] bg-[#F3EFE7] px-4 py-2.5 text-xs">
            <div className="flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-full bg-red-400" />
              <span className="h-2.5 w-2.5 rounded-full bg-amber-400" />
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" />
              <span className="font-mono-num ml-2 text-[#5B685E]">
                mock-adoption-listing.local/pet/{pet.petId} (Simulated Sandbox)
              </span>
            </div>
            <span className="text-[10px] font-semibold text-[#6B756D]">Zero Live Scraping</span>
          </div>

          <div className="p-5">
            <div className="flex flex-col gap-5 sm:flex-row">
              <img
                src={pet.thumb}
                alt={pet.name}
                className="h-44 w-44 shrink-0 rounded-xl object-cover shadow-xs"
              />
              <div className="flex-1">
                <div className="flex items-center gap-2">
                  <h3 className="text-xl font-bold text-[#1C241E]">{pet.name}</h3>
                  <span className="rounded-full bg-[#FAF7F2] px-2.5 py-0.5 text-xs font-medium text-[#4F5B52]">
                    {pet.type === 1 ? "Dog" : "Cat"} · {pet.ageMonths} months
                  </span>
                </div>
                <p className="mt-1 text-xs font-medium text-[#2D6A4F]">
                  {pet.breedName} · {pet.stateName}, Malaysia
                </p>
                <p className="mt-2 text-xs leading-relaxed text-[#4F5B52]">{pet.description}</p>
                <p className="mt-2 text-[10px] text-[#7D867F]">{pet.credit}</p>
              </div>
            </div>

            {/* THE EMBEDDED 1-LINE PAWFUND WIDGET */}
            <div className="mt-5 rounded-2xl border-2 border-[#1B4332]/25 bg-gradient-to-br from-[#F4FAF6] to-[#FFF8F4] p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="rounded-lg bg-[#1B4332] px-2 py-0.5 text-[10px] font-bold uppercase tracking-wide text-white">
                    PawFund Embedded Widget
                  </span>
                  <span className="font-mono-num text-xs font-bold text-[#B54C26]">
                    ML Care Alert: {Math.round(pet.modelA.slowAdoptionProb * 100)}% chance of 100+ day wait
                  </span>
                </div>
                <span className="font-mono-num text-[11px] text-[#5B685E]">
                  Est. {pet.modelA.expectedDays}d care · Pawpularity {pet.modelB.pawpularity}/100
                </span>
              </div>

              <p className="mt-2 text-xs text-[#2E3C33]">
                Can't adopt <strong>{pet.name}</strong> today? Sponsor a verified vet or meal micro-milestone —{" "}
                <strong>85% goes directly to {pet.name}'s rescuer</strong> and 15% keeps the welfare platform online.
              </p>

              <div className="mt-3">
                <div className="flex justify-between text-xs">
                  <span className="font-mono-num font-bold text-[#1B4332]">RM {baseRaised} funded</span>
                  <span className="font-mono-num text-[#5B685E]">
                    Care Gap Goal: RM {pet.modelA.careGapMyr} (${pet.modelA.careGapUsd})
                  </span>
                </div>
                <div className="mt-1 h-2 overflow-hidden rounded-full bg-[#DCE6DF]">
                  <div className="h-full rounded-full bg-[#1B4332] transition-all" style={{ width: `${pct}%` }} />
                </div>
              </div>

              <div className="mt-3 flex flex-wrap gap-2">
                {[
                  { myr: 10, label: "RM 10 · 2 Days Food" },
                  { myr: 25, label: "RM 25 · Deworm & Flea" },
                  { myr: 45, label: "RM 45 · Vaccination" },
                ].map((tier) => (
                  <button
                    key={tier.myr}
                    onClick={() => {
                      setWidgetPledged((p) => p + tier.myr);
                      onDonate({
                        source: `Embedded Listing Widget (${tier.label})`,
                        petName: `${pet.name} (${pet.stateName})`,
                        grossMyr: tier.myr,
                        channel: "Simulated Widget FPX / Card",
                      });
                    }}
                    className="inline-flex items-center gap-1 rounded-xl bg-[#1B4332] px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-[#D96B43]"
                  >
                    <Heart className="h-3 w-3" /> {tier.label}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Copyable 1-Line Integration Code */}
        <div className="paper-card flex flex-col justify-between rounded-2xl p-5 lg:col-span-5">
          <div>
            <div className="flex items-center justify-between">
              <h3 className="flex items-center gap-1.5 text-sm font-bold text-[#1B4332]">
                <Code2 className="h-4 w-4" /> Zero-Dependency Integration Snippet
              </h3>
              <button
                onClick={handleCopy}
                className="inline-flex items-center gap-1 rounded-lg border border-[#DCD5C8] bg-[#FAF7F2] px-2.5 py-1 text-xs font-semibold text-[#1C241E] hover:bg-[#EFEAE0]"
              >
                {copied ? <Check className="h-3.5 w-3.5 text-emerald-700" /> : <Copy className="h-3.5 w-3.5" />}
                {copied ? "Copied!" : "Copy HTML"}
              </button>
            </div>
            <p className="mt-1 text-xs text-[#5B685E]">
              Self-contained Shadow DOM widget (&lt;4 KB gzipped, served from Cloudflare Pages CDN). Zero CSS
              collisions, zero backend inference cost, works on any shelter website or PetFinder.my listing page.
            </p>
            <pre className="font-mono-num mt-3 whitespace-pre-wrap break-all rounded-xl bg-[#18221C] p-3.5 text-[11px] leading-relaxed text-[#D8F3DC]">
              {snippet}
            </pre>
          </div>

          <div className="mt-4 space-y-2 rounded-xl bg-[#FAF7F2] p-3.5 text-xs text-[#4F5B52]">
            <p className="font-bold text-[#1B4332]">Why Shelters &amp; PetFinder.my Can Actually Run This:</p>
            <ul className="list-disc space-y-1 pl-4">
              <li>No CRM or donor database migration required — works statelessly via data attributes.</li>
              <li>Payment webhook routes 85% to verified shelter/rescuer account and 15% to platform ops.</li>
              <li>Standalone script live at <code className="font-mono-num text-[#B54C26]">/pawfund-widget.js</code>.</li>
            </ul>
            <a
              href="./pawfund-widget.js"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 pt-1 font-semibold text-[#1B4332] underline"
            >
              Inspect live pawfund-widget.js source <ExternalLink className="h-3 w-3" />
            </a>
          </div>
        </div>
      </div>
    </div>
  );
};
