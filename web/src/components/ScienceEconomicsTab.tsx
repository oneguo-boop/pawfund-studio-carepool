import React, { useState } from "react";
import { BarChart3, Cpu, DollarSign, ShieldCheck } from "lucide-react";

export interface ScienceReports {
  modelA: {
    dataset_rows: number;
    unique_rescuers: number;
    leakage_audit: {
      naive_stratified_kfold_auc: number;
      honest_rescuer_group_kfold_auc: number;
      inflation_gap: number;
    };
    classification_ablation: {
      model: string;
      roc_auc: number;
      pr_auc: number;
      brier: number;
      ece: number;
    }[];
    ordinal_qwk: Record<string, number>;
    subgroup_audit: Record<
      string,
      { n: number; true_slow_rate: number; pred_mean: number; bias: number; roc_auc: number; ece: number }
    >;
    carepool_lift: {
      base_slow_rate: number;
      naive_top20_slow_precision: number;
      ml_top20_slow_precision: number;
      ml_lift_vs_random: number;
      ml_lift_vs_naive_rule: number;
      ml_capture_of_all_long_stay_pets_in_top20: number;
    };
  };
  modelB?: {
    dataset_rows: number;
    metadata_only_baselines: Record<string, { rmse: number; spearman: number; r2: number }>;
    b1_teacher_convnext_tiny_mit: {
      oof_metrics: { rmse: number; spearman: number; r2: number };
      mean_12attr_auc: number;
    };
    b2_teacher_mobilenetv3_large_apache2?: {
      oof_metrics: { rmse: number; spearman: number; r2: number };
      mean_12attr_auc: number;
    };
    b2_student_mobilenetv3_small_kd_apache2: {
      oof_metrics: { rmse: number; spearman: number; r2: number };
      mean_12attr_auc: number;
    };
    onnx_browser_quantization_parity: {
      fp32_size_mb: number;
      int8_size_mb: number;
      val300_fp32_rmse: number;
      val300_int8_rmse: number;
      cpu_latency_ms_median: number;
    };
    stolen_photo_fraud_benchmark: Record<
      string,
      { dhash_only_auc: number; emb_only_auc: number; hybrid_auc: number; "hybrid_recall_at_0.5pct_fpr": number }
    >;
  };
  modelC: {
    antibot_validation: {
      lgb_roc_auc: number;
      lgb_pr_auc: number;
      overall_bot_recall_at_1pct_fpr: number;
      human_fpr_at_threshold: number;
      recall_by_bot_archetype: Record<string, { n: number; blocked_at_1pct_fpr: number }>;
    };
  };
}

interface Props {
  reports: ScienceReports;
}

export const ScienceEconomicsTab: React.FC<Props> = ({ reports }) => {
  const [mau, setMau] = useState<number>(10000);
  const [scenario, setScenario] = useState<"conservative" | "base" | "optimistic">("base");

  const scenarioParams = {
    conservative: { grossPer1k: 134.33, feePer1k: 2.36 },
    base: { grossPer1k: 318.44, feePer1k: 6.32 },
    optimistic: { grossPer1k: 658.78, feePer1k: 14.31 },
  }[scenario];

  const k = mau / 1000;
  const gross = scenarioParams.grossPer1k * k;
  const payFee = scenarioParams.feePer1k * k;
  // Cloudflare Free tier covers <= 50k MAU ($0); Paid tier $5/mo base + $0.35 per 1k MAU
  const hostingCost = mau <= 50000 ? 0 : 5 + Math.max(0, (mau - 50000) / 1000) * 0.35;
  const amortizedPaidCost = 0.35 * k;
  const vlmApiCompetitorCost = 150 * k;
  const netFunds = gross - payFee - amortizedPaidCost;

  return (
    <div className="space-y-6">
      {/* Interactive Operating Cost & Margin Calculator */}
      <div className="paper-card rounded-2xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-lg font-bold text-[#1B4332]">
              <DollarSign className="h-5 w-5" /> Operating Cost &amp; Fundraising Unit Economics (10,000 Monte Carlo Trials)
            </h2>
            <p className="text-xs text-[#5B685E]">
              100% client-side ONNX/JS inference ($0.00 GPU bill) + Cloudflare Pages/Workers CDN vs typical LLM/VLM API
              wrappers ($150/1k MAU).
            </p>
          </div>
          <div className="flex gap-1 rounded-xl bg-[#FAF7F2] p-1 text-xs">
            {(["conservative", "base", "optimistic"] as const).map((s) => (
              <button
                key={s}
                onClick={() => setScenario(s)}
                className={`rounded-lg px-3 py-1 font-semibold capitalize ${
                  scenario === s ? "bg-[#1B4332] text-white" : "text-[#5B685E]"
                }`}
              >
                {s}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-4">
          <label className="flex items-center justify-between text-xs font-semibold text-[#3C4940]">
            <span>Monthly Active Users (MAU)</span>
            <span className="font-mono-num text-sm text-[#1B4332]">{mau.toLocaleString()} MAU</span>
          </label>
          <input
            type="range"
            min={1000}
            max={100000}
            step={1000}
            value={mau}
            onChange={(e) => setMau(Number(e.target.value))}
            className="mt-1.5 w-full accent-[#1B4332]"
          />
        </div>

        <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl bg-[#E8F3EC] p-3.5">
            <p className="text-[11px] font-medium text-[#2D6A4F]">Expected Net Funds / mo</p>
            <p className="font-mono-num mt-1 text-2xl font-bold text-[#1B4332]">${netFunds.toFixed(0)}</p>
            <p className="font-mono-num text-[11px] text-[#2D6A4F]">
              85% Shelters: ${(netFunds * 0.85).toFixed(0)} · 15% PetFinder: ${(netFunds * 0.15).toFixed(0)}
            </p>
          </div>
          <div className="rounded-xl bg-[#FAF7F2] p-3.5">
            <p className="text-[11px] font-medium text-[#5B685E]">Our Hosting + Inference Cost</p>
            <p className="font-mono-num mt-1 text-2xl font-bold text-[#1C241E]">
              ${hostingCost.toFixed(2)} <span className="text-xs font-normal text-[#5B685E]">(Free Tier)</span>
            </p>
            <p className="font-mono-num text-[11px] text-[#5B685E]">
              Paid amortized: ${amortizedPaidCost.toFixed(2)} ({((amortizedPaidCost / gross) * 100).toFixed(2)}% of funds)
            </p>
          </div>
          <div className="rounded-xl bg-[#FFF4EE] p-3.5">
            <p className="text-[11px] font-medium text-[#8E4326]">Typical VLM/LLM API Wrapper Cost</p>
            <p className="font-mono-num mt-1 text-2xl font-bold text-[#B54C26]">${vlmApiCompetitorCost.toFixed(0)}/mo</p>
            <p className="font-mono-num text-[11px] text-[#8E4326]">
              428× more expensive — exceeds conservative funds!
            </p>
          </div>
          <div className="rounded-xl bg-[#FAF7F2] p-3.5">
            <p className="text-[11px] font-medium text-[#5B685E]">Client-Side Inference Savings</p>
            <p className="font-mono-num mt-1 text-2xl font-bold text-[#1B4332]">99.8%</p>
            <p className="font-mono-num text-[11px] text-[#5B685E]">
              Models: 9.6KB + 8.7KB JSON + ~6MB cached ONNX
            </p>
          </div>
        </div>
      </div>

      {/* Model A: RescuerID Leakage Audit & Ablation */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="paper-card rounded-2xl p-5">
          <h3 className="flex items-center gap-2 text-base font-bold text-[#1B4332]">
            <BarChart3 className="h-4 w-4" /> Model A: Adoption Urgency (5-Fold GroupKFold by RescuerID)
          </h3>
          <div className="mt-2 rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-950">
            <strong>Leakage Audit:</strong> Naive StratifiedKFold inflates AUC to{" "}
            <span className="font-mono-num font-bold">{reports.modelA.leakage_audit.naive_stratified_kfold_auc}</span>{" "}
            vs honest <span className="font-mono-num font-bold">{reports.modelA.leakage_audit.honest_rescuer_group_kfold_auc}</span>{" "}
            (<span className="font-mono-num font-bold">+{reports.modelA.leakage_audit.inflation_gap}</span> artificial
            inflation from 5,595 shared RescuerIDs). All metrics below use strict zero-leakage GroupKFold.
          </div>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#E7E1D6] text-[10px] uppercase text-[#6B756D]">
                  <th className="py-1.5 pr-2">Model (Zero Paid APIs)</th>
                  <th className="py-1.5 px-2 text-right">AUC</th>
                  <th className="py-1.5 px-2 text-right">PR-AUC</th>
                  <th className="py-1.5 px-2 text-right">ECE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F0EBE1]">
                {reports.modelA.classification_ablation.map((r) => (
                  <tr key={r.model} className={r.model.includes("Prod") ? "bg-[#E8F3EC]/60 font-semibold" : ""}>
                    <td className="py-1.5 pr-2">{r.model}</td>
                    <td className="font-mono-num py-1.5 px-2 text-right">{r.roc_auc.toFixed(4)}</td>
                    <td className="font-mono-num py-1.5 px-2 text-right">{r.pr_auc.toFixed(4)}</td>
                    <td className="font-mono-num py-1.5 px-2 text-right">{r.ece.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-2.5 text-[11px] text-[#5B685E]">
            Ordinal AdoptionSpeed QWK: Browser A-Lite <strong className="font-mono-num">0.3833</strong> vs Ridge{" "}
            <span className="font-mono-num">0.3519</span>. Top-20% CarePool precision:{" "}
            <strong className="font-mono-num">56.9%</strong> (2.03× vs random).
          </p>
        </div>

        {/* Model B: Vision Distillation & Fraud Benchmark */}
        <div className="paper-card rounded-2xl p-5">
          <h3 className="flex items-center gap-2 text-base font-bold text-[#1B4332]">
            <Cpu className="h-4 w-4" /> Model B: Vision Pawpularity KD &amp; Stolen-Photo Fraud Guard
          </h3>
          {reports.modelB ? (
            <>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#E7E1D6] text-[10px] uppercase text-[#6B756D]">
                      <th className="py-1.5 pr-2">Vision Model (5-Fold CV, 9,912 Photos)</th>
                      <th className="py-1.5 px-2 text-right">RMSE ↓</th>
                      <th className="py-1.5 px-2 text-right">Spearman ↑</th>
                      <th className="py-1.5 pl-2 text-right">12-Attr AUC</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#F0EBE1]">
                    <tr>
                      <td className="py-1.5 pr-2">Metadata-Only Ridge (12 binary flags)</td>
                      <td className="font-mono-num py-1.5 px-2 text-right">
                        {reports.modelB.metadata_only_baselines.ridge_12_flags.rmse.toFixed(2)}
                      </td>
                      <td className="font-mono-num py-1.5 px-2 text-right">
                        {reports.modelB.metadata_only_baselines.ridge_12_flags.spearman.toFixed(3)}
                      </td>
                      <td className="font-mono-num py-1.5 pl-2 text-right">—</td>
                    </tr>
                    <tr>
                      <td className="py-1.5 pr-2">B1 Teacher: ConvNeXt-Tiny (MIT)</td>
                      <td className="font-mono-num py-1.5 px-2 text-right">
                        {reports.modelB.b1_teacher_convnext_tiny_mit.oof_metrics.rmse.toFixed(2)}
                      </td>
                      <td className="font-mono-num py-1.5 px-2 text-right">
                        {reports.modelB.b1_teacher_convnext_tiny_mit.oof_metrics.spearman.toFixed(3)}
                      </td>
                      <td className="font-mono-num py-1.5 pl-2 text-right">
                        {reports.modelB.b1_teacher_convnext_tiny_mit.mean_12attr_auc.toFixed(3)}
                      </td>
                    </tr>
                    {reports.modelB.b2_teacher_mobilenetv3_large_apache2 && (
                      <tr>
                        <td className="py-1.5 pr-2">B2 Mid-Teacher: MobileNetV3-Large (Apache-2.0)</td>
                        <td className="font-mono-num py-1.5 px-2 text-right">
                          {reports.modelB.b2_teacher_mobilenetv3_large_apache2.oof_metrics.rmse.toFixed(2)}
                        </td>
                        <td className="font-mono-num py-1.5 px-2 text-right">
                          {reports.modelB.b2_teacher_mobilenetv3_large_apache2.oof_metrics.spearman.toFixed(3)}
                        </td>
                        <td className="font-mono-num py-1.5 pl-2 text-right">
                          {reports.modelB.b2_teacher_mobilenetv3_large_apache2.mean_12attr_auc.toFixed(3)}
                        </td>
                      </tr>
                    )}
                    <tr className="bg-[#E8F3EC]/60 font-semibold">
                      <td className="py-1.5 pr-2">B3 Browser Student: MobileNetV3-Small KD (Apache-2.0)</td>
                      <td className="font-mono-num py-1.5 px-2 text-right">
                        {reports.modelB.b2_student_mobilenetv3_small_kd_apache2.oof_metrics.rmse.toFixed(2)}
                      </td>
                      <td className="font-mono-num py-1.5 px-2 text-right">
                        {reports.modelB.b2_student_mobilenetv3_small_kd_apache2.oof_metrics.spearman.toFixed(3)}
                      </td>
                      <td className="font-mono-num py-1.5 pl-2 text-right">
                        {reports.modelB.b2_student_mobilenetv3_small_kd_apache2.mean_12attr_auc.toFixed(3)}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>

              <div className="mt-3 rounded-xl border border-[#DCE6DF] bg-[#FAF7F2] p-2.5 text-[11px] text-[#3C4940]">
                <strong>Honest ONNX Quantization Audit:</strong> FP32 ONNX is only{" "}
                <span className="font-mono-num font-bold">{reports.modelB.onnx_browser_quantization_parity.fp32_size_mb} MB</span>{" "}
                (val300 RMSE <span className="font-mono-num font-bold">{reports.modelB.onnx_browser_quantization_parity.val300_fp32_rmse.toFixed(2)}</span>,{" "}
                <span className="font-mono-num">{reports.modelB.onnx_browser_quantization_parity.cpu_latency_ms_median} ms</span> CPU).
                Calibration-free dynamic INT8 ({reports.modelB.onnx_browser_quantization_parity.int8_size_mb} MB) degraded
                RMSE to <span className="font-mono-num font-bold text-[#B54C26]">{reports.modelB.onnx_browser_quantization_parity.val300_int8_rmse.toFixed(2)}</span>{" "}
                on MobileNetV3 HardSwish activations — so production ships the verified FP32 ONNX cached via CDN.
              </div>

              <div className="mt-4">
                <p className="mb-1.5 flex items-center gap-1.5 text-xs font-bold text-[#1B4332]">
                  <ShieldCheck className="h-3.5 w-3.5" /> Real-Photo Stolen-Listing Fraud Benchmark (Hybrid dHash + 128-d Cosine)
                </p>
                <div className="grid grid-cols-5 gap-1.5 text-center text-[11px]">
                  {Object.entries(reports.modelB.stolen_photo_fraud_benchmark).map(([atk, v]) => (
                    <div key={atk} className="rounded-lg bg-[#FAF7F2] p-2">
                      <p className="truncate font-semibold text-[#3C4940]">{atk}</p>
                      <p className="font-mono-num mt-0.5 text-sm font-bold text-[#1B4332]">
                        {(v["hybrid_recall_at_0.5pct_fpr"] * 100).toFixed(0)}%
                      </p>
                      <p className="font-mono-num text-[9px] text-[#6B756D]">AUC {v.hybrid_auc.toFixed(3)}</p>
                    </div>
                  ))}
                </div>
              </div>
            </>
          ) : (
            <p className="mt-3 text-xs text-[#5B685E]">Model B metrics loading...</p>
          )}
        </div>
      </div>

      {/* Subgroup Calibration Fairness Table (DeepMind-Grade Transparency) */}
      <div className="paper-card rounded-2xl p-5">
        <h3 className="text-base font-bold text-[#1B4332]">
          Subgroup Calibration Audit (Model A-Lite + Subgroup-Aware Platt Calibration)
        </h3>
        <p className="mt-0.5 text-xs text-[#5B685E]">
          Unadjusted trees under-predicted slow-adoption risk on Minor Injury (-5.5pp), Serious Injury (-6.0pp), and
          No-Photo (-5.5pp) rescues. Post-hoc subgroup-aware Platt calibration drives subgroup bias to ≤0.009 across all
          13 cohorts while preserving smooth rank-order AUC (0.7483).
        </p>
        <div className="mt-3 grid gap-2 sm:grid-cols-3 lg:grid-cols-4">
          {Object.entries(reports.modelA.subgroup_audit).map(([k, v]) => (
            <div key={k} className="rounded-xl border border-[#ECE7DD] bg-[#FAF7F2] p-2.5 text-xs">
              <div className="flex justify-between font-semibold text-[#1C241E]">
                <span>{k.replace(/_/g, " ")}</span>
                <span className="font-mono-num text-[#6B756D]">n={v.n}</span>
              </div>
              <div className="font-mono-num mt-1 flex justify-between text-[11px] text-[#4F5B52]">
                <span>true {(v.true_slow_rate * 100).toFixed(1)}%</span>
                <span>pred {(v.pred_mean * 100).toFixed(1)}%</span>
                <span className={Math.abs(v.bias) <= 0.01 ? "font-bold text-emerald-700" : "font-bold text-amber-700"}>
                  {v.bias >= 0 ? "+" : ""}
                  {(v.bias * 100).toFixed(1)}pp
                </span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
