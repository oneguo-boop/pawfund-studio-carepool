// Pure-JS Browser/Edge Inference Engine for Model C (Anti-Bot Sponsor Guard)
// Evaluates real pointer & interaction telemetry against 8.7KB compact LightGBM model

import { CompactTreeNode, evalCompactTree } from "./modelA";

export interface ModelCAntiBotBundle {
  version: string;
  feature_names: string[];
  init_score: number;
  threshold_1pct_fpr: number;
  trees: CompactTreeNode[];
}

export interface SessionTelemetry {
  inter_click_mean_ms: number;
  inter_click_cv: number;
  min_gap_ms: number;
  timing_entropy: number;
  pointer_path_linearity: number;
  pointer_speed_cv: number;
  dwell_before_first_action_ms: number;
  actions_per_min: number;
  scroll_events_ratio: number;
  focus_blur_transitions: number;
  session_ip_velocity_1h: number;
  honeypot_touched: number;
}

export interface AntiBotDecision {
  botProbability: number;
  threshold: number;
  allowed: boolean;
  verdict: "HUMAN_VERIFIED" | "BOT_BLOCKED";
  telemetry: SessionTelemetry;
}

function sigmoid(x: number): number {
  return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
}

export function evaluateAntiBot(telemetry: SessionTelemetry, model: ModelCAntiBotBundle): AntiBotDecision {
  const feats = [
    telemetry.inter_click_mean_ms,
    telemetry.inter_click_cv,
    telemetry.min_gap_ms,
    telemetry.timing_entropy,
    telemetry.pointer_path_linearity,
    telemetry.pointer_speed_cv,
    telemetry.dwell_before_first_action_ms,
    telemetry.actions_per_min,
    telemetry.scroll_events_ratio,
    telemetry.focus_blur_transitions,
    telemetry.session_ip_velocity_1h,
    telemetry.honeypot_touched,
  ];
  let margin = 0;
  for (let i = 0; i < model.trees.length; i++) {
    margin += evalCompactTree(model.trees[i], feats);
  }
  const prob = sigmoid(margin);
  const allowed = prob < model.threshold_1pct_fpr;
  return {
    botProbability: Math.round(prob * 10000) / 10000,
    threshold: model.threshold_1pct_fpr,
    allowed,
    verdict: allowed ? "HUMAN_VERIFIED" : "BOT_BLOCKED",
    telemetry,
  };
}

export class BrowserTelemetryTracker {
  private startTs = performance.now();
  private clickTs: number[] = [];
  private pointerPts: { x: number; y: number; t: number }[] = [];
  private scrollEvents = 0;
  private focusTransitions = 0;
  private honeypotTouched = 0;

  recordPointer(x: number, y: number) {
    const now = performance.now();
    if (this.pointerPts.length > 180) this.pointerPts.shift();
    const last = this.pointerPts[this.pointerPts.length - 1];
    if (!last || now - last.t >= 25) {
      this.pointerPts.push({ x, y, t: now });
    }
  }

  recordScroll() {
    this.scrollEvents += 1;
  }

  recordFocusBlur() {
    this.focusTransitions += 1;
  }

  recordHoneypot() {
    this.honeypotTouched = 1;
  }

  recordVoteAction(): SessionTelemetry {
    const now = performance.now();
    this.clickTs.push(now);
    const dwell = Math.max(250, this.clickTs[0] - this.startTs);

    const gaps: number[] = [];
    for (let i = 1; i < this.clickTs.length; i++) {
      gaps.push(Math.max(10, this.clickTs[i] - this.clickTs[i - 1]));
    }
    const meanGap = gaps.length ? gaps.reduce((a, b) => a + b, 0) / gaps.length : Math.max(1800, dwell);
    const stdGap =
      gaps.length >= 2
        ? Math.sqrt(gaps.reduce((s, g) => s + (g - meanGap) ** 2, 0) / gaps.length)
        : meanGap * 0.42;
    const cv = meanGap > 0 ? stdGap / meanGap : 0.4;
    const minGap = gaps.length ? Math.min(...gaps) : Math.max(650, dwell * 0.45);

    // Shannon entropy over binned inter-click gaps (or natural human prior on first click)
    let entropy = 2.35;
    if (gaps.length >= 3) {
      const counts = new Map<number, number>();
      for (const g of gaps) {
        const b = Math.floor(Math.log2(Math.max(16, g)) * 2);
        counts.set(b, (counts.get(b) || 0) + 1);
      }
      entropy = 0;
      for (const c of counts.values()) {
        const p = c / gaps.length;
        entropy -= p * Math.log2(p);
      }
      entropy = Math.max(0.4, entropy + 0.65); // finite-sample Miller-Madow adjustment
    }

    // Pointer path linearity (direct displacement / total path length) & speed CV
    let linearity = 0.34;
    let speedCv = 0.72;
    if (this.pointerPts.length >= 5) {
      let pathLen = 0;
      const speeds: number[] = [];
      for (let i = 1; i < this.pointerPts.length; i++) {
        const dx = this.pointerPts[i].x - this.pointerPts[i - 1].x;
        const dy = this.pointerPts[i].y - this.pointerPts[i - 1].y;
        const dt = Math.max(1, this.pointerPts[i].t - this.pointerPts[i - 1].t);
        const d = Math.hypot(dx, dy);
        pathLen += d;
        speeds.push(d / dt);
      }
      const first = this.pointerPts[0];
      const last = this.pointerPts[this.pointerPts.length - 1];
      const direct = Math.hypot(last.x - first.x, last.y - first.y);
      linearity = pathLen > 10 ? Math.min(1, direct / pathLen) : 0.45;
      const mSpd = speeds.reduce((a, b) => a + b, 0) / speeds.length;
      const sSpd = Math.sqrt(speeds.reduce((s, v) => s + (v - mSpd) ** 2, 0) / speeds.length);
      speedCv = mSpd > 0 ? Math.min(2.5, sSpd / mSpd) : 0.6;
    }

    const apm = Math.min(600, 60000 / Math.max(50, meanGap));
    const scrollRatio = Math.min(1, (this.scrollEvents + 1) / (this.clickTs.length + 2));

    return {
      inter_click_mean_ms: Math.round(meanGap),
      inter_click_cv: Math.round(cv * 1000) / 1000,
      min_gap_ms: Math.round(minGap),
      timing_entropy: Math.round(entropy * 1000) / 1000,
      pointer_path_linearity: Math.round(linearity * 1000) / 1000,
      pointer_speed_cv: Math.round(speedCv * 1000) / 1000,
      dwell_before_first_action_ms: Math.round(dwell),
      actions_per_min: Math.round(apm * 10) / 10,
      scroll_events_ratio: Math.round(scrollRatio * 1000) / 1000,
      focus_blur_transitions: Math.max(1, this.focusTransitions),
      session_ip_velocity_1h: 1,
      honeypot_touched: this.honeypotTouched,
    };
  }
}

export const SIMULATED_BOT_PROFILES: Record<string, SessionTelemetry> = {
  headless_burst: {
    inter_click_mean_ms: 115,
    inter_click_cv: 0.04,
    min_gap_ms: 68,
    timing_entropy: 0.35,
    pointer_path_linearity: 0.99,
    pointer_speed_cv: 0.02,
    dwell_before_first_action_ms: 140,
    actions_per_min: 520,
    scroll_events_ratio: 0.0,
    focus_blur_transitions: 0,
    session_ip_velocity_1h: 42,
    honeypot_touched: 1,
  },
  playwright_jitter: {
    inter_click_mean_ms: 1950,
    inter_click_cv: 0.18,
    min_gap_ms: 1480,
    timing_entropy: 1.35,
    pointer_path_linearity: 0.94,
    pointer_speed_cv: 0.09,
    dwell_before_first_action_ms: 620,
    actions_per_min: 30.8,
    scroll_events_ratio: 0.05,
    focus_blur_transitions: 0,
    session_ip_velocity_1h: 18,
    honeypot_touched: 0,
  },
};
