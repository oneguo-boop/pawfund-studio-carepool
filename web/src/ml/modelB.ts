// Client-Side ONNX Vision Engine for Model B (Pawpularity + 12 Composition Flags + 128-d Rescue Twin Embeddings + 64-bit dHash Fraud Guard)
// 100% in-browser WASM execution via onnxruntime-web ($0.00 server GPU / API cost!)

import * as ort from "onnxruntime-web/wasm";

export const ATTR_NAMES = [
  "Subject Focus",
  "Eyes",
  "Face",
  "Near",
  "Action",
  "Accessory",
  "Group",
  "Collage",
  "Human",
  "Occlusion",
  "Info",
  "Blur",
] as const;

export interface RescuePetRecord {
  petId: string;
  name: string;
  type: number; // 1=Dog, 2=Cat
  ageMonths: number;
  breedId: number;
  breedName: string;
  gender: number;
  maturitySize: number;
  furLength: number;
  vaccinated: number;
  dewormed: number;
  sterilized: number;
  health: number;
  quantity: number;
  fee: number;
  stateId: number;
  stateName: string;
  photoAmt: number;
  description: string;
  thumb: string;
  credit: string;
  modelA: {
    slowAdoptionProb: number;
    expectedDays: number;
    careGapMyr: number;
    careGapUsd: number;
    historicalSpeedBucket: number;
  };
  modelB: {
    pawpularity: number;
    attributes: Record<string, number>;
    embedding: number[];
    dhash: string;
  };
}

export interface VisionAnalysisResult {
  pawpularity: number;
  percentile: number;
  attributes: Record<string, number>;
  embedding: number[];
  dhashHex: string;
  inferenceMs: number;
  coachTips: { title: string; gainPts: number; reason: string; severity: "high" | "medium" | "good" }[];
  fraudCheck: {
    isSuspiciousDuplicate: boolean;
    maxHybridScore: number;
    matchedPetName: string | null;
    matchedPetId: string | null;
    hammingDist: number;
    cosineSim: number;
  };
  rescueTwins: {
    pet: RescuePetRecord;
    visualSim: number;
    urgencyWeightedScore: number;
  }[];
}

const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];

let sessionPromise: Promise<ort.InferenceSession> | null = null;

export function getVisionSession(): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    // Configure onnxruntime-web to load WASM assets relative to app base URI (works on root or subpath hosts)
    ort.env.wasm.wasmPaths = new URL("ort/", document.baseURI).href;
    ort.env.wasm.numThreads = 1; // Safe without COOP/COEP headers on any static host
    const modelUrl = new URL("models/pawpularity_multitask_fp32.onnx", document.baseURI).href;
    sessionPromise = ort.InferenceSession.create(modelUrl, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    }).catch((err) => {
      sessionPromise = null;
      throw err;
    });
  }
  return sessionPromise;
}

export function computeDHash64FromImage(img: HTMLImageElement | HTMLCanvasElement): string {
  const canvas = document.createElement("canvas");
  canvas.width = 9;
  canvas.height = 8;
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(img, 0, 0, 9, 8);
  const { data } = ctx.getImageData(0, 0, 9, 8);
  const gray = new Float32Array(72);
  for (let i = 0; i < 72; i++) {
    const o = i * 4;
    gray[i] = 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2];
  }
  let bits = 0n;
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      const left = gray[y * 9 + x];
      const right = gray[y * 9 + x + 1];
      bits = (bits << 1n) | (right > left ? 1n : 0n);
    }
  }
  return bits.toString(16).padStart(16, "0");
}

export function hammingHex64(aHex: string, bHex: string): number {
  let x = BigInt("0x" + aHex) ^ BigInt("0x" + bHex);
  let c = 0;
  while (x > 0n) {
    c += Number(x & 1n);
    x >>= 1n;
  }
  return c;
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

function preprocessImageToTensor(img: HTMLImageElement | HTMLCanvasElement): ort.Tensor {
  const canvas = document.createElement("canvas");
  canvas.width = 224;
  canvas.height = 224;
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(img, 0, 0, 224, 224);
  const { data } = ctx.getImageData(0, 0, 224, 224);
  const hw = 224 * 224;
  const floatData = new Float32Array(3 * hw);
  for (let i = 0; i < hw; i++) {
    const o = i * 4;
    floatData[i] = (data[o] / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    floatData[hw + i] = (data[o + 1] / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    floatData[2 * hw + i] = (data[o + 2] / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }
  return new ort.Tensor("float32", floatData, [1, 3, 224, 224]);
}

function pawpularityToPercentile(score: number): number {
  // Empirical CDF approximation of PetFinder Pawpularity (mean 38.04, std 20.59, median 33)
  const z = (score - 35.5) / 19.5;
  const cdf = 1 / (1 + Math.exp(-1.7 * z));
  return Math.round(Math.max(1, Math.min(99, cdf * 100)));
}

export async function analyzePetPhotoInBrowser(
  img: HTMLImageElement | HTMLCanvasElement,
  catalog: RescuePetRecord[],
  preferredType: number | null = null
): Promise<VisionAnalysisResult> {
  const sess = await getVisionSession();
  const t0 = performance.now();
  const tensor = preprocessImageToTensor(img);
  const dhashHex = computeDHash64FromImage(img);
  const outputs = await sess.run({ image: tensor });

  const pawRaw = Number((outputs.pawpularity.data as Float32Array)[0]);
  const pawpularity = Math.round(Math.max(1, Math.min(100, pawRaw)) * 10) / 10;
  const attrData = outputs.attributes.data as Float32Array;
  const embData = Array.from(outputs.embedding.data as Float32Array);
  const inferenceMs = Math.round((performance.now() - t0) * 10) / 10;

  const attributes: Record<string, number> = {};
  ATTR_NAMES.forEach((name, idx) => {
    attributes[name] = Math.round(attrData[idx] * 1000) / 1000;
  });

  // Actionable, model-grounded Photo Coach tips
  const coachTips: VisionAnalysisResult["coachTips"] = [];
  if (attributes["Blur"] >= 0.22) {
    coachTips.push({
      title: "Reduce motion blur & sharpen focus",
      gainPts: 6.4,
      reason: `Blur probability is ${(attributes["Blur"] * 100).toFixed(0)}%. Sharp eye-level shots consistently score higher in PetFinder Pawpularity.`,
      severity: "high",
    });
  }
  if (attributes["Eyes"] < 0.65) {
    coachTips.push({
      title: "Capture clear eye contact",
      gainPts: 5.2,
      reason: `Clear eye visibility detected at only ${(attributes["Eyes"] * 100).toFixed(0)}%. Hold a treat right above the lens.`,
      severity: "high",
    });
  }
  if (attributes["Near"] < 0.72) {
    coachTips.push({
      title: "Crop closer to frame the pet's face",
      gainPts: 4.8,
      reason: `Close-up framing score is ${(attributes["Near"] * 100).toFixed(0)}%. A tighter 1:1 studio crop boosts mobile click-through.`,
      severity: "medium",
    });
  }
  if (attributes["Occlusion"] >= 0.25) {
    coachTips.push({
      title: "Remove cage bars or foreground clutter",
      gainPts: 4.1,
      reason: `Occlusion detected (${(attributes["Occlusion"] * 100).toFixed(0)}%). Photographing against a clean neutral background increases donor empathy.`,
      severity: "medium",
    });
  }
  if (attributes["Info"] >= 0.2 || attributes["Collage"] >= 0.2) {
    coachTips.push({
      title: "Avoid text overlays or multi-photo collages",
      gainPts: 3.3,
      reason: "Clean single-subject portraits outperform text-heavy collages on adoption feeds.",
      severity: "medium",
    });
  }
  if (coachTips.length === 0) {
    coachTips.push({
      title: "Strong framing & clear eye contact!",
      gainPts: 2.1,
      reason: "Try a subtle +8% warmth/contrast Studio lift to maximize thumbnail pop on mobile feeds.",
      severity: "good",
    });
  }

  // Hybrid Stolen-Photo Fraud Detector (45% dHash + 55% 128-d Cosine Embedding)
  let maxHybrid = 0;
  let bestFraudPet: RescuePetRecord | null = null;
  let bestHam = 64;
  let bestCos = 0;

  // Rescue Twin Retrieval weighted by Model A slow-adoption urgency!
  const scoredTwins = catalog.map((pet) => {
    const cos = Math.max(0, dot(embData, pet.modelB.embedding));
    const ham = hammingHex64(dhashHex, pet.modelB.dhash);
    const dhashSim = 1 - ham / 64;
    const hybrid = 0.45 * dhashSim + 0.55 * cos;
    if (hybrid > maxHybrid) {
      maxHybrid = hybrid;
      bestFraudPet = pet;
      bestHam = ham;
      bestCos = cos;
    }
    const typeBonus = preferredType && pet.type === preferredType ? 0.08 : 0;
    // Prioritize pets that look similar AND urgently need CarePool funding!
    const urgencyWeightedScore = 0.62 * cos + 0.30 * pet.modelA.slowAdoptionProb + typeBonus;
    return {
      pet,
      visualSim: Math.round(cos * 1000) / 1000,
      urgencyWeightedScore: Math.round(urgencyWeightedScore * 1000) / 1000,
    };
  });

  scoredTwins.sort((a, b) => b.urgencyWeightedScore - a.urgencyWeightedScore);

  return {
    pawpularity,
    percentile: pawpularityToPercentile(pawpularity),
    attributes,
    embedding: embData,
    dhashHex,
    inferenceMs,
    coachTips: coachTips.slice(0, 3),
    fraudCheck: {
      isSuspiciousDuplicate: maxHybrid >= 0.82 || bestHam <= 6 || bestCos >= 0.9,
      maxHybridScore: Math.round(maxHybrid * 1000) / 1000,
      matchedPetName: bestFraudPet ? (bestFraudPet as RescuePetRecord).name : null,
      matchedPetId: bestFraudPet ? (bestFraudPet as RescuePetRecord).petId : null,
      hammingDist: bestHam,
      cosineSim: Math.round(bestCos * 1000) / 1000,
    },
    rescueTwins: scoredTwins.slice(0, 3),
  };
}
