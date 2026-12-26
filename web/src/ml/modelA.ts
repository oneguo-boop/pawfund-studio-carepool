// Pure-JS Browser Inference Engine for Model A (Adoption Wait-Time & Care-Gap Urgency)
// Exact parity with ml/train_model_a.py (54 zero-API features + LightGBM compact trees + Subgroup-Aware Platt Calibration)

export type CompactTreeNode = number | [number, number, CompactTreeNode, CompactTreeNode];

export interface ModelAClsBundle {
  version: string;
  feature_names: string[];
  init_score: number;
  trees: CompactTreeNode[];
  platt_calibration: {
    coef_logit: number;
    coef_injury: number;
    coef_no_photo: number;
    intercept: number;
  };
  breed_freq: Record<string, number>;
  state_freq: Record<string, number>;
}

export interface ModelARegBundle {
  version: string;
  feature_names: string[];
  init_score: number;
  trees: CompactTreeNode[];
  speed_to_days: number[];
}

export interface PetProfileInput {
  type: number; // 1=Dog, 2=Cat
  name: string;
  ageMonths: number;
  breed1: number;
  breed2: number;
  gender: number; // 1=Male, 2=Female, 3=Mixed
  color1: number;
  color2: number;
  color3: number;
  maturitySize: number; // 1..4
  furLength: number; // 1..3
  vaccinated: number; // 1=Yes, 2=No, 3=Not Sure
  dewormed: number;
  sterilized: number;
  health: number; // 1=Healthy, 2=Minor Injury, 3=Serious Injury
  quantity: number;
  fee: number;
  state: number;
  photoAmt: number;
  videoAmt: number;
  description: string;
}

export interface ModelAPrediction {
  slowAdoptionProbRaw: number;
  slowAdoptionProb: number; // Calibrated P(Wait >= 100 days)
  predictedSpeed: number; // Continuous 0..4
  expectedDays: number;
  careGapMyr: number;
  careGapUsd: number;
  urgencyTier: "CRITICAL" | "HIGH" | "MODERATE" | "LOW";
  lowSampleWarning: boolean;
  inferenceMs: number;
  drivers: { label: string; impact: "risk" | "protective"; detail: string }[];
}

const URGENCY_RE =
  /\b(urgent|injur\w*|wound\w*|sick|ill|blind|deaf|amput\w*|paralys\w*|vet|surgery|clinic|hospital|rescued|abandoned|abuse\w*|stray|malnourish\w*|mange|parvo|fiv|felv|tumor|fractur\w*|cancer|senior|old|disabled)\b/gi;
const POSITIVE_RE =
  /\b(friendly|playful|gentle|sweet|affectionate|toilet[- ]?train\w*|litter[- ]?train\w*|house[- ]?train\w*|active|healthy|lovely|cute|adorable|cuddly|calm|obedient|smart|vaccinated|neutered|spayed|dewormed)\b/gi;
const MALAY_RE =
  /\b(kucing|anjing|comel|manja|sihat|tolong|bantu|ambil|selangor|klang|cheras|petaling|subang|johor|penang|perak|sabah|sarawak|percuma|vaksin|kembiri)\b/gi;
const CONTACT_RE = /(?:01\d[-\s]?\d{3,4}|whatsapp|sms|call|contact|pm\b|@)/i;

const DOMESTIC_CAT_BREEDS = new Set([264, 265, 266]);
const KLANG_VALLEY_STATES = new Set([41326, 41401]);
const NO_NAME_SET = new Set(["no name", "no name yet", "none", "nan", "unnamed"]);

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

export function evalCompactTree(node: CompactTreeNode, feats: number[]): number {
  let cur: CompactTreeNode = node;
  while (typeof cur !== "number") {
    const [fIdx, thresh, left, right] = cur;
    cur = feats[fIdx] <= thresh ? left : right;
  }
  return cur;
}

export function extractModelAFeatures(
  p: PetProfileInput,
  breedFreq: Record<string, number>,
  stateFreq: Record<string, number>
): number[] {
  const age = clamp(p.ageMonths || 0, 0, 240);
  const logAge = Math.log1p(age);
  const isBaby = age <= 3 ? 1 : 0;
  const isYoungAdult = age >= 12 && age <= 48 ? 1 : 0;
  const isSenior = age >= 60 ? 1 : 0;

  const isMixedBreed = p.breed1 === 307 || p.breed2 > 0 ? 1 : 0;
  const isDomesticCat = DOMESTIC_CAT_BREEDS.has(p.breed1) ? 1 : 0;
  const isPureBreed = p.breed1 !== 307 && p.breed2 === 0 && !DOMESTIC_CAT_BREEDS.has(p.breed1) ? 1 : 0;
  const bFreq = breedFreq[String(p.breed1)] ?? 0.001;

  const isFemale = p.gender === 2 ? 1 : 0;
  const isMixedGroup = p.gender === 3 ? 1 : 0;

  const numColors = (p.color1 > 0 ? 1 : 0) + (p.color2 > 0 ? 1 : 0) + (p.color3 > 0 ? 1 : 0);
  const isBlackPrimary = p.color1 === 1 ? 1 : 0;

  const medDone = (p.vaccinated === 1 ? 1 : 0) + (p.dewormed === 1 ? 1 : 0) + (p.sterilized === 1 ? 1 : 0);
  const medUnknown = (p.vaccinated === 3 ? 1 : 0) + (p.dewormed === 3 ? 1 : 0) + (p.sterilized === 3 ? 1 : 0);
  const hasInjury = p.health >= 2 ? 1 : 0;

  const qty = clamp(p.quantity || 1, 1, 20);
  const logQty = Math.log1p(qty);
  const fee = clamp(p.fee || 0, 0, 1000);
  const logFee = Math.log1p(fee);
  const isFree = fee === 0 ? 1 : 0;

  const sFreq = stateFreq[String(p.state)] ?? 0.005;
  const isKlangValley = KLANG_VALLEY_STATES.has(p.state) ? 1 : 0;

  const photoAmt = clamp(p.photoAmt || 0, 0, 30);
  const hasNoPhoto = photoAmt === 0 ? 1 : 0;
  const logPhotoAmt = Math.log1p(photoAmt);
  const videoAmt = clamp(p.videoAmt || 0, 0, 10);

  const nameClean = (p.name || "").trim();
  const hasName = nameClean.length >= 2 && !NO_NAME_SET.has(nameClean.toLowerCase()) ? 1 : 0;
  const nameLen = clamp(nameClean.length, 0, 50);

  const desc = p.description || "";
  const descLen = clamp(desc.length, 0, 5000);
  const logDescLen = Math.log1p(descLen);
  const descWordCount = clamp(desc.trim() ? desc.trim().split(/\s+/).length : 0, 0, 1000);
  const descExcl = clamp((desc.match(/!/g) || []).length, 0, 20);
  const descUrg = clamp((desc.match(URGENCY_RE) || []).length, 0, 15);
  const descPos = clamp((desc.match(POSITIVE_RE) || []).length, 0, 15);
  const descMalay = clamp((desc.match(MALAY_RE) || []).length, 0, 15);
  const descContact = CONTACT_RE.test(desc) ? 1 : 0;

  const ageXIsDog = logAge * (p.type === 1 ? 1 : 0);
  const photoPerPet = photoAmt / qty;
  const feePerPet = fee / qty;

  return [
    p.type,
    age,
    logAge,
    isBaby,
    isYoungAdult,
    isSenior,
    p.breed1,
    p.breed2,
    isMixedBreed,
    isDomesticCat,
    isPureBreed,
    bFreq,
    p.gender,
    isFemale,
    isMixedGroup,
    p.color1,
    p.color2,
    p.color3,
    numColors,
    isBlackPrimary,
    p.maturitySize,
    p.furLength,
    p.vaccinated,
    p.dewormed,
    p.sterilized,
    p.health,
    medDone,
    medUnknown,
    hasInjury,
    qty,
    logQty,
    fee,
    logFee,
    isFree,
    p.state,
    sFreq,
    isKlangValley,
    photoAmt,
    hasNoPhoto,
    logPhotoAmt,
    videoAmt,
    hasName,
    nameLen,
    descLen,
    logDescLen,
    descWordCount,
    descExcl,
    descUrg,
    descPos,
    descMalay,
    descContact,
    ageXIsDog,
    photoPerPet,
    feePerPet,
  ];
}

function interpolateDays(speed: number, grid: number[]): number {
  const s = clamp(speed, 0, 4);
  const lo = Math.floor(s);
  const hi = Math.min(4, lo + 1);
  const t = s - lo;
  return grid[lo] * (1 - t) + grid[hi] * t;
}

export function predictModelA(
  input: PetProfileInput,
  clsModel: ModelAClsBundle,
  regModel: ModelARegBundle
): ModelAPrediction {
  const t0 = performance.now();
  const feats = extractModelAFeatures(input, clsModel.breed_freq, clsModel.state_freq);

  let rawMargin = 0;
  for (let i = 0; i < clsModel.trees.length; i++) {
    rawMargin += evalCompactTree(clsModel.trees[i], feats);
  }
  const slowRaw = sigmoid(rawMargin);

  // Subgroup-aware Platt calibration (matches OOF validation ECE = 0.0043)
  const pClip = clamp(slowRaw, 1e-5, 1 - 1e-5);
  const logit = Math.log(pClip / (1 - pClip));
  const hasInjury = input.health >= 2 ? 1 : 0;
  const hasNoPhoto = (input.photoAmt || 0) === 0 ? 1 : 0;
  const cal = clsModel.platt_calibration;
  const calLogit =
    cal.coef_logit * logit +
    cal.coef_injury * hasInjury +
    cal.coef_no_photo * hasNoPhoto +
    cal.intercept;
  const slowProb = sigmoid(calLogit);

  let speedPred = 0;
  for (let i = 0; i < regModel.trees.length; i++) {
    speedPred += evalCompactTree(regModel.trees[i], feats);
  }
  const predSpeed = clamp(speedPred, 0, 4);
  const expectedDays = interpolateDays(predSpeed, regModel.speed_to_days);

  // Transparent shelter care-gap formula (MYR -> USD @ 4.45)
  const dailyFood = input.type === 1 ? 4.5 : 3.5;
  const medGap =
    (input.vaccinated !== 1 ? 45 : 0) +
    (input.dewormed !== 1 ? 20 : 0) +
    (input.sterilized !== 1 ? 120 : 0) +
    (input.health === 2 ? 180 : input.health === 3 ? 450 : 0);
  const careGapMyr = Math.round(expectedDays * dailyFood + medGap);
  const careGapUsd = Math.round((careGapMyr / 4.45) * 100) / 100;

  let urgencyTier: ModelAPrediction["urgencyTier"] = "LOW";
  if (slowProb >= 0.5 || input.health === 3) urgencyTier = "CRITICAL";
  else if (slowProb >= 0.35 || input.health === 2) urgencyTier = "HIGH";
  else if (slowProb >= 0.22) urgencyTier = "MODERATE";

  const drivers: ModelAPrediction["drivers"] = [];
  if (input.photoAmt === 0) {
    drivers.push({ label: "No listing photo", impact: "risk", detail: "62.5% of photo-less profiles wait 100+ days (+35pp risk)" });
  } else if (input.photoAmt >= 4) {
    drivers.push({ label: `${input.photoAmt} photos uploaded`, impact: "protective", detail: "Multiple clear photos shorten expected wait time" });
  }
  if (input.ageMonths >= 12) {
    drivers.push({ label: `Adult / Senior (${input.ageMonths} mo)`, impact: "risk", detail: "Adults >12 mo wait 2.2x longer than puppies/kittens" });
  } else if (input.ageMonths <= 3) {
    drivers.push({ label: `Young baby (${input.ageMonths} mo)`, impact: "protective", detail: "Lowest historical 100-day stagnation rate (18.5%)" });
  }
  if (input.health >= 2) {
    drivers.push({
      label: input.health === 3 ? "Serious medical need" : "Minor injury / vet care",
      impact: "risk",
      detail: "Subgroup-calibrated floor prevents under-funding injured animals",
    });
  }
  if (input.sterilized !== 1 || input.vaccinated !== 1) {
    drivers.push({ label: "Pending vet care (vax/neuter)", impact: "risk", detail: `Adds ~RM ${medGap} direct clinic cost to CarePool target` });
  }
  if (!KLANG_VALLEY_STATES.has(input.state)) {
    drivers.push({ label: "Outside Klang Valley", impact: "risk", detail: "Regional listings face 35.0% vs 26.6% slow-adoption rate" });
  }

  return {
    slowAdoptionProbRaw: slowRaw,
    slowAdoptionProb: slowProb,
    predictedSpeed: predSpeed,
    expectedDays: Math.round(expectedDays * 10) / 10,
    careGapMyr,
    careGapUsd,
    urgencyTier,
    lowSampleWarning: input.health === 3,
    inferenceMs: Math.round((performance.now() - t0) * 100) / 100,
    drivers: drivers.slice(0, 4),
  };
}
