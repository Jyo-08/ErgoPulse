/**
 * ErgoPulse 3D posture geometry, calibration stability, time-aware EMA,
 * strain scoring, sustained-strain state machine, and adaptive FPS scheduler.
 *
 * Pure ES module port of geometry.py + core engines from main.py with zero
 * external dependencies so it runs 100% locally in any modern browser.
 */

export const WRIST = 0;
export const THUMB_CMC = 1;
export const THUMB_TIP = 4;
export const INDEX_MCP = 5;
export const INDEX_PIP = 6;
export const MIDDLE_MCP = 9;
export const MIDDLE_PIP = 10;
export const RING_MCP = 13;
export const RING_PIP = 14;
export const PINKY_MCP = 17;
export const PINKY_PIP = 18;

const FINGER_PAIRS = [
  [INDEX_MCP, INDEX_PIP],
  [MIDDLE_MCP, MIDDLE_PIP],
  [RING_MCP, RING_PIP],
  [PINKY_MCP, PINKY_PIP],
];

const EPS = 1e-6;

export const DEFAULT_THRESHOLDS = {
  pitchExt: [10.0, 30.0, 1.0],
  pitchFlex: [12.0, 35.0, 0.75],
  yawUlnar: [8.0, 22.0, 1.0],
  yawRadial: [10.0, 25.0, 0.75],
  roll: [16.0, 42.0, 0.35],
  claw: [12.0, 35.0, 0.6],
  thumb: [12.0, 35.0, 0.5],
};

export const MAX_DESK_PITCH_DEG = 65.0;
export const MAX_DESK_YAW_DEG = 55.0;
export const MAX_DESK_ROLL_DEG = 65.0;

export const STATE_NEUTRAL = "NEUTRAL";
export const STATE_MILD = "MILD";
export const STATE_HIGH = "HIGH";
export const STATE_NON_DESK = "NON_DESK";

export const MILD_SCORE_THRESHOLD = 42.0;
export const HIGH_SCORE_THRESHOLD = 65.0;

export const TIER_CALIBRATING = "CALIBRATING";
export const TIER_ACTIVE = "ACTIVE_STRAIN";
export const TIER_NEUTRAL = "STEADY_NEUTRAL";
export const TIER_IDLE = "IDLE_AWAY";

export const TIER_FPS = {
  [TIER_CALIBRATING]: 15.0,
  [TIER_ACTIVE]: 10.0,
  [TIER_NEUTRAL]: 4.0,
  [TIER_IDLE]: 1.5,
};

const CORRECTION_HINTS = [
  ["Wrist Extension", "Lower palms and relax wrists closer to neutral."],
  ["Wrist Flexion", "Raise wrists slightly so hands stay inline with forearms."],
  ["Ulnar Drift", "Center hands straight over the keyboard instead of angling outward."],
  ["Radial Drift", "Relax wrists inward to straighten your wrist line."],
  ["Wrist Twist", "Level your palms gently and loosen shoulder tension."],
  ["Finger Hover Tension", "Rest fingertips lightly instead of holding them lifted."],
  ["Thumb Reach Strain", "Relax your thumb closer to your palm."],
];

export function hintForIssue(issue) {
  for (const [prefix, hint] of CORRECTION_HINTS) {
    if (issue.startsWith(prefix)) return hint;
  }
  return "Shake out your hands briefly and reset to your neutral pose.";
}

export function normalizeHandedness(label) {
  const s = String(label || "").trim().toLowerCase();
  if (s === "left") return "Left";
  if (s === "right") return "Right";
  throw new Error(`Expected handedness 'Left' or 'Right', got ${JSON.stringify(label)}`);
}

const radToDeg = (r) => (r * 180) / Math.PI;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => Math.hypot(a[0], a[1], a[2]);
const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

function unit(v) {
  const n = norm(v);
  if (n < EPS) return null;
  return [v[0] / n, v[1] / n, v[2] / n];
}

function angleDeg(v1, v2) {
  const u1 = unit(v1);
  const u2 = unit(v2);
  if (!u1 || !u2) return null;
  return radToDeg(Math.acos(clamp(dot(u1, u2), -1, 1)));
}

function det3(m) {
  return (
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
    m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
    m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
  );
}

function transpose3(m) {
  return [
    [m[0][0], m[1][0], m[2][0]],
    [m[0][1], m[1][1], m[2][1]],
    [m[0][2], m[1][2], m[2][2]],
  ];
}

function mul3(a, b) {
  const out = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let i = 0; i < 3; i += 1) {
    for (let j = 0; j < 3; j += 1) {
      out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
    }
  }
  return out;
}

function inv3(m) {
  const d = det3(m);
  if (Math.abs(d) < 1e-12) return null;
  const id = 1 / d;
  return [
    [
      (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * id,
      (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * id,
      (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * id,
    ],
    [
      (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * id,
      (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * id,
      (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * id,
    ],
    [
      (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * id,
      (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * id,
      (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * id,
    ],
  ];
}

function basisFromCols(x, y, n) {
  return [
    [x[0], y[0], n[0]],
    [x[1], y[1], n[1]],
    [x[2], y[2], n[2]],
  ];
}

function gramSchmidtSO3(m) {
  const y = unit([m[0][1], m[1][1], m[2][1]]) || [0, 1, 0];
  const nRaw = [m[0][2], m[1][2], m[2][2]];
  const proj = dot(nRaw, y);
  const n = unit([nRaw[0] - proj * y[0], nRaw[1] - proj * y[1], nRaw[2] - proj * y[2]]) || [0, 0, 1];
  const x = unit(cross(y, n)) || [1, 0, 0];
  return basisFromCols(x, y, n);
}

/**
 * Project a near-rotation 3x3 matrix onto the nearest proper rotation matrix in SO(3)
 * using Higham's polar-decomposition Newton iteration (matches SVD U*Vt).
 */
export function projectToSO3(matrix) {
  let cur = [
    [...matrix[0]],
    [...matrix[1]],
    [...matrix[2]],
  ];
  for (let iter = 0; iter < 8; iter += 1) {
    const invT = inv3(transpose3(cur));
    if (!invT) return gramSchmidtSO3(cur);
    const next = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ];
    let diff = 0;
    for (let i = 0; i < 3; i += 1) {
      for (let j = 0; j < 3; j += 1) {
        next[i][j] = 0.5 * (cur[i][j] + invT[i][j]);
        diff += Math.abs(next[i][j] - cur[i][j]);
      }
    }
    cur = next;
    if (diff < 1e-12) break;
  }
  if (det3(cur) < 0) {
    cur = gramSchmidtSO3(cur);
  }
  return cur;
}

export function landmarksToArray(landmarks) {
  if (!landmarks || landmarks.length !== 21) {
    throw new Error(`Expected 21 hand landmarks, got ${landmarks ? landmarks.length : 0}`);
  }
  return landmarks.map((lm) => {
    const pt = Array.isArray(lm) ? [lm[0], lm[1], lm[2]] : [lm.x, lm.y, lm.z];
    if (!Number.isFinite(pt[0]) || !Number.isFinite(pt[1]) || !Number.isFinite(pt[2])) {
      throw new Error("Hand landmarks contain non-finite values");
    }
    return pt;
  });
}

export function computePalmBasis(points, handedness) {
  const side = normalizeHandedness(handedness);
  const yAxis = unit(sub(points[MIDDLE_MCP], points[WRIST]));
  if (!yAxis) return null;

  const latRaw =
    side === "Right"
      ? sub(points[INDEX_MCP], points[PINKY_MCP])
      : sub(points[PINKY_MCP], points[INDEX_MCP]);

  const nAxis = unit(cross(yAxis, latRaw));
  if (!nAxis) return null;
  const xAxis = unit(cross(yAxis, nAxis));
  if (!xAxis) return null;
  return basisFromCols(xAxis, yAxis, nAxis);
}

export function computeIntrinsicMetrics(points) {
  const fingerAngles = [];
  for (const [mcp, pip] of FINGER_PAIRS) {
    const meta = sub(points[mcp], points[WRIST]);
    const prox = sub(points[pip], points[mcp]);
    const ang = angleDeg(meta, prox);
    if (ang !== null) fingerAngles.push(ang);
  }
  const clawDeg = fingerAngles.length
    ? fingerAngles.reduce((acc, v) => acc + v, 0) / fingerAngles.length
    : 0;
  const thumbDeg = angleDeg(sub(points[INDEX_MCP], points[WRIST]), sub(points[THUMB_TIP], points[THUMB_CMC])) ?? 0;
  const splayDeg = angleDeg(sub(points[INDEX_PIP], points[INDEX_MCP]), sub(points[PINKY_PIP], points[PINKY_MCP])) ?? 0;
  return { clawDeg, thumbDeg, splayDeg };
}

function rotationDistanceDeg(r1, r2) {
  const rel = mul3(transpose3(r1), r2);
  const trace = rel[0][0] + rel[1][1] + rel[2][2];
  return radToDeg(Math.acos(clamp((trace - 1) * 0.5, -1, 1)));
}

function meanMatrix(matrices) {
  const out = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (const m of matrices) {
    for (let i = 0; i < 3; i += 1) {
      for (let j = 0; j < 3; j += 1) {
        out[i][j] += m[i][j];
      }
    }
  }
  const invN = 1 / matrices.length;
  for (let i = 0; i < 3; i += 1) {
    for (let j = 0; j < 3; j += 1) {
      out[i][j] *= invN;
    }
  }
  return out;
}

function percentile(values, p) {
  const sorted = [...values].sort((a, b) => a - b);
  if (sorted.length === 0) return 0;
  const idx = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

export class CalibrationAccumulator {
  constructor(handSide, targetSamples = 18) {
    this.handSide = normalizeHandedness(handSide);
    this.targetSamples = Math.max(1, targetSamples);
    this.bases = [];
    this.intrinsics = [];
  }

  get count() {
    return this.bases.length;
  }

  addSample(points) {
    const basis = computePalmBasis(points, this.handSide);
    if (!basis) return false;
    this.bases.push(basis);
    this.intrinsics.push(computeIntrinsicMetrics(points));
    return true;
  }

  angularSpreadDeg() {
    if (this.bases.length < 2) return 0;
    const meanBasis = projectToSO3(meanMatrix(this.bases));
    const dists = this.bases.map((b) => rotationDistanceDeg(meanBasis, b));
    return percentile(dists, 90);
  }

  isStable(maxSpreadDeg = 14.0) {
    return this.angularSpreadDeg() <= maxSpreadDeg;
  }

  finalize() {
    if (this.bases.length === 0) {
      throw new Error(`No valid calibration samples for ${this.handSide} hand`);
    }
    let bases = this.bases;
    let intrinsics = this.intrinsics;

    if (bases.length >= 6) {
      const initialMean = projectToSO3(meanMatrix(bases));
      const dists = bases.map((b) => rotationDistanceDeg(initialMean, b));
      const cutoff = Math.max(percentile(dists, 50) * 2.0, 6.0);
      const keptIdx = [];
      for (let i = 0; i < dists.length; i += 1) {
        if (dists[i] <= cutoff) keptIdx.push(i);
      }
      if (keptIdx.length >= 4) {
        bases = keptIdx.map((i) => bases[i]);
        intrinsics = keptIdx.map((i) => intrinsics[i]);
      }
    }

    const avgIntrinsic = {};
    for (const key of Object.keys(intrinsics[0])) {
      avgIntrinsic[key] = intrinsics.reduce((acc, s) => acc + s[key], 0) / intrinsics.length;
    }

    return {
      handSide: this.handSide,
      basis: projectToSO3(meanMatrix(bases)),
      intrinsic: avgIntrinsic,
      sampleCount: bases.length,
    };
  }
}

export function decomposeRelativeAngles(baselineBasis, currentBasis, handedness) {
  const side = normalizeHandedness(handedness);
  const rel = mul3(transpose3(baselineBasis), currentBasis);

  const pitchRad = Math.asin(clamp(rel[2][1], -1, 1));
  const cosPitch = Math.cos(pitchRad);

  let yawRad;
  let rollRad;
  if (Math.abs(cosPitch) > 1e-4) {
    yawRad = Math.atan2(-rel[0][1], rel[1][1]);
    rollRad = Math.atan2(-rel[2][0], rel[2][2]);
  } else {
    yawRad = Math.atan2(rel[1][0], rel[0][0]);
    rollRad = 0;
  }

  const pitchDeg = radToDeg(pitchRad);
  let yawDeg = radToDeg(yawRad);
  const rollDeg = radToDeg(rollRad);
  if (side === "Right") yawDeg = -yawDeg;
  return { pitchDeg, yawDeg, rollDeg };
}

export class TimeAwareEMA {
  constructor(tauSec = 0.45, resetGapSec = 2.0) {
    this.tauSec = tauSec;
    this.resetGapSec = resetGapSec;
    this.state = null;
    this.lastTs = null;
  }

  reset() {
    this.state = null;
    this.lastTs = null;
  }

  update(values, timestampSec) {
    if (!this.state || this.lastTs === null) {
      this.state = { ...values };
      this.lastTs = timestampSec;
      return { ...this.state };
    }
    const dt = timestampSec - this.lastTs;
    if (dt > this.resetGapSec || dt < 0) {
      this.state = { ...values };
      this.lastTs = timestampSec;
      return { ...this.state };
    }
    const alpha = dt > 0 ? 1 - Math.exp(-dt / this.tauSec) : 0;
    for (const [k, v] of Object.entries(values)) {
      const prev = this.state[k] ?? v;
      this.state[k] = prev + alpha * (v - prev);
    }
    this.lastTs = timestampSec;
    return { ...this.state };
  }
}

function rampRatio(magnitude, deadzone, fullScale) {
  if (magnitude <= deadzone) return 0;
  if (fullScale <= deadzone) return 1;
  return Math.min(1, (magnitude - deadzone) / (fullScale - deadzone));
}

export function computeStrainScore(
  pitchDeg,
  yawDeg,
  rollDeg,
  clawDeltaDeg,
  thumbDeltaDeg,
  thresholds = DEFAULT_THRESHOLDS
) {
  if (
    Math.abs(rollDeg) > MAX_DESK_ROLL_DEG ||
    Math.abs(pitchDeg) > MAX_DESK_PITCH_DEG ||
    Math.abs(yawDeg) > MAX_DESK_YAW_DEG
  ) {
    return {
      intrinsicScore: 0,
      compositeScore: 0,
      state: STATE_NON_DESK,
      dominantIssue: "Off-desk hand pose",
    };
  }

  const components = [];
  if (pitchDeg >= 0) {
    const [dz, fs, w] = thresholds.pitchExt;
    components.push([rampRatio(pitchDeg, dz, fs) * w, `Wrist Extension +${pitchDeg.toFixed(0)}°`]);
  } else {
    const [dz, fs, w] = thresholds.pitchFlex;
    components.push([rampRatio(-pitchDeg, dz, fs) * w, `Wrist Flexion ${pitchDeg.toFixed(0)}°`]);
  }

  if (yawDeg >= 0) {
    const [dz, fs, w] = thresholds.yawUlnar;
    components.push([rampRatio(yawDeg, dz, fs) * w, `Ulnar Drift +${yawDeg.toFixed(0)}°`]);
  } else {
    const [dz, fs, w] = thresholds.yawRadial;
    components.push([rampRatio(-yawDeg, dz, fs) * w, `Radial Drift ${yawDeg.toFixed(0)}°`]);
  }

  const [dzR, fsR, wR] = thresholds.roll;
  const signR = rollDeg >= 0 ? "+" : "";
  components.push([rampRatio(Math.abs(rollDeg), dzR, fsR) * wR, `Wrist Twist ${signR}${rollDeg.toFixed(0)}°`]);

  const [dzC, fsC, wC] = thresholds.claw;
  const clawRatio = rampRatio(Math.abs(clawDeltaDeg), dzC, fsC);
  components.push([clawRatio * wC, "Finger Hover Tension"]);

  const [dzT, fsT, wT] = thresholds.thumb;
  const thumbRatio = rampRatio(Math.abs(thumbDeltaDeg), dzT, fsT);
  components.push([thumbRatio * wT, "Thumb Reach Strain"]);

  const intrinsicScore = Math.min(100, 100 * Math.max(clawRatio * wC, thumbRatio * wT));

  let peakVal = -1;
  let peakLabel = "Neutral";
  let nonStrainProb = 1;
  for (const [val, label] of components) {
    if (val > peakVal) {
      peakVal = val;
      peakLabel = label;
    }
    nonStrainProb *= 1 - clamp(val, 0, 1);
  }
  const compositeScore = Math.min(100, 100 * (1 - nonStrainProb));

  let state = STATE_NEUTRAL;
  if (compositeScore >= HIGH_SCORE_THRESHOLD) state = STATE_HIGH;
  else if (compositeScore >= MILD_SCORE_THRESHOLD) state = STATE_MILD;

  return {
    intrinsicScore,
    compositeScore,
    state,
    dominantIssue: peakVal > 0.05 ? peakLabel : "Neutral",
  };
}

export class HandPostureAnalyzer {
  constructor(tauSec = 0.45, resetGapSec = 2.0) {
    this.tauSec = tauSec;
    this.resetGapSec = resetGapSec;
    this.baselines = {};
    this.filters = {};
  }

  setBaseline(baseline) {
    const side = normalizeHandedness(baseline.handSide);
    this.baselines[side] = {
      handSide: side,
      basis: projectToSO3(baseline.basis),
      intrinsic: { ...baseline.intrinsic },
      sampleCount: baseline.sampleCount ?? 1,
    };
    this.filters[side] = new TimeAwareEMA(this.tauSec, this.resetGapSec);
  }

  clearBaselines() {
    this.baselines = {};
    this.filters = {};
  }

  hasAnyBaseline() {
    return Object.keys(this.baselines).length > 0;
  }

  analyze(landmarks, handedness, timestampSec) {
    const side = normalizeHandedness(handedness);
    const baseline = this.baselines[side];
    if (!baseline) return null;

    const points = landmarksToArray(landmarks);
    const currentBasis = computePalmBasis(points, side);
    if (!currentBasis) return null;

    const { pitchDeg, yawDeg, rollDeg } = decomposeRelativeAngles(baseline.basis, currentBasis, side);
    const intrinsic = computeIntrinsicMetrics(points);
    const raw = {
      pitchDeg,
      yawDeg,
      rollDeg,
      clawDeltaDeg: intrinsic.clawDeg - (baseline.intrinsic.clawDeg ?? 0),
      thumbDeltaDeg: intrinsic.thumbDeg - (baseline.intrinsic.thumbDeg ?? 0),
      splayDeltaDeg: intrinsic.splayDeg - (baseline.intrinsic.splayDeg ?? 0),
    };

    if (!this.filters[side]) this.filters[side] = new TimeAwareEMA(this.tauSec, this.resetGapSec);
    const s = this.filters[side].update(raw, timestampSec);

    const scored = computeStrainScore(
      s.pitchDeg,
      s.yawDeg,
      s.rollDeg,
      s.clawDeltaDeg,
      s.thumbDeltaDeg
    );

    return {
      handSide: side,
      ...s,
      ...scored,
    };
  }
}

export class SustainedStrainEngine {
  constructor({
    sustainedSec = 45.0,
    cooldownSec = 300.0,
    warnThreshold = MILD_SCORE_THRESHOLD,
    highThreshold = HIGH_SCORE_THRESHOLD,
    neutralRecoveryRate = 1.5,
    awayRecoveryRate = 2.5,
  } = {}) {
    this.sustainedSec = Math.max(1, sustainedSec);
    this.cooldownSec = Math.max(0, cooldownSec);
    this.warnThreshold = warnThreshold;
    this.highThreshold = highThreshold;
    this.neutralRecoveryRate = neutralRecoveryRate;
    this.awayRecoveryRate = awayRecoveryRate;
    this.strainLoadSec = 0;
    this.lastAlertSec = null;
    this.state = "NEUTRAL";
    this.peakScore = 0;
    this.dominantHand = "Right";
    this.dominantIssue = "Neutral";
  }

  reset() {
    this.strainLoadSec = 0;
    this.peakScore = 0;
    this.dominantIssue = "Neutral";
    this.state = "NEUTRAL";
  }

  update(handMetrics, dtSec, nowSec, { paused = false, calibrated = true } = {}) {
    const dt = clamp(dtSec, 0, 2.0);
    if (!calibrated) {
      this.reset();
      this.state = "UNCALIBRATED";
      return null;
    }
    if (paused) {
      this.strainLoadSec = Math.max(0, this.strainLoadSec - dt * this.awayRecoveryRate);
      if (this.strainLoadSec === 0) {
        this.peakScore = 0;
        this.dominantIssue = "Neutral";
      }
      this.state = "PAUSED";
      return null;
    }

    const inCooldown = this.lastAlertSec !== null && nowSec - this.lastAlertSec < this.cooldownSec;
    if (!handMetrics || handMetrics.length === 0) {
      this.strainLoadSec = Math.max(0, this.strainLoadSec - dt * this.awayRecoveryRate);
      if (this.strainLoadSec === 0) {
        this.peakScore = 0;
        this.dominantIssue = "Neutral";
      }
      this.state = inCooldown ? "COOLDOWN" : "AWAY";
      return null;
    }

    const active = handMetrics.filter((m) => m.state !== STATE_NON_DESK);
    if (active.length === 0) {
      this.strainLoadSec = Math.max(0, this.strainLoadSec - dt * this.neutralRecoveryRate);
      if (this.strainLoadSec === 0) {
        this.peakScore = 0;
        this.dominantIssue = "Neutral";
      }
      this.state = inCooldown ? "COOLDOWN" : "OFF_POSE";
      return null;
    }

    const worst = active.reduce((best, cur) => (cur.compositeScore > best.compositeScore ? cur : best));
    if (worst.compositeScore >= this.highThreshold) {
      this.strainLoadSec += dt * 1.5;
      if (worst.compositeScore >= this.peakScore) {
        this.peakScore = worst.compositeScore;
        this.dominantHand = worst.handSide;
        this.dominantIssue = worst.dominantIssue;
      }
      this.state = inCooldown ? "COOLDOWN" : "HIGH_STRAIN";
    } else if (worst.compositeScore >= this.warnThreshold) {
      this.strainLoadSec += dt * 1.0;
      if (worst.compositeScore >= this.peakScore || this.dominantIssue === "Neutral") {
        this.peakScore = worst.compositeScore;
        this.dominantHand = worst.handSide;
        this.dominantIssue = worst.dominantIssue;
      }
      this.state = inCooldown ? "COOLDOWN" : "ELEVATED";
    } else {
      this.strainLoadSec = Math.max(0, this.strainLoadSec - dt * this.neutralRecoveryRate);
      if (this.strainLoadSec === 0) {
        this.peakScore = 0;
        this.dominantIssue = "Neutral";
      }
      this.state = inCooldown ? "COOLDOWN" : "NEUTRAL";
    }

    if (this.strainLoadSec >= this.sustainedSec && !inCooldown) {
      const issue = this.dominantIssue !== "Neutral" ? this.dominantIssue : worst.dominantIssue;
      const hand = this.dominantHand || worst.handSide;
      const peak = Math.max(this.peakScore, worst.compositeScore);
      const sustained = this.strainLoadSec;
      const title = "ErgoPulse — Sustained Wrist Strain";
      const message = `${hand} hand: ${issue} (${sustained.toFixed(0)}s load). ${hintForIssue(issue)}`;
      this.lastAlertSec = nowSec;
      this.strainLoadSec = this.sustainedSec * 0.35;
      this.peakScore = 0;
      this.state = "COOLDOWN";
      return { handSide: hand, dominantIssue: issue, peakScore: peak, sustainedSeconds: sustained, title, message };
    }
    return null;
  }
}

export class AdaptiveFPSScheduler {
  constructor(steadyNeutralAfterSec = 5.0, awayAfterSec = 8.0, activeScoreThreshold = 35.0) {
    this.steadyNeutralAfterSec = steadyNeutralAfterSec;
    this.awayAfterSec = awayAfterSec;
    this.activeScoreThreshold = activeScoreThreshold;
    this.lastHandSeenSec = null;
    this.lastActiveSec = null;
    this.currentTier = TIER_IDLE;
  }

  selectTier(nowSec, handsPresent, maxScore, { calibrating = false, paused = false } = {}) {
    if (calibrating) {
      this.currentTier = TIER_CALIBRATING;
      return { tier: this.currentTier, fps: TIER_FPS[this.currentTier] };
    }
    if (paused) {
      this.currentTier = TIER_IDLE;
      return { tier: this.currentTier, fps: TIER_FPS[this.currentTier] };
    }
    if (handsPresent) {
      if (this.lastHandSeenSec === null || nowSec - this.lastHandSeenSec > 2.0) {
        this.lastActiveSec = nowSec;
      }
      this.lastHandSeenSec = nowSec;
      if (maxScore >= this.activeScoreThreshold) this.lastActiveSec = nowSec;

      if (this.lastActiveSec !== null && nowSec - this.lastActiveSec >= this.steadyNeutralAfterSec) {
        this.currentTier = TIER_NEUTRAL;
      } else {
        this.currentTier = TIER_ACTIVE;
      }
    } else if (this.lastHandSeenSec === null || nowSec - this.lastHandSeenSec >= this.awayAfterSec) {
      this.currentTier = TIER_IDLE;
    } else {
      this.currentTier = TIER_NEUTRAL;
    }
    return { tier: this.currentTier, fps: TIER_FPS[this.currentTier] };
  }
}
