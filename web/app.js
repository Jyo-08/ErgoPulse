import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/vision_bundle.mjs";
import {
  AdaptiveFPSScheduler,
  CalibrationAccumulator,
  HandPostureAnalyzer,
  STATE_HIGH,
  STATE_MILD,
  STATE_NON_DESK,
  SustainedStrainEngine,
  normalizeHandedness,
} from "./geometry.js";

const WASM_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm";
const MODEL_CDN =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task";
const STORAGE_BASELINES = "ergopulse.baselines.v1";
const STORAGE_ALERTS = "ergopulse.alerts.v1";

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const ui = {
  brandDot: document.getElementById("brandDot"),
  stageEl: document.getElementById("stageEl"),
  videoEl: document.getElementById("videoEl"),
  canvasEl: document.getElementById("canvasEl"),
  overlayEl: document.getElementById("overlayEl"),
  overlayStatus: document.getElementById("overlayStatus"),
  statePill: document.getElementById("statePill"),
  fpsPill: document.getElementById("fpsPill"),
  startBtn: document.getElementById("startBtn"),
  stopBtn: document.getElementById("stopBtn"),
  calibBtn: document.getElementById("calibBtn"),
  pauseBtn: document.getElementById("pauseBtn"),
  hideBtn: document.getElementById("hideBtn"),
  testAlertBtn: document.getElementById("testAlertBtn"),
  resetCalibBtn: document.getElementById("resetCalibBtn"),
  timerLabel: document.getElementById("timerLabel"),
  calibStatus: document.getElementById("calibStatus"),
  timerFill: document.getElementById("timerFill"),
  handsContainer: document.getElementById("handsContainer"),
  sustainedInput: document.getElementById("sustainedInput"),
  cooldownInput: document.getElementById("cooldownInput"),
  alertList: document.getElementById("alertList"),
  toastEl: document.getElementById("toastEl"),
  toastTitle: document.getElementById("toastTitle"),
  toastBody: document.getElementById("toastBody"),
};

const ctx = ui.canvasEl.getContext("2d");

const analyzer = new HandPostureAnalyzer();
const engine = new SustainedStrainEngine({ sustainedSec: 45, cooldownSec: 300 });
const scheduler = new AdaptiveFPSScheduler();

let handLandmarker = null;
let stream = null;
let running = false;
let paused = false;
let hidePreview = false;
let rafId = null;
let lastInferMs = 0;
let lastTimestampMs = 0;
let lastLoopSec = 0;
let countdownUntilSec = null;
let calibratingUntilSec = null;
let calibAccumulators = {};
let toastTimer = null;
let alertHistory = [];

function stateStyle(state) {
  if (state === "HIGH_STRAIN" || state === STATE_HIGH) return { cls: "high", color: "#f87171", text: "POSTURE: HIGH STRAIN" };
  if (state === "ELEVATED" || state === STATE_MILD) return { cls: "mild", color: "#fbbf24", text: "POSTURE: MILD STRAIN" };
  if (state === "NEUTRAL") return { cls: "ok", color: "#34d399", text: "POSTURE: OK" };
  if (state === "COUNTDOWN") return { cls: "calib", color: "#60a5fa", text: "CALIBRATION COUNTDOWN" };
  if (state === "CALIBRATING") return { cls: "calib", color: "#60a5fa", text: "CALIBRATING — HOLD STILL" };
  if (state === "COOLDOWN") return { cls: "cooldown", color: "#c084fc", text: "ALERT COOLDOWN" };
  if (state === "OFF_POSE" || state === STATE_NON_DESK) return { cls: "", color: "#94a3b8", text: "OFF-DESK POSE (IGNORED)" };
  if (state === "PAUSED") return { cls: "", color: "#94a3b8", text: "PAUSED" };
  if (state === "AWAY") return { cls: "", color: "#94a3b8", text: "HANDS AWAY" };
  if (state === "UNCALIBRATED") return { cls: "", color: "#94a3b8", text: "UNCALIBRATED" };
  return { cls: "", color: "#94a3b8", text: state };
}

function showToast(title, body) {
  ui.toastTitle.textContent = title;
  ui.toastBody.textContent = body;
  ui.toastEl.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ui.toastEl.classList.add("hidden"), 6000);
}

async function notifyUser(title, body, recordInLog = false) {
  showToast(title, body);
  if ("Notification" in window && Notification.permission === "granted") {
    try {
      new Notification(title, { body });
    } catch {
      // In-page toast already displayed
    }
  }
  if (recordInLog) {
    alertHistory.unshift({ ts: new Date().toLocaleTimeString(), title, body });
    alertHistory = alertHistory.slice(0, 12);
    try {
      localStorage.setItem(STORAGE_ALERTS, JSON.stringify(alertHistory));
    } catch {
      // Ignore storage quota errors
    }
    renderAlerts();
  }
}

function renderAlerts() {
  if (!alertHistory.length) {
    ui.alertList.innerHTML = '<li class="empty">No alerts yet.</li>';
    return;
  }
  ui.alertList.innerHTML = alertHistory
    .map((a) => `<li><strong>${a.ts}</strong> &middot; ${a.body}</li>`)
    .join("");
}

function updateBaselineLabel() {
  const sides = Object.keys(analyzer.baselines).sort();
  ui.calibStatus.textContent = sides.length ? `Saved: ${sides.join(", ")}` : "No baseline saved";
}

function saveBaselines() {
  try {
    localStorage.setItem(STORAGE_BASELINES, JSON.stringify(analyzer.baselines));
  } catch {
    // Ignore storage quota errors
  }
  updateBaselineLabel();
}

function loadLocalState() {
  try {
    const raw = localStorage.getItem(STORAGE_BASELINES);
    if (raw) {
      const parsed = JSON.parse(raw);
      for (const baseline of Object.values(parsed)) {
        analyzer.setBaseline(baseline);
      }
    }
    const rawAlerts = localStorage.getItem(STORAGE_ALERTS);
    if (rawAlerts) alertHistory = JSON.parse(rawAlerts) || [];
  } catch {
    // Start fresh if localStorage is corrupt
  }
  updateBaselineLabel();
  renderAlerts();
}

async function loadLandmarker() {
  if (handLandmarker) return handLandmarker;
  ui.overlayStatus.textContent = "Loading MediaPipe HandLandmarker model (stays cached in browser)...";
  const vision = await FilesetResolver.forVisionTasks(WASM_CDN);
  // Prefer local ../hand_landmarker.task when served from repo root, fall back to Google Storage
  let modelAssetPath = MODEL_CDN;
  try {
    const probe = await fetch("../hand_landmarker.task", { method: "HEAD" });
    if (probe.ok) modelAssetPath = "../hand_landmarker.task";
  } catch {
    // Keep CDN fallback
  }
  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath, delegate: "GPU" },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  return handLandmarker;
}

function drawSkeletons(result, width, height) {
  if (!result || !result.landmarks) return;
  for (const handLms of result.landmarks) {
    const pts = handLms.map((lm) => [(1 - lm.x) * width, lm.y * height]);
    ctx.strokeStyle = "rgba(167, 243, 208, 0.8)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.moveTo(pts[a][0], pts[a][1]);
      ctx.lineTo(pts[b][0], pts[b][1]);
    }
    ctx.stroke();

    ctx.fillStyle = "#34d399";
    for (const [px, py] of pts) {
      ctx.beginPath();
      ctx.arc(px, py, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function renderHands(metricsList) {
  if (!metricsList.length) {
    const text = analyzer.hasAnyBaseline()
      ? "No calibrated hands in frame."
      : "Press Calibrate (C) and rest hands flat to begin.";
    ui.handsContainer.innerHTML = `<div class="hand-card"><div class="hand-issue" style="color:var(--muted);">${text}</div></div>`;
    return;
  }
  ui.handsContainer.innerHTML = metricsList
    .map((m) => {
      const style = stateStyle(m.state);
      const scoreText = m.state === STATE_NON_DESK ? "OFF" : m.compositeScore.toFixed(0);
      return `
        <div class="hand-card">
          <div class="hand-header">
            <strong>${m.handSide} Hand</strong>
            <span class="pill ${style.cls}">${scoreText} &middot; ${m.state}</span>
          </div>
          <div class="hand-angles">
            <span>P ${m.pitchDeg >= 0 ? "+" : ""}${m.pitchDeg.toFixed(0)}&deg;</span>
            <span>Y ${m.yawDeg >= 0 ? "+" : ""}${m.yawDeg.toFixed(0)}&deg;</span>
            <span>R ${m.rollDeg >= 0 ? "+" : ""}${m.rollDeg.toFixed(0)}&deg;</span>
          </div>
          <div class="hand-issue">${m.dominantIssue}</div>
        </div>`;
    })
    .join("");
}

function renderFrameStatus(statusKey, tier, targetFps) {
  const style = stateStyle(statusKey);
  ui.statePill.className = `pill ${style.cls}`;
  ui.statePill.textContent = style.text;
  ui.brandDot.style.background = style.color;
  ui.brandDot.style.boxShadow = `0 0 14px ${style.color}`;
  ui.fpsPill.textContent = `${tier} (${targetFps.toFixed(1)} FPS)`;

  const pct = Math.min(100, (engine.strainLoadSec / engine.sustainedSec) * 100);
  ui.timerLabel.textContent = `${engine.strainLoadSec.toFixed(1)}s / ${engine.sustainedSec.toFixed(0)}s load`;
  ui.timerFill.style.width = `${pct}%`;
  ui.timerFill.style.background = style.color;
}

function startCalibration() {
  if (!running) return;
  calibAccumulators = {};
  calibratingUntilSec = null;
  countdownUntilSec = performance.now() / 1000 + 2.0;
  showToast("Calibration Countdown", "Rest hands neutrally on keyboard/desk (2.0s)...");
}

function loop(nowMs) {
  if (!running) return;
  rafId = requestAnimationFrame(loop);

  const nowSec = nowMs / 1000;
  const targetPeriodMs = 1000 / (scheduler.currentTier === "CALIBRATING" ? 15 : scheduler.currentTier === "ACTIVE_STRAIN" ? 10 : scheduler.currentTier === "STEADY_NEUTRAL" ? 4 : 1.5);
  if (nowMs - lastInferMs < targetPeriodMs - 4) return;

  if (ui.videoEl.readyState < 2) return;
  const dtSec = lastLoopSec > 0 ? nowSec - lastLoopSec : 0.1;
  lastLoopSec = nowSec;
  lastInferMs = nowMs;

  const tsMs = Math.max(lastTimestampMs + 1, Math.floor(nowMs));
  lastTimestampMs = tsMs;

  const result = handLandmarker.detectForVideo(ui.videoEl, tsMs);
  const handsPresent = Boolean(result.worldLandmarks && result.worldLandmarks.length);

  if (countdownUntilSec !== null && nowSec >= countdownUntilSec) {
    countdownUntilSec = null;
    calibAccumulators = {};
    calibratingUntilSec = nowSec + 1.5;
    showToast("Recording Baseline", "Hold completely still for 1.5s...");
  }

  const inCalib = countdownUntilSec !== null || calibratingUntilSec !== null;
  const metricsList = [];

  if (handsPresent) {
    for (let i = 0; i < result.worldLandmarks.length; i += 1) {
      const worldLms = result.worldLandmarks[i];
      const rawSide = result.handednesses?.[i]?.[0]?.categoryName || "Right";
      let side;
      try {
        side = normalizeHandedness(rawSide);
      } catch {
        continue;
      }

      if (calibratingUntilSec !== null) {
        if (!calibAccumulators[side]) {
          calibAccumulators[side] = new CalibrationAccumulator(side, 18);
        }
        calibAccumulators[side].addSample(worldLms.map((lm) => [lm.x, lm.y, lm.z]));
      } else if (countdownUntilSec === null && !paused) {
        const m = analyzer.analyze(worldLms, side, nowSec);
        if (m) metricsList.push(m);
      }
    }
  }

  if (calibratingUntilSec !== null && nowSec >= calibratingUntilSec) {
    const saved = [];
    const rejected = [];
    for (const [side, acc] of Object.entries(calibAccumulators)) {
      if (acc.count < 5) {
        rejected.push(`${side} (too few frames)`);
      } else if (!acc.isStable(14.0)) {
        rejected.push(`${side} (moved ${acc.angularSpreadDeg().toFixed(0)}° — hold still)`);
      } else {
        const baseline = acc.finalize();
        analyzer.setBaseline(baseline);
        saved.push(`${side} (${baseline.sampleCount} frames)`);
      }
    }
    calibAccumulators = {};
    calibratingUntilSec = null;
    engine.reset();
    if (saved.length) {
      saveBaselines();
      const msg = `Calibrated ${saved.join(", ")}${rejected.length ? ` | Skipped: ${rejected.join(", ")}` : ""}`;
      notifyUser("ErgoPulse", msg, false);
    } else if (rejected.length) {
      notifyUser("ErgoPulse — Retry Calibration", `Rejected: ${rejected.join(", ")}`, false);
    } else {
      showToast("Calibration Failed", "No hand detected — keep hands visible and press C.");
    }
  }

  const maxScore = metricsList
    .filter((m) => m.state !== STATE_NON_DESK)
    .reduce((mx, m) => Math.max(mx, m.compositeScore), 0);

  const { tier, fps } = scheduler.selectTier(nowSec, handsPresent, maxScore, {
    calibrating: inCalib,
    paused,
  });

  const alertEvent = engine.update(metricsList, dtSec, nowSec, {
    paused: paused || inCalib,
    calibrated: analyzer.hasAnyBaseline(),
  });
  if (alertEvent) {
    notifyUser(alertEvent.title, alertEvent.message, true);
  }

  // Draw mirrored preview canvas
  const w = ui.canvasEl.width;
  const h = ui.canvasEl.height;
  ctx.save();
  ctx.clearRect(0, 0, w, h);
  if (!hidePreview) {
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(ui.videoEl, 0, 0, w, h);
    ctx.restore();
    drawSkeletons(result, w, h);
  } else {
    ctx.restore();
    ctx.fillStyle = "#0a0d11";
    ctx.fillRect(0, 0, w, h);
  }

  const statusKey =
    countdownUntilSec !== null
      ? "COUNTDOWN"
      : calibratingUntilSec !== null
        ? "CALIBRATING"
        : engine.state;
  renderFrameStatus(statusKey, tier, fps);
  renderHands(metricsList);
}

async function startCamera() {
  ui.startBtn.disabled = true;
  try {
    await loadLandmarker();
    if ("Notification" in window && Notification.permission === "default") {
      Notification.requestPermission().catch(() => {});
    }
    ui.overlayStatus.textContent = "Requesting camera access...";
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15, max: 30 } },
      audio: false,
    });
    ui.videoEl.srcObject = stream;
    await ui.videoEl.play();

    engine.sustainedSec = Math.max(5, Number(ui.sustainedInput.value) || 45);
    engine.cooldownSec = Math.max(10, Number(ui.cooldownInput.value) || 300);
    lastLoopSec = performance.now() / 1000;
    running = true;
    paused = false;

    ui.overlayEl.classList.add("hidden");
    ui.calibBtn.disabled = false;
    ui.pauseBtn.disabled = false;
    ui.hideBtn.disabled = false;
    ui.stopBtn.disabled = false;
    ui.overlayStatus.textContent = "";
    rafId = requestAnimationFrame(loop);
  } catch (err) {
    ui.overlayStatus.textContent = `Error: ${err.message || err}`;
    ui.startBtn.disabled = false;
  }
}

function stopCamera() {
  running = false;
  if (rafId !== null) cancelAnimationFrame(rafId);
  rafId = null;
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  ui.videoEl.srcObject = null;
  ui.overlayEl.classList.remove("hidden");
  ui.startBtn.disabled = false;
  ui.calibBtn.disabled = true;
  ui.pauseBtn.disabled = true;
  ui.hideBtn.disabled = true;
  ui.stopBtn.disabled = true;
  engine.reset();
  renderFrameStatus("AWAY", "IDLE_AWAY", 1.5);
}

// Event bindings
ui.startBtn.addEventListener("click", startCamera);
ui.stopBtn.addEventListener("click", stopCamera);
ui.calibBtn.addEventListener("click", startCalibration);
ui.pauseBtn.addEventListener("click", () => {
  paused = !paused;
  ui.pauseBtn.textContent = paused ? "Resume (P)" : "Pause (P)";
});
ui.hideBtn.addEventListener("click", () => {
  hidePreview = !hidePreview;
  ui.stageEl.classList.toggle("stage-hidden", hidePreview);
  ui.hideBtn.textContent = hidePreview ? "Show Preview (H)" : "Hide Preview (H)";
});
ui.testAlertBtn.addEventListener("click", () => {
  notifyUser("ErgoPulse", "Test alert: notifications are working.", false);
});
ui.resetCalibBtn.addEventListener("click", () => {
  analyzer.clearBaselines();
  engine.reset();
  localStorage.removeItem(STORAGE_BASELINES);
  updateBaselineLabel();
  showToast("Baseline Cleared", "Press C to calibrate a fresh neutral pose.");
});
ui.sustainedInput.addEventListener("change", () => {
  engine.sustainedSec = Math.max(5, Number(ui.sustainedInput.value) || 45);
});
ui.cooldownInput.addEventListener("change", () => {
  engine.cooldownSec = Math.max(10, Number(ui.cooldownInput.value) || 300);
});

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  const k = e.key.toLowerCase();
  if (k === "c") startCalibration();
  else if (k === "p" && running) ui.pauseBtn.click();
  else if (k === "h" && running) ui.hideBtn.click();
  else if (k === "t") ui.testAlertBtn.click();
});

loadLocalState();
