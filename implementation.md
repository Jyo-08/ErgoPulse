# ErgoPulse — Implementation Plan & Engineering Specification

> **Status:** Planning & architecture blueprint only (no application code written yet).  
> **Target Hardware / OS:** MacBook Neo (`Apple A18 Pro`, 8 GB RAM, `macOS 26.6.2`)  
> **Target Directory:** `/Users/jyotish/Desktop/ergopulse/`

---

## 1. Environment & Pre-Flight Reality Check

Before writing code, one critical environment constraint was detected in this workspace:

| Check | Observed State | Impact & Action Required |
| :--- | :--- | :--- |
| **Hardware & RAM** | `Apple A18 Pro`, `8 GB` unified memory | Plenty of headroom if capture stays at `640x480`, frame buffers stay unqueued (`BUFFERSIZE=1`), and adaptive FPS throttles down during steady/idle states. |
| **macOS Version** | `macOS 26.6.2` (`BuildVersion: 25G83`) | Requires explicit Camera permission (`Privacy & Security → Camera`) for Terminal/IDE and Notification permission (`Script Editor` / host terminal) for `osascript`. |
| **Existing `.venv`** | `Python 3.15.2` with `mediapipe 1.5.0`, `opencv-python 5.1.0.95`, `numpy 2.5.5` installed | **Verified working:** `cv2`, `mediapipe.tasks.python.vision`, and `numpy` all import cleanly. Note: `mediapipe 1.5.0` transitively imports `matplotlib 3.11.2` (cold font-cache initialization can add startup latency if `~/.matplotlib` isn't writable; keep `MPLCONFIGDIR` writable if needed). |
| **Model Asset** | `hand_landmarker.task` present (`7.82 MB` / `7,819,105 bytes`) | Ready for MediaPipe Tasks `HandLandmarker` (`BaseOptions(model_asset_path="hand_landmarker.task")`). Keep a startup existence check + download fallback instructions in `README.md`. |

---

## 2. How ErgoPulse Works (End-to-End Runtime Architecture)

```text
┌───────────────────────────┐
│  FaceTime HD Webcam (RAM) │  640x480 @ AVFoundation, BUFFERSIZE=1
└─────────────┬─────────────┘
              │ raw BGR frame (overwritten each cycle; never saved to disk)
              ▼
┌───────────────────────────┐
│   Adaptive FPS Scheduler  │  Active/Alert: 12-15 FPS | Neutral: 4-5 FPS | Away: 1-2 FPS
└─────────────┬─────────────┘
              │ BGR -> RGB + strictly monotonic timestamp_ms
              ▼
┌───────────────────────────┐
│ MediaPipe HandLandmarker  │  Tasks API (RunningMode.VIDEO, float16, num_hands=2)
│  hand_landmarker.task     │  Outputs: hand_landmarks (2D HUD) + hand_world_landmarks (3D m)
└─────────────┬─────────────┘
              │ 21 metric 3D landmarks/hand + handedness
              ▼
┌───────────────────────────┐
│        geometry.py        │  1. Build 3D palm basis R(t) from landmarks 0, 5, 9, 17
│                           │  2. Compare against calibrated neutral R0: dR = R0^T * R(t)
│                           │  3. Extract Pitch (ext/flex), Yaw (ulnar/radial), Roll + clawing
│                           │  4. Time-aware EMA smoothing: alpha = 1 - exp(-dt / tau)
│                           │  5. Output Composite Strain Score (0-100) per hand
└──────┬──────────────┬─────┘
       │              │
       ▼              ▼
┌──────────────┐ ┌───────────────────────────┐
│  OpenCV HUD  │ │ Sustained Strain Engine   │  Leaky-bucket accumulator + hysteresis
│ (Optional/H) │ │  (state machine in main)  │  (ignores brief reaches; catches chronic load)
└──────────────┘ └──────┬──────────────┬─────┘
                        │              │
          (every 5s/batch)             │ (when sustained >= threshold & cooldown elapsed)
                        ▼              ▼
               ┌──────────────┐ ┌──────────────────────────┐
               │   store.py   │ │ macOS osascript Notifier │
               │ ergopulse.db │ │ (async thread, debounced)│
               └──────────────┘ └──────────────────────────┘
```

### Why This Works Without Tracking Elbows
MediaPipe `HandLandmarker` outputs **21 hand landmarks (`0–20`)** and does **not** track the forearm or elbow. ErgoPulse solves this through two complementary techniques:
1. **Pose-Relative Calibration (`C`):** When the user rests their hands in a healthy neutral typing/trackpad pose and presses `C`, ErgoPulse captures ~15–20 valid frames (~1.5s) and builds a per-hand (`Left`, `Right`) orthonormal 3D reference frame $\mathbf{R}_0 \in SO(3)$ relative to the stationary laptop webcam. All subsequent wrist pitch (extension/flexion), yaw (ulnar/radial deviation), and roll (pronation/supination tilt) angles are measured as relative 3D rotations $\Delta\mathbf{R} = \mathbf{R}_0^\top \mathbf{R}(t)$.
2. **Intrinsic Hand Tension Metrics:** Independent of forearm drift across the keyboard or trackpad, `geometry.py` also tracks MCP-to-PIP finger hyperextension ("hovering claws") and thumb abduction/reach deltas relative to calibration.

---

## 3. Target Folder Structure & File Responsibilities

```text
ergopulse/
├── hand_landmarker.task   # Official MediaPipe float16 HandLandmarker task bundle
├── ergopulse.db           # Auto-created SQLite database (WAL mode, telemetry + calibration)
├── geometry.py            # 3D palm basis, calibration math, strain scoring, time-aware EMA
├── store.py               # Thread-safe/buffered SQLite persistence & retention cleanup
├── main.py                # Capture loop, adaptive FPS, strain state machine, HUD, osascript
├── requirements.txt       # Pinned compatible dependencies (opencv-python, mediapipe, numpy)
├── implementation.md      # This architecture & implementation plan
└── README.md              # Setup guide, calibration workflow, hotkeys, ergonomic metrics
```

---

## 4. Detailed Module Specifications

### 4.1 `requirements.txt` & Model Asset
- **Dependencies (verified in `.venv`):**
  - `opencv-python==5.1.0.95` (or `>=5.1,<6`)
  - `mediapipe==1.5.0` (or `>=1.5,<2`, Tasks API `vision.HandLandmarker`)
  - `numpy==2.5.5` (or `>=2.5,<3`)
- **Model Asset (`hand_landmarker.task`):**
  - Already downloaded in `/Users/jyotish/Desktop/ergopulse/hand_landmarker.task` (`7.82 MB`).
  - Official URL (for `README.md` reproducibility): `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`
  - Verify present on startup in `main.py`; fail fast with a clear setup message if missing (no silent background downloads at runtime).

---

### 4.2 `geometry.py` — 3D Biomechanical Math & Time-Aware EMA

#### Landmark Selection (`hand_world_landmarks`, metric meters)
- `0` (`WRIST`): $W$
- `5` (`INDEX_FINGER_MCP`): $I$
- `9` (`MIDDLE_FINGER_MCP`): $M$
- `17` (`PINKY_MCP`): $P$
- Proximal finger joints (`6`, `10`, `14`, `18`) & thumb (`1`, `2`, `4`) for intrinsic posture metrics.

#### Orthonormal Palm Basis $\mathbf{R}(t) = [\hat{x}, \hat{y}, \hat{n}]$
1. **Longitudinal axis (wrist $\to$ middle knuckle):**
   $$\hat{y} = \text{normalize}(M - W)$$
2. **Lateral axis (pinky $\to$ index knuckle, handedness-consistent):**
   $$\vec{l} = I - P \quad (\text{or } P - I \text{ for opposite hand so } \hat{n} \text{ consistently exits dorsal back of hand})$$
3. **Palm normal:**
   $$\hat{n} = \text{normalize}(\hat{y} \times \vec{l})$$
4. **Re-orthogonalized lateral axis:**
   $$\hat{x} = \text{normalize}(\hat{y} \times \hat{n})$$
   Guard against degenerate/occluded triangles (`||cross|| < 1e-6` skips frame cleanly instead of dividing by zero).

#### Calibration Averaging (`C` Key)
- A single frame has ~1–2° landmark jitter. Pressing `C` initiates a **1.5-second multi-frame capture** (collecting up to 15–20 high-confidence frames per detected hand).
- Average the collected basis matrices elementwise and project the mean matrix $\bar{\mathbf{M}}$ back onto $SO(3)$ via SVD ($\bar{\mathbf{M}} = U \Sigma V^\top \implies \mathbf{R}_0 = U \text{diag}(1, 1, \det(UV^\top)) V^\top$).
- Store $\mathbf{R}_0$ and resting intrinsic angles for `"Left"` and `"Right"` separately (handles one-handed calibration gracefully if only trackpad hand is visible, or both hands on keyboard).

#### Relative Strain Angles ($\Delta\mathbf{R} = \mathbf{R}_0^\top \mathbf{R}(t)$)
Decomposing $\Delta\mathbf{R}$ into anatomical axes relative to neutral baseline:
- **Pitch ($\theta_{\text{pitch}}$, Wrist Extension / Flexion):** Upward/downward bend around $\hat{x}_0$. Extension (bending knuckles up off desk) is weighted heavier for carpal tunnel pressure than mild flexion.
- **Yaw ($\theta_{\text{yaw}}$, Ulnar / Radial Deviation):** Side-to-side bend around $\hat{n}_0$ (pinky-side ulnar drift is a classic keyboard RSI driver).
- **Roll ($\theta_{\text{roll}}$, Pronation / Supination Twist):** Axial twist around $\hat{y}_0$.
- **Intrinsic Posture Delta ($\Delta_{\text{claw}}$, $\Delta_{\text{thumb}}$):** Average MCP extension angle across fingers (`0→5→6`, `0→9→10`, etc.) minus calibrated resting finger curl, plus thumb-to-index abduction reach.

#### Time-Aware Exponential Moving Average (EMA)
Because adaptive FPS shifts between `15 FPS` (`dt ≈ 0.067s`) and `4 FPS` (`dt ≈ 0.25s`), a fixed smoothing factor $\alpha$ would behave inconsistently. Instead, compute $\alpha$ from elapsed time $\Delta t$:
$$\alpha(\Delta t) = 1 - \exp\left(-\frac{\Delta t}{\tau}\right), \quad \tau \approx 0.45\text{ s}$$
- Reset filter state cleanly when a hand disappears for `> 2.0s` so stale angles don't bleed into re-entry.

#### Composite Strain Score (`0–100`)
Each axis has a **healthy deadzone** (calibrated posture is never exact to 0° during typing):
- Pitch deadzone: $\pm 10^\circ$ (warning ramp `10° → 30°`)
- Yaw deadzone: $\pm 8^\circ$ (warning ramp `8° → 22°`)
- Roll deadzone: $\pm 12^\circ$ (warning ramp `12° → 35°`)
- Intrinsic claw/thumb delta deadzone: $\pm 12^\circ$

Exceeded normalized ratios are combined via weighted RMS/capped linear blend into `composite_score` $\in [0, 100]$, alongside the **dominant fault label** (e.g., `"Wrist Extension +18°"`, `"Ulnar Drift +13°"`, `"Finger Hover Tension"`) so notifications give actionable ergonomic corrections.

---

### 4.3 `store.py` — Local SQLite Persistence (`ergopulse.db`)

- **Connection Settings:**
  - `PRAGMA journal_mode=WAL;`
  - `PRAGMA synchronous=NORMAL;`
  - `PRAGMA foreign_keys=ON;`
- **Tables:**
  1. `sessions`: `id`, `started_at`, `ended_at`, `calibrations_count`, `alerts_count`, `active_seconds`
  2. `calibrations`: `id`, `created_at`, `hand_side`, `baseline_matrix_json`, `intrinsic_json`, `sample_count`, `is_active`
  3. `strain_snapshots`: `id`, `session_id`, `ts_utc`, `hand_side`, `pitch_deg`, `yaw_deg`, `roll_deg`, `intrinsic_score`, `composite_score`, `strain_state`, `fps_tier`
  4. `alerts`: `id`, `session_id`, `ts_utc`, `hand_side`, `dominant_issue`, `peak_score`, `sustained_seconds`, `notified`
- **I/O Discipline:**
  - Buffer `strain_snapshots` in memory (sampling once every `2.0s` max, flushing batch to SQLite every `10s` or on clean shutdown) so disk writes remain negligible on battery/SSD.
  - Auto-prune `strain_snapshots` older than `30 days` at startup so `ergopulse.db` stays small indefinitely.

---

### 4.4 `main.py` — Runtime Loop, Adaptive FPS, Sustained Engine & Alerts

#### 1. Capture & Privacy Guarantees
- `cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)`
- Request `640x480`, `CAP_PROP_FPS = 15`, `CAP_PROP_BUFFERSIZE = 1`.
- Video frames live strictly in a single reused numpy array in RAM; no images or videos are ever written to disk.
- Standardize mirroring: if previewing mirrored (`cv2.flip(frame, 1)`), either run inference on the raw unflipped frame (preserving true anatomical Left/Right handedness) and mirror HUD coordinates for display, OR flip before inference and swap `"Left"`/`"Right"` labels consistently. Keeping **inference on raw unflipped frame + mirroring only the drawn display buffer** avoids handedness confusion.

#### 2. Strictly Monotonic `VIDEO` Mode Timestamps
MediaPipe `HandLandmarker.detect_for_video(mp_image, timestamp_ms)` throws if `timestamp_ms <= prev_timestamp_ms`:
```python
now_ms = time.monotonic_ns() // 1_000_000
timestamp_ms = max(last_timestamp_ms + 1, now_ms)
last_timestamp_ms = timestamp_ms
```

#### 3. Adaptive FPS Controller (CPU & Battery Discipline)
| Operational Tier | Trigger Condition | Target FPS | Purpose |
| :--- | :--- | :--- | :--- |
| **`CALIBRATING`** | User pressed `C` (1.5s window) | **15 FPS** | Fast, smooth 15–20 sample baseline capture |
| **`ACTIVE_STRAIN`** | `composite_score >= 35` or hands just re-entered (`< 5s`) | **10 FPS** | Responsive feedback while posture is poor or transitioning |
| **`STEADY_NEUTRAL`** | Both/active hands neutral (`score < 35`) for `>= 5s` | **4 FPS** | Cuts MediaPipe inference CPU by ~70% during good posture |
| **`IDLE_AWAY`** | No hands detected for `>= 8s` or user paused (`P`) | **1–2 FPS** | Minimal background wakeup when reading/away from keyboard |

#### 4. Sustained-Strain State Machine (Leaky-Bucket Accumulator)
Replaces naive fixed timers with severity-weighted **Strain Debt** (`strain_load_sec`):
- **States:** `UNCALIBRATED` $\to$ `NEUTRAL` $\leftrightarrow$ `ELEVATED` $\to$ `SUSTAINED_ALERT` (enters cooldown) / `PAUSED`.
- **Accumulation rule (per `dt`):**
  - If `score >= HIGH_THRESHOLD` (e.g., `65`): `strain_load_sec += dt * 1.5`
  - Else if `score >= WARN_THRESHOLD` (e.g., `42`): `strain_load_sec += dt * 1.0`
  - Else (`NEUTRAL` or `NO_HANDS`): `strain_load_sec = max(0.0, strain_load_sec - dt * RECOVERY_RATE)` where `RECOVERY_RATE = 1.5` when neutral and `2.5` when hands are resting away from keyboard.
- **Why this works:**
  - Reaching 2 seconds for a mouse/shortcut does **not** trigger an alert.
  - Dropping hands briefly for 1 second during 60 seconds of bad wrist extension does **not** reset the timer to zero — chronic strain still triggers.
  - Taking an actual 15–20s posture break genuinely drains the accumulator back to zero.
- **Trigger & Cooldown:**
  - Default sustained trigger: `45.0` effective strain-seconds (configurable via `--sustained-sec`, e.g., `12` for demos).
  - Default alert cooldown: `300.0` seconds (5 minutes, configurable via `--cooldown-sec`).

#### 5. Non-Blocking macOS Notification (`osascript`)
- Executed via `subprocess.Popen` or a background `threading.Thread` so AppleScript dispatch never stalls OpenCV frame timing.
- Sanitize title/body strings (escape backslashes and quotes) before building the AppleScript `display notification` command.
- Example alert:
  - **Title:** `ErgoPulse — Sustained Wrist Strain`
  - **Body:** `Right hand: Wrist Extension +19° for 45s. Lower palms & straighten wrists.`

#### 6. Controls & HUD
- **`C`**: Calibrate neutral resting posture (loads automatically from `ergopulse.db` on future launches if present; `C` overwrites active baseline).
- **`H`**: Toggle OpenCV HUD window on/off (lets the user minimize GPU/compositor draw once calibrated while background tracking + notifications continue — or run with `--headless`).
- **`P`**: Pause / resume strain tracking (also decays strain debt).
- **`T`**: Send a test macOS notification immediately (verifies macOS notification permissions).
- **`Q` / `ESC`**: Clean shutdown (flushes buffered SQLite writes, closes session row, releases webcam).

---

## 5. Verification & Resource Budget Plan

1. **Math Unit Verification (Headless):**
   - Synthetic 3D hand coordinates rotated by exact $+20^\circ$ pitch, $+15^\circ$ ulnar yaw, and $-25^\circ$ roll around calibrated basis $\mathbf{R}_0 \implies$ assert decomposed angles match within $\pm 0.5^\circ$ for both `Left` and `Right` handedness.
   - Verify EMA invariance across simulated `4 FPS` vs `15 FPS` step sizes.
2. **SQLite Persistence Check:**
   - Save calibration, reload in fresh process, assert matrix orthogonality ($\mathbf{R}_0^\top \mathbf{R}_0 \approx \mathbf{I}$) and confirm `strain_snapshots` & `alerts` rows write cleanly in WAL mode.
3. **Live Desk Soak & Resource Benchmark (MacBook Neo 8 GB):**
   - Target Steady-State Memory (RSS): **< 220–300 MB** total Python process footprint.
   - Target CPU Usage: **< 8–12%** in `STEADY_NEUTRAL` (4 FPS) and **< 20–25%** in `ACTIVE_STRAIN` (10 FPS).
   - False-Positive Check: Type normally for 5 minutes with occasional shortcut reaches — confirm **0** spurious alerts; hold deliberate $+20^\circ$ wrist extension for ~45s — confirm **1** accurate notification + 5-min cooldown.

---

## 6. Realistic Implementation Timeline & Effort Breakdown

Assuming focused implementation on this MacBook Neo:

| Phase | Scope & Deliverables | Solo Manual Estimate | AI-Assisted + Live Testing | Key Risk / Time Driver |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0: Permissions & `requirements.txt`** | Freeze `requirements.txt` from verified `.venv` (`mediapipe 1.5.0`, `opencv-python 5.1.0.95`, `numpy 2.5.5`), verify macOS Camera & Notification permissions (`hand_landmarker.task` already downloaded) | **5–10 min** | **5–10 min** | Confirming Terminal/IDE has macOS Camera & Notification permission enabled |
| **Phase 1: `geometry.py`** | 3D palm basis, SVD calibration averaging, $\Delta\mathbf{R}$ pitch/yaw/roll extraction, intrinsic claw/thumb delta, time-aware EMA, strain scoring + math validation | **1.5–2.5 hrs** | **30–45 min** | Handedness sign conventions & camera-angle edge cases when hands tilt or partially overlap |
| **Phase 2: `store.py`** | SQLite WAL schema (`sessions`, `calibrations`, `strain_snapshots`, `alerts`), buffered writes, calibration persistence, startup pruning | **45–60 min** | **20–30 min** | Ensuring buffered snapshot writes flush reliably on `Q` / `SIGINT` |
| **Phase 3: `main.py`** | `AVFoundation` capture, monotonic timestamps, adaptive FPS state machine, leaky-bucket sustained accumulator, HUD overlay, `H`/`C`/`P`/`T`/`Q` keys, async `osascript` | **2.0–3.0 hrs** | **45–60 min** | `cv2.waitKey` responsiveness vs adaptive sleep timing & macOS Focus/notification quirks |
| **Phase 4: Desk Tuning, Profiling & `README.md`** | Live webcam tuning (deadzones, EMA $\tau$, sustained threshold), 5-min typing + strain tests, RSS RAM / CPU profiling, `README.md` | **1.5–2.5 hrs** | **1.5–2.0 hrs** | **Cannot be automated:** requires real human desk posture testing to eliminate false alarms |
| **Total Realistic Time** | **Full Working & Tuned v1.0** | **~6.0 – 8.5 hrs** *(1 focused workday)* | **~3.0 – 4.0 hrs** *(~1.5–2 hrs coding + ~1.5–2 hrs real-desk calibration & soak test)* | Real webcam angle + typing/trackpad ergonomics vary per desk height |

### Recommended Build Milestones
- **Milestone 1 (10 min):** `requirements.txt` frozen; webcam test frame + `osascript` notification permission confirmed.
- **Milestone 2 (1.5 hrs):** `geometry.py` + `store.py` complete and verified with synthetic 3D rotation checks.
- **Milestone 3 (3.0 hrs):** Full `main.py` running end-to-end with HUD, `C` calibration, adaptive FPS, and real macOS strain notifications.
- **Milestone 4 (4.0–8.0 hrs):** Ergonomic threshold tuning at actual desk + memory/CPU profiling + `README.md` finalized.
