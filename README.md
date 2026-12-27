# ErgoPulse

**Local-first, privacy-first real-time desk ergonomics and wrist-strain monitor.**

ErgoPulse uses your device's webcam and MediaPipe's pre-trained `HandLandmarker` model to measure hand and wrist strain relative to your own relaxed posture—and alerts you only on **sustained unhealthy strain**, never on arbitrary fixed timers.

---

## Core Principles

- **100% local / zero frame storage:** Video frames stay strictly in RAM for landmark extraction and are discarded immediately. Nothing is recorded, saved, or uploaded.
- **No custom ML training required:** ErgoPulse uses Google's pre-trained `hand_landmarker.task` to detect 21 3D hand landmarks, then computes all wrist/finger angles with explainable 3D biomechanics (`geometry.py`). You only spend 1.5 seconds calibrating your own neutral pose—no dataset or model training needed.
- **Resource discipline:** Adaptive frame-rate throttling reduces processing work during healthy neutral posture (`4 FPS`) and idle periods (`1.5 FPS`).
- **Cross-platform:** Works on **macOS**, **Windows**, and **Linux** with native webcam backends and non-blocking OS notifications.

---

## Project Structure

```text
ergopulse/
├── hand_landmarker.task   # Pre-trained MediaPipe float16 HandLandmarker model (7.82 MB)
├── ergopulse.db           # Auto-created local SQLite telemetry DB (gitignored)
├── geometry.py            # 3D palm basis, calibration stability, EMA smoothing, strain score
├── store.py               # Thread-safe WAL-mode SQLite store with batched writes & 30-day pruning
├── main.py                # Webcam loop, adaptive FPS, sustained-strain engine, HUD, OS alerts
├── requirements.txt       # Pinned core dependencies
├── pyproject.toml         # pip-installable CLI package configuration
├── ergopulse.spec         # Cross-platform PyInstaller desktop bundle spec
├── web/                   # Client-side browser app (WebRTC + MediaPipe JS)
│   ├── index.html
│   ├── styles.css
│   ├── geometry.js        # Pure ES module port (verified parity with geometry.py)
│   └── app.js
├── implementation.md      # Phase-by-phase build & deployment plan
└── README.md              # Setup, controls, architecture, and metrics
```

---

## Quick Setup

### 1. Create a virtual environment & install dependencies

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Model asset
`hand_landmarker.task` is already included in this repository. If you ever need to re-download it manually:
```bash
curl -L -o hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

### 3. OS permissions
- **macOS:** Allow Camera access for your terminal/IDE under **System Settings → Privacy & Security → Camera**. Allow Notifications for Script Editor / Terminal if banners are hidden (and check Focus / Do Not Disturb).
- **Windows:** Allow Desktop Apps camera access under **Settings → Privacy & security → Camera**.
- **Linux:** Ensure your user has access to `/dev/video*` and `notify-send` (`libnotify-bin`) is installed for desktop banners.

### 4. Verify notifications & run ErgoPulse
```bash
# Quick OS notification check
python main.py --test-alert

# Start ErgoPulse
python main.py
```

---

## Controls & CLI Options

### Keyboard Controls (when HUD window is open)
| Key | Action |
| :---: | :--- |
| **`C`** | Start calibration (2.0s countdown, then 1.5s hold-still capture for both visible hands) |
| **`H`** | Hide the live preview window to save GPU/CPU while tracking continues in background |
| **`P`** | Pause or resume tracking (also drains strain load) |
| **`T`** | Send an immediate test notification |
| **`Q` / `Esc`** | Flush local telemetry, close session cleanly, and quit |

### Command-Line Flags
```bash
python main.py [options]
```
- `--camera-index 0` — Select webcam device index (default: `0`).
- `--sustained-sec 45` — Effective strain seconds required before firing an alert (default: `45`).
- `--cooldown-sec 300` — Minimum seconds between repeated alerts (default: `300`).
- `--calibrate-countdown-sec 2.0` — Countdown before recording neutral baseline (default: `2.0`).
- `--calibrate-sec 1.5` — Neutral calibration capture duration (default: `1.5`).
- `--calibrate-max-spread 14.0` — Max allowed hand motion in degrees during calibration (default: `14.0`).
- `--headless` — Launch without the OpenCV preview window (use `Ctrl+C` to exit).
- `--no-mirror` — Disable horizontal mirroring in the preview window.
- `--test-alert` — Send one test notification and exit.
- `--model PATH` / `--db PATH` — Override paths to `hand_landmarker.task` or `ergopulse.db`.

---

## How Posture Metrics Work

1. **Calibration (`C`):** After a 2-second countdown, ErgoPulse averages ~18 frames of each visible hand into a neutral 3D palm basis. If your hand moves too much during capture, calibration is rejected; single twitchy frames are automatically trimmed.
2. **Relative wrist angles:**
   - **Pitch (`P`):** Wrist extension (`+`, bending upward) / flexion (`-`, dipping downward). Comfort zone: `+10°` / `-12°`.
   - **Yaw (`Y`):** Side-to-side drift, normalized so `+` is always pinky-side (ulnar) drift for both hands. Comfort zone: `+8°` / `-10°`.
   - **Roll (`R`):** Axial twist around the palm. Weighted conservatively (`0.35` max) because single-camera depth across the knuckles is noisier than pitch/yaw.
   - **Intrinsic tension:** Finger hover/curl delta and thumb reach delta relative to your baseline.
3. **Off-desk pose filter (`NON_DESK`):** If angles exceed physically plausible desk limits (`|roll| > 65°`, `|pitch| > 65°`, or `|yaw| > 55°`), ErgoPulse treats the hand as flipped or raised away from work and ignores it instead of triggering false `HIGH` strain.
4. **Time-aware smoothing:** Angles are smoothed over ~0.45 seconds based on elapsed clock time so smoothing behaves identically across all adaptive FPS tiers.
5. **Adaptive FPS:** `15 FPS` calibrating → `10 FPS` active/elevated strain → `4 FPS` steady neutral (after 5s) → `1.5 FPS` away (after 8s) or paused.
6. **Sustained-strain alert timer:** Mild strain (`score >= 42`) fills the alert timer at `1x`; high strain (`>= 65`) fills at `1.5x`; neutral/off-desk posture drains at `1.5x`; away/paused drains at `2.5x`. A brief 1–2s reach will not trigger an alert.

---

## Privacy & Local Storage

`ergopulse.db` runs in SQLite `WAL` mode and stores **only numbers and metadata**:
- `sessions` — start/end timestamps, active seconds, calibration count, alert count
- `calibrations` — your active neutral 3D palm basis and resting finger angles per hand
- `strain_snapshots` — downsampled posture scores (at most 1 per hand every `2s`, flushed in batches every `10s`; auto-pruned after `30 days`)
- `alerts` — triggered warnings, hand side, dominant issue, peak score, and delivery status

---

## Deployment Options (Phase 5)

### 1. Client-Side Web App (Works on macOS, Windows, Linux via URL)
Runs MediaPipe HandLandmarker directly inside the browser via WebRTC—**zero video frames leave the user's device**, and no backend server is required.

**Run locally:**
```bash
python3 -m http.server 8000
# Open http://localhost:8000/web/
```
**Deploy statically:** Host the `web/` folder on GitHub Pages, Cloudflare Pages, Vercel, or Netlify (uses the local `../hand_landmarker.task` when served from repo root, and falls back to the official Google Cloud Storage model URL when deployed standalone).

### 2. Python Package / CLI
```bash
pip install -e .
ergopulse
```

### 3. Desktop App Bundle (PyInstaller)
```bash
pip install ".[desktop]"   # installs pyinstaller>=6.0
pyinstaller ergopulse.spec
```
Outputs:
- **macOS:** `dist/ErgoPulse.app` *(includes `NSCameraUsageDescription` in `Info.plist`)*
- **Windows:** `dist/ErgoPulse/ErgoPulse.exe`
- **Linux:** `dist/ErgoPulse/ErgoPulse`

When running as a frozen desktop bundle, `ergopulse.db` is stored automatically in each OS's standard writable user-data folder (`~/Library/Application Support/ErgoPulse`, `%APPDATA%\ErgoPulse`, or `~/.local/share/ergopulse`).

---

## Performance Benchmarks (Apple A18 Pro, 8 GB RAM)

- **Peak RSS RAM** (`cv2` + `mediapipe` + `hand_landmarker.task` loaded): **`138.0 MB`**
- **Inference latency** (`640×480`, XNNPACK CPU): **`6.30 ms/frame`**
- **Est. single-core duty cycle:** **`2.5%`** at `4 FPS` (neutral) · **`6.3%`** at `10 FPS` (active)

---

## Known Limitations & Future Ideas

- **Single-webcam angle sensitivity:** Because `HandLandmarker` does not track elbows or forearms, large desk/chair height changes or extreme sideways camera placements warrant a quick `C` recalibration.
- **No custom ML model needed for v1.0:** Deterministic 3D geometry is faster, smaller, explainable, and requires zero training data. A lightweight optional activity classifier (*typing* vs *trackpad* vs *resting chin on hand*) could be explored in a future v2.0 if desired.
- **Code signing for public installers:** Unsigned desktop bundles trigger Gatekeeper/SmartScreen prompts on other users' machines; sign/notarize if distributing installers broadly outside GitHub/Web App.
