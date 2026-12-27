# ErgoPulse — Project Implementation Plan

> **Status:** All phases complete (Phases 0–5 built, verified & pushed)  
> **Primary Dev Device:** MacBook Neo (Apple A18 Pro, 8 GB RAM, macOS 26.6.2)  
> **Target Platforms:** Cross-platform (macOS, Windows, Linux) + planned deployment  
> **Repository:** https://github.com/Jyo-08/ErgoPulse

---

## Project Overview

ErgoPulse is a lightweight, 100% local, cross-platform desk-ergonomics assistant. It uses the device's webcam to spot unhealthy hand and wrist posture while you type or use a trackpad or mouse, and notifies you only when poor strain lasts too long.

**Three rules guide every decision:**
1. **Complete privacy:** Video frames stay in memory only for a split second to read hand positions and are immediately thrown away. No photos or videos are ever saved or uploaded—both locally and after deployment.
2. **Light on battery and memory:** Built to run comfortably even on an 8 GB laptop by lowering the camera processing rate when your posture is healthy or you step away.
3. **Personalized, not generic:** Instead of guessing what a "good" hand looks like, you press `C` once in your natural relaxed posture. Every future measurement compares against *your* baseline.

### Planned Project Folder

- `hand_landmarker.task` — Pre-trained MediaPipe hand tracking model (already in the folder)
- `ergopulse.db` — Local database created automatically to save your settings and history
- `geometry.py` — Turns hand points into posture angles, smoothing, and a 0–100 strain score
- `store.py` — Handles saving calibrations, periodic scores, sessions, and alerts locally
- `main.py` — Runs the webcam loop, adapts frame rate, shows the optional live window, and triggers native OS notifications (macOS, Windows, Linux)
- `requirements.txt` — Lists the exact Python packages needed
- `README.md` — Clear instructions for setup, controls, and how the readings work
- `implementation.md` — This phase-by-phase plan

---

## How It Works (In Plain English)

1. The webcam captures a small frame (`640x480`) in memory and hands it to MediaPipe's hand tracker, which locates 21 key points on each visible hand.
2. Those points are compared against your saved relaxed baseline (`C` key) to measure wrist bend, sideways drift, twist, and finger tension.
3. Readings are smoothed over roughly half a second so natural typing shakes do not look like sudden strain.
4. A smart strain counter rises only while your posture stays outside a healthy comfort zone and slowly drains back down whenever you relax or take a break.
5. If unhealthy strain builds up for too long (default: 45 seconds), the OS shows a short notification naming the hand and exact issue, then waits 5 minutes before alerting again.

---

## Phase-by-Phase Plan

### Phase 0: Setup & Readiness
**Status:** Complete (confirm macOS Camera prompt on next camera run)  
**Estimated time:** Done

**What is verified & ready:**
- Confirmed your primary dev hardware and OS: Apple A18 Pro, 8 GB RAM, macOS 26.6.2.
- Verified `.venv` runs `Python 3.15.2` with `opencv-python 5.1.0.95`, `mediapipe 1.5.0`, and `numpy 2.5.5`, and confirmed all imports work cleanly.
- Verified `hand_landmarker.task` (`7,819,105` bytes) is present in the project folder and pushed to GitHub.
- Created `requirements.txt` with pinned core versions (`opencv-python==5.1.0.95`, `mediapipe==1.5.0`, `numpy==2.5.5`).
- Verified `osascript` test notification command succeeded (check **System Settings → Notifications** if the banner was hidden by Focus/Do Not Disturb).
- Camera permission is now granted (`cam_opened: True`; warm-up read handling will be added in Phase 3's capture loop).
- One helpful note discovered during testing: `mediapipe 1.5.0` loads `matplotlib 3.11.2` internally, which can cause a one-time delay on the very first launch while it builds a font cache. Setting a writable cache folder keeps startup predictable.

**Done when:** `requirements.txt` exists, a quick webcam frame opens in memory, and a test notification appears on screen.

---

### Phase 1: Posture & Strain Math (`geometry.py`)
**Status:** Complete & verified  
**Estimated time:** Done

**Goal:** Turn raw 3D hand positions into trustworthy, jitter-free ergonomic scores.

**Key challenge & how we solve it:**
The hand tracking model only sees your hands (21 points per hand), not your elbows or forearms. ErgoPulse handles this in two ways:
- **Personal neutral calibration:** When you rest comfortably and press `C`, the app records your hand orientation for about 1.5 seconds (15–20 clean frames averaged together to cancel camera jitter) for your left and right hands separately. Every angle after that is measured relative to that relaxed starting pose.
- **Finger & thumb tension checks:** Even if you shift your arm sideways across the keyboard or trackpad, ErgoPulse still notices finger "clawing" (curling/hovering tension) and strained thumb reach compared to your baseline.

**What this module will do:**
- Measure three wrist movements relative to your baseline:
  - **Up/down tilt** (wrist extension and flexion — bending upward gets weighted more heavily since it drives more wrist pressure)
  - **Side-to-side bend** (ulnar and radial drift, especially leaning toward the pinky side)
  - **Wrist twist** (pronation and supination roll)
- Measure **finger hover tension** and **thumb reach** changes relative to your relaxed pose.
- Use **healthy comfort zones (deadzones)** so minor typing movement stays green:
  - Up/down tilt: ±10° comfortable (ramps into warning from 10° to 30°)
  - Side-to-side bend: ±8° comfortable (ramps from 8° to 22°)
  - Wrist twist: ±12° comfortable (ramps from 12° to 35°)
  - Finger/thumb tension delta: ±12° comfortable
- Smooth measurements based on **elapsed time** (roughly a 0.45-second window) rather than frame count, so smoothing feels the same whether the app is running at 4 frames per second or 15 frames per second.
- Combine everything into a single **0–100 strain score** per hand along with a plain-English label for the biggest issue (for example, `"Wrist Extension +18°"` or `"Ulnar Drift +13°"`).
- Reset smoothing cleanly if a hand leaves view for more than 2 seconds, and skip bad frames safely if the hand angle collapses or becomes unreadable.

**Done when:** Simulated left- and right-hand rotations match the expected angles within half a degree, and smoothing behaves consistently at different frame rates.

---

### Phase 2: Local History & Calibration Storage (`store.py`)
**Status:** Initial checkpoint complete & verified (ready to wire into Phase 3 `main.py`)  
**Estimated time:** Core done (remaining: live integration in Phase 3)

**Goal:** Save calibrations and lightweight usage history locally in `ergopulse.db` without slowing down your Mac or filling up disk space.

**What gets saved (zero images or video ever):**
1. **Sessions:** When you started and stopped ErgoPulse, active time, calibration count, and alert count.
2. **Calibrations:** Your saved relaxed baseline for left and/or right hand so you do not have to recalibrate on every launch.
3. **Strain snapshots:** Occasional summary scores (at most once every 2 seconds, written in batches every 10 seconds to minimize SSD wakeups).
4. **Alerts:** A log of every warning fired, which hand triggered it, the main posture issue, peak score, and how long it lasted.

**Safety & housekeeping:**
- Uses SQLite write-ahead logging (WAL mode) so data stays intact even if the app closes unexpectedly.
- Automatically deletes strain snapshots older than 30 days on startup so the database stays tiny.
- Flushes any remaining buffered snapshots when you quit cleanly.

**Done when:** Saving a calibration and reopening the database reloads it accurately, and snapshots and alerts persist cleanly on exit.

---

### Phase 3: Main App, Adaptive Speed & Smart Alerts (`main.py`)
**Status:** Complete & verified (ready for live desk tuning in Phase 4)  
**Estimated time:** Done

**Goal:** Tie the webcam, math, storage, optional display window, and macOS notifications into one responsive app.

**1. Webcam & privacy loop:**
- Picks the right OpenCV camera backend for each OS automatically (`AVFoundation` on macOS, `DirectShow`/`Media Foundation` on Windows, `V4L2` on Linux, with a safe default fallback) at `640x480`, keeping only the single newest frame in memory.
- Uses strictly increasing timestamps for MediaPipe's video tracking mode so it never crashes when frame rates change.
- Runs detection on the unflipped frame so left and right hand labels stay accurate, and mirrors only the preview image on screen if desired.
- Checks on startup that `hand_landmarker.task` is present using OS-safe file paths (prints clear setup instructions if missing, with no silent downloads).

**2. Adaptive frame rate (saves battery & CPU):**
- **Calibrating (`15 FPS`):** Runs quickly during the 1.5-second calibration after pressing `C`.
- **Active or Elevated Strain (`10 FPS`):** Responds quickly when strain rises (`score >= 35`) or right after your hands return to the frame.
- **Steady & Neutral (`4 FPS`):** Slows down after 5+ seconds of healthy posture, cutting workload by roughly 70%.
- **Away or Paused (`1–2 FPS`):** Drops to minimal background checks when no hands are visible for 8+ seconds or you press `P`.

**3. Smart sustained-strain detector (not a dumb fixed timer):**
- Tracks a running **strain load** score instead of simply watching a stopwatch:
  - When strain is mild/warning (`42+`), load builds at normal speed (`1x`).
  - When strain is high (`65+`), load builds faster (`1.5x`).
  - When your posture is healthy, load drains away (`1.5x` speed).
  - When your hands rest away from the keyboard, load drains even faster (`2.5x` speed).
- **Why this feels fair:** Quick 1–2 second reaches for `Esc` or the mouse do not trigger warnings. Dropping your hands briefly for 1 second during a minute of bad posture does not wipe the counter clean. A real 15–20 second break resets everything back to zero.
- Defaults (both customizable via command-line flags): trigger alert after **45 effective seconds** of sustained strain, then wait **5 minutes** before sending another alert.

**4. Non-blocking cross-platform notifications:**
- Runs inside a background thread so the camera loop never pauses or stutters.
- Uses the native notification tool for each operating system:
  - **macOS:** `osascript` (`display notification ...`)
  - **Linux:** `notify-send` (when available)
  - **Windows:** Native toast notification via PowerShell (or optional lightweight helper)
  - **Fallback:** Console message + on-screen HUD banner if notifications are unavailable or blocked
- Cleans message text safely before sending.
- Gives actionable feedback—for example:  
  *Title:* `ErgoPulse — Sustained Wrist Strain`  
  *Body:* `Right hand: Wrist Extension +19° for 45s. Lower palms & straighten wrists.`

**5. Simple controls & headless option:**
- **`C`** — Calibrate relaxed neutral posture (replaces previous active baseline)
- **`H`** — Hide or show the live camera overlay window (reduces screen/GPU overhead once calibrated)
- **`P`** — Pause or resume tracking (also drains strain load)
- **`T`** — Send a test notification immediately to verify OS notification permissions
- **`Q` or `Esc`** — Save pending history, close session, release camera, and quit
- Also supports a **`--headless`** flag along with customizable flags for camera index, sustained-strain duration, and cooldown time.

**Done when:** The app launches cleanly across supported OS paths, saves and reloads calibration, shifts frame rate tiers smoothly, hides/shows the HUD without interrupting tracking, and fires an actionable notification only after sustained strain.

---

### Phase 4: Real-Desk Testing, Tuning & Documentation (`README.md`)
**Status:** Complete & verified  
**Estimated time:** Done

**Verified results:**
- **Session #2 live test:** Both calibrations (`20` and `21` frames) held **`0.0 NEUTRAL`** right after calibration; palm flips (`+148°` / `+154°` roll) filtered cleanly as **`NON_DESK (0.0)`**; real multi-axis deviation (`Y +13.3°`, `R -38.2°`, `intr 19.7`) still flagged **`65.0 HIGH`**; clean shutdown flushed telemetry (`12.8s` active, `0` false alerts).
- **Memory & latency benchmark (Apple A18 Pro, 8 GB RAM):** Peak RSS with `cv2`, `mediapipe`, and `hand_landmarker.task` loaded measured **`138.0 MB`** (target `< 220–300 MB`); XNNPACK CPU inference latency (`640×480`) measured **`6.30 ms/frame`** (~`2.5%` single-core duty cycle at `4 FPS` neutral, ~`6.3%` at `10 FPS` active).
- **Shutdown safety:** Added a closed-DB guard in `store.py` so late notification worker callbacks never raise after exit.
- **No custom ML training required for v1.0:** Uses Google's pre-trained `hand_landmarker.task` for 21 3D hand landmarks plus deterministic, explainable 3D geometry. An optional lightweight activity classifier can be revisited later in v2.0 if auto-detecting typing vs. trackpad vs. resting-on-hand becomes useful.
- **Documentation:** Created cross-platform `README.md` covering setup, permissions, controls, CLI flags, metrics, privacy, and known limitations.

**Done when:** Normal typing produces no false warnings, deliberate strain triggers reliably, memory/CPU stay within target, and `README.md` is complete.

---

### Phase 5: Packaging & Cross-Platform Deployment
**Status:** Complete & verified (all three targets ready)  
**Estimated time:** Done

**What we built:**
1. **Client-side Web App (`web/`):** Zero-build static site (`index.html`, `styles.css`, `geometry.js`, `app.js`) using WebRTC + MediaPipe `@mediapipe/tasks-vision`. Exact math parity verified with Python `geometry.py` (`EMA=17.833`, `BadScore=77.1`, `NON_DESK`, stability checks, and outlier trimming). Stores baselines and recent alerts only in `localStorage`—zero video uploaded.
2. **Python Package / CLI (`pyproject.toml`):** Validated with `tomllib`; exposes `ergopulse` CLI entrypoint (`pip install -e .`).
3. **Desktop App Bundle (`ergopulse.spec`):** Validated PyInstaller spec for macOS (`.app` with `NSCameraUsageDescription`), Windows (`.exe`), and Linux binaries, plus OS-standard user-data DB paths and `_MEIPASS` model resolution in `main.py`.

**Done when:** Web App, CLI package, and PyInstaller desktop bundle spec are verified, documented, and pushed to GitHub.

---

## Realistic Timeline Summary

| Phase | Solo Manual Build | AI-Assisted + Live Tuning |
| :--- | :--- | :--- |
| **Phase 0: Permissions & `requirements.txt`** | 5–10 min | 5–10 min |
| **Phase 1: Posture & Strain Math (`geometry.py`)** | 1.5–2.5 hrs | 30–45 min |
| **Phase 2: Local Storage (`store.py`)** | 45–60 min | 20–30 min |
| **Phase 3: Main App & Alerts (`main.py`)** | 2.0–3.0 hrs | 45–60 min |
| **Phase 4: Real-Desk Tuning & `README.md`** | 1.5–2.5 hrs | 1.5–2.0 hrs |
| **Total for Core v1.0** | **~6.0 – 8.5 hrs** *(1 focused workday)* | **~3.0 – 4.0 hrs** *(~1.5–2 hrs building + ~1.5–2 hrs live desk testing)* |
| **Phase 5: Packaging & Deployment** | **+2.0 – 4.0 hrs** | **+1.0 – 2.5 hrs** *(depends on desktop vs web target)* |

**Why Phase 4 stays similar either way:** Writing the code is much faster with AI assistance, but tuning comfort zones and confirming zero false alarms requires real typing and trackpad sessions at your actual desk.

---

## Key Risks to Keep in Mind

- **Camera angle and desk height:** Everyone sits slightly differently in front of a laptop camera, so plan to adjust the default angle comfort zones slightly after your first real desk session.
- **OS permissions & notification behavior:** macOS, Windows, and Linux each handle camera and notification permissions differently (and Focus / Do Not Disturb modes may hide banners)—keep the `T` test hotkey and a clear on-screen HUD fallback.
- **Cross-platform packaging quirks:** Bundling MediaPipe binaries differs across macOS, Windows, and Linux (and macOS code signing/notarization adds extra setup if distributing outside your own machine).
- **First-launch startup delay:** `mediapipe 1.5.0` transitively imports `matplotlib 3.11.2`, which can add a one-time delay if the font cache has not been built yet.
- **Hand overlap or leaving the frame:** If one hand hides behind the other or briefly drops off-camera, the smoothing and decay rules handle it gracefully rather than spiking or resetting abruptly.
