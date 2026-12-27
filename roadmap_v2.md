# ErgoPulse v2.0 – v2.3 Implementation Plan

> **Baseline:** ErgoPulse v1.0 (commit `940ae38`, Phases 0–5 complete)  
> **Target Device:** MacBook Neo (Apple A18 Pro, 8 GB RAM, macOS 26.6.2) with cross-platform design notes where relevant  
> **Privacy Rule (Unchanged):** Zero images or video frames are ever saved, labeled on disk, or uploaded—even during v2.0 model training.

---

## Roadmap Overview

Each upgrade builds directly on top of v1.0 and stays backward-compatible with existing `ergopulse.db` databases and CLI flags:

- **v2.0 — Context-Aware Activity Classifier:** Learns to tell `TYPING`, `TRACKPAD/MOUSE`, `CHIN_REST`, and `AWAY` apart from numeric hand landmarks alone so thresholds adapt per task and chin-resting never triggers false alarms.
- **v2.1 — Upper-Body Ergonomics Monitor:** Adds a lightweight `PoseLandmarker` check at `1 FPS` only during `ACTIVE_STRAIN` to catch neck tilt, shoulder shrug/asymmetry, and elbow elevation without hurting battery or RAM.
- **v2.2 — Native macOS Menu-Bar App & Weekly Digest:** Wraps `--headless` monitoring in a clean macOS tray app (`🟢 / 🟡 / 🔴`) with one-click Recalibrate/Pause and a local HTML/Chart.js weekly report built directly from `ergopulse.db`.
- **v2.3 — Closed-Loop Verified Micro-Breaks:** Replaces passive toasts with a gentle screen-edge dim, optional **Jyoi** / **macOS Shortcuts** integration, and a live MediaPipe-verified 15-second wrist stretch that resets the strain timer only once completed.

### Planned New Files (Additions to v1.0)

- `collect_activity.py` *(v2.0)* — Records labeled numeric landmark features only (zero images) to a local CSV/JSONL file for training
- `train_activity.py` *(v2.0)* — Trains a tiny logistic regression or 2-layer MLP and exports pure weights to `activity_model.json`
- `activity.py` *(v2.0)* — Zero-extra-dependency NumPy runtime classifier + smoothing vote + per-activity threshold profiles
- `pose_landmarker_lite.task` *(v2.1)* — Official lightweight MediaPipe Pose model asset
- `pose_metrics.py` *(v2.1)* — Upper-body calibration baseline, neck/shoulder/elbow deviation math, and missing-landmark handling
- `tray_app.py` *(v2.2)* — Native macOS menu-bar app hosting the tracking controller on a background thread
- `digest.py` *(v2.2)* — Generates a local `weekly_digest.html` (Chart.js report) from `ergopulse.db`
- `recovery.py` *(v2.3)* — Gentle edge-dim overlay, Jyoi / macOS Shortcuts hook, and 15-second MediaPipe-verified stretch flow

---

## v2.0 — Context-Aware Activity Classifier

**Goal:** Stop treating every hand posture identically—apply smarter thresholds for `TYPING` vs `TRACKPAD/MOUSE`, silence false alarms during `CHIN_REST`, and idle cleanly during `AWAY`.

### Phase 2.0.1: Feature Design & Numeric Data Collector (`collect_activity.py`)
- **What we collect (numeric only, zero images):**
  - Hand orientation relative to calibrated baseline (`pitch`, `yaw`, `roll`)
  - Finger curl/extension angles, thumb reach, and splay
  - Rolling 1-second motion stats (angle jitter/speed, vertical finger micro-taps typical of typing vs smooth lateral drift typical of trackpad/mouse)
  - Minimal 2D frame-position cues (`wrist_y` height in frame, hand size/scale, distance from center) — **important** because `CHIN_REST` happens high in the frame and nearly motionless, while `TYPING` stays low with small rhythmic taps.
- **How you label:** Run `collect_activity.py`, pick a label (`1` TYPING, `2` TRACKPAD/MOUSE, `3` CHIN_REST, `4` AWAY), and record 2–3 minutes per class across normal desk sessions (about 10 minutes total).
- **Done when:** A balanced numeric dataset (`activity_data.jsonl`) is saved locally (gitignored) with zero image data.

### Phase 2.0.2: Lightweight Training & Weight Export (`train_activity.py`)
- Train two fast, interpretable options on the numeric dataset and compare accuracy using cross-validation grouped by session (so we measure real generalization, not memorization):
  1. **Baseline:** Regularized Logistic Regression
  2. **Upgrade (if needed):** Tiny 2-layer MLP (e.g., 16–32 hidden units, ReLU)
- Export the winner's scaler (`mean`, `std`) and layer weights into a tiny **`activity_model.json`** (~5–30 KB).
- **Why this matters:** Inference uses only `numpy`—no `scikit-learn` or `torch` needed inside the live app or desktop bundle.
- **Done when:** Validation accuracy exceeds **92%** with near-zero `CHIN_REST` → `TYPING` confusion, and `activity_model.json` exports cleanly.

### Phase 2.0.3: Runtime Classifier & Policy Profiles (`activity.py` + `geometry.py` / `main.py`)
- Add majority-vote smoothing across the last 3–5 readings so labels never flicker rapidly.
- Add safe fallback: if `activity_model.json` is missing or confidence `< 0.60`, stay on v1.0 default thresholds.
- **Per-activity ergonomic rules:**
  - `TYPING`: standard v1.0 deadzones and weights.
  - `TRACKPAD/MOUSE`: slightly wider yaw and thumb-reach deadzones (since moving across a trackpad naturally angles further), while keeping wrist extension strict.
  - `CHIN_REST`: **suppresses RSI alerts** and gently drains strain load instead of spiking.
  - `AWAY`: drops to `1.5 FPS` and drains strain load at `2.5x`.
- Log the active `activity_label` alongside `strain_snapshots` in `ergopulse.db` (safe schema migration).
- **Done when:** Live testing confirms typing, trackpad/mouse, chin-resting, and stepping away switch smoothly with zero false chin-rest warnings.

**Estimated Time for v2.0:**
- Solo manual: **5–7 hours** *(including 10–15 min personal labeling + live testing)*
- AI-assisted + live labeling/testing: **2.5–3.5 hours**

---

## v2.1 — Upper-Body Ergonomics Monitor (`PoseLandmarker` @ 1 FPS)

**Goal:** Catch full upper-body strain (forward head / neck tilt, shoulder shrug or asymmetry, elevated elbows) **only when it matters**, keeping MacBook Neo CPU/RAM nearly flat.

### Phase 2.1.1: Model Setup & Throttled Runner
- Add `pose_landmarker_lite.task` (lightweight float16 MediaPipe Pose model).
- Keep the pose runner **dormant during steady neutral work** and run it at most **`1 FPS`** when:
  - Hand engine enters `ACTIVE_STRAIN` (`ELEVATED` / `HIGH_STRAIN`), **or**
  - A low-rate periodic check (e.g., every 15 seconds) while hands are active, so a user with good wrists but badly shrugged shoulders still gets checked.
- Reuse the exact same in-memory RGB webcam frame—no second camera stream.
- **Done when:** Pose pass executes at `<= 1 FPS` only when triggered, adding under `~25–40 MB` RAM and negligible average CPU on Apple A18 Pro.

### Phase 2.1.2: Upper-Body Geometry & Graceful Cropping (`pose_metrics.py`)
- Extend the **`C` calibration** flow to capture a neutral upper-body snapshot (ears, shoulders, elbows) alongside the hands.
- Compute three clear metrics relative to your neutral baseline:
  - **Neck tilt / forward head creep:** ear-to-shoulder angle and vertical compression delta.
  - **Shoulder shrug & asymmetry:** left/right shoulder lift and uneven slope difference.
  - **Elbow elevation / winging:** elbow height and horizontal flare relative to neutral shoulders.
- **Laptop webcam safety:** Elbows often drop below the bottom edge of a laptop camera. Check landmark visibility (`< 0.50` = skip cleanly) so cropped elbows never create bogus readings.
- **Done when:** Synthetic tilt/shrug/cropped-elbow tests pass cleanly with zero spikes on occluded joints.

### Phase 2.1.3: Fused Strain Scoring, Alerts & DB Migration
- Add a clean `upper_body_snapshots` table (or nullable columns) to `store.py` while keeping all v1.0 databases compatible.
- Blend upper-body strain carefully as supporting context in alerts (e.g., *"Right hand: Wrist Extension +19° + shoulders shrugged — drop shoulders & lower palms"*).
- Display concise upper-body cues on the HUD (or menu-bar dropdown in v2.2) without clutter.
- **Done when:** Deliberate shoulder shrug or forward-head lean during `ACTIVE_STRAIN` registers accurately while steady neutral work stays near idle CPU.

**Estimated Time for v2.1:**
- Solo manual: **4.5–6 hours**
- AI-assisted + live desk tuning: **2–3 hours**

---

## v2.2 — Native macOS Menu-Bar App & Weekly Digest

**Goal:** Turn ErgoPulse into an effortless daily-driver macOS utility you forget is running—until you glance at a colored dot or review your weekly insights.

### Phase 2.2.1: Refactor Controller Loop for Thread-Safe Tray Control
- Extract a clean `ErgoPulseController` class from `main.py` with thread-safe commands (`start()`, `stop()`, `recalibrate()`, `toggle_pause()`, `toggle_hud()`, `get_status()`) and a status callback.
- **Critical macOS rule:** The menu-bar UI (`AppKit` / `rumps`) must run on the main thread, while OpenCV + MediaPipe run on a controlled worker thread (and the optional live HUD opens safely without crashing AppKit).
- Keep the existing `main.py` CLI and `--headless` mode working unchanged.
- **Done when:** Starting, pausing, recalibrating, and quitting cleanly via controller methods never deadlocks or leaks camera/SQLite handles.

### Phase 2.2.2: Native macOS Menu-Bar Tray App (`tray_app.py`)
- Use a lightweight tray library (such as `rumps` on macOS, noting `pystray` as an optional future Windows/Linux adapter).
- **Menu-bar indicator:** Live status dot updating automatically:
  - **🟢** Neutral / healthy posture
  - **🟡** Mild strain or alert timer building
  - **🔴** High strain / active break due
  - **⚪** Paused, away, or chin-resting
- **Dropdown actions:**
  - Live status summary (current activity, alert timer `Xs / 45s`, FPS tier)
  - **Recalibrate (`C`)** — triggers the 2s countdown + 1.5s hold-still flow
  - **Pause / Resume**
  - **Show / Hide Live Preview** *(useful when adjusting camera angle)*
  - **Open Weekly Digest**
  - **Send Test Alert**
  - **Quit ErgoPulse** (flushes `ergopulse.db` cleanly)
- Optional LaunchAgent plist template for auto-start at login.
- **Done when:** Menu-bar dot tracks posture in real time, one-click actions work reliably, and quitting flushes the database cleanly.

### Phase 2.2.3: Local HTML / Chart.js Weekly Digest (`digest.py`)
- Reads directly from `ergopulse.db` (last 7 days vs prior 7 days) and writes a self-contained `weekly_digest.html`, opening it in the default browser on click.
- **Offline privacy note:** Bundle a local copy of Chart.js (or lightweight inline SVG fallback) so charts work with zero internet access.
- **Key insights surfaced:**
  - **Peak-risk hours** (hourly bar/heatmap showing when strain spikes most)
  - **Worst deviation axes** (pitch vs yaw vs roll vs finger tension vs upper-body shrug/neck tilt)
  - **Recovery times** (average minutes/seconds to drain strain back to neutral after warnings)
  - **Activity mix** (time spent `TYPING`, `TRACKPAD/MOUSE`, `CHIN_REST`, `AWAY` once v2.0 is active)
  - **Weekly totals** (active hours, total alerts, calibration count, week-over-week trend)
- **Done when:** Opening the digest shows accurate charts from real `ergopulse.db` data and handles empty/fresh databases gracefully.

**Estimated Time for v2.2:**
- Solo manual: **6–8 hours**
- AI-assisted + macOS live testing: **2.5–4 hours**

---

## v2.3 — Closed-Loop Verified Micro-Breaks & Stretch Guidance

**Goal:** Close the loop from *passive warning* to *verified physical recovery*—never nagging you silently, and never resetting the strain timer until you actually stretch.

### Phase 2.3.1: Integration Hooks (Jyoi & macOS Shortcuts)
- Add a clean, pluggable break-trigger interface in `recovery.py`:
  - **macOS Shortcuts:** Runs a user-configured shortcut (`shortcuts run "ErgoPulse Break"`, customizable via CLI/config) so users can dim lights, pause music, or trigger Focus mode automatically.
  - **Jyoi integration:** Clean adapter hook (local command, URL scheme, or webhook—configured once Jyoi's trigger interface is confirmed) so break events sync seamlessly without hardcoding assumptions.
  - **Standalone fallback:** Works out of the box even if neither Jyoi nor a Shortcut is configured.
- **Done when:** Triggering a break fires configured hooks asynchronously with timeouts so ErgoPulse never hangs.

### Phase 2.3.2: Gentle Screen-Edge Dimming & Guided Break UI
- Replace abrupt pop-up blocking with a **soft translucent screen-edge vignette/dim** (non-blocking border glow/dim around the display edge so you never lose focus mid-keystroke).
- Display a clean compact guidance panel:
  - Names the exact hand and issue (e.g., *"Right wrist extended — 15s stretch"*)
  - Clear visual countdown (`15s → 0s`) and simple instruction (*"Extend arm gently, draw fingers back to a comfortable stretch, breathe"*)
  - Always includes escape hatches: **Snooze 2 min** and **Skip** (keeps strain load intact / partially intact instead of faking recovery).
- **Done when:** Edge-dimming feels gentle, respects multi-monitor/active workspace behavior, and exits instantly on Snooze, Skip, or Escape.

### Phase 2.3.3: Live MediaPipe Stretch Verification & Closed-Loop Reset
- While the guided stretch runs, switch `HandLandmarker` temporarily to `15 FPS` and watch for a **real held wrist-extension stretch** (for example: affected hand raised comfortably into target extension zone relative to neutral or open palm-up gentle pull-back held steadily).
- **Hold timer logic:**
  - Timer counts down **only while the stretch pose is verified** (brief 0.5–1s wobble pauses the countdown rather than resetting from scratch).
  - Reaches `0s` → plays a subtle success chime/banner, logs `completed = 1` in a new **`recovery_breaks`** table in `ergopulse.db`, and **resets `strain_load_sec` back to `0.0`**!
  - If skipped/snoozed → logs status (`snoozed` / `skipped`) and **keeps remaining strain load** so the user gets reminded again accurately.
- Feed `recovery_breaks` straight into v2.2's **Weekly Digest** so users see their real stretch completion rate and recovery speed!
- **Done when:** Dismissing without stretching leaves the strain timer elevated; holding the verified 15s stretch resets it cleanly to `0.0` and logs the completed break.

**Estimated Time for v2.3:**
- Solo manual: **6–9 hours**
- AI-assisted + real-stretch tuning: **3–4.5 hours**

---

## Combined Roadmap Timeline Summary

| Version | Focus | Solo Manual | AI-Assisted + Live Tuning | Key Dependency / Prerequisite |
| :--- | :--- | :---: | :---: | :--- |
| **v2.0** | Context-Aware Activity Classifier | 5–7 hrs | 2.5–3.5 hrs | ~10 min of your own labeled numeric sessions |
| **v2.1** | Upper-Body `PoseLandmarker` @ 1 FPS | 4.5–6 hrs | 2–3 hrs | `pose_landmarker_lite.task` model asset |
| **v2.2** | macOS Menu-Bar App + Weekly Digest | 6–8 hrs | 2.5–4 hrs | `rumps` (macOS) + local Chart.js asset |
| **v2.3** | Closed-Loop Verified Micro-Breaks | 6–9 hrs | 3–4.5 hrs | Confirm Jyoi trigger API / Shortcut name |
| **Total (v2.0–v2.3)** | **Full Closed-Loop Ergonomics Suite** | **~21.5 – 30 hrs** | **~10 – 15 hrs** | Recommended build order: **v2.0 → v2.1 → v2.2 → v2.3** |

---

## Recommended Rollout Strategy & Key Risks

- **Build sequentially, tag every release on GitHub (`v2.0`, `v2.1`, `v2.2`, `v2.3`)** so you can always roll back cleanly if one experiment needs tuning.
- **Database migrations:** Always use `CREATE TABLE IF NOT EXISTS` and safe `ALTER TABLE ... ADD COLUMN` checks so existing v1.0 `ergopulse.db` history is never lost.
- **Main-thread safety on macOS:** Keep `rumps` / AppKit overlay UI strictly on the main thread and run webcam + MediaPipe inference in a worker thread.
- **Web app parity (optional):** Once v2.0 (`activity_model.json`) stabilizes in Python, the exact same JSON weights can be loaded directly inside `web/geometry.js` so the browser app gets activity awareness too with zero retraining!
- **MacBook Neo 8 GB budget target:** Keep total RSS under **~220–260 MB** even with `HandLandmarker` + throttled `PoseLandmarker` + menu-bar tray active simultaneously.
