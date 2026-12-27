"""ErgoPulse main entrypoint: webcam loop, adaptive FPS, sustained-strain alerts, and HUD.

Privacy guarantee: video frames remain strictly in RAM for landmark extraction and are
discarded immediately. Nothing is recorded, saved, or uploaded.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

# Configure a writable Matplotlib cache before importing mediapipe (which imports
# matplotlib transitively) to avoid slow/noisy cache warnings on restricted dirs.
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "ergopulse-mpl"),
)

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
from mediapipe.tasks import python as mp_python  # noqa: E402
from mediapipe.tasks.python import vision as mp_vision  # noqa: E402
import numpy as np  # noqa: E402

from geometry import (  # noqa: E402
    CalibrationAccumulator,
    HIGH_SCORE_THRESHOLD,
    HandPostureAnalyzer,
    MILD_SCORE_THRESHOLD,
    STATE_HIGH,
    STATE_MILD,
    STATE_NON_DESK,
    StrainMetrics,
    landmarks_to_array,
    normalize_handedness,
)
from store import DEFAULT_DB_PATH, ErgoStore  # noqa: E402

def _resolve_default_model_path() -> Path:
    """Locate hand_landmarker.task in source checkout or PyInstaller bundle."""
    bundle_dir = getattr(sys, "_MEIPASS", None)
    if bundle_dir:
        candidate = Path(bundle_dir) / "hand_landmarker.task"
        if candidate.is_file():
            return candidate
    return Path(__file__).resolve().parent / "hand_landmarker.task"


def _resolve_default_db_path() -> Path:
    """Use project directory in dev mode and OS user-data directory when frozen."""
    if not getattr(sys, "frozen", False):
        return DEFAULT_DB_PATH
    system_name = platform.system()
    if system_name == "Darwin":
        base = Path.home() / "Library" / "Application Support" / "ErgoPulse"
    elif system_name == "Windows":
        appdata = os.environ.get("APPDATA")
        base = (Path(appdata) if appdata else Path.home() / "AppData" / "Roaming") / "ErgoPulse"
    else:
        xdg = os.environ.get("XDG_DATA_HOME")
        base = (Path(xdg) if xdg else Path.home() / ".local" / "share") / "ergopulse"
    return base / "ergopulse.db"


DEFAULT_MODEL_PATH = _resolve_default_model_path()
MODEL_DOWNLOAD_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
WINDOW_NAME = "ErgoPulse"

# Minimal skeleton connections for the lightweight HUD preview
_HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)

# Adaptive FPS tiers
TIER_CALIBRATING = "CALIBRATING"
TIER_ACTIVE = "ACTIVE_STRAIN"
TIER_NEUTRAL = "STEADY_NEUTRAL"
TIER_IDLE = "IDLE_AWAY"

TIER_FPS = {
    TIER_CALIBRATING: 15.0,
    TIER_ACTIVE: 10.0,
    TIER_NEUTRAL: 4.0,
    TIER_IDLE: 1.5,
}

# Actionable coaching hints matched to dominant_issue labels from geometry.py
_CORRECTION_HINTS = {
    "Wrist Extension": "Lower palms & relax wrists closer to neutral.",
    "Wrist Flexion": "Raise wrists slightly so hands stay inline with forearms.",
    "Ulnar Drift": "Center hands straight over the keyboard instead of angling outward.",
    "Radial Drift": "Relax thumbs/wrists inward to straighten your wrist line.",
    "Wrist Twist": "Level your palms gently and loosen shoulder tension.",
    "Finger Hover Tension": "Rest fingertips lightly instead of holding them lifted.",
    "Thumb Reach Strain": "Relax your thumb closer to your palm.",
}


def _hint_for_issue(issue: str) -> str:
    for prefix, hint in _CORRECTION_HINTS.items():
        if issue.startswith(prefix):
            return hint
    return "Shake out your hands briefly and reset to your neutral pose."


def _escape_applescript(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def _escape_powershell(text: str) -> str:
    return text.replace("'", "''").replace("\n", " ")


def _escape_xml(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


class CrossPlatformNotifier:
    """Dispatches native OS notifications asynchronously without stalling the camera loop."""

    def __init__(self, system_name: str | None = None) -> None:
        self.system_name = system_name or platform.system()
        self.last_message: str = ""
        self.last_banner_until: float = 0.0
        self._lock = threading.Lock()

    def send_sync(self, title: str, message: str) -> bool:
        """Send one notification synchronously (safe to call from worker threads)."""
        clean_title = title.strip() or "ErgoPulse"
        clean_msg = message.strip()
        try:
            if self.system_name == "Darwin":
                script = (
                    f'display notification "{_escape_applescript(clean_msg)}" '
                    f'with title "{_escape_applescript(clean_title)}"'
                )
                result = subprocess.run(
                    ["osascript", "-e", script],
                    check=False,
                    timeout=3.0,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return result.returncode == 0

            if self.system_name == "Linux":
                if not shutil.which("notify-send"):
                    return False
                result = subprocess.run(
                    ["notify-send", clean_title, clean_msg],
                    check=False,
                    timeout=3.0,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return result.returncode == 0

            if self.system_name == "Windows":
                shell = shutil.which("pwsh") or shutil.which("powershell")
                if not shell:
                    return False
                xml_title = _escape_powershell(_escape_xml(clean_title))
                xml_msg = _escape_powershell(_escape_xml(clean_msg))
                ps_script = (
                    "[Windows.UI.Notifications.ToastNotificationManager, "
                    "Windows.UI.Notifications, ContentType = WindowsRuntime] > $null; "
                    "$xml = [Windows.Data.Xml.Dom.XmlDocument]::new(); "
                    f"$xml.LoadXml('<toast><visual><binding template=\"ToastText02\">"
                    f"<text id=\"1\">{xml_title}</text>"
                    f"<text id=\"2\">{xml_msg}</text></binding></visual></toast>'); "
                    "$toast = [Windows.UI.Notifications.ToastNotification]::new($xml); "
                    "[Windows.UI.Notifications.ToastNotificationManager]"
                    "::CreateToastNotifier('ErgoPulse').Show($toast)"
                )
                result = subprocess.run(
                    [shell, "-NoProfile", "-Command", ps_script],
                    check=False,
                    timeout=4.0,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return result.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
        return False

    def notify_async(
        self,
        title: str,
        message: str,
        on_done: object | None = None,
    ) -> None:
        """Fire a notification on a daemon thread and set a temporary HUD banner."""
        with self._lock:
            self.last_message = f"{title}: {message}"
            self.last_banner_until = time.monotonic() + 6.0

        print(f"[ALERT] {title} — {message}", flush=True)

        def _worker() -> None:
            ok = self.send_sync(title, message)
            if callable(on_done):
                on_done(ok)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

    def current_banner(self, now_mono: float) -> str | None:
        with self._lock:
            if now_mono <= self.last_banner_until and self.last_message:
                return self.last_message
            return None


@dataclass(frozen=True)
class AlertEvent:
    hand_side: str
    dominant_issue: str
    peak_score: float
    sustained_seconds: float
    title: str
    message: str


class SustainedStrainEngine:
    """Leaky-bucket strain debt state machine with severity weighting and cooldown.

    Avoids false alarms from brief reaches while catching chronic unhealthy posture.
    """

    def __init__(
        self,
        sustained_sec: float = 45.0,
        cooldown_sec: float = 300.0,
        warn_threshold: float = MILD_SCORE_THRESHOLD,
        high_threshold: float = HIGH_SCORE_THRESHOLD,
        neutral_recovery_rate: float = 1.5,
        away_recovery_rate: float = 2.5,
    ) -> None:
        self.sustained_sec = max(1.0, float(sustained_sec))
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.warn_threshold = float(warn_threshold)
        self.high_threshold = float(high_threshold)
        self.neutral_recovery_rate = float(neutral_recovery_rate)
        self.away_recovery_rate = float(away_recovery_rate)

        self.strain_load_sec: float = 0.0
        self.last_alert_mono: float | None = None
        self.state: str = "NEUTRAL"
        self._peak_score: float = 0.0
        self._dominant_hand: str = "Right"
        self._dominant_issue: str = "Neutral"

    def reset(self) -> None:
        self.strain_load_sec = 0.0
        self._peak_score = 0.0
        self._dominant_issue = "Neutral"
        self.state = "NEUTRAL"

    def update(
        self,
        hand_metrics: list[StrainMetrics],
        dt_sec: float,
        now_mono: float,
        paused: bool = False,
        calibrated: bool = True,
    ) -> AlertEvent | None:
        dt = max(0.0, min(dt_sec, 2.0))

        if not calibrated:
            self.reset()
            self.state = "UNCALIBRATED"
            return None

        if paused:
            self.strain_load_sec = max(0.0, self.strain_load_sec - dt * self.away_recovery_rate)
            if self.strain_load_sec == 0.0:
                self._peak_score = 0.0
                self._dominant_issue = "Neutral"
            self.state = "PAUSED"
            return None

        in_cooldown = (
            self.last_alert_mono is not None
            and (now_mono - self.last_alert_mono) < self.cooldown_sec
        )

        if not hand_metrics:
            self.strain_load_sec = max(0.0, self.strain_load_sec - dt * self.away_recovery_rate)
            if self.strain_load_sec == 0.0:
                self._peak_score = 0.0
                self._dominant_issue = "Neutral"
            self.state = "COOLDOWN" if in_cooldown else "AWAY"
            return None

        active_metrics = [m for m in hand_metrics if m.state != STATE_NON_DESK]
        if not active_metrics:
            # Hands are visible but flipped/raised outside plausible desk posture;
            # decay gently instead of spiking into false HIGH strain.
            self.strain_load_sec = max(0.0, self.strain_load_sec - dt * self.neutral_recovery_rate)
            if self.strain_load_sec == 0.0:
                self._peak_score = 0.0
                self._dominant_issue = "Neutral"
            self.state = "COOLDOWN" if in_cooldown else "OFF_POSE"
            return None

        worst = max(active_metrics, key=lambda m: m.composite_score)

        if worst.composite_score >= self.high_threshold:
            self.strain_load_sec += dt * 1.5
            if worst.composite_score >= self._peak_score:
                self._peak_score = worst.composite_score
                self._dominant_hand = worst.hand_side
                self._dominant_issue = worst.dominant_issue
            self.state = "COOLDOWN" if in_cooldown else "HIGH_STRAIN"
        elif worst.composite_score >= self.warn_threshold:
            self.strain_load_sec += dt * 1.0
            if worst.composite_score >= self._peak_score or self._dominant_issue == "Neutral":
                self._peak_score = worst.composite_score
                self._dominant_hand = worst.hand_side
                self._dominant_issue = worst.dominant_issue
            self.state = "COOLDOWN" if in_cooldown else "ELEVATED"
        else:
            self.strain_load_sec = max(0.0, self.strain_load_sec - dt * self.neutral_recovery_rate)
            if self.strain_load_sec == 0.0:
                self._peak_score = 0.0
                self._dominant_issue = "Neutral"
            self.state = "COOLDOWN" if in_cooldown else "NEUTRAL"

        if self.strain_load_sec >= self.sustained_sec and not in_cooldown:
            issue = self._dominant_issue if self._dominant_issue != "Neutral" else worst.dominant_issue
            hand = self._dominant_hand or worst.hand_side
            peak = max(self._peak_score, worst.composite_score)
            sustained = self.strain_load_sec
            hint = _hint_for_issue(issue)
            title = "ErgoPulse — Sustained Wrist Strain"
            message = f"{hand} hand: {issue} ({sustained:.0f}s load). {hint}"

            self.last_alert_mono = now_mono
            # Retain partial load so users who ignore the alert get reminded after cooldown
            self.strain_load_sec = self.sustained_sec * 0.35
            self._peak_score = 0.0
            self.state = "COOLDOWN"
            return AlertEvent(
                hand_side=hand,
                dominant_issue=issue,
                peak_score=peak,
                sustained_seconds=sustained,
                title=title,
                message=message,
            )

        return None


class AdaptiveFPSScheduler:
    """Selects processing frame rate based on calibration, strain, and presence."""

    def __init__(
        self,
        steady_neutral_after_sec: float = 5.0,
        away_after_sec: float = 8.0,
        active_score_threshold: float = 35.0,
    ) -> None:
        self.steady_neutral_after_sec = float(steady_neutral_after_sec)
        self.away_after_sec = float(away_after_sec)
        self.active_score_threshold = float(active_score_threshold)

        self._last_hand_seen_mono: float | None = None
        self._last_active_mono: float | None = None
        self.current_tier: str = TIER_IDLE

    def select_tier(
        self,
        now_mono: float,
        hands_present: bool,
        max_score: float,
        calibrating: bool = False,
        paused: bool = False,
    ) -> tuple[str, float]:
        if calibrating:
            self.current_tier = TIER_CALIBRATING
            return self.current_tier, TIER_FPS[self.current_tier]

        if paused:
            self.current_tier = TIER_IDLE
            return self.current_tier, TIER_FPS[self.current_tier]

        if hands_present:
            if self._last_hand_seen_mono is None or (now_mono - self._last_hand_seen_mono) > 2.0:
                self._last_active_mono = now_mono
            self._last_hand_seen_mono = now_mono
            if max_score >= self.active_score_threshold:
                self._last_active_mono = now_mono

            if (
                self._last_active_mono is not None
                and (now_mono - self._last_active_mono) >= self.steady_neutral_after_sec
            ):
                self.current_tier = TIER_NEUTRAL
            else:
                self.current_tier = TIER_ACTIVE
        else:
            if (
                self._last_hand_seen_mono is None
                or (now_mono - self._last_hand_seen_mono) >= self.away_after_sec
            ):
                self.current_tier = TIER_IDLE
            else:
                self.current_tier = TIER_NEUTRAL

        return self.current_tier, TIER_FPS[self.current_tier]


def open_camera(camera_index: int) -> cv2.VideoCapture:
    """Open webcam using the preferred native backend for the current OS."""
    system_name = platform.system()
    if system_name == "Darwin":
        backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
    elif system_name == "Windows":
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    elif system_name == "Linux":
        backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]

    for backend in backends:
        cap = cv2.VideoCapture(camera_index, backend)
        if not cap.isOpened():
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 15)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Warm-up reads: macOS AVFoundation often returns False on the very first read
        for _ in range(15):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return cap
            time.sleep(0.08)

        cap.release()

    raise RuntimeError(
        f"Could not read frames from camera index {camera_index}. "
        "Verify webcam availability and OS camera permissions."
    )


def _state_color(state: str) -> tuple[int, int, int]:
    if state in (STATE_HIGH, "HIGH_STRAIN"):
        return (60, 70, 235)      # red
    if state in (STATE_MILD, "ELEVATED"):
        return (40, 175, 245)     # amber
    if state in ("CALIBRATING", "COUNTDOWN"):
        return (235, 190, 50)     # cyan-yellow
    if state in ("PAUSED", "UNCALIBRATED", "AWAY", "OFF_POSE", STATE_NON_DESK):
        return (170, 175, 185)    # muted gray-blue
    if state == "COOLDOWN":
        return (190, 120, 220)    # soft violet
    return (80, 205, 95)          # green


def _header_label(state: str) -> str:
    labels = {
        "NEUTRAL": "POSTURE: OK",
        "ELEVATED": "POSTURE: MILD STRAIN",
        "HIGH_STRAIN": "POSTURE: HIGH STRAIN",
        "OFF_POSE": "OFF-DESK POSE (IGNORED)",
        "AWAY": "HANDS AWAY",
        "PAUSED": "PAUSED",
        "UNCALIBRATED": "UNCALIBRATED",
        "COOLDOWN": "ALERT COOLDOWN",
        "COUNTDOWN": "CALIBRATION COUNTDOWN",
        "CALIBRATING": "CALIBRATING — HOLD STILL",
    }
    return labels.get(state, state)


def _draw_hud(
    frame_bgr: np.ndarray,
    detection_result: mp_vision.HandLandmarkerResult,
    metrics_list: list[StrainMetrics],
    engine: SustainedStrainEngine,
    fps_tier: str,
    target_fps: float,
    mirror: bool,
    countdown_remaining: float | None,
    calibrating_remaining: float | None,
    banner: str | None,
) -> np.ndarray:
    canvas = cv2.flip(frame_bgr, 1) if mirror else frame_bgr.copy()
    h, w = canvas.shape[:2]

    # Draw minimal hand skeletons
    if detection_result.hand_landmarks:
        for hand_lms in detection_result.hand_landmarks:
            pts = []
            for lm in hand_lms:
                px = int((1.0 - lm.x) * w) if mirror else int(lm.x * w)
                py = int(lm.y * h)
                pts.append((px, py))
            for a, b in _HAND_CONNECTIONS:
                cv2.line(canvas, pts[a], pts[b], (180, 225, 180), 1, cv2.LINE_AA)
            for px, py in pts:
                cv2.circle(canvas, (px, py), 3, (90, 230, 110), -1, cv2.LINE_AA)

    # Top dark status bar
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 108), (18, 20, 24), -1)
    cv2.rectangle(overlay, (0, h - 34), (w, h), (18, 20, 24), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    if countdown_remaining is not None:
        status_key = "COUNTDOWN"
    elif calibrating_remaining is not None:
        status_key = "CALIBRATING"
    else:
        status_key = engine.state
    color = _state_color(status_key)
    cv2.putText(
        canvas,
        f"ErgoPulse | {_header_label(status_key)}",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"{fps_tier} ({target_fps:.1f} FPS)",
        (w - 235, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (210, 215, 225),
        1,
        cv2.LINE_AA,
    )

    if countdown_remaining is not None:
        cv2.putText(
            canvas,
            f"Rest hands flat on keyboard/desk... {countdown_remaining:.1f}s",
            (14, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (235, 210, 80),
            1,
            cv2.LINE_AA,
        )
    elif calibrating_remaining is not None:
        cv2.putText(
            canvas,
            f"Hold completely still — recording baseline... {calibrating_remaining:.1f}s",
            (14, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.49,
            (235, 210, 80),
            1,
            cv2.LINE_AA,
        )
    elif not metrics_list:
        msg = (
            "Rest hands comfortably & press C to calibrate."
            if engine.state == "UNCALIBRATED"
            else "No calibrated hands in frame."
        )
        cv2.putText(
            canvas,
            msg,
            (14, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (215, 215, 215),
            1,
            cv2.LINE_AA,
        )
    else:
        y_pos = 48
        for m in metrics_list[:2]:
            if m.state == STATE_NON_DESK:
                line = f"{m.hand_side}: off-desk pose ignored (P{m.pitch_deg:+.0f} Y{m.yaw_deg:+.0f} R{m.roll_deg:+.0f})"
            else:
                line = (
                    f"{m.hand_side[0]}: {m.composite_score:4.0f} "
                    f"P{m.pitch_deg:+4.0f} Y{m.yaw_deg:+4.0f} R{m.roll_deg:+4.0f}  "
                    f"{m.dominant_issue}"
                )
            cv2.putText(
                canvas,
                line,
                (14, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                _state_color(m.state),
                1,
                cv2.LINE_AA,
            )
            y_pos += 18

    # Sustained alert timer label + bar (clearly separated from live posture state)
    bar_x, bar_y, bar_w, bar_h = 14, 94, w - 28, 7
    cv2.putText(
        canvas,
        f"Alert timer: {engine.strain_load_sec:.1f}s / {engine.sustained_sec:.0f}s "
        "(notification fires only when full)",
        (14, 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (195, 200, 212),
        1,
        cv2.LINE_AA,
    )
    ratio = min(1.0, engine.strain_load_sec / engine.sustained_sec)
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (65, 70, 80), -1)
    fill_w = int(bar_w * ratio)
    if fill_w > 0:
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color, -1)

    if banner:
        cv2.rectangle(canvas, (12, h - 70), (w - 12, h - 40), (35, 45, 70), -1)
        cv2.putText(
            canvas,
            banner[:82],
            (20, h - 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (245, 245, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        "C Calibrate   H Hide HUD   P Pause   T Test Alert   Q Quit",
        (14, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (210, 215, 225),
        1,
        cv2.LINE_AA,
    )
    return canvas


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ErgoPulse — local real-time desk ergonomics & wrist strain monitor"
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to hand_landmarker.task")
    parser.add_argument("--db", type=Path, default=_resolve_default_db_path(), help="Path to SQLite telemetry DB")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--sustained-sec", type=float, default=45.0, help="Effective strain seconds before alert")
    parser.add_argument("--cooldown-sec", type=float, default=300.0, help="Seconds between repeated alerts")
    parser.add_argument("--calibrate-countdown-sec", type=float, default=2.0, help="Countdown before recording neutral pose")
    parser.add_argument("--calibrate-sec", type=float, default=1.5, help="Calibration capture duration in seconds")
    parser.add_argument("--calibrate-max-spread", type=float, default=14.0, help="Max allowed hand motion (deg) during calibration")
    parser.add_argument("--headless", action="store_true", help="Start without OpenCV preview window")
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirror in HUD preview")
    parser.add_argument("--test-alert", action="store_true", help="Send a test OS notification and exit")
    return parser.parse_args(argv)


def _create_landmarker(model_path: Path) -> mp_vision.HandLandmarker:
    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def run_app(args: argparse.Namespace) -> int:
    notifier = CrossPlatformNotifier()

    if args.test_alert:
        ok = notifier.send_sync("ErgoPulse", "Test notification succeeded.")
        print(f"Notification sent: {ok}")
        return 0 if ok else 1

    model_path = args.model.expanduser().resolve()
    if not model_path.is_file():
        print(
            f"ERROR: Model asset not found at {model_path}.\n"
            f"Download it with:\n  curl -L -o \"{model_path}\" \"{MODEL_DOWNLOAD_URL}\"",
            file=sys.stderr,
        )
        return 1

    store = ErgoStore(args.db.expanduser().resolve())
    analyzer = HandPostureAnalyzer()
    loaded_baselines = store.load_active_calibrations()
    for baseline in loaded_baselines.values():
        analyzer.set_baseline(baseline)

    if loaded_baselines:
        sides = ", ".join(sorted(loaded_baselines.keys()))
        print(f"[ErgoPulse] Loaded saved neutral baseline for: {sides}")
    else:
        print("[ErgoPulse] No saved calibration found. Press C in relaxed neutral posture.")

    session_id = store.start_session()
    engine = SustainedStrainEngine(
        sustained_sec=args.sustained_sec,
        cooldown_sec=args.cooldown_sec,
    )
    fps_scheduler = AdaptiveFPSScheduler()

    stop_requested = False

    def _handle_signal(signum: int, frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    cap: cv2.VideoCapture | None = None
    landmarker: mp_vision.HandLandmarker | None = None
    show_hud = not args.headless
    paused = False
    countdown_until: float | None = None
    calibrating_until: float | None = None
    calib_accumulators: dict[str, CalibrationAccumulator] = {}

    session_start_mono = time.monotonic()
    last_loop_mono = session_start_mono
    last_timestamp_ms = 0
    active_seconds = 0.0

    try:
        cap = open_camera(args.camera_index)
        landmarker = _create_landmarker(model_path)
        print(
            f"[ErgoPulse] Session #{session_id} started "
            f"(HUD={'off' if not show_hud else 'on'}, "
            f"sustained={args.sustained_sec:.0f}s, cooldown={args.cooldown_sec:.0f}s)."
        )
        if show_hud:
            print("[ErgoPulse] Keys: C=Calibrate, H=Hide/Show HUD, P=Pause, T=Test Alert, Q=Quit")
        else:
            print("[ErgoPulse] Headless mode active. Press Ctrl+C to quit.")

        while not stop_requested:
            loop_start = time.monotonic()
            dt_sec = loop_start - last_loop_mono
            last_loop_mono = loop_start

            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None or frame_bgr.size == 0:
                time.sleep(0.05)
                continue

            # Strictly monotonic millisecond timestamp required by MediaPipe VIDEO mode
            now_ms = time.monotonic_ns() // 1_000_000
            timestamp_ms = max(last_timestamp_ms + 1, now_ms)
            last_timestamp_ms = timestamp_ms

            rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

            metrics_list: list[StrainMetrics] = []
            hands_present = bool(detection_result.hand_world_landmarks)

            countdown_remaining: float | None = None
            if countdown_until is not None:
                countdown_remaining = max(0.0, countdown_until - loop_start)
                if countdown_remaining <= 0.0:
                    countdown_until = None
                    countdown_remaining = None
                    calib_accumulators.clear()
                    calibrating_until = loop_start + max(0.5, float(args.calibrate_sec))
                    print(f"[ErgoPulse] Recording neutral pose for {args.calibrate_sec:.1f}s — hold still.")

            in_calib_flow = countdown_until is not None or calibrating_until is not None

            if hands_present:
                for idx, world_lms in enumerate(detection_result.hand_world_landmarks):
                    raw_side = (
                        detection_result.handedness[idx][0].category_name
                        if idx < len(detection_result.handedness)
                        and detection_result.handedness[idx]
                        else "Right"
                    )
                    try:
                        side = normalize_handedness(raw_side)
                        pts = landmarks_to_array(world_lms)
                    except ValueError:
                        continue

                    if calibrating_until is not None:
                        acc = calib_accumulators.setdefault(
                            side, CalibrationAccumulator(side, target_samples=18)
                        )
                        acc.add_sample(pts)
                    elif countdown_until is None and not paused:
                        metrics = analyzer.analyze(pts, side, loop_start)
                        if metrics is not None:
                            metrics_list.append(metrics)

            calibrating_remaining: float | None = None
            if calibrating_until is not None:
                calibrating_remaining = max(0.0, calibrating_until - loop_start)
                if calibrating_remaining <= 0.0:
                    saved_sides: list[str] = []
                    rejected_sides: list[str] = []
                    for side, acc in calib_accumulators.items():
                        if acc.count < 5:
                            rejected_sides.append(f"{side} (too few frames)")
                        elif not acc.is_stable(args.calibrate_max_spread):
                            spread = acc.angular_spread_deg()
                            rejected_sides.append(f"{side} (moved {spread:.0f}° — hold still)")
                        else:
                            baseline = acc.finalize()
                            analyzer.set_baseline(baseline)
                            store.save_calibration(baseline)
                            saved_sides.append(f"{side} ({baseline.sample_count} frames)")
                    calib_accumulators.clear()
                    calibrating_until = None
                    engine.reset()
                    if saved_sides:
                        msg = "Calibrated " + ", ".join(saved_sides)
                        if rejected_sides:
                            msg += " | Skipped: " + ", ".join(rejected_sides)
                        print(f"[ErgoPulse] {msg}")
                        notifier.notify_async("ErgoPulse", msg)
                    elif rejected_sides:
                        msg = "Calibration rejected: " + ", ".join(rejected_sides) + ". Press C to retry."
                        print(f"[ErgoPulse] {msg}")
                        notifier.notify_async("ErgoPulse — Retry Calibration", msg)
                    else:
                        print("[ErgoPulse] Calibration had too few hand frames; try again with hands visible.")

            max_score = max((m.composite_score for m in metrics_list if m.state != STATE_NON_DESK), default=0.0)
            fps_tier, target_fps = fps_scheduler.select_tier(
                now_mono=loop_start,
                hands_present=hands_present,
                max_score=max_score,
                calibrating=in_calib_flow,
                paused=paused,
            )

            if not paused and not in_calib_flow and metrics_list:
                active_seconds += dt_sec
                for m in metrics_list:
                    store.record_snapshot(m, fps_tier, mono_sec=loop_start)

            alert_event = engine.update(
                hand_metrics=metrics_list,
                dt_sec=dt_sec,
                now_mono=loop_start,
                paused=paused or in_calib_flow,
                calibrated=analyzer.has_any_baseline(),
            )
            if alert_event is not None:
                def _log_alert(notified_ok: bool, ev: AlertEvent = alert_event) -> None:
                    store.record_alert(
                        hand_side=ev.hand_side,
                        dominant_issue=ev.dominant_issue,
                        peak_score=ev.peak_score,
                        sustained_seconds=ev.sustained_seconds,
                        notified=notified_ok,
                    )
                notifier.notify_async(alert_event.title, alert_event.message, on_done=_log_alert)

            elapsed = time.monotonic() - loop_start
            target_period = 1.0 / target_fps
            wait_ms = max(1, int((target_period - elapsed) * 1000))

            if show_hud:
                hud = _draw_hud(
                    frame_bgr=frame_bgr,
                    detection_result=detection_result,
                    metrics_list=metrics_list,
                    engine=engine,
                    fps_tier=fps_tier,
                    target_fps=target_fps,
                    mirror=not args.no_mirror,
                    countdown_remaining=countdown_remaining,
                    calibrating_remaining=calibrating_remaining,
                    banner=notifier.current_banner(loop_start),
                )
                cv2.imshow(WINDOW_NAME, hud)
                key = cv2.waitKey(wait_ms) & 0xFF
                if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                    stop_requested = True
                elif key in (ord("c"), ord("C")):
                    calib_accumulators.clear()
                    calibrating_until = None
                    countdown_until = time.monotonic() + max(0.0, float(args.calibrate_countdown_sec))
                    print(
                        f"[ErgoPulse] Calibration countdown: {args.calibrate_countdown_sec:.1f}s — "
                        "rest hands neutrally on keyboard/desk and hold still."
                    )
                elif key in (ord("p"), ord("P")):
                    paused = not paused
                    print(f"[ErgoPulse] {'Paused' if paused else 'Resumed'}.")
                elif key in (ord("h"), ord("H")):
                    show_hud = False
                    cv2.destroyWindow(WINDOW_NAME)
                    print("[ErgoPulse] HUD hidden to save resources. Press Ctrl+C to quit.")
                elif key in (ord("t"), ord("T")):
                    notifier.notify_async("ErgoPulse", "Test alert: notifications are working.")
            else:
                if wait_ms > 1:
                    time.sleep(wait_ms / 1000.0)

        return 0
    finally:
        if cap is not None:
            cap.release()
        if landmarker is not None:
            landmarker.close()
        cv2.destroyAllWindows()
        store.end_session(active_seconds=active_seconds, session_id=session_id)
        store.close()
        print(f"[ErgoPulse] Session #{session_id} closed cleanly ({active_seconds:.1f}s active).")


def main() -> int:
    return run_app(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
