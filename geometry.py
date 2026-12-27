"""3D hand posture geometry, calibration, time-aware EMA smoothing, and strain scoring.

Uses MediaPipe HandLandmarker 3D metric world landmarks (21 points per hand) to
measure relative wrist extension/flexion (pitch), ulnar/radial deviation (yaw),
pronation/supination twist (roll), and intrinsic finger/thumb tension relative
to a user-calibrated neutral resting pose.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

# MediaPipe HandLandmarker 21-point indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
MIDDLE_MCP = 9
MIDDLE_PIP = 10
RING_MCP = 13
RING_PIP = 14
PINKY_MCP = 17
PINKY_PIP = 18

_FINGER_PAIRS = (
    (INDEX_MCP, INDEX_PIP),
    (MIDDLE_MCP, MIDDLE_PIP),
    (RING_MCP, RING_PIP),
    (PINKY_MCP, PINKY_PIP),
)

_EPS = 1e-6

# Ergonomic thresholds (degrees) & weights
DEFAULT_THRESHOLDS = {
    "pitch_ext": (10.0, 30.0, 1.00),   # Dorsal bend upward (extension)
    "pitch_flex": (12.0, 35.0, 0.75),  # Palmar bend downward (flexion)
    "yaw_ulnar": (8.0, 22.0, 1.00),    # Pinky-side drift (ulnar)
    "yaw_radial": (10.0, 25.0, 0.75),  # Thumb-side drift (radial)
    # Roll relies on single-webcam Z depth across the narrow knuckle span, so it is
    # weighted conservatively so noisy twist estimates alone cannot trigger HIGH strain.
    "roll": (16.0, 42.0, 0.35),        # Axial twist
    "claw": (12.0, 35.0, 0.60),        # Finger MCP hover/curl delta
    "thumb": (12.0, 35.0, 0.50),       # Thumb abduction/reach delta
}

# Angles beyond physically plausible typing posture indicate a non-desk hand pose
# (e.g., palm flipped toward camera, waving, or resting vertically).
MAX_DESK_PITCH_DEG = 65.0
MAX_DESK_YAW_DEG = 55.0
MAX_DESK_ROLL_DEG = 65.0

STATE_NEUTRAL = "NEUTRAL"
STATE_MILD = "MILD"
STATE_HIGH = "HIGH"
STATE_NON_DESK = "NON_DESK"

MILD_SCORE_THRESHOLD = 42.0
HIGH_SCORE_THRESHOLD = 65.0


def normalize_handedness(handedness: str) -> str:
    """Normalize handedness labels to 'Left' or 'Right'."""
    label = handedness.strip().capitalize()
    if label not in ("Left", "Right"):
        raise ValueError(f"Expected handedness 'Left' or 'Right', got {handedness!r}")
    return label


def landmarks_to_array(landmarks: Sequence[object]) -> np.ndarray:
    """Convert 21 MediaPipe landmark objects or (x, y, z) tuples into a (21, 3) float64 array."""
    if len(landmarks) != 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks)}")

    first = landmarks[0]
    if hasattr(first, "x") and hasattr(first, "y") and hasattr(first, "z"):
        pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float64)
    else:
        pts = np.asarray(landmarks, dtype=np.float64)
        if pts.shape != (21, 3):
            raise ValueError(f"Expected landmark array shape (21, 3), got {pts.shape}")

    if not np.all(np.isfinite(pts)):
        raise ValueError("Hand landmarks contain non-finite values")
    return pts


def _unit(vec: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vec))
    if norm < _EPS:
        return None
    return vec / norm


def _angle_deg(v1: np.ndarray, v2: np.ndarray) -> float | None:
    u1 = _unit(v1)
    u2 = _unit(v2)
    if u1 is None or u2 is None:
        return None
    dot = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
    return math.degrees(math.acos(dot))


def project_to_so3(matrix: np.ndarray) -> np.ndarray:
    """Project a near-rotation 3x3 matrix onto the nearest proper rotation matrix in SO(3)."""
    u, _, vt = np.linalg.svd(matrix)
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return rot


def compute_palm_basis(points: np.ndarray, handedness: str) -> np.ndarray | None:
    """Build a right-handed 3x3 orthonormal palm basis [x, y, n] for one hand.

    - y axis: longitudinal direction from WRIST (0) to MIDDLE_MCP (9)
    - n axis: palm normal pointing consistently out of the dorsal back of the hand
    - x axis: re-orthogonalized lateral axis (y x n), ensuring det(R) == +1
    """
    side = normalize_handedness(handedness)
    y_axis = _unit(points[MIDDLE_MCP] - points[WRIST])
    if y_axis is None:
        return None

    if side == "Right":
        lat_raw = points[INDEX_MCP] - points[PINKY_MCP]
    else:
        lat_raw = points[PINKY_MCP] - points[INDEX_MCP]

    n_axis = _unit(np.cross(y_axis, lat_raw))
    if n_axis is None:
        return None

    x_axis = _unit(np.cross(y_axis, n_axis))
    if x_axis is None:
        return None

    return np.column_stack((x_axis, y_axis, n_axis))


def compute_intrinsic_metrics(points: np.ndarray) -> dict[str, float]:
    """Compute arm-position-independent finger curl, thumb reach, and splay angles (degrees)."""
    finger_angles: list[float] = []
    for mcp_idx, pip_idx in _FINGER_PAIRS:
        meta_vec = points[mcp_idx] - points[WRIST]
        prox_vec = points[pip_idx] - points[mcp_idx]
        ang = _angle_deg(meta_vec, prox_vec)
        if ang is not None:
            finger_angles.append(ang)

    claw_deg = float(np.mean(finger_angles)) if finger_angles else 0.0

    palm_index = points[INDEX_MCP] - points[WRIST]
    thumb_vec = points[THUMB_TIP] - points[THUMB_CMC]
    thumb_deg = _angle_deg(palm_index, thumb_vec) or 0.0

    idx_prox = points[INDEX_PIP] - points[INDEX_MCP]
    pnk_prox = points[PINKY_PIP] - points[PINKY_MCP]
    splay_deg = _angle_deg(idx_prox, pnk_prox) or 0.0

    return {
        "claw_deg": claw_deg,
        "thumb_deg": thumb_deg,
        "splay_deg": splay_deg,
    }


@dataclass(frozen=True)
class HandBaseline:
    """Calibrated neutral resting pose for a single hand."""

    hand_side: str
    basis: np.ndarray  # shape (3, 3), proper orthonormal rotation matrix
    intrinsic: dict[str, float]
    sample_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "hand_side": self.hand_side,
            "basis": self.basis.tolist(),
            "intrinsic": dict(self.intrinsic),
            "sample_count": int(self.sample_count),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "HandBaseline":
        basis = project_to_so3(np.asarray(data["basis"], dtype=np.float64))
        raw_intrinsic = data["intrinsic"]
        if not isinstance(raw_intrinsic, Mapping):
            raise ValueError("Baseline intrinsic metrics must be a mapping")
        intrinsic = {str(k): float(v) for k, v in raw_intrinsic.items()}
        return cls(
            hand_side=normalize_handedness(str(data["hand_side"])),
            basis=basis,
            intrinsic=intrinsic,
            sample_count=int(data.get("sample_count", 1)),
        )


def _rotation_distance_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    """Geodesic angle (degrees) between two proper 3x3 rotation matrices."""
    trace = float(np.trace(r1.T @ r2))
    cos_theta = float(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(cos_theta))


class CalibrationAccumulator:
    """Averages multiple calm frames into a jitter-free SO(3) hand baseline."""

    def __init__(self, hand_side: str, target_samples: int = 18) -> None:
        self.hand_side = normalize_handedness(hand_side)
        self.target_samples = max(1, int(target_samples))
        self._bases: list[np.ndarray] = []
        self._intrinsics: list[dict[str, float]] = []

    @property
    def count(self) -> int:
        return len(self._bases)

    @property
    def is_ready(self) -> bool:
        return self.count >= self.target_samples

    def add_sample(self, points: np.ndarray) -> bool:
        basis = compute_palm_basis(points, self.hand_side)
        if basis is None:
            return False
        intrinsic = compute_intrinsic_metrics(points)
        self._bases.append(basis)
        self._intrinsics.append(intrinsic)
        return True

    def angular_spread_deg(self) -> float:
        """90th-percentile geodesic deviation (degrees) of samples from the mean basis."""
        if len(self._bases) < 2:
            return 0.0
        mean_basis = project_to_so3(np.mean(np.stack(self._bases, axis=0), axis=0))
        dists = [_rotation_distance_deg(mean_basis, b) for b in self._bases]
        return float(np.percentile(dists, 90))

    def is_stable(self, max_spread_deg: float = 14.0) -> bool:
        return self.angular_spread_deg() <= max_spread_deg

    def finalize(self) -> HandBaseline:
        if not self._bases:
            raise ValueError(f"No valid calibration samples collected for {self.hand_side} hand")

        # Trim obvious outlier frames when enough samples were captured
        bases = self._bases
        intrinsics = self._intrinsics
        if len(bases) >= 6:
            initial_mean = project_to_so3(np.mean(np.stack(bases, axis=0), axis=0))
            dists = np.array([_rotation_distance_deg(initial_mean, b) for b in bases])
            cutoff = max(float(np.median(dists)) * 2.0, 6.0)
            kept = [i for i, d in enumerate(dists) if d <= cutoff]
            if len(kept) >= 4:
                bases = [bases[i] for i in kept]
                intrinsics = [intrinsics[i] for i in kept]

        mean_matrix = np.mean(np.stack(bases, axis=0), axis=0)
        basis = project_to_so3(mean_matrix)
        keys = intrinsics[0].keys()
        mean_intrinsic = {
            key: float(np.mean([sample[key] for sample in intrinsics]))
            for key in keys
        }
        return HandBaseline(
            hand_side=self.hand_side,
            basis=basis,
            intrinsic=mean_intrinsic,
            sample_count=len(bases),
        )


def decompose_relative_angles(
    baseline_basis: np.ndarray,
    current_basis: np.ndarray,
    handedness: str,
) -> tuple[float, float, float]:
    """Decompose dR = R0^T @ R into (pitch_deg, yaw_deg, roll_deg).

    Exact inverse for dR = Rz(yaw) @ Rx(pitch) @ Ry(roll):
    - pitch_deg > 0: wrist extension (back of hand bends toward forearm)
    - yaw_deg   > 0: ulnar drift (toward pinky side) for BOTH Left and Right hands
    - roll_deg:      axial wrist twist around longitudinal palm axis
    """
    side = normalize_handedness(handedness)
    rel = baseline_basis.T @ current_basis

    sin_pitch = float(np.clip(rel[2, 1], -1.0, 1.0))
    pitch_rad = math.asin(sin_pitch)
    cos_pitch = math.cos(pitch_rad)

    if abs(cos_pitch) > 1e-4:
        yaw_rad = math.atan2(-float(rel[0, 1]), float(rel[1, 1]))
        roll_rad = math.atan2(-float(rel[2, 0]), float(rel[2, 2]))
    else:
        # Fallback near +/-90 deg vertical gimbal singularity
        yaw_rad = math.atan2(float(rel[1, 0]), float(rel[0, 0]))
        roll_rad = 0.0

    pitch_deg = math.degrees(pitch_rad)
    yaw_deg = math.degrees(yaw_rad)
    roll_deg = math.degrees(roll_rad)

    # Normalize yaw sign so positive always means ulnar (pinky-side) drift
    if side == "Right":
        yaw_deg = -yaw_deg

    return pitch_deg, yaw_deg, roll_deg


class TimeAwareEMA:
    """Exponential moving average invariant to adaptive FPS changes.

    alpha(dt) = 1 - exp(-dt / tau)
    Automatically resets state if no update occurred for more than reset_gap_sec.
    """

    def __init__(self, tau_sec: float = 0.45, reset_gap_sec: float = 2.0) -> None:
        if tau_sec <= 0.0:
            raise ValueError("tau_sec must be positive")
        self.tau_sec = float(tau_sec)
        self.reset_gap_sec = float(reset_gap_sec)
        self._state: dict[str, float] | None = None
        self._last_ts: float | None = None

    def reset(self) -> None:
        self._state = None
        self._last_ts = None

    def update(self, values: Mapping[str, float], timestamp_sec: float) -> dict[str, float]:
        if self._state is None or self._last_ts is None:
            self._state = {k: float(v) for k, v in values.items()}
            self._last_ts = float(timestamp_sec)
            return dict(self._state)

        dt = float(timestamp_sec) - self._last_ts
        if dt > self.reset_gap_sec or dt < 0.0:
            self._state = {k: float(v) for k, v in values.items()}
            self._last_ts = float(timestamp_sec)
            return dict(self._state)

        alpha = 1.0 - math.exp(-dt / self.tau_sec) if dt > 0.0 else 0.0
        for key, value in values.items():
            prev = self._state.get(key, float(value))
            self._state[key] = prev + alpha * (float(value) - prev)
        self._last_ts = float(timestamp_sec)
        return dict(self._state)


@dataclass(frozen=True)
class StrainMetrics:
    """Smoothed biomechanical output for a single hand frame."""

    hand_side: str
    pitch_deg: float
    yaw_deg: float
    roll_deg: float
    claw_delta_deg: float
    thumb_delta_deg: float
    splay_delta_deg: float
    intrinsic_score: float
    composite_score: float
    state: str
    dominant_issue: str


def _ramp_ratio(magnitude: float, deadzone: float, full_scale: float) -> float:
    if magnitude <= deadzone:
        return 0.0
    if full_scale <= deadzone:
        return 1.0
    return min(1.0, (magnitude - deadzone) / (full_scale - deadzone))


def compute_strain_score(
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float,
    claw_delta_deg: float,
    thumb_delta_deg: float,
    thresholds: Mapping[str, tuple[float, float, float]] = DEFAULT_THRESHOLDS,
) -> tuple[float, float, str, str]:
    """Map smoothed deviation angles to (intrinsic_score, composite_score, state, dominant_issue)."""
    # Guard against non-desk hand flips / extreme single-webcam depth errors
    if (
        abs(roll_deg) > MAX_DESK_ROLL_DEG
        or abs(pitch_deg) > MAX_DESK_PITCH_DEG
        or abs(yaw_deg) > MAX_DESK_YAW_DEG
    ):
        return 0.0, 0.0, STATE_NON_DESK, "Off-desk hand pose"

    components: list[tuple[float, str]] = []

    if pitch_deg >= 0.0:
        dz, fs, w = thresholds["pitch_ext"]
        components.append((_ramp_ratio(pitch_deg, dz, fs) * w, f"Wrist Extension +{pitch_deg:.0f}°"))
    else:
        dz, fs, w = thresholds["pitch_flex"]
        components.append((_ramp_ratio(-pitch_deg, dz, fs) * w, f"Wrist Flexion {pitch_deg:.0f}°"))

    if yaw_deg >= 0.0:
        dz, fs, w = thresholds["yaw_ulnar"]
        components.append((_ramp_ratio(yaw_deg, dz, fs) * w, f"Ulnar Drift +{yaw_deg:.0f}°"))
    else:
        dz, fs, w = thresholds["yaw_radial"]
        components.append((_ramp_ratio(-yaw_deg, dz, fs) * w, f"Radial Drift {yaw_deg:.0f}°"))

    dz, fs, w = thresholds["roll"]
    components.append((_ramp_ratio(abs(roll_deg), dz, fs) * w, f"Wrist Twist {roll_deg:+.0f}°"))

    dz_c, fs_c, w_c = thresholds["claw"]
    claw_ratio = _ramp_ratio(abs(claw_delta_deg), dz_c, fs_c)
    components.append((claw_ratio * w_c, "Finger Hover Tension"))

    dz_t, fs_t, w_t = thresholds["thumb"]
    thumb_ratio = _ramp_ratio(abs(thumb_delta_deg), dz_t, fs_t)
    components.append((thumb_ratio * w_t, "Thumb Reach Strain"))

    intrinsic_score = min(100.0, 100.0 * max(claw_ratio * w_c, thumb_ratio * w_t))

    scores = [val for val, _ in components]
    peak_val, peak_label = max(components, key=lambda item: item[0])
    # Noisy-OR aggregation: a single bad axis stays proportional and multiple simultaneous
    # strained axes compound naturally without being diluted by unrelated neutral axes.
    non_strain_prob = 1.0
    for val in scores:
        non_strain_prob *= (1.0 - min(1.0, max(0.0, val)))
    composite_score = min(100.0, 100.0 * (1.0 - non_strain_prob))

    if composite_score >= HIGH_SCORE_THRESHOLD:
        state = STATE_HIGH
    elif composite_score >= MILD_SCORE_THRESHOLD:
        state = STATE_MILD
    else:
        state = STATE_NEUTRAL

    dominant_issue = peak_label if peak_val > 0.05 else "Neutral"
    return intrinsic_score, composite_score, state, dominant_issue


class HandPostureAnalyzer:
    """Stateful per-hand evaluator combining baseline math, time-aware EMA, and strain scoring."""

    def __init__(self, tau_sec: float = 0.45, reset_gap_sec: float = 2.0) -> None:
        self.tau_sec = float(tau_sec)
        self.reset_gap_sec = float(reset_gap_sec)
        self._baselines: dict[str, HandBaseline] = {}
        self._filters: dict[str, TimeAwareEMA] = {}

    def set_baseline(self, baseline: HandBaseline) -> None:
        side = baseline.hand_side
        self._baselines[side] = baseline
        self._filters[side] = TimeAwareEMA(self.tau_sec, self.reset_gap_sec)

    def get_baseline(self, hand_side: str) -> HandBaseline | None:
        return self._baselines.get(normalize_handedness(hand_side))

    def has_any_baseline(self) -> bool:
        return bool(self._baselines)

    def clear_filters(self) -> None:
        for ema in self._filters.values():
            ema.reset()

    def analyze(
        self,
        landmarks: Sequence[object],
        handedness: str,
        timestamp_sec: float,
    ) -> StrainMetrics | None:
        """Analyze one detected hand against its calibrated baseline.

        Returns None if the hand has no baseline yet or the geometry is degenerate.
        """
        side = normalize_handedness(handedness)
        baseline = self._baselines.get(side)
        if baseline is None:
            return None

        points = landmarks_to_array(landmarks)
        current_basis = compute_palm_basis(points, side)
        if current_basis is None:
            return None

        pitch_raw, yaw_raw, roll_raw = decompose_relative_angles(
            baseline.basis, current_basis, side
        )
        intrinsic = compute_intrinsic_metrics(points)
        raw_values = {
            "pitch_deg": pitch_raw,
            "yaw_deg": yaw_raw,
            "roll_deg": roll_raw,
            "claw_delta_deg": intrinsic["claw_deg"] - baseline.intrinsic.get("claw_deg", 0.0),
            "thumb_delta_deg": intrinsic["thumb_deg"] - baseline.intrinsic.get("thumb_deg", 0.0),
            "splay_delta_deg": intrinsic["splay_deg"] - baseline.intrinsic.get("splay_deg", 0.0),
        }

        ema = self._filters.setdefault(side, TimeAwareEMA(self.tau_sec, self.reset_gap_sec))
        smoothed = ema.update(raw_values, timestamp_sec)

        intrinsic_score, composite_score, state, dominant_issue = compute_strain_score(
            pitch_deg=smoothed["pitch_deg"],
            yaw_deg=smoothed["yaw_deg"],
            roll_deg=smoothed["roll_deg"],
            claw_delta_deg=smoothed["claw_delta_deg"],
            thumb_delta_deg=smoothed["thumb_delta_deg"],
        )

        return StrainMetrics(
            hand_side=side,
            pitch_deg=smoothed["pitch_deg"],
            yaw_deg=smoothed["yaw_deg"],
            roll_deg=smoothed["roll_deg"],
            claw_delta_deg=smoothed["claw_delta_deg"],
            thumb_delta_deg=smoothed["thumb_delta_deg"],
            splay_delta_deg=smoothed["splay_delta_deg"],
            intrinsic_score=intrinsic_score,
            composite_score=composite_score,
            state=state,
            dominant_issue=dominant_issue,
        )
