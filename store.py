"""Local SQLite persistence for ErgoPulse calibrations, sessions, snapshots, and alerts.

Privacy guarantee: only numeric posture angles, scores, timestamps, and metadata are
stored locally in ergopulse.db. Zero video frames or images are ever written to disk.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Mapping

from geometry import HandBaseline, StrainMetrics, normalize_handedness

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "ergopulse.db"
DEFAULT_RETENTION_DAYS = 30
DEFAULT_SNAPSHOT_INTERVAL_SEC = 2.0
DEFAULT_FLUSH_INTERVAL_SEC = 10.0
DEFAULT_MAX_BUFFER_SIZE = 20

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    calibrations_count INTEGER NOT NULL DEFAULT 0,
    alerts_count INTEGER NOT NULL DEFAULT 0,
    active_seconds REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS calibrations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    hand_side TEXT NOT NULL CHECK (hand_side IN ('Left', 'Right')),
    baseline_matrix_json TEXT NOT NULL,
    intrinsic_json TEXT NOT NULL,
    sample_count INTEGER NOT NULL DEFAULT 1,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_calibrations_active
    ON calibrations (hand_side, is_active, id);

CREATE TABLE IF NOT EXISTS strain_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER REFERENCES sessions(id) ON DELETE SET NULL,
    ts_utc TEXT NOT NULL,
    hand_side TEXT NOT NULL CHECK (hand_side IN ('Left', 'Right')),
    pitch_deg REAL NOT NULL,
    yaw_deg REAL NOT NULL,
    roll_deg REAL NOT NULL,
    intrinsic_score REAL NOT NULL,
    composite_score REAL NOT NULL,
    strain_state TEXT NOT NULL,
    fps_tier TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_snapshots_ts
    ON strain_snapshots (ts_utc);

CREATE INDEX IF NOT EXISTS idx_snapshots_session
    ON strain_snapshots (session_id);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER REFERENCES sessions(id) ON DELETE SET NULL,
    ts_utc TEXT NOT NULL,
    hand_side TEXT NOT NULL CHECK (hand_side IN ('Left', 'Right')),
    dominant_issue TEXT NOT NULL,
    peak_score REAL NOT NULL,
    sustained_seconds REAL NOT NULL,
    notified INTEGER NOT NULL DEFAULT 0 CHECK (notified IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_alerts_ts
    ON alerts (ts_utc);
"""


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class ErgoStore:
    """Thread-safe SQLite store with WAL mode, buffered snapshots, and retention pruning."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        retention_days: int = DEFAULT_RETENTION_DAYS,
        snapshot_interval_sec: float = DEFAULT_SNAPSHOT_INTERVAL_SEC,
        flush_interval_sec: float = DEFAULT_FLUSH_INTERVAL_SEC,
        max_buffer_size: int = DEFAULT_MAX_BUFFER_SIZE,
    ) -> None:
        self.db_path = Path(db_path)
        self.retention_days = max(1, int(retention_days))
        self.snapshot_interval_sec = max(0.0, float(snapshot_interval_sec))
        self.flush_interval_sec = max(0.1, float(flush_interval_sec))
        self.max_buffer_size = max(1, int(max_buffer_size))

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row

        self._session_id: int | None = None
        self._closed = False
        self._snapshot_buffer: list[tuple[object, ...]] = []
        self._last_snapshot_mono: dict[str, float] = {}
        self._last_flush_mono = time.monotonic()

        self._initialize()

    def _initialize(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(_SCHEMA_SQL)
            self._prune_old_snapshots_locked(self.retention_days)
            self._conn.commit()

    def __enter__(self) -> "ErgoStore":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @property
    def session_id(self) -> int | None:
        return self._session_id

    @property
    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    @property
    def pending_snapshot_count(self) -> int:
        with self._lock:
            return len(self._snapshot_buffer)

    def _prune_old_snapshots_locked(self, days: int) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(
            timespec="milliseconds"
        )
        cursor = self._conn.execute(
            "DELETE FROM strain_snapshots WHERE ts_utc < ?;",
            (cutoff,),
        )
        return int(cursor.rowcount)

    def prune_old_snapshots(self, days: int | None = None) -> int:
        """Delete strain snapshots older than the given retention window (days)."""
        retention = self.retention_days if days is None else max(1, int(days))
        with self._lock:
            deleted = self._prune_old_snapshots_locked(retention)
            self._conn.commit()
            return deleted

    def start_session(self, started_at: str | None = None) -> int:
        """Open a new tracking session row and mark it active on this store."""
        ts = started_at or utc_now_iso()
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO sessions (started_at) VALUES (?);",
                (ts,),
            )
            self._conn.commit()
            self._session_id = int(cursor.lastrowid)
            return self._session_id

    def end_session(
        self,
        active_seconds: float = 0.0,
        session_id: int | None = None,
        ended_at: str | None = None,
    ) -> None:
        """Flush buffered snapshots and close the active (or specified) session."""
        target_id = self._session_id if session_id is None else session_id
        if target_id is None:
            return
        ts = ended_at or utc_now_iso()
        with self._lock:
            self._flush_snapshots_locked()
            self._conn.execute(
                """
                UPDATE sessions
                SET ended_at = ?, active_seconds = ?
                WHERE id = ?;
                """,
                (ts, max(0.0, float(active_seconds)), target_id),
            )
            self._conn.commit()
            if target_id == self._session_id:
                self._session_id = None

    def save_calibration(
        self,
        baseline: HandBaseline,
        created_at: str | None = None,
    ) -> int:
        """Persist a new active neutral baseline, replacing any prior active one for that hand."""
        side = normalize_handedness(baseline.hand_side)
        ts = created_at or utc_now_iso()
        payload = baseline.to_dict()
        basis_json = json.dumps(payload["basis"])
        intrinsic_json = json.dumps(payload["intrinsic"])

        with self._lock:
            self._conn.execute(
                "UPDATE calibrations SET is_active = 0 WHERE hand_side = ? AND is_active = 1;",
                (side,),
            )
            cursor = self._conn.execute(
                """
                INSERT INTO calibrations (
                    created_at, hand_side, baseline_matrix_json,
                    intrinsic_json, sample_count, is_active
                )
                VALUES (?, ?, ?, ?, ?, 1);
                """,
                (ts, side, basis_json, intrinsic_json, int(baseline.sample_count)),
            )
            if self._session_id is not None:
                self._conn.execute(
                    """
                    UPDATE sessions
                    SET calibrations_count = calibrations_count + 1
                    WHERE id = ?;
                    """,
                    (self._session_id,),
                )
            self._conn.commit()
            return int(cursor.lastrowid)

    def load_active_calibrations(self) -> dict[str, HandBaseline]:
        """Load the latest active neutral baseline for each calibrated hand."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT hand_side, baseline_matrix_json, intrinsic_json, sample_count
                FROM calibrations
                WHERE is_active = 1
                ORDER BY id ASC;
                """
            ).fetchall()

        baselines: dict[str, HandBaseline] = {}
        for row in rows:
            data: Mapping[str, object] = {
                "hand_side": row["hand_side"],
                "basis": json.loads(row["baseline_matrix_json"]),
                "intrinsic": json.loads(row["intrinsic_json"]),
                "sample_count": row["sample_count"],
            }
            baseline = HandBaseline.from_dict(data)
            baselines[baseline.hand_side] = baseline
        return baselines

    def record_snapshot(
        self,
        metrics: StrainMetrics,
        fps_tier: str,
        ts_utc: str | None = None,
        mono_sec: float | None = None,
    ) -> bool:
        """Buffer a downsampled strain snapshot (max 1 per hand per snapshot_interval_sec).

        Returns True if the snapshot was accepted into the buffer, False if rate-limited.
        Automatically flushes when buffer size or flush_interval_sec is reached.
        """
        now_mono = time.monotonic() if mono_sec is None else float(mono_sec)
        side = normalize_handedness(metrics.hand_side)

        with self._lock:
            last_mono = self._last_snapshot_mono.get(side)
            if (
                last_mono is not None
                and now_mono >= last_mono
                and (now_mono - last_mono) < self.snapshot_interval_sec
            ):
                return False

            ts = ts_utc or utc_now_iso()
            self._snapshot_buffer.append(
                (
                    self._session_id,
                    ts,
                    side,
                    float(metrics.pitch_deg),
                    float(metrics.yaw_deg),
                    float(metrics.roll_deg),
                    float(metrics.intrinsic_score),
                    float(metrics.composite_score),
                    str(metrics.state),
                    str(fps_tier),
                )
            )
            self._last_snapshot_mono[side] = now_mono

            should_flush = (
                len(self._snapshot_buffer) >= self.max_buffer_size
                or (now_mono - self._last_flush_mono) >= self.flush_interval_sec
            )
            if should_flush:
                self._flush_snapshots_locked(now_mono)
            return True

    def _flush_snapshots_locked(self, now_mono: float | None = None) -> int:
        if not self._snapshot_buffer:
            return 0
        rows = self._snapshot_buffer
        self._conn.executemany(
            """
            INSERT INTO strain_snapshots (
                session_id, ts_utc, hand_side, pitch_deg, yaw_deg, roll_deg,
                intrinsic_score, composite_score, strain_state, fps_tier
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            rows,
        )
        self._conn.commit()
        flushed_count = len(rows)
        self._snapshot_buffer = []
        self._last_flush_mono = time.monotonic() if now_mono is None else float(now_mono)
        return flushed_count

    def flush_snapshots(self) -> int:
        """Immediately persist any buffered strain snapshots to SQLite."""
        with self._lock:
            return self._flush_snapshots_locked()

    def record_alert(
        self,
        hand_side: str,
        dominant_issue: str,
        peak_score: float,
        sustained_seconds: float,
        notified: bool,
        ts_utc: str | None = None,
    ) -> int:
        """Immediately record a triggered strain alert and update active session count."""
        side = normalize_handedness(hand_side)
        ts = ts_utc or utc_now_iso()
        with self._lock:
            if self._closed:
                return -1
            cursor = self._conn.execute(
                """
                INSERT INTO alerts (
                    session_id, ts_utc, hand_side, dominant_issue,
                    peak_score, sustained_seconds, notified
                )
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    self._session_id,
                    ts,
                    side,
                    str(dominant_issue),
                    float(peak_score),
                    float(sustained_seconds),
                    1 if notified else 0,
                ),
            )
            if self._session_id is not None:
                self._conn.execute(
                    """
                    UPDATE sessions
                    SET alerts_count = alerts_count + 1
                    WHERE id = ?;
                    """,
                    (self._session_id,),
                )
            self._conn.commit()
            return int(cursor.lastrowid)

    def get_session_summary(self, session_id: int) -> dict[str, object] | None:
        """Fetch summary metadata for one session."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT id, started_at, ended_at, calibrations_count, alerts_count, active_seconds
                FROM sessions
                WHERE id = ?;
                """,
                (int(session_id),),
            ).fetchone()
            return dict(row) if row is not None else None

    def close(self, active_seconds: float | None = None) -> None:
        """Flush pending writes, close any active session, and close the DB connection."""
        with self._lock:
            if self._closed:
                return
            self._flush_snapshots_locked()
            if self._session_id is not None:
                ts = utc_now_iso()
                secs = 0.0 if active_seconds is None else max(0.0, float(active_seconds))
                self._conn.execute(
                    """
                    UPDATE sessions
                    SET ended_at = ?, active_seconds = ?
                    WHERE id = ?;
                    """,
                    (ts, secs, self._session_id),
                )
                self._conn.commit()
                self._session_id = None
            self._conn.close()
            self._closed = True
