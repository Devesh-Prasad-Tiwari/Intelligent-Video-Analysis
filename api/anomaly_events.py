"""
api/anomaly_events.py
=====================
Anomaly Event Manager & Lifecycle Persistence (Stage 12.3.3).

Tracks, updates, acknowledges, and persists sustained motion anomaly events.
Ensures events are created only upon sustained deviation, preventing duplicate
records for continuous activity while maintaining bounded memory and SQLite persistence.

Strict Scientific & Operational Disclaimer:
Anomaly events denote statistical deviations from learned camera activity.
They NEVER imply confirmed intrusions, violence, criminal acts, or emergencies.
"""

import collections
import dataclasses
import datetime
import logging
import sqlite3
import threading
import time
import uuid
from typing import Any, Deque, Dict, List, Optional

log = logging.getLogger("sih26187.anomaly_events")


@dataclasses.dataclass
class AnomalyEvent:
    """Represents a validated, sustained motion anomaly event."""
    event_id: str
    camera_id: str
    camera_name: str
    start_timestamp: str
    last_observed_timestamp: str
    start_epoch: float
    last_observed_epoch: float
    current_anomaly_score: float
    max_anomaly_score: float
    baseline_median: float
    baseline_mad: float
    baseline_ema: float
    current_motion_energy: float
    anomaly_classification: str
    duration: float
    event_status: str  # ACTIVE, RECOVERED, ACKNOWLEDGED
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "camera_id": self.camera_id,
            "camera_name": self.camera_name,
            "start_timestamp": self.start_timestamp,
            "last_observed_timestamp": self.last_observed_timestamp,
            "current_anomaly_score": round(self.current_anomaly_score, 2),
            "max_anomaly_score": round(self.max_anomaly_score, 2),
            "baseline_median": round(self.baseline_median, 2),
            "baseline_mad": round(self.baseline_mad, 2),
            "baseline_ema": round(self.baseline_ema, 2),
            "current_motion_energy": round(self.current_motion_energy, 1),
            "anomaly_classification": self.anomaly_classification,
            "duration": round(self.duration, 1),
            "event_status": self.event_status,
            "explanation": self.explanation,
        }


class AnomalyEventManager:
    """
    Thread-safe anomaly event manager with bounded in-memory caching
    and non-blocking SQLite persistence.
    """

    def __init__(self, db_path: str = "data/reviews.db", max_events: int = 200):
        self.db_path = db_path
        self.max_events = max_events

        # Active event per camera ID: camera_id -> AnomalyEvent
        self._active_events: Dict[str, AnomalyEvent] = {}
        # Bounded chronological history of all events
        self._event_history: Deque[AnomalyEvent] = collections.deque(maxlen=self.max_events)
        self._lock = threading.Lock()

        self._init_db()
        # Hydrate bounded in-memory history from SQLite so recent events survive restarts
        for row_dict in reversed(self._load_recent_from_db(limit=self.max_events)):
            self._event_history.append(AnomalyEvent(
                event_id=row_dict["event_id"],
                camera_id=row_dict["camera_id"],
                camera_name=row_dict["camera_name"],
                start_timestamp=row_dict["start_timestamp"],
                last_observed_timestamp=row_dict["last_observed_timestamp"],
                start_epoch=row_dict["start_epoch"],
                last_observed_epoch=row_dict["last_observed_epoch"],
                current_anomaly_score=row_dict["current_anomaly_score"],
                max_anomaly_score=row_dict["max_anomaly_score"],
                baseline_median=row_dict["baseline_median"],
                baseline_mad=row_dict["baseline_mad"],
                baseline_ema=row_dict["baseline_ema"],
                current_motion_energy=row_dict["current_motion_energy"],
                anomaly_classification=row_dict["anomaly_classification"],
                duration=row_dict["duration"],
                event_status=row_dict["event_status"],
                explanation=row_dict["explanation"],
            ))

    def _init_db(self) -> None:
        """Create anomaly_events table if not present."""
        try:
            with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA busy_timeout = 5000")
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS anomaly_events (
                        event_id TEXT PRIMARY KEY,
                        camera_id TEXT NOT NULL,
                        camera_name TEXT NOT NULL,
                        start_timestamp TEXT NOT NULL,
                        last_observed_timestamp TEXT NOT NULL,
                        start_epoch REAL NOT NULL,
                        last_observed_epoch REAL NOT NULL,
                        current_anomaly_score REAL NOT NULL,
                        max_anomaly_score REAL NOT NULL,
                        baseline_median REAL NOT NULL,
                        baseline_mad REAL NOT NULL,
                        baseline_ema REAL NOT NULL,
                        current_motion_energy REAL NOT NULL,
                        anomaly_classification TEXT NOT NULL,
                        duration REAL NOT NULL,
                        event_status TEXT NOT NULL,
                        explanation TEXT NOT NULL
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_anomaly_cam ON anomaly_events(camera_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_anomaly_status ON anomaly_events(event_status)")
                conn.commit()
        except Exception as e:
            log.warning("Could not initialize anomaly_events table: %s", e)

    def process_assessment(
        self,
        camera_id: str,
        camera_name: str,
        assessment: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """
        Incorporate a new real-time anomaly assessment.
        Creates, updates, or transitions anomaly event state.
        Thread-safe.
        """
        temp_state = assessment.get("temporal_state", "NORMAL")
        anomaly_level = assessment.get("anomaly_level", "NORMAL")
        robust_z = float(assessment.get("robust_z_score", 0.0))
        motion_energy = float(assessment.get("current_motion_energy", 0.0))
        now_epoch = float(assessment.get("epoch", time.time()))
        now_iso = assessment.get("timestamp", datetime.datetime.now().isoformat())
        explanation = assessment.get("explanation", "")

        median = float(assessment.get("baseline_median", 0.0))
        mad = float(assessment.get("baseline_mad", 0.0))
        ema = float(assessment.get("baseline_average", 0.0))

        with self._lock:
            active_event = self._active_events.get(camera_id)

            # Case 1: Camera is in SUSTAINED_DEVIATION
            if temp_state == "SUSTAINED_DEVIATION":
                if active_event is None:
                    # Create new sustained event
                    event_id = f"ano_{camera_id}_{int(now_epoch)}_{uuid.uuid4().hex[:6]}"
                    event = AnomalyEvent(
                        event_id=event_id,
                        camera_id=camera_id,
                        camera_name=camera_name or camera_id,
                        start_timestamp=now_iso,
                        last_observed_timestamp=now_iso,
                        start_epoch=now_epoch,
                        last_observed_epoch=now_epoch,
                        current_anomaly_score=robust_z,
                        max_anomaly_score=robust_z,
                        baseline_median=median,
                        baseline_mad=mad,
                        baseline_ema=ema,
                        current_motion_energy=motion_energy,
                        anomaly_classification=anomaly_level,
                        duration=0.0,
                        event_status="ACTIVE",
                        explanation=explanation,
                    )
                    self._active_events[camera_id] = event
                    self._event_history.append(event)
                    self._save_event_async(event)
                    log.info("Created anomaly event '%s' for camera '%s' (%s, Z: %.2f)", event_id, camera_id, anomaly_level, robust_z)
                    return event.to_dict()
                else:
                    # Update existing sustained event
                    active_event.last_observed_epoch = now_epoch
                    active_event.last_observed_timestamp = now_iso
                    active_event.current_anomaly_score = robust_z
                    if abs(robust_z) > abs(active_event.max_anomaly_score):
                        active_event.max_anomaly_score = robust_z
                        active_event.anomaly_classification = anomaly_level
                    active_event.current_motion_energy = motion_energy
                    active_event.duration = max(0.0, now_epoch - active_event.start_epoch)
                    active_event.explanation = explanation
                    self._save_event_async(active_event)
                    return active_event.to_dict()

            # Case 2: Camera recovered or returned to normal
            elif temp_state in ("RECOVERED", "NORMAL"):
                if active_event is not None:
                    active_event.last_observed_epoch = now_epoch
                    active_event.last_observed_timestamp = now_iso
                    active_event.duration = max(0.0, now_epoch - active_event.start_epoch)
                    if active_event.event_status == "ACTIVE":
                        active_event.event_status = "RECOVERED"
                    active_event.explanation = explanation
                    self._save_event_async(active_event)
                    log.info("Anomaly event '%s' for camera '%s' marked RECOVERED (duration: %.1fs)", active_event.event_id, camera_id, active_event.duration)
                    # Remove from active camera map once recovered
                    self._active_events.pop(camera_id, None)
                    return active_event.to_dict()

        return None

    def acknowledge_event(self, event_id: str) -> bool:
        """Acknowledge an anomaly event."""
        with self._lock:
            # Check active events
            target_event: Optional[AnomalyEvent] = None
            for event in self._active_events.values():
                if event.event_id == event_id:
                    target_event = event
                    break

            if target_event is None:
                # Check history
                for event in self._event_history:
                    if event.event_id == event_id:
                        target_event = event
                        break

            if target_event is None:
                # Try finding from SQLite
                target_event = self._load_event_from_db(event_id)
                if target_event:
                    self._event_history.append(target_event)

            if target_event:
                target_event.event_status = "ACKNOWLEDGED"
                self._save_event_async(target_event)
                log.info("Anomaly event '%s' acknowledged.", event_id)
                return True

        return False

    def get_active_events(self) -> List[Dict[str, Any]]:
        """Return list of all currently active or recently recovered anomaly events."""
        with self._lock:
            events = [e.to_dict() for e in self._active_events.values()]
        return sorted(events, key=lambda x: x["start_timestamp"], reverse=True)

    def get_recent_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return chronological list of recent events."""
        with self._lock:
            events = [e.to_dict() for e in self._event_history]

        if not events:
            # Try loading from DB if in-memory history is fresh
            events = self._load_recent_from_db(limit=limit)

        return sorted(events, key=lambda x: x["start_timestamp"], reverse=True)[:limit]

    def reset_camera(self, camera_id: str) -> None:
        """Reset active event for a camera upon disconnection."""
        with self._lock:
            event = self._active_events.pop(camera_id, None)
            if event and event.event_status == "ACTIVE":
                event.event_status = "RECOVERED"
                self._save_event_async(event)

    def _save_event_async(self, event: AnomalyEvent) -> None:
        """Persist event to SQLite in a non-blocking background thread."""
        def _task():
            try:
                with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                    conn.execute("PRAGMA busy_timeout = 5000")
                    conn.execute("""
                        INSERT INTO anomaly_events (
                            event_id, camera_id, camera_name, start_timestamp, last_observed_timestamp,
                            start_epoch, last_observed_epoch, current_anomaly_score, max_anomaly_score,
                            baseline_median, baseline_mad, baseline_ema, current_motion_energy,
                            anomaly_classification, duration, event_status, explanation
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(event_id) DO UPDATE SET
                            last_observed_timestamp=excluded.last_observed_timestamp,
                            last_observed_epoch=excluded.last_observed_epoch,
                            current_anomaly_score=excluded.current_anomaly_score,
                            max_anomaly_score=excluded.max_anomaly_score,
                            current_motion_energy=excluded.current_motion_energy,
                            anomaly_classification=excluded.anomaly_classification,
                            duration=excluded.duration,
                            event_status=excluded.event_status,
                            explanation=excluded.explanation
                    """, (
                        event.event_id, event.camera_id, event.camera_name,
                        event.start_timestamp, event.last_observed_timestamp,
                        event.start_epoch, event.last_observed_epoch,
                        event.current_anomaly_score, event.max_anomaly_score,
                        event.baseline_median, event.baseline_mad, event.baseline_ema,
                        event.current_motion_energy, event.anomaly_classification,
                        event.duration, event.event_status, event.explanation
                    ))
                    conn.commit()
            except Exception as e:
                log.debug("SQLite event persist error: %s", e)

        threading.Thread(target=_task, name=f"EventPersist-{event.event_id}", daemon=True).start()

    def _load_event_from_db(self, event_id: str) -> Optional[AnomalyEvent]:
        """Fetch event from SQLite by event_id."""
        try:
            with sqlite3.connect(self.db_path, timeout=3.0) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute("SELECT * FROM anomaly_events WHERE event_id = ?", (event_id,)).fetchone()
                if row:
                    return AnomalyEvent(
                        event_id=row["event_id"],
                        camera_id=row["camera_id"],
                        camera_name=row["camera_name"],
                        start_timestamp=row["start_timestamp"],
                        last_observed_timestamp=row["last_observed_timestamp"],
                        start_epoch=row["start_epoch"],
                        last_observed_epoch=row["last_observed_epoch"],
                        current_anomaly_score=row["current_anomaly_score"],
                        max_anomaly_score=row["max_anomaly_score"],
                        baseline_median=row["baseline_median"],
                        baseline_mad=row["baseline_mad"],
                        baseline_ema=row["baseline_ema"],
                        current_motion_energy=row["current_motion_energy"],
                        anomaly_classification=row["anomaly_classification"],
                        duration=row["duration"],
                        event_status=row["event_status"],
                        explanation=row["explanation"],
                    )
        except Exception as e:
            log.debug("DB load error: %s", e)
        return None

    def _load_recent_from_db(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Fetch recent events from SQLite."""
        try:
            with sqlite3.connect(self.db_path, timeout=3.0) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute("SELECT * FROM anomaly_events ORDER BY start_epoch DESC LIMIT ?", (limit,)).fetchall()
                return [dict(r) for r in rows]
        except Exception:
            return []
