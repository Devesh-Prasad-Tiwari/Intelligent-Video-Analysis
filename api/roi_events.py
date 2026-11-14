"""
api/roi_events.py
=================
ROI-Aware Anomaly Event Lifecycle Management & SQLite Persistence (Stage 12.3.8).

Manages persistent localized spatial anomaly events across their operational lifecycle:
    ACTIVE -> RECOVERED -> ACKNOWLEDGED

Key Operational Principles:
1. Non-Blocking Persistence: Database writes are dispatched asynchronously to prevent
   stalling real-time video streaming or camera worker threads.
2. Event Deduplication: Ongoing sustained deviations continuously update an active event's
   peak metrics and duration rather than spawning redundant records per frame.
3. Safe Schema Migration: Automatically initializes or upgrades the `roi_anomaly_events`
   table in `data/reviews.db` without altering existing Stage 11-12.3.7 tables.
4. Historical Integrity: Acknowledging or recovering an event does NOT delete or overwrite
   historical evidence.

Strict Scientific Disclaimer:
Events document statistically sustained motion deviations within defined spatial regions.
They NEVER imply confirmed criminal activity, intrusion, or biometric identity.
"""

import collections
import concurrent.futures
import datetime
import enum
import logging
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

log = logging.getLogger("sih26187.roi_events")


class ROIEventStatus(str, enum.Enum):
    """Lifecycle statuses for ROI spatial anomaly events."""
    ACTIVE = "ACTIVE"                   # Deviation is currently ongoing
    RECOVERED = "RECOVERED"             # Activity has returned to baseline parameters
    ACKNOWLEDGED = "ACKNOWLEDGED"       # Surveillance operator has reviewed and noted the event


@dataclass
class ROIAnomalyEvent:
    event_id: str
    camera_id: str
    roi_id: str
    roi_name: str
    region_type: str
    roi_version: int
    start_epoch: float
    start_time: str
    end_epoch: Optional[float] = None
    end_time: Optional[str] = None
    duration_sec: float = 0.0
    peak_energy: float = 0.0
    raw_energy: float = 0.0
    operational_score: float = 0.0
    baseline_deviation: float = 0.0
    robust_z_score: float = 0.0
    anomaly_classification: str = "MODERATE_DEVIATION"
    status: str = ROIEventStatus.ACTIVE.value
    acknowledged_at: Optional[str] = None
    acknowledged_by: Optional[str] = None
    acknowledgement_note: Optional[str] = None
    explanation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ROIEventManager:
    """
    Coordinates lifecycle, deduplication, caching, and persistence of ROI anomaly events.
    Thread-safe and uses background SQLite executor.
    """

    def __init__(self, db_path: str = "data/reviews.db", max_cache: int = 300):
        self.db_path = db_path
        self.max_cache = max(50, int(max_cache))
        self._active_events: Dict[Tuple[str, str], ROIAnomalyEvent] = {}
        self._recent_events: Deque[ROIAnomalyEvent] = collections.deque(maxlen=self.max_cache)
        self._lock = threading.RLock()
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ROIEvtDB")
        self._init_db()
        self._load_from_db()

    def _init_db(self) -> None:
        """Create roi_anomaly_events table if it does not already exist."""
        if self.db_path == ":memory:":
            return
        try:
            with sqlite3.connect(self.db_path) as conn:
                cur = conn.cursor()
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS roi_anomaly_events (
                        event_id TEXT PRIMARY KEY,
                        camera_id TEXT NOT NULL,
                        roi_id TEXT NOT NULL,
                        roi_name TEXT NOT NULL,
                        region_type TEXT NOT NULL,
                        roi_version INTEGER NOT NULL,
                        start_epoch REAL NOT NULL,
                        start_time TEXT NOT NULL,
                        end_epoch REAL,
                        end_time TEXT,
                        duration_sec REAL NOT NULL,
                        peak_energy REAL NOT NULL,
                        raw_energy REAL NOT NULL,
                        operational_score REAL NOT NULL,
                        baseline_deviation REAL NOT NULL,
                        robust_z_score REAL NOT NULL,
                        anomaly_classification TEXT NOT NULL,
                        status TEXT NOT NULL,
                        acknowledged_at TEXT,
                        acknowledged_by TEXT,
                        acknowledgement_note TEXT,
                        explanation TEXT NOT NULL
                    )
                """)
                cur.execute("CREATE INDEX IF NOT EXISTS idx_roi_evt_cam ON roi_anomaly_events (camera_id)")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_roi_evt_roi ON roi_anomaly_events (roi_id)")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_roi_evt_status ON roi_anomaly_events (status)")
                conn.commit()
                log.info("Initialized roi_anomaly_events table in %s.", self.db_path)
        except Exception as e:
            log.error("Failed to initialize roi_anomaly_events table: %s", e)

    def _load_from_db(self) -> None:
        """Hydrate recent and active events from SQLite into in-memory caches."""
        if self.db_path == ":memory:":
            return
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()
                cur.execute("""
                    SELECT * FROM roi_anomaly_events
                    ORDER BY start_epoch DESC LIMIT ?
                """, (self.max_cache,))
                rows = cur.fetchall()
                for r in reversed(rows):
                    evt = ROIAnomalyEvent(
                        event_id=r["event_id"],
                        camera_id=r["camera_id"],
                        roi_id=r["roi_id"],
                        roi_name=r["roi_name"],
                        region_type=r["region_type"],
                        roi_version=r["roi_version"],
                        start_epoch=r["start_epoch"],
                        start_time=r["start_time"],
                        end_epoch=r["end_epoch"],
                        end_time=r["end_time"],
                        duration_sec=r["duration_sec"],
                        peak_energy=r["peak_energy"],
                        raw_energy=r["raw_energy"],
                        operational_score=r["operational_score"],
                        baseline_deviation=r["baseline_deviation"],
                        robust_z_score=r["robust_z_score"],
                        anomaly_classification=r["anomaly_classification"],
                        status=r["status"],
                        acknowledged_at=r["acknowledged_at"],
                        acknowledged_by=r["acknowledged_by"],
                        acknowledgement_note=r["acknowledgement_note"],
                        explanation=r["explanation"],
                    )
                    self._recent_events.append(evt)
                    if evt.status == ROIEventStatus.ACTIVE.value:
                        key = (evt.camera_id, evt.roi_id)
                        self._active_events[key] = evt
        except Exception as e:
            log.warning("Could not pre-load roi_anomaly_events: %s", e)

    def _persist_async(self, event: ROIAnomalyEvent) -> None:
        """Asynchronously upsert event record in SQLite database."""
        if self.db_path == ":memory:":
            return

        def _task():
            try:
                with sqlite3.connect(self.db_path) as conn:
                    cur = conn.cursor()
                    cur.execute("""
                        INSERT INTO roi_anomaly_events (
                            event_id, camera_id, roi_id, roi_name, region_type, roi_version,
                            start_epoch, start_time, end_epoch, end_time, duration_sec,
                            peak_energy, raw_energy, operational_score, baseline_deviation,
                            robust_z_score, anomaly_classification, status,
                            acknowledged_at, acknowledged_by, acknowledgement_note, explanation
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(event_id) DO UPDATE SET
                            end_epoch = excluded.end_epoch,
                            end_time = excluded.end_time,
                            duration_sec = excluded.duration_sec,
                            peak_energy = excluded.peak_energy,
                            raw_energy = excluded.raw_energy,
                            operational_score = excluded.operational_score,
                            baseline_deviation = excluded.baseline_deviation,
                            robust_z_score = excluded.robust_z_score,
                            anomaly_classification = excluded.anomaly_classification,
                            status = excluded.status,
                            acknowledged_at = excluded.acknowledged_at,
                            acknowledged_by = excluded.acknowledged_by,
                            acknowledgement_note = excluded.acknowledgement_note,
                            explanation = excluded.explanation
                    """, (
                        event.event_id, event.camera_id, event.roi_id, event.roi_name,
                        event.region_type, event.roi_version, event.start_epoch, event.start_time,
                        event.end_epoch, event.end_time, event.duration_sec, event.peak_energy,
                        event.raw_energy, event.operational_score, event.baseline_deviation,
                        event.robust_z_score, event.anomaly_classification, event.status,
                        event.acknowledged_at, event.acknowledged_by, event.acknowledgement_note,
                        event.explanation,
                    ))
                    conn.commit()
            except Exception as ex:
                log.error("Async persist failed for ROI event [%s]: %s", event.event_id, ex)

        self._executor.submit(_task)

    def process_assessment(self, assessment: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Process a real-time ROI assessment dictionary.
        Handles event creation, duration updating, recovery, and persistence.
        """
        cam_id = assessment.get("camera_id")
        roi_id = assessment.get("roi_id")
        if not cam_id or not roi_id:
            return None

        # Excluded zones do not trigger monitored events
        if assessment.get("region_type") == "EXCLUDED":
            return None

        key = (cam_id, roi_id)
        now_epoch = time.time()
        now_iso = assessment.get("timestamp") or datetime.datetime.now().isoformat()
        is_sustained = assessment.get("is_sustained_anomaly", False)
        temporal_state = assessment.get("temporal_state", "NORMAL")
        raw_energy = float(assessment.get("raw_energy", 0.0))
        operational_score = float(assessment.get("operational_score", 0.0))
        z_score = float(assessment.get("robust_z_score", 0.0))
        deviation = float(assessment.get("baseline_deviation", 0.0))
        classification = assessment.get("anomaly_level", "NORMAL")
        explanation = assessment.get("explanation", "")
        roi_name = assessment.get("roi_name", roi_id)
        region_type = assessment.get("region_type", "MONITORED")
        roi_version = int(assessment.get("roi_version", 1))

        with self._lock:
            # 1. Active Event in progress: update metrics
            if key in self._active_events:
                active_evt = self._active_events[key]

                if is_sustained:
                    # Update active event
                    active_evt.duration_sec = round(now_epoch - active_evt.start_epoch, 2)
                    active_evt.raw_energy = raw_energy
                    active_evt.operational_score = operational_score
                    active_evt.robust_z_score = z_score
                    active_evt.baseline_deviation = deviation
                    active_evt.anomaly_classification = classification
                    active_evt.explanation = explanation
                    if raw_energy > active_evt.peak_energy:
                        active_evt.peak_energy = round(raw_energy, 2)

                    self._persist_async(active_evt)
                    return active_evt.to_dict()

                elif temporal_state in ("RECOVERED", "NORMAL"):
                    # Transition active event to RECOVERED
                    active_evt.status = ROIEventStatus.RECOVERED.value
                    active_evt.end_epoch = now_epoch
                    active_evt.end_time = now_iso
                    active_evt.duration_sec = round(now_epoch - active_evt.start_epoch, 2)
                    active_evt.explanation = (
                        f"Deviation in '{roi_name}' concluded. Total duration {active_evt.duration_sec:.1f}s. "
                        "Baseline recovered."
                    )
                    self._persist_async(active_evt)
                    del self._active_events[key]
                    return active_evt.to_dict()

            # 2. No active event currently, but a sustained deviation is detected: create one!
            elif is_sustained:
                event_id = f"roievt_{cam_id}_{roi_id}_{int(now_epoch)}"
                new_evt = ROIAnomalyEvent(
                    event_id=event_id,
                    camera_id=cam_id,
                    roi_id=roi_id,
                    roi_name=roi_name,
                    region_type=region_type,
                    roi_version=roi_version,
                    start_epoch=now_epoch,
                    start_time=now_iso,
                    duration_sec=float(assessment.get("sustained_duration_sec", 0.0)),
                    peak_energy=round(raw_energy, 2),
                    raw_energy=round(raw_energy, 2),
                    operational_score=operational_score,
                    baseline_deviation=deviation,
                    robust_z_score=z_score,
                    anomaly_classification=classification,
                    status=ROIEventStatus.ACTIVE.value,
                    explanation=explanation,
                )
                self._active_events[key] = new_evt
                self._recent_events.append(new_evt)
                self._persist_async(new_evt)
                log.info("Created new active ROI anomaly event [%s] on %s:%s.", event_id, cam_id, roi_id)
                return new_evt.to_dict()

            return None

    def acknowledge_event(
        self,
        event_id: str,
        acknowledged_by: str = "operator",
        note: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Acknowledge an event, recording operator notes and timestamp."""
        now_iso = datetime.datetime.now().isoformat()
        with self._lock:
            # Check in memory
            target: Optional[ROIAnomalyEvent] = None
            for evt in self._recent_events:
                if evt.event_id == event_id:
                    target = evt
                    break

            if target is None:
                # Check active events
                for evt in self._active_events.values():
                    if evt.event_id == event_id:
                        target = evt
                        break

            if target is not None:
                target.status = ROIEventStatus.ACKNOWLEDGED.value
                target.acknowledged_at = now_iso
                target.acknowledged_by = acknowledged_by
                target.acknowledgement_note = note or "Acknowledged by surveillance operator"
                self._persist_async(target)
                return target.to_dict()

        # If not in cache, check database
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()
                cur.execute("SELECT * FROM roi_anomaly_events WHERE event_id = ?", (event_id,))
                row = cur.fetchone()
                if row:
                    cur.execute("""
                        UPDATE roi_anomaly_events SET
                            status = ?,
                            acknowledged_at = ?,
                            acknowledged_by = ?,
                            acknowledgement_note = ?
                        WHERE event_id = ?
                    """, (
                        ROIEventStatus.ACKNOWLEDGED.value,
                        now_iso,
                        acknowledged_by,
                        note or "Acknowledged by operator",
                        event_id,
                    ))
                    conn.commit()
                    return dict(row)
        except Exception as e:
            log.error("Failed to acknowledge ROI event [%s] in DB: %s", event_id, e)

        return None

    def get_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a specific ROI event by ID."""
        with self._lock:
            for evt in self._recent_events:
                if evt.event_id == event_id:
                    return evt.to_dict()
            for evt in self._active_events.values():
                if evt.event_id == event_id:
                    return evt.to_dict()

        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()
                cur.execute("SELECT * FROM roi_anomaly_events WHERE event_id = ?", (event_id,))
                row = cur.fetchone()
                return dict(row) if row else None
        except Exception as e:
            log.error("Could not fetch ROI event [%s]: %s", event_id, e)
            return None

    def list_events(
        self,
        status: Optional[str] = None,
        region_type: Optional[str] = None,
        camera_id: Optional[str] = None,
        roi_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """List recent events with optional status, region_type, and camera filters."""
        with self._lock:
            results = []
            for evt in reversed(self._recent_events):
                if status and evt.status != status:
                    continue
                if region_type and evt.region_type != region_type:
                    continue
                if camera_id and evt.camera_id != camera_id:
                    continue
                if roi_id and evt.roi_id != roi_id:
                    continue
                results.append(evt.to_dict())
                if len(results) >= limit:
                    break
            return results

    def get_active_events(self) -> List[Dict[str, Any]]:
        """Return all currently active ROI events."""
        with self._lock:
            return [evt.to_dict() for evt in self._active_events.values()]

    def get_summary(self) -> Dict[str, Any]:
        """Aggregate summary of ROI anomaly events."""
        with self._lock:
            active_count = len(self._active_events)
            all_recent = list(self._recent_events)
            recovered_count = sum(1 for e in all_recent if e.status == ROIEventStatus.RECOVERED.value)
            ack_count = sum(1 for e in all_recent if e.status == ROIEventStatus.ACKNOWLEDGED.value)
            high_priority_active = sum(1 for e in self._active_events.values() if e.region_type == "HIGH_PRIORITY")

            return {
                "active_events": active_count,
                "recovered_events": recovered_count,
                "acknowledged_events": ack_count,
                "total_recorded_events": len(all_recent),
                "high_priority_active": high_priority_active,
            }

    def clear_all(self) -> None:
        """Clear memory cache and database for testing."""
        with self._lock:
            self._active_events.clear()
            self._recent_events.clear()
            try:
                with sqlite3.connect(self.db_path) as conn:
                    conn.execute("DELETE FROM roi_anomaly_events")
                    conn.commit()
            except Exception as e:
                log.error("Could not clear roi_anomaly_events: %s", e)


# Default singleton instance
roi_event_manager = ROIEventManager()
