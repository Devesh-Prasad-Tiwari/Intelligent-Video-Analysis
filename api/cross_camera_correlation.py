"""
api/cross_camera_correlation.py
===============================
Multi-Camera Spatial Correlation & Cross-Camera Activity Tracking Engine (Stage 12.3.4).

Quantifies temporal proximity, motion energy similarity, duration consistency,
and topological relationship connectivity between surveillance cameras to identify
correlated motion patterns across monitored sectors.

Scientific & Operational Mandate:
Temporal and spatial correlation between camera activities does NOT establish
identity matching, person re-identification, or vehicle continuity.
The system identifies correlated sensor activations, NOT physical object tracking.
"""

import collections
import dataclasses
import datetime
import enum
import json
import logging
import sqlite3
import threading
import time
import uuid
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from api.camera_topology import CameraTopologyManager, CameraRelationship

log = logging.getLogger("sih26187.cross_camera_correlation")


class SequenceStatus(str, enum.Enum):
    """Lifecycle status of a multi-camera activity sequence."""
    POSSIBLE_SEQUENCE = "POSSIBLE_SEQUENCE"     # Correlated motion across 2+ cameras within travel window
    INCOMPLETE_SEQUENCE = "INCOMPLETE_SEQUENCE" # Single or partial hop waiting for expected successor
    COMPLETED_SEQUENCE = "COMPLETED_SEQUENCE"   # Multi-hop traversal completed along configured topology
    EXPIRED_SEQUENCE = "EXPIRED_SEQUENCE"       # Travel window expired without successor activation


@dataclasses.dataclass
class CorrelationScoreBreakdown:
    """Detailed components of the cross-camera correlation score."""
    temporal_proximity_score: float   # 0-100: alignment with expected travel time
    energy_similarity_score: float    # 0-100: relative motion energy similarity
    duration_consistency_score: float # 0-100: relative continuous duration consistency
    anomaly_synergy_score: float      # 0-100: concurrent anomaly deviation alignment
    topology_confidence: float        # 0.1-1.0: operator relationship confidence
    overall_score: float              # 0-100: composite weighted correlation score

    @property
    def composite_score(self) -> float:
        return self.overall_score

    @property
    def temporal_proximity(self) -> float:
        return self.temporal_proximity_score

    @property
    def energy_similarity(self) -> float:
        return self.energy_similarity_score

    @property
    def duration_consistency(self) -> float:
        return self.duration_consistency_score

    @property
    def anomaly_synergy(self) -> float:
        return self.anomaly_synergy_score

    def to_dict(self) -> Dict[str, Any]:
        return {
            "temporal_proximity_score": round(self.temporal_proximity_score, 1),
            "energy_similarity_score": round(self.energy_similarity_score, 1),
            "duration_consistency_score": round(self.duration_consistency_score, 1),
            "anomaly_synergy_score": round(self.anomaly_synergy_score, 1),
            "topology_confidence": round(self.topology_confidence, 2),
            "overall_score": round(self.overall_score, 1),
            "composite_score": round(self.overall_score, 1),
            "temporal_proximity": round(self.temporal_proximity_score, 1),
            "energy_similarity": round(self.energy_similarity_score, 1),
            "duration_consistency": round(self.duration_consistency_score, 1),
            "anomaly_synergy": round(self.anomaly_synergy_score, 1),
        }


@dataclasses.dataclass
class CorrelationEvent:
    """Represents a validated multi-camera correlation or activity sequence event."""
    event_id: str
    participating_cameras: List[str]
    camera_sequence: List[str]
    start_time: str
    last_observed_time: str
    start_epoch: float
    last_observed_epoch: float
    duration_seconds: float
    correlation_score: float
    sequence_status: str
    supporting_motion_stats: Dict[str, Any]
    score_breakdown: Dict[str, Any]
    relationship_id: Optional[str] = None
    direction_description: Optional[str] = None
    source_roi_id: Optional[str] = None
    source_roi_name: Optional[str] = None
    source_region_type: Optional[str] = None
    target_roi_id: Optional[str] = None
    target_roi_name: Optional[str] = None
    target_region_type: Optional[str] = None
    is_acknowledged: bool = False
    acknowledged_at: Optional[str] = None
    notes: Optional[str] = None
    created_at: str = dataclasses.field(default_factory=lambda: datetime.datetime.now().isoformat())
    updated_at: str = dataclasses.field(default_factory=lambda: datetime.datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "participating_cameras": list(self.participating_cameras),
            "camera_sequence": list(self.camera_sequence),
            "sequence_display": " ➔ ".join(self.camera_sequence),
            "start_time": self.start_time,
            "last_observed_time": self.last_observed_time,
            "duration_seconds": round(float(self.duration_seconds), 1),
            "correlation_score": round(float(self.correlation_score), 1),
            "sequence_status": self.sequence_status,
            "supporting_motion_stats": self.supporting_motion_stats,
            "score_breakdown": self.score_breakdown,
            "relationship_id": self.relationship_id,
            "direction_description": self.direction_description or "Sector Handover",
            "source_roi_id": self.source_roi_id,
            "source_roi_name": self.source_roi_name,
            "source_region_type": self.source_region_type,
            "target_roi_id": self.target_roi_id,
            "target_roi_name": self.target_roi_name,
            "target_region_type": self.target_region_type,
            "is_acknowledged": bool(self.is_acknowledged),
            "acknowledged_at": self.acknowledged_at,
            "notes": self.notes,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "disclaimer": "Statistical correlation indicates temporal & spatial proximity. Does not establish object identity.",
        }


class CorrelationEventManager:
    """
    Thread-safe correlation event manager with in-memory caching and SQLite persistence.
    """

    def __init__(self, db_path: str = "data/reviews.db", max_events: int = 200):
        self.db_path = db_path
        self.max_events = max_events
        self._events: Dict[str, CorrelationEvent] = {}
        self._event_history: Deque[CorrelationEvent] = collections.deque(maxlen=self.max_events)
        self._lock = threading.Lock()
        self._init_db()
        self._load_from_db()

    def _init_db(self) -> None:
        """Create correlation_events table if not present."""
        try:
            with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS correlation_events (
                        event_id TEXT PRIMARY KEY,
                        participating_cameras TEXT NOT NULL,
                        camera_sequence TEXT NOT NULL,
                        start_time TEXT NOT NULL,
                        last_observed_time TEXT NOT NULL,
                        start_epoch REAL NOT NULL,
                        last_observed_epoch REAL NOT NULL,
                        duration_seconds REAL NOT NULL,
                        correlation_score REAL NOT NULL,
                        sequence_status TEXT NOT NULL,
                        supporting_motion_stats TEXT NOT NULL,
                        score_breakdown TEXT NOT NULL,
                        relationship_id TEXT,
                        direction_description TEXT,
                        is_acknowledged INTEGER NOT NULL DEFAULT 0,
                        acknowledged_at TEXT,
                        notes TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_corr_status ON correlation_events(sequence_status)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_corr_score ON correlation_events(correlation_score)")
                conn.commit()
        except Exception as e:
            log.warning("Could not initialize correlation_events table: %s", e)

    def _load_from_db(self) -> None:
        """Load recent events from database on startup."""
        try:
            with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT * FROM correlation_events
                    ORDER BY start_epoch DESC LIMIT ?
                """, (self.max_events,))
                rows = cursor.fetchall()
                with self._lock:
                    for r in reversed(rows):
                        evt = CorrelationEvent(
                            event_id=r["event_id"],
                            participating_cameras=json.loads(r["participating_cameras"]),
                            camera_sequence=json.loads(r["camera_sequence"]),
                            start_time=r["start_time"],
                            last_observed_time=r["last_observed_time"],
                            start_epoch=float(r["start_epoch"]),
                            last_observed_epoch=float(r["last_observed_epoch"]),
                            duration_seconds=float(r["duration_seconds"]),
                            correlation_score=float(r["correlation_score"]),
                            sequence_status=r["sequence_status"],
                            supporting_motion_stats=json.loads(r["supporting_motion_stats"]),
                            score_breakdown=json.loads(r["score_breakdown"]),
                            relationship_id=r["relationship_id"],
                            direction_description=r["direction_description"],
                            is_acknowledged=bool(r["is_acknowledged"]),
                            acknowledged_at=r["acknowledged_at"],
                            notes=r["notes"],
                            created_at=r["created_at"],
                            updated_at=r["updated_at"],
                        )
                        self._events[evt.event_id] = evt
                        self._event_history.append(evt)
        except Exception as e:
            log.warning("Could not load correlation events from DB: %s", e)

    def _persist_event_async(self, evt: CorrelationEvent) -> None:
        """Asynchronously persist or update event in SQLite."""
        def _writer():
            try:
                with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                    conn.execute("""
                        INSERT OR REPLACE INTO correlation_events (
                            event_id, participating_cameras, camera_sequence,
                            start_time, last_observed_time, start_epoch, last_observed_epoch,
                            duration_seconds, correlation_score, sequence_status,
                            supporting_motion_stats, score_breakdown, relationship_id,
                            direction_description, is_acknowledged, acknowledged_at,
                            notes, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        evt.event_id,
                        json.dumps(evt.participating_cameras),
                        json.dumps(evt.camera_sequence),
                        evt.start_time,
                        evt.last_observed_time,
                        evt.start_epoch,
                        evt.last_observed_epoch,
                        evt.duration_seconds,
                        evt.correlation_score,
                        evt.sequence_status,
                        json.dumps(evt.supporting_motion_stats),
                        json.dumps(evt.score_breakdown),
                        evt.relationship_id,
                        evt.direction_description,
                        1 if evt.is_acknowledged else 0,
                        evt.acknowledged_at,
                        evt.notes,
                        evt.created_at,
                        evt.updated_at,
                    ))
                    conn.commit()
            except Exception as e:
                log.warning("Async persistence failed for correlation_events: %s", e)
        threading.Thread(target=_writer, daemon=True).start()

    def record_or_update_event(self, event: CorrelationEvent) -> Dict[str, Any]:
        """Record a new event or update an active sequence event."""
        with self._lock:
            event.updated_at = datetime.datetime.now().isoformat()
            self._events[event.event_id] = event
            if event not in self._event_history:
                self._event_history.append(event)
            res = event.to_dict()

        self._persist_event_async(event)
        return res

    def get_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve single correlation event by ID."""
        with self._lock:
            evt = self._events.get(event_id)
        return evt.to_dict() if evt else None

    def list_events(
        self,
        status: Optional[str] = None,
        min_score: Optional[float] = None,
        limit: int = 50,
        is_acknowledged: Optional[bool] = None,
        camera_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Query correlation events with optional filters."""
        with self._lock:
            evts = list(self._event_history)

        # Apply filters
        if status:
            evts = [e for e in evts if e.sequence_status == status]
        if min_score is not None:
            evts = [e for e in evts if e.correlation_score >= min_score]
        if is_acknowledged is not None:
            evts = [e for e in evts if e.is_acknowledged == is_acknowledged]
        if camera_id:
            evts = [e for e in evts if camera_id in e.participating_cameras]

        # Sort newest first
        evts.sort(key=lambda e: e.start_epoch, reverse=True)
        return [e.to_dict() for e in evts[:limit]]

    def acknowledge_event(self, event_id: str, notes: Optional[str] = None) -> bool:
        """Acknowledge a correlation event."""
        with self._lock:
            evt = self._events.get(event_id)
            if not evt:
                return False
            evt.is_acknowledged = True
            evt.acknowledged_at = datetime.datetime.now().isoformat()
            if notes:
                evt.notes = notes
            evt.updated_at = datetime.datetime.now().isoformat()

        self._persist_event_async(evt)
        return True

    def get_summary(self) -> Dict[str, Any]:
        """Get aggregated system-wide correlation telemetry."""
        with self._lock:
            evts = list(self._event_history)

        active_seqs = [e for e in evts if e.sequence_status in (SequenceStatus.POSSIBLE_SEQUENCE.value, SequenceStatus.INCOMPLETE_SEQUENCE.value)]
        completed_seqs = [e for e in evts if e.sequence_status == SequenceStatus.COMPLETED_SEQUENCE.value]
        expired_seqs = [e for e in evts if e.sequence_status == SequenceStatus.EXPIRED_SEQUENCE.value]
        high_corr = [e for e in evts if e.correlation_score >= 75.0]
        unack = [e for e in evts if not e.is_acknowledged]

        # Top correlation pair
        top_evt = max(evts, key=lambda e: e.correlation_score) if evts else None
        top_pair_str = " ➔ ".join(top_evt.camera_sequence) if top_evt else "None"
        top_score = top_evt.correlation_score if top_evt else 0.0

        return {
            "timestamp": datetime.datetime.now().isoformat(),
            "active_correlated_sequences": len(active_seqs),
            "active_sequences": len(active_seqs),
            "completed_sequences": len(completed_seqs),
            "expired_sequences": len(expired_seqs),
            "high_correlation_count": len(high_corr),
            "unacknowledged_count": len(unack),
            "total_events_recorded": len(evts),
            "total_events": len(evts),
            "top_correlation_pair": top_pair_str,
            "top_correlated_pairs": [top_pair_str] if top_evt else [],
            "top_correlation_score": round(top_score, 1),
        }

    def get_roi_correlation_summary(self) -> Dict[str, Any]:
        """Aggregate summary of multi-camera correlations with spatial ROI localization."""
        with self._lock:
            evts = list(self._event_history)
            active_seqs = [e for e in evts if e.sequence_status in (SequenceStatus.POSSIBLE_SEQUENCE.value, SequenceStatus.INCOMPLETE_SEQUENCE.value)]
            completed = [e for e in evts if e.sequence_status == SequenceStatus.COMPLETED_SEQUENCE.value]
            with_rois = [e for e in evts if e.source_roi_id or e.target_roi_id or (e.supporting_motion_stats and "rois" in e.supporting_motion_stats)]

            return {
                "timestamp": datetime.datetime.now().isoformat(),
                "total_correlation_events": len(evts),
                "roi_localized_events": len(with_rois),
                "active_roi_sequences": len(active_seqs),
                "completed_roi_sequences": len(completed),
                "disclaimer": "Spatial ROI correlation links activity windows across calibrated topologies without asserting identity.",
            }

    def list_roi_correlation_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        """List recent correlation events with spatial ROI annotations."""
        with self._lock:
            evts = list(self._event_history)
            with_rois = [e for e in evts if e.source_roi_id or e.target_roi_id or (e.supporting_motion_stats and "rois" in e.supporting_motion_stats)]
            pool = with_rois if with_rois else evts
            return [e.to_dict() for e in reversed(pool[-limit:])]

    def clear_all(self) -> None:
        """Clear all active and history events in memory and SQLite."""
        with self._lock:
            self._events.clear()
            self._event_history.clear()
        try:
            with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                conn.execute("DELETE FROM correlation_events")
                conn.commit()
        except Exception:
            pass


class CrossCameraCorrelationEngine:
    """
    Core engine for multi-camera temporal and spatial activity correlation.
    Analyzes pairwise camera telemetry, calculates bounded correlation scores,
    detects multi-hop movement sequences, and handles sequence expiration.
    """

    def __init__(
        self,
        topology_manager: CameraTopologyManager,
        event_manager: Optional[CorrelationEventManager] = None,
        matching_window_seconds: float = 30.0,
    ):
        self.topology_manager = topology_manager
        self.event_manager = event_manager or CorrelationEventManager()
        self.matching_window_seconds = matching_window_seconds

        # In-progress sequence candidate threads: candidate_id -> candidate_data
        self._active_candidates: Dict[str, Dict[str, Any]] = {}
        # Recent camera onset timestamps & stats: camera_id -> dict
        self._camera_activity_state: Dict[str, Dict[str, Any]] = {}
        # Deduplication cache: sequence_key -> timestamp
        self._seen_sequences: Dict[Tuple[str, ...], float] = {}
        self._lock = threading.Lock()

    def update_camera_activity(
        self,
        camera_id: str,
        motion_energy: float,
        intensity: str,
        trend: str,
        duration: float,
        robust_z: float,
        anomaly_level: str,
        temporal_state: str,
        epoch: Optional[float] = None,
        timestamp: Optional[str] = None,
        rois: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Record real-time motion activity telemetry for a camera."""
        now_epoch = float(epoch or time.time())
        now_iso = timestamp or datetime.datetime.now().isoformat()

        with self._lock:
            prev = self._camera_activity_state.get(camera_id, {})
            was_active = prev.get("is_active", False)
            is_active = (motion_energy >= 3.0 or abs(robust_z) >= 1.8 or temporal_state in ("TRANSIENT_DEVIATION", "SUSTAINED_DEVIATION"))

            # Track onset time if transitioning from inactive to active
            onset_epoch = prev.get("onset_epoch", now_epoch) if was_active and is_active else now_epoch

            # Track peak energy in current burst
            peak_energy = max(motion_energy, prev.get("peak_energy", motion_energy) if was_active else motion_energy)

            primary_roi = None
            if rois:
                valid = [r for r in rois if r.get("region_type") != "EXCLUDED" and r.get("motion_energy", 0.0) > 0.0]
                if valid:
                    primary_roi = max(valid, key=lambda r: r.get("motion_energy", 0.0))

            self._camera_activity_state[camera_id] = {
                "camera_id": camera_id,
                "motion_energy": motion_energy,
                "intensity": intensity,
                "trend": trend,
                "duration": duration,
                "robust_z": robust_z,
                "anomaly_level": anomaly_level,
                "temporal_state": temporal_state,
                "is_active": is_active,
                "last_epoch": now_epoch,
                "last_timestamp": now_iso,
                "onset_epoch": onset_epoch,
                "peak_energy": peak_energy,
                "primary_roi_id": primary_roi.get("roi_id") if primary_roi else None,
                "primary_roi_name": primary_roi.get("name") if primary_roi else None,
                "primary_region_type": primary_roi.get("region_type") if primary_roi else None,
                "rois": rois or [],
            }

    def compute_pairwise_correlation(
        self,
        source_id: str,
        target_id: str,
        source_state: Dict[str, Any],
        target_state: Dict[str, Any],
        edge: Optional[CameraRelationship] = None,
    ) -> CorrelationScoreBreakdown:
        """
        Calculate mathematical correlation score (0-100) between two cameras.
        """
        # 1. Travel time expectations
        if edge and edge.is_enabled:
            min_t = edge.min_travel_time_sec
            max_t = edge.max_travel_time_sec
            rel_conf = edge.confidence
        else:
            # Default fallback for unlinked cameras
            min_t = 2.0
            max_t = 30.0
            rel_conf = 0.35  # Unlinked penalty weight

        # 2. Temporal Proximity Score (0 - 100)
        # Delta t is the elapsed time between source onset and target onset
        t_src = source_state.get("onset_epoch", source_state.get("last_epoch", 0.0))
        t_tgt = target_state.get("onset_epoch", target_state.get("last_epoch", 0.0))
        delta_t = t_tgt - t_src

        w = self.matching_window_seconds

        if min_t <= delta_t <= max_t:
            s_temporal = 100.0
        elif delta_t < min_t and delta_t >= 0.0:
            # Reached faster than expected min travel time
            s_temporal = 100.0 * max(0.0, 1.0 - ((min_t - delta_t) / max(min_t, 1.0)))
        elif max_t < delta_t <= (max_t + w):
            # Graceful linear decay over window W
            s_temporal = 100.0 * max(0.0, 1.0 - ((delta_t - max_t) / w))
        else:
            s_temporal = 0.0

        # 3. Motion Energy Similarity Score (0 - 100)
        e_src = float(source_state.get("motion_energy", 0.0))
        e_tgt = float(target_state.get("motion_energy", 0.0))
        denom_e = max(e_src, e_tgt, 10.0)
        diff_e = abs(e_src - e_tgt)
        s_energy = 100.0 * (1.0 - min(1.0, diff_e / denom_e))

        # 4. Activity Duration Consistency Score (0 - 100)
        d_src = float(source_state.get("duration", 0.0))
        d_tgt = float(target_state.get("duration", 0.0))
        denom_d = max(d_src, d_tgt, 2.0)
        diff_d = abs(d_src - d_tgt)
        s_duration = 100.0 * (1.0 - min(1.0, diff_d / denom_d))

        # 5. Anomaly Synergy Score (0 - 100)
        z_src = abs(float(source_state.get("robust_z", 0.0)))
        z_tgt = abs(float(target_state.get("robust_z", 0.0)))
        if z_src >= 2.0 and z_tgt >= 2.0:
            s_anomaly = 100.0 * min(1.0, min(z_src, z_tgt) / 3.0)
        elif z_src >= 2.0 or z_tgt >= 2.0:
            s_anomaly = 55.0
        else:
            s_anomaly = 35.0

        # 6. Composite Weighted Overall Score
        # Formula: C_rel * (0.40 * S_temp + 0.25 * S_energy + 0.15 * S_dur + 0.20 * S_anom)
        raw_weighted = (
            (0.40 * s_temporal) +
            (0.25 * s_energy) +
            (0.15 * s_duration) +
            (0.20 * s_anomaly)
        )
        overall = max(0.0, min(100.0, rel_conf * raw_weighted))

        return CorrelationScoreBreakdown(
            temporal_proximity_score=s_temporal,
            energy_similarity_score=s_energy,
            duration_consistency_score=s_duration,
            anomaly_synergy_score=s_anomaly,
            topology_confidence=rel_conf,
            overall_score=overall,
        )

    def calculate_pairwise_correlation(
        self,
        source_id: str,
        target_id: str,
        source_state: Optional[Dict[str, Any]] = None,
        target_state: Optional[Dict[str, Any]] = None,
        edge: Optional[CameraRelationship] = None,
    ) -> Tuple[float, CorrelationScoreBreakdown]:
        """Convenience method returning (overall_score, breakdown)."""
        if not source_state or not target_state:
            bk = CorrelationScoreBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            return 0.0, bk
        actual_edge = edge or self.topology_manager.get_edge(source_id, target_id)
        bk = self.compute_pairwise_correlation(source_id, target_id, source_state, target_state, actual_edge)
        return bk.overall_score, bk


    def evaluate_correlations(self, now_epoch: Optional[float] = None) -> List[Dict[str, Any]]:
        """
        Scan active cameras and candidate sequences across configured topology.
        Generates or updates sequence events, advances hops, and expires stale sequences.
        Thread-safe.
        """
        curr_time = float(now_epoch or time.time())
        generated_events: List[Dict[str, Any]] = []

        with self._lock:
            # 1. Clean up old sequence deduplication records (> 5 minutes old)
            stale_keys = [k for k, t in self._seen_sequences.items() if (curr_time - t) > 300.0]
            for k in stale_keys:
                del self._seen_sequences[k]

            # 2. Check each candidate sequence for successor activity or expiration
            expired_ids = []
            for cand_id, cand in list(self._active_candidates.items()):
                last_cam = cand["sequence"][-1]
                last_epoch = cand["last_epoch"]
                outgoing_edges = self.topology_manager.get_outgoing_relationships(last_cam)

                # Determine max allowed window for any possible outgoing edge
                max_window = max([e.max_travel_time_sec for e in outgoing_edges], default=30.0) + self.matching_window_seconds

                if (curr_time - last_epoch) > max_window:
                    # Sequence has expired waiting for next camera
                    if cand["status"] in (SequenceStatus.INCOMPLETE_SEQUENCE.value, SequenceStatus.POSSIBLE_SEQUENCE.value):
                        cand["status"] = SequenceStatus.EXPIRED_SEQUENCE.value
                        cand["last_epoch"] = curr_time
                        cand["duration"] = curr_time - cand["start_epoch"]
                        evt = self._build_event_from_candidate(cand)
                        self.event_manager.record_or_update_event(evt)
                        generated_events.append(evt.to_dict())
                    expired_ids.append(cand_id)
                    continue

                # Check if any target of an outgoing edge is currently active
                for edge in outgoing_edges:
                    tgt = edge.target_camera_id
                    tgt_state = self._camera_activity_state.get(tgt)
                    if not tgt_state or not tgt_state.get("is_active", False):
                        continue

                    # Target camera is active! Check travel time
                    delta_t = tgt_state.get("onset_epoch", curr_time) - last_epoch
                    if edge.min_travel_time_sec <= delta_t <= (edge.max_travel_time_sec + self.matching_window_seconds):
                        # Valid transition observed!
                        if tgt not in cand["sequence"]:
                            cand["sequence"].append(tgt)
                            cand["last_epoch"] = curr_time
                            cand["last_timestamp"] = tgt_state.get("last_timestamp", datetime.datetime.now().isoformat())
                            cand["duration"] = curr_time - cand["start_epoch"]
                            cand["supporting_stats"][tgt] = {
                                "energy": tgt_state.get("motion_energy", 0.0),
                                "robust_z": tgt_state.get("robust_z", 0.0),
                                "anomaly_level": tgt_state.get("anomaly_level", "NORMAL"),
                                "duration": tgt_state.get("duration", 0.0),
                            }

                            src_state = self._camera_activity_state.get(last_cam, {})
                            breakdown = self.compute_pairwise_correlation(last_cam, tgt, src_state, tgt_state, edge)
                            cand["hop_scores"].append(breakdown.overall_score)
                            cand["score_breakdown"] = breakdown.to_dict()
                            cand["relationship_id"] = edge.relationship_id
                            cand["direction_description"] = edge.direction_description

                            # Average hop score across chain
                            cand["score"] = sum(cand["hop_scores"]) / len(cand["hop_scores"])

                            # Determine new sequence status
                            has_further_edges = len(self.topology_manager.get_outgoing_relationships(tgt)) > 0
                            if len(cand["sequence"]) >= 3 or not has_further_edges:
                                cand["status"] = SequenceStatus.COMPLETED_SEQUENCE.value
                            else:
                                cand["status"] = SequenceStatus.POSSIBLE_SEQUENCE.value

                            evt = self._build_event_from_candidate(cand)
                            self.event_manager.record_or_update_event(evt)
                            generated_events.append(evt.to_dict())

            for eid in expired_ids:
                if eid in self._active_candidates:
                    del self._active_candidates[eid]

            # 3. Check for newly starting candidate sequences
            for src_cam, src_state in self._camera_activity_state.items():
                if not src_state.get("is_active", False):
                    continue
                # Require significant energy or statistical deviation
                if src_state.get("motion_energy", 0.0) < 4.0 and abs(src_state.get("robust_z", 0.0)) < 1.8:
                    continue

                outgoing = self.topology_manager.get_outgoing_relationships(src_cam)
                if not outgoing:
                    continue

                # Check if this camera is already the start of an active candidate
                already_tracking = any(
                    src_cam in cand["sequence"] for cand in self._active_candidates.values()
                    if cand["status"] in (SequenceStatus.INCOMPLETE_SEQUENCE.value, SequenceStatus.POSSIBLE_SEQUENCE.value)
                )
                if already_tracking:
                    continue

                # Deduplicate: check if this camera started a sequence within the last 30s
                seq_key = (src_cam,)
                last_seen = self._seen_sequences.get(seq_key, 0.0)
                if (curr_time - last_seen) < 30.0:
                    continue
                self._seen_sequences[seq_key] = curr_time

                # Start new candidate sequence
                cand_id = f"CAND_{uuid.uuid4().hex[:8].upper()}"
                cand_data = {
                    "candidate_id": cand_id,
                    "event_id": f"CORR_EVT_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{cand_id[-4:]}",
                    "sequence": [src_cam],
                    "start_epoch": curr_time,
                    "last_epoch": curr_time,
                    "start_timestamp": src_state.get("last_timestamp", datetime.datetime.now().isoformat()),
                    "last_timestamp": src_state.get("last_timestamp", datetime.datetime.now().isoformat()),
                    "duration": 0.0,
                    "score": 60.0,  # Preliminary baseline score
                    "hop_scores": [60.0],
                    "status": SequenceStatus.INCOMPLETE_SEQUENCE.value,
                    "supporting_stats": {
                        src_cam: {
                            "energy": src_state.get("motion_energy", 0.0),
                            "robust_z": src_state.get("robust_z", 0.0),
                            "anomaly_level": src_state.get("anomaly_level", "NORMAL"),
                            "duration": src_state.get("duration", 0.0),
                        }
                    },
                    "score_breakdown": {
                        "temporal_proximity_score": 50.0,
                        "energy_similarity_score": 50.0,
                        "duration_consistency_score": 50.0,
                        "anomaly_synergy_score": 50.0,
                        "topology_confidence": 0.85,
                        "overall_score": 60.0,
                    },
                    "relationship_id": outgoing[0].relationship_id if outgoing else None,
                    "direction_description": outgoing[0].direction_description if outgoing else "Sector Initial Handover",
                }
                self._active_candidates[cand_id] = cand_data

                evt = self._build_event_from_candidate(cand_data)
                self.event_manager.record_or_update_event(evt)
                generated_events.append(evt.to_dict())

        return generated_events

    def _build_event_from_candidate(self, cand: Dict[str, Any]) -> CorrelationEvent:
        """Construct CorrelationEvent from candidate state dict."""
        seq = cand.get("sequence", [])
        src_cam = seq[0] if len(seq) > 0 else None
        tgt_cam = seq[-1] if len(seq) > 1 else None

        src_state = self._camera_activity_state.get(src_cam, {}) if src_cam else {}
        tgt_state = self._camera_activity_state.get(tgt_cam, {}) if tgt_cam else {}

        return CorrelationEvent(
            event_id=cand["event_id"],
            participating_cameras=list(cand["sequence"]),
            camera_sequence=list(cand["sequence"]),
            start_time=cand["start_timestamp"],
            last_observed_time=cand["last_timestamp"],
            start_epoch=cand["start_epoch"],
            last_observed_epoch=cand["last_epoch"],
            duration_seconds=cand["duration"],
            correlation_score=cand["score"],
            sequence_status=cand["status"],
            supporting_motion_stats=cand["supporting_stats"],
            score_breakdown=cand["score_breakdown"],
            relationship_id=cand.get("relationship_id"),
            direction_description=cand.get("direction_description"),
            source_roi_id=src_state.get("primary_roi_id"),
            source_roi_name=src_state.get("primary_roi_name"),
            source_region_type=src_state.get("primary_region_type"),
            target_roi_id=tgt_state.get("primary_roi_id"),
            target_roi_name=tgt_state.get("primary_roi_name"),
            target_region_type=tgt_state.get("primary_region_type"),
        )
