"""
api/camera_topology.py
======================
Camera Spatial Topology & Relationship Configuration Manager (Stage 12.3.4).

Manages operator-defined spatial relationships, directed transitions,
and expected travel time envelopes between surveillance camera feeds.
Does NOT assume a rigid linear 1..9 arrangement; supports arbitrary graph
topologies, branch paths, and sector connections.

Scientific Disclaimer:
Topological relationships represent spatial and sectoral connectivity models
defined by operators. They define transit time expectations for motion activity
correlation, NOT confirmed physical tracking or person re-identification.
"""

import dataclasses
import datetime
import enum
import logging
import sqlite3
import threading
import uuid
from typing import Any, Dict, List, Optional, Set, Tuple

log = logging.getLogger("sih26187.camera_topology")


class RelationshipType(str, enum.Enum):
    """Categorization of inter-camera spatial/sector relationships."""
    ADJACENT_SECTOR = "ADJACENT_SECTOR"           # Sequential sector boundary (direct line)
    PERIMETER_CONTINUATION = "PERIMETER_CONTINUATION" # Continuous fence or boundary line
    OVERLAPPING_FOV = "OVERLAPPING_FOV"           # Shared or intersecting field of view
    CHOKEPOINT_PATH = "CHOKEPOINT_PATH"           # Corridor, ravine, valley path, or road
    OUTPOST_INTERSECTION = "OUTPOST_INTERSECTION" # Multi-branch junction point


@dataclasses.dataclass
class CameraRelationship:
    """Represents a directed spatial relationship between two surveillance cameras."""
    relationship_id: str
    source_camera_id: str
    target_camera_id: str
    relationship_type: str
    min_travel_time_sec: float
    max_travel_time_sec: float
    direction_description: str
    confidence: float
    is_enabled: bool = True
    created_at: str = dataclasses.field(default_factory=lambda: datetime.datetime.now().isoformat())
    updated_at: str = dataclasses.field(default_factory=lambda: datetime.datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "relationship_id": self.relationship_id,
            "source_camera_id": self.source_camera_id,
            "target_camera_id": self.target_camera_id,
            "relationship_type": self.relationship_type,
            "min_travel_time_sec": round(float(self.min_travel_time_sec), 1),
            "max_travel_time_sec": round(float(self.max_travel_time_sec), 1),
            "direction_description": self.direction_description,
            "confidence": round(float(self.confidence), 2),
            "is_enabled": bool(self.is_enabled),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


# Default initial topology for simulated border surveillance demo
DEFAULT_TOPOLOGY: List[Dict[str, Any]] = [
    {
        "relationship_id": "REL_CAM_01_CAM_02",
        "source_camera_id": "CAM_01",
        "target_camera_id": "CAM_02",
        "relationship_type": RelationshipType.ADJACENT_SECTOR.value,
        "min_travel_time_sec": 3.0,
        "max_travel_time_sec": 40.0,
        "direction_description": "North Watchtower to Valley Checkpoint",
        "confidence": 0.90,
        "is_enabled": True,
    },
    {
        "relationship_id": "REL_CAM_02_CAM_03",
        "source_camera_id": "CAM_02",
        "target_camera_id": "CAM_03",
        "relationship_type": RelationshipType.PERIMETER_CONTINUATION.value,
        "min_travel_time_sec": 4.0,
        "max_travel_time_sec": 45.0,
        "direction_description": "Valley Checkpoint to Ridge Post",
        "confidence": 0.88,
        "is_enabled": True,
    },
    {
        "relationship_id": "REL_CAM_03_CAM_04",
        "source_camera_id": "CAM_03",
        "target_camera_id": "CAM_04",
        "relationship_type": RelationshipType.CHOKEPOINT_PATH.value,
        "min_travel_time_sec": 5.0,
        "max_travel_time_sec": 50.0,
        "direction_description": "Ridge Post to Eastern Ravine",
        "confidence": 0.85,
        "is_enabled": True,
    },
    {
        "relationship_id": "REL_CAM_04_CAM_05",
        "source_camera_id": "CAM_04",
        "target_camera_id": "CAM_05",
        "relationship_type": RelationshipType.ADJACENT_SECTOR.value,
        "min_travel_time_sec": 3.0,
        "max_travel_time_sec": 40.0,
        "direction_description": "Eastern Ravine to Perimeter Fence",
        "confidence": 0.82,
        "is_enabled": True,
    },
    {
        "relationship_id": "REL_CAM_05_CAM_06",
        "source_camera_id": "CAM_05",
        "target_camera_id": "CAM_06",
        "relationship_type": RelationshipType.PERIMETER_CONTINUATION.value,
        "min_travel_time_sec": 4.0,
        "max_travel_time_sec": 45.0,
        "direction_description": "Perimeter Fence to Gate 2 Outpost",
        "confidence": 0.92,
        "is_enabled": True,
    },
    {
        "relationship_id": "REL_CAM_06_CAM_07",
        "source_camera_id": "CAM_06",
        "target_camera_id": "CAM_07",
        "relationship_type": RelationshipType.OVERLAPPING_FOV.value,
        "min_travel_time_sec": 2.0,
        "max_travel_time_sec": 30.0,
        "direction_description": "Gate 2 Outpost to Tactical Depot",
        "confidence": 0.95,
        "is_enabled": True,
    },
    {
        "relationship_id": "REL_CAM_07_CAM_08",
        "source_camera_id": "CAM_07",
        "target_camera_id": "CAM_08",
        "relationship_type": RelationshipType.CHOKEPOINT_PATH.value,
        "min_travel_time_sec": 4.0,
        "max_travel_time_sec": 50.0,
        "direction_description": "Tactical Depot to South Bunker",
        "confidence": 0.87,
        "is_enabled": True,
    },
    {
        "relationship_id": "REL_CAM_08_CAM_09",
        "source_camera_id": "CAM_08",
        "target_camera_id": "CAM_09",
        "relationship_type": RelationshipType.ADJACENT_SECTOR.value,
        "min_travel_time_sec": 3.0,
        "max_travel_time_sec": 45.0,
        "direction_description": "South Bunker to Ridge Observation",
        "confidence": 0.89,
        "is_enabled": True,
    },
    # Secondary / Branch routes
    {
        "relationship_id": "REL_CAM_02_CAM_05",
        "source_camera_id": "CAM_02",
        "target_camera_id": "CAM_05",
        "relationship_type": RelationshipType.CHOKEPOINT_PATH.value,
        "min_travel_time_sec": 8.0,
        "max_travel_time_sec": 70.0,
        "direction_description": "Valley Bypass Corridor to Perimeter",
        "confidence": 0.78,
        "is_enabled": True,
    },
    {
        "relationship_id": "REL_CAM_04_CAM_07",
        "source_camera_id": "CAM_04",
        "target_camera_id": "CAM_07",
        "relationship_type": RelationshipType.OUTPOST_INTERSECTION.value,
        "min_travel_time_sec": 6.0,
        "max_travel_time_sec": 60.0,
        "direction_description": "Ravine Direct Cut to Tactical Depot",
        "confidence": 0.80,
        "is_enabled": True,
    },
]


class CameraTopologyManager:
    """
    Thread-safe manager for surveillance camera spatial relationships and graph topology.
    Maintains in-memory graph for ultra-fast lookup and persists state to SQLite.
    """

    def __init__(self, db_path: str = "data/reviews.db"):
        self.db_path = db_path
        self._relationships: Dict[str, CameraRelationship] = {}
        self._lock = threading.Lock()
        self._init_db()
        self._load_from_db()

    def _init_db(self) -> None:
        """Initialize camera_topology table in SQLite."""
        try:
            with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS camera_topology (
                        relationship_id TEXT PRIMARY KEY,
                        source_camera_id TEXT NOT NULL,
                        target_camera_id TEXT NOT NULL,
                        relationship_type TEXT NOT NULL,
                        min_travel_time_sec REAL NOT NULL,
                        max_travel_time_sec REAL NOT NULL,
                        direction_description TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        is_enabled INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_topo_src ON camera_topology(source_camera_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_topo_tgt ON camera_topology(target_camera_id)")
                conn.commit()
        except Exception as e:
            log.warning("Could not initialize camera_topology table: %s", e)

    def _load_from_db(self) -> None:
        """Load relationships from database; seeds default topology if empty."""
        try:
            with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM camera_topology")
                rows = cursor.fetchall()

                if not rows:
                    log.info("No camera topology found in DB. Seeding default demo topology (%d edges)...", len(DEFAULT_TOPOLOGY))
                    self._seed_default_topology(conn)
                    cursor.execute("SELECT * FROM camera_topology")
                    rows = cursor.fetchall()

                with self._lock:
                    self._relationships.clear()
                    for r in rows:
                        rel = CameraRelationship(
                            relationship_id=r["relationship_id"],
                            source_camera_id=r["source_camera_id"],
                            target_camera_id=r["target_camera_id"],
                            relationship_type=r["relationship_type"],
                            min_travel_time_sec=float(r["min_travel_time_sec"]),
                            max_travel_time_sec=float(r["max_travel_time_sec"]),
                            direction_description=r["direction_description"],
                            confidence=float(r["confidence"]),
                            is_enabled=bool(r["is_enabled"]),
                            created_at=r["created_at"],
                            updated_at=r["updated_at"],
                        )
                        self._relationships[rel.relationship_id] = rel
        except Exception as e:
            log.warning("Could not load camera topology from DB: %s", e)

    def _seed_default_topology(self, conn: sqlite3.Connection) -> None:
        """Seed initial default topology edges."""
        now_iso = datetime.datetime.now().isoformat()
        for item in DEFAULT_TOPOLOGY:
            conn.execute("""
                INSERT OR IGNORE INTO camera_topology (
                    relationship_id, source_camera_id, target_camera_id,
                    relationship_type, min_travel_time_sec, max_travel_time_sec,
                    direction_description, confidence, is_enabled,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                item["relationship_id"],
                item["source_camera_id"],
                item["target_camera_id"],
                item["relationship_type"],
                float(item["min_travel_time_sec"]),
                float(item["max_travel_time_sec"]),
                item["direction_description"],
                float(item["confidence"]),
                1 if item["is_enabled"] else 0,
                now_iso,
                now_iso,
            ))
        conn.commit()

    def _persist_async(self, query: str, params: Tuple[Any, ...]) -> None:
        """Execute SQLite write in background daemon thread to avoid blocking streaming."""
        def _writer():
            try:
                with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                    conn.execute(query, params)
                    conn.commit()
            except Exception as e:
                log.warning("Async write failed for camera_topology: %s", e)
        threading.Thread(target=_writer, daemon=True).start()

    def list_relationships(self, enabled_only: bool = False) -> List[Dict[str, Any]]:
        """List all configured camera spatial relationships."""
        with self._lock:
            rels = list(self._relationships.values())
        if enabled_only:
            rels = [r for r in rels if r.is_enabled]
        # Sort predictably by relationship_id
        rels.sort(key=lambda r: r.relationship_id)
        return [r.to_dict() for r in rels]

    def get_relationship(self, relationship_id: str) -> Optional[Dict[str, Any]]:
        """Get relationship by its ID."""
        with self._lock:
            rel = self._relationships.get(relationship_id)
        return rel.to_dict() if rel else None

    def get_edge(self, source_cid: str, target_cid: str) -> Optional[CameraRelationship]:
        """Find configured relationship between source and target cameras if any."""
        with self._lock:
            for rel in self._relationships.values():
                if rel.is_enabled and rel.source_camera_id == source_cid and rel.target_camera_id == target_cid:
                    return rel
        return None

    def get_outgoing_relationships(self, source_cid: str) -> List[CameraRelationship]:
        """Get all enabled outgoing relationships from a source camera."""
        with self._lock:
            return [
                rel for rel in self._relationships.values()
                if rel.is_enabled and rel.source_camera_id == source_cid
            ]

    def get_incoming_relationships(self, target_cid: str) -> List[CameraRelationship]:
        """Get all enabled incoming relationships to a target camera."""
        with self._lock:
            return [
                rel for rel in self._relationships.values()
                if rel.is_enabled and rel.target_camera_id == target_cid
            ]

    def add_relationship(
        self,
        source_camera_id: str,
        target_camera_id: str,
        relationship_type: str = RelationshipType.ADJACENT_SECTOR.value,
        min_travel_time_sec: float = 3.0,
        max_travel_time_sec: float = 45.0,
        direction_description: str = "",
        confidence: float = 0.85,
        is_enabled: bool = True,
        relationship_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create and persist a new camera relationship."""
        src = source_camera_id.strip()
        tgt = target_camera_id.strip()
        if not src or not tgt:
            raise ValueError("source_camera_id and target_camera_id are required.")
        if src == tgt:
            raise ValueError("Self-referential camera relationships are not permitted.")
        if min_travel_time_sec < 0.0:
            raise ValueError("min_travel_time_sec must be non-negative.")
        if max_travel_time_sec <= min_travel_time_sec:
            raise ValueError("max_travel_time_sec must be strictly greater than min_travel_time_sec.")

        # Bound confidence between 0.1 and 1.0
        conf = max(0.1, min(1.0, float(confidence)))

        rel_id = relationship_id.strip() if relationship_id else f"REL_{src}_{tgt}"
        now_iso = datetime.datetime.now().isoformat()

        rel = CameraRelationship(
            relationship_id=rel_id,
            source_camera_id=src,
            target_camera_id=tgt,
            relationship_type=relationship_type,
            min_travel_time_sec=float(min_travel_time_sec),
            max_travel_time_sec=float(max_travel_time_sec),
            direction_description=direction_description or f"{src} to {tgt}",
            confidence=conf,
            is_enabled=is_enabled,
            created_at=now_iso,
            updated_at=now_iso,
        )

        with self._lock:
            self._relationships[rel_id] = rel

        self._persist_async("""
            INSERT OR REPLACE INTO camera_topology (
                relationship_id, source_camera_id, target_camera_id,
                relationship_type, min_travel_time_sec, max_travel_time_sec,
                direction_description, confidence, is_enabled,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            rel.relationship_id,
            rel.source_camera_id,
            rel.target_camera_id,
            rel.relationship_type,
            rel.min_travel_time_sec,
            rel.max_travel_time_sec,
            rel.direction_description,
            rel.confidence,
            1 if rel.is_enabled else 0,
            rel.created_at,
            rel.updated_at,
        ))

        return rel.to_dict()

    def update_relationship(
        self,
        relationship_id: str,
        relationship_type: Optional[str] = None,
        min_travel_time_sec: Optional[float] = None,
        max_travel_time_sec: Optional[float] = None,
        direction_description: Optional[str] = None,
        confidence: Optional[float] = None,
        is_enabled: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        """Update fields on an existing camera relationship."""
        with self._lock:
            rel = self._relationships.get(relationship_id)
            if not rel:
                return None

            if relationship_type is not None:
                rel.relationship_type = relationship_type
            if min_travel_time_sec is not None:
                if min_travel_time_sec < 0.0:
                    raise ValueError("min_travel_time_sec cannot be negative.")
                rel.min_travel_time_sec = float(min_travel_time_sec)
            if max_travel_time_sec is not None:
                if max_travel_time_sec <= rel.min_travel_time_sec:
                    raise ValueError("max_travel_time_sec must be strictly greater than min_travel_time_sec.")
                rel.max_travel_time_sec = float(max_travel_time_sec)
            if direction_description is not None:
                rel.direction_description = direction_description
            if confidence is not None:
                rel.confidence = max(0.1, min(1.0, float(confidence)))
            if is_enabled is not None:
                rel.is_enabled = bool(is_enabled)

            rel.updated_at = datetime.datetime.now().isoformat()
            res = rel.to_dict()

        self._persist_async("""
            UPDATE camera_topology SET
                relationship_type = ?,
                min_travel_time_sec = ?,
                max_travel_time_sec = ?,
                direction_description = ?,
                confidence = ?,
                is_enabled = ?,
                updated_at = ?
            WHERE relationship_id = ?
        """, (
            rel.relationship_type,
            rel.min_travel_time_sec,
            rel.max_travel_time_sec,
            rel.direction_description,
            rel.confidence,
            1 if rel.is_enabled else 0,
            rel.updated_at,
            rel.relationship_id,
        ))

        return res

    def delete_relationship(self, relationship_id: str) -> bool:
        """Delete a relationship from in-memory cache and SQLite."""
        with self._lock:
            if relationship_id not in self._relationships:
                return False
            del self._relationships[relationship_id]

        self._persist_async("DELETE FROM camera_topology WHERE relationship_id = ?", (relationship_id,))
        return True

    def reset_to_defaults(self) -> List[Dict[str, Any]]:
        """Clear all custom relationships and restore default demo topology."""
        with self._lock:
            self._relationships.clear()
            now_iso = datetime.datetime.now().isoformat()
            for item in DEFAULT_TOPOLOGY:
                rel = CameraRelationship(
                    relationship_id=item["relationship_id"],
                    source_camera_id=item["source_camera_id"],
                    target_camera_id=item["target_camera_id"],
                    relationship_type=item["relationship_type"],
                    min_travel_time_sec=float(item["min_travel_time_sec"]),
                    max_travel_time_sec=float(item["max_travel_time_sec"]),
                    direction_description=item["direction_description"],
                    confidence=float(item["confidence"]),
                    is_enabled=bool(item["is_enabled"]),
                    created_at=now_iso,
                    updated_at=now_iso,
                )
                self._relationships[rel.relationship_id] = rel

        def _reset_db():
            try:
                with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                    conn.execute("DELETE FROM camera_topology")
                    self._seed_default_topology(conn)
            except Exception as e:
                log.warning("Failed to reset camera_topology DB: %s", e)
        threading.Thread(target=_reset_db, daemon=True).start()

        return self.list_relationships()

    def get_topology_graph(self, registered_cameras: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Produce a structured graph representation (nodes and edges) for UI visualization.
        """
        with self._lock:
            edges = [r.to_dict() for r in self._relationships.values() if r.is_enabled]

        nodes_dict: Dict[str, Dict[str, Any]] = {}

        if registered_cameras:
            for cam in registered_cameras:
                cid = cam["camera_id"]
                nodes_dict[cid] = {
                    "camera_id": cid,
                    "camera_name": cam.get("camera_name", cid),
                    "location_description": cam.get("location_description", "Perimeter Zone"),
                    "status": cam.get("status", "disconnected"),
                    "degree": 0,
                }

        # Include nodes referenced by edges even if not in registered list
        for e in edges:
            src = e["source_camera_id"]
            tgt = e["target_camera_id"]
            if src not in nodes_dict:
                nodes_dict[src] = {"camera_id": src, "camera_name": src, "location_description": "Perimeter Zone", "status": "unknown", "degree": 0}
            if tgt not in nodes_dict:
                nodes_dict[tgt] = {"camera_id": tgt, "camera_name": tgt, "location_description": "Perimeter Zone", "status": "unknown", "degree": 0}
            nodes_dict[src]["degree"] += 1
            nodes_dict[tgt]["degree"] += 1

        nodes = list(nodes_dict.values())
        nodes.sort(key=lambda n: n["camera_id"])

        return {
            "total_nodes": len(nodes),
            "total_edges": len(edges),
            "nodes": nodes,
            "edges": edges,
        }

