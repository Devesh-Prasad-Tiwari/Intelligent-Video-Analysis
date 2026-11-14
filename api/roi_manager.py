"""
api/roi_manager.py
==================
Stage 12.3.7: Region of Interest (ROI) Management Engine.

Provides persistent, thread-safe configuration and validation of spatial regions
for individual CCTV camera feeds. Operators define normalized polygon boundaries
to isolate monitored perimeter zones and suppress environmental noise (e.g., foliage,
public roads, flags).

Supported Region Types:
  - MONITORED: Primary zone for movement detection and anomaly scoring.
  - EXCLUDED: Noise suppression zone (pixels masked out from motion scoring).
  - LOW_PRIORITY: Monitored with attenuated sensitivity.
  - HIGH_PRIORITY: Monitored with heightened sensitivity.

All coordinates are normalized in [0.0, 1.0] for resolution independence.
"""

import collections
import dataclasses
import datetime
import enum
import json
import logging
import math
import sqlite3
import threading
import uuid
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger("sih26187.roi")


# ─────────────────────────────────────────────────────────────────────────────
# Region Types & Data Classes
# ─────────────────────────────────────────────────────────────────────────────

class RegionType(str, enum.Enum):
    MONITORED = "MONITORED"
    EXCLUDED = "EXCLUDED"
    LOW_PRIORITY = "LOW_PRIORITY"
    HIGH_PRIORITY = "HIGH_PRIORITY"


@dataclasses.dataclass
class CameraROI:
    """Represents a spatial Region of Interest defined on a camera feed."""
    roi_id: str
    camera_id: str
    name: str
    polygon: List[List[float]]  # Normalized [[x, y], ...] in [0.0, 1.0]
    region_type: str = RegionType.MONITORED.value
    enabled: bool = True
    sensitivity: float = 1.0  # Sensitivity multiplier (0.1 to 2.0)
    created_at: str = ""
    updated_at: str = ""
    version: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "roi_id": self.roi_id,
            "camera_id": self.camera_id,
            "name": self.name,
            "polygon": self.polygon,
            "region_type": self.region_type,
            "enabled": self.enabled,
            "sensitivity": round(float(self.sensitivity), 2),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "version": int(self.version),
            "vertices_count": len(self.polygon),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Geometry & Polygon Validation
# ─────────────────────────────────────────────────────────────────────────────

def _ccw(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> bool:
    """Counter-clockwise orientation test."""
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


def _segments_cross(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    p4: Tuple[float, float],
) -> bool:
    """
    Returns True if open segment (p1, p2) properly intersects open segment (p3, p4).
    Excludes endpoint-touching segments.
    """
    # Check bounding box overlap first for fast rejection
    if (
        max(p1[0], p2[0]) < min(p3[0], p4[0])
        or max(p3[0], p4[0]) < min(p1[0], p2[0])
        or max(p1[1], p2[1]) < min(p3[1], p4[1])
        or max(p3[1], p4[1]) < min(p1[1], p2[1])
    ):
        return False

    d1 = _ccw(p1, p3, p4) != _ccw(p2, p3, p4)
    d2 = _ccw(p1, p2, p3) != _ccw(p1, p2, p4)
    return d1 and d2


def calculate_polygon_area(polygon: List[List[float]]) -> float:
    """Calculates normalized polygon area using the Shoelace formula."""
    n = len(polygon)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += polygon[i][0] * polygon[j][1]
        area -= polygon[j][0] * polygon[i][1]
    return abs(area) * 0.5


def validate_polygon_geometry(
    polygon: Any,
    min_vertices: int = 3,
    max_vertices: int = 32,
    min_area: float = 0.0005,
) -> Tuple[bool, str]:
    """
    Validates polygon coordinates:
      1. Must be a list of [x, y] coordinate pairs.
      2. Minimum 3 vertices, maximum max_vertices.
      3. All coordinates must be normalized numbers within [0.0, 1.0].
      4. Must not self-intersect (simple polygon).
      5. Area must be greater than min_area (reject degenerate line/point).
    """
    if not isinstance(polygon, (list, tuple)):
        return False, "Polygon must be a list of [x, y] coordinate pairs."

    n = len(polygon)
    if n < min_vertices:
        return False, f"Polygon requires at least {min_vertices} vertices (got {n})."
    if n > max_vertices:
        return False, f"Polygon exceeds maximum allowed vertices of {max_vertices} (got {n})."

    parsed_pts: List[Tuple[float, float]] = []
    for idx, pt in enumerate(polygon):
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            return False, f"Vertex at index {idx} must be a 2-element [x, y] coordinate."
        try:
            x = float(pt[0])
            y = float(pt[1])
        except (ValueError, TypeError):
            return False, f"Vertex at index {idx} contains non-numeric coordinates."

        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return False, f"Vertex at index {idx} ([{x}, {y}]) outside normalized bounds [0.0, 1.0]."

        parsed_pts.append((x, y))

    # Reject duplicate consecutive vertices
    for i in range(n):
        j = (i + 1) % n
        if math.isclose(parsed_pts[i][0], parsed_pts[j][0], abs_tol=1e-5) and math.isclose(
            parsed_pts[i][1], parsed_pts[j][1], abs_tol=1e-5
        ):
            return False, f"Vertices {i} and {j} are identical (consecutive duplicates not permitted)."

    # Self-intersection check: check all non-adjacent pairs of edges
    for i in range(n):
        p1 = parsed_pts[i]
        p2 = parsed_pts[(i + 1) % n]
        for j in range(i + 2, n):
            # The edge (n-1, 0) is adjacent to edge (0, 1), so skip
            if i == 0 and j == n - 1:
                continue
            p3 = parsed_pts[j]
            p4 = parsed_pts[(j + 1) % n]
            if _segments_cross(p1, p2, p3, p4):
                return False, f"Polygon self-intersects: edge {i}->{(i+1)%n} crosses edge {j}->{(j+1)%n}."

    # Area check
    area = calculate_polygon_area(polygon)
    if area < min_area:
        return False, f"Polygon area ({area:.6f}) is too small or degenerate (minimum required: {min_area})."

    return True, "Valid polygon geometry."


# ─────────────────────────────────────────────────────────────────────────────
# ROI Management Engine
# ─────────────────────────────────────────────────────────────────────────────

class ROIManager:
    """
    Thread-safe, SQLite-backed spatial Region of Interest manager.
    Enforces per-camera isolation, coordinate normalization, and config versioning.
    """

    def __init__(self, db_path: str = "data/reviews.db"):
        self.db_path = db_path
        self._mem_conn: Optional[sqlite3.Connection] = None
        self._lock = threading.RLock()
        self._camera_versions: Dict[str, int] = collections.defaultdict(lambda: 1)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        if self.db_path == ":memory:":
            if self._mem_conn is None:
                self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
            return self._mem_conn
        return sqlite3.connect(self.db_path, timeout=5.0)

    def _init_db(self) -> None:
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS camera_rois (
                        roi_id TEXT PRIMARY KEY,
                        camera_id TEXT NOT NULL,
                        name TEXT NOT NULL,
                        polygon_json TEXT NOT NULL,
                        region_type TEXT NOT NULL,
                        enabled INTEGER NOT NULL DEFAULT 1,
                        sensitivity REAL NOT NULL DEFAULT 1.0,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        version INTEGER NOT NULL DEFAULT 1
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_camera_rois_cid ON camera_rois (camera_id)")
                conn.commit()
        except Exception as e:
            log.warning("Error initializing camera_rois table: %s", e)

    def create_roi(
        self,
        camera_id: str,
        name: str,
        polygon: List[List[float]],
        region_type: str = RegionType.MONITORED.value,
        sensitivity: float = 1.0,
        enabled: bool = True,
        roi_id: Optional[str] = None,
    ) -> CameraROI:
        """Creates and persists a new spatial ROI for a camera."""
        cid = str(camera_id).strip()
        rname = str(name).strip()
        if not cid:
            raise ValueError("Camera ID must be specified.")
        if not rname:
            raise ValueError("ROI name cannot be blank.")

        # Validate region type
        try:
            rtype = RegionType(region_type).value
        except ValueError:
            raise ValueError(f"Invalid region type '{region_type}'. Must be one of {[t.value for t in RegionType]}.")

        # Validate polygon
        valid, err = validate_polygon_geometry(polygon)
        if not valid:
            raise ValueError(err)

        # Clamped sensitivity
        sens = float(max(0.1, min(2.0, sensitivity)))

        with self._lock:
            # Check duplicate name for this camera
            existing = self.list_rois(cid)
            for ex in existing:
                if ex.name.lower() == rname.lower():
                    raise ValueError(f"An ROI named '{rname}' already exists for camera '{cid}'.")

            rid = roi_id or f"roi_{cid}_{uuid.uuid4().hex[:8]}"
            now_iso = datetime.datetime.now().isoformat()
            version = 1

            with self._get_connection() as conn:
                conn.execute("""
                    INSERT INTO camera_rois (
                        roi_id, camera_id, name, polygon_json, region_type,
                        enabled, sensitivity, created_at, updated_at, version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    rid,
                    cid,
                    rname,
                    json.dumps(polygon),
                    rtype,
                    1 if enabled else 0,
                    sens,
                    now_iso,
                    now_iso,
                    version,
                ))
                conn.commit()

            self._camera_versions[cid] += 1

            return CameraROI(
                roi_id=rid,
                camera_id=cid,
                name=rname,
                polygon=polygon,
                region_type=rtype,
                enabled=enabled,
                sensitivity=sens,
                created_at=now_iso,
                updated_at=now_iso,
                version=version,
            )

    def get_roi(self, camera_id: str, roi_id: str) -> Optional[CameraROI]:
        """Fetches an ROI by camera_id and roi_id (enforcing camera isolation)."""
        with self._lock:
            try:
                with self._get_connection() as conn:
                    conn.row_factory = sqlite3.Row
                    cur = conn.cursor()
                    cur.execute(
                        "SELECT * FROM camera_rois WHERE camera_id = ? AND roi_id = ?",
                        (camera_id, roi_id),
                    )
                    row = cur.fetchone()
                    if row:
                        return CameraROI(
                            roi_id=row["roi_id"],
                            camera_id=row["camera_id"],
                            name=row["name"],
                            polygon=json.loads(row["polygon_json"]),
                            region_type=row["region_type"],
                            enabled=bool(row["enabled"]),
                            sensitivity=float(row["sensitivity"]),
                            created_at=row["created_at"],
                            updated_at=row["updated_at"],
                            version=int(row["version"]),
                        )
            except Exception as e:
                log.warning("Error fetching ROI %s for camera %s: %s", roi_id, camera_id, e)
        return None

    def list_rois(self, camera_id: str, enabled_only: bool = False) -> List[CameraROI]:
        """Lists all ROIs configured for a given camera."""
        rois = []
        with self._lock:
            try:
                with self._get_connection() as conn:
                    conn.row_factory = sqlite3.Row
                    cur = conn.cursor()
                    if enabled_only:
                        cur.execute(
                            "SELECT * FROM camera_rois WHERE camera_id = ? AND enabled = 1 ORDER BY created_at ASC",
                            (camera_id,),
                        )
                    else:
                        cur.execute(
                            "SELECT * FROM camera_rois WHERE camera_id = ? ORDER BY created_at ASC",
                            (camera_id,),
                        )
                    for row in cur.fetchall():
                        rois.append(
                            CameraROI(
                                roi_id=row["roi_id"],
                                camera_id=row["camera_id"],
                                name=row["name"],
                                polygon=json.loads(row["polygon_json"]),
                                region_type=row["region_type"],
                                enabled=bool(row["enabled"]),
                                sensitivity=float(row["sensitivity"]),
                                created_at=row["created_at"],
                                updated_at=row["updated_at"],
                                version=int(row["version"]),
                            )
                        )
            except Exception as e:
                log.warning("Error listing ROIs for camera %s: %s", camera_id, e)
        return rois

    def list_all_rois(self, enabled_only: bool = False) -> List[CameraROI]:
        """Lists all ROIs configured across all cameras in the system."""
        rois = []
        with self._lock:
            try:
                with self._get_connection() as conn:
                    conn.row_factory = sqlite3.Row
                    cur = conn.cursor()
                    if enabled_only:
                        cur.execute("SELECT * FROM camera_rois WHERE enabled = 1 ORDER BY camera_id, created_at ASC")
                    else:
                        cur.execute("SELECT * FROM camera_rois ORDER BY camera_id, created_at ASC")
                    for row in cur.fetchall():
                        rois.append(
                            CameraROI(
                                roi_id=row["roi_id"],
                                camera_id=row["camera_id"],
                                name=row["name"],
                                polygon=json.loads(row["polygon_json"]),
                                region_type=row["region_type"],
                                enabled=bool(row["enabled"]),
                                sensitivity=float(row["sensitivity"]),
                                created_at=row["created_at"],
                                updated_at=row["updated_at"],
                                version=int(row["version"]),
                            )
                        )
            except Exception as e:
                log.warning("Error listing all ROIs: %s", e)
        return rois

    def update_roi(self, camera_id: str, roi_id: str, updates: Dict[str, Any]) -> Optional[CameraROI]:
        """Updates fields of an existing ROI, enforcing camera isolation and geometry validity."""
        roi = self.get_roi(camera_id, roi_id)
        if not roi:
            return None

        # Check updates
        new_name = str(updates.get("name", roi.name)).strip()
        if not new_name:
            raise ValueError("ROI name cannot be blank.")

        new_polygon = updates.get("polygon", roi.polygon)
        valid, err = validate_polygon_geometry(new_polygon)
        if not valid:
            raise ValueError(err)

        new_rtype = updates.get("region_type", roi.region_type)
        try:
            new_rtype_val = RegionType(new_rtype).value
        except ValueError:
            raise ValueError(f"Invalid region type '{new_rtype}'.")

        new_enabled = bool(updates.get("enabled", roi.enabled))
        new_sens = float(max(0.1, min(2.0, updates.get("sensitivity", roi.sensitivity))))

        with self._lock:
            # Check duplicate name collision with other ROIs for this camera
            existing = self.list_rois(camera_id)
            for ex in existing:
                if ex.roi_id != roi_id and ex.name.lower() == new_name.lower():
                    raise ValueError(f"Another ROI named '{new_name}' already exists for camera '{camera_id}'.")

            now_iso = datetime.datetime.now().isoformat()
            new_version = roi.version + 1

            with self._get_connection() as conn:
                conn.execute("""
                    UPDATE camera_rois SET
                        name = ?,
                        polygon_json = ?,
                        region_type = ?,
                        enabled = ?,
                        sensitivity = ?,
                        updated_at = ?,
                        version = ?
                    WHERE camera_id = ? AND roi_id = ?
                """, (
                    new_name,
                    json.dumps(new_polygon),
                    new_rtype_val,
                    1 if new_enabled else 0,
                    new_sens,
                    now_iso,
                    new_version,
                    camera_id,
                    roi_id,
                ))
                conn.commit()

            self._camera_versions[camera_id] += 1

            return CameraROI(
                roi_id=roi_id,
                camera_id=camera_id,
                name=new_name,
                polygon=new_polygon,
                region_type=new_rtype_val,
                enabled=new_enabled,
                sensitivity=new_sens,
                created_at=roi.created_at,
                updated_at=now_iso,
                version=new_version,
            )

    def delete_roi(self, camera_id: str, roi_id: str) -> bool:
        """Deletes an ROI by ID, enforcing camera isolation."""
        with self._lock:
            try:
                with self._get_connection() as conn:
                    cur = conn.cursor()
                    cur.execute(
                        "DELETE FROM camera_rois WHERE camera_id = ? AND roi_id = ?",
                        (camera_id, roi_id),
                    )
                    conn.commit()
                    deleted = (cur.rowcount > 0)
                if deleted:
                    self._camera_versions[camera_id] += 1
                return deleted
            except Exception as e:
                log.warning("Error deleting ROI %s on camera %s: %s", roi_id, camera_id, e)
                return False

    def set_roi_enabled(self, camera_id: str, roi_id: str, enabled: bool) -> Optional[CameraROI]:
        """Toggles the enabled status of an ROI."""
        return self.update_roi(camera_id, roi_id, {"enabled": bool(enabled)})

    def get_config_version(self, camera_id: str) -> int:
        """Returns the current configuration revision number for a camera."""
        with self._lock:
            return self._camera_versions[camera_id]

    def clear_camera_rois(self, camera_id: str) -> int:
        """Removes all ROIs for a specific camera."""
        with self._lock:
            with self._get_connection() as conn:
                cur = conn.cursor()
                cur.execute("DELETE FROM camera_rois WHERE camera_id = ?", (camera_id,))
                conn.commit()
                count = cur.rowcount
            if count > 0:
                self._camera_versions[camera_id] += 1
            return count


# Singleton instance
roi_manager = ROIManager()
