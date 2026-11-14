"""
tests/test_camera_topology.py
=============================
Unit tests for CameraTopologyManager & CameraRelationship (Stage 12.3.4).
"""

import os
import pytest
import tempfile
from api.camera_topology import CameraTopologyManager, CameraRelationship, RelationshipType


@pytest.fixture
def temp_topology_mgr():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        temp_db = tf.name
    mgr = CameraTopologyManager(db_path=temp_db)
    yield mgr
    if os.path.exists(temp_db):
        try:
            os.remove(temp_db)
        except Exception:
            pass


def test_default_topology_initialization(temp_topology_mgr):
    """Verify that default demo topology is seeded with sensible relationships."""
    rels = temp_topology_mgr.list_relationships()
    assert len(rels) >= 8
    c1_c2 = temp_topology_mgr.get_edge("CAM_01", "CAM_02")
    assert c1_c2 is not None
    assert c1_c2.source_camera_id == "CAM_01"
    assert c1_c2.target_camera_id == "CAM_02"
    assert c1_c2.min_travel_time_sec < c1_c2.max_travel_time_sec
    assert 0.0 < c1_c2.confidence <= 1.0


def test_create_relationship_and_validation(temp_topology_mgr):
    """Verify validation when adding new camera spatial relationships."""
    # Self-referential reject
    with pytest.raises(ValueError, match="Self-referential"):
        temp_topology_mgr.add_relationship("CAM_01", "CAM_01")

    # Invalid travel times
    with pytest.raises(ValueError, match="strictly greater"):
        temp_topology_mgr.add_relationship("CAM_01", "CAM_05", min_travel_time_sec=10.0, max_travel_time_sec=5.0)

    # Negative min travel time
    with pytest.raises(ValueError, match="non-negative"):
        temp_topology_mgr.add_relationship("CAM_01", "CAM_05", min_travel_time_sec=-1.0, max_travel_time_sec=10.0)

    # Valid addition
    rel = temp_topology_mgr.add_relationship(
        source_camera_id="CAM_TEST_A",
        target_camera_id="CAM_TEST_B",
        relationship_type=RelationshipType.OUTPOST_INTERSECTION.value,
        min_travel_time_sec=5.0,
        max_travel_time_sec=30.0,
        direction_description="Test Outpost Connector",
        confidence=0.82,
    )
    assert rel["relationship_id"] == "REL_CAM_TEST_A_CAM_TEST_B"
    assert rel["source_camera_id"] == "CAM_TEST_A"
    assert rel["confidence"] == 0.82

    # Verify retrieval
    edge = temp_topology_mgr.get_edge("CAM_TEST_A", "CAM_TEST_B")
    assert edge is not None
    assert edge.relationship_type == RelationshipType.OUTPOST_INTERSECTION.value


def test_update_and_delete_relationship(temp_topology_mgr):
    """Verify modifying and deleting relationships."""
    temp_topology_mgr.add_relationship(
        source_camera_id="CAM_UPD_1",
        target_camera_id="CAM_UPD_2",
        min_travel_time_sec=2.0,
        max_travel_time_sec=20.0,
        relationship_id="REL_UPD",
    )

    # Update
    updated = temp_topology_mgr.update_relationship(
        "REL_UPD",
        min_travel_time_sec=3.0,
        max_travel_time_sec=25.0,
        confidence=0.95,
        direction_description="Updated Route",
    )
    assert updated is not None
    assert updated["min_travel_time_sec"] == 3.0
    assert updated["max_travel_time_sec"] == 25.0
    assert updated["confidence"] == 0.95
    assert updated["direction_description"] == "Updated Route"

    # Delete
    deleted = temp_topology_mgr.delete_relationship("REL_UPD")
    assert deleted is True
    assert temp_topology_mgr.get_relationship("REL_UPD") is None

    # Delete non-existent
    assert temp_topology_mgr.delete_relationship("NON_EXISTENT") is False


def test_outgoing_incoming_and_enabled_filtering(temp_topology_mgr):
    """Verify querying incoming/outgoing relationships and enabling/disabling."""
    temp_topology_mgr.add_relationship("CAM_SRC", "CAM_DEST_1", relationship_id="R1", is_enabled=True)
    temp_topology_mgr.add_relationship("CAM_SRC", "CAM_DEST_2", relationship_id="R2", is_enabled=False)
    temp_topology_mgr.add_relationship("CAM_OTHER", "CAM_SRC", relationship_id="R3", is_enabled=True)

    outgoing = temp_topology_mgr.get_outgoing_relationships("CAM_SRC")
    assert len(outgoing) == 1
    assert outgoing[0].target_camera_id == "CAM_DEST_1"

    incoming = temp_topology_mgr.get_incoming_relationships("CAM_SRC")
    assert len(incoming) == 1
    assert incoming[0].source_camera_id == "CAM_OTHER"

    # Enabled filter
    all_rels = temp_topology_mgr.list_relationships(enabled_only=False)
    enabled_rels = temp_topology_mgr.list_relationships(enabled_only=True)
    assert len(all_rels) > len(enabled_rels)


def test_topology_graph_generation(temp_topology_mgr):
    """Verify graph nodes and edges structure for UI rendering."""
    cams = [
        {"camera_id": "CAM_01", "camera_name": "Sector 1", "status": "connected"},
        {"camera_id": "CAM_02", "camera_name": "Sector 2", "status": "connected"},
    ]
    graph = temp_topology_mgr.get_topology_graph(registered_cameras=cams)
    assert "nodes" in graph
    assert "edges" in graph
    assert graph["total_nodes"] >= 2
    assert graph["total_edges"] >= 1
    assert any(n["camera_id"] == "CAM_01" for n in graph["nodes"])


def test_invalid_travel_time_validation(temp_topology_mgr):
    """Verify ValueError when min_travel_time >= max_travel_time."""
    with pytest.raises(ValueError):
        temp_topology_mgr.add_relationship(
            source_camera_id="CAM_01",
            target_camera_id="CAM_02",
            min_travel_time_sec=50.0,
            max_travel_time_sec=20.0,
        )


def test_self_referential_relationship_rejected(temp_topology_mgr):
    """Verify ValueError on self-loop relationship."""
    with pytest.raises(ValueError):
        temp_topology_mgr.add_relationship(
            source_camera_id="CAM_03",
            target_camera_id="CAM_03",
        )


def test_negative_travel_time_rejected(temp_topology_mgr):
    """Verify ValueError when min_travel_time is negative."""
    with pytest.raises(ValueError):
        temp_topology_mgr.add_relationship(
            source_camera_id="CAM_01",
            target_camera_id="CAM_04",
            min_travel_time_sec=-5.0,
            max_travel_time_sec=10.0,
        )


def test_confidence_bounding(temp_topology_mgr):
    """Verify confidence is clamped between 0.1 and 1.0."""
    rel = temp_topology_mgr.add_relationship(
        source_camera_id="CAM_01",
        target_camera_id="CAM_07",
        confidence=2.5,
    )
    assert rel["confidence"] == 1.0


def test_update_non_existent_relationship(temp_topology_mgr):
    """Verify updating a non-existent relationship returns None."""
    res = temp_topology_mgr.update_relationship("NON_EXISTENT_REL_ID", confidence=0.5)
    assert res is None
