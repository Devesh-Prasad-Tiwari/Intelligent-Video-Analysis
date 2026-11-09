"""
tests/test_api_endpoints.py
===========================
Unit tests for FastAPI backend routes (with and without /api prefix)
and new endpoints added for Stage 11 web interface.
"""

import pytest
from fastapi.testclient import TestClient
from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_endpoints(client):
    r1 = client.get("/health")
    assert r1.status_code == 200
    assert r1.json()["status"] == "healthy"

    r2 = client.get("/api/health")
    assert r2.status_code == 200
    assert r2.json()["status"] == "healthy"


def test_status_endpoint(client):
    r1 = client.get("/status")
    assert r1.status_code == 200
    assert r1.json()["status"] == "online"

    r2 = client.get("/api/status")
    assert r2.status_code == 200
    assert r2.json()["status"] == "online"


def test_groups_endpoints(client):
    r = client.get("/api/groups")
    assert r.status_code == 200
    data = r.json()
    assert "total_groups" in data
    assert "groups" in data
    assert data["total_groups"] == 10

    first_group = data["groups"][0]
    assert "group_id" in first_group
    assert "display_name" in first_group
    assert "size" in first_group
    assert "pct_of_dataset" in first_group
    assert "n_source_videos" in first_group
    assert "is_broad_group" in first_group
    assert "representative" in first_group
    assert "review" in first_group
    assert "action" in first_group["review"]


def test_group_representative(client):
    r = client.get("/api/groups/0/representative")
    assert r.status_code == 200
    data = r.json()
    assert data["group_id"] == 0
    assert "start_sec" in data
    assert "end_sec" in data
    assert "fps" in data
    assert "stream_url" in data


def test_group_members(client):
    r = client.get("/api/groups/0/members")
    assert r.status_code == 200
    data = r.json()
    assert data["group_id"] == 0
    assert "total_members" in data
    assert "members" in data
    assert len(data["members"]) > 0
    first_member = data["members"][0]
    assert "segment_id" in first_member
    assert "video_id" in first_member
    assert "start_sec" in first_member
    assert "end_sec" in first_member
    assert "distance_to_centroid" in first_member
    assert "is_unusual" not in first_member


def test_group_subgroups_empty_or_list(client):
    r = client.get("/api/groups/0/subgroups")
    assert r.status_code == 200
    data = r.json()
    assert data["parent_group_id"] == 0
    assert "subgroups" in data


def test_umap_endpoint(client):
    r = client.get("/api/umap")
    assert r.status_code == 200
    data = r.json()
    assert "total_points" in data
    assert "points" in data
    assert data["total_points"] == 605
    p0 = data["points"][0]
    assert "umap_x" in p0
    assert "umap_y" in p0
    assert "cluster_id" in p0
    assert "video_id" in p0
    assert "split" in p0
    assert "is_unusual" not in p0


def test_segment_thumbnail_endpoint(client):
    # Test valid segment
    r = client.get("/api/segments/v00000_s000/thumbnail")
    assert r.status_code == 200
    assert "image/jpeg" in r.headers.get("content-type", "")

    # Test invalid id format
    r_bad = client.get("/api/segments/invalid..id/thumbnail")
    assert r_bad.status_code == 400


def test_analysis_endpoints(client):
    r_status = client.get("/api/analyze/status")
    assert r_status.status_code == 200
    assert "status" in r_status.json()

    r_runs = client.get("/api/analyses")
    assert r_runs.status_code == 200
    assert "runs" in r_runs.json()


def test_sample_videos_endpoint(client):
    r = client.get("/api/videos/samples")
    assert r.status_code == 200
    data = r.json()
    assert "total_samples" in data
    assert "samples" in data
    assert data["total_samples"] > 0
    s0 = data["samples"][0]
    assert "video_id" in s0
    assert "filename" in s0
    assert "duration_sec" in s0
    assert "stream_url" in s0


def test_metrics_endpoint(client):
    r = client.get("/api/metrics")
    assert r.status_code == 200
    data = r.json()
    assert "model_selection" in data
    assert "performance" in data
    assert "matched_k_table" in data
    assert "confusion_matrix" in data
    assert "motion_triggered_clip_recorder_pilot" in data
    assert "limitations" in data


def test_review_action_workflow_and_undo(client):
    # 1. Initial State
    prev_data = {
        "group_id": 999,
        "action": "relevant",
        "custom_name": "Initial Name",
        "notes": "Initial Notes",
    }
    client.post("/api/reviews", json=prev_data)

    # 2. Update to flag_followup
    new_data = {
        "group_id": 999,
        "action": "flag_followup",
        "custom_name": "Followup Name",
        "notes": "Followup Notes",
    }
    r_post = client.post("/api/reviews", json=new_data)
    assert r_post.status_code == 200
    assert r_post.json()["status"] == "success"

    r_get = client.get("/api/reviews")
    assert r_get.status_code == 200
    reviews = r_get.json()["reviews"]
    matching = [rv for rv in reviews if rv["group_id"] == 999]
    assert len(matching) > 0
    assert matching[0]["action"] == "flag_followup"
    assert matching[0]["custom_name"] == "Followup Name"

    # 3. Simulate Undo: restoring previous state
    r_undo = client.post("/api/reviews", json=prev_data)
    assert r_undo.status_code == 200
    r_get2 = client.get("/api/reviews")
    reviews2 = r_get2.json()["reviews"]
    matching2 = [rv for rv in reviews2 if rv["group_id"] == 999]
    assert matching2[0]["action"] == "relevant"
    assert matching2[0]["custom_name"] == "Initial Name"
    assert matching2[0]["notes"] == "Initial Notes"


def test_video_stream_range(client):
    # Test sample video stream with HTTP Range
    r = client.get("/api/videos/v00104/stream", headers={"Range": "bytes=0-1023"})
    assert r.status_code == 206
    assert "bytes 0-1023/" in r.headers.get("Content-Range", "")
    assert r.headers.get("Accept-Ranges") == "bytes"

