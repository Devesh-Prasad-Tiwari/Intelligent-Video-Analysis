"""
tests/test_roi_api.py
=====================
Unit tests for ROI management REST API endpoints (Stage 12.3.7).
Verifies:
  - GET /api/live/cameras/{camera_id}/rois (with and without enabled_only)
  - POST /api/live/cameras/{camera_id}/rois (creation, duplicate rejection, invalid geometry)
  - GET /api/live/cameras/{camera_id}/rois/{roi_id}
  - PUT /api/live/cameras/{camera_id}/rois/{roi_id}
  - POST /api/live/cameras/{camera_id}/rois/{roi_id}/enable & disable
  - GET /api/live/cameras/{camera_id}/rois/analytics
  - POST /api/live/cameras/{camera_id}/rois/preview
  - DELETE /api/live/cameras/{camera_id}/rois/{roi_id}
"""

import pytest
from fastapi.testclient import TestClient
from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_roi_api_lifecycle(client):
    """Test full CRUD lifecycle of an ROI via REST API."""
    cam_id = "CAM_01"

    # 1. Clean existing ROIs if any
    list_res = client.get(f"/api/live/cameras/{cam_id}/rois")
    assert list_res.status_code == 200
    for r in list_res.json()["rois"]:
        client.delete(f"/api/live/cameras/{cam_id}/rois/{r['roi_id']}")

    # 2. Create ROI
    poly = [[0.1, 0.1], [0.8, 0.1], [0.8, 0.8], [0.1, 0.8]]
    create_payload = {
        "name": "Perimeter Gate Beta",
        "polygon": poly,
        "region_type": "MONITORED",
        "sensitivity": 1.2,
        "enabled": True,
    }
    create_res = client.post(f"/api/live/cameras/{cam_id}/rois", json=create_payload)
    assert create_res.status_code == 201
    created_roi = create_res.json()
    roi_id = created_roi["roi_id"]
    assert created_roi["name"] == "Perimeter Gate Beta"
    assert created_roi["region_type"] == "MONITORED"
    assert created_roi["sensitivity"] == 1.2
    assert created_roi["version"] == 1

    # 3. Retrieve ROI by ID
    get_res = client.get(f"/api/live/cameras/{cam_id}/rois/{roi_id}")
    assert get_res.status_code == 200
    assert get_res.json()["roi_id"] == roi_id

    # 4. Update ROI properties
    update_res = client.put(f"/api/live/cameras/{cam_id}/rois/{roi_id}", json={"sensitivity": 1.75})
    assert update_res.status_code == 200
    assert update_res.json()["sensitivity"] == 1.75
    assert update_res.json()["version"] == 2

    # 5. Disable ROI
    dis_res = client.post(f"/api/live/cameras/{cam_id}/rois/{roi_id}/disable")
    assert dis_res.status_code == 200
    assert dis_res.json()["enabled"] is False

    # Check enabled_only filter
    all_res = client.get(f"/api/live/cameras/{cam_id}/rois")
    assert all_res.json()["count"] == 1
    en_res = client.get(f"/api/live/cameras/{cam_id}/rois?enabled_only=true")
    assert en_res.json()["count"] == 0

    # 6. Re-enable ROI
    en_post = client.post(f"/api/live/cameras/{cam_id}/rois/{roi_id}/enable")
    assert en_post.status_code == 200
    assert en_post.json()["enabled"] is True

    # 7. Get ROI Analytics
    analytics_res = client.get(f"/api/live/cameras/{cam_id}/rois/analytics")
    assert analytics_res.status_code == 200
    analytics_data = analytics_res.json()
    assert analytics_data["camera_id"] == cam_id
    assert len(analytics_data["rois"]) == 1
    assert analytics_data["rois"][0]["roi_id"] == roi_id

    # 8. Delete ROI
    del_res = client.delete(f"/api/live/cameras/{cam_id}/rois/{roi_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True

    # Verify 404 after deletion
    get_after = client.get(f"/api/live/cameras/{cam_id}/rois/{roi_id}")
    assert get_after.status_code == 404


def test_roi_api_validation_errors(client):
    """Test validation errors: invalid coordinates, self-intersection, duplicate names."""
    cam_id = "CAM_02"

    # Out of bounds coordinate
    invalid_coords = {
        "name": "Invalid Coords",
        "polygon": [[-0.2, 0.1], [0.5, 0.1], [0.5, 0.5]],
    }
    r = client.post(f"/api/live/cameras/{cam_id}/rois", json=invalid_coords)
    assert r.status_code == 400

    # Bowtie self-intersecting polygon
    bowtie = {
        "name": "Bowtie Zone",
        "polygon": [[0.1, 0.1], [0.8, 0.8], [0.8, 0.1], [0.1, 0.8]],
    }
    r = client.post(f"/api/live/cameras/{cam_id}/rois", json=bowtie)
    assert r.status_code == 400

    # Valid creation
    valid = {
        "name": "Original Name",
        "polygon": [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]],
    }
    r = client.post(f"/api/live/cameras/{cam_id}/rois", json=valid)
    assert r.status_code == 201

    # Duplicate name rejection
    dup = {
        "name": "Original Name",
        "polygon": [[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]],
    }
    r_dup = client.post(f"/api/live/cameras/{cam_id}/rois", json=dup)
    assert r_dup.status_code == 400

    # Clean up
    rois = client.get(f"/api/live/cameras/{cam_id}/rois").json()["rois"]
    for roi in rois:
        client.delete(f"/api/live/cameras/{cam_id}/rois/{roi['roi_id']}")


def test_roi_preview_endpoint(client):
    """Test POST /api/live/cameras/{camera_id}/rois/preview returns JPEG image stream."""
    preview_req = {
        "name": "Candidate Zone",
        "region_type": "HIGH_PRIORITY",
        "test_polygon": [[0.2, 0.2], [0.7, 0.2], [0.7, 0.7], [0.2, 0.7]],
    }
    resp = client.post("/api/live/cameras/CAM_01/rois/preview", json=preview_req)
    assert resp.status_code == 200, f"Error: {resp.text}"
    assert resp.headers["content-type"] == "image/jpeg"
    assert len(resp.content) > 500  # valid JPEG payload
