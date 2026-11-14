"""
tests/test_roi_polygon_validation.py
====================================
Unit tests for ROI polygon geometry validation (Stage 12.3.7).
Verifies:
  - Coordinate normalization in [0.0, 1.0]
  - Minimum 3 vertices, maximum 32 vertices
  - Minimum area threshold (> 0.0005)
  - Strict self-intersection detection and rejection
  - Non-convex / concave valid polygons accepted
"""

import pytest
from api.roi_manager import validate_polygon_geometry


def test_valid_polygons():
    """Verify valid normalized triangles, rectangles, and concave polygons pass validation."""
    # Simple triangle
    tri = [[0.1, 0.1], [0.8, 0.1], [0.5, 0.8]]
    valid, err = validate_polygon_geometry(tri)
    assert valid is True
    assert "Valid" in err

    # Rectangle
    rect = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    valid, err = validate_polygon_geometry(rect)
    assert valid is True
    assert "Valid" in err

    # Valid concave L-shape
    l_shape = [
        [0.1, 0.1], [0.5, 0.1], [0.5, 0.3], [0.3, 0.3], [0.3, 0.7], [0.1, 0.7]
    ]
    valid, err = validate_polygon_geometry(l_shape)
    assert valid is True
    assert "Valid" in err


def test_invalid_vertex_counts():
    """Verify rejection of fewer than 3 or more than 32 vertices."""
    # 2 vertices (line segment)
    valid, err = validate_polygon_geometry([[0.1, 0.1], [0.5, 0.5]])
    assert valid is False
    assert "at least 3" in err

    # 33 vertices
    import math
    circle_33 = [
        [0.5 + 0.3 * math.cos(2 * math.pi * i / 33), 0.5 + 0.3 * math.sin(2 * math.pi * i / 33)]
        for i in range(33)
    ]
    valid, err = validate_polygon_geometry(circle_33, max_vertices=32)
    assert valid is False
    assert "maximum allowed vertices" in err


def test_coordinate_bounds_enforcement():
    """Verify coordinates outside [0.0, 1.0] are strictly rejected."""
    # Negative coordinate
    valid, err = validate_polygon_geometry([[-0.05, 0.1], [0.5, 0.1], [0.5, 0.5]])
    assert valid is False
    assert "outside normalized bounds" in err

    # Exceeding 1.0
    valid, err = validate_polygon_geometry([[0.1, 0.1], [1.05, 0.1], [0.5, 0.5]])
    assert valid is False
    assert "outside normalized bounds" in err


def test_degenerate_and_tiny_area_rejection():
    """Verify zero-area collinear lines and sub-threshold areas are rejected."""
    # Collinear horizontal line
    collinear = [[0.1, 0.2], [0.5, 0.2], [0.9, 0.2]]
    valid, err = validate_polygon_geometry(collinear)
    assert valid is False
    assert "is too small" in err

    # Microscopic polygon (area < 0.0005)
    tiny = [[0.1, 0.1], [0.101, 0.1], [0.101, 0.101]]
    valid, err = validate_polygon_geometry(tiny, min_area=0.0005)
    assert valid is False
    assert "is too small" in err


def test_self_intersecting_polygon_rejection():
    """Verify figure-8 / bowtie self-intersecting polygons are strictly rejected."""
    # Classical bowtie: vertices cross across the center
    # (0.1, 0.1) -> (0.8, 0.8) -> (0.8, 0.1) -> (0.1, 0.8)
    # Edge 0-1 crosses Edge 2-3
    bowtie = [[0.1, 0.1], [0.8, 0.8], [0.8, 0.1], [0.1, 0.8]]
    valid, err = validate_polygon_geometry(bowtie)
    assert valid is False
    assert "self-intersects" in err


def test_non_overlapping_edges_pass():
    """Verify that a complex 6-sided polygon with close non-intersecting edges passes."""
    poly = [
        [0.2, 0.2],
        [0.8, 0.2],
        [0.8, 0.4],
        [0.4, 0.4],
        [0.4, 0.8],
        [0.2, 0.8],
    ]
    valid, err = validate_polygon_geometry(poly)
    assert valid is True
    assert "Valid" in err
