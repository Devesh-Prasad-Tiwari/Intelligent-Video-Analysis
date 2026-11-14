"""
tests/test_motion_energy.py
===========================
Unit tests for Stage 12.3.2 Motion Energy Calculation engine (api/motion_energy.py).
"""

import numpy as np
import pytest

from api.motion_energy import MotionEnergyCalculator


@pytest.fixture
def calculator():
    return MotionEnergyCalculator()


def test_motion_energy_identical_frames(calculator):
    """Verify that static/identical frames produce strictly 0.0 motion energy and Minimal intensity."""
    diff = np.zeros((240, 320), dtype=np.uint8)
    mask = np.zeros((240, 320), dtype=np.uint8)
    total_pixels = 320 * 240

    energy = calculator.calculate_normalized_energy(diff, mask, total_pixels, motion_percentage=0.0)
    assert energy == 0.0

    intensity = calculator.classify_intensity(energy)
    assert intensity == "Minimal"

    res = calculator.compute_all(diff, mask, [], total_pixels)
    assert res["motion_percentage"] == 0.0
    assert res["motion_energy"] == 0.0
    assert res["motion_intensity"] == "Minimal"
    assert res["contour_count"] == 0


def test_motion_energy_moving_object(calculator):
    """Verify that moving objects increase motion energy."""
    total_pixels = 320 * 240
    # Simulate a 50x50 moving square with difference intensity of 120
    diff = np.zeros((240, 320), dtype=np.uint8)
    mask = np.zeros((240, 320), dtype=np.uint8)
    diff[50:100, 50:100] = 120
    mask[50:100, 50:100] = 255

    moving_pixels = 50 * 50  # 2500 px = 3.25%
    pct = calculator.calculate_motion_percentage(moving_pixels, total_pixels)
    assert 3.0 < pct < 3.5

    energy = calculator.calculate_normalized_energy(diff, mask, total_pixels, motion_percentage=pct)
    assert energy > 5.0
    assert energy < 100.0

    intensity = calculator.classify_intensity(energy)
    assert intensity in ("Low", "Moderate", "High")


def test_motion_energy_percentage_calculation(calculator):
    """Verify exact percentage calculations and bounds."""
    assert calculator.calculate_motion_percentage(0, 76800) == 0.0
    assert calculator.calculate_motion_percentage(768, 76800) == 1.0
    assert calculator.calculate_motion_percentage(76800, 76800) == 100.0
    assert calculator.calculate_motion_percentage(-10, 76800) == 0.0
    assert calculator.calculate_motion_percentage(100000, 76800) == 100.0


def test_motion_energy_bounds(calculator):
    """Verify that normalized motion energy is strictly bounded within [0.0, 100.0]."""
    total_pixels = 320 * 240
    # Max difference across entire frame
    diff = np.full((240, 320), 255, dtype=np.uint8)
    mask = np.full((240, 320), 255, dtype=np.uint8)

    energy = calculator.calculate_normalized_energy(diff, mask, total_pixels, motion_percentage=100.0)
    assert energy == 100.0
    assert 0.0 <= energy <= 100.0


def test_motion_energy_intensity_classification(calculator):
    """Verify exact threshold boundary classification."""
    assert calculator.classify_intensity(0.0) == "Minimal"
    assert calculator.classify_intensity(5.0) == "Minimal"
    assert calculator.classify_intensity(5.1) == "Low"
    assert calculator.classify_intensity(20.0) == "Low"
    assert calculator.classify_intensity(20.1) == "Moderate"
    assert calculator.classify_intensity(50.0) == "Moderate"
    assert calculator.classify_intensity(50.1) == "High"
    assert calculator.classify_intensity(100.0) == "High"


def test_motion_energy_small_noise_resistance(calculator):
    """Verify that subtle sensor noise (sparse pixels, low diff) produces Minimal energy."""
    total_pixels = 320 * 240
    diff = np.zeros((240, 320), dtype=np.uint8)
    mask = np.zeros((240, 320), dtype=np.uint8)

    # 10 scattered noise pixels with minimal difference (30)
    diff[10:12, 10:15] = 30
    mask[10:12, 10:15] = 255

    pct = calculator.calculate_motion_percentage(10, total_pixels)
    energy = calculator.calculate_normalized_energy(diff, mask, total_pixels, motion_percentage=pct)
    assert energy <= 5.0
    assert calculator.classify_intensity(energy) == "Minimal"


def test_motion_energy_empty_invalid_frames(calculator):
    """Verify safe handling of None or empty arrays without exceptions."""
    total_pixels = 320 * 240
    assert calculator.calculate_normalized_energy(None, None, total_pixels, 0.0) == 0.0
    assert calculator.calculate_normalized_energy(np.array([]), np.array([]), 0, 0.0) == 0.0

    res = calculator.compute_all(None, None, [], total_pixels)
    assert res["motion_energy"] == 0.0
    assert res["motion_percentage"] == 0.0
    assert res["motion_intensity"] == "Minimal"


def test_motion_region_analysis(calculator):
    """Verify region geometry calculations: area, largest, average, density."""
    total_frame_area = 320 * 240  # 76800 px

    # Create 2 synthetic contours (e.g. rectangles)
    cnt1 = np.array([[[10, 10]], [[10, 30]], [[40, 30]], [[40, 10]]], dtype=np.int32)  # area = 600
    cnt2 = np.array([[[100, 100]], [[100, 150]], [[140, 150]], [[140, 100]]], dtype=np.int32)  # area = 2000

    stats = calculator.analyze_regions([cnt1, cnt2], total_frame_area)
    assert stats["contour_count"] == 2
    assert stats["total_contour_area"] == 2600.0
    assert stats["largest_region_area"] == 2000.0
    assert stats["average_region_area"] == 1300.0
    assert 3.3 < stats["region_density"] < 3.5


def test_motion_energy_monotonic_increase(calculator):
    """Verify that larger movement and higher difference yield strictly higher energy."""
    total_pixels = 320 * 240

    diff_small = np.zeros((240, 320), dtype=np.uint8)
    mask_small = np.zeros((240, 320), dtype=np.uint8)
    diff_small[10:30, 10:30] = 50
    mask_small[10:30, 10:30] = 255
    pct_small = calculator.calculate_motion_percentage(400, total_pixels)
    energy_small = calculator.calculate_normalized_energy(diff_small, mask_small, total_pixels, pct_small)

    diff_large = np.zeros((240, 320), dtype=np.uint8)
    mask_large = np.zeros((240, 320), dtype=np.uint8)
    diff_large[10:100, 10:100] = 180
    mask_large[10:100, 10:100] = 255
    pct_large = calculator.calculate_motion_percentage(8100, total_pixels)
    energy_large = calculator.calculate_normalized_energy(diff_large, mask_large, total_pixels, pct_large)

    assert energy_large > energy_small

