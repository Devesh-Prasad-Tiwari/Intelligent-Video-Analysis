"""
tests/test_temporal_activity.py
===============================
Unit tests for Stage 12.3.2 Temporal Activity Analyzer (api/motion_energy.py).
"""

import time
import pytest

from api.motion_energy import TemporalActivityAnalyzer


@pytest.fixture
def analyzer():
    return TemporalActivityAnalyzer(camera_id="CAM_TEST", max_samples=300)


def test_rolling_history_stores_samples(analyzer):
    """Verify that samples are stored in chronological order."""
    now = 1000.0
    for i in range(5):
        analyzer.add_sample(
            motion_percentage=float(i),
            motion_energy=float(i * 10),
            motion_intensity="Low",
            contour_count=1,
            motion_detected=True,
            epoch=now + i,
        )

    history = analyzer.get_history(window_seconds=60, now_epoch=now + 5)
    assert len(history) == 5
    assert history[0]["motion_energy"] == 0.0
    assert history[-1]["motion_energy"] == 40.0


def test_rolling_history_respects_max_capacity():
    """Verify bounded deque drops oldest samples when exceeding max_samples."""
    ana = TemporalActivityAnalyzer(camera_id="CAM_BOUNDED", max_samples=20)
    for i in range(50):
        ana.add_sample(
            motion_percentage=1.0,
            motion_energy=float(i),
            motion_intensity="Low",
            contour_count=1,
            motion_detected=True,
            epoch=1000.0 + i,
        )

    history = ana.get_history(window_seconds=100, now_epoch=1050.0)
    assert len(history) == 20
    # Oldest sample should be 30, newest should be 49
    assert history[0]["motion_energy"] == 30.0
    assert history[-1]["motion_energy"] == 49.0


def test_moving_averages_calculation(analyzer):
    """Verify moving averages across 5s, 15s, 30s, and 60s windows."""
    # Add samples at 1-second intervals from t=100 to t=160
    base = 100.0
    for i in range(60):
        # 10 energy in first 30s, 30 energy in last 30s
        e = 10.0 if i < 30 else 30.0
        analyzer.add_sample(
            motion_percentage=1.0,
            motion_energy=e,
            motion_intensity="Low" if e == 10.0 else "Moderate",
            contour_count=1,
            motion_detected=True,
            epoch=base + i,
        )

    now = base + 59.0
    ma = analyzer.get_moving_averages(now_epoch=now)

    # In last 5 seconds (i=55..59), all energies are 30.0
    assert ma["ma_5s"] == 30.0
    # In last 15 seconds (i=45..59), all energies are 30.0
    assert ma["ma_15s"] == 30.0
    # In last 60 seconds (i=0..59), half 10.0, half 30.0 -> average 20.0
    assert 19.5 <= ma["ma_60s"] <= 20.5


def test_activity_trend_increasing(analyzer):
    """Verify INCREASING trend when recent 5s activity jumps significantly above 15s baseline."""
    base = 200.0
    # 10 seconds of low baseline (5.0 energy, t = 200..209)
    for i in range(20):
        analyzer.add_sample(
            motion_percentage=0.5,
            motion_energy=5.0,
            motion_intensity="Minimal",
            contour_count=0,
            motion_detected=False,
            epoch=base + i * 0.5,
        )

    # 5 seconds of high activity (35.0 energy, t = 210..215)
    for i in range(10):
        analyzer.add_sample(
            motion_percentage=5.0,
            motion_energy=35.0,
            motion_intensity="Moderate",
            contour_count=2,
            motion_detected=True,
            epoch=base + 10.0 + i * 0.5,
        )

    now = base + 15.0
    trend = analyzer.get_activity_trend(now_epoch=now)
    assert trend == "INCREASING"


def test_activity_trend_decreasing(analyzer):
    """Verify DECREASING trend when activity abruptly drops below 15s baseline."""
    base = 300.0
    # 10 seconds of high baseline (40.0 energy, t = 300..309)
    for i in range(20):
        analyzer.add_sample(
            motion_percentage=6.0,
            motion_energy=40.0,
            motion_intensity="Moderate",
            contour_count=3,
            motion_detected=True,
            epoch=base + i * 0.5,
        )

    # 5 seconds of quiet (0.0 energy, t = 310..315)
    for i in range(10):
        analyzer.add_sample(
            motion_percentage=0.0,
            motion_energy=0.0,
            motion_intensity="Minimal",
            contour_count=0,
            motion_detected=False,
            epoch=base + 10.0 + i * 0.5,
        )

    now = base + 15.0
    trend = analyzer.get_activity_trend(now_epoch=now)
    assert trend == "DECREASING"


def test_activity_trend_stable(analyzer):
    """Verify STABLE trend under steady activity levels."""
    base = 400.0
    for i in range(25):
        analyzer.add_sample(
            motion_percentage=2.0,
            motion_energy=15.0 + (i % 2) * 0.5,
            motion_intensity="Low",
            contour_count=1,
            motion_detected=True,
            epoch=base + i * 0.2,
        )

    now = base + 5.0
    trend = analyzer.get_activity_trend(now_epoch=now)
    assert trend == "STABLE"


def test_activity_trend_insufficient_data(analyzer):
    """Verify INSUFFICIENT_DATA when history buffer has fewer than 10 samples."""
    for i in range(5):
        analyzer.add_sample(
            motion_percentage=1.0,
            motion_energy=10.0,
            motion_intensity="Low",
            contour_count=1,
            motion_detected=True,
            epoch=100.0 + i,
        )
    assert analyzer.get_activity_trend() == "INSUFFICIENT_DATA"


def test_continuous_motion_duration(analyzer):
    """Verify continuous motion duration accumulates during movement and resets on quiet."""
    base = 500.0
    # 5 active seconds
    for i in range(5):
        analyzer.add_sample(
            motion_percentage=2.0,
            motion_energy=20.0,
            motion_intensity="Low",
            contour_count=1,
            motion_detected=True,
            epoch=base + i,
        )
    dur_active = analyzer.get_duration_metrics(now_epoch=base + 4)["continuous_motion_duration"]
    assert dur_active == 4.0

    # Inactive sample: duration must reset to 0.0
    analyzer.add_sample(
        motion_percentage=0.0,
        motion_energy=0.0,
        motion_intensity="Minimal",
        contour_count=0,
        motion_detected=False,
        epoch=base + 5,
    )
    dur_quiet = analyzer.get_duration_metrics(now_epoch=base + 5)["continuous_motion_duration"]
    assert dur_quiet == 0.0


def test_motion_state_transitions(analyzer):
    """Verify that transitions between active and inactive states are accurately counted."""
    base = 600.0
    epochs = [base + i for i in range(10)]

    # Sequence: Active -> Active -> Inactive -> Active -> Active -> Inactive
    analyzer.add_sample(2.0, 15.0, "Low", 1, True, epoch=epochs[0])   # Transition 1 (Inactive -> Active)
    analyzer.add_sample(2.0, 15.0, "Low", 1, True, epoch=epochs[1])
    analyzer.add_sample(0.0, 0.0, "Minimal", 0, False, epoch=epochs[2]) # Transition 2 (Active -> Inactive)
    analyzer.add_sample(2.0, 18.0, "Low", 1, True, epoch=epochs[3])   # Transition 3 (Inactive -> Active)
    analyzer.add_sample(2.0, 18.0, "Low", 1, True, epoch=epochs[4])
    analyzer.add_sample(0.0, 0.0, "Minimal", 0, False, epoch=epochs[5]) # Transition 4 (Active -> Inactive)

    metrics = analyzer.get_duration_metrics(now_epoch=epochs[5])
    assert metrics["state_transitions"] == 4


def test_empty_history_handling(analyzer):
    """Verify safe defaults for moving averages, duration, and variability on empty history."""
    ma = analyzer.get_moving_averages()
    assert ma["ma_5s"] == 0.0
    assert ma["ma_60s"] == 0.0

    dur = analyzer.get_duration_metrics()
    assert dur["continuous_motion_duration"] == 0.0
    assert dur["active_time_60s"] == 0.0
    assert dur["state_transitions"] == 0

    var = analyzer.get_variability()
    assert var["mean_energy"] == 0.0
    assert var["std_energy"] == 0.0
    assert var["min_energy"] == 0.0
    assert var["max_energy"] == 0.0
    assert var["energy_range"] == 0.0

    summary = analyzer.get_activity_summary()
    assert summary["activity_trend"] == "INSUFFICIENT_DATA"
    assert summary["current_energy"] == 0.0


def test_camera_histories_independence():
    """Verify that multiple camera analyzers do not share state or leak samples."""
    cam1 = TemporalActivityAnalyzer(camera_id="CAM_01")
    cam2 = TemporalActivityAnalyzer(camera_id="CAM_02")

    cam1.add_sample(5.0, 40.0, "Moderate", 2, True, epoch=100.0)
    cam2.add_sample(0.0, 0.0, "Minimal", 0, False, epoch=100.0)

    h1 = cam1.get_history(60, now_epoch=100.0)
    h2 = cam2.get_history(60, now_epoch=100.0)

    assert len(h1) == 1 and h1[0]["motion_energy"] == 40.0
    assert len(h2) == 1 and h2[0]["motion_energy"] == 0.0

    cam1.reset()
    assert len(cam1.get_history(60, now_epoch=100.0)) == 0
    assert len(cam2.get_history(60, now_epoch=100.0)) == 1


def test_variability_statistics(analyzer):
    """Verify mean, std deviation, min, max, and range calculations."""
    base = 700.0
    energies = [10.0, 20.0, 30.0, 40.0, 50.0]
    for i, e in enumerate(energies):
        analyzer.add_sample(
            motion_percentage=1.0,
            motion_energy=e,
            motion_intensity="Low",
            contour_count=1,
            motion_detected=True,
            epoch=base + i,
        )

    var = analyzer.get_variability(now_epoch=base + 5.0)
    assert var["mean_energy"] == 30.0
    assert var["min_energy"] == 10.0
    assert var["max_energy"] == 50.0
    assert var["energy_range"] == 40.0
    assert 14.0 < var["std_energy"] < 14.2
