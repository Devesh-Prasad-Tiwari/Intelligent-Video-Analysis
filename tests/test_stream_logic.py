"""
tests/test_stream_logic.py
==========================
Unit tests for RingBuffer, AlertCooldown, and WindowOverlapManager
"""

import pytest
from api.stream_buffer import (
    RingBuffer,
    AlertCooldown,
    WindowOverlapManager,
    ConsecutiveAlertManager,
    LiveFrameBuffer,
    AdaptiveStrideManager,
)


def test_ring_buffer_basic():
    buf = RingBuffer[int](capacity=3)
    assert len(buf) == 0
    assert not buf.is_full()

    buf.append(1)
    buf.append(2)
    assert len(buf) == 2
    assert buf.get_all() == [1, 2]

    buf.append(3)
    assert len(buf) == 3
    assert buf.is_full()
    assert buf.get_all() == [1, 2, 3]

    # Overflow overwrites oldest
    buf.append(4)
    assert len(buf) == 3
    assert buf.get_all() == [2, 3, 4]
    assert buf[0] == 2
    assert buf[2] == 4

    # Pop oldest
    oldest = buf.pop_oldest()
    assert oldest == 2
    assert len(buf) == 2
    assert buf.get_all() == [3, 4]

    buf.clear()
    assert len(buf) == 0


def test_ring_buffer_invalid_capacity():
    with pytest.raises(ValueError):
        RingBuffer(capacity=0)
    with pytest.raises(ValueError):
        RingBuffer(capacity=-5)


def test_alert_cooldown():
    cd = AlertCooldown(cooldown_seconds=8.0)
    assert cd.last_alert_time is None
    assert cd.remaining_cooldown(0.0) == 0.0

    # First trigger at t=0s should succeed
    assert cd.trigger(current_time_sec=0.0) is True
    assert cd.total_alerts_triggered == 1
    assert cd.total_alerts_suppressed == 0

    # Trigger at t=4s (inside 8s cooldown) should be suppressed
    assert cd.trigger(current_time_sec=4.0) is False
    assert cd.total_alerts_triggered == 1
    assert cd.total_alerts_suppressed == 1
    assert cd.remaining_cooldown(4.0) == 4.0

    # Trigger at t=7.9s should still be suppressed
    assert cd.trigger(current_time_sec=7.9) is False
    assert cd.total_alerts_suppressed == 2

    # Trigger at t=8.1s should succeed
    assert cd.trigger(current_time_sec=8.1) is True
    assert cd.total_alerts_triggered == 2
    assert cd.total_alerts_suppressed == 2

    # Reset
    cd.reset()
    assert cd.last_alert_time is None
    assert cd.trigger(current_time_sec=8.5) is True


def test_window_overlap_manager():
    # 8s window, 50% overlap (4s stride) at 30 fps
    mgr = WindowOverlapManager(window_sec=8.0, overlap_ratio=0.5)
    assert mgr.stride_sec == 4.0

    # 720 frames at 30 fps = 24.0 seconds
    # Windows: [0, 8s], [4, 12s], [8, 16s], [12, 20s], [16, 24s] -> 5 windows
    windows = mgr.generate_windows(total_frames=720, fps=30.0)
    assert len(windows) == 5

    # Check first window
    s_f, e_f, s_sec, e_sec = windows[0]
    assert s_f == 0
    assert e_f == 240
    assert s_sec == 0.0
    assert e_sec == 8.0

    # Check second window (50% overlap / 4s step)
    s_f2, e_f2, s_sec2, e_sec2 = windows[1]
    assert s_f2 == 120
    assert e_f2 == 360
    assert s_sec2 == 4.0
    assert e_sec2 == 12.0


def test_merge_overlapping_intervals():
    # Disjoint
    intervals = [(0.0, 8.0), (12.0, 20.0)]
    merged = WindowOverlapManager.merge_overlapping_intervals(intervals)
    assert merged == [(0.0, 8.0), (12.0, 20.0)]

    # Overlapping (50% overlap: [0, 8] and [4, 12])
    intervals2 = [(0.0, 8.0), (4.0, 12.0), (8.0, 16.0)]
    merged2 = WindowOverlapManager.merge_overlapping_intervals(intervals2)
    assert merged2 == [(0.0, 16.0)]

    # Adjacent within tolerance
    intervals3 = [(0.0, 5.0), (5.2, 10.0)]
    merged3 = WindowOverlapManager.merge_overlapping_intervals(intervals3, tolerance_sec=0.5)
    assert merged3 == [(0.0, 10.0)]

    # Empty
    assert WindowOverlapManager.merge_overlapping_intervals([]) == []


def test_consecutive_alert_manager():
    # 2 consecutive windows required, 60s cooldown
    cam = ConsecutiveAlertManager(consecutive_required=2, cooldown_seconds=60.0)

    # Window 1: Unusual (1st time) -> should NOT alert yet
    alert, reason = cam.record_window(timestamp_sec=0.0, is_unusual=True)
    assert alert is False
    assert "awaiting next window" in reason
    assert cam.consecutive_count == 1
    assert cam.total_alerts_fired == 0

    # Window 2: Unusual (2nd consecutive) -> SHOULD alert!
    alert, reason = cam.record_window(timestamp_sec=4.0, is_unusual=True)
    assert alert is True
    assert "confirmed" in reason
    assert cam.total_alerts_fired == 1
    assert cam.consecutive_count == 0
    assert cam.is_in_cooldown(timestamp_sec=10.0) is True

    # Window 3: Unusual at t=8s (during 60s cooldown) -> should be suppressed
    alert, reason = cam.record_window(timestamp_sec=8.0, is_unusual=True)
    assert alert is False
    assert "within 60s cooldown" in reason
    assert cam.total_alerts_suppressed == 1

    # Window 4: Normal window at t=65s (cooldown expired) -> reset
    alert, reason = cam.record_window(timestamp_sec=65.0, is_unusual=False)
    assert alert is False
    assert cam.consecutive_count == 0

    # Window 5: Unusual at t=69s (1st)
    alert, _ = cam.record_window(timestamp_sec=69.0, is_unusual=True)
    assert alert is False

    # Window 6: Normal at t=73s -> breaks consecutive streak!
    alert, _ = cam.record_window(timestamp_sec=73.0, is_unusual=False)
    assert alert is False
    assert cam.consecutive_count == 0

    # Window 7: Unusual at t=77s (1st again)
    alert, _ = cam.record_window(timestamp_sec=77.0, is_unusual=True)
    assert alert is False
    assert cam.consecutive_count == 1


def test_live_frame_buffer():
    buf = LiveFrameBuffer(buffer_seconds=30.0, max_fps=10.0)
    assert len(buf) == 0

    # Add 35 seconds of frames (at 1 frame per second: t=0..35)
    for t in range(36):
        buf.append(timestamp_sec=float(t), frame=f"frame_{t}")

    # Buffer keeps frames in [35 - 30, 35] -> t=5..35 (31 frames, 30s span)
    assert len(buf) == 31
    assert buf.current_buffer_duration() == 30.0

    # Window of latest 8s
    w8 = buf.get_window(duration_sec=8.0)
    assert len(w8) == 9  # t=27..35
    assert w8[-1][1] == "frame_35"

    # Clip of center t=20s (+- 5s -> t=15..25)
    clip = buf.get_clip_frames(center_time_sec=20.0, before_sec=5.0, after_sec=5.0)
    assert len(clip) == 11
    assert clip[0][0] == 15.0
    assert clip[-1][0] == 25.0


def test_adaptive_stride_manager():
    mgr = AdaptiveStrideManager(target_stride_sec=4.0, default_frames=8)
    assert mgr.current_stride_sec == 4.0
    assert mgr.current_frames == 8

    # Latency within stride (e.g. 1.2s) -> no change
    s, f, msg = mgr.record_latency(1.2)
    assert s == 4.0
    assert f == 8
    assert msg is None

    # Latency overload (4.5s > 4.0s) -> first reduce frames to 4
    s, f, msg = mgr.record_latency(4.5)
    assert s == 4.0
    assert f == 4
    assert "Reduced CLIP frames" in msg

    # Still overloaded at frames=4 (latency 4.8s > 4.0s) -> lengthen stride
    s, f, msg = mgr.record_latency(4.8)
    assert s > 4.0
    assert f == 4
    assert "Lengthened stride" in msg

    # Recovery (latency drops to 1.5s <= 2.4s) -> restore stride, then frames
    s, f, msg = mgr.record_latency(1.5)
    assert s == 4.0
    assert "Restored target stride" in msg

    s, f, msg = mgr.record_latency(1.5)
    assert f == 8
    assert "Restored CLIP frames" in msg

