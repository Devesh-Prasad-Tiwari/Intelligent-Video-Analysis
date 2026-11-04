"""
api/stream_buffer.py
====================
Stage 8 – Streaming Video Buffering, Cooldown Management & Interval Merging

Provides:
  - RingBuffer: Circular fixed-capacity buffer for streaming frames/windows.
  - AlertCooldown: Time-based suppression of redundant anomaly alerts.
  - WindowOverlapManager: Temporal sliding window generator & interval merger.
"""

from __future__ import annotations

import collections
from typing import Any, Generic, Iterator, List, Optional, Sequence, Tuple, TypeVar

T = TypeVar("T")


class RingBuffer(Generic[T]):
    """
    Circular fixed-capacity FIFO ring buffer.
    When full, new items overwrite the oldest item.
    """

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError(f"RingBuffer capacity must be positive, got {capacity}")
        self.capacity = capacity
        self._deque: collections.deque[T] = collections.deque(maxlen=capacity)

    def append(self, item: T) -> None:
        self._deque.append(item)

    def extend(self, items: Sequence[T]) -> None:
        self._deque.extend(items)

    def pop_oldest(self) -> T:
        if not self._deque:
            raise IndexError("pop_oldest from empty RingBuffer")
        return self._deque.popleft()

    def get_all(self) -> List[T]:
        return list(self._deque)

    def clear(self) -> None:
        self._deque.clear()

    def is_full(self) -> bool:
        return len(self._deque) == self.capacity

    def __len__(self) -> int:
        return len(self._deque)

    def __getitem__(self, index: int) -> T:
        return self._deque[index]

    def __iter__(self) -> Iterator[T]:
        return iter(self._deque)

    def __repr__(self) -> str:
        return f"RingBuffer(capacity={self.capacity}, size={len(self)})"


class AlertCooldown:
    """
    Cooldown manager to suppress duplicate alerts within a defined time window.
    """

    def __init__(self, cooldown_seconds: float = 8.0):
        if cooldown_seconds < 0:
            raise ValueError(f"Cooldown seconds must be non-negative, got {cooldown_seconds}")
        self.cooldown_seconds = cooldown_seconds
        self.last_alert_time: Optional[float] = None
        self.total_alerts_triggered: int = 0
        self.total_alerts_suppressed: int = 0

    def trigger(self, current_time_sec: float) -> bool:
        """
        Check if an alert is permitted at current_time_sec.
        If allowed, records the alert and returns True.
        If still in cooldown, returns False.
        """
        if self.last_alert_time is None or (current_time_sec - self.last_alert_time) >= self.cooldown_seconds:
            self.last_alert_time = current_time_sec
            self.total_alerts_triggered += 1
            return True
        else:
            self.total_alerts_suppressed += 1
            return False

    def remaining_cooldown(self, current_time_sec: float) -> float:
        """
        Returns seconds remaining in cooldown, or 0.0 if ready.
        """
        if self.last_alert_time is None:
            return 0.0
        elapsed = current_time_sec - self.last_alert_time
        return max(0.0, self.cooldown_seconds - elapsed)

    def reset(self) -> None:
        self.last_alert_time = None
        self.total_alerts_triggered = 0
        self.total_alerts_suppressed = 0


class WindowOverlapManager:
    """
    Manages temporal windowing with configurable duration and overlap ratio,
    as well as merging overlapping intervals.
    """

    def __init__(self, window_sec: float = 8.0, overlap_ratio: float = 0.5):
        if window_sec <= 0:
            raise ValueError(f"window_sec must be positive, got {window_sec}")
        if not (0.0 <= overlap_ratio < 1.0):
            raise ValueError(f"overlap_ratio must be in [0, 1), got {overlap_ratio}")
        self.window_sec = window_sec
        self.overlap_ratio = overlap_ratio
        self.stride_sec = window_sec * (1.0 - overlap_ratio)

    def generate_windows(
        self,
        total_frames: int,
        fps: float,
    ) -> List[Tuple[int, int, float, float]]:
        """
        Generate (start_frame, end_frame, start_sec, end_sec) for all windows.
        """
        if total_frames <= 0 or fps <= 0:
            return []

        win_frames = int(round(self.window_sec * fps))
        step_frames = max(1, int(round(self.stride_sec * fps)))

        if total_frames < win_frames:
            # Single truncated window or empty
            return [(0, total_frames, 0.0, total_frames / fps)]

        windows = []
        start_f = 0
        while start_f + win_frames <= total_frames:
            end_f = start_f + win_frames
            s_sec = start_f / fps
            e_sec = end_f / fps
            windows.append((start_f, end_f, round(s_sec, 3), round(e_sec, 3)))
            start_f += step_frames

        # If remaining tail exceeds half a window, include one final window to cover the end
        if windows and (total_frames - (windows[-1][0] + step_frames)) >= (win_frames // 2):
            final_start = max(0, total_frames - win_frames)
            if final_start > windows[-1][0]:
                windows.append((final_start, total_frames, round(final_start / fps, 3), round(total_frames / fps, 3)))

        return windows

    @staticmethod
    def merge_overlapping_intervals(
        intervals: Sequence[Tuple[float, float]],
        tolerance_sec: float = 0.5,
    ) -> List[Tuple[float, float]]:
        """
        Merge overlapping or adjacent intervals.
        tolerance_sec: maximum gap between intervals to consider them continuous.
        """
        if not intervals:
            return []

        sorted_ints = sorted(intervals, key=lambda x: (x[0], x[1]))
        merged: List[Tuple[float, float]] = []

        curr_start, curr_end = sorted_ints[0]
        for s, e in sorted_ints[1:]:
            if s <= curr_end + tolerance_sec:
                curr_end = max(curr_end, e)
            else:
                merged.append((round(curr_start, 3), round(curr_end, 3)))
                curr_start, curr_end = s, e

        merged.append((round(curr_start, 3), round(curr_end, 3)))
        return merged


class ConsecutiveAlertManager:
    """
    Manages alert triggering requiring 2 consecutive high-activity windows,
    with a mandatory 60-second cooldown after an alert fires.
    """

    def __init__(self, consecutive_required: int = 2, cooldown_seconds: float = 60.0):
        if consecutive_required <= 0:
            raise ValueError(f"consecutive_required must be >= 1, got {consecutive_required}")
        if cooldown_seconds < 0:
            raise ValueError(f"cooldown_seconds must be >= 0, got {cooldown_seconds}")

        self.consecutive_required = consecutive_required
        self.cooldown_seconds = cooldown_seconds
        self.consecutive_count: int = 0
        self.last_alert_time: Optional[float] = None
        self.total_alerts_fired: int = 0
        self.total_alerts_suppressed: int = 0

    def record_window(self, timestamp_sec: float, is_alert: bool = False, is_unusual: Optional[bool] = None) -> Tuple[bool, str]:
        """
        Record the activity status of a window at timestamp_sec.
        Supports is_alert (and is_unusual for backward compatibility).
        Returns:
            (should_alert: bool, reason: str)
        """
        if is_unusual is not None:
            is_alert = is_unusual
        # Check cooldown
        if self.last_alert_time is not None:
            elapsed = timestamp_sec - self.last_alert_time
            if elapsed < self.cooldown_seconds:
                remaining = self.cooldown_seconds - elapsed
                if is_alert:
                    self.total_alerts_suppressed += 1
                self.consecutive_count = 0  # reset consecutive counter during cooldown
                return False, f"Alert suppressed: within 60s cooldown ({remaining:.1f}s remaining)"

        if is_alert:
            self.consecutive_count += 1
            if self.consecutive_count >= self.consecutive_required:
                self.last_alert_time = timestamp_sec
                self.total_alerts_fired += 1
                self.consecutive_count = 0
                return True, f"Activity alert triggered: {self.consecutive_required} consecutive high-activity windows confirmed"
            else:
                return False, f"High activity (1 of {self.consecutive_required} required; awaiting next window)"
        else:
            self.consecutive_count = 0
            return False, "Normal activity"

    def is_in_cooldown(self, timestamp_sec: float) -> bool:
        if self.last_alert_time is None:
            return False
        return (timestamp_sec - self.last_alert_time) < self.cooldown_seconds

    def remaining_cooldown(self, timestamp_sec: float) -> float:
        if self.last_alert_time is None:
            return 0.0
        elapsed = timestamp_sec - self.last_alert_time
        return max(0.0, self.cooldown_seconds - elapsed)

    def reset(self) -> None:
        self.consecutive_count = 0
        self.last_alert_time = None
        self.total_alerts_fired = 0
        self.total_alerts_suppressed = 0


class LiveFrameBuffer:
    """
    Maintains a 30-second rolling ring buffer of video frames with timestamps.
    Used for on-demand window scoring and alert clip extraction (10s before to 10s after).
    """

    def __init__(self, buffer_seconds: float = 30.0, max_fps: float = 30.0):
        self.buffer_seconds = buffer_seconds
        self.max_fps = max_fps
        max_capacity = int(round(buffer_seconds * max_fps * 1.5))  # headroom
        self._buffer: collections.deque[Tuple[float, Any]] = collections.deque(maxlen=max_capacity)

    def append(self, timestamp_sec: float, frame: Any) -> None:
        """Add frame with timestamp to rolling buffer and prune frames older than buffer_seconds."""
        self._buffer.append((timestamp_sec, frame))
        cutoff = timestamp_sec - self.buffer_seconds
        while self._buffer and self._buffer[0][0] < cutoff:
            self._buffer.popleft()

    def get_window(self, duration_sec: float = 8.0) -> List[Tuple[float, Any]]:
        """Return frames within the latest duration_sec."""
        if not self._buffer:
            return []
        latest_t = self._buffer[-1][0]
        cutoff = latest_t - duration_sec
        return [item for item in self._buffer if item[0] >= cutoff]

    def get_clip_frames(
        self,
        center_time_sec: float,
        before_sec: float = 10.0,
        after_sec: float = 10.0,
    ) -> List[Tuple[float, Any]]:
        """Return frames spanning [center - before_sec, center + after_sec]."""
        start_t = center_time_sec - before_sec
        end_t = center_time_sec + after_sec
        return [item for item in self._buffer if start_t <= item[0] <= end_t]

    def current_buffer_duration(self) -> float:
        if len(self._buffer) < 2:
            return 0.0
        return self._buffer[-1][0] - self._buffer[0][0]

    def clear(self) -> None:
        self._buffer.clear()

    def __len__(self) -> int:
        return len(self._buffer)


class AdaptiveStrideManager:
    """
    Monitors measured per-window inference latency.
    If latency exceeds the 4.0s stride, adaptively reduces frames per window or lengthens stride.
    """

    def __init__(self, target_stride_sec: float = 4.0, default_frames: int = 8):
        self.target_stride_sec = target_stride_sec
        self.current_stride_sec = target_stride_sec
        self.default_frames = default_frames
        self.current_frames = default_frames
        self.last_adaptation_reason: Optional[str] = None
        self.adaptation_history: List[Dict[str, Any]] = []

    def record_latency(self, latency_sec: float) -> Tuple[float, int, Optional[str]]:
        """
        Record latency and adjust parameters if latency exceeds current stride.
        Returns:
            (current_stride_sec, current_frames, adaptation_msg)
        """
        msg = None
        if latency_sec > self.current_stride_sec:
            # Latency overload: first try reducing frames from 8 to 4
            if self.current_frames > 4:
                old_f = self.current_frames
                self.current_frames = 4
                msg = f"Overload: latency {latency_sec:.2f}s > stride {self.current_stride_sec:.1f}s. Reduced CLIP frames from {old_f} to {self.current_frames}."
            else:
                # If frames already reduced, lengthen stride
                old_s = self.current_stride_sec
                self.current_stride_sec = round(latency_sec * 1.2, 1)
                msg = f"Overload: latency {latency_sec:.2f}s exceeds stride. Lengthened stride from {old_s:.1f}s to {self.current_stride_sec:.1f}s."
            
            self.last_adaptation_reason = msg
            self.adaptation_history.append({"latency": latency_sec, "action": msg})
        elif latency_sec <= (self.target_stride_sec * 0.6):
            # Recovery: latency comfortably below target stride
            if self.current_stride_sec > self.target_stride_sec:
                old_s = self.current_stride_sec
                self.current_stride_sec = self.target_stride_sec
                msg = f"Recovery: latency {latency_sec:.2f}s. Restored target stride to {self.target_stride_sec:.1f}s."
            elif self.current_frames < self.default_frames:
                old_f = self.current_frames
                self.current_frames = self.default_frames
                msg = f"Recovery: latency {latency_sec:.2f}s. Restored CLIP frames to {self.default_frames}."

            if msg:
                self.last_adaptation_reason = msg
                self.adaptation_history.append({"latency": latency_sec, "action": msg})

        return self.current_stride_sec, self.current_frames, msg

