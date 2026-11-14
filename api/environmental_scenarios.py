"""
api/environmental_scenarios.py
==============================
Stage 12.3.6: Environmental Scenario Generator & Frame Perturbation Engine

Provides deterministic, reproducible frame perturbation under 10 environmental conditions:
  1. SUDDEN_ILLUMINATION_CHANGE
  2. GRADUAL_LIGHTING_CHANGE
  3. LOW_LIGHT_CONDITIONS
  4. CAMERA_VIBRATION
  5. BACKGROUND_MOVEMENT
  6. RAIN_LIKE_DISTURBANCE
  7. REPEATED_MOTION_BURSTS
  8. FRAME_DROP_FEED_INTERRUPTION
  9. COMPRESSION_DEGRADATION
  10. MIXED_CONDITIONS

All perturbations operate strictly in-memory on frame arrays using fixed random seeds.
Never modifies or overwrites source video files.
"""

from __future__ import annotations

import dataclasses
import enum
import math
from typing import Any, Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np


class EnvironmentalScenarioType(str, enum.Enum):
    """Enumeration of the 10 supported environmental scenario perturbations."""
    SUDDEN_ILLUMINATION_CHANGE = "SUDDEN_ILLUMINATION_CHANGE"
    GRADUAL_LIGHTING_CHANGE = "GRADUAL_LIGHTING_CHANGE"
    LOW_LIGHT_CONDITIONS = "LOW_LIGHT_CONDITIONS"
    CAMERA_VIBRATION = "CAMERA_VIBRATION"
    BACKGROUND_MOVEMENT = "BACKGROUND_MOVEMENT"
    RAIN_LIKE_DISTURBANCE = "RAIN_LIKE_DISTURBANCE"
    REPEATED_MOTION_BURSTS = "REPEATED_MOTION_BURSTS"
    FRAME_DROP_FEED_INTERRUPTION = "FRAME_DROP_FEED_INTERRUPTION"
    COMPRESSION_DEGRADATION = "COMPRESSION_DEGRADATION"
    MIXED_CONDITIONS = "MIXED_CONDITIONS"


@dataclasses.dataclass
class EnvironmentalScenarioConfig:
    """Configurable execution parameters for an environmental scenario run."""
    scenario_type: EnvironmentalScenarioType
    name: str
    description: str
    category: str
    intensity: float = 1.0           # Perturbation intensity scale (0.1 - 2.0)
    duration_frames: int = 60         # Total duration in frames
    perturbation_start: int = 15      # Frame index where perturbation begins
    perturbation_duration: int = 30   # Length of perturbation window in frames
    seed: int = 42                   # Random seed for exact reproducibility
    has_injected_true_activity: bool = False # True if a real target movement is present
    params: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_type": self.scenario_type.value,
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "intensity": float(self.intensity),
            "duration_frames": int(self.duration_frames),
            "perturbation_start": int(self.perturbation_start),
            "perturbation_duration": int(self.perturbation_duration),
            "seed": int(self.seed),
            "has_injected_true_activity": bool(self.has_injected_true_activity),
            "params": self.params,
        }


def get_default_scenario_configs() -> List[EnvironmentalScenarioConfig]:
    """Returns definitions for all 10 environmental scenarios."""
    return [
        EnvironmentalScenarioConfig(
            scenario_type=EnvironmentalScenarioType.SUDDEN_ILLUMINATION_CHANGE,
            name="Sudden Illumination Change",
            description="Sudden global brightness step-change (+60 units) simulating spotlight flash or abrupt sunlight emergence.",
            category="Lighting Perturbation",
            intensity=1.0,
            duration_frames=70,
            perturbation_start=20,
            perturbation_duration=25,
            params={"brightness_delta": 65},
        ),
        EnvironmentalScenarioConfig(
            scenario_type=EnvironmentalScenarioType.GRADUAL_LIGHTING_CHANGE,
            name="Gradual Lighting Transition",
            description="Smooth sinusoidal brightness shift over 60 frames simulating dawn/dusk transitions or cloud cover transit.",
            category="Lighting Perturbation",
            intensity=1.0,
            duration_frames=80,
            perturbation_start=10,
            perturbation_duration=60,
            params={"max_delta": 45},
        ),
        EnvironmentalScenarioConfig(
            scenario_type=EnvironmentalScenarioType.LOW_LIGHT_CONDITIONS,
            name="Low-Light & High Sensor Gain",
            description="Attenuated illumination (0.35x) with elevated Gaussian sensor noise grain and reduced contrast.",
            category="Noise & Degradation",
            intensity=1.0,
            duration_frames=60,
            perturbation_start=10,
            perturbation_duration=45,
            params={"brightness_factor": 0.35, "noise_sigma": 18},
        ),
        EnvironmentalScenarioConfig(
            scenario_type=EnvironmentalScenarioType.CAMERA_VIBRATION,
            name="Camera Vibration & Shake",
            description="Pseudo-random 2D affine frame translation (dx, dy in [-5, 5]px) simulating wind-induced camera pole sway.",
            category="Mechanical Disturbance",
            intensity=1.0,
            duration_frames=60,
            perturbation_start=15,
            perturbation_duration=35,
            params={"max_jitter_px": 5.0},
        ),
        EnvironmentalScenarioConfig(
            scenario_type=EnvironmentalScenarioType.BACKGROUND_MOVEMENT,
            name="Continuous Background Movement",
            description="Persistent localized periodic foliage/tree swaying oscillation in a sub-region of the surveillance frame.",
            category="Environmental Noise",
            intensity=1.0,
            duration_frames=70,
            perturbation_start=15,
            perturbation_duration=45,
            params={"region": [0.65, 0.25, 0.3, 0.45], "amplitude_px": 6.0},
        ),
        EnvironmentalScenarioConfig(
            scenario_type=EnvironmentalScenarioType.RAIN_LIKE_DISTURBANCE,
            name="Rain-Like Streak Disturbance",
            description="Semi-transparent angled streak overlay simulating heavy precipitation noise (strictly synthetic perturbation).",
            category="Environmental Noise",
            intensity=1.0,
            duration_frames=60,
            perturbation_start=15,
            perturbation_duration=35,
            params={"streak_count": 140, "streak_length": 22, "alpha": 0.35},
        ),
        EnvironmentalScenarioConfig(
            scenario_type=EnvironmentalScenarioType.REPEATED_MOTION_BURSTS,
            name="Repeated Motion Bursts",
            description="Periodic moving target bursts (5-frame pulses every 15 frames) testing event deduplication and persistence.",
            category="Temporal Validation",
            intensity=1.0,
            duration_frames=80,
            perturbation_start=10,
            perturbation_duration=60,
            has_injected_true_activity=True,
            params={"burst_interval": 18, "burst_duration": 5},
        ),
        EnvironmentalScenarioConfig(
            scenario_type=EnvironmentalScenarioType.FRAME_DROP_FEED_INTERRUPTION,
            name="Frame Drop & Feed Interruption",
            description="Simulated dropped frames (freeze), latency spikes, and temporary 2.0-second stream transmission blackout.",
            category="Feed Telemetry",
            intensity=1.0,
            duration_frames=70,
            perturbation_start=20,
            perturbation_duration=30,
            params={"drop_window": [20, 32], "interruption_window": [42, 54]},
        ),
        EnvironmentalScenarioConfig(
            scenario_type=EnvironmentalScenarioType.COMPRESSION_DEGRADATION,
            name="Compression & Image Quality Degradation",
            description="Severe lossy JPEG re-compression (quality=12) generating macroblocking and edge ringing artifacts.",
            category="Noise & Degradation",
            intensity=1.0,
            duration_frames=60,
            perturbation_start=15,
            perturbation_duration=35,
            params={"jpeg_quality": 12},
        ),
        EnvironmentalScenarioConfig(
            scenario_type=EnvironmentalScenarioType.MIXED_CONDITIONS,
            name="Mixed Environmental Disturbance",
            description="Composite perturbation combining low-light attenuation, camera pole vibration, and rain-like streaks.",
            category="Compound Perturbation",
            intensity=1.0,
            duration_frames=70,
            perturbation_start=15,
            perturbation_duration=40,
            params={"brightness_factor": 0.45, "noise_sigma": 14, "max_jitter_px": 4.0, "streak_count": 90},
        ),
    ]


class EnvironmentalScenarioGenerator:
    """
    Applies controlled, reproducible video frame perturbations using deterministic RNG seeds.
    All operations create copies and leave original input buffers intact.
    """

    @staticmethod
    def create_synthetic_surveillance_scene(
        width: int = 640,
        height: int = 360,
        num_frames: int = 60,
        add_true_target: bool = False,
        seed: int = 42,
    ) -> List[np.ndarray]:
        """
        Generates a clean synthetic border surveillance video sequence in-memory:
        Sky gradient, desert/ground plane, security fence, watch post tower, and optional moving target.
        """
        frames: List[np.ndarray] = []
        rng = np.random.RandomState(seed)

        # Static background creation
        bg = np.zeros((height, width, 3), dtype=np.uint8)

        # 1. Sky gradient (top 45%)
        sky_h = int(height * 0.45)
        for y in range(sky_h):
            ratio = y / max(1, sky_h)
            # Dusk/sky gradient: dark slate blue to dusty amber
            r = int(30 + 40 * ratio)
            g = int(35 + 45 * ratio)
            b = int(60 + 20 * ratio)
            bg[y, :] = (b, g, r)

        # 2. Ground plane (bottom 55%)
        for y in range(sky_h, height):
            ratio = (y - sky_h) / max(1, height - sky_h)
            r = int(50 + 25 * ratio)
            g = int(45 + 20 * ratio)
            b = int(35 + 15 * ratio)
            bg[y, :] = (b, g, r)

        # 3. Structural elements: Perimeter Watch Tower & Border Fence
        # Tower legs and cabin
        cv2.rectangle(bg, (width - 120, sky_h - 60), (width - 60, sky_h + 80), (70, 75, 80), -1)
        cv2.rectangle(bg, (width - 130, sky_h - 75), (width - 50, sky_h - 60), (90, 95, 100), -1)
        # Antenna
        cv2.line(bg, (width - 90, sky_h - 75), (width - 90, sky_h - 110), (120, 125, 130), 2)

        # Border Fence posts
        for x_post in range(20, width, 50):
            cv2.line(bg, (x_post, sky_h - 15), (x_post, sky_h + 60), (55, 60, 65), 2)
        # Horizontal wire strands
        for y_wire in range(sky_h - 10, sky_h + 55, 15):
            cv2.line(bg, (0, y_wire), (width, y_wire), (45, 50, 55), 1)

        # Add slight static grain
        base_noise = rng.normal(0, 1.5, bg.shape).astype(np.float32)
        bg = np.clip(bg.astype(np.float32) + base_noise, 0, 255).astype(np.uint8)

        # Generate frames
        target_w, target_h = 24, 40
        speed_x = (width * 0.5) / max(1, num_frames)

        for i in range(num_frames):
            frame = bg.copy()
            # If true moving target requested: draw moving intruder box
            if add_true_target:
                tx = int(50 + i * speed_x)
                ty = int(sky_h + 10)
                if tx + target_w < width:
                    cv2.rectangle(frame, (tx, ty), (tx + target_w, ty + target_h), (25, 25, 25), -1)
                    cv2.circle(frame, (tx + target_w // 2, ty - 6), 6, (30, 30, 30), -1)
            frames.append(frame)

        return frames

    @staticmethod
    def apply_sudden_illumination(
        frame: np.ndarray,
        frame_idx: int,
        start_frame: int,
        duration: int,
        brightness_delta: int = 65,
    ) -> Tuple[np.ndarray, bool]:
        """Applies a sudden global brightness step change for a specified frame window."""
        is_active = (start_frame <= frame_idx < start_frame + duration)
        if not is_active:
            return frame.copy(), False

        # Apply global brightness offset
        perturbed = cv2.convertScaleAbs(frame, alpha=1.0, beta=brightness_delta)
        return perturbed, True

    @staticmethod
    def apply_gradual_lighting(
        frame: np.ndarray,
        frame_idx: int,
        start_frame: int,
        duration: int,
        max_delta: int = 45,
    ) -> Tuple[np.ndarray, bool]:
        """Applies a smooth sinusoidal brightness transition over time."""
        is_active = (start_frame <= frame_idx < start_frame + duration)
        if not is_active:
            return frame.copy(), False

        progress = (frame_idx - start_frame) / max(1, duration)
        # Sinusoidal ramp: 0 -> max_delta -> 0
        delta = float(max_delta * math.sin(progress * math.pi))
        perturbed = cv2.convertScaleAbs(frame, alpha=1.0, beta=delta)
        return perturbed, True

    @staticmethod
    def apply_low_light(
        frame: np.ndarray,
        frame_idx: int,
        start_frame: int,
        duration: int,
        brightness_factor: float = 0.35,
        noise_sigma: float = 18.0,
        seed: int = 42,
    ) -> Tuple[np.ndarray, bool]:
        """Simulates nighttime / low-light conditions with sensor gain noise."""
        is_active = (start_frame <= frame_idx < start_frame + duration)
        if not is_active:
            return frame.copy(), False

        # Scale luminance down
        scaled = cv2.convertScaleAbs(frame, alpha=brightness_factor, beta=-5)

        # Add Gaussian sensor gain noise with fixed seed per frame
        rng = np.random.RandomState(seed + frame_idx * 17)
        noise = rng.normal(0, noise_sigma, frame.shape).astype(np.float32)
        noisy = np.clip(scaled.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return noisy, True

    @staticmethod
    def apply_camera_vibration(
        frame: np.ndarray,
        frame_idx: int,
        start_frame: int,
        duration: int,
        max_jitter_px: float = 5.0,
        seed: int = 42,
    ) -> Tuple[np.ndarray, bool]:
        """Simulates wind-induced camera pole vibration via 2D affine frame translation."""
        is_active = (start_frame <= frame_idx < start_frame + duration)
        if not is_active:
            return frame.copy(), False

        rng = np.random.RandomState(seed + frame_idx * 23)
        dx = float(rng.uniform(-max_jitter_px, max_jitter_px))
        dy = float(rng.uniform(-max_jitter_px * 0.7, max_jitter_px * 0.7))

        h, w = frame.shape[:2]
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        warped = cv2.warpAffine(frame, m, (w, h), borderMode=cv2.BORDER_REFLECT)
        return warped, True

    @staticmethod
    def apply_background_movement(
        frame: np.ndarray,
        frame_idx: int,
        start_frame: int,
        duration: int,
        region: List[float],
        amplitude_px: float = 6.0,
        seed: int = 42,
    ) -> Tuple[np.ndarray, bool]:
        """Simulates repetitive foliage / tree branch swaying in a sub-region of the frame."""
        is_active = (start_frame <= frame_idx < start_frame + duration)
        if not is_active:
            return frame.copy(), False

        h, w = frame.shape[:2]
        rx, ry, rw, rh = region
        x1 = max(0, int(rx * w))
        y1 = max(0, int(ry * h))
        x2 = min(w, int((rx + rw) * w))
        y2 = min(h, int((ry + rh) * h))

        if x2 <= x1 or y2 <= y1:
            return frame.copy(), False

        # Oscillating wave shift in sub-region
        shift = float(amplitude_px * math.sin(frame_idx * 0.45))
        roi = frame[y1:y2, x1:x2].copy()
        sub_h, sub_w = roi.shape[:2]

        m = np.float32([[1, 0, shift], [0, 1, 0]])
        warped_roi = cv2.warpAffine(roi, m, (sub_w, sub_h), borderMode=cv2.BORDER_REFLECT)

        perturbed = frame.copy()
        # Smooth alpha blend at borders
        perturbed[y1:y2, x1:x2] = cv2.addWeighted(roi, 0.2, warped_roi, 0.8, 0)
        return perturbed, True

    @staticmethod
    def apply_rain_like_disturbance(
        frame: np.ndarray,
        frame_idx: int,
        start_frame: int,
        duration: int,
        streak_count: int = 140,
        streak_length: int = 22,
        alpha: float = 0.35,
        seed: int = 42,
    ) -> Tuple[np.ndarray, bool]:
        """
        Generates synthetic semi-transparent rain-like streaks across the image.
        NOTE: Clearly designated as synthetic mathematical perturbation, NOT meteorological simulation.
        """
        is_active = (start_frame <= frame_idx < start_frame + duration)
        if not is_active:
            return frame.copy(), False

        h, w = frame.shape[:2]
        overlay = np.zeros_like(frame)
        rng = np.random.RandomState(seed + frame_idx * 31)

        dx = int(streak_length * math.cos(math.radians(75)))
        dy = int(streak_length * math.sin(math.radians(75)))

        for _ in range(streak_count):
            x = int(rng.randint(0, w))
            y = int(rng.randint(0, h))
            intensity = int(rng.randint(180, 245))
            cv2.line(overlay, (x, y), (x + dx, y + dy), (intensity, intensity, intensity), 1)

        perturbed = cv2.addWeighted(frame, 1.0, overlay, alpha, 0)
        return perturbed, True

    @staticmethod
    def apply_repeated_motion_bursts(
        frame: np.ndarray,
        frame_idx: int,
        burst_interval: int = 18,
        burst_duration: int = 5,
        seed: int = 42,
    ) -> Tuple[np.ndarray, bool]:
        """Injects periodic moving patches with intervening rest periods."""
        cycle_idx = frame_idx % burst_interval
        is_burst = (cycle_idx < burst_duration)
        if not is_burst:
            return frame.copy(), False

        h, w = frame.shape[:2]
        rng = np.random.RandomState(seed + (frame_idx // burst_interval) * 11)

        # Location based on pulse number
        pulse_no = frame_idx // burst_interval
        bx = int(80 + (pulse_no * 60) % (w - 100) + cycle_idx * 4)
        by = int(h * 0.55 + (pulse_no * 30) % (h * 0.25))

        perturbed = frame.copy()
        cv2.rectangle(perturbed, (bx, by), (bx + 28, by + 45), (15, 15, 15), -1)
        return perturbed, True

    @staticmethod
    def apply_frame_drop_interruption(
        frame: np.ndarray,
        frame_idx: int,
        last_good_frame: Optional[np.ndarray],
        drop_window: List[int],
        interruption_window: List[int],
    ) -> Tuple[np.ndarray, bool, bool, float]:
        """
        Simulates missing frames (repetition), transmission latency, or stream blackout.
        Returns: (frame, is_dropped, is_interrupted, simulated_delay_sec)
        """
        is_interrupted = (interruption_window[0] <= frame_idx < interruption_window[1])
        if is_interrupted:
            # Complete blackout or zero bytes
            blackout = np.zeros_like(frame)
            return blackout, True, True, 2.5

        is_dropped = (drop_window[0] <= frame_idx < drop_window[1])
        if is_dropped:
            # Frozen frame: repeat previous frame with delivery lag
            frozen = last_good_frame.copy() if last_good_frame is not None else frame.copy()
            return frozen, True, False, 1.8

        return frame.copy(), False, False, 0.0

    @staticmethod
    def apply_compression_degradation(
        frame: np.ndarray,
        frame_idx: int,
        start_frame: int,
        duration: int,
        jpeg_quality: int = 12,
    ) -> Tuple[np.ndarray, bool]:
        """Applies severe lossy JPEG compression and decompression to induce macroblocking."""
        is_active = (start_frame <= frame_idx < start_frame + duration)
        if not is_active:
            return frame.copy(), False

        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), max(5, min(95, jpeg_quality))]
        success, encoded = cv2.imencode(".jpg", frame, encode_param)
        if not success:
            return frame.copy(), False
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return decoded, True

    @classmethod
    def perturb_frame(
        cls,
        frame: np.ndarray,
        frame_idx: int,
        config: EnvironmentalScenarioConfig,
        last_good_frame: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Dispatches perturbation based on scenario type and configuration.
        Returns (perturbed_frame, metadata).
        """
        stype = config.scenario_type
        meta: Dict[str, Any] = {
            "scenario_type": stype.value,
            "frame_idx": frame_idx,
            "is_perturbed": False,
            "perturbation_active": False,
        }

        s_start = config.perturbation_start
        s_dur = config.perturbation_duration
        p = config.params

        if stype == EnvironmentalScenarioType.SUDDEN_ILLUMINATION_CHANGE:
            b_delta = int(p.get("brightness_delta", 65) * config.intensity)
            out_f, active = cls.apply_sudden_illumination(frame, frame_idx, s_start, s_dur, b_delta)
            meta["perturbation_active"] = active

        elif stype == EnvironmentalScenarioType.GRADUAL_LIGHTING_CHANGE:
            max_d = int(p.get("max_delta", 45) * config.intensity)
            out_f, active = cls.apply_gradual_lighting(frame, frame_idx, s_start, s_dur, max_d)
            meta["perturbation_active"] = active

        elif stype == EnvironmentalScenarioType.LOW_LIGHT_CONDITIONS:
            bf = float(p.get("brightness_factor", 0.35))
            sigma = float(p.get("noise_sigma", 18.0) * config.intensity)
            out_f, active = cls.apply_low_light(frame, frame_idx, s_start, s_dur, bf, sigma, config.seed)
            meta["perturbation_active"] = active

        elif stype == EnvironmentalScenarioType.CAMERA_VIBRATION:
            jitter = float(p.get("max_jitter_px", 5.0) * config.intensity)
            out_f, active = cls.apply_camera_vibration(frame, frame_idx, s_start, s_dur, jitter, config.seed)
            meta["perturbation_active"] = active

        elif stype == EnvironmentalScenarioType.BACKGROUND_MOVEMENT:
            reg = p.get("region", [0.65, 0.25, 0.3, 0.45])
            amp = float(p.get("amplitude_px", 6.0) * config.intensity)
            out_f, active = cls.apply_background_movement(frame, frame_idx, s_start, s_dur, reg, amp, config.seed)
            meta["perturbation_active"] = active

        elif stype == EnvironmentalScenarioType.RAIN_LIKE_DISTURBANCE:
            count = int(p.get("streak_count", 140) * config.intensity)
            length = int(p.get("streak_length", 22))
            alpha = float(p.get("alpha", 0.35))
            out_f, active = cls.apply_rain_like_disturbance(frame, frame_idx, s_start, s_dur, count, length, alpha, config.seed)
            meta["perturbation_active"] = active

        elif stype == EnvironmentalScenarioType.REPEATED_MOTION_BURSTS:
            interv = int(p.get("burst_interval", 18))
            dur = int(p.get("burst_duration", 5))
            out_f, active = cls.apply_repeated_motion_bursts(frame, frame_idx, interv, dur, config.seed)
            meta["perturbation_active"] = active

        elif stype == EnvironmentalScenarioType.FRAME_DROP_FEED_INTERRUPTION:
            drop_win = p.get("drop_window", [20, 32])
            int_win = p.get("interruption_window", [42, 54])
            out_f, is_drop, is_int, delay = cls.apply_frame_drop_interruption(frame, frame_idx, last_good_frame, drop_win, int_win)
            meta["perturbation_active"] = (is_drop or is_int)
            meta["is_dropped"] = is_drop
            meta["is_interrupted"] = is_int
            meta["simulated_delay_sec"] = delay

        elif stype == EnvironmentalScenarioType.COMPRESSION_DEGRADATION:
            quality = max(5, int(p.get("jpeg_quality", 12) / max(0.5, config.intensity)))
            out_f, active = cls.apply_compression_degradation(frame, frame_idx, s_start, s_dur, quality)
            meta["perturbation_active"] = active

        elif stype == EnvironmentalScenarioType.MIXED_CONDITIONS:
            active = (s_start <= frame_idx < s_start + s_dur)
            if active:
                bf = float(p.get("brightness_factor", 0.45))
                sigma = float(p.get("noise_sigma", 14.0) * config.intensity)
                jitter = float(p.get("max_jitter_px", 4.0) * config.intensity)
                count = int(p.get("streak_count", 90) * config.intensity)

                f1, _ = cls.apply_low_light(frame, frame_idx, s_start, s_dur, bf, sigma, config.seed)
                f2, _ = cls.apply_camera_vibration(f1, frame_idx, s_start, s_dur, jitter, config.seed)
                out_f, _ = cls.apply_rain_like_disturbance(f2, frame_idx, s_start, s_dur, count, 18, 0.3, config.seed)
            else:
                out_f = frame.copy()
            meta["perturbation_active"] = active

        else:
            out_f = frame.copy()

        meta["is_perturbed"] = meta["perturbation_active"]
        return out_f, meta

