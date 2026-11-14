"""
Tests for api/environmental_scenarios.py (Stage 12.3.6)
Verifies:
- 10 perturbation scenario definitions and configurations
- Reproducibility with fixed seeds
- In-memory synthetic scene generation
- Perturbation functions do not mutate input frames
"""

import numpy as np
import pytest

from api.environmental_scenarios import (
    EnvironmentalScenarioType,
    EnvironmentalScenarioConfig,
    EnvironmentalScenarioGenerator,
    get_default_scenario_configs,
)


def test_scenario_types_completeness():
    """Verify all 10 environmental perturbation scenarios are defined."""
    configs = get_default_scenario_configs()
    assert len(configs) == 10
    scenario_types = {cfg.scenario_type for cfg in configs}
    expected = {
        EnvironmentalScenarioType.SUDDEN_ILLUMINATION_CHANGE,
        EnvironmentalScenarioType.GRADUAL_LIGHTING_CHANGE,
        EnvironmentalScenarioType.LOW_LIGHT_CONDITIONS,
        EnvironmentalScenarioType.CAMERA_VIBRATION,
        EnvironmentalScenarioType.BACKGROUND_MOVEMENT,
        EnvironmentalScenarioType.RAIN_LIKE_DISTURBANCE,
        EnvironmentalScenarioType.REPEATED_MOTION_BURSTS,
        EnvironmentalScenarioType.FRAME_DROP_FEED_INTERRUPTION,
        EnvironmentalScenarioType.COMPRESSION_DEGRADATION,
        EnvironmentalScenarioType.MIXED_CONDITIONS,
    }
    assert scenario_types == expected


def test_synthetic_surveillance_scene_generator():
    """Verify in-memory synthetic frame generation."""
    frames = EnvironmentalScenarioGenerator.create_synthetic_surveillance_scene(
        width=320, height=240, num_frames=20, add_true_target=False, seed=42
    )
    assert len(frames) == 20
    assert frames[0].shape == (240, 320, 3)
    assert frames[0].dtype == np.uint8


def test_scenario_reproducibility_with_seed():
    """Verify identical seeds produce identical perturbed frames."""
    cfg1 = EnvironmentalScenarioConfig(
        scenario_type=EnvironmentalScenarioType.CAMERA_VIBRATION,
        name="Vibration 1",
        description="Test",
        category="mechanical",
        perturbation_start=5,
        perturbation_duration=10,
        intensity=0.6,
        seed=123,
    )
    cfg2 = EnvironmentalScenarioConfig(
        scenario_type=EnvironmentalScenarioType.CAMERA_VIBRATION,
        name="Vibration 2",
        description="Test",
        category="mechanical",
        perturbation_start=5,
        perturbation_duration=10,
        intensity=0.6,
        seed=123,
    )

    base = np.zeros((100, 100, 3), dtype=np.uint8)
    base[40:60, 40:60] = 200

    p1, _ = EnvironmentalScenarioGenerator.perturb_frame(base, 8, cfg1)
    p2, _ = EnvironmentalScenarioGenerator.perturb_frame(base, 8, cfg2)

    np.testing.assert_array_equal(p1, p2)


def test_perturbation_does_not_mutate_input_frame():
    """Verify frame perturbation creates a copy and never mutates original array."""
    base = np.full((100, 100, 3), 128, dtype=np.uint8)
    base_copy = base.copy()

    cfg = EnvironmentalScenarioConfig(
        scenario_type=EnvironmentalScenarioType.SUDDEN_ILLUMINATION_CHANGE,
        name="Flash",
        description="Flash",
        category="illumination",
        perturbation_start=0,
        perturbation_duration=5,
        intensity=0.8,
        seed=42,
    )

    perturbed, meta = EnvironmentalScenarioGenerator.perturb_frame(base, 2, cfg)
    assert meta["perturbation_active"] is True
    # Base array is completely unchanged
    np.testing.assert_array_equal(base, base_copy)
    # Perturbed frame has shifted values
    assert not np.array_equal(perturbed, base)


def test_all_10_perturbation_functions_execute_safely():
    """Verify each of the 10 perturbation types runs without error on dummy frames."""
    configs = get_default_scenario_configs()
    dummy = np.full((120, 160, 3), 100, dtype=np.uint8)

    for cfg in configs:
        # Test during active perturbation
        if cfg.scenario_type == EnvironmentalScenarioType.REPEATED_MOTION_BURSTS:
            active_frame = 2
            idle_frame = 10
        elif cfg.scenario_type == EnvironmentalScenarioType.FRAME_DROP_FEED_INTERRUPTION:
            active_frame = 25
            idle_frame = 5
        else:
            cfg.perturbation_start = 2
            cfg.perturbation_duration = 5
            active_frame = 4
            idle_frame = 0

        perturbed_active, meta_active = EnvironmentalScenarioGenerator.perturb_frame(dummy, active_frame, cfg, last_good_frame=dummy)
        assert perturbed_active.shape == dummy.shape
        assert meta_active["perturbation_active"] is True

        # Test outside perturbation window
        perturbed_idle, meta_idle = EnvironmentalScenarioGenerator.perturb_frame(dummy, idle_frame, cfg, last_good_frame=dummy)
        assert perturbed_idle.shape == dummy.shape
        assert meta_idle["perturbation_active"] is False
