"""Synthetic tests for deterministic image policy recommendations."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from backend.data_loader.image_loader import ImageLoadResult, ImageMetadata
from backend.policy_engine.image_policy import ImagePolicyConfig, generate_image_policy
from backend.profiler.image_profiler import ImageProfilerConfig, profile_image


def make_profile(array):
    height, width = array.shape[:2]
    channels = 1 if array.ndim == 2 else array.shape[2]
    mode = "L" if array.ndim == 2 else ("RGBA" if channels == 4 else "RGB")
    result = ImageLoadResult(
        status="success", image=array,
        metadata=ImageMetadata("fixture.png", "PNG", mode, mode, width, height,
                               channels, str(array.dtype), array.dtype.itemsize * 8,
                               array.nbytes, mode.lower()),
    )
    return profile_image(result)


def by_operation(result):
    return {item.operation: item for item in result.recommendations}


def test_low_contrast_generates_evidence_backed_clahe_and_parameters():
    image = np.tile(np.arange(100, 111, dtype=np.uint8), (12, 1))
    profile = make_profile(image)
    result = generate_image_policy(profile)
    recommendation = by_operation(result)["clahe"]
    assert recommendation.recommendation_id == "image:clahe"
    assert recommendation.supporting_evidence["finding_id"] == "low_contrast_candidate"
    assert recommendation.supporting_evidence["contrast_standard_deviation_normalized"] == profile.quality_indicators.contrast_standard_deviation_normalized
    assert recommendation.suggested_parameters == {"clip_limit": 2.0, "tile_grid_size": [8, 8]}
    assert "amplify" in recommendation.explanation
    assert recommendation.priority == "medium"
    assert recommendation.risk_level == "medium"


def test_normal_contrast_does_not_get_unnecessary_clahe():
    image = np.tile(np.arange(256, dtype=np.uint8), (8, 1))
    assert not make_profile(image).quality_indicators.low_contrast_candidate
    assert "clahe" not in by_operation(generate_image_policy(make_profile(image)))


def test_clahe_parameters_and_generic_risk_priority_are_configurable():
    profile = make_profile(np.full((10, 10), 120, dtype=np.uint8))
    config = ImagePolicyConfig(clahe_clip_limit=3.5, clahe_tile_grid_size=(4, 6),
                               operation_risks={"clahe": "high"},
                               operation_priorities={"clahe": "high"})
    rec = by_operation(generate_image_policy(profile, config))["clahe"]
    assert rec.suggested_parameters == {"clip_limit": 3.5, "tile_grid_size": [4, 6]}
    assert rec.risk_level == "high" and rec.priority == "high"


def test_normalization_requires_an_explicit_output_range_and_records_dtype():
    uint8_profile = make_profile(np.array([[0, 50], [200, 255]], dtype=np.uint8))
    assert "intensity_normalization" not in by_operation(generate_image_policy(uint8_profile))
    uint8 = by_operation(generate_image_policy(uint8_profile, ImagePolicyConfig(normalization_output_range=(0.0, 1.0))))["intensity_normalization"]
    assert uint8.suggested_parameters["output_range"] == [0.0, 1.0]
    assert uint8.suggested_parameters["scope"] == "per_image"
    assert uint8.suggested_parameters["source_dtype"] == "uint8"
    assert uint8.supporting_evidence["observed_minimum"] == 0
    assert "intended intensity semantics" in uint8.explanation

    uint16_profile = make_profile(np.array([[1000, 2000], [3000, 5000]], dtype=np.uint16))
    uint16 = by_operation(generate_image_policy(uint16_profile, ImagePolicyConfig(normalization_output_range=(-1.0, 1.0))))["intensity_normalization"]
    assert uint16.suggested_parameters["source_dtype"] == "uint16"
    assert uint16.suggested_parameters["source_bit_depth"] == 16


def test_resize_is_only_recommended_for_explicit_target_and_uses_preferences():
    profile = make_profile(np.zeros((10, 20), dtype=np.uint8))
    assert "resizing" not in by_operation(generate_image_policy(profile))
    resized = by_operation(generate_image_policy(profile, ImagePolicyConfig(
        resize_target_size=(64, 64), preserve_aspect_ratio=True,
        resize_padding="reflect", resize_interpolation="area",
    ))) ["resizing"]
    assert resized.suggested_parameters == {
        "target_size": [64, 64], "preserve_aspect_ratio": True,
        "padding": "reflect", "interpolation": "area",
    }
    assert resized.supporting_evidence["source_width"] == 20


def test_grayscale_conversion_requires_explicit_workflow_requirement():
    profile = make_profile(np.full((4, 4, 3), 100, dtype=np.uint8))
    assert "grayscale_conversion" not in by_operation(generate_image_policy(profile))
    rec = by_operation(generate_image_policy(profile, ImagePolicyConfig(require_grayscale=True)))["grayscale_conversion"]
    assert rec.supporting_evidence["workflow_requirement"] is True
    assert rec.additional_configuration_needed
    assert "discards color" in rec.explanation


def test_denoising_needs_explicit_caller_noise_assessment_not_entropy_or_sharpness():
    checker = (np.indices((20, 20)).sum(axis=0) % 2 * 255).astype(np.uint8)
    profile = make_profile(checker)
    assert profile.quality_indicators.entropy_bits > 0
    assert profile.quality_indicators.laplacian_variance_normalized > 0
    assert "denoising" not in by_operation(generate_image_policy(profile))
    rec = by_operation(generate_image_policy(profile, ImagePolicyConfig(
        noise_assessment="Visual inspection by operator suggests sensor noise.",
        denoising_method="median_filter", denoising_parameters={"kernel_size": 3},
    )))["denoising"]
    assert rec.supporting_evidence == {
        "source": "caller_supplied_noise_assessment",
        "assessment": "Visual inspection by operator suggests sensor noise.",
    }
    assert rec.suggested_parameters == {"method": "median_filter", "kernel_size": 3}
    assert "meaningful edges" in rec.explanation


def test_all_recommendations_are_pending_and_never_reported_as_executed():
    profile = make_profile(np.full((12, 12, 3), 120, dtype=np.uint8))
    result = generate_image_policy(profile, ImagePolicyConfig(
        normalization_output_range=(0.0, 1.0), resize_target_size=(32, 32), require_grayscale=True,
    ))
    assert result.status == "recommendations_pending_approval"
    assert result.recommendation_counts == {
        "recommended": 4, "approved": 0, "rejected": 0, "pending_approval": 4, "executed": 0,
    }
    assert all(item.approval_status == "pending" and item.requires_user_approval for item in result.recommendations)
    assert len({item.recommendation_id for item in result.recommendations}) == len(result.recommendations)


def test_recommendations_are_deterministic_and_do_not_mutate_profile():
    profile = make_profile(np.full((8, 8), 90, dtype=np.uint8))
    before = asdict(profile)
    first = generate_image_policy(profile)
    second = generate_image_policy(profile)
    assert asdict(first) == asdict(second)
    assert asdict(profile) == before


@pytest.mark.parametrize("kwargs", [
    {"clahe_clip_limit": 0},
    {"clahe_tile_grid_size": (2, 0)},
    {"normalization_output_range": (1.0, 1.0)},
    {"resize_target_size": (0, 64)},
    {"noise_assessment": "  "},
    {"operation_risks": {"unknown": "low"}},
])
def test_invalid_configurations_are_rejected(kwargs):
    with pytest.raises(ValueError):
        generate_image_policy(make_profile(np.zeros((3, 3), dtype=np.uint8)), ImagePolicyConfig(**kwargs))


def test_wrong_or_malformed_profile_is_rejected_clearly():
    with pytest.raises(TypeError, match="ImageProfileResult"):
        generate_image_policy(object())
    profile = make_profile(np.zeros((3, 3), dtype=np.uint8))
    profile.basic_properties = replace(profile.basic_properties, width=0)
    with pytest.raises(ValueError, match="invalid image dimensions"):
        generate_image_policy(profile)
