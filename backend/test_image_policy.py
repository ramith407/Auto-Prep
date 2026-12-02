"""Synthetic tests for deterministic image policy recommendations."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from backend.data_loader.image_loader import ImageLoadResult, ImageMetadata
from backend.policy_engine.image_policy import ImagePolicyConfig, generate_image_policy
from backend.preprocessing.image_preprocessor import preprocess_image
from backend.profiler.image_profiler import ImageProfilerConfig, profile_image


def make_load_result(array):
    height, width = array.shape[:2]
    channels = 1 if array.ndim == 2 else array.shape[2]
    mode = "L" if array.ndim == 2 else ("RGBA" if channels == 4 else "RGB")
    result = ImageLoadResult(
        status="success", image=array,
        metadata=ImageMetadata("fixture.png", "PNG", mode, mode, width, height,
                               channels, str(array.dtype), array.dtype.itemsize * 8,
                               array.nbytes, mode.lower()),
    )
    return result


def make_profile(array):
    return profile_image(make_load_result(array))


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
        denoising_method="median", denoising_parameters={"kernel_size": 3},
    )))["denoising"]
    assert rec.supporting_evidence == {
        "source": "caller_supplied_noise_assessment",
        "assessment": "Visual inspection by operator suggests sensor noise.",
    }
    assert rec.suggested_parameters == {"method": "median", "kernel_size": 3}
    assert "meaningful edges" in rec.explanation


def trace_for(result, operation):
    return next(item for item in result.decision_trace if item.operation == operation)


def test_valid_gaussian_policy_recommendation_matches_preprocessor_contract():
    profile = make_profile(np.tile(np.arange(256, dtype=np.uint8), (8, 1)))
    result = generate_image_policy(profile, ImagePolicyConfig(
        noise_assessment="caller inspected the image",
        denoising_method="gaussian",
        denoising_parameters={"kernel_size": [3, 5], "sigma": 1.25},
    ))
    recommendation = by_operation(result)["denoising"]
    assert recommendation.suggested_parameters == {
        "method": "gaussian", "kernel_size": [3, 5], "sigma": 1.25,
    }
    assert recommendation.additional_configuration_needed == []
    assert trace_for(result, "denoising").status == "recommendation_generated"


@pytest.mark.parametrize("method", ["median_filter", "box", "Gaussian"])
def test_unsupported_denoising_methods_rejected_with_invalid_trace(method):
    profile = make_profile(np.zeros((8, 8), dtype=np.uint8))
    with pytest.raises(ValueError) as exc_info:
        generate_image_policy(profile, ImagePolicyConfig(
            noise_assessment="caller assessment", denoising_method=method,
        ))
    trace, = exc_info.value.decision_trace
    assert trace.operation == "denoising"
    assert trace.status == "invalid_configuration"


def test_missing_gaussian_sigma_and_kernel_are_listed_without_incomplete_recommendation():
    profile = make_profile(np.zeros((8, 8), dtype=np.uint8))
    result = generate_image_policy(profile, ImagePolicyConfig(
        noise_assessment="caller assessment", denoising_method="gaussian",
        denoising_parameters={"kernel_size": 3},
    ))
    assert "denoising" not in by_operation(result)
    trace = trace_for(result, "denoising")
    assert trace.status == "caller_configuration_missing"
    assert trace.configuration_missing == ["denoising_parameters.sigma"]

    missing_both = generate_image_policy(profile, ImagePolicyConfig(
        noise_assessment="caller assessment", denoising_method="gaussian",
    ))
    assert trace_for(missing_both, "denoising").configuration_missing == [
        "denoising_parameters.kernel_size", "denoising_parameters.sigma",
    ]


@pytest.mark.parametrize("params", [
    {"kernel_size": 2, "sigma": 1.0},
    {"kernel_size": [3, 2], "sigma": 1.0},
    {"kernel_size": 3, "sigma": -0.1},
    {"kernel_size": 3, "sigma": float("nan")},
    {"kernel_size": 3, "sigma": True},
    {"kernel_size": 3, "sigma": 1.0, "extra": 1},
])
def test_invalid_gaussian_parameters_rejected_before_recommendation(params):
    with pytest.raises(ValueError) as exc_info:
        generate_image_policy(make_profile(np.zeros((8, 8), dtype=np.uint8)), ImagePolicyConfig(
            noise_assessment="caller assessment", denoising_method="gaussian",
            denoising_parameters=params,
        ))
    assert exc_info.value.decision_trace[0].status == "invalid_configuration"


def test_valid_median_configuration_and_invalid_or_missing_median_parameters():
    profile = make_profile(np.tile(np.arange(256, dtype=np.uint8), (8, 1)))
    result = generate_image_policy(profile, ImagePolicyConfig(
        noise_assessment="caller assessment", denoising_method="median",
        denoising_parameters={"kernel_size": 3},
    ))
    assert by_operation(result)["denoising"].suggested_parameters == {
        "method": "median", "kernel_size": 3,
    }

    missing = generate_image_policy(profile, ImagePolicyConfig(
        noise_assessment="caller assessment", denoising_method="median",
    ))
    assert trace_for(missing, "denoising").configuration_missing == ["denoising_parameters.kernel_size"]
    for params in ({"kernel_size": 2}, {"kernel_size": 3, "sigma": 1}):
        with pytest.raises(ValueError):
            generate_image_policy(profile, ImagePolicyConfig(
                noise_assessment="caller assessment", denoising_method="median",
                denoising_parameters=params,
            ))


@pytest.mark.parametrize(("method", "parameters"), [
    ("gaussian", {"kernel_size": [3, 3], "sigma": 1.0}),
    ("median", {"kernel_size": 3}),
])
def test_complete_policy_denoising_recommendations_are_executable_when_approved(method, parameters):
    pixels = np.indices((12, 12)).sum(axis=0).astype(np.uint8) * 10
    loaded = make_load_result(pixels)
    policy = generate_image_policy(profile_image(loaded), ImagePolicyConfig(
        noise_assessment="caller assessment", denoising_method=method,
        denoising_parameters=parameters,
    ))
    recommendation = by_operation(policy)["denoising"]
    result = preprocess_image(loaded, policy, [recommendation.recommendation_id])
    assert result.operation_counts["executed"] == 1
    assert result.transformation_history[0].parameters["method"] == method
    np.testing.assert_array_equal(loaded.image, pixels)


def test_decision_trace_explains_missing_settings_and_nonmatching_evidence():
    gray = make_profile(np.tile(np.arange(256, dtype=np.uint8), (8, 1)))
    result = generate_image_policy(gray)
    traces = {item.operation: item for item in result.decision_trace}
    assert traces["clahe"].status == "rule_not_applicable"
    assert traces["clahe"].evidence_missing == []
    assert "quality.low_contrast_candidate=False" in traces["clahe"].evidence_present
    assert traces["intensity_normalization"].status == "caller_configuration_missing"
    assert traces["resizing"].configuration_missing == ["resize_target_size"]
    assert traces["grayscale_conversion"].status == "rule_not_applicable"
    assert traces["denoising"].configuration_missing == [
        "denoising_method", "denoising_parameters.kernel_size", "noise_assessment",
    ]

    low = make_profile(np.tile(np.arange(100, 111, dtype=np.uint8), (12, 1)))
    low_result = generate_image_policy(low)
    assert trace_for(low_result, "clahe").status == "recommendation_generated"
    assert trace_for(low_result, "clahe").recommendation_id == "image:clahe"

    incomplete = make_profile(np.tile(np.arange(100, 111, dtype=np.uint8), (12, 1)))
    incomplete.detected_characteristics = [
        finding for finding in incomplete.detected_characteristics
        if finding.finding_id != "low_contrast_candidate"
    ]
    assert trace_for(generate_image_policy(incomplete), "clahe").status == "evidence_insufficient"

    assert {item.operation for item in result.decision_trace} == {
        "clahe", "intensity_normalization", "denoising", "resizing", "grayscale_conversion",
    }


def test_rgb_requirement_trace_and_pending_approval_counts_are_structured():
    rgb = make_profile(np.full((8, 8, 3), 120, dtype=np.uint8))
    gray = make_profile(np.full((8, 8), 120, dtype=np.uint8))
    assert trace_for(generate_image_policy(rgb), "grayscale_conversion").status == "caller_configuration_missing"
    rgb_result = generate_image_policy(rgb, ImagePolicyConfig(require_grayscale=True))
    assert trace_for(rgb_result, "grayscale_conversion").status == "recommendation_generated"
    assert rgb_result.recommendation_counts["pending_approval"] == len(rgb_result.recommendations)
    assert rgb_result.recommendation_counts["approved"] == 0
    assert rgb_result.recommendation_counts["executed"] == 0
    assert all(item.approval_status == "pending" for item in rgb_result.recommendations)
    assert trace_for(generate_image_policy(gray, ImagePolicyConfig(require_grayscale=True)),
                     "grayscale_conversion").status == "rule_not_applicable"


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
