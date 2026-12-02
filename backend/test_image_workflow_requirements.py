"""Requirement-driven image policy tests using production profile APIs."""

import numpy as np
import pytest

from backend.data_loader.image_loader import ImageLoadResult, ImageMetadata
from backend.policy_engine.image_policy import (
    ImagePolicyConfig,
    ImagePolicyConfigurationError,
    evaluate_image_workflow_policy,
    generate_image_policy,
)
from backend.policy_engine.image_requirements import (
    ColorRepresentationRequirement,
    ExternalNoiseAssessmentRequirement,
    ImageAspectRatioRequirement,
    ImageDataTypeRequirement,
    ImageDimensionRequirement,
    ImageIntensityRangeRequirement,
    ImageWorkflowRequirements,
)
from backend.profiler.image_profiler import profile_image


def make_profile(pixels):
    height, width = pixels.shape[:2]
    channels = 1 if pixels.ndim == 2 else pixels.shape[2]
    mode = {1: "L", 3: "RGB", 4: "RGBA"}[channels]
    loaded = ImageLoadResult(
        status="success", image=pixels,
        metadata=ImageMetadata(
            "requirements.png", "PNG", mode, mode, width, height, channels,
            str(pixels.dtype), pixels.dtype.itemsize * 8, pixels.nbytes, mode.lower(),
        ),
    )
    return profile_image(loaded)


def by_operation(result):
    return {item.operation: item for item in result.recommendations}


def check_for(result, name):
    return next(item for item in result.requirement_checks if item.requirement == name)


def varied_rgb(width=8, height=8):
    ramp = np.tile(np.linspace(0, 255, width, dtype=np.uint8), (height, 1))
    return np.stack((ramp, np.flipud(ramp), np.roll(ramp, 1, axis=1)), axis=2)


def test_all_declared_requirements_satisfied_produces_no_task_operations():
    profile = make_profile(varied_rgb())
    requirements = ImageWorkflowRequirements(
        dimensions=ImageDimensionRequirement(8, 8),
        color_representation=ColorRepresentationRequirement("rgb"),
        data_type=ImageDataTypeRequirement("uint8"),
        intensity_range=ImageIntensityRangeRequirement(0, 255),
        aspect_ratio=ImageAspectRatioRequirement(1.0),
    )
    result = evaluate_image_workflow_policy(profile, requirements)
    assert not result.recommendations
    assert all(item.status == "satisfied" for item in result.requirement_checks)
    assert all(item.status == "requirement_satisfied" for item in result.decision_trace if item.requirement_id)
    assert result.recommendation_counts["executed"] == 0


def test_dimension_mismatch_recommends_resize_but_correct_dimensions_do_not():
    profile = make_profile(np.tile(np.arange(8, dtype=np.uint8), (4, 1)))
    resized = evaluate_image_workflow_policy(
        profile, ImageWorkflowRequirements(dimensions=ImageDimensionRequirement(16, 8)),
    )
    recommendation = by_operation(resized)["resizing"]
    assert recommendation.recommendation_id == "image:resizing"
    assert recommendation.suggested_parameters == {
        "target_size": [16, 8], "preserve_aspect_ratio": True, "interpolation": "linear",
    }
    assert check_for(resized, "dimensions").status == "mismatch"

    already = evaluate_image_workflow_policy(
        profile, ImageWorkflowRequirements(dimensions=ImageDimensionRequirement(8, 4)),
    )
    assert "resizing" not in by_operation(already)
    assert check_for(already, "dimensions").status == "satisfied"


def test_rgb_to_grayscale_and_grayscale_already_satisfying_requirement():
    rgb_result = evaluate_image_workflow_policy(
        make_profile(varied_rgb()),
        ImageWorkflowRequirements(color_representation=ColorRepresentationRequirement("grayscale")),
    )
    assert by_operation(rgb_result)["grayscale_conversion"].suggested_parameters == {
        "method": "Rec. 709 luminance",
    }
    gray_result = evaluate_image_workflow_policy(
        make_profile(np.tile(np.arange(8, dtype=np.uint8), (8, 1))),
        ImageWorkflowRequirements(color_representation=ColorRepresentationRequirement("grayscale")),
    )
    assert "grayscale_conversion" not in by_operation(gray_result)
    assert check_for(gray_result, "color_representation").status == "satisfied"


@pytest.mark.parametrize("pixels,representation", [
    (np.tile(np.arange(256, dtype=np.uint8), (8, 1)), "rgb"),
    (varied_rgb(), "rgba"),
    (np.concatenate((varied_rgb(), np.full((8, 8, 1), 255, dtype=np.uint8)), axis=2), "rgb"),
    (np.concatenate((varied_rgb(), np.full((8, 8, 1), 255, dtype=np.uint8)), axis=2), "grayscale"),
])
def test_unsupported_color_conversions_are_reported_without_recommendations(pixels, representation):
    result = evaluate_image_workflow_policy(
        make_profile(pixels), ImageWorkflowRequirements(
            color_representation=ColorRepresentationRequirement(representation),
        ),
    )
    assert check_for(result, "color_representation").status == "unsupported"
    assert not result.recommendations


def test_intensity_range_satisfied_or_normalized_with_profile_evidence():
    pixels = np.tile(np.arange(0, 256, 4, dtype=np.uint8), (8, 1))
    profile = make_profile(pixels)
    satisfied = evaluate_image_workflow_policy(
        profile, ImageWorkflowRequirements(intensity_range=ImageIntensityRangeRequirement(0, 255)),
    )
    assert check_for(satisfied, "intensity_range").status == "satisfied"
    assert "intensity_normalization" not in by_operation(satisfied)

    mismatched = evaluate_image_workflow_policy(
        profile, ImageWorkflowRequirements(
            intensity_range=ImageIntensityRangeRequirement(0, 1),
            data_type=ImageDataTypeRequirement("float32"),
        ),
    )
    recommendation = by_operation(mismatched)["intensity_normalization"]
    assert recommendation.suggested_parameters["output_range"] == [0, 1]
    assert recommendation.suggested_parameters["output_dtype"] == "float32"
    assert check_for(mismatched, "intensity_range").evidence_source == "intensity_statistics"
    assert check_for(mismatched, "data_type").recommendation_id == "image:intensity_normalization"


def test_dtype_conversion_requires_a_supported_normalization_range():
    profile = make_profile(np.tile(np.arange(0, 256, 4, dtype=np.uint8), (8, 1)))
    unsupported = evaluate_image_workflow_policy(
        profile, ImageWorkflowRequirements(data_type=ImageDataTypeRequirement("uint16")),
    )
    assert check_for(unsupported, "data_type").status == "unsupported"
    assert "intensity_normalization" not in by_operation(unsupported)

    supported = evaluate_image_workflow_policy(
        profile, ImageWorkflowRequirements(
            data_type=ImageDataTypeRequirement("uint16"),
            intensity_range=ImageIntensityRangeRequirement(0, 65535),
        ),
    )
    assert check_for(supported, "data_type").status == "mismatch"
    assert by_operation(supported)["intensity_normalization"].suggested_parameters["output_dtype"] == "uint16"


def test_rgba_intensity_channel_scope_and_alpha_preservation():
    rgb = varied_rgb()
    alpha = np.full((*rgb.shape[:2], 1), 255, dtype=np.uint8)
    pixels = np.concatenate((rgb // 2 + 30, alpha), axis=2)
    profile = make_profile(pixels)
    color_only = evaluate_image_workflow_policy(
        profile, ImageWorkflowRequirements(intensity_range=ImageIntensityRangeRequirement(0, 200)),
    )
    assert check_for(color_only, "intensity_range").status == "satisfied"

    all_channels = evaluate_image_workflow_policy(
        profile, ImageWorkflowRequirements(intensity_range=ImageIntensityRangeRequirement(
            0, 200, channel_scope="all_channels",
        )),
    )
    assert check_for(all_channels, "intensity_range").status == "unsupported"
    assert "intensity_normalization" not in by_operation(all_channels)


def test_aspect_ratio_and_padding_constraints_are_respected():
    profile = make_profile(np.tile(np.arange(8, dtype=np.uint8), (4, 1)))
    requirements = ImageWorkflowRequirements(
        dimensions=ImageDimensionRequirement(8, 8, padding="reflect"),
        aspect_ratio=ImageAspectRatioRequirement(1.0, scope="canvas"),
    )
    result = evaluate_image_workflow_policy(profile, requirements)
    assert by_operation(result)["resizing"].suggested_parameters["padding"] == "reflect"
    assert check_for(result, "aspect_ratio").status == "mismatch"

    impossible = evaluate_image_workflow_policy(
        profile, ImageWorkflowRequirements(
            dimensions=ImageDimensionRequirement(8, 8),
            aspect_ratio=ImageAspectRatioRequirement(1.0, scope="content"),
        ),
    )
    assert check_for(impossible, "dimensions").status == "unsupported"
    assert check_for(impossible, "aspect_ratio").status == "unsupported"
    assert "resizing" not in by_operation(impossible)


def test_positive_and_negative_external_noise_assessments():
    profile = make_profile(varied_rgb())
    negative = ExternalNoiseAssessmentRequirement(
        assessment="negative", evidence="Visual review found no noise concern.", assessor="operator",
    )
    result = evaluate_image_workflow_policy(
        profile, ImageWorkflowRequirements(noise_assessment=negative),
    )
    assert "denoising" not in by_operation(result)
    assert check_for(result, "external_noise_assessment").status == "satisfied"

    positive = ExternalNoiseAssessmentRequirement(
        assessment="positive", evidence="Independent review confirmed noise.", assessor="operator",
        method="gaussian", kernel_size=3, sigma=1.25,
    )
    result = evaluate_image_workflow_policy(
        profile, ImageWorkflowRequirements(noise_assessment=positive),
    )
    rec = by_operation(result)["denoising"]
    assert rec.suggested_parameters == {"method": "gaussian", "kernel_size": 3, "sigma": 1.25}
    assert rec.supporting_evidence["requirements"][0]["observed"]["assessor"] == "operator"


@pytest.mark.parametrize("kwargs", [
    {"assessment": "positive", "evidence": " ", "assessor": "operator", "method": "median", "kernel_size": 3},
    {"assessment": "positive", "evidence": "noise", "assessor": " ", "method": "median", "kernel_size": 3},
    {"assessment": "unknown", "evidence": "noise", "assessor": "operator"},
    {"assessment": "negative", "evidence": "no noise", "assessor": "operator", "method": "median", "kernel_size": 3},
    {"assessment": "positive", "evidence": "noise", "assessor": "operator", "method": "gaussian", "kernel_size": 3},
    {"assessment": "positive", "evidence": "noise", "assessor": "operator", "method": "median", "kernel_size": 2},
])
def test_invalid_external_noise_assessment_or_denoising_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        ExternalNoiseAssessmentRequirement(**kwargs)


def test_low_contrast_clahe_remains_independent_of_task_requirements():
    profile = make_profile(np.tile(np.arange(100, 111, dtype=np.uint8), (12, 1)))
    requirements = ImageWorkflowRequirements(dimensions=ImageDimensionRequirement(11, 12))
    result = evaluate_image_workflow_policy(profile, requirements)
    assert list(by_operation(result)) == ["clahe"]
    assert check_for(result, "dimensions").status == "satisfied"


def test_empty_requirements_and_legacy_api_regression():
    profile = make_profile(varied_rgb())
    empty = evaluate_image_workflow_policy(profile, ImageWorkflowRequirements())
    assert empty.requirement_checks == []
    assert not empty.recommendations

    legacy = generate_image_policy(profile)
    assert legacy.requirement_checks == []
    assert [as_tuple(item) for item in legacy.recommendations] == []

    low_contrast_rgb = make_profile(np.full((8, 8, 3), 120, dtype=np.uint8))
    configured = generate_image_policy(low_contrast_rgb, ImagePolicyConfig(
        normalization_output_range=(0.0, 1.0), resize_target_size=(16, 16),
        require_grayscale=True,
    ))
    assert set(by_operation(configured)) == {
        "clahe", "intensity_normalization", "resizing", "grayscale_conversion",
    }
    assert configured.requirement_checks == []


def as_tuple(recommendation):
    return recommendation.recommendation_id, recommendation.operation


def test_contradictions_and_legacy_setting_conflicts_are_explicit():
    with pytest.raises(ValueError, match="conflicts with the target dimensions"):
        ImageWorkflowRequirements(
            dimensions=ImageDimensionRequirement(10, 10),
            aspect_ratio=ImageAspectRatioRequirement(2.0, scope="canvas"),
        )
    with pytest.raises(ValueError, match="exact_canvas"):
        ImageWorkflowRequirements(
            dimensions=ImageDimensionRequirement(10, 10, match="fit_within"),
            aspect_ratio=ImageAspectRatioRequirement(1.0, scope="canvas"),
        )

    with pytest.raises(ImagePolicyConfigurationError) as exc_info:
        evaluate_image_workflow_policy(
            make_profile(varied_rgb()),
            ImageWorkflowRequirements(dimensions=ImageDimensionRequirement(16, 8)),
            ImagePolicyConfig(resize_target_size=(32, 16)),
        )
    assert exc_info.value.decision_trace[0].status == "invalid_configuration"


def test_matching_legacy_request_is_reported_when_requirement_is_already_satisfied():
    profile = make_profile(np.tile(np.arange(0, 256, 4, dtype=np.uint8), (8, 1)))
    result = evaluate_image_workflow_policy(
        profile,
        ImageWorkflowRequirements(intensity_range=ImageIntensityRangeRequirement(0, 255)),
        ImagePolicyConfig(normalization_output_range=(0, 255)),
    )
    assert "intensity_normalization" not in by_operation(result)
    assert any("already satisfied" in warning for warning in result.warnings)


def test_requirement_validation_for_dimensions_ranges_ratios_and_types():
    for construct in (
        lambda: ImageDimensionRequirement(0, 1),
        lambda: ImageIntensityRangeRequirement(1, 1),
        lambda: ImageAspectRatioRequirement(0),
        lambda: ImageAspectRatioRequirement(1, -0.1),
        lambda: ImageDataTypeRequirement("float64"),
        lambda: ImageWorkflowRequirements(
            data_type=ImageDataTypeRequirement("uint8"),
            intensity_range=ImageIntensityRangeRequirement(0, 256),
        ),
    ):
        with pytest.raises((TypeError, ValueError)):
            construct()
