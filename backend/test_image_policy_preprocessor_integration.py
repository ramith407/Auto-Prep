"""End-to-end compatibility checks for task-aware policy and image execution."""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from backend.data_loader.image_loader import load_image
from backend.policy_engine.image_policy import (
    ImagePolicyRecommendation,
    ImagePolicyResult,
    evaluate_image_workflow_policy,
)
from backend.policy_engine.image_requirements import (
    ColorRepresentationRequirement,
    ExternalNoiseAssessmentRequirement,
    ImageDataTypeRequirement,
    ImageDimensionRequirement,
    ImageIntensityRangeRequirement,
    ImageWorkflowRequirements,
)
from backend.preprocessing.image_preprocessor import preprocess_image
from backend.profiler.image_profiler import profile_image


def load_pixels(pixels):
    """Round-trip fixtures through the actual encoded-image loader."""
    stream = BytesIO()
    Image.fromarray(pixels).save(stream, format="PNG")
    return load_image(stream.getvalue())


def evaluate(pixels, requirements):
    loaded = load_pixels(pixels)
    assert loaded.status == "success", loaded.errors
    profile = profile_image(loaded)
    before = loaded.image.copy()
    policy = evaluate_image_workflow_policy(profile, requirements)
    np.testing.assert_array_equal(loaded.image, before)
    return loaded, profile, policy


def approved_output(loaded, policy, operation):
    rec = next(item for item in policy.recommendations if item.operation == operation)
    assert rec.recommendation_id == f"image:{operation}"
    assert rec.approval_status == "pending"
    output = preprocess_image(loaded, policy, [rec.recommendation_id])
    assert output.status == "success", output.failed_operations
    assert output.operation_counts["approved"] == 1
    assert output.operation_counts["executed"] == 1
    assert output.transformation_history[0].recommendation_id == rec.recommendation_id
    assert output.transformation_history[0].operation == operation
    # The execution record can normalize request parameters (for example,
    # target_size becomes final_dimensions and scalar kernels become pairs).
    # Check the recommendation itself is intact and operation-specific records
    # below describe the effective operation.
    matching = next(item for item in policy.recommendations if item.recommendation_id == rec.recommendation_id)
    assert matching.suggested_parameters == rec.suggested_parameters
    return output


def ramp(width=8, height=4):
    return np.tile(np.linspace(0, 255, width, dtype=np.uint8), (height, 1))


def test_exact_canvas_resize_with_padding_executes_and_records_parameters():
    pixels = np.stack((ramp(), ramp() // 2, ramp()), axis=2)
    loaded, _, policy = evaluate(pixels, ImageWorkflowRequirements(
        dimensions=ImageDimensionRequirement(8, 8, padding="reflect"),
    ))
    output = approved_output(loaded, policy, "resizing")
    assert output.image.shape == (8, 8, 3)
    assert output.transformation_history[0].parameters["padding"] == "reflect"
    assert output.transformation_history[0].parameters["final_dimensions"] == [8, 8]
    assert output.transformation_history[0].output_shape == output.image.shape


def test_fit_within_resize_executes_to_dimensions_inside_canvas():
    loaded, _, policy = evaluate(ramp(16, 8), ImageWorkflowRequirements(
        dimensions=ImageDimensionRequirement(8, 8, match="fit_within"),
    ))
    output = approved_output(loaded, policy, "resizing")
    assert output.image.shape[:2] == (4, 8)
    assert output.image.shape[1] <= 8 and output.image.shape[0] <= 8
    assert output.transformation_history[0].parameters["final_dimensions"] == [8, 4]


def test_rgb_to_grayscale_executes_and_meets_channel_requirement():
    gray = ramp(8, 8)
    pixels = np.stack((gray, np.flipud(gray), np.roll(gray, 1, axis=1)), axis=2)
    loaded, _, policy = evaluate(pixels, ImageWorkflowRequirements(
        color_representation=ColorRepresentationRequirement("grayscale"),
    ))
    output = approved_output(loaded, policy, "grayscale_conversion")
    assert output.image.ndim == 2
    assert output.output_mode == "L"
    assert output.output_metadata["channels"] == 1


def test_intensity_range_and_dtype_conversion_are_verified_from_output_pixels():
    pixels = np.tile(np.arange(16, dtype=np.uint8), (8, 1))
    loaded, _, policy = evaluate(pixels, ImageWorkflowRequirements(
        intensity_range=ImageIntensityRangeRequirement(0, 1),
        data_type=ImageDataTypeRequirement("float32"),
    ))
    output = approved_output(loaded, policy, "intensity_normalization")
    assert output.image.dtype == np.float32
    assert float(output.image.min()) == pytest.approx(0.0)
    assert float(output.image.max()) == pytest.approx(1.0)
    assert output.transformation_history[0].output_dtype == "float32"
    assert output.transformation_history[0].parameters["output_range"] == [0.0, 1.0]


def test_supported_uint16_output_dtype_conversion_is_executed():
    pixels = np.tile(np.arange(16, dtype=np.uint8), (8, 1))
    loaded, _, policy = evaluate(pixels, ImageWorkflowRequirements(
        intensity_range=ImageIntensityRangeRequirement(0, 65535),
        data_type=ImageDataTypeRequirement("uint16"),
    ))
    output = approved_output(loaded, policy, "intensity_normalization")
    assert output.image.dtype == np.uint16
    assert (int(output.image.min()), int(output.image.max())) == (0, 65535)
    assert output.transformation_history[0].parameters["output_range"] == [0.0, 65535.0]


@pytest.mark.parametrize("method,params", [
    ("gaussian", {"kernel_size": 3, "sigma": 1.0}),
    ("median", {"kernel_size": 3}),
])
def test_positive_external_noise_assessment_denoising_executes(method, params):
    rng = np.random.default_rng(7)
    pixels = rng.integers(40, 216, size=(24, 24), dtype=np.uint8)
    assessment = ExternalNoiseAssessmentRequirement(
        assessment="positive", evidence="Independent synthetic fixture assessment",
        assessor="integration test", method=method, **params,
    )
    loaded, _, policy = evaluate(pixels, ImageWorkflowRequirements(noise_assessment=assessment))
    output = approved_output(loaded, policy, "denoising")
    assert output.image.shape == pixels.shape
    assert output.image.dtype == pixels.dtype
    assert output.transformation_history[0].parameters["method"] == method
    assert output.transformation_history[0].parameters["kernel_size"] == (
        [3, 3] if method == "gaussian" else 3
    )


def test_satisfied_requirement_has_no_operation_and_unsupported_has_no_executable_rec():
    pixels = np.stack((ramp(8, 8), ramp(8, 8), ramp(8, 8)), axis=2)
    loaded, _, satisfied = evaluate(pixels, ImageWorkflowRequirements(
        dimensions=ImageDimensionRequirement(8, 8),
        color_representation=ColorRepresentationRequirement("rgb"),
    ))
    assert not satisfied.recommendations
    no_op = preprocess_image(loaded, satisfied, [])
    assert no_op.status == "no_operations_executed"
    assert no_op.operation_counts["executed"] == 0

    _, _, unsupported = evaluate(pixels, ImageWorkflowRequirements(
        color_representation=ColorRepresentationRequirement("rgba"),
    ))
    check = next(item for item in unsupported.requirement_checks if item.requirement == "color_representation")
    assert check.status == "unsupported"
    assert not unsupported.recommendations


def test_rgba_color_channel_normalization_preserves_alpha_values():
    rgb = np.stack((ramp(8, 8), ramp(8, 8), ramp(8, 8)), axis=2) // 2
    alpha = np.tile(np.arange(64, 128, dtype=np.uint8).reshape(8, 8, 1), (1, 1, 1))
    rgba = np.concatenate((rgb, alpha), axis=2)
    loaded, _, policy = evaluate(rgba, ImageWorkflowRequirements(
        intensity_range=ImageIntensityRangeRequirement(0, 1, channel_scope="color_channels"),
        data_type=ImageDataTypeRequirement("float32"),
    ))
    output = approved_output(loaded, policy, "intensity_normalization")
    np.testing.assert_array_equal(output.image[..., 3], alpha[..., 0].astype(np.float32))
    assert output.image.dtype == np.float32


def test_invalid_denoise_configuration_is_rejected_before_policy_or_execution():
    with pytest.raises(ValueError):
        ExternalNoiseAssessmentRequirement(
            assessment="positive", evidence="noise", assessor="reviewer",
            method="gaussian", kernel_size=3,
        )


def test_partial_execution_failure_reports_completed_operation_and_keeps_source_unchanged():
    pixels = ramp(8, 8)
    loaded, _, policy = evaluate(pixels, ImageWorkflowRequirements(
        intensity_range=ImageIntensityRangeRequirement(0, 1),
    ))
    generated = policy.recommendations[0]
    invalid = ImagePolicyRecommendation(
        recommendation_id="image:resizing:invalid", operation="resizing",
        explanation="deliberately invalid follow-up", supporting_evidence={},
        suggested_parameters={"target_size": [0, 8]}, risk_level="low", priority="low",
    )
    policy.recommendations.append(invalid)
    original = loaded.image.copy()
    result = preprocess_image(loaded, policy, [generated.recommendation_id, invalid.recommendation_id])
    assert result.status == "partial_failure"
    assert result.operation_counts["executed"] == 1
    assert result.operation_counts["failed"] == 1
    assert result.transformation_history[0].recommendation_id == generated.recommendation_id
    np.testing.assert_array_equal(loaded.image, original)

