"""End-to-end integration tests for all five image backend layers."""

from dataclasses import replace
from io import BytesIO

import numpy as np
from PIL import Image

from backend.data_loader.image_loader import ImageLoadResult, load_image
from backend.impact_measurement.image_impact import ImageImpactResult, measure_image_impact
from backend.policy_engine.image_policy import (
    ImagePolicyRecommendation,
    ImagePolicyResult,
    ImagePolicyConfig,
    generate_image_policy,
)
from backend.preprocessing.image_preprocessor import ImagePreprocessingResult, preprocess_image
from backend.profiler.image_profiler import ImageProfileResult, profile_image


def encode_png(array: np.ndarray) -> bytes:
    stream = BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return stream.getvalue()


def load_png(array: np.ndarray) -> ImageLoadResult:
    result = load_image(BytesIO(encode_png(array)))
    assert result.success
    return result


def fixture_recommendation(operation: str, params: dict, *, recommendation_id: str, status="pending"):
    return ImagePolicyRecommendation(
        recommendation_id=recommendation_id, operation=operation,
        explanation="Integration fixture recommendation.", supporting_evidence={"fixture": True},
        suggested_parameters=params, risk_level="medium", priority="medium",
        approval_status=status,
    )


def test_grayscale_png_completes_loader_profiler_policy_preprocessor_impact_workflow():
    source_pixels = np.tile(np.arange(90, 111, dtype=np.uint8), (24, 1))
    loaded = load_png(source_pixels)
    original_snapshot = loaded.image.copy()
    assert isinstance(loaded, ImageLoadResult)
    assert loaded.metadata.decoded_mode == "L"

    profiled = profile_image(loaded)
    assert isinstance(profiled, ImageProfileResult)
    generated_policy = generate_image_policy(profiled)
    assert isinstance(generated_policy, ImagePolicyResult)
    clahe = next(item for item in generated_policy.recommendations if item.operation == "clahe")

    # Merely generating recommendations cannot execute anything.
    pending = preprocess_image(loaded, generated_policy, [])
    assert isinstance(pending, ImagePreprocessingResult)
    assert pending.operation_counts["recommended"] == len(generated_policy.recommendations)
    assert pending.operation_counts["executed"] == 0
    assert not pending.transformation_history
    np.testing.assert_array_equal(loaded.image, original_snapshot)

    approved_policy = replace(generated_policy, recommendations=[
        replace(item, approval_status="approved") if item.recommendation_id == clahe.recommendation_id else item
        for item in generated_policy.recommendations
    ])
    output = preprocess_image(loaded, approved_policy, [clahe.recommendation_id])
    assert output.status == "success"
    assert output.image.shape == source_pixels.shape
    assert output.output_mode == "L"
    assert output.image.dtype == np.uint8
    assert [record.recommendation_id for record in output.transformation_history] == [clahe.recommendation_id]
    assert output.transformation_history[0].order == 1
    assert output.operation_counts["executed"] == len(output.transformation_history) == 1
    assert output.operation_counts["approved"] == 1
    assert output.operation_counts["pending"] == len(generated_policy.recommendations) - 1
    np.testing.assert_array_equal(loaded.image, original_snapshot)

    impact = measure_image_impact(
        loaded, output, approved_policy,
        approved_recommendation_ids=[clahe.recommendation_id],
    )
    assert isinstance(impact, ImageImpactResult)
    assert impact.execution_status == "success"
    assert impact.transformation_accounting.executed == 1
    assert impact.transformation_accounting.accounting_consistent
    assert impact.processed_metrics.intensity.standard_deviation == float(np.std(output.image))
    assert impact.pixel_difference is not None
    assert impact.original_metrics.structure.width == 21

    repeated = preprocess_image(loaded, approved_policy, [clahe.recommendation_id])
    repeated_impact = measure_image_impact(
        loaded, repeated, approved_policy,
        approved_recommendation_ids=[clahe.recommendation_id],
    )
    np.testing.assert_array_equal(output.image, repeated.image)
    assert output.transformation_history == repeated.transformation_history
    assert impact.processed_metrics.intensity == repeated_impact.processed_metrics.intensity
    assert impact.transformation_accounting.executed == repeated_impact.transformation_accounting.executed


def test_rgb_and_rgba_grayscale_workflows_preserve_expected_channels_alpha_and_dtype():
    ramp = np.tile(np.arange(64, 85, dtype=np.uint8), (12, 1))
    rgb = np.stack((ramp, ramp, ramp), axis=2)
    rgba = np.concatenate((rgb, np.full((*ramp.shape, 1), 173, dtype=np.uint8)), axis=2)

    for source_pixels, config, expected_mode, expected_channels in (
        (rgb, ImagePolicyConfig(require_grayscale=True), "L", 1),
        (rgba, ImagePolicyConfig(require_grayscale=True), "LA", 2),
    ):
        loaded = load_png(source_pixels)
        profile = profile_image(loaded)
        policy = generate_image_policy(profile, config)
        recommendation = next(item for item in policy.recommendations if item.operation == "grayscale_conversion")
        output = preprocess_image(loaded, policy, [recommendation.recommendation_id])
        assert output.status == "success"
        assert output.output_mode == expected_mode
        assert output.image.dtype == np.uint8
        assert (1 if output.image.ndim == 2 else output.image.shape[2]) == expected_channels
        if expected_mode == "LA":
            np.testing.assert_array_equal(output.image[..., 1], source_pixels[..., 3])
        impact = measure_image_impact(loaded, output, policy, approved_recommendation_ids=[recommendation.recommendation_id])
        assert impact.processed_metrics.structure.channel_representation == expected_mode
        assert impact.pixel_difference is None
        assert impact.pixel_difference_skip_reason


def test_uint16_grayscale_png_uses_native_precision_through_pipeline():
    source_pixels = np.tile(np.arange(10000, 12001, 100, dtype=np.uint16), (16, 1))
    loaded = load_png(source_pixels)
    assert loaded.image.dtype == np.uint16
    assert loaded.image.ndim == 2
    profile = profile_image(loaded)
    policy = generate_image_policy(profile)
    recommendation = next(item for item in policy.recommendations if item.operation == "clahe")
    output = preprocess_image(loaded, policy, [recommendation.recommendation_id])
    assert output.status == "success"
    assert output.output_mode == "L"
    assert output.image.dtype == np.uint16
    assert output.image.ndim == 2
    assert int(output.image.max()) > 255
    impact = measure_image_impact(loaded, output, policy, approved_recommendation_ids=[recommendation.recommendation_id])
    assert impact.original_metrics.structure.dtype == "uint16"
    assert impact.processed_metrics.structure.bit_depth == 16
    assert impact.transformation_accounting.executed == 1


def test_accounting_covers_every_status_and_partial_failure_keeps_successful_record():
    loaded = load_png(np.tile(np.arange(90, 111, dtype=np.uint8), (16, 1)))
    profile = profile_image(loaded)
    base_policy = generate_image_policy(profile)
    clahe = next(item for item in base_policy.recommendations if item.operation == "clahe")
    no_op = fixture_recommendation("grayscale_conversion", {"method": "Rec. 709 luminance"}, recommendation_id="noop")
    pending = fixture_recommendation("intensity_normalization", {"output_range": [0, 1]}, recommendation_id="pending")
    rejected = fixture_recommendation("resizing", {"target_size": [20, 20]}, recommendation_id="rejected", status="rejected")
    failed = fixture_recommendation("resizing", {"target_size": [0, 20]}, recommendation_id="bad_resize")
    recommendations = [
        replace(clahe, approval_status="approved"),
        replace(no_op, approval_status="approved"), pending, rejected,
        replace(failed, approval_status="approved"),
    ]
    policy = replace(base_policy, recommendations=recommendations)
    approved_ids = [clahe.recommendation_id, "noop", "bad_resize"]
    output = preprocess_image(loaded, policy, approved_ids)
    assert output.status == "partial_failure"
    assert len(output.transformation_history) == 1
    assert len(output.skipped_operations) == 1
    assert len(output.failed_operations) == 1
    assert len(output.rejected_operations) == 1
    assert output.operation_counts == {
        "recommended": 5, "approved": 3, "executed": 1, "skipped": 1,
        "rejected": 1, "failed": 1, "pending": 1,
    }

    impact = measure_image_impact(loaded, output, policy, approved_recommendation_ids=approved_ids)
    summary = impact.transformation_accounting
    assert (summary.recommended, summary.approved, summary.rejected, summary.pending) == (5, 3, 1, 1)
    assert (summary.executed, summary.skipped, summary.failed) == (1, 1, 1)
    assert summary.executed == len(summary.transformation_history)
    assert summary.accounting_consistent
    assert summary.successful_operation_counts == {"clahe": 1}
    assert impact.execution_status == "partial_failure"
