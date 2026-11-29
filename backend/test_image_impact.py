"""Synthetic regression tests for image impact measurements and accounting."""

from dataclasses import replace

import numpy as np
import pytest

from backend.data_loader.image_loader import ImageLoadResult, ImageMetadata
from backend.impact_measurement.image_impact import measure_image_impact
from backend.policy_engine.image_policy import ImagePolicyRecommendation, ImagePolicyResult, generate_image_policy
from backend.preprocessing.image_preprocessor import preprocess_image
from backend.profiler.image_profiler import profile_image


def loaded(array):
    h, w = array.shape[:2]
    channels = 1 if array.ndim == 2 else array.shape[2]
    mode = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}[channels]
    if array.dtype == np.uint16 and array.ndim == 2:
        mode = "I;16"
    return ImageLoadResult("success", array, ImageMetadata(
        "fixture.png", "PNG", mode, mode, w, h, channels, array.dtype.name,
        array.dtype.itemsize * 8, array.nbytes, "grayscale" if channels == 1 else mode.lower(),
    ))


def rec(operation, params, *, rid=None, status="pending"):
    return ImagePolicyRecommendation(
        recommendation_id=rid or f"image:{operation}", operation=operation,
        explanation="fixture recommendation", supporting_evidence={"fixture": True},
        suggested_parameters=params, risk_level="medium", priority="medium", approval_status=status,
    )


def policy(*recommendations):
    return ImagePolicyResult(list(recommendations), [], [], {}, "recommendations_pending_approval", {})


def processed(source, policy_result=None, approved=()):
    return preprocess_image(loaded(source), policy_result or policy(), list(approved))


def comparison(result, metric):
    return next(item for item in result.comparisons if item.metric == metric)


def test_identical_images_have_zero_difference_and_exact_structural_metrics():
    pixels = np.array([[0, 50], [100, 200]], dtype=np.uint8)
    before = pixels.copy()
    source = loaded(pixels)
    processed_result = processed(pixels)
    processed_before = processed_result.image.copy()
    result = measure_image_impact(source, processed_result, policy(), approved_recommendation_ids=[])
    assert result.pixel_difference.mean_absolute_difference == 0
    assert result.pixel_difference.maximum_absolute_difference == 0
    assert result.pixel_difference.changed_pixel_percentage == 0
    assert result.original_metrics.intensity.minimum == 0
    assert result.original_metrics.intensity.maximum == 200
    assert result.original_metrics.intensity.mean == 87.5
    assert result.original_metrics.intensity.median == 75
    assert result.original_metrics.intensity.dynamic_range == 200
    assert result.original_metrics.structure.width == 2
    assert result.original_metrics.structure.height == 2
    assert result.original_metrics.structure.memory_usage_bytes == pixels.nbytes
    assert comparison(result, "structure.memory_change_bytes").change == 0
    np.testing.assert_array_equal(pixels, before)
    np.testing.assert_array_equal(processed_result.image, processed_before)


def test_clahe_contrast_and_sharpness_are_descriptive_and_deterministic():
    source_pixels = np.tile(np.arange(90, 111, dtype=np.uint8), (12, 1))
    source = loaded(source_pixels)
    profile = profile_image(source)
    policy_result = generate_image_policy(profile)
    output = preprocess_image(source, policy_result, ["image:clahe"])
    first = measure_image_impact(source, output, policy_result, approved_recommendation_ids=["image:clahe"])
    second = measure_image_impact(source, output, policy_result, approved_recommendation_ids=["image:clahe"])
    assert first.processed_metrics.intensity.standard_deviation != first.original_metrics.intensity.standard_deviation
    assert first.processed_metrics.quality.laplacian_variance_normalized is not None
    assert first.processed_metrics.quality.entropy_bits >= 0
    assert first.transformation_accounting.executed == 1
    assert first.processed_metrics.intensity.mean == second.processed_metrics.intensity.mean
    assert any("descriptive measurements" in warning for warning in first.warnings)
    assert not any("clinical improvement" in warning.lower() for warning in first.warnings)


def test_normalization_uses_recorded_float_range_and_reports_dtype():
    pixels = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    operation = rec("intensity_normalization", {"output_range": [2.0, 4.0], "output_dtype": "float32"}, rid="normalize")
    p = policy(operation)
    output = preprocess_image(loaded(pixels), p, ["normalize"])
    result = measure_image_impact(loaded(pixels), output, p, approved_recommendation_ids=["normalize"])
    assert result.processed_metrics.structure.dtype == "float32"
    assert result.processed_metrics.intensity.minimum == pytest.approx(2)
    assert result.processed_metrics.intensity.maximum == pytest.approx(4)
    assert result.processed_metrics.intensity.allowed_intensity_range == (2.0, 4.0)
    assert result.processed_metrics.intensity.range_basis.startswith("configured normalization")
    assert not comparison(result, "intensity.mean").comparable
    assert comparison(result, "quality.mean_brightness_normalized").comparable
    assert result.pixel_difference is None
    assert "dtypes differ" in result.pixel_difference_skip_reason


def test_resize_dimensions_and_aspect_ratio_are_reported_without_pixel_diff():
    pixels = np.arange(200, dtype=np.uint8).reshape(10, 20)
    operation = rec("resizing", {"target_size": [40, 40], "preserve_aspect_ratio": True}, rid="resize")
    p = policy(operation)
    output = preprocess_image(loaded(pixels), p, ["resize"])
    result = measure_image_impact(loaded(pixels), output, p, approved_recommendation_ids=["resize"])
    assert (result.processed_metrics.structure.width, result.processed_metrics.structure.height) == (40, 20)
    assert result.processed_metrics.structure.aspect_ratio == 2
    assert result.pixel_difference is None
    assert "dimensions differ" in result.pixel_difference_skip_reason
    assert any("executed resizing" in change for change in result.structural_changes)


def test_grayscale_conversion_reports_channels_and_skips_incompatible_pixel_diff():
    rgb = np.array([[[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)
    operation = rec("grayscale_conversion", {"method": "Rec. 709 luminance"}, rid="gray")
    p = policy(operation)
    output = preprocess_image(loaded(rgb), p, ["gray"])
    result = measure_image_impact(loaded(rgb), output, p, approved_recommendation_ids=["gray"])
    assert result.original_metrics.structure.channels == 3
    assert result.processed_metrics.structure.channels == 1
    assert result.processed_metrics.structure.mode == "L"
    assert result.pixel_difference is None
    assert "modes differ" in result.pixel_difference_skip_reason
    assert any("grayscale_conversion" in change for change in result.structural_changes)


def test_denoising_metrics_are_descriptive_without_quality_claims():
    pixels = np.random.default_rng(3).integers(0, 256, (12, 12), dtype=np.uint8)
    operation = rec("denoising", {"method": "gaussian", "kernel_size": 3, "sigma": 1}, rid="denoise")
    p = policy(operation)
    output = preprocess_image(loaded(pixels), p, ["denoise"])
    result = measure_image_impact(loaded(pixels), output, p, approved_recommendation_ids=["denoise"])
    assert result.processed_metrics.intensity.standard_deviation is not None
    assert result.processed_metrics.quality.laplacian_variance_normalized is not None
    assert not any("improve" in item.lower() or "superior" in item.lower() for item in result.assumptions_and_limitations)


def test_rgba_transparency_policy_and_alpha_statistics_are_separate():
    rgba = np.array([[[255, 255, 255, 0], [10, 20, 30, 255]]], dtype=np.uint8)
    changed = rgba.copy()
    changed[0, 0, :3] = [0, 0, 0]  # hidden RGB under transparent alpha
    p = policy()
    output = processed(changed, p)
    result = measure_image_impact(loaded(rgba), output, p, approved_recommendation_ids=[])
    assert result.original_metrics.intensity.sample_count == 1
    assert result.processed_metrics.intensity.sample_count == 1
    assert result.original_metrics.quality.fully_transparent_pixel_count == 1
    assert result.original_metrics.alpha_statistics.mean == pytest.approx(127.5)
    assert result.pixel_difference.changed_pixel_percentage == 0
    assert result.original_metrics.quality.clipped_pixel_percentage == 0

    included = measure_image_impact(loaded(rgba), output, p, transparent_pixel_policy="include", approved_recommendation_ids=[])
    assert included.original_metrics.intensity.sample_count == 2
    assert included.pixel_difference.changed_pixel_percentage == 50


def test_accounting_tracks_recommended_approved_rejected_pending_executed_and_failed():
    pixels = np.arange(64, dtype=np.uint8).reshape(8, 8)
    good = rec("denoising", {"method": "gaussian", "kernel_size": 3, "sigma": 1}, rid="good")
    bad = rec("resizing", {"target_size": [0, 20]}, rid="bad")
    pending = rec("intensity_normalization", {"output_range": [0, 1]}, rid="pending")
    rejected = rec("clahe", {"clip_limit": 2, "tile_grid_size": [8, 8]}, rid="rejected", status="rejected")
    p = policy(good, bad, pending, rejected)
    output = preprocess_image(loaded(pixels), p, ["good", "bad"])
    result = measure_image_impact(loaded(pixels), output, p, approved_recommendation_ids=["good", "bad"])
    summary = result.transformation_accounting
    assert (summary.recommended, summary.approved, summary.rejected, summary.pending) == (4, 2, 1, 1)
    assert (summary.executed, summary.skipped, summary.failed) == (1, 0, 1)
    assert summary.executed == len(summary.transformation_history)
    assert summary.successful_operation_counts == {"denoising": 1}
    assert result.execution_status == "partial_failure"


def test_accounting_mismatch_is_reported_not_silently_repaired():
    pixels = np.arange(16, dtype=np.uint8).reshape(4, 4)
    p = policy()
    output = processed(pixels, p)
    output.operation_counts["executed"] = 7
    result = measure_image_impact(loaded(pixels), output, p, approved_recommendation_ids=[])
    assert result.transformation_accounting.executed == 0
    assert result.transformation_accounting.reported_preprocessing_counts["executed"] == 7
    assert not result.transformation_accounting.accounting_consistent
    assert any("transformation_history contains 0" in warning for warning in result.warnings)


def test_approval_count_is_marked_incomplete_when_ids_are_not_supplied():
    pixels = np.zeros((3, 3), dtype=np.uint8)
    op = rec("clahe", {"clip_limit": 2, "tile_grid_size": [8, 8]}, rid="cl")
    p = policy(op)
    output = preprocess_image(loaded(pixels), p, ["cl"])
    result = measure_image_impact(loaded(pixels), output, p)
    assert not result.transformation_accounting.approval_accounting_complete
    assert any("Approved recommendation IDs were not supplied" in warning for warning in result.warnings)
    assert result.transformation_accounting.executed == 1


def test_processing_duration_is_reported_only_when_supplied_and_separated():
    pixels = np.zeros((2, 2), dtype=np.uint8)
    p = policy()
    output = processed(pixels, p)
    no_duration = measure_image_impact(loaded(pixels), output, p, approved_recommendation_ids=[])
    assert no_duration.processing_duration_seconds is None
    measured = measure_image_impact(loaded(pixels), output, p, approved_recommendation_ids=[], processing_duration_seconds=1.25)
    assert measured.processing_duration_seconds == 1.25
    assert measured.metric_calculation_duration_seconds >= 0
    invalid = measure_image_impact(loaded(pixels), output, p, approved_recommendation_ids=[], processing_duration_seconds=float("nan"))
    assert invalid.processing_duration_seconds is None
    assert any("Invalid processing_duration_seconds" in warning for warning in invalid.warnings)


def test_invalid_load_preprocessing_and_arrays_are_rejected():
    pixels = np.zeros((2, 2), dtype=np.uint8)
    p = policy()
    output = processed(pixels, p)
    failed_load = ImageLoadResult("error", error="corrupt")
    with pytest.raises(ValueError, match="unsuccessful image load"):
        measure_image_impact(failed_load, output, p)
    with pytest.raises(TypeError, match="ImagePreprocessingResult"):
        measure_image_impact(loaded(pixels), object(), p)
    bad_output = replace(output, image=np.empty((0, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="processed image"):
        measure_image_impact(loaded(pixels), bad_output, p)
    failed_output = replace(output, status="failed")
    with pytest.raises(ValueError, match="unusable preprocessing result"):
        measure_image_impact(loaded(pixels), failed_output, p)


def test_uint16_and_float32_metrics_preserve_actual_values_and_dtype():
    source = np.array([[0, 1000], [40000, 65535]], dtype=np.uint16)
    result = measure_image_impact(loaded(source), processed(source), policy(), approved_recommendation_ids=[])
    assert result.original_metrics.structure.dtype == "uint16"
    assert result.original_metrics.structure.bit_depth == 16
    assert result.original_metrics.intensity.maximum == 65535
    assert result.pixel_difference.mean_absolute_difference == 0

    floating = np.array([[2.0, 3.0], [4.0, 6.0]], dtype=np.float32)
    normalized_record = rec("intensity_normalization", {"output_range": [2.0, 6.0]}, rid="norm")
    p = policy(normalized_record)
    # Build a valid already-produced result to isolate float32 metric handling.
    base = processed(np.array([[0, 50], [100, 200]], dtype=np.uint8), p, ["norm"])
    base.image = floating
    base.output_mode = "L"
    base.output_metadata["output_dtype"] = "float32"
    result = measure_image_impact(loaded(np.array([[0, 50], [100, 200]], dtype=np.uint8)), base, p, approved_recommendation_ids=["norm"])
    assert result.processed_metrics.structure.dtype == "float32"
    assert result.processed_metrics.intensity.minimum == 2
    assert result.processed_metrics.intensity.maximum == 6
    assert result.processed_metrics.intensity.histogram.entropy_bits >= 0


def test_duration_can_be_read_from_execution_metadata():
    pixels = np.zeros((2, 2), dtype=np.uint8)
    p = policy()
    output = processed(pixels, p)
    output.output_metadata["processing_duration_seconds"] = 0.75
    result = measure_image_impact(loaded(pixels), output, p, approved_recommendation_ids=[])
    assert result.processing_duration_seconds == 0.75


def test_unconfigured_float32_uses_observed_values_without_inventing_clipping_bounds():
    source_pixels = np.array([[0, 50], [100, 200]], dtype=np.uint8)
    p = policy()
    output = processed(source_pixels, p)
    output.image = np.array([[2.0, 3.0], [4.0, 6.0]], dtype=np.float32)
    output.output_metadata["output_dtype"] = "float32"
    result = measure_image_impact(loaded(source_pixels), output, p, approved_recommendation_ids=[])
    stats = result.processed_metrics.intensity
    assert stats.minimum == 2
    assert stats.maximum == 6
    assert stats.range_basis.startswith("observed float32 range")
    assert result.processed_metrics.quality.clipped_pixel_percentage is None
    assert not comparison(result, "quality.mean_brightness_normalized").comparable
