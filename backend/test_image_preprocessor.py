"""Execution, approval, preservation, and accounting tests for image preprocessing."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from backend.data_loader.image_loader import ImageLoadResult, ImageMetadata
from backend.policy_engine.image_policy import (
    ImagePolicyConfig,
    ImagePolicyRecommendation,
    ImagePolicyResult,
    generate_image_policy,
)
from backend.preprocessing.image_preprocessor import preprocess_image
from backend.profiler.image_profiler import profile_image


def loaded(array):
    height, width = array.shape[:2]
    channels = 1 if array.ndim == 2 else array.shape[2]
    mode = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}[channels]
    return ImageLoadResult(
        status="success", image=array,
        metadata=ImageMetadata("synthetic.png", "PNG", mode, mode, width, height,
                               channels, str(array.dtype), array.dtype.itemsize * 8,
                               array.nbytes, mode.lower()),
    )


def recommendation(operation, params, *, rid=None, approval="pending"):
    return ImagePolicyRecommendation(
        recommendation_id=rid or f"image:{operation}", operation=operation,
        explanation="synthetic test recommendation", supporting_evidence={"test": True},
        suggested_parameters=params, risk_level="medium", priority="medium",
        approval_status=approval,
    )


def policy(*recommendations):
    return ImagePolicyResult(list(recommendations), [], [], {}, "recommendations_pending_approval", {})


def run_one(array, operation, params, *, rid=None):
    rec = recommendation(operation, params, rid=rid)
    return preprocess_image(loaded(array), policy(rec), [rec.recommendation_id])


@pytest.mark.parametrize("pixels", [
    np.tile(np.arange(32, dtype=np.uint8), (16, 1)),
    np.tile(np.arange(32, dtype=np.uint16) * 1000, (16, 1)),
])
def test_clahe_supports_grayscale_uint8_and_uint16(pixels):
    before = pixels.copy()
    result = run_one(pixels, "clahe", {"clip_limit": 2.0, "tile_grid_size": [8, 8]})
    assert result.status == "success"
    assert len(result.transformation_history) == 1
    assert result.transformation_history[0].parameters["clip_limit"] == 2.0
    assert result.image.dtype == pixels.dtype
    assert result.image.shape == pixels.shape
    np.testing.assert_array_equal(pixels, before)


def test_clahe_rgb_enhances_luminance_and_rgba_preserves_alpha():
    ramp = np.tile(np.arange(32, dtype=np.uint8), (16, 1))
    rgb = np.stack((ramp, ramp, ramp), axis=2)
    rgb_result = run_one(rgb, "clahe", {"clip_limit": 2.0, "tile_grid_size": [8, 8]})
    assert rgb_result.image.shape == rgb.shape
    assert rgb_result.output_mode == "RGB"
    assert rgb_result.transformation_history[0].parameters["color_space"] == "YCrCb Y channel"

    rgba = np.concatenate((rgb, np.full((*ramp.shape, 1), 73, dtype=np.uint8)), axis=2)
    result = run_one(rgba, "clahe", {"clip_limit": 2.0, "tile_grid_size": [8, 8]})
    np.testing.assert_array_equal(result.image[..., 3], rgba[..., 3])
    assert result.output_mode == "RGBA"


@pytest.mark.parametrize("params", [
    {"clip_limit": 0, "tile_grid_size": [8, 8]},
    {"clip_limit": 2, "tile_grid_size": [8, 0]},
    {"clip_limit": 2, "tile_grid_size": [8, 8], "unknown": True},
])
def test_invalid_clahe_parameters_are_failed_not_executed(params):
    result = run_one(np.arange(16, dtype=np.uint8).reshape(4, 4), "clahe", params)
    assert result.operation_counts["failed"] == 1
    assert result.operation_counts["executed"] == 0
    assert not result.transformation_history


def test_color_uint16_clahe_returns_clear_failure_without_downgrade():
    pixels = np.zeros((4, 4, 3), dtype=np.uint16)
    result = run_one(pixels, "clahe", {"clip_limit": 2, "tile_grid_size": [8, 8]})
    assert result.status == "failed"
    assert "uint16 color" in result.failed_operations[0].details
    assert result.image.dtype == np.uint16


def test_normalization_uint8_uint16_and_different_ranges():
    u8 = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    res8 = run_one(u8, "intensity_normalization", {"output_range": [0, 255], "output_dtype": "uint8"})
    np.testing.assert_array_equal(res8.image, np.array([[0, 85], [170, 255]], dtype=np.uint8))
    assert res8.transformation_history[0].parameters["observed_input_range"] == [10.0, 40.0]
    assert res8.transformation_history[0].parameters["output_dtype"] == "uint8"

    u16 = np.array([[1000, 2000], [3000, 5000]], dtype=np.uint16)
    res16 = run_one(u16, "intensity_normalization", {"output_range": [100, 500], "output_dtype": "uint16"})
    np.testing.assert_array_equal(res16.image, np.array([[100, 200], [300, 500]], dtype=np.uint16))
    assert res16.image.dtype == np.uint16


def test_normalization_fractional_range_is_float_and_constant_is_safe():
    pixels = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    first = run_one(pixels, "intensity_normalization", {"output_range": [0.0, 1.0]})
    second = run_one(pixels, "intensity_normalization", {"output_range": [0.0, 1.0]})
    assert first.image.dtype == np.float32
    np.testing.assert_array_equal(first.image, np.array([[0, 1 / 3], [2 / 3, 1]], dtype=np.float32))
    np.testing.assert_array_equal(first.image, second.image)
    constant = run_one(np.full((2, 2), 77, dtype=np.uint16), "intensity_normalization", {"output_range": [0, 1000], "output_dtype": "uint16"})
    assert np.all(constant.image == 0)


def test_normalization_preserves_alpha_and_invalid_ranges_fail():
    rgba = np.array([[[0, 10, 20, 0], [30, 40, 50, 255]]], dtype=np.uint8)
    result = run_one(rgba, "intensity_normalization", {"output_range": [0, 1]})
    np.testing.assert_array_equal(result.image[..., 3], rgba[..., 3].astype(np.float32))
    assert result.transformation_history[0].parameters["alpha_behavior"] == "preserved without intensity scaling"
    invalid = run_one(rgba, "intensity_normalization", {"output_range": [5, 1]})
    assert invalid.operation_counts["failed"] == 1
    assert invalid.operation_counts["executed"] == 0
    alpha_overflow = run_one(
        np.array([[[1000, 2000, 3000, 1024]]], dtype=np.uint16),
        "intensity_normalization", {"output_range": [0, 255], "output_dtype": "uint8"},
    )
    assert alpha_overflow.operation_counts["failed"] == 1
    assert "alpha values" in alpha_overflow.failed_operations[0].details


@pytest.mark.parametrize("method,params", [
    ("gaussian", {"method": "gaussian", "kernel_size": [3, 3], "sigma": 1.2}),
    ("median", {"method": "median", "kernel_size": 3}),
])
def test_denoising_grayscale_runs_and_records_method(method, params):
    pixels = np.indices((12, 12)).sum(axis=0).astype(np.uint8) * 10
    result = run_one(pixels, "denoising", params)
    assert result.operation_counts["executed"] == 1
    assert result.transformation_history[0].parameters["method"] == method
    assert result.image.shape == pixels.shape


def test_denoising_rgb_and_rgba_preserves_alpha():
    rgb = np.random.default_rng(4).integers(0, 256, size=(8, 9, 3), dtype=np.uint8)
    result = run_one(rgb, "denoising", {"method": "gaussian", "kernel_size": 3, "sigma": 1})
    assert result.image.shape == rgb.shape
    rgba = np.concatenate((rgb, np.full((8, 9, 1), 111, dtype=np.uint8)), axis=2)
    result = run_one(rgba, "denoising", {"method": "median", "kernel_size": 3})
    np.testing.assert_array_equal(result.image[..., 3], rgba[..., 3])


@pytest.mark.parametrize("params", [
    {"method": "median_filter", "kernel_size": 3},
    {"method": "median", "kernel_size": 2},
    {"method": "gaussian", "kernel_size": 3},
    {"method": "gaussian", "kernel_size": [2, 3], "sigma": 1},
])
def test_invalid_denoising_parameters_fail(params):
    result = run_one(np.zeros((5, 5), dtype=np.uint8), "denoising", params)
    assert result.operation_counts["failed"] == 1
    assert result.operation_counts["executed"] == 0


def test_resize_preserves_aspect_and_padding_makes_target_canvas():
    gray = np.arange(200, dtype=np.uint8).reshape(10, 20)
    no_padding = run_one(gray, "resizing", {"target_size": [40, 40], "preserve_aspect_ratio": True, "interpolation": "nearest"})
    assert no_padding.image.shape == (20, 40)
    params = {"target_size": [40, 40], "preserve_aspect_ratio": True, "interpolation": "nearest", "padding": "constant", "padding_value": 7}
    padded = run_one(gray, "resizing", params)
    assert padded.image.shape == (40, 40)
    np.testing.assert_array_equal(padded.image[:10], 7)
    record = padded.transformation_history[0].parameters
    assert record["original_dimensions"] == [20, 10]
    assert record["resized_dimensions"] == [40, 20]
    assert record["final_dimensions"] == [40, 40]


def test_resize_rgb_rgba_and_invalid_dimensions_or_interpolation():
    rgb = np.zeros((6, 12, 3), dtype=np.uint8)
    result = run_one(rgb, "resizing", {"target_size": [12, 12], "preserve_aspect_ratio": True})
    assert result.image.shape == (6, 12, 3)
    rgba = np.concatenate((rgb, np.full((6, 12, 1), 200, dtype=np.uint8)), axis=2)
    result = run_one(rgba, "resizing", {"target_size": [12, 12], "preserve_aspect_ratio": True, "padding": "reflect"})
    assert result.image.shape == (12, 12, 4)
    for params in ({"target_size": [0, 10]}, {"target_size": [10, 10], "preserve_aspect_ratio": False}, {"target_size": [10, 10], "interpolation": "invented"}):
        failed = run_one(rgb, "resizing", params)
        assert failed.operation_counts["failed"] == 1


def test_grayscale_rgb_luminance_rgba_alpha_and_existing_gray():
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    gray = run_one(rgb, "grayscale_conversion", {"method": "Rec. 709 luminance"})
    np.testing.assert_array_equal(gray.image, np.array([[54, 182, 18]], dtype=np.uint8))
    assert gray.output_mode == "L"
    rgba = np.concatenate((rgb, np.array([[[0], [128], [255]]], dtype=np.uint8)), axis=2)
    gray_alpha = run_one(rgba, "grayscale_conversion", {"method": "Rec. 709 luminance", "alpha_behavior": "preserve"})
    assert gray_alpha.output_mode == "LA"
    np.testing.assert_array_equal(gray_alpha.image[..., 1], rgba[..., 3])
    already = run_one(np.array([[1, 2]], dtype=np.uint8), "grayscale_conversion", {"method": "Rec. 709 luminance"})
    assert already.operation_counts["executed"] == 0
    assert already.operation_counts["skipped"] == 1
    np.testing.assert_array_equal(already.image, [[1, 2]])


def test_policy_result_integration_and_pending_approval_is_not_executed():
    source = np.tile(np.arange(100, 111, dtype=np.uint8), (12, 1))
    load_result = loaded(source)
    profile = profile_image(load_result)
    policy_result = generate_image_policy(profile)
    assert policy_result.recommendations[0].recommendation_id == "image:clahe"
    pending = preprocess_image(load_result, policy_result, [])
    assert pending.operation_counts["recommended"] == 1
    assert pending.operation_counts["pending"] == 1
    assert pending.operation_counts["executed"] == 0
    assert pending.pending_recommendation_ids == ["image:clahe"]
    approved = preprocess_image(load_result, policy_result, ["image:clahe"])
    assert approved.operation_counts["executed"] == 1


def test_rejected_unknown_and_unsupported_recommendations_are_not_executed():
    source = np.zeros((4, 4), dtype=np.uint8)
    rejected_rec = recommendation("clahe", {"clip_limit": 2, "tile_grid_size": [8, 8]}, approval="rejected")
    rejected = preprocess_image(loaded(source), policy(rejected_rec), [rejected_rec.recommendation_id])
    assert rejected.operation_counts["rejected"] == 1
    assert rejected.operation_counts["executed"] == 0

    unknown = preprocess_image(loaded(source), policy(), ["image:absent"])
    assert unknown.status == "failed"
    assert unknown.failed_operations[0].reason == "unknown_recommendation_id"
    assert unknown.operation_counts["executed"] == 0

    unsupported_rec = recommendation("unknown_op", {})
    unsupported = preprocess_image(loaded(source), policy(unsupported_rec), [unsupported_rec.recommendation_id])
    assert unsupported.failed_operations[0].reason == "unsupported_operation"
    assert unsupported.operation_counts["executed"] == 0


def test_partial_failure_preserves_success_history_and_original_array():
    source = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    before = source.copy()
    normalize = recommendation("intensity_normalization", {"output_range": [0, 255], "output_dtype": "uint8"}, rid="step:1")
    bad_resize = recommendation("resizing", {"target_size": [0, 10]}, rid="step:2")
    policy_result = policy(normalize, bad_resize)
    policy_snapshot = asdict(policy_result)
    result = preprocess_image(loaded(source), policy_result, ["step:1", "step:2"])
    assert result.status == "partial_failure"
    assert result.operation_counts["executed"] == 1
    assert result.operation_counts["failed"] == 1
    assert result.transformation_history[0].recommendation_id == "step:1"
    np.testing.assert_array_equal(result.image, [[0, 85], [170, 255]])
    np.testing.assert_array_equal(source, before)
    assert asdict(policy_result) == policy_snapshot


def test_order_and_result_accounting_match_successful_history():
    source = np.arange(64, dtype=np.uint8).reshape(8, 8)
    first = recommendation("denoising", {"method": "gaussian", "kernel_size": 3, "sigma": 1}, rid="first")
    second = recommendation("intensity_normalization", {"output_range": [0, 255], "output_dtype": "uint8"}, rid="second")
    result = preprocess_image(loaded(source), policy(first, second), ["second", "first"])
    assert [item.recommendation_id for item in result.transformation_history] == ["first", "second"]
    assert [item.order for item in result.transformation_history] == [1, 2]
    assert result.operation_counts["executed"] == len(result.transformation_history) == 2
    assert result.operation_counts["approved"] == 2


def test_float_normalization_output_can_feed_later_grayscale_operation():
    source = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [20, 40, 60]]], dtype=np.uint8)
    normalize = recommendation("intensity_normalization", {
        "output_range": [0.0, 1.0], "source_dtype": "uint8", "source_bit_depth": 8,
    }, rid="normalize")
    grayscale = recommendation("grayscale_conversion", {"method": "Rec. 709 luminance"}, rid="gray")
    result = preprocess_image(loaded(source), policy(normalize, grayscale), ["normalize", "gray"])
    assert result.status == "success"
    assert result.image.dtype == np.float32
    assert result.image.ndim == 2
    assert [item.operation for item in result.transformation_history] == ["intensity_normalization", "grayscale_conversion"]


def test_failed_operation_does_not_mutate_source_and_loader_metadata_is_preserved():
    source = np.arange(16, dtype=np.uint8).reshape(4, 4)
    load_result = loaded(source)
    metadata_before = asdict(load_result.metadata)
    rec = recommendation("intensity_normalization", {"output_range": [2, 2]})
    result = preprocess_image(load_result, policy(rec), [rec.recommendation_id])
    assert result.status == "failed"
    np.testing.assert_array_equal(source, load_result.image)
    assert asdict(load_result.metadata) == metadata_before
    assert result.output_metadata["source_metadata"] == metadata_before
