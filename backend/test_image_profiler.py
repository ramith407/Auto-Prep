"""Synthetic regression tests for the UI-independent image profiler."""

from dataclasses import asdict

import numpy as np
import pytest

from backend.data_loader.image_loader import ImageLoadResult, ImageMetadata
from backend.profiler.image_profiler import ImageProfilerConfig, profile_image


def loaded(array: np.ndarray) -> ImageLoadResult:
    height, width = array.shape[:2]
    channels = 1 if array.ndim == 2 else array.shape[2]
    if array.ndim == 2:
        mode = "I;16" if array.dtype == np.uint16 else "L"
    else:
        mode = "RGBA" if channels == 4 else "RGB"
    return ImageLoadResult(
        status="success",
        image=array,
        metadata=ImageMetadata(
            filename="synthetic.png", source_format="PNG", original_mode=mode,
            decoded_mode=mode, width=width, height=height, channels=channels,
            dtype=str(array.dtype), bit_depth=array.dtype.itemsize * 8,
            file_size_bytes=array.nbytes, color_mode="grayscale" if array.ndim == 2 else mode.lower(),
        ),
    )


def finding_ids(result):
    return {finding.finding_id for finding in result.detected_characteristics}


def test_grayscale_uint8_statistics_and_shape_are_exact():
    pixels = np.array([[0, 10, 20], [30, 40, 50]], dtype=np.uint8)
    result = profile_image(loaded(pixels))
    stats = result.intensity_statistics

    assert (result.basic_properties.width, result.basic_properties.height) == (3, 2)
    assert result.basic_properties.aspect_ratio == 1.5
    assert result.basic_properties.channels == 1
    assert result.basic_properties.array_shape == (2, 3)
    assert result.basic_properties.dtype == "uint8"
    assert result.basic_properties.bit_depth == 8
    assert result.basic_properties.memory_usage_bytes == pixels.nbytes
    assert (stats.minimum, stats.maximum, stats.mean, stats.median) == (0.0, 50.0, 25.0, 25.0)
    assert stats.standard_deviation == pytest.approx(np.std(pixels))
    assert stats.percentile_1 == pytest.approx(0.5)
    assert stats.percentile_25 == pytest.approx(12.5)
    assert stats.percentile_75 == pytest.approx(37.5)
    assert stats.percentile_99 == pytest.approx(49.5)
    assert stats.dynamic_range == 50
    assert stats.percentile_dynamic_range == pytest.approx(49)
    assert sum(stats.histogram.counts) == pixels.size
    assert stats.histogram.bins == 256
    assert "grayscale_image" in finding_ids(result)


def test_uint16_values_and_histogram_range_are_preserved():
    pixels = np.array([[0, 1000], [40000, 65535]], dtype=np.uint16)
    result = profile_image(loaded(pixels))
    assert result.basic_properties.dtype == "uint16"
    assert result.basic_properties.bit_depth == 16
    assert result.intensity_statistics.mean == pytest.approx(26633.75)
    assert result.intensity_statistics.dynamic_range == 65535
    assert result.intensity_statistics.histogram.range_maximum_exclusive == 65536
    assert sum(result.intensity_statistics.histogram.counts) == 4


def test_rgb_channel_order_and_rec709_luminance():
    pixels = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    result = profile_image(loaded(pixels))
    assert [item.channel for item in result.channel_statistics] == ["red", "green", "blue"]
    assert [item.statistics.mean for item in result.channel_statistics] == [85.0, 85.0, 85.0]
    assert result.intensity_statistics.mean == pytest.approx((0.2126 + 0.7152 + 0.0722) * 255 / 3)
    assert result.profiling_metadata["rgb_channel_order"] == "RGB"
    assert "color_image" in finding_ids(result)


def test_rgba_alpha_separate_and_transparent_rgb_excluded_by_default():
    pixels = np.array([[[255, 255, 255, 0], [20, 40, 60, 255]]], dtype=np.uint8)
    result = profile_image(loaded(pixels))
    assert result.alpha_statistics is not None
    assert result.alpha_statistics.minimum == 0
    assert result.alpha_statistics.maximum == 255
    assert result.intensity_statistics.sample_count == 1
    assert result.channel_statistics[0].statistics.mean == 20
    assert result.quality_indicators.fully_transparent_pixel_count == 1
    assert result.quality_indicators.visible_pixel_count == 1
    assert result.profiling_metadata["transparent_pixel_policy"] == "exclude_fully_transparent"
    assert "transparent_pixels_present" in finding_ids(result)

    included = profile_image(loaded(pixels), config=ImageProfilerConfig(transparent_pixel_policy="include"))
    assert included.intensity_statistics.sample_count == 2
    assert included.channel_statistics[0].statistics.mean == pytest.approx(137.5)


def test_dark_bright_low_contrast_and_clipping_findings_are_configurable():
    dark = profile_image(loaded(np.full((4, 4), 10, dtype=np.uint8)))
    assert dark.quality_indicators.possible_underexposure
    assert dark.quality_indicators.near_constant_image
    assert dark.quality_indicators.possible_blur is None
    assert {"possible_underexposure", "near_constant_image", "low_contrast_candidate"} <= finding_ids(dark)

    bright = profile_image(loaded(np.full((4, 4), 250, dtype=np.uint8)))
    assert bright.quality_indicators.possible_overexposure

    config = ImageProfilerConfig(
        underexposure_threshold=0.01,
        overexposure_threshold=0.99,
        low_contrast_std_threshold=0.0,
        low_contrast_percentile_range_threshold=0.0,
        near_constant_std_threshold=0.0,
        clipped_pixel_fraction_threshold=0.5,
    )
    adjusted = profile_image(loaded(np.array([[0, 255], [30, 60]], dtype=np.uint8)), config=config)
    assert not adjusted.quality_indicators.possible_underexposure
    assert not adjusted.quality_indicators.possible_overexposure
    assert adjusted.quality_indicators.high_saturation_or_clipping


def test_high_contrast_uniform_and_nearly_constant_metrics():
    uniform = profile_image(loaded(np.full((8, 8), 100, dtype=np.uint8)))
    assert uniform.intensity_statistics.standard_deviation == 0
    assert uniform.quality_indicators.near_constant_image
    assert uniform.quality_indicators.fraction_at_minimum_intensity == 0
    assert uniform.quality_indicators.fraction_at_maximum_intensity == 0

    high = profile_image(loaded(np.tile(np.array([0, 255], dtype=np.uint8), (8, 4))))
    assert high.intensity_statistics.dynamic_range == 255
    assert high.quality_indicators.contrast_standard_deviation_normalized > 0.4

    almost = np.full((4, 4), 100, dtype=np.uint8)
    almost[0, 0] = 101
    assert profile_image(loaded(almost)).quality_indicators.near_constant_image


def test_sharpness_heuristic_distinguishes_checkerboard_from_blur():
    checker = np.indices((32, 32)).sum(axis=0) % 2 * 255
    sharp = loaded(checker.astype(np.uint8))
    # A box-filtered checkerboard yields a constant image and a lower Laplacian variance.
    blurred_pixels = np.full((32, 32), 128, dtype=np.uint8)
    sharp_result = profile_image(sharp, config=ImageProfilerConfig(blur_laplacian_variance_threshold=0.01))
    blurred_result = profile_image(loaded(blurred_pixels), config=ImageProfilerConfig(blur_laplacian_variance_threshold=0.01))
    assert sharp_result.quality_indicators.laplacian_variance_normalized > blurred_result.quality_indicators.laplacian_variance_normalized
    assert sharp_result.quality_indicators.possible_blur is False
    assert blurred_result.quality_indicators.possible_blur is True
    assert "possible_blur" in finding_ids(blurred_result)


def test_deterministic_results_and_input_immutability():
    pixels = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    before = pixels.copy()
    first = profile_image(loaded(pixels))
    second = profile_image(loaded(pixels))
    assert asdict(first) == asdict(second)
    np.testing.assert_array_equal(pixels, before)


def test_metadata_mismatch_is_reported_without_trusting_wrong_dimensions():
    array = np.zeros((2, 3), dtype=np.uint8)
    result = loaded(array)
    result.metadata.width = 99
    profiled = profile_image(result)
    assert profiled.basic_properties.width == 3
    assert not profiled.basic_properties.metadata_consistent
    assert any("width" in warning for warning in profiled.warnings)


@pytest.mark.parametrize("bad", [None, object()])
def test_invalid_result_types_raise_clear_errors(bad):
    with pytest.raises(TypeError, match="ImageLoadResult"):
        profile_image(bad)


def test_failed_load_and_invalid_array_shapes_or_dtypes_are_rejected():
    with pytest.raises(ValueError, match="unsuccessful"):
        profile_image(ImageLoadResult(status="error", error="broken"))
    for array in (
        np.empty((0, 3), dtype=np.uint8),
        np.zeros((2, 2, 2), dtype=np.uint8),
        np.zeros((2, 2), dtype=np.float32),
    ):
        with pytest.raises(ValueError, match="Image array"):
            profile_image(loaded(array))


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError, match="histogram_bins"):
        profile_image(loaded(np.zeros((2, 2), dtype=np.uint8)), config=ImageProfilerConfig(histogram_bins=1))
    with pytest.raises(ValueError, match="underexposure_threshold"):
        profile_image(
            loaded(np.zeros((2, 2), dtype=np.uint8)),
            config=ImageProfilerConfig(underexposure_threshold=0.8, overexposure_threshold=0.2),
        )
