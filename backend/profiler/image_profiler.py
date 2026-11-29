"""Deterministic, UI-independent profiling for loaded 2D images.

Quality flags in this module are screening heuristics, not medical image
standards. No operation is recommended or applied by the image profiler.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Literal, Optional

import numpy as np

from backend.data_loader.image_loader import ImageLoadResult


_LUMINANCE_COEFFICIENTS = (0.2126, 0.7152, 0.0722)
_CHANNEL_NAMES = ("red", "green", "blue")


@dataclass(frozen=True)
class ImageProfilerConfig:
    """Configurable, normalized thresholds for image-quality heuristics.

    Threshold fractions are relative to the integer dtype's full possible
    range, not estimated from each image. They are generic starting points and
    are not clinical or modality-specific standards. Blur classification is
    disabled unless a caller supplies a threshold because Laplacian variance
    depends on resolution and image content.
    """

    histogram_bins: int = 256
    underexposure_threshold: Optional[float] = 0.10
    overexposure_threshold: Optional[float] = 0.90
    low_contrast_std_threshold: Optional[float] = 0.05
    low_contrast_percentile_range_threshold: Optional[float] = 0.10
    near_constant_std_threshold: Optional[float] = 0.005
    clipped_pixel_fraction_threshold: Optional[float] = 0.01
    blur_laplacian_variance_threshold: Optional[float] = None
    transparent_pixel_policy: Literal["exclude_fully_transparent", "include"] = "exclude_fully_transparent"


@dataclass
class ImageBasicProperties:
    width: int
    height: int
    aspect_ratio: float
    channels: int
    original_mode: str
    decoded_mode: str
    dtype: str
    bit_depth: int
    array_shape: tuple[int, ...]
    memory_usage_bytes: int
    minimum_pixel_value: int
    maximum_pixel_value: int
    metadata_consistent: bool
    metadata_discrepancies: list[str] = field(default_factory=list)


@dataclass
class ImageHistogramSummary:
    """Compact, fixed-range histogram used for entropy and display."""

    bins: int
    range_minimum: float
    range_maximum_exclusive: float
    counts: list[int]
    entropy_bits: float


@dataclass
class ImageIntensityStatistics:
    sample_count: int
    minimum: Optional[float]
    maximum: Optional[float]
    mean: Optional[float]
    median: Optional[float]
    standard_deviation: Optional[float]
    percentile_1: Optional[float]
    percentile_25: Optional[float]
    percentile_75: Optional[float]
    percentile_99: Optional[float]
    dynamic_range: Optional[float]
    percentile_dynamic_range: Optional[float]
    histogram: ImageHistogramSummary


@dataclass
class ImageChannelStatistics:
    channel: str
    statistics: ImageIntensityStatistics


@dataclass
class ImageQualityIndicators:
    mean_brightness_normalized: Optional[float]
    contrast_standard_deviation_normalized: Optional[float]
    contrast_percentile_range_normalized: Optional[float]
    laplacian_variance_normalized: Optional[float]
    entropy_bits: float
    fraction_at_minimum_intensity: Optional[float]
    fraction_at_maximum_intensity: Optional[float]
    fraction_with_clipped_channels: Optional[float]
    fully_transparent_pixel_count: int
    fully_transparent_pixel_fraction: float
    visible_pixel_count: int
    possible_underexposure: bool
    possible_overexposure: bool
    low_contrast_candidate: bool
    near_constant_image: bool
    possible_blur: Optional[bool]
    high_saturation_or_clipping: bool


@dataclass
class ImageFinding:
    finding_id: str
    description: str
    evidence: dict[str, Any]
    severity: Optional[str] = None
    confidence: Optional[float] = None


@dataclass
class ImageProfileResult:
    basic_properties: ImageBasicProperties
    intensity_statistics: ImageIntensityStatistics
    channel_statistics: list[ImageChannelStatistics]
    alpha_statistics: Optional[ImageIntensityStatistics]
    quality_indicators: ImageQualityIndicators
    detected_characteristics: list[ImageFinding]
    warnings: list[str] = field(default_factory=list)
    profiling_metadata: dict[str, Any] = field(default_factory=dict)


def _validate_config(config: ImageProfilerConfig) -> None:
    if isinstance(config.histogram_bins, bool) or not isinstance(config.histogram_bins, int):
        raise ValueError("histogram_bins must be an integer")
    if not 2 <= config.histogram_bins <= 4096:
        raise ValueError("histogram_bins must be between 2 and 4096")
    for name in (
        "underexposure_threshold",
        "overexposure_threshold",
        "low_contrast_std_threshold",
        "low_contrast_percentile_range_threshold",
        "near_constant_std_threshold",
        "clipped_pixel_fraction_threshold",
    ):
        value = getattr(config, name)
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ValueError(f"{name} must be None or a finite fraction between 0 and 1")
    if (
        config.underexposure_threshold is not None
        and config.overexposure_threshold is not None
        and config.underexposure_threshold >= config.overexposure_threshold
    ):
        raise ValueError("underexposure_threshold must be less than overexposure_threshold")
    blur_threshold = config.blur_laplacian_variance_threshold
    if blur_threshold is not None and (
        isinstance(blur_threshold, bool)
        or not isinstance(blur_threshold, (int, float))
        or not math.isfinite(float(blur_threshold))
        or blur_threshold < 0
    ):
        raise ValueError("blur_laplacian_variance_threshold must be None or finite and non-negative")
    if config.transparent_pixel_policy not in {"exclude_fully_transparent", "include"}:
        raise ValueError("transparent_pixel_policy must be 'exclude_fully_transparent' or 'include'")


def _check_loaded_image(load_result: ImageLoadResult) -> tuple[np.ndarray, Any]:
    if not isinstance(load_result, ImageLoadResult):
        raise TypeError("load_result must be an ImageLoadResult returned by load_image")
    if not load_result.success:
        reason = load_result.error or f"loader status is {load_result.status!r}"
        raise ValueError(f"Cannot profile an unsuccessful image load: {reason}")
    if load_result.metadata is None:
        raise ValueError("Successful ImageLoadResult is missing image metadata")
    if not isinstance(load_result.image, np.ndarray):
        raise TypeError("ImageLoadResult.image must be a NumPy array")
    image = load_result.image
    if image.size == 0 or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("Image array must have non-zero width and height")
    if image.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        raise ValueError("Image array dtype must be uint8 or uint16")
    if image.ndim == 2:
        pass
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        pass
    else:
        raise ValueError("Image array must have shape (height, width), (height, width, 3), or (height, width, 4)")
    return image, load_result.metadata


def _metadata_discrepancies(image: np.ndarray, metadata: Any, channels: int) -> list[str]:
    height, width = image.shape[:2]
    actual = {
        "width": int(width),
        "height": int(height),
        "channels": channels,
        "dtype": str(image.dtype),
        "bit_depth": int(image.dtype.itemsize * 8),
    }
    discrepancies = []
    for name, actual_value in actual.items():
        metadata_value = getattr(metadata, name, None)
        if metadata_value != actual_value:
            discrepancies.append(f"{name}: loader metadata={metadata_value!r}, array={actual_value!r}")
    return discrepancies


def _entropy(counts: np.ndarray) -> float:
    total = int(counts.sum())
    if total == 0:
        return 0.0
    probabilities = counts[counts > 0].astype(np.float64) / total
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _histogram(
    values: np.ndarray,
    *,
    bins: int,
    maximum_exclusive: int,
) -> ImageHistogramSummary:
    counts, _ = np.histogram(values, bins=bins, range=(0, maximum_exclusive))
    counts = counts.astype(np.int64, copy=False)
    return ImageHistogramSummary(
        bins=bins,
        range_minimum=0.0,
        range_maximum_exclusive=float(maximum_exclusive),
        counts=counts.tolist(),
        entropy_bits=_entropy(counts),
    )


def _intensity_statistics(
    values: np.ndarray,
    *,
    bins: int,
    maximum_exclusive: int,
) -> ImageIntensityStatistics:
    flat = np.asarray(values).reshape(-1)
    histogram = _histogram(flat, bins=bins, maximum_exclusive=maximum_exclusive)
    if flat.size == 0:
        return ImageIntensityStatistics(
            sample_count=0,
            minimum=None,
            maximum=None,
            mean=None,
            median=None,
            standard_deviation=None,
            percentile_1=None,
            percentile_25=None,
            percentile_75=None,
            percentile_99=None,
            dynamic_range=None,
            percentile_dynamic_range=None,
            histogram=histogram,
        )

    p1, p25, p75, p99 = np.percentile(flat, [1, 25, 75, 99])
    minimum = float(np.min(flat))
    maximum = float(np.max(flat))
    return ImageIntensityStatistics(
        sample_count=int(flat.size),
        minimum=minimum,
        maximum=maximum,
        mean=float(np.mean(flat, dtype=np.float64)),
        median=float(np.median(flat)),
        standard_deviation=float(np.std(flat, dtype=np.float64)),
        percentile_1=float(p1),
        percentile_25=float(p25),
        percentile_75=float(p75),
        percentile_99=float(p99),
        dynamic_range=maximum - minimum,
        percentile_dynamic_range=float(p99 - p1),
        histogram=histogram,
    )


def _laplacian_variance(normalized_luminance: np.ndarray, visible_mask: Optional[np.ndarray]) -> float:
    """Variance of a 4-neighbor Laplacian; a sharpness heuristic, not a standard."""
    padded = np.pad(normalized_luminance, ((1, 1), (1, 1)), mode="edge")
    center = padded[1:-1, 1:-1]
    laplacian = np.empty_like(normalized_luminance, dtype=np.float32)
    np.multiply(center, -4.0, out=laplacian)
    laplacian += padded[:-2, 1:-1]
    laplacian += padded[2:, 1:-1]
    laplacian += padded[1:-1, :-2]
    laplacian += padded[1:-1, 2:]
    values = laplacian.reshape(-1) if visible_mask is None else laplacian[visible_mask]
    return float(np.var(values, dtype=np.float64)) if values.size else 0.0


def _finding(
    finding_id: str,
    description: str,
    evidence: dict[str, Any],
    severity: Optional[str] = None,
) -> ImageFinding:
    return ImageFinding(finding_id, description, evidence, severity=severity)


def profile_image(
    load_result: ImageLoadResult,
    *,
    config: Optional[ImageProfilerConfig] = None,
) -> ImageProfileResult:
    """Profile a successful image load without modifying its NumPy array.

    Grayscale images are analyzed at their stored intensity values. RGB and
    RGBA luminance uses Rec. 709 coefficients (0.2126 R + 0.7152 G + 0.0722 B)
    in Pillow's RGB channel order. Fully transparent RGBA pixels are excluded
    from luminance, RGB channel, contrast, sharpness, clipping, and entropy
    calculations by default; their alpha values are summarized separately.
    Partially transparent RGB values are included without compositing because
    the intended background color is unknown.

    Histograms use a fixed full dtype range divided into ``histogram_bins``
    equal-width bins. Entropy is Shannon entropy in bits from those normalized
    histogram counts. Brightness, contrast, and clipping thresholds are
    normalized against the dtype maximum. They are heuristics, not medical
    quality standards. Laplacian variance is reported but is not classified as
    blur unless a caller supplies ``blur_laplacian_variance_threshold``.
    """
    if config is None:
        config = ImageProfilerConfig()
    if not isinstance(config, ImageProfilerConfig):
        raise TypeError("config must be an ImageProfilerConfig")
    _validate_config(config)
    image, metadata = _check_loaded_image(load_result)

    height, width = image.shape[:2]
    is_grayscale = image.ndim == 2
    is_rgba = image.ndim == 3 and image.shape[2] == 4
    channels = 1 if is_grayscale else int(image.shape[2])
    dtype_maximum = int(np.iinfo(image.dtype).max)
    dtype_range_exclusive = dtype_maximum + 1
    metadata_discrepancies = _metadata_discrepancies(image, metadata, channels)
    warnings = list(load_result.warnings)
    if metadata_discrepancies:
        warnings.append("Loader metadata disagrees with the image array: " + "; ".join(metadata_discrepancies))

    fully_transparent_mask: Optional[np.ndarray] = None
    alpha_statistics: Optional[ImageIntensityStatistics] = None
    fully_transparent_pixel_count = 0
    if is_rgba:
        alpha = image[..., 3]
        alpha_statistics = _intensity_statistics(
            alpha, bins=config.histogram_bins, maximum_exclusive=dtype_range_exclusive
        )
        fully_transparent_mask = alpha == 0
        fully_transparent_pixel_count = int(np.count_nonzero(fully_transparent_mask))

    if is_grayscale:
        luminance = image
    elif channels in (3, 4):
        rgb = image[..., :3]
        coefficients = np.asarray(_LUMINANCE_COEFFICIENTS, dtype=np.float32)
        luminance = np.einsum("...c,c->...", rgb, coefficients, dtype=np.float32, optimize=True)
    else:  # Guarded above; retained to keep the accepted channel contract explicit.
        raise ValueError("Image must be grayscale, RGB, or RGBA")

    visible_mask: Optional[np.ndarray] = None
    if (
        is_rgba
        and config.transparent_pixel_policy == "exclude_fully_transparent"
        and fully_transparent_mask is not None
        and np.any(fully_transparent_mask)
    ):
        visible_mask = ~fully_transparent_mask
        if not np.any(visible_mask):
            warnings.append("All pixels are fully transparent; visible-pixel statistics are unavailable.")

    def select_visible(values: np.ndarray) -> np.ndarray:
        if visible_mask is None:
            return values
        return values[visible_mask]

    visible_luminance = select_visible(luminance)
    intensity_statistics = _intensity_statistics(
        visible_luminance,
        bins=config.histogram_bins,
        maximum_exclusive=dtype_range_exclusive,
    )

    if is_grayscale:
        channel_names = ["grayscale"]
        channel_arrays = [image]
    else:
        channel_names = list(_CHANNEL_NAMES)
        channel_arrays = [image[..., index] for index in range(3)]
    channel_statistics = [
        ImageChannelStatistics(
            channel=name,
            statistics=_intensity_statistics(
                select_visible(values),
                bins=config.histogram_bins,
                maximum_exclusive=dtype_range_exclusive,
            ),
        )
        for name, values in zip(channel_names, channel_arrays)
    ]

    if intensity_statistics.mean is None:
        brightness = contrast_std = percentile_range = None
        minimum_fraction = maximum_fraction = clipped_fraction = None
        laplacian_variance = 0.0
    else:
        brightness = intensity_statistics.mean / dtype_maximum
        contrast_std = (intensity_statistics.standard_deviation or 0.0) / dtype_maximum
        percentile_range = (intensity_statistics.percentile_dynamic_range or 0.0) / dtype_maximum
        visible_values = visible_luminance.reshape(-1)
        minimum_fraction = float(np.count_nonzero(visible_values == 0) / visible_values.size)
        maximum_fraction = float(np.count_nonzero(visible_values == dtype_maximum) / visible_values.size)
        if is_grayscale:
            clipped = (image == 0) | (image == dtype_maximum)
        else:
            rgb = image[..., :3]
            clipped = np.any((rgb == 0) | (rgb == dtype_maximum), axis=2)
        clipped_values = clipped.reshape(-1) if visible_mask is None else clipped[visible_mask]
        clipped_fraction = float(np.count_nonzero(clipped_values) / clipped_values.size)
        normalized_luminance = np.asarray(luminance, dtype=np.float32) / dtype_maximum
        laplacian_variance = _laplacian_variance(normalized_luminance, visible_mask)

    quality = ImageQualityIndicators(
        mean_brightness_normalized=brightness,
        contrast_standard_deviation_normalized=contrast_std,
        contrast_percentile_range_normalized=percentile_range,
        laplacian_variance_normalized=laplacian_variance,
        entropy_bits=intensity_statistics.histogram.entropy_bits,
        fraction_at_minimum_intensity=minimum_fraction,
        fraction_at_maximum_intensity=maximum_fraction,
        fraction_with_clipped_channels=clipped_fraction,
        fully_transparent_pixel_count=fully_transparent_pixel_count,
        fully_transparent_pixel_fraction=fully_transparent_pixel_count / (width * height),
        visible_pixel_count=int(intensity_statistics.sample_count),
        possible_underexposure=(
            brightness is not None
            and config.underexposure_threshold is not None
            and brightness <= config.underexposure_threshold
        ),
        possible_overexposure=(
            brightness is not None
            and config.overexposure_threshold is not None
            and brightness >= config.overexposure_threshold
        ),
        low_contrast_candidate=(
            contrast_std is not None
            and (
                (config.low_contrast_std_threshold is not None
                 and contrast_std <= config.low_contrast_std_threshold)
                or (config.low_contrast_percentile_range_threshold is not None
                    and percentile_range is not None
                    and percentile_range <= config.low_contrast_percentile_range_threshold)
            )
        ),
        near_constant_image=(
            contrast_std is not None
            and config.near_constant_std_threshold is not None
            and contrast_std <= config.near_constant_std_threshold
        ),
        possible_blur=(
            None if config.blur_laplacian_variance_threshold is None
            else laplacian_variance <= config.blur_laplacian_variance_threshold
        ),
        high_saturation_or_clipping=(
            clipped_fraction is not None
            and config.clipped_pixel_fraction_threshold is not None
            and clipped_fraction >= config.clipped_pixel_fraction_threshold
        ),
    )

    findings: list[ImageFinding] = []
    if is_grayscale:
        findings.append(_finding("grayscale_image", "Image contains one grayscale intensity channel.", {"mode": metadata.decoded_mode}))
    else:
        findings.append(_finding("color_image", "Image contains RGB color channels.", {"mode": metadata.decoded_mode, "channels": channels}))
    if fully_transparent_pixel_count:
        findings.append(_finding(
            "transparent_pixels_present",
            "RGBA image contains fully transparent pixels.",
            {"fully_transparent_pixel_count": fully_transparent_pixel_count,
             "fully_transparent_pixel_fraction": quality.fully_transparent_pixel_fraction,
             "transparent_pixel_policy": config.transparent_pixel_policy},
        ))
    if quality.possible_underexposure:
        findings.append(_finding(
            "possible_underexposure",
            "Mean luminance is below the configured normalized brightness threshold.",
            {"mean_brightness_normalized": brightness,
             "threshold": config.underexposure_threshold},
            severity="review",
        ))
    if quality.possible_overexposure:
        findings.append(_finding(
            "possible_overexposure",
            "Mean luminance is above the configured normalized brightness threshold.",
            {"mean_brightness_normalized": brightness,
             "threshold": config.overexposure_threshold},
            severity="review",
        ))
    if quality.low_contrast_candidate:
        findings.append(_finding(
            "low_contrast_candidate",
            "Luminance variation or percentile range is below a configured screening threshold.",
            {"contrast_standard_deviation_normalized": contrast_std,
             "contrast_percentile_range_normalized": percentile_range,
             "standard_deviation_threshold": config.low_contrast_std_threshold,
             "percentile_range_threshold": config.low_contrast_percentile_range_threshold},
            severity="review",
        ))
    if quality.near_constant_image:
        findings.append(_finding(
            "near_constant_image",
            "Normalized luminance standard deviation is at or below the configured near-constant threshold.",
            {"contrast_standard_deviation_normalized": contrast_std,
             "threshold": config.near_constant_std_threshold},
            severity="review",
        ))
    if quality.possible_blur is True:
        findings.append(_finding(
            "possible_blur",
            "Laplacian variance is below the caller-configured sharpness threshold; this is a resolution- and content-dependent heuristic.",
            {"laplacian_variance_normalized": laplacian_variance,
             "threshold": config.blur_laplacian_variance_threshold,
             "method": "variance of a 4-neighbor Laplacian on normalized luminance"},
            severity="review",
        ))
    if quality.high_saturation_or_clipping:
        findings.append(_finding(
            "high_saturation_or_clipping",
            "A large fraction of visible pixels contains at least one channel at the dtype minimum or maximum.",
            {"fraction_with_clipped_channels": clipped_fraction,
             "threshold": config.clipped_pixel_fraction_threshold},
            severity="review",
        ))

    basic = ImageBasicProperties(
        width=int(width),
        height=int(height),
        aspect_ratio=float(width / height),
        channels=channels,
        original_mode=str(metadata.original_mode),
        decoded_mode=str(metadata.decoded_mode),
        dtype=str(image.dtype),
        bit_depth=int(image.dtype.itemsize * 8),
        array_shape=tuple(int(value) for value in image.shape),
        memory_usage_bytes=int(image.nbytes),
        minimum_pixel_value=int(np.min(image)),
        maximum_pixel_value=int(np.max(image)),
        metadata_consistent=not metadata_discrepancies,
        metadata_discrepancies=metadata_discrepancies,
    )
    profiling_metadata = {
        "profiler": "image_profiler",
        "histogram_bins": config.histogram_bins,
        "histogram_range": [0, dtype_range_exclusive],
        "luminance_formula": "Rec. 709: 0.2126 R + 0.7152 G + 0.0722 B",
        "rgb_channel_order": "RGB",
        "transparent_pixel_policy": config.transparent_pixel_policy,
        "sharpness_method": "variance of a 4-neighbor Laplacian on normalized luminance",
        "heuristic_thresholds": asdict(config),
        "intensity_sample_count": intensity_statistics.sample_count,
    }
    return ImageProfileResult(
        basic_properties=basic,
        intensity_statistics=intensity_statistics,
        channel_statistics=channel_statistics,
        alpha_statistics=alpha_statistics,
        quality_indicators=quality,
        detected_characteristics=findings,
        warnings=warnings,
        profiling_metadata=profiling_metadata,
    )
