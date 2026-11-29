"""Explainable before/after measurements for already processed images.

This module only measures arrays; it never applies image transformations.
Image-quality metrics are descriptive measurements and do not indicate clinical
quality, diagnostic accuracy, or suitability for a medical task.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Literal, Optional, Sequence

import numpy as np

from backend.data_loader.image_loader import ImageLoadResult
from backend.policy_engine.image_policy import ImagePolicyRecommendation, ImagePolicyResult
from backend.preprocessing.image_preprocessor import (
    ImageOperationIssue,
    ImagePreprocessingResult,
    ImageTransformationRecord,
)


TransparentPixelPolicy = Literal["exclude_fully_transparent", "include"]


@dataclass
class ImageHistogramSummary:
    bins: int
    range_minimum: float
    range_maximum: float
    counts: list[int]
    entropy_bits: float


@dataclass
class ImageIntensityMetrics:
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
    allowed_intensity_range: Optional[tuple[float, float]]
    range_basis: str


@dataclass
class ImageQualityMetrics:
    mean_brightness_normalized: Optional[float]
    contrast_standard_deviation_normalized: Optional[float]
    contrast_percentile_range_normalized: Optional[float]
    laplacian_variance_normalized: Optional[float]
    entropy_bits: float
    clipped_pixel_percentage: Optional[float]
    clipping_tolerance: Optional[float]
    fully_transparent_pixel_count: int
    fully_transparent_pixel_percentage: float
    visible_pixel_count: int


@dataclass
class ImageStructureMetrics:
    width: int
    height: int
    aspect_ratio: float
    mode: str
    channel_representation: str
    channels: int
    dtype: str
    bit_depth: int
    memory_usage_bytes: int
    array_shape: tuple[int, ...]


@dataclass
class ImageImageMetrics:
    structure: ImageStructureMetrics
    intensity: ImageIntensityMetrics
    quality: ImageQualityMetrics
    channel_statistics: dict[str, ImageIntensityMetrics] = field(default_factory=dict)
    alpha_statistics: Optional[ImageIntensityMetrics] = None


@dataclass
class ImageMetricComparison:
    metric: str
    original_value: Any
    processed_value: Any
    change: Optional[float] = None
    comparable: bool = True
    reason: Optional[str] = None


@dataclass
class ImagePixelDifference:
    mean_absolute_difference: float
    maximum_absolute_difference: float
    changed_pixel_percentage: float
    compared_pixel_count: int
    compared_channel_count: int
    intensity_scale: str


@dataclass
class ImageOperationSummary:
    recommended: int
    approved: int
    rejected: int
    pending: int
    executed: int
    skipped: int
    failed: int
    successful_operation_counts: dict[str, int]
    transformation_history: list[ImageTransformationRecord]
    recommended_ids: list[str]
    approved_ids: list[str]
    rejected_ids: list[str]
    pending_ids: list[str]
    skipped_operations: list[ImageOperationIssue]
    failed_operations: list[ImageOperationIssue]
    reported_preprocessing_counts: dict[str, int]
    approval_accounting_complete: bool
    accounting_consistent: bool
    discrepancies: list[str] = field(default_factory=list)


@dataclass
class ImageImpactResult:
    original_metrics: ImageImageMetrics
    processed_metrics: ImageImageMetrics
    comparisons: list[ImageMetricComparison]
    structural_changes: list[str]
    pixel_difference: Optional[ImagePixelDifference]
    pixel_difference_skip_reason: Optional[str]
    transformation_accounting: ImageOperationSummary
    warnings: list[str]
    execution_status: str
    processing_duration_seconds: Optional[float]
    metric_calculation_duration_seconds: float
    assumptions_and_limitations: list[str]


def _array_mode(array: np.ndarray) -> str:
    if array.ndim == 2:
        return "L"
    return {2: "LA", 3: "RGB", 4: "RGBA"}[array.shape[2]]


def _validate_array(array: Any, label: str) -> np.ndarray:
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{label} image must be a NumPy array")
    if array.size == 0 or array.ndim not in (2, 3) or array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError(f"{label} image must be non-empty with 2 or 3 dimensions")
    if array.ndim == 3 and array.shape[2] not in (2, 3, 4):
        raise ValueError(f"{label} image must have 2 (LA), 3 (RGB), or 4 (RGBA) channels")
    if array.dtype not in (np.dtype("uint8"), np.dtype("uint16"), np.dtype("float32")):
        raise ValueError(f"{label} image dtype must be uint8, uint16, or float32")
    if array.dtype == np.dtype("float32") and not np.all(np.isfinite(array)):
        raise ValueError(f"{label} float32 image contains non-finite pixel values")
    return array


def _configured_float_range(preprocessing: ImagePreprocessingResult) -> Optional[tuple[float, float]]:
    for record in reversed(preprocessing.transformation_history):
        if record.operation == "intensity_normalization":
            value = record.parameters.get("output_range")
            if isinstance(value, (list, tuple)) and len(value) == 2:
                try:
                    low, high = float(value[0]), float(value[1])
                except (TypeError, ValueError):
                    return None
                if math.isfinite(low) and math.isfinite(high) and low < high:
                    return low, high
    return None


def _range_for(array: np.ndarray, configured: Optional[tuple[float, float]]) -> tuple[Optional[tuple[float, float]], str]:
    if configured is not None:
        return configured, "configured normalization output range from successful transformation record"
    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        return (float(info.min), float(info.max)), f"full {array.dtype.name} dtype range"
    values = array[..., :-1] if array.ndim == 3 and array.shape[2] in (2, 4) else array
    low, high = float(np.min(values)), float(np.max(values))
    if low < high:
        return (low, high), "observed float32 range; no configured output range was recorded"
    return None, "float32 intensity range is unknown because the image is constant and no range was recorded"


def _histogram(values: np.ndarray, intensity_range: Optional[tuple[float, float]], bins: int = 256) -> ImageHistogramSummary:
    flat = np.asarray(values).reshape(-1)
    if intensity_range is None:
        if flat.size:
            low, high = float(np.min(flat)), float(np.max(flat))
            if low == high:
                low, high = low - 0.5, high + 0.5
        else:
            low, high = 0.0, 1.0
    else:
        low, high = intensity_range
        if low == high:
            low, high = low - 0.5, high + 0.5
        if flat.size:
            low = min(low, float(np.min(flat)))
            high = max(high, float(np.max(flat)))
            if low == high:
                low, high = low - 0.5, high + 0.5
    counts, _ = np.histogram(flat, bins=bins, range=(low, high))
    total = int(counts.sum())
    if total:
        probabilities = counts[counts > 0].astype(np.float64) / total
        entropy = float(-np.sum(probabilities * np.log2(probabilities)))
    else:
        entropy = 0.0
    return ImageHistogramSummary(bins, float(low), float(high), counts.astype(np.int64).tolist(), entropy)


def _stats(values: np.ndarray, intensity_range: Optional[tuple[float, float]], range_basis: str) -> ImageIntensityMetrics:
    flat = np.asarray(values).reshape(-1)
    histogram = _histogram(flat, intensity_range)
    if flat.size == 0:
        return ImageIntensityMetrics(0, None, None, None, None, None, None, None, None, None,
                                    None, None, histogram, intensity_range, range_basis)
    p1, p25, p75, p99 = np.percentile(flat, [1, 25, 75, 99])
    minimum, maximum = float(np.min(flat)), float(np.max(flat))
    return ImageIntensityMetrics(
        int(flat.size), minimum, maximum,
        float(np.mean(flat, dtype=np.float64)), float(np.median(flat)),
        float(np.std(flat, dtype=np.float64)), float(p1), float(p25), float(p75), float(p99),
        maximum - minimum, float(p99 - p1), histogram, intensity_range, range_basis,
    )


def _image_metrics(
    array: np.ndarray,
    mode: str,
    *,
    configured_range: Optional[tuple[float, float]],
    alpha_range: Optional[tuple[float, float]],
    clipping_range: Optional[tuple[float, float]],
    transparent_pixel_policy: TransparentPixelPolicy,
) -> ImageImageMetrics:
    height, width = array.shape[:2]
    channels = 1 if array.ndim == 2 else int(array.shape[2])
    allowed_range, range_basis = _range_for(array, configured_range)
    alpha_image = array.ndim == 3 and channels in (2, 4)
    alpha = array[..., -1] if alpha_image else None
    transparent = alpha == 0 if alpha is not None else None
    transparent_count = int(np.count_nonzero(transparent)) if transparent is not None else 0
    visible = None
    if transparent is not None and transparent_pixel_policy == "exclude_fully_transparent":
        visible = ~transparent

    if array.ndim == 2:
        luminance = array.astype(np.float64, copy=False)
        channel_values = {"grayscale": array}
    elif channels in (2, 4):
        color = array[..., :1] if channels == 2 else array[..., :3]
        if channels == 2:
            luminance = color[..., 0].astype(np.float64, copy=False)
            channel_values = {"grayscale": color[..., 0]}
        else:
            rgb = color.astype(np.float64, copy=False)
            luminance = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
            channel_values = {name: color[..., index] for index, name in enumerate(("red", "green", "blue"))}
    else:
        rgb = array.astype(np.float64, copy=False)
        luminance = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        channel_values = {name: array[..., index] for index, name in enumerate(("red", "green", "blue"))}

    selected_luminance = luminance.reshape(-1) if visible is None else luminance[visible]
    intensity = _stats(selected_luminance, allowed_range, range_basis)
    channels_stats = {
        name: _stats(values.reshape(-1) if visible is None else values[visible], allowed_range, range_basis)
        for name, values in channel_values.items()
    }
    alpha_stats = _stats(alpha, alpha_range or allowed_range, "source alpha dtype range" if alpha_range else range_basis) if alpha is not None else None

    if intensity.mean is None:
        brightness = contrast = percentile_contrast = sharpness = None
    else:
        if allowed_range is not None and allowed_range[1] > allowed_range[0]:
            scale = allowed_range[1] - allowed_range[0]
            brightness = (intensity.mean - allowed_range[0]) / scale
            contrast = (intensity.standard_deviation or 0.0) / scale
            percentile_contrast = (intensity.percentile_dynamic_range or 0.0) / scale
            normalized = (luminance - allowed_range[0]) / scale
        else:
            brightness = contrast = percentile_contrast = None
            observed_low, observed_high = float(np.min(luminance)), float(np.max(luminance))
            normalized = np.zeros_like(luminance) if observed_low == observed_high else (luminance - observed_low) / (observed_high - observed_low)
        padded = np.pad(normalized, ((1, 1), (1, 1)), mode="edge")
        lap = -4 * padded[1:-1, 1:-1] + padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
        sharpness_values = lap.reshape(-1) if visible is None else lap[visible]
        sharpness = float(np.var(sharpness_values, dtype=np.float64)) if sharpness_values.size else None

    if np.issubdtype(array.dtype, np.integer):
        boundary_range = clipping_range or (float(np.iinfo(array.dtype).min), float(np.iinfo(array.dtype).max))
        tolerance = 0.5 if clipping_range is not None else 0.0
    else:
        boundary_range = clipping_range
        tolerance = (clipping_range[1] - clipping_range[0]) * 1e-6 if clipping_range else None
    if boundary_range is None:
        clipped_percentage = None
    else:
        low, high = boundary_range
        pixel_values = array[..., :-1] if alpha_image else array
        if pixel_values.ndim == 3 and pixel_values.shape[2] == 1:
            pixel_values = pixel_values[..., 0]
        if pixel_values.ndim == 3:
            at_boundary = np.any(
                (pixel_values <= low + tolerance) | (pixel_values >= high - tolerance), axis=2
            )
        else:
            at_boundary = (pixel_values <= low + tolerance) | (pixel_values >= high - tolerance)
        selected = at_boundary.reshape(-1) if visible is None else at_boundary[visible]
        clipped_percentage = float(np.count_nonzero(selected) * 100 / selected.size) if selected.size else None

    quality = ImageQualityMetrics(
        mean_brightness_normalized=brightness,
        contrast_standard_deviation_normalized=contrast,
        contrast_percentile_range_normalized=percentile_contrast,
        laplacian_variance_normalized=sharpness,
        entropy_bits=intensity.histogram.entropy_bits,
        clipped_pixel_percentage=clipped_percentage,
        clipping_tolerance=tolerance,
        fully_transparent_pixel_count=transparent_count,
        fully_transparent_pixel_percentage=transparent_count * 100 / (width * height),
        visible_pixel_count=int(intensity.sample_count),
    )
    structure = ImageStructureMetrics(
        width=int(width), height=int(height), aspect_ratio=float(width / height), mode=mode,
        channel_representation=_array_mode(array),
        channels=channels, dtype=array.dtype.name, bit_depth=array.dtype.itemsize * 8,
        memory_usage_bytes=int(array.nbytes), array_shape=tuple(int(dim) for dim in array.shape),
    )
    return ImageImageMetrics(structure, intensity, quality, channels_stats, alpha_stats)


def _comparison(metric: str, before: Any, after: Any, *, comparable: bool = True, reason: Optional[str] = None) -> ImageMetricComparison:
    change: Optional[float]
    if comparable and isinstance(before, (int, float)) and not isinstance(before, bool) and isinstance(after, (int, float)) and not isinstance(after, bool):
        change = float(after - before)
    else:
        change = None
    return ImageMetricComparison(metric, before, after, change, comparable, reason)


def _pixel_difference(
    before: np.ndarray,
    after: np.ndarray,
    before_mode: str,
    after_mode: str,
    transparent_pixel_policy: TransparentPixelPolicy,
    before_range: Optional[tuple[float, float]],
    after_range: Optional[tuple[float, float]],
) -> tuple[Optional[ImagePixelDifference], Optional[str]]:
    if before.shape[:2] != after.shape[:2]:
        return None, "Image dimensions differ; spatially aligned pixel comparison is unavailable."
    if before_mode != after_mode:
        return None, f"Image modes differ ({before_mode} versus {after_mode}); channel representations are incompatible."
    if before.dtype != after.dtype:
        return None, f"Image dtypes differ ({before.dtype.name} versus {after.dtype.name}); no common intensity scale was established."
    if np.issubdtype(before.dtype, np.floating) and before_range != after_range:
        return None, "Float32 intensity ranges differ; no shared pixel-comparison scale was established."
    if before.shape != after.shape:
        return None, "Array shapes differ; channel representations are incompatible."
    before_alpha = before_mode in {"LA", "RGBA"}
    if before.ndim == 2:
        left, right = before, after
        mask = None
    elif before_alpha:
        left, right = before[..., :-1], after[..., :-1]
        if transparent_pixel_policy == "exclude_fully_transparent":
            mask = (before[..., -1] != 0) & (after[..., -1] != 0)
        else:
            mask = None
    else:
        left, right, mask = before, after, None
    delta = np.abs(left.astype(np.float64) - right.astype(np.float64))
    if mask is not None:
        if not np.any(mask):
            return None, "No pixels are visible in both images under the configured transparency policy."
        delta_for_pixels = delta[mask]
        changed = np.any(left[mask] != right[mask], axis=1) if left.ndim == 3 else left[mask] != right[mask]
        compared_pixels = int(np.count_nonzero(mask))
    else:
        delta_for_pixels = delta.reshape(-1)
        changed = np.any(left != right, axis=2).reshape(-1) if left.ndim == 3 else (left != right).reshape(-1)
        compared_pixels = int(left.shape[0] * left.shape[1])
    return ImagePixelDifference(
        mean_absolute_difference=float(np.mean(delta_for_pixels)),
        maximum_absolute_difference=float(np.max(delta_for_pixels)) if delta_for_pixels.size else 0.0,
        changed_pixel_percentage=float(np.count_nonzero(changed) * 100 / compared_pixels),
        compared_pixel_count=compared_pixels,
        compared_channel_count=int(left.shape[2]) if left.ndim == 3 else 1,
        intensity_scale=f"shared {before.dtype.name} scale",
    ), None


def _operation_summary(
    policy: ImagePolicyResult,
    preprocessing: ImagePreprocessingResult,
    approved_ids: Optional[Sequence[str]],
    warnings: list[str],
) -> ImageOperationSummary:
    recommendations = policy.recommendations
    if any(not isinstance(item, ImagePolicyRecommendation) for item in recommendations):
        raise ValueError("policy.recommendations contains an invalid recommendation")
    by_id = {item.recommendation_id: item for item in recommendations}
    discrepancies: list[str] = []
    declared = dict(preprocessing.operation_counts)
    history = list(preprocessing.transformation_history)
    executed = len(history)
    for required_count in ("recommended", "approved", "rejected", "pending", "executed", "skipped", "failed"):
        if required_count not in declared:
            discrepancies.append(f"Preprocessing operation_counts is missing {required_count!r}.")
    if declared.get("executed") != executed:
        discrepancies.append(
            f"Preprocessing reported executed={declared.get('executed')!r}, but transformation_history contains {executed} successful record(s)."
        )
    if len({item.recommendation_id for item in history}) != len(history):
        discrepancies.append("Successful transformation history contains duplicate recommendation IDs.")

    approval_complete = approved_ids is not None
    if approved_ids is None:
        observed = {record.recommendation_id for record in history}
        observed.update(item.recommendation_id for item in preprocessing.skipped_operations if item.recommendation_id)
        observed.update(item.recommendation_id for item in preprocessing.failed_operations if item.recommendation_id in by_id)
        observed.update(item.recommendation_id for item in recommendations if item.approval_status == "approved")
        effective_approved = observed
        warnings.append("Approved recommendation IDs were not supplied; approval count is inferred from recorded execution outcomes and is incomplete if approved operations were never reached.")
    else:
        effective_approved = set(approved_ids)
        unknown = effective_approved - set(by_id)
        if unknown:
            discrepancies.append(f"Approved ID(s) are absent from ImagePolicyResult: {sorted(unknown)}")

    rejected_ids = {item.recommendation_id for item in recommendations if item.approval_status == "rejected"}
    rejected_ids.update(item.recommendation_id for item in preprocessing.rejected_operations if item.recommendation_id)
    unexpected_rejected = rejected_ids - set(by_id)
    if unexpected_rejected:
        discrepancies.append(f"Rejected operation(s) are absent from ImagePolicyResult: {sorted(unexpected_rejected)}")
    valid_approved = {rid for rid in effective_approved if rid in by_id and rid not in rejected_ids}
    overlap = effective_approved & rejected_ids
    if overlap:
        discrepancies.append(f"Recommendation(s) are both explicitly approved and rejected: {sorted(overlap)}")
    pending_ids = {item.recommendation_id for item in recommendations} - valid_approved - rejected_ids
    executed_ids = {record.recommendation_id for record in history}
    unexpected_executed = executed_ids - set(by_id)
    if unexpected_executed:
        discrepancies.append(f"Executed record(s) are absent from ImagePolicyResult: {sorted(unexpected_executed)}")
    if executed_ids & rejected_ids:
        discrepancies.append(f"Rejected recommendation(s) appear in successful history: {sorted(executed_ids & rejected_ids)}")
    if approved_ids is not None and executed_ids - effective_approved:
        discrepancies.append(f"Successful record(s) were not included in the explicit approved ID list: {sorted(executed_ids - effective_approved)}")
    failed_ids = {item.recommendation_id for item in preprocessing.failed_operations if item.recommendation_id}
    if executed_ids & failed_ids:
        discrepancies.append(f"Recommendation(s) appear in both successful and failed records: {sorted(executed_ids & failed_ids)}")
    for count_name, records in (
        ("skipped", preprocessing.skipped_operations),
        ("failed", preprocessing.failed_operations),
    ):
        reported = declared.get(count_name)
        if reported is not None and reported != len(records):
            discrepancies.append(f"Preprocessing reported {count_name}={reported}, but its issue list contains {len(records)} record(s).")

    expected_counts = {
        "recommended": len(recommendations), "rejected": len(rejected_ids),
        "pending": len(pending_ids), "executed": executed,
        "skipped": len(preprocessing.skipped_operations), "failed": len(preprocessing.failed_operations),
    }
    if approved_ids is not None:
        expected_counts["approved"] = len(valid_approved)
    for name, expected in expected_counts.items():
        if name in declared and declared[name] != expected:
            discrepancies.append(f"Preprocessing reported {name}={declared[name]}, but policy/result accounting supports {expected}.")

    operation_counts: dict[str, int] = {}
    for record in history:
        operation_counts[record.operation] = operation_counts.get(record.operation, 0) + 1
    if discrepancies:
        warnings.extend(discrepancies)
    return ImageOperationSummary(
        recommended=len(recommendations), approved=len(valid_approved), rejected=len(rejected_ids),
        pending=len(pending_ids), executed=executed,
        skipped=len(preprocessing.skipped_operations), failed=len(preprocessing.failed_operations),
        successful_operation_counts=operation_counts, transformation_history=history,
        recommended_ids=[item.recommendation_id for item in recommendations],
        approved_ids=[item.recommendation_id for item in recommendations if item.recommendation_id in valid_approved],
        rejected_ids=[item.recommendation_id for item in recommendations if item.recommendation_id in rejected_ids],
        pending_ids=[item.recommendation_id for item in recommendations if item.recommendation_id in pending_ids],
        skipped_operations=list(preprocessing.skipped_operations),
        failed_operations=list(preprocessing.failed_operations),
        reported_preprocessing_counts=declared, approval_accounting_complete=approval_complete,
        accounting_consistent=not discrepancies, discrepancies=discrepancies,
    )


def measure_image_impact(
    original: ImageLoadResult,
    processed: ImagePreprocessingResult,
    policy: ImagePolicyResult,
    *,
    approved_recommendation_ids: Optional[Sequence[str]] = None,
    processing_duration_seconds: Optional[float] = None,
    transparent_pixel_policy: TransparentPixelPolicy = "exclude_fully_transparent",
) -> ImageImpactResult:
    """Compare an original image with an already produced preprocessing result."""
    if not isinstance(original, ImageLoadResult):
        raise TypeError("original must be an ImageLoadResult")
    if not original.success:
        raise ValueError(f"Cannot measure impact for unsuccessful image load: {original.error or original.status}")
    if not isinstance(processed, ImagePreprocessingResult):
        raise TypeError("processed must be an ImagePreprocessingResult")
    if processed.status not in {"success", "partial_failure", "skipped", "no_operations_executed"}:
        raise ValueError(f"Cannot measure an unusable preprocessing result with status {processed.status!r}")
    if not isinstance(policy, ImagePolicyResult):
        raise TypeError("policy must be an ImagePolicyResult")
    if not isinstance(policy.recommendations, list):
        raise ValueError("policy.recommendations must be a list")
    if not isinstance(processed.output_metadata, dict):
        raise ValueError("processed.output_metadata must be a dictionary")
    if not isinstance(processed.transformation_history, list):
        raise ValueError("processed.transformation_history must be a list")
    if not isinstance(processed.operation_counts, dict):
        raise ValueError("processed.operation_counts must be a dictionary")
    if any(not isinstance(record, ImageTransformationRecord) for record in processed.transformation_history):
        raise ValueError("processed.transformation_history contains an invalid record")
    if (not isinstance(processed.skipped_operations, list) or not isinstance(processed.failed_operations, list)
            or not isinstance(processed.rejected_operations, list)
            or any(not isinstance(issue, ImageOperationIssue) for issue in processed.skipped_operations + processed.failed_operations + processed.rejected_operations)):
        raise ValueError("processed operation issue lists contain invalid records")
    if transparent_pixel_policy not in {"exclude_fully_transparent", "include"}:
        raise ValueError("transparent_pixel_policy must be 'exclude_fully_transparent' or 'include'")
    if approved_recommendation_ids is not None and (
        isinstance(approved_recommendation_ids, str)
        or not isinstance(approved_recommendation_ids, (list, tuple, set, frozenset))
        or any(not isinstance(item, str) for item in approved_recommendation_ids)
    ):
        raise TypeError("approved_recommendation_ids must contain strings")

    before = _validate_array(original.image, "original")
    after = _validate_array(processed.image, "processed")
    warnings = list(original.warnings) + list(processed.warnings)
    before_mode = str(original.metadata.decoded_mode) if original.metadata is not None else _array_mode(before)
    actual_before_mode = _array_mode(before)
    aliases = {"I;16": "L", "I;16B": "L", "I": "L", "1": "L"}
    if aliases.get(before_mode, before_mode) != actual_before_mode:
        warnings.append(f"Original loader mode {before_mode!r} disagrees with array representation {actual_before_mode!r}; array shape is used for metrics.")
        before_mode = actual_before_mode
    after_mode = _array_mode(after)
    if processed.output_mode != after_mode:
        warnings.append(f"Preprocessing output_mode {processed.output_mode!r} disagrees with array representation {after_mode!r}; array shape is used for metrics.")

    configured_range = _configured_float_range(processed)
    start = time.perf_counter()
    source_alpha_range = _range_for(before, None)[0]
    before_metrics = _image_metrics(before, before_mode, configured_range=None, alpha_range=source_alpha_range,
                                    clipping_range=None, transparent_pixel_policy=transparent_pixel_policy)
    after_metrics = _image_metrics(after, after_mode, configured_range=configured_range, alpha_range=source_alpha_range,
                                   clipping_range=configured_range, transparent_pixel_policy=transparent_pixel_policy)
    comparisons: list[ImageMetricComparison] = []

    def structural(name: str, left: Any, right: Any) -> None:
        comparisons.append(_comparison(name, left, right, comparable=True))

    bstruct, astruct = before_metrics.structure, after_metrics.structure
    for key in ("width", "height", "aspect_ratio", "mode", "channel_representation", "channels", "dtype", "bit_depth", "memory_usage_bytes"):
        structural(f"structure.{key}", getattr(bstruct, key), getattr(astruct, key))
    comparisons.append(_comparison("structure.memory_change_bytes", bstruct.memory_usage_bytes, astruct.memory_usage_bytes))

    before_stats, after_stats = before_metrics.intensity, after_metrics.intensity
    same_scale = before.dtype == after.dtype and (
        np.issubdtype(before.dtype, np.integer)
        or before_metrics.intensity.allowed_intensity_range == after_metrics.intensity.allowed_intensity_range
    )
    scale_reason = None if same_scale else "Raw intensity units/ranges differ; absolute change is not comparable without a shared scale."
    for key in ("minimum", "maximum", "mean", "median", "standard_deviation", "percentile_1", "percentile_25", "percentile_75", "percentile_99", "dynamic_range", "percentile_dynamic_range"):
        before_value = getattr(before_stats, key)
        after_value = getattr(after_stats, key)
        values_available = before_value is not None and after_value is not None
        comparisons.append(_comparison(
            f"intensity.{key}", before_value, after_value,
            comparable=same_scale and values_available,
            reason=scale_reason if not same_scale else ("Intensity statistic is unavailable for an empty visible-pixel set." if not values_available else None),
        ))
    float_range_uncertain = "observed float32 range" in after_metrics.intensity.range_basis
    quality_domain_comparable = not float_range_uncertain
    domain_reason = "Processed float32 range was inferred from observed values, not an independently configured intensity domain."
    comparisons.extend([
        _comparison("quality.mean_brightness_normalized", before_metrics.quality.mean_brightness_normalized, after_metrics.quality.mean_brightness_normalized,
                    comparable=quality_domain_comparable and before_metrics.quality.mean_brightness_normalized is not None and after_metrics.quality.mean_brightness_normalized is not None,
                    reason=domain_reason if float_range_uncertain else None),
        _comparison("quality.contrast_standard_deviation_normalized", before_metrics.quality.contrast_standard_deviation_normalized, after_metrics.quality.contrast_standard_deviation_normalized,
                    comparable=quality_domain_comparable and before_metrics.quality.contrast_standard_deviation_normalized is not None and after_metrics.quality.contrast_standard_deviation_normalized is not None,
                    reason=domain_reason if float_range_uncertain else None),
        _comparison("quality.contrast_percentile_range_normalized", before_metrics.quality.contrast_percentile_range_normalized, after_metrics.quality.contrast_percentile_range_normalized,
                    comparable=quality_domain_comparable and before_metrics.quality.contrast_percentile_range_normalized is not None and after_metrics.quality.contrast_percentile_range_normalized is not None,
                    reason=domain_reason if float_range_uncertain else None),
        _comparison("quality.laplacian_variance_normalized", before_metrics.quality.laplacian_variance_normalized, after_metrics.quality.laplacian_variance_normalized,
                    comparable=quality_domain_comparable and before_metrics.quality.laplacian_variance_normalized is not None and after_metrics.quality.laplacian_variance_normalized is not None,
                    reason=domain_reason if float_range_uncertain else None),
        _comparison("quality.entropy_bits", before_metrics.quality.entropy_bits, after_metrics.quality.entropy_bits,
                    comparable=not float_range_uncertain, reason=domain_reason if float_range_uncertain else None),
        _comparison("quality.clipped_pixel_percentage", before_metrics.quality.clipped_pixel_percentage, after_metrics.quality.clipped_pixel_percentage,
                    comparable=before_metrics.quality.clipped_pixel_percentage is not None and after_metrics.quality.clipped_pixel_percentage is not None,
                    reason="Allowed clipping boundaries are unavailable for at least one image." if before_metrics.quality.clipped_pixel_percentage is None or after_metrics.quality.clipped_pixel_percentage is None else None),
    ])
    if before_metrics.alpha_statistics is not None and after_metrics.alpha_statistics is not None:
        alpha_same_scale = before.dtype == after.dtype
        alpha_reason = None if alpha_same_scale else "Alpha dtype changed; raw alpha values use different representations."
        for key in ("minimum", "maximum", "mean", "standard_deviation"):
            comparisons.append(_comparison(f"alpha.{key}", getattr(before_metrics.alpha_statistics, key),
                                           getattr(after_metrics.alpha_statistics, key),
                                           comparable=alpha_same_scale, reason=alpha_reason))

    pixel_diff, pixel_skip_reason = _pixel_difference(
        before, after, _array_mode(before), _array_mode(after), transparent_pixel_policy,
        before_metrics.intensity.allowed_intensity_range, after_metrics.intensity.allowed_intensity_range,
    )
    structural_changes: list[str] = []
    operations = {record.operation for record in processed.transformation_history}
    if (bstruct.width, bstruct.height) != (astruct.width, astruct.height):
        cause = " An executed resizing recommendation is recorded." if "resizing" in operations else " No resizing operation is recorded, so the dimension change is unexplained by transformation history."
        structural_changes.append(f"Image dimensions changed from {bstruct.width}x{bstruct.height} to {astruct.width}x{astruct.height}; this is not treated as an error.{cause}")
    if bstruct.aspect_ratio != astruct.aspect_ratio:
        structural_changes.append(f"Aspect ratio changed from {bstruct.aspect_ratio:.6g} to {astruct.aspect_ratio:.6g}; check resize padding and rounding choices.")
    if bstruct.channel_representation != astruct.channel_representation or bstruct.channels != astruct.channels:
        cause = " An executed grayscale_conversion recommendation is recorded." if "grayscale_conversion" in operations else " No grayscale_conversion record explains the channel/mode change."
        structural_changes.append(f"Image representation changed from {bstruct.mode}/{bstruct.channels} channel(s) to {astruct.mode}/{astruct.channels} channel(s).{cause}")
    elif bstruct.mode != astruct.mode:
        structural_changes.append(f"Mode label changed from {bstruct.mode} to {astruct.mode}; channel representation remained {bstruct.channel_representation}.")
    if bstruct.dtype != astruct.dtype:
        cause = " An executed intensity_normalization recommendation is recorded." if "intensity_normalization" in operations else " No intensity_normalization record explains the dtype change."
        structural_changes.append(f"Image dtype changed from {bstruct.dtype} to {astruct.dtype}.{cause}")
    if bstruct.memory_usage_bytes != astruct.memory_usage_bytes:
        structural_changes.append(f"Array memory changed by {astruct.memory_usage_bytes - bstruct.memory_usage_bytes} byte(s); this reflects dimensions, channels, or dtype and is not an error by itself.")

    metric_duration = time.perf_counter() - start
    summary = _operation_summary(policy, processed, approved_recommendation_ids, warnings)
    if processed.status == "partial_failure":
        warnings.append("Preprocessing ended with a partial failure; reported metrics describe the partial output and successful history only.")
    if pixel_skip_reason:
        warnings.append("Pixel-level differences were not calculated: " + pixel_skip_reason)
    warnings.append("Contrast, brightness, sharpness, entropy, and clipping are descriptive measurements; none establishes clinical image quality or diagnostic benefit.")
    if any(metric.allowed_intensity_range is None for metric in (before_metrics.intensity, after_metrics.intensity)) or float_range_uncertain:
        warnings.append("At least one intensity domain could not be established; normalized brightness/contrast or clipping may be unavailable.")
    if processing_duration_seconds is None:
        processing_duration_seconds = processed.output_metadata.get("processing_duration_seconds")
    if processing_duration_seconds is not None:
        if isinstance(processing_duration_seconds, bool) or not isinstance(processing_duration_seconds, (int, float)) or not math.isfinite(float(processing_duration_seconds)) or processing_duration_seconds < 0:
            warnings.append("Invalid processing_duration_seconds was supplied; duration is reported as unavailable.")
            processing_duration_seconds = None
        else:
            processing_duration_seconds = float(processing_duration_seconds)
    assumptions = [
        "RGB luminance uses Rec. 709 coefficients in RGB channel order.",
        f"Fully transparent pixels are {'excluded from color/luminance metrics' if transparent_pixel_policy == 'exclude_fully_transparent' else 'included in color/luminance metrics'}; alpha statistics always use all pixels.",
        "Integer histograms use the full dtype range; float32 histograms use a recorded normalization range or observed range. Entropy uses 256 bins.",
        "Float32 clipping is measured only when a range is known; its near-boundary tolerance is one millionth of the configured range span.",
        "Sharpness is variance of a 4-neighbor Laplacian after range normalization; it depends on image content and dimensions.",
        "Pixel differences require identical dimensions, mode, channel shape, and dtype; no resampling or implicit intensity conversion is performed.",
        "PSNR and SSIM are not calculated because the original is not assumed to be ground truth.",
    ]
    return ImageImpactResult(
        original_metrics=before_metrics, processed_metrics=after_metrics,
        comparisons=comparisons, structural_changes=structural_changes,
        pixel_difference=pixel_diff, pixel_difference_skip_reason=pixel_skip_reason,
        transformation_accounting=summary, warnings=warnings,
        execution_status=processed.status,
        processing_duration_seconds=processing_duration_seconds,
        metric_calculation_duration_seconds=float(metric_duration),
        assumptions_and_limitations=assumptions,
    )
