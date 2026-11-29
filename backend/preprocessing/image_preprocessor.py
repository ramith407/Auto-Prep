"""Execute explicitly approved image policy recommendations.

This module applies only operations present in an ``ImagePolicyResult`` whose
recommendation IDs were explicitly approved by the caller. It never mutates
the loader result, its array, or the policy result.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Optional

import cv2
import numpy as np

from backend.data_loader.image_loader import ImageLoadResult
from backend.policy_engine.image_policy import ImagePolicyRecommendation, ImagePolicyResult


@dataclass
class ImageTransformationRecord:
    recommendation_id: str
    operation: str
    order: int
    parameters: dict[str, Any]
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    input_dtype: str
    output_dtype: str


@dataclass
class ImageOperationIssue:
    recommendation_id: Optional[str]
    operation: Optional[str]
    reason: str
    details: Optional[str] = None


@dataclass
class ImagePreprocessingResult:
    image: np.ndarray
    output_mode: str
    output_metadata: dict[str, Any]
    status: str
    transformation_history: list[ImageTransformationRecord] = field(default_factory=list)
    skipped_operations: list[ImageOperationIssue] = field(default_factory=list)
    failed_operations: list[ImageOperationIssue] = field(default_factory=list)
    rejected_operations: list[ImageOperationIssue] = field(default_factory=list)
    pending_recommendation_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    operation_counts: dict[str, int] = field(default_factory=dict)


_INTERPOLATIONS = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "lanczos4": cv2.INTER_LANCZOS4,
}
_PADDING = {
    "constant": cv2.BORDER_CONSTANT,
    "reflect": cv2.BORDER_REFLECT,
    "reflect_101": cv2.BORDER_REFLECT_101,
    "replicate": cv2.BORDER_REPLICATE,
}
_SUPPORTED_OPERATIONS = {"clahe", "intensity_normalization", "denoising", "resizing", "grayscale_conversion"}


def _validate_image_result(load_result: ImageLoadResult) -> tuple[np.ndarray, Any]:
    if not isinstance(load_result, ImageLoadResult):
        raise TypeError("load_result must be an ImageLoadResult returned by load_image")
    if not load_result.success:
        raise ValueError(f"Cannot preprocess an unsuccessful image load: {load_result.error or load_result.status}")
    if load_result.metadata is None or not isinstance(load_result.image, np.ndarray):
        raise ValueError("Successful ImageLoadResult must contain an image array and metadata")
    image = load_result.image
    if image.size == 0 or image.ndim not in (2, 3) or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("Image must be a non-empty 2D array or channel-last color array")
    if image.ndim == 3 and image.shape[2] not in (2, 3, 4):
        raise ValueError("Color image must have 2 (grayscale-alpha), 3 (RGB), or 4 (RGBA) channels")
    if image.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        raise ValueError("Image preprocessing supports uint8 and uint16 arrays")
    return image, load_result.metadata


def _output_mode(image: np.ndarray) -> str:
    if image.ndim == 2:
        return "L"
    return {2: "LA", 3: "RGB", 4: "RGBA"}[image.shape[2]]


def _numeric_pair(value: Any, label: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} must contain exactly two numbers")
    low, high = value
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)) for item in value):
        raise ValueError(f"{label} values must be finite numbers")
    if low >= high:
        raise ValueError(f"{label} minimum must be less than its maximum")
    return float(low), float(high)


def _clahe(image: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    clip = params.get("clip_limit")
    grid = params.get("tile_grid_size")
    if isinstance(clip, bool) or not isinstance(clip, (int, float)) or not math.isfinite(float(clip)) or clip <= 0:
        raise ValueError("CLAHE clip_limit must be a finite number greater than zero")
    if not isinstance(grid, (list, tuple)) or len(grid) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in grid):
        raise ValueError("CLAHE tile_grid_size must contain two positive integers")
    if image.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        raise ValueError("CLAHE supports uint8 and uint16 grayscale, and uint8 RGB/RGBA")
    if image.ndim == 2:
        channel = image
        convert_back = None
    elif image.ndim == 3 and image.shape[2] == 2:
        channel = image[..., 0]
        convert_back = "LA"
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        if image.dtype != np.uint8:
            raise ValueError("Color CLAHE currently supports uint8 RGB/RGBA only; uint16 color conversion is not safely supported")
        rgb = image[..., :3]
        ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
        channel = ycrcb[..., 0]
        convert_back = ycrcb
    else:
        raise ValueError("CLAHE supports grayscale, RGB, and RGBA images")
    clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(grid[0]), int(grid[1])))
    enhanced = clahe.apply(channel)
    if convert_back is None:
        output = enhanced
    elif isinstance(convert_back, str) and convert_back == "LA":
        output = np.stack((enhanced, image[..., 1]), axis=2)
    else:
        converted = convert_back.copy()
        converted[..., 0] = enhanced
        rgb_output = cv2.cvtColor(converted, cv2.COLOR_YCrCb2RGB)
        if image.shape[2] == 4:
            output = np.concatenate((rgb_output, image[..., 3:4]), axis=2)
        else:
            output = rgb_output
    color_space = "YCrCb Y channel" if image.ndim == 3 and image.shape[2] in (3, 4) else "grayscale"
    return output, {"clip_limit": float(clip), "tile_grid_size": [int(grid[0]), int(grid[1])], "color_space": color_space}


def _normalize(image: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    target_low, target_high = _numeric_pair(params.get("output_range"), "normalization output_range")
    is_integer_input = np.issubdtype(image.dtype, np.integer)
    if not is_integer_input and image.dtype != np.dtype("float32"):
        raise ValueError("normalization supports uint8, uint16, or intermediate float32 images")
    maximum = float(np.iinfo(image.dtype).max) if is_integer_input else None
    explicit_dtype = params.get("output_dtype")
    if explicit_dtype in (None, "caller/preprocessor choice"):
        # Normalized fractional ranges and ranges outside the source integer
        # domain use float32. Integer pixel ranges retain the source dtype.
        output_dtype = np.dtype("float32") if (not is_integer_input or target_low < 0 or target_high > maximum or (target_low >= 0 and target_high <= 1)) else image.dtype
    else:
        try:
            output_dtype = np.dtype(explicit_dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError("normalization output_dtype must be uint8, uint16, or float32") from exc
        if output_dtype not in (np.dtype("uint8"), np.dtype("uint16"), np.dtype("float32")):
            raise ValueError("normalization output_dtype must be uint8, uint16, or float32")
    if np.issubdtype(output_dtype, np.integer):
        output_maximum = float(np.iinfo(output_dtype).max)
        if target_low < 0 or target_high > output_maximum:
            raise ValueError(f"normalization output_range must fit {output_dtype} values [0, {output_maximum:g}]")
    elif target_low < -np.finfo(output_dtype).max or target_high > np.finfo(output_dtype).max:
        raise ValueError("normalization output_range exceeds the supported float32 range")
    has_alpha = image.ndim == 3 and image.shape[2] in (2, 4)
    pixel_channels = image[..., :-1] if has_alpha else image
    values = pixel_channels.astype(np.float64, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError("normalization input contains non-finite intensity values")
    observed_minimum = float(np.min(values))
    observed_maximum = float(np.max(values))
    if observed_minimum == observed_maximum:
        scaled = np.full(values.shape, target_low, dtype=np.float64)
    else:
        scaled = target_low + (values - observed_minimum) * ((target_high - target_low) / (observed_maximum - observed_minimum))
    if np.issubdtype(output_dtype, np.integer):
        scaled = np.rint(scaled)
        scaled = np.clip(scaled, 0, np.iinfo(output_dtype).max)
    transformed = scaled.astype(output_dtype)
    if has_alpha:
        if np.issubdtype(output_dtype, np.integer) and float(np.max(image[..., -1])) > np.iinfo(output_dtype).max:
            raise ValueError("alpha values do not fit the requested integer output dtype and cannot be preserved")
        alpha = image[..., -1:].astype(output_dtype, copy=False)
        output = np.concatenate((transformed, alpha), axis=2)
    else:
        output = transformed
    return output, {
        "observed_input_range": [observed_minimum, observed_maximum],
        "output_range": [target_low, target_high], "output_dtype": str(output_dtype),
        "quantization": "rounded to nearest integer" if np.issubdtype(output_dtype, np.integer) else "none",
        "clipping": "clipped to output dtype bounds" if np.issubdtype(output_dtype, np.integer) else "none",
        "constant_image_behavior": "all intensity values map to target minimum",
        "color_mapping": "one scalar mapping shared across all color channels" if image.ndim == 3 else "single-channel mapping",
        "alpha_behavior": "preserved without intensity scaling" if has_alpha else "not applicable",
    }


def _denoise(image: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    method = params.get("method")
    if method not in {"gaussian", "median"}:
        raise ValueError("denoising method must be 'gaussian' or 'median'")
    if "kernel_size" not in params:
        raise ValueError("denoising kernel_size is required")
    kernel = params["kernel_size"]
    if method == "median":
        if isinstance(kernel, bool) or not isinstance(kernel, int) or kernel < 3 or kernel % 2 == 0:
            raise ValueError("median kernel_size must be an odd integer of at least 3")
        if "sigma" in params:
            raise ValueError("sigma is only valid for Gaussian denoising")
    else:
        if isinstance(kernel, int) and not isinstance(kernel, bool):
            kernel = (kernel, kernel)
        if not isinstance(kernel, (list, tuple)) or len(kernel) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 or v % 2 == 0 for v in kernel):
            raise ValueError("Gaussian kernel_size must be an odd positive integer or pair")
        if "sigma" not in params:
            raise ValueError("Gaussian denoising requires an explicit sigma parameter")
        sigma = params["sigma"]
        if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not math.isfinite(float(sigma)) or sigma < 0:
            raise ValueError("Gaussian sigma must be a finite non-negative number")
    if image.ndim == 3 and image.shape[2] == 2:
        channels = image[..., :1]
        alpha = image[..., 1:2]
    elif image.ndim == 3 and image.shape[2] == 4:
        channels = image[..., :3]
        alpha = image[..., 3:4]
    else:
        channels, alpha = image, None
    try:
        if method == "median":
            filtered = cv2.medianBlur(channels, kernel)
        else:
            filtered = cv2.GaussianBlur(channels, tuple(kernel), sigmaX=float(sigma), sigmaY=float(sigma))
    except cv2.error as exc:
        raise ValueError(f"{method} denoising is unsupported for this dtype/kernel combination: {exc}") from exc
    if alpha is not None:
        output = np.concatenate((filtered if filtered.ndim == 3 else filtered[..., None], alpha), axis=2)
    else:
        output = filtered
    record_params = {"method": method, "kernel_size": list(kernel) if isinstance(kernel, (tuple, list)) else kernel}
    if method == "gaussian":
        record_params["sigma"] = float(sigma)
    record_params["alpha_behavior"] = "preserved unchanged" if alpha is not None else "not applicable"
    return output, record_params


def _resize(image: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    target = params.get("target_size")
    if not isinstance(target, (list, tuple)) or len(target) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in target):
        raise ValueError("resize target_size must contain positive (width, height) integers")
    target_width, target_height = target
    interpolation_name = params.get("interpolation", "linear")
    if interpolation_name not in _INTERPOLATIONS:
        raise ValueError(f"unsupported interpolation {interpolation_name!r}; choose from {sorted(_INTERPOLATIONS)}")
    preserve = params.get("preserve_aspect_ratio", True)
    if preserve is not True:
        raise ValueError("resizing must preserve aspect ratio; stretching is not supported")
    original_height, original_width = image.shape[:2]
    scale = min(target_width / original_width, target_height / original_height)
    resized_width = max(1, min(target_width, int(round(original_width * scale))))
    resized_height = max(1, min(target_height, int(round(original_height * scale))))
    try:
        resized = cv2.resize(image, (resized_width, resized_height), interpolation=_INTERPOLATIONS[interpolation_name])
    except cv2.error as exc:
        raise ValueError(f"resize is unsupported for this dtype/mode: {exc}") from exc
    padding_name = params.get("padding")
    if padding_name is not None:
        if padding_name not in _PADDING:
            raise ValueError(f"unsupported padding {padding_name!r}; choose from {sorted(_PADDING)}")
        pad_value = params.get("padding_value", 0)
        if isinstance(pad_value, (list, tuple)):
            expected = 1 if resized.ndim == 2 else resized.shape[2]
            if len(pad_value) != expected:
                raise ValueError(f"padding_value must have {expected} value(s) for this image")
            values = list(pad_value)
            border_value = tuple(pad_value)
        else:
            values = [pad_value]
            border_value = pad_value
        dtype_maximum = np.iinfo(resized.dtype).max
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(float(value)) or value < 0 or value > dtype_maximum for value in values):
            raise ValueError(f"padding_value must contain finite values within [0, {dtype_maximum}]")
        top = (target_height - resized_height) // 2
        bottom = target_height - resized_height - top
        left = (target_width - resized_width) // 2
        right = target_width - resized_width - left
        try:
            resized = cv2.copyMakeBorder(resized, top, bottom, left, right, _PADDING[padding_name], value=border_value)
        except cv2.error as exc:
            raise ValueError(f"padding failed: {exc}") from exc
    elif "padding_value" in params:
        raise ValueError("padding_value requires an explicit padding strategy")
    return resized, {
        "original_dimensions": [original_width, original_height],
        "resized_dimensions": [resized_width, resized_height],
        "final_dimensions": [int(resized.shape[1]), int(resized.shape[0])],
        "target_canvas": [target_width, target_height],
        "aspect_ratio_preserved": True,
        "interpolation": interpolation_name,
        "padding": padding_name,
        "padding_value": params.get("padding_value", 0) if padding_name is not None else None,
    }


def _grayscale(image: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any], bool]:
    if image.ndim == 2:
        return image.copy(), {"method": "already_grayscale", "alpha_behavior": "not applicable"}, True
    if image.shape[2] == 2:
        return image.copy(), {"method": "already_grayscale", "alpha_behavior": "preserved as LA channel"}, True
    rgb = image[..., :3].astype(np.float64)
    gray = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    if np.issubdtype(image.dtype, np.integer):
        gray = np.rint(np.clip(gray, 0, np.iinfo(image.dtype).max))
    gray = gray.astype(image.dtype)
    if image.shape[2] == 4:
        if params.get("alpha_behavior", "preserve") != "preserve":
            raise ValueError("RGBA grayscale conversion supports alpha_behavior='preserve' only")
        output = np.stack((gray, image[..., 3]), axis=2)
        alpha_behavior = "preserved as LA channel"
    else:
        output = gray
        alpha_behavior = "not applicable"
    return output, {"method": "Rec. 709 luminance", "coefficients_rgb": [0.2126, 0.7152, 0.0722], "alpha_behavior": alpha_behavior}, False


def _execute(recommendation: ImagePolicyRecommendation, image: np.ndarray, original_dtype: np.dtype) -> tuple[np.ndarray, dict[str, Any], bool]:
    operation = recommendation.operation
    params = recommendation.suggested_parameters
    if not isinstance(params, dict):
        raise ValueError("recommendation suggested_parameters must be a dictionary")
    allowed_parameters = {
        "clahe": {"clip_limit", "tile_grid_size"},
        "intensity_normalization": {"output_range", "output_dtype", "scope", "source_dtype", "source_bit_depth"},
        "denoising": {"method", "kernel_size", "sigma"},
        "resizing": {"target_size", "preserve_aspect_ratio", "padding", "padding_value", "interpolation"},
        "grayscale_conversion": {"method", "alpha_behavior"},
    }
    unexpected = set(params) - allowed_parameters.get(operation, set())
    if unexpected:
        raise ValueError(f"unexpected parameter(s) for {operation}: {sorted(unexpected)}")
    if operation == "intensity_normalization" and params.get("source_dtype") not in (None, original_dtype.name):
        raise ValueError("normalization recommendation source_dtype does not match the source image")
    if operation == "intensity_normalization" and params.get("source_bit_depth") not in (None, original_dtype.itemsize * 8):
        raise ValueError("normalization recommendation source_bit_depth does not match the source image")
    if operation == "grayscale_conversion" and "method" in params and params["method"] not in {
        "Rec. 709 luminance", "rec709", "Rec.709",
        "explicitly choose a luminance conversion in the downstream preprocessor",
    }:
        raise ValueError("grayscale method must specify Rec. 709 luminance")
    if operation == "clahe":
        output, used = _clahe(image, params)
    elif operation == "intensity_normalization":
        output, used = _normalize(image, params)
    elif operation == "denoising":
        output, used = _denoise(image, params)
    elif operation == "resizing":
        output, used = _resize(image, params)
    elif operation == "grayscale_conversion":
        output, used, skipped = _grayscale(image, params)
        return output, used, skipped
    else:
        raise ValueError(f"unsupported image operation {operation!r}")
    return output, used, False


def preprocess_image(
    load_result: ImageLoadResult,
    policy_result: ImagePolicyResult,
    approved_recommendation_ids: list[str] | tuple[str, ...] | set[str],
) -> ImagePreprocessingResult:
    """Run recommendations in policy-result order if their IDs were approved.

    A failing operation stops the sequence. Its source working array is kept,
    and all earlier successful operation records and pixels are returned.
    """
    original, metadata = _validate_image_result(load_result)
    if not isinstance(policy_result, ImagePolicyResult):
        raise TypeError("policy_result must be an ImagePolicyResult")
    if not isinstance(approved_recommendation_ids, (list, tuple, set)) or any(not isinstance(value, str) for value in approved_recommendation_ids):
        raise TypeError("approved_recommendation_ids must be a list, tuple, or set of strings")
    approved_ids = set(approved_recommendation_ids)
    recommendations = policy_result.recommendations
    if not isinstance(recommendations, list) or any(not isinstance(item, ImagePolicyRecommendation) for item in recommendations):
        raise ValueError("policy_result contains invalid recommendations")
    by_id: dict[str, ImagePolicyRecommendation] = {}
    for recommendation in recommendations:
        if recommendation.recommendation_id in by_id:
            raise ValueError(f"duplicate recommendation ID {recommendation.recommendation_id!r} in policy result")
        by_id[recommendation.recommendation_id] = recommendation

    original_shape = tuple(int(value) for value in original.shape)
    working = original.copy()
    history: list[ImageTransformationRecord] = []
    skipped: list[ImageOperationIssue] = []
    failed: list[ImageOperationIssue] = []
    rejected: list[ImageOperationIssue] = []
    warnings = list(load_result.warnings) + list(policy_result.warnings)
    pending_ids: list[str] = []
    rejected_count = 0

    unknown_ids = approved_ids - set(by_id)
    if unknown_ids:
        for recommendation_id in sorted(unknown_ids):
            failed.append(ImageOperationIssue(recommendation_id, None, "unknown_recommendation_id", "ID is absent from the supplied ImagePolicyResult"))

    for recommendation in recommendations:
        rid = recommendation.recommendation_id
        if recommendation.approval_status == "rejected":
            rejected_count += 1
            rejected.append(ImageOperationIssue(rid, recommendation.operation, "recommendation_rejected", "Rejected recommendations cannot be executed"))
            continue
        if rid not in approved_ids:
            pending_ids.append(rid)
            continue
        if unknown_ids:
            skipped.append(ImageOperationIssue(rid, recommendation.operation, "blocked_by_unknown_approval_id", "No approved operation was run because the approval request contained an unknown recommendation ID"))
            continue
        if recommendation.approval_status not in {"approved", "pending"}:
            failed.append(ImageOperationIssue(rid, recommendation.operation, "invalid_approval_status", repr(recommendation.approval_status)))
            break
        if recommendation.operation not in _SUPPORTED_OPERATIONS:
            failed.append(ImageOperationIssue(rid, recommendation.operation, "unsupported_operation", "No implementation is available for this operation"))
            break
        try:
            previous = working
            transformed, used_params, was_skipped = _execute(recommendation, previous, original.dtype)
            if not isinstance(transformed, np.ndarray) or transformed.size == 0:
                raise ValueError("operation returned an empty or invalid image array")
            if was_skipped:
                skipped.append(ImageOperationIssue(rid, recommendation.operation, "already_satisfied", "Input already has the requested representation; no pixel operation was needed"))
                working = transformed
                continue
            working = transformed
            history.append(ImageTransformationRecord(
                recommendation_id=rid, operation=recommendation.operation,
                order=len(history) + 1, parameters=used_params,
                input_shape=tuple(int(value) for value in previous.shape),
                output_shape=tuple(int(value) for value in working.shape),
                input_dtype=str(previous.dtype), output_dtype=str(working.dtype),
            ))
        except Exception as exc:
            failed.append(ImageOperationIssue(rid, recommendation.operation, "execution_failed", str(exc)))
            break

    if failed:
        status = "partial_failure" if history else "failed"
    elif history:
        status = "success"
    elif skipped:
        status = "skipped"
    else:
        status = "no_operations_executed"

    # Work out approved recommendations explicitly, including those after a
    # stopping failure; approval and execution remain separate counts.
    approved_count = sum(rid in approved_ids and rid in by_id and by_id[rid].approval_status != "rejected" for rid in by_id)
    counts = {
        "recommended": len(recommendations),
        "approved": int(approved_count),
        "executed": len(history),
        "skipped": len(skipped),
        "rejected": rejected_count,
        "failed": len(failed),
        "pending": len(pending_ids),
    }
    if counts["executed"] != len(history):
        raise RuntimeError("internal accounting error: executed count does not match transformation history")
    output_metadata = {
        "source_metadata": asdict(metadata),
        "source_shape": original_shape,
        "output_shape": tuple(int(value) for value in working.shape),
        "source_dtype": str(original.dtype),
        "output_dtype": str(working.dtype),
        "output_mode": _output_mode(working),
        "width": int(working.shape[1]), "height": int(working.shape[0]),
        "channels": 1 if working.ndim == 2 else int(working.shape[2]),
        "exif_orientation_applied": getattr(metadata, "exif_orientation_applied", False),
        "transformation_order": [record.recommendation_id for record in history],
    }
    return ImagePreprocessingResult(
        image=working, output_mode=_output_mode(working), output_metadata=output_metadata,
        status=status, transformation_history=history, skipped_operations=skipped,
        failed_operations=failed, rejected_operations=rejected,
        pending_recommendation_ids=pending_ids, warnings=warnings, operation_counts=counts,
    )
