"""Reusable, explicitly configured batch workflow for PNG/JPEG images."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from backend.data_loader.image_loader import ImageLoadResult, load_image
from backend.impact_measurement.image_impact import ImageImpactResult, measure_image_impact
from backend.policy_engine.image_policy import ImagePolicyConfig, ImagePolicyResult, generate_image_policy
from backend.preprocessing.image_preprocessor import ImagePreprocessingResult, preprocess_image
from backend.profiler.image_profiler import ImageProfileResult, profile_image


DEFAULT_MAX_BATCH_IMAGES = 50
DEFAULT_MAX_BATCH_ENCODED_BYTES = 256 * 1024 * 1024


@dataclass
class ImageBatchItemResult:
    """Per-file outcome, including review-required recommendations."""

    filename: str
    status: str
    load_result: ImageLoadResult | None = None
    profile_result: ImageProfileResult | None = None
    policy_result: ImagePolicyResult | None = None
    preprocessing_result: ImagePreprocessingResult | None = None
    impact_result: ImageImpactResult | None = None
    approved_recommendation_ids: list[str] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    error: str | None = None
    impact_error: str | None = None
    export_status: str = "not_attempted"
    export_error: str | None = None


@dataclass
class ImageBatchResult:
    """Batch results and the reusable policy that the user approved once."""

    items: list[ImageBatchItemResult]
    policy_configuration: ImagePolicyConfig
    approved_operations: list[str]
    total: int
    succeeded: int
    needs_review: int
    failed: int
    encoded_upload_bytes: int = 0
    processed_with_review: int = 0
    partial_failure: int = 0
    no_operations_executed: int = 0


def process_image_batch(
    sources: Iterable[tuple[str, Any]],
    *,
    policy_config: ImagePolicyConfig,
    approved_operations: Iterable[str],
    max_images: int = DEFAULT_MAX_BATCH_IMAGES,
    max_total_encoded_bytes: int = DEFAULT_MAX_BATCH_ENCODED_BYTES,
) -> ImageBatchResult:
    """Run shared loader/profile/policy stages and execute configured rules.

    Approval applies to operation types once for this batch. Each operation is
    still recommended from that image's profile; any recommendation outside
    the allowlist or missing required configuration is held for review.
    """
    if isinstance(max_images, bool) or not isinstance(max_images, int) or max_images < 1:
        raise ValueError("max_images must be a positive integer")
    if (isinstance(max_total_encoded_bytes, bool)
            or not isinstance(max_total_encoded_bytes, int)
            or max_total_encoded_bytes < 1):
        raise ValueError("max_total_encoded_bytes must be a positive integer")
    source_items = list(sources)
    if len(source_items) > max_images:
        raise ValueError(f"Batch contains {len(source_items)} images; maximum is {max_images}.")
    sizes: list[int | None] = []
    size_errors: list[str | None] = []
    for filename, source in source_items:
        try:
            sizes.append(_encoded_size(source))
            size_errors.append(None)
        except (OSError, TypeError, ValueError) as error:
            sizes.append(None)
            size_errors.append(f"Could not determine encoded upload size: {error}")
    aggregate_size = sum(size for size in sizes if size is not None)
    if aggregate_size > max_total_encoded_bytes:
        raise ValueError(
            f"Batch encoded size is {aggregate_size} bytes; maximum is "
            f"{max_total_encoded_bytes} bytes. No images were decoded."
        )

    allowed = list(dict.fromkeys(approved_operations))
    supported = {"clahe", "intensity_normalization", "denoising", "resizing", "grayscale_conversion"}
    unknown = sorted(set(allowed) - supported)
    if unknown:
        raise ValueError(f"Unsupported batch operation(s): {', '.join(unknown)}")

    results: list[ImageBatchItemResult] = []
    for (filename, source), size_error in zip(source_items, size_errors):
        item = ImageBatchItemResult(filename=str(filename), status="failed")
        if size_error:
            item.error = size_error
            results.append(item)
            continue
        try:
            item.load_result = load_image(source)
            if not item.load_result.success:
                item.error = item.load_result.error or "Image loading failed."
                results.append(item)
                continue
            item.profile_result = profile_image(item.load_result)
            item.policy_result = generate_image_policy(item.profile_result, policy_config)
            selected = []
            for recommendation in item.policy_result.recommendations:
                if recommendation.operation not in allowed:
                    item.review_reasons.append(
                        f"{recommendation.operation}: not included in the approved batch policy"
                    )
                elif recommendation.additional_configuration_needed:
                    item.review_reasons.append(
                        f"{recommendation.operation}: additional configuration is required"
                    )
                else:
                    selected.append(recommendation.recommendation_id)
            item.approved_recommendation_ids = selected
            item.preprocessing_result = preprocess_image(item.load_result, item.policy_result, selected)
            preprocessing_status = item.preprocessing_result.status
            if preprocessing_status == "partial_failure":
                item.status = "partial_failure"
                item.error = _preprocessing_failure_summary(item.preprocessing_result)
            elif preprocessing_status == "failed":
                item.status = "failed"
                item.error = _preprocessing_failure_summary(item.preprocessing_result)
            elif preprocessing_status in {"success", "skipped", "no_operations_executed"}:
                executed = item.preprocessing_result.operation_counts.get("executed", 0)
                if preprocessing_status == "success" and executed > 0:
                    item.status = "processed_with_review" if item.review_reasons else "processed"
                elif item.review_reasons:
                    item.status = "needs_review"
                else:
                    item.status = "no_operations_executed"
            else:
                item.status = "failed"
                item.error = f"Unexpected preprocessing status: {preprocessing_status!r}"
            try:
                item.impact_result = measure_image_impact(
                    item.load_result,
                    item.preprocessing_result,
                    item.policy_result,
                    approved_recommendation_ids=selected,
                )
            except Exception as error:
                item.impact_error = f"{type(error).__name__}: {error}"
        except Exception as error:  # isolate file failures; continue remaining batch
            item.error = f"{type(error).__name__}: {error}"
            item.status = "failed"
        finally:
            # Do not retain a second full source raster after processing/impact.
            item.load_result = None
        results.append(item)

    return ImageBatchResult(
        items=results,
        policy_configuration=policy_config,
        approved_operations=allowed,
        total=len(results),
        succeeded=sum(item.status in {"processed", "processed_with_review"} for item in results),
        needs_review=sum(item.status == "needs_review" for item in results),
        failed=sum(item.status == "failed" for item in results),
        encoded_upload_bytes=aggregate_size,
        processed_with_review=sum(item.status == "processed_with_review" for item in results),
        partial_failure=sum(item.status == "partial_failure" for item in results),
        no_operations_executed=sum(item.status == "no_operations_executed" for item in results),
    )


def _encoded_size(source: Any) -> int:
    """Inspect encoded size without copying the complete upload into memory."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return source.nbytes if isinstance(source, memoryview) else len(source)
    if isinstance(source, (str, Path)):
        return Path(source).stat().st_size
    if not all(hasattr(source, name) for name in ("seek", "tell", "read")):
        raise TypeError("source must be a path, bytes, or seekable binary stream")
    if hasattr(source, "seekable") and not source.seekable():
        raise TypeError("file-like sources must be seekable")
    position = source.tell()
    try:
        source.seek(0, 2)
        size = int(source.tell())
        source.seek(position)
        return size
    finally:
        source.seek(position)


def sync_image_batch_selection(session_state: Any, identity: Any) -> int:
    """Invalidate results and rotate widget keys when selection changes/clears."""
    sentinel = object()
    previous = session_state.get("image_batch_identity", sentinel)
    if identity is None:
        if previous is not sentinel and previous is not None:
            session_state.pop("image_batch_result", None)
            session_state.pop("image_batch_export_result", None)
            session_state.pop("image_batch_signature", None)
            session_state["image_batch_identity"] = None
            session_state["image_batch_generation"] = int(session_state.get("image_batch_generation", 0)) + 1
    elif previous != identity:
        session_state.pop("image_batch_result", None)
        session_state.pop("image_batch_export_result", None)
        session_state.pop("image_batch_signature", None)
        session_state["image_batch_identity"] = identity
        session_state["image_batch_generation"] = int(session_state.get("image_batch_generation", 0)) + 1
    return int(session_state.get("image_batch_generation", 0))


def sync_image_batch_signature(session_state: Any, signature: str) -> bool:
    """Invalidate prior outcomes when any batch policy/allowlist setting changes."""
    if session_state.get("image_batch_signature") == signature:
        return False
    session_state.pop("image_batch_result", None)
    session_state.pop("image_batch_export_result", None)
    session_state["image_batch_signature"] = signature
    return True


def _preprocessing_failure_summary(result: Any) -> str:
    """Summarize operation failures without discarding successful history."""
    failures = getattr(result, "failed_operations", [])
    if not failures:
        return f"Preprocessing status: {getattr(result, 'status', 'failed')}"
    return "; ".join(
        f"{issue.operation or 'operation'}: {issue.details or issue.reason}"
        for issue in failures
    )
