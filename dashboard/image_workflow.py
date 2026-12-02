"""UI-independent orchestration helpers for the separate image dashboard."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional, Sequence

from dataclasses import replace

import numpy as np

from backend.data_loader.image_loader import ImageLoadResult
from backend.impact_measurement.image_impact import ImageImpactResult, measure_image_impact
from backend.policy_engine.image_policy import ImagePolicyResult
from backend.preprocessing.image_preprocessor import ImagePreprocessingResult, preprocess_image
from backend.profiler.image_profiler import ImageProfileResult, ImageProfilerConfig, profile_image


@dataclass
class ImageExecutionBundle:
    preprocessing_result: ImagePreprocessingResult
    impact_result: ImageImpactResult
    processing_duration_seconds: float


def execute_image_workflow(
    original: ImageLoadResult,
    policy: ImagePolicyResult,
    approved_recommendation_ids: Sequence[str],
    *,
    execute_requested: bool,
) -> Optional[ImageExecutionBundle]:
    """Execute only on an explicit UI action; ordinary reruns return no result."""
    if not execute_requested:
        return None
    started = time.perf_counter()
    preprocessing_result = preprocess_image(original, policy, list(approved_recommendation_ids))
    processing_duration = time.perf_counter() - started
    impact_result = measure_image_impact(
        original, preprocessing_result, policy,
        approved_recommendation_ids=approved_recommendation_ids,
        processing_duration_seconds=processing_duration,
    )
    return ImageExecutionBundle(preprocessing_result, impact_result, processing_duration)


def profile_preprocessed_image(
    original: ImageLoadResult,
    result: ImagePreprocessingResult,
    config: ImageProfilerConfig | None = None,
) -> ImageProfileResult:
    """Profile actual output pixels using the production profiler."""
    if original.metadata is None:
        raise ValueError("original image metadata is required to profile preprocessing output")
    image = result.image
    channels = 1 if image.ndim == 2 else int(image.shape[2])
    metadata = replace(
        original.metadata,
        decoded_mode=result.output_mode,
        width=int(image.shape[1]),
        height=int(image.shape[0]),
        channels=channels,
        dtype=str(image.dtype),
        bit_depth=int(image.dtype.itemsize * 8),
        file_size_bytes=int(image.nbytes),
        color_mode=result.output_mode.lower(),
    )
    output_load = ImageLoadResult(status="success", image=np.asarray(image).copy(), metadata=metadata)
    return profile_image(output_load, config=config)
