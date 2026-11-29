"""Before/after image previews and executed transformation history."""

from __future__ import annotations

import numpy as np
import streamlit as st

from backend.data_loader.image_loader import ImageLoadResult
from backend.preprocessing.image_preprocessor import ImagePreprocessingResult
from dashboard.components.image_upload import display_only_image


def _processed_display_range(result: ImagePreprocessingResult):
    for record in reversed(result.transformation_history):
        if record.operation == "intensity_normalization":
            output_range = record.parameters.get("output_range")
            if isinstance(output_range, (list, tuple)) and len(output_range) == 2:
                return float(output_range[0]), float(output_range[1])
    return None


def _alpha_range(result: ImagePreprocessingResult):
    source = result.output_metadata.get("source_metadata", {})
    dtype = source.get("dtype") if isinstance(source, dict) else None
    if dtype in {"uint8", "uint16"}:
        return (0.0, float(np.iinfo(np.dtype(dtype)).max))
    return None


def display_image_comparison(
    original: ImageLoadResult,
    processed: ImagePreprocessingResult,
) -> None:
    """Render original and processed arrays side by side without changing them."""
    st.subheader("Before and after")
    original_visual, original_note = display_only_image(original.image)
    processed_visual, processed_note = display_only_image(
        processed.image, intensity_range=_processed_display_range(processed),
        alpha_range=_alpha_range(processed),
    )
    before, after = st.columns(2)
    with before:
        st.markdown("**Original image**")
        st.image(original_visual, caption=original.metadata.filename if original.metadata else "Original",
                 width="stretch")
        if original_note:
            st.caption(original_note)
        st.caption(
            f"{original.image.shape[1]} × {original.image.shape[0]} · "
            f"{original.metadata.decoded_mode if original.metadata else 'unknown mode'} · {original.image.dtype.name}"
        )
    with after:
        st.markdown("**Processed image**")
        st.image(processed_visual, caption=f"Processed · {processed.status}", width="stretch")
        if processed_note:
            st.caption(processed_note)
        st.caption(
            f"{processed.image.shape[1]} × {processed.image.shape[0]} · "
            f"{processed.output_mode} · {processed.image.dtype.name}"
        )

    st.markdown("**Successfully executed transformations**")
    if processed.transformation_history:
        st.dataframe([
            {"Order": record.order, "Operation": record.operation,
             "Recommendation ID": record.recommendation_id,
             "Parameters": record.parameters,
             "Input shape / dtype": f"{record.input_shape} / {record.input_dtype}",
             "Output shape / dtype": f"{record.output_shape} / {record.output_dtype}"}
            for record in processed.transformation_history
        ], hide_index=True, width="stretch")
    else:
        st.info("No transformations were successfully executed.")
    if processed.skipped_operations:
        st.markdown("**Skipped operations**")
        st.dataframe([{"Operation": item.operation, "Recommendation ID": item.recommendation_id,
                       "Reason": item.reason, "Details": item.details}
                      for item in processed.skipped_operations], hide_index=True, width="stretch")
    if processed.failed_operations:
        st.markdown("**Failed operations**")
        st.dataframe([{"Operation": item.operation, "Recommendation ID": item.recommendation_id,
                       "Reason": item.reason, "Details": item.details}
                      for item in processed.failed_operations], hide_index=True, width="stretch")
    if processed.rejected_operations:
        st.markdown("**Rejected operations**")
        st.dataframe([{"Operation": item.operation, "Recommendation ID": item.recommendation_id,
                       "Reason": item.reason}
                      for item in processed.rejected_operations], hide_index=True, width="stretch")
