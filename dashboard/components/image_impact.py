"""Streamlit display for the image impact report."""

from __future__ import annotations

import streamlit as st

from backend.impact_measurement.image_impact import ImageImpactResult


def _display_value(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value)


def image_impact_display_data(result: ImageImpactResult) -> dict:
    """Flatten relevant impact and operation values for UI display/testing."""
    metrics = {item.metric: item for item in result.comparisons}
    accounting = result.transformation_accounting
    return {
        "comparisons": [
            {"Metric": item.metric, "Original": _display_value(item.original_value),
             "Processed": _display_value(item.processed_value), "Change": _display_value(item.change),
             "Comparable": "Yes" if item.comparable else "No",
             "Note": item.reason or ""}
            for item in result.comparisons
        ],
        "structural_changes": list(result.structural_changes),
        "operation_counts": {
            "Recommended": accounting.recommended, "Approved": accounting.approved,
            "Pending": accounting.pending, "Rejected": accounting.rejected,
            "Executed": accounting.executed, "Skipped": accounting.skipped,
            "Failed": accounting.failed,
        },
        "pixel_difference": None if result.pixel_difference is None else {
            "mean_absolute_difference": result.pixel_difference.mean_absolute_difference,
            "maximum_absolute_difference": result.pixel_difference.maximum_absolute_difference,
            "changed_pixel_percentage": result.pixel_difference.changed_pixel_percentage,
        },
        "pixel_difference_skip_reason": result.pixel_difference_skip_reason,
        "processing_duration_seconds": result.processing_duration_seconds,
        "metric_calculation_duration_seconds": result.metric_calculation_duration_seconds,
        "warnings": list(result.warnings),
        "accounting_consistent": accounting.accounting_consistent,
        "accounting_discrepancies": list(accounting.discrepancies),
    }


def display_image_impact(result: ImageImpactResult) -> None:
    data = image_impact_display_data(result)
    st.subheader("Measured impact")
    count_columns = st.columns(7)
    for column, (label, value) in zip(count_columns, data["operation_counts"].items()):
        column.metric(label, value)
    st.caption(f"Execution status: {result.execution_status}")
    if data["structural_changes"]:
        st.markdown("**Structural changes**")
        for change in data["structural_changes"]:
            st.write(f"• {change}")
    else:
        st.caption("No structural changes were detected.")

    with st.expander("Intensity and quality comparisons", expanded=True):
        st.dataframe(data["comparisons"], hide_index=True, width="stretch")
        if data["pixel_difference"] is not None:
            pixel = data["pixel_difference"]
            st.markdown("**Direct pixel comparison**")
            columns = st.columns(3)
            columns[0].metric("Mean absolute difference", f"{pixel['mean_absolute_difference']:.5g}")
            columns[1].metric("Maximum absolute difference", f"{pixel['maximum_absolute_difference']:.5g}")
            columns[2].metric("Changed visible pixels", f"{pixel['changed_pixel_percentage']:.3f}%")
        elif data["pixel_difference_skip_reason"]:
            st.info(f"Pixel comparison unavailable: {data['pixel_difference_skip_reason']}")

    with st.expander("Accounting and measurement details", expanded=False):
        st.caption(f"Preprocessing duration: {_display_value(data['processing_duration_seconds'])} seconds")
        st.caption(f"Impact calculation duration: {data['metric_calculation_duration_seconds']:.6f} seconds")
        st.caption(f"Approval accounting complete: {result.transformation_accounting.approval_accounting_complete}")
        st.caption(f"Accounting consistent: {data['accounting_consistent']}")
        if data["accounting_discrepancies"]:
            for discrepancy in data["accounting_discrepancies"]:
                st.error(discrepancy)
        st.markdown("**Measurements and limitations**")
        for note in result.assumptions_and_limitations:
            st.write(f"• {note}")
    for warning in data["warnings"]:
        st.warning(warning)
