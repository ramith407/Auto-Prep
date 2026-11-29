"""Display impact measurements returned by the impact module."""

from __future__ import annotations

import streamlit as st

from backend.impact_measurement.tabular_impact import TabularImpactResult


def display_impact(result: TabularImpactResult) -> None:
    """Show actual before/after snapshots and recorded transformations."""
    impact = result.dataset_impact
    before, after = st.columns(2)
    with before:
        st.markdown("**Before preprocessing**")
        st.metric("Rows", f"{impact.original.rows:,}")
        st.metric("Columns", f"{impact.original.columns:,}")
        st.metric("Memory", f"{impact.original.memory_usage_mb:.3f} MB")
        st.metric("Missing cells", f"{impact.original.missing_cells:,}")
        st.metric("Duplicate rows", f"{impact.original.duplicate_rows:,}")
    with after:
        st.markdown("**After preprocessing**")
        st.metric("Rows", f"{impact.processed.rows:,}", delta=impact.row_count_change)
        st.metric("Columns", f"{impact.processed.columns:,}", delta=impact.column_count_change)
        st.metric("Memory", f"{impact.processed.memory_usage_mb:.3f} MB",
                  delta=f"{impact.memory_change_bytes / (1024 ** 2):+.3f} MB")
        st.metric("Missing cells", f"{impact.processed.missing_cells:,}",
                  delta=impact.missing_cells_change)
        st.metric("Duplicate rows", f"{impact.processed.duplicate_rows:,}",
                  delta=impact.duplicate_rows_change)

    st.metric("Transformations executed", impact.transformations_executed)
    if impact.transformation_summary:
        st.dataframe(
            [{"Operation": name, "Count": count}
             for name, count in impact.transformation_summary.items()],
            hide_index=True,
            width="stretch",
        )
    if result.processing_duration_seconds is not None:
        st.caption(f"Measured preprocessing time: {result.processing_duration_seconds:.6f} seconds")
    for warning in result.warnings:
        st.warning(warning)
    for error in result.errors:
        st.error(error)
