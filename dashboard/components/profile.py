"""Display the existing profile result without recomputing its statistics."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from backend.profiler.tabular_profiler import TabularProfile, format_percentage


def display_frame_copy(data: pd.DataFrame, rows: int = 10) -> pd.DataFrame:
    """Return a display-only copy safe for mixed Python object cells."""
    display = data.head(rows).copy(deep=True)
    for position in range(display.shape[1]):
        series = display.iloc[:, position]
        if series.dtype == object:
            def display_value(value: Any) -> Any:
                try:
                    missing = pd.isna(value)
                    if getattr(missing, "ndim", 0) == 0 and bool(missing):
                        return None
                except (TypeError, ValueError):
                    pass
                return str(value)

            display.iloc[:, position] = series.map(display_value)
    return display


def _column_ref(item: Any) -> dict[str, Any]:
    return {"Column": item.name, "Position": item.position}


def display_profile(profile: TabularProfile) -> None:
    """Render overview, classifications, statistics and quality evidence."""
    overview = profile.overview
    metrics = st.columns(4)
    metrics[0].metric("Rows", f"{overview.rows:,}")
    metrics[1].metric("Columns", f"{overview.columns:,}")
    metrics[2].metric("Memory", f"{overview.memory_usage_mb:.3f} MB")
    metrics[3].metric("Missing cells", f"{profile.missing_values.total_missing_cells:,}")
    st.caption(
        f"Dataset-level duplicate rows: {overview.duplicate_rows:,}. "
        "Review before removal; profiling never deletes rows."
    )

    identifiers_by_position = {
        candidate.column.position: candidate
        for candidate in profile.data_quality.identifier_candidates
    }

    classifications = pd.DataFrame([
        {
            "Column": item.column.name,
            "Position": item.column.position,
            "Data type": item.kind,
            "Role signal": (
                "Row-index candidate"
                if identifiers_by_position.get(item.column.position) is not None
                and identifiers_by_position[item.column.position].candidate_type == "row_index"
                else "Identifier candidate"
                if item.column.position in identifiers_by_position
                else "—"
            ),
        }
        for item in profile.column_classifications
    ])
    st.markdown("**Column classifications**")
    st.dataframe(classifications, hide_index=True, width="stretch")

    with st.expander("Missing values", expanded=bool(profile.missing_values.total_missing_cells)):
        missing = [item for item in profile.missing_values.columns if item.missing_count]
        if missing:
            st.dataframe(pd.DataFrame([
                {"Column": item.column.name, "Position": item.column.position,
                 "Missing": item.missing_count,
                 "Missing %": format_percentage(item.missing_percentage)}
                for item in missing
            ]), hide_index=True, width="stretch")
        else:
            st.success("No missing values detected.")

    with st.expander("Numerical summaries and outliers"):
        if profile.numerical_statistics:
            st.dataframe(pd.DataFrame([
                {"Column": item.column.name, "Position": item.column.position,
                 "Mean": item.mean, "Median": item.median, "Std. dev.": item.standard_deviation,
                 "Min": item.minimum, "Max": item.maximum, "P25": item.percentile_25,
                 "P75": item.percentile_75, "Unique": item.unique_values,
                 "Potential outliers": item.outlier_count}
                for item in profile.numerical_statistics
            ]), hide_index=True, width="stretch")
        else:
            st.info("No numerical columns.")

    with st.expander("Categorical summaries and cardinality"):
        if profile.categorical_statistics:
            st.dataframe(pd.DataFrame([
                {"Column": item.column.name, "Position": item.column.position,
                 "Unique": item.unique_values, "Cardinality %": item.cardinality_percentage,
                 "Most frequent": str(item.most_frequent_value),
                 "Frequency": item.most_frequent_count}
                for item in profile.categorical_statistics
            ]), hide_index=True, width="stretch")
        else:
            st.info("No categorical columns.")

    with st.expander("Identifier, row-index and datetime evidence"):
        if profile.data_quality.identifier_candidates:
            st.markdown("**Identifier-like candidates**")
            st.dataframe(pd.DataFrame([
                {"Column": candidate.column.name, "Position": candidate.column.position,
                 "Type": candidate.candidate_type, "Strength": candidate.strength,
                 "Confidence": candidate.confidence,
                 "Uniqueness %": candidate.uniqueness_ratio * 100,
                 "Evidence": "; ".join(candidate.evidence)}
                for candidate in profile.data_quality.identifier_candidates
            ]), hide_index=True, width="stretch")
        date_rows = []
        for item in profile.column_classifications:
            inference = item.datetime_inference
            if inference is not None and (
                inference.meets_threshold or inference.ambiguous or inference.parse_success_ratio > 0
            ):
                date_rows.append({
                    "Column": item.column.name,
                    "Position": item.column.position,
                    "Class": item.kind,
                    "Parse success %": inference.parse_success_ratio * 100,
                    "Format": inference.inferred_format or "Unresolved",
                    "Ambiguous": inference.ambiguous,
                    "Candidates": ", ".join(inference.candidate_formats),
                })
        if date_rows:
            st.markdown("**Datetime inference**")
            st.dataframe(pd.DataFrame(date_rows), hide_index=True, width="stretch")
        elif not profile.data_quality.identifier_candidates:
            st.info("No identifier or string-datetime signals were reported.")

    flags = profile.data_quality
    with st.expander("Other quality findings"):
        flag_groups = {
            "Completely empty": flags.completely_empty_columns,
            "Constant": flags.constant_columns,
            "Near constant": flags.near_constant_columns,
            "High cardinality": flags.high_cardinality_categorical_columns,
            "Potential outliers": flags.columns_with_potential_outliers,
        }
        rows = [
            {"Finding": label, "Column": ref.name, "Position": ref.position}
            for label, refs in flag_groups.items() for ref in refs
        ]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.success("No additional configured quality flags.")
