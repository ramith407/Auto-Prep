"""Recommendation display and explicit UI-to-preprocessor operation mapping."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Optional

import pandas as pd
import streamlit as st

from backend.policy_engine.tabular_policy import PolicyRecommendation, TabularPolicyResult
from backend.preprocessing.tabular_preprocessor import ApprovedOperation


_DIRECT_OPERATION_MAP = {
    "missing numerical values": "median_imputation",
    "completely empty column": "drop_column",
    "constant feature": "drop_column",
    "datetime feature": "datetime_extraction",
}


@dataclass(frozen=True)
class RecommendationMapping:
    """The explicit result of mapping one policy recommendation in the UI."""

    supported: bool
    status: str
    explanation: str
    operation: Optional[ApprovedOperation] = None


def recommendation_key(recommendation: PolicyRecommendation) -> str:
    """Identify recommendations by both issue and positional column identity."""
    position = "dataset" if recommendation.column_position is None else str(recommendation.column_position)
    issue = re.sub(r"[^a-zA-Z0-9]+", "_", recommendation.issue_detected).strip("_").lower()
    return f"{position}_{issue}"


def _finding_area(issue: str) -> str:
    """Give findings on the same column visibly distinct purposes."""
    normalized = issue.casefold()
    if normalized == "duplicate rows":
        return "Dataset integrity review"
    if "missing" in normalized:
        return "Missing-value handling"
    if "identifier" in normalized or "row index" in normalized:
        return "Column-role review"
    if "outlier" in normalized:
        return "Outlier review"
    if "datetime" in normalized:
        return "Datetime review"
    if "high-cardinality" in normalized:
        return "Encoding review"
    if "constant" in normalized:
        return "Feature usefulness"
    return "General data-quality review"


def recommendation_to_approved_operation(
    recommendation: PolicyRecommendation,
    *,
    approved: bool,
    date_format: Optional[str] = None,
    categorical_missing_strategy: str = "mode",
) -> RecommendationMapping:
    """Map only known recommendation types to exact supported operation names.

    User confirmation is required for every returned operation. Ambiguous
    datetime recommendations need an explicitly selected profiler candidate
    format before an operation can be created.
    """
    issue = recommendation.issue_detected
    parameters = None
    operation_name = _DIRECT_OPERATION_MAP.get(issue)
    if issue == "missing categorical values":
        if categorical_missing_strategy == "mode":
            operation_name = "mode_imputation"
        elif categorical_missing_strategy == "unknown":
            operation_name = "constant_imputation"
            parameters = {"value": "Unknown"}
        else:
            return RecommendationMapping(
                False, "unsupported", "Choose mode imputation or an explicit Unknown category."
            )
    if issue == "ambiguous datetime-like column":
        metadata = (recommendation.metadata or {}).get("datetime_inference", {})
        candidates = metadata.get("candidate_formats", [])
        if date_format is None or date_format not in candidates:
            return RecommendationMapping(
                False, "unsupported",
                "Choose one of the profiler's candidate formats to resolve this ambiguity explicitly.",
            )
        operation_name = "datetime_extraction"
        parameters = {"date_format": date_format}
    if recommendation.column_position is None or operation_name is None:
        return RecommendationMapping(
            False, "unsupported",
            "This recommendation has no direct, unambiguous supported preprocessing operation.",
        )
    if not approved:
        return RecommendationMapping(True, "not approved", "No operation will run until explicitly approved.")

    operation = ApprovedOperation(
        operation=operation_name,
        column_position=recommendation.column_position,
        column_name=recommendation.column_name,
        parameters=parameters,
        approved=True,
    )
    return RecommendationMapping(
        True, "approved", "Explicitly approved by the user.", operation
    )


def display_recommendations(
    policy: TabularPolicyResult,
    *,
    widget_token: str,
) -> tuple[list[ApprovedOperation], list[str], tuple[tuple[str, bool, Optional[str], Optional[str]], ...]]:
    """Render individual approvals and return approved ops and a stable signature."""
    recommendations = policy.dataset_recommendations + policy.column_recommendations
    approved_operations: list[ApprovedOperation] = []
    notes: list[str] = []
    signature: list[tuple[str, bool, Optional[str], Optional[str]]] = []
    findings_per_position: dict[Optional[int], int] = {}
    for item in recommendations:
        findings_per_position[item.column_position] = findings_per_position.get(item.column_position, 0) + 1
    seen_per_position: dict[Optional[int], int] = {}

    if not recommendations:
        st.info("No configured policy rules matched this dataset.")
        return [], [], ()

    for recommendation in recommendations:
        key = recommendation_key(recommendation)
        identity = f"{widget_token}_{key}"
        title = (
            f"{recommendation.column_name} · column {recommendation.column_position}"
            if recommendation.column_position is not None
            else "Dataset-level finding"
        )
        seen_per_position[recommendation.column_position] = seen_per_position.get(recommendation.column_position, 0) + 1
        ordinal = seen_per_position[recommendation.column_position]
        related_count = findings_per_position[recommendation.column_position]
        area = _finding_area(recommendation.issue_detected)
        heading = f"Finding {ordinal}/{related_count} · {area} · {title} — {recommendation.issue_detected}"
        with st.expander(heading, expanded=False):
            if related_count > 1:
                st.caption(
                    f"This is one of {related_count} separate findings for this "
                    f"{'column' if recommendation.column_position is not None else 'dataset'}; "
                    "each approval applies only to its listed operation."
                )
            left, right = st.columns([1, 3])
            left.caption(f"Priority: **{recommendation.priority}**")
            right.write(recommendation.recommended_action)
            st.caption(recommendation.reason)
            st.caption(
                "Explicit approval required: "
                + ("yes" if recommendation.requires_user_approval else "no")
            )

            selected_format = None
            missing_strategy = None
            if recommendation.issue_detected == "ambiguous datetime-like column":
                metadata = (recommendation.metadata or {}).get("datetime_inference", {})
                formats = metadata.get("candidate_formats", [])
                selected_format = st.selectbox(
                    "Resolve date format",
                    options=[None, *formats],
                    format_func=lambda value: "Choose a format" if value is None else value,
                    key=f"date_format_{identity}",
                )
            elif recommendation.issue_detected == "missing categorical values":
                missing_strategy = st.selectbox(
                    "Missing-value handling",
                    options=["mode", "unknown"],
                    format_func=lambda value: (
                        "Mode imputation" if value == "mode" else "Explicit 'Unknown' category"
                    ),
                    key=f"missing_strategy_{identity}",
                )
                st.caption(
                    "If approved, AutoPrep will run "
                    + ("mode imputation." if missing_strategy == "mode"
                       else "constant imputation with the value 'Unknown'.")
                )

            probe = recommendation_to_approved_operation(
                recommendation,
                approved=False,
                date_format=selected_format,
                categorical_missing_strategy=missing_strategy or "mode",
            )
            if probe.supported:
                approved = st.checkbox(
                    "Approve this operation",
                    value=False,
                    key=f"approval_{identity}",
                )
                mapping = recommendation_to_approved_operation(
                    recommendation,
                    approved=approved,
                    date_format=selected_format,
                    categorical_missing_strategy=missing_strategy or "mode",
                )
                if mapping.operation is not None:
                    approved_operations.append(mapping.operation)
                if approved and not mapping.supported:
                    notes.append(f"{title}: {mapping.explanation}")
            else:
                st.warning(f"Not directly executable: {probe.explanation}")
                # This control only records review; it can never create an
                # ApprovedOperation for an unsupported recommendation.
                approved = st.checkbox(
                    "Mark reviewed (no executable operation)",
                    value=False,
                    key=f"approval_{identity}",
                )

            signature.append((key, bool(approved), selected_format, missing_strategy))

    return approved_operations, notes, tuple(signature)


def recommendation_table(policy: TabularPolicyResult) -> pd.DataFrame:
    """Create a display-only, position-aware policy table."""
    rows = []
    recommendations = policy.dataset_recommendations + policy.column_recommendations
    findings_per_position: dict[Optional[int], int] = {}
    for item in recommendations:
        findings_per_position[item.column_position] = findings_per_position.get(item.column_position, 0) + 1
    for item in recommendations:
        rows.append({
            "Column": item.column_name or "Dataset",
            "Position": item.column_position,
            "Finding area": _finding_area(item.issue_detected),
            "Related findings": findings_per_position[item.column_position],
            "Issue": item.issue_detected,
            "Priority": item.priority,
            "Action": item.recommended_action,
            "Reason": item.reason,
            "Approval required": item.requires_user_approval,
        })
    return pd.DataFrame(rows)
