"""Focused tests for state invalidation and the UI's explicit operation map."""

from __future__ import annotations

import pandas as pd

from backend.policy_engine.tabular_policy import PolicyRecommendation, generate_tabular_policy
from backend.profiler.tabular_profiler import format_percentage, profile_tabular_dataset
from dashboard.components.recommendations import (
    recommendation_table,
    recommendation_to_approved_operation,
)
from dashboard.state import (
    sync_analysis_identity,
    sync_approval_signature,
    sync_dataset_identity,
    sync_uploaded_file_identity,
)


def _recommendation(issue: str, *, name: str = "value", position: int = 0, metadata=None):
    return PolicyRecommendation(
        column_name=name,
        column_position=position,
        issue_detected=issue,
        recommended_action="Review the column.",
        reason="Test evidence.",
        priority="medium",
        requires_user_approval=True,
        safe_to_automate_later=False,
        metadata=metadata,
    )


def test_dataset_and_analysis_changes_invalidate_dependent_state():
    state = {
        "loaded_dataset": object(), "profile": object(), "policy": object(),
        "preprocessing_result": object(), "impact_result": object(),
        "approval_value": True,
    }
    assert sync_uploaded_file_identity(state, ("a.csv", "hash-a"))
    assert "profile" not in state and "preprocessing_result" not in state

    state.update(profile=object(), policy=object(), preprocessing_result=object())
    assert sync_dataset_identity(state, (("a.csv", "hash-a"), 0, 0))
    assert "profile" not in state and "policy" not in state

    state.update(profile=object(), policy=object(), impact_result=object())
    assert sync_analysis_identity(state, ("dataset", 2))
    assert "profile" not in state and "impact_result" not in state


def test_approval_changes_invalidate_processed_output_only():
    state = {"loaded_dataset": object(), "profile": object(),
             "preprocessing_result": object(), "impact_result": object()}
    assert sync_approval_signature(state, (("0_missing_numerical_values", True, None),))
    assert "preprocessing_result" not in state and "impact_result" not in state
    assert "loaded_dataset" in state and "profile" in state
    assert not sync_approval_signature(state, (("0_missing_numerical_values", True, None),))


def test_explicit_approval_maps_supported_recommendation_by_position():
    rec = _recommendation("missing numerical values", name="duplicate", position=1)
    rejected = recommendation_to_approved_operation(rec, approved=False)
    approved = recommendation_to_approved_operation(rec, approved=True)
    assert rejected.operation is None
    assert approved.operation is not None
    assert approved.operation.operation == "median_imputation"
    assert approved.operation.column_position == 1
    assert approved.operation.approved is True


def test_categorical_missing_approval_maps_the_selected_strategy():
    rec = _recommendation("missing categorical values", name="country")
    mode = recommendation_to_approved_operation(rec, approved=True)
    unknown = recommendation_to_approved_operation(
        rec, approved=True, categorical_missing_strategy="unknown"
    )
    assert mode.operation is not None and mode.operation.operation == "mode_imputation"
    assert unknown.operation is not None
    assert unknown.operation.operation == "constant_imputation"
    assert unknown.operation.parameters == {"value": "Unknown"}


def test_unsupported_recommendations_are_not_mapped_to_other_operations():
    for issue in (
        "identifier-like column", "possible row index", "potential numerical outliers",
        "duplicate rows", "missing values in identifier-like column",
    ):
        result = recommendation_to_approved_operation(_recommendation(issue), approved=True)
        assert not result.supported
        assert result.operation is None


def test_small_missing_percentages_keep_visible_precision():
    assert format_percentage(100 * 4 / 119390) == "0.00335%"


def test_recommendation_table_groups_distinct_findings_without_merging_them():
    data = pd.DataFrame({
        "agent": [1.0, 2.0, 1.0, 2.0, None, 1.0],
        "children": [0.0, 0.0, 0.0, None, 0.0, 100.0],
    })
    policy = generate_tabular_policy(profile_tabular_dataset(data))
    table = recommendation_table(policy)
    agent_findings = table[table["Column"] == "agent"]
    child_findings = table[table["Column"] == "children"]

    assert len(agent_findings) == 2
    assert set(agent_findings["Finding area"]) == {"Missing-value handling", "Column-role review"}
    assert set(agent_findings["Related findings"]) == {2}
    assert len(child_findings) >= 2
    assert "Missing-value handling" in set(child_findings["Finding area"])
    assert "Outlier review" in set(child_findings["Finding area"])


def test_ambiguous_datetime_requires_explicit_profiler_candidate():
    rec = _recommendation(
        "ambiguous datetime-like column",
        metadata={"datetime_inference": {"candidate_formats": ["%d-%m-%Y", "%m-%d-%Y"]}},
    )
    unresolved = recommendation_to_approved_operation(rec, approved=True)
    selected = recommendation_to_approved_operation(rec, approved=True, date_format="%d-%m-%Y")
    assert unresolved.operation is None
    assert selected.operation is not None
    assert selected.operation.parameters == {"date_format": "%d-%m-%Y"}


def test_display_preview_does_not_change_input_values():
    from dashboard.components.profile import display_frame_copy

    frame = pd.DataFrame({"mixed": pd.Series([1, {"x": 2}, [1, 2]], dtype=object)})
    before = frame.copy(deep=True)
    shown = display_frame_copy(frame)
    assert frame.equals(before)
    assert shown.iloc[1, 0] == "{'x': 2}"
    assert shown.iloc[2, 0] == "[1, 2]"



