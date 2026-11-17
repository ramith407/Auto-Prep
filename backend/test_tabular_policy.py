"""Tests for the rule-based tabular policy engine."""

from copy import deepcopy

import numpy as np
import pandas as pd

from backend.policy_engine.tabular_policy import generate_tabular_policy
from backend.profiler.tabular_profiler import ColumnRef, profile_tabular_dataset


def _policy(data: pd.DataFrame, **profile_args):
    profile = profile_tabular_dataset(data, **profile_args)
    return profile, generate_tabular_policy(profile)


def _column_recommendation(policy, name: str, issue_fragment: str, position: int | None = None):
    matches = [
        item for item in policy.column_recommendations
        if item.column_name == name
        and issue_fragment in item.issue_detected
        and (position is None or item.column_position == position)
    ]
    assert len(matches) == 1, matches
    return matches[0]


def test_numerical_missing_values_recommend_median_imputation():
    _, policy = _policy(pd.DataFrame({"score": [1.0, np.nan, 3.0, 4.0]}))
    recommendation = _column_recommendation(policy, "score", "numerical")
    assert "median imputation" in recommendation.recommended_action
    assert recommendation.requires_user_approval
    assert recommendation.safe_to_automate_later


def test_categorical_missing_values_recommend_mode_strategy():
    _, policy = _policy(pd.DataFrame({"group": ["a", None, "a", "b"]}))
    recommendation = _column_recommendation(policy, "group", "categorical")
    assert "mode imputation" in recommendation.recommended_action
    assert recommendation.priority == "medium"


def test_completely_empty_column_gets_review_instead_of_imputation():
    _, policy = _policy(pd.DataFrame({"empty": [None, None], "x": [1, 2]}))
    recommendation = _column_recommendation(policy, "empty", "completely empty")
    assert "review" in recommendation.recommended_action.lower()
    assert "median" not in recommendation.recommended_action.lower()
    assert recommendation.priority == "high"


def test_outliers_are_reviewed_not_automatically_removed():
    _, policy = _policy(pd.DataFrame({"value": [1, 2, 2, 3, 100]}))
    recommendation = _column_recommendation(policy, "value", "outliers")
    assert "evaluate" in recommendation.recommended_action.lower()
    assert "remove" not in recommendation.recommended_action.lower()
    assert not recommendation.safe_to_automate_later


def test_constant_feature_is_recommended_for_model_feature_review():
    _, policy = _policy(pd.DataFrame({"constant": [5, 5, 5]}))
    recommendation = _column_recommendation(policy, "constant", "constant feature")
    assert "drop" in recommendation.recommended_action.lower()
    assert recommendation.requires_user_approval


def test_near_constant_feature_is_flagged_for_evaluation():
    data = pd.DataFrame({"near": ["common"] * 19 + ["rare"]})
    _, policy = _policy(data)
    recommendation = _column_recommendation(policy, "near", "near-constant")
    assert "evaluate" in recommendation.recommended_action.lower()
    assert recommendation.priority == "low"


def test_high_cardinality_feature_gets_encoding_review():
    data = pd.DataFrame({"identifier": [f"item-{index}" for index in range(60)]})
    _, policy = _policy(data)
    recommendation = _column_recommendation(policy, "identifier", "high-cardinality")
    assert "encoding" in recommendation.recommended_action.lower()
    assert "one-hot" in recommendation.recommended_action.lower()


def test_duplicate_rows_get_dataset_level_review():
    _, policy = _policy(pd.DataFrame({"x": [1, 1, 2], "label": ["a", "a", "b"]}))
    recommendation = next(item for item in policy.dataset_recommendations if item.issue_detected == "duplicate rows")
    assert recommendation.column_name is None
    assert "review" in recommendation.recommended_action.lower()
    assert "only if" in recommendation.recommended_action.lower()


def test_datetime_feature_gets_optional_feature_extraction_recommendation():
    data = pd.DataFrame({"created": pd.to_datetime(["2025-01-01", "2025-02-02"])})
    _, policy = _policy(data)
    recommendation = _column_recommendation(policy, "created", "datetime")
    assert "year" in recommendation.recommended_action
    assert not recommendation.safe_to_automate_later


def test_target_column_is_protected_from_feature_removal_recommendation():
    data = pd.DataFrame({"target": ["yes", "yes", "yes"], "feature": [1, 1, 1]})
    profile = profile_tabular_dataset(data, target_column="target")
    policy = generate_tabular_policy(profile, target_column="target", task_type="classification")
    assert policy.target_columns == [ColumnRef("target", 0)]
    assert not any(
        item.column_position == 0 and "drop" in item.recommended_action.lower()
        for item in policy.column_recommendations
    )
    assert any(item.column_position == 1 and "drop" in item.recommended_action.lower()
               for item in policy.column_recommendations)


def test_classification_target_imbalance_is_evaluated():
    data = pd.DataFrame({"label": ["major"] * 9 + ["minor"]})
    profile = profile_tabular_dataset(data, target_column="label")
    policy = generate_tabular_policy(profile, target_column="label", task_type="classification")
    imbalance = [item for item in policy.dataset_recommendations
                 if item.issue_detected == "potential target class imbalance"]
    assert len(imbalance) == 1
    assert imbalance[0].column_position == 0
    assert "evaluate" in imbalance[0].recommended_action.lower()


def test_regression_task_does_not_receive_class_imbalance_recommendation():
    data = pd.DataFrame({"label": ["major"] * 9 + ["minor"]})
    profile = profile_tabular_dataset(data, target_column="label")
    policy = generate_tabular_policy(profile, target_column="label", task_type="regression")
    assert not any(item.issue_detected == "potential target class imbalance"
                   for item in policy.dataset_recommendations)
    assert policy.task_type == "regression"


def test_priority_assignment_and_missing_threshold_are_configurable():
    data = pd.DataFrame({"many_missing": [1.0, np.nan, np.nan, np.nan, np.nan]})
    profile = profile_tabular_dataset(data)
    policy = generate_tabular_policy(profile)
    recommendation = _column_recommendation(policy, "many_missing", "missing numerical")
    assert recommendation.priority == "high"
    filtered = generate_tabular_policy(profile, missing_value_threshold=90)
    assert not any("missing" in item.issue_detected for item in filtered.column_recommendations)


def test_policy_does_not_modify_data_or_profiler_result():
    data = pd.DataFrame({"x": [1.0, np.nan, 100.0], "group": ["a", "a", "b"]})
    before_data = data.copy(deep=True)
    profile = profile_tabular_dataset(data, target_column="group")
    before_profile = deepcopy(profile)
    generate_tabular_policy(profile, target_column="group", task_type="classification")
    pd.testing.assert_frame_equal(data, before_data)
    assert profile == before_profile


def test_empty_dataset_returns_empty_policy_result():
    profile, policy = _policy(pd.DataFrame())
    assert profile.overview.rows == 0
    assert policy.column_recommendations == []
    assert policy.dataset_recommendations == []
    assert policy.summary_counts == {"high": 0, "medium": 0, "low": 0}
    assert policy.explanations


def test_duplicate_column_names_keep_positional_recommendations():
    data = pd.DataFrame(
        [[1.0, None], [np.nan, "x"], [3.0, None]],
        columns=["repeated", "repeated"],
    )
    profile = profile_tabular_dataset(data)
    policy = generate_tabular_policy(profile)
    numerical = _column_recommendation(policy, "repeated", "numerical", position=0)
    categorical = _column_recommendation(policy, "repeated", "categorical", position=1)
    assert numerical.column_position == 0
    assert categorical.column_position == 1


def test_missing_target_is_review_only_and_never_imputed():
    data = pd.DataFrame({"target": ["yes", None, "no"]})
    profile = profile_tabular_dataset(data, target_column="target")
    policy = generate_tabular_policy(profile, target_column="target")
    recommendation = _column_recommendation(policy, "target", "missing target")
    assert "review" in recommendation.recommended_action.lower()
    assert "imputation" not in recommendation.recommended_action.lower()
