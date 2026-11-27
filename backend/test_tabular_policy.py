"""Tests for the rule-based tabular policy engine."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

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
    data = pd.DataFrame({"category": [f"item-{index}" for index in range(60)]})
    _, policy = _policy(data)
    recommendation = _column_recommendation(policy, "category", "high-cardinality")
    assert "encoding" in recommendation.recommended_action.lower()
    assert "one-hot" in recommendation.recommended_action.lower()


def test_identifier_candidate_gets_review_instead_of_encoding_recommendation():
    data = pd.DataFrame({
        "Customer Id": [f"CUST-{index:04d}" for index in range(60)],
        "First Name": [f"Name {index}" for index in range(60)],
        "Company": [f"Company {index}" for index in range(60)],
    })
    profile = profile_tabular_dataset(data)
    policy = generate_tabular_policy(profile)
    customer = _column_recommendation(policy, "Customer Id", "identifier-like")
    assert "do not encode or drop" in customer.recommended_action
    assert "100.0%" in customer.reason
    assert not any(
        item.column_name == "Customer Id" and "high-cardinality" in item.issue_detected
        for item in policy.column_recommendations
    )
    assert not any(
        item.issue_detected == "identifier-like column"
        for item in policy.column_recommendations
        if item.column_name in {"First Name", "Company"}
    )


def test_numeric_identifier_missing_values_are_not_recommended_for_imputation():
    data = pd.DataFrame({
        "agent": [float((index % 10) + 1) for index in range(100)],
        "company": [101.0, 102.0, 103.0, 104.0, 105.0] + [np.nan] * 95,
        "lead_time": [float(index) for index in range(100)],
    })
    data.loc[::7, "agent"] = np.nan
    data.loc[3, "lead_time"] = np.nan
    profile, policy = _policy(data)

    candidates = {item.column.name for item in profile.data_quality.identifier_candidates}
    assert {"agent", "company"}.issubset(candidates)
    for name in ("agent", "company"):
        missing = _column_recommendation(policy, name, "missing values in identifier")
        identifier = next(
            item for item in policy.column_recommendations
            if item.column_name == name and item.issue_detected == "identifier-like column"
        )
        assert "explicit category" in missing.recommended_action.lower()
        assert "exclud" in missing.recommended_action.lower()
        assert "integer-like" in missing.reason.lower()
        if name == "company":
            assert "consider excluding" in missing.recommended_action.lower()
        else:
            assert "preserve" in missing.recommended_action.lower()
        assert missing.column_position == identifier.column_position
        assert not any(
            item.column_name == name and item.issue_detected == "missing numerical values"
            for item in policy.column_recommendations
        )

    # Measurements with high uniqueness still use the ordinary numerical rule.
    lead_time_missing = _column_recommendation(policy, "lead_time", "missing numerical")
    assert "median imputation" in lead_time_missing.recommended_action


def test_hotel_like_recommendations_handle_ids_missingness_and_measurements():
    rows = 1000
    data = pd.DataFrame({
        "agent": [float(index % 70 + 1) for index in range(rows)],
        "company": [float(index % 30 + 100) if index < 57 else np.nan for index in range(rows)],
        "children": [float(index % 4) for index in range(rows)],
        "country": [f"country-{index % 25}" for index in range(rows)],
        "adr": [100.0] * (rows - 1) + [100000.0],
    })
    data.loc[:136, "agent"] = np.nan  # 13.7%
    data.loc[:3, "children"] = np.nan
    data.loc[:3, "country"] = None
    profile, policy = _policy(data)

    for name in ("agent", "company"):
        assert any(
            item.column_name == name
            and item.issue_detected == "missing values in identifier-like column"
            for item in policy.column_recommendations
        )
        assert any(
            item.column_name == name and item.issue_detected == "identifier-like column"
            for item in policy.column_recommendations
        )
        assert not any(
            item.column_name == name
            and item.issue_detected in {"missing numerical values", "missing values in nonstandard column"}
            for item in policy.column_recommendations
        )

    company_missing = _column_recommendation(policy, "company", "missing values in identifier")
    assert company_missing.priority == "high"
    assert "94.3%" in company_missing.recommended_action
    assert "excluding this identifier feature" in company_missing.recommended_action
    assert "do not impute numeric IDs" in company_missing.recommended_action

    children_missing = _column_recommendation(policy, "children", "missing numerical")
    assert "median imputation" in children_missing.recommended_action
    country_missing = _column_recommendation(policy, "country", "missing categorical")
    assert "mode imputation" in country_missing.recommended_action
    assert "'Unknown' category" in country_missing.recommended_action

    outlier = _column_recommendation(policy, "adr", "potential numerical outliers")
    assert "evaluate" in outlier.recommended_action.lower()
    assert "before any change" in outlier.recommended_action.lower()
    assert "not proof" in outlier.reason.lower()


def test_four_missing_values_in_large_dataset_are_not_rounded_to_zero_in_reason():
    rows = 119390
    values = np.arange(rows, dtype=float)
    values[:4] = np.nan
    profile, policy = _policy(pd.DataFrame({"children": values}))
    missing = _column_recommendation(policy, "children", "missing numerical")
    assert profile.missing_values.columns[0].missing_percentage == pytest.approx(100 * 4 / rows)
    assert "0.00335%" in missing.reason


def test_row_index_gets_a_distinct_review_recommendation():
    profile = profile_tabular_dataset(pd.DataFrame({"Index": range(1, 61)}))
    policy = generate_tabular_policy(profile)
    recommendation = _column_recommendation(policy, "Index", "row index")
    assert "row order" in recommendation.recommended_action
    assert "consecutive sequence" in recommendation.reason


def test_inferred_date_and_ambiguous_date_get_explanatory_recommendations():
    clear = pd.DataFrame({"Subscription Date": ["12-06-2022", "25-09-2022", "06-12-2020"]})
    _, clear_policy = _policy(clear)
    date_rec = _column_recommendation(clear_policy, "Subscription Date", "datetime feature")
    assert "%d-%m-%Y" in date_rec.reason
    assert "100.0%" in date_rec.reason

    ambiguous = pd.DataFrame({"date": ["01-02-2024", "03-04-2024", "05-06-2024"]})
    _, ambiguous_policy = _policy(ambiguous)
    ambiguity_rec = _column_recommendation(ambiguous_policy, "date", "ambiguous datetime")
    assert "%d-%m-%Y" in ambiguity_rec.reason
    assert "%m-%d-%Y" in ambiguity_rec.reason
    assert "Confirm" in ambiguity_rec.recommended_action


def test_identifier_target_remains_protected_from_feature_recommendations():
    data = pd.DataFrame({
        "Customer Id": [f"CUST-{index:04d}" for index in range(60)],
        "feature": range(60),
    })
    profile = profile_tabular_dataset(data, target_column="Customer Id")
    policy = generate_tabular_policy(profile, target_column="Customer Id")
    assert not any(item.column_position == 0 for item in policy.column_recommendations)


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
