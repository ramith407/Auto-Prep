"""Tests for approved and reproducible tabular preprocessing."""

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

from backend.policy_engine.tabular_policy import generate_tabular_policy
from backend.preprocessing.tabular_preprocessor import (
    ApprovedOperation,
    apply_fitted_transformations,
    preprocess_tabular_dataset,
)
from backend.profiler.tabular_profiler import profile_tabular_dataset


def _run(data, requests, *, target=None, **kwargs):
    profile = profile_tabular_dataset(data, target_column=target)
    policy = generate_tabular_policy(profile, target_column=target)
    result = preprocess_tabular_dataset(data, policy, requests, **kwargs)
    return profile, policy, result


def _approved(operation, position=0, **parameters):
    return ApprovedOperation(
        operation=operation,
        column_position=position,
        parameters=parameters,
        approved=True,
    )


def test_median_imputation():
    data = pd.DataFrame({"score": [1.0, np.nan, 9.0]})
    _, _, result = _run(data, [_approved("median_imputation")])
    assert result.status == "success"
    assert result.data["score"].tolist() == [1.0, 5.0, 9.0]
    assert result.executed_transformations[0].fitted_parameters["fill_value"] == 5


def test_mean_imputation():
    data = pd.DataFrame({"score": [2.0, np.nan, 6.0]})
    _, _, result = _run(data, [_approved("mean_imputation")])
    assert result.data["score"].tolist() == [2.0, 4.0, 6.0]


def test_mode_imputation():
    data = pd.DataFrame({"group": ["a", None, "b", "a"]})
    _, _, result = _run(data, [_approved("mode_imputation")])
    assert result.data["group"].tolist() == ["a", "a", "b", "a"]


def test_constant_value_imputation():
    data = pd.DataFrame({"group": ["a", None]})
    _, _, result = _run(data, [_approved("constant_imputation", value="unknown")])
    assert result.data["group"].tolist() == ["a", "unknown"]


def test_drop_column_by_position():
    data = pd.DataFrame({"keep": [1, 2], "remove": [3, 4]})
    _, _, result = _run(data, [_approved("drop_column", position=1)])
    assert result.data.columns.tolist() == ["keep"]
    assert result.executed_transformations[0].column_name == "remove"
    assert result.executed_transformations[0].column_position == 1


def test_iqr_clipping_preserves_rows_and_records_bounds():
    data = pd.DataFrame({"value": [1, 2, 2, 3, 100]})
    _, _, result = _run(data, [_approved("iqr_clipping")])
    record = result.executed_transformations[0]
    assert len(result.data) == len(data)
    assert result.data["value"].max() == record.fitted_parameters["upper_bound"]
    assert result.data["value"].iloc[-1] < 100


def test_one_hot_encoding_and_unknown_category_replay():
    train = pd.DataFrame({"color": ["red", "blue", None]})
    _, _, result = _run(train, [_approved("one_hot_encoding")])
    assert result.data.columns.tolist() == ["color__red", "color__blue"]
    assert result.data.iloc[2].tolist() == [0, 0]
    validation = pd.DataFrame({"color": ["green", "red"]})
    transformed = apply_fitted_transformations(validation, result.transformation_metadata)
    assert transformed.columns.tolist() == result.data.columns.tolist()
    assert transformed.iloc[0].tolist() == [0, 0]
    assert transformed.iloc[1].tolist() == [1, 0]


def test_standard_scaling_reuses_training_parameters():
    train = pd.DataFrame({"value": [1.0, 2.0, 3.0]})
    _, _, result = _run(train, [_approved("standard_scaling")])
    assert result.data["value"].mean() == 0
    validation = pd.DataFrame({"value": [4.0]})
    transformed = apply_fitted_transformations(validation, result.transformation_metadata)
    mean = result.transformation_metadata[0].fitted_parameters["mean"]
    scale = result.transformation_metadata[0].fitted_parameters["scale"]
    assert transformed["value"].iloc[0] == (4.0 - mean) / scale


def test_min_max_scaling_reuses_training_parameters():
    train = pd.DataFrame({"value": [10.0, 20.0, 30.0]})
    _, _, result = _run(train, [_approved("min_max_scaling")])
    assert result.data["value"].tolist() == [0.0, 0.5, 1.0]
    validation = pd.DataFrame({"value": [40.0]})
    transformed = apply_fitted_transformations(validation, result.transformation_metadata)
    assert transformed["value"].iloc[0] == 1.5


def test_datetime_extraction_is_explicit_and_replayable():
    train = pd.DataFrame({"when": pd.to_datetime(["2024-01-02", "2025-05-10"])})
    _, _, result = _run(train, [_approved("datetime_extraction")])
    assert result.data.columns.tolist() == ["when", "when__year", "when__month", "when__day", "when__weekday"]
    assert result.data.loc[0, "when__weekday"] == 1
    validation = pd.DataFrame({"when": pd.to_datetime(["2026-02-03"])})
    transformed = apply_fitted_transformations(validation, result.transformation_metadata)
    assert transformed.loc[0, "when__year"] == 2026


def test_inferred_string_datetime_uses_profiler_format_without_mutating_input():
    train = pd.DataFrame({"when": ["31-01-2024", "01-02-2024", None]})
    original = train.copy(deep=True)
    profile = profile_tabular_dataset(train)
    policy = generate_tabular_policy(profile)
    result = preprocess_tabular_dataset(
        train, policy, [_approved("datetime_extraction")]
    )
    assert result.status == "success", result.errors
    assert is_datetime64_any_dtype(result.data["when"].dtype)
    assert result.data["when__year"].tolist()[:2] == [2024, 2024]
    assert result.data["when__month"].tolist()[:2] == [1, 2]
    assert result.data["when__day"].tolist()[:2] == [31, 1]
    fitted = result.transformation_metadata[0].fitted_parameters
    assert fitted["date_format"] == "%d-%m-%Y"
    assert fitted["date_format_source"] == "profiler_inference"
    assert fitted["inference_parse_success_ratio"] == 1.0
    pd.testing.assert_frame_equal(train, original)


def test_datetime_string_parse_failures_are_reported_and_data_is_unchanged():
    train = pd.DataFrame({"when": ["31-01-2024", "not-a-date"]})
    original = train.copy(deep=True)
    profile = profile_tabular_dataset(train)
    policy = generate_tabular_policy(profile)
    result = preprocess_tabular_dataset(
        train,
        policy,
        [_approved("datetime_extraction", date_format="%d-%m-%Y")],
    )
    assert result.status == "error"
    assert "1 non-missing datetime value(s) could not be parsed" in result.errors[0]
    assert "not-a-date" in result.errors[0]
    pd.testing.assert_frame_equal(train, original)


def test_ambiguous_dates_are_blocked_until_format_is_explicitly_resolved():
    train = pd.DataFrame({"when": ["01-02-2024", "03-04-2024", "05-06-2024"]})
    policy = generate_tabular_policy(profile_tabular_dataset(train))
    blocked = preprocess_tabular_dataset(train, policy, [_approved("datetime_extraction")])
    assert blocked.status == "error"
    assert "ambiguous" in blocked.errors[0]
    assert "date_format" in blocked.errors[0]

    resolved = preprocess_tabular_dataset(
        train, policy,
        [_approved("datetime_extraction", date_format="%d-%m-%Y")],
    )
    assert resolved.status == "success", resolved.errors
    assert resolved.data["when__day"].tolist() == [1, 3, 5]
    assert resolved.transformation_metadata[0].fitted_parameters["date_format_source"] == "explicit"


def test_inferred_string_datetime_operation_preserves_target_protection():
    data = pd.DataFrame({"when": ["31-01-2024", "01-02-2024", "02-03-2024"]})
    profile = profile_tabular_dataset(data, target_column="when")
    policy = generate_tabular_policy(profile, target_column="when")
    result = preprocess_tabular_dataset(data, policy, [_approved("datetime_extraction")])
    assert result.status == "partial"
    assert result.executed_transformations == []
    assert "Target columns are protected" in result.skipped_transformations[0].reason


def test_inferred_date_format_is_replayed_on_test_strings_without_refitting():
    train = pd.DataFrame({"when": ["31-01-2024", "01-02-2024", "15-03-2024"]})
    policy = generate_tabular_policy(profile_tabular_dataset(train))
    fitted = preprocess_tabular_dataset(train, policy, [_approved("datetime_extraction")])
    test = pd.DataFrame({"when": ["20-04-2030"]})
    transformed = apply_fitted_transformations(test, fitted.transformation_metadata)
    assert transformed.loc[0, "when__year"] == 2030
    assert transformed.loc[0, "when__month"] == 4
    assert transformed.loc[0, "when__day"] == 20
    assert is_datetime64_any_dtype(transformed["when"].dtype)

    invalid_test = pd.DataFrame({"when": ["not-a-date"]})
    try:
        apply_fitted_transformations(invalid_test, fitted.transformation_metadata)
    except ValueError as error:
        assert "could not be parsed" in str(error)
    else:
        raise AssertionError("Invalid replay date should have been rejected")


def test_unapproved_operation_is_skipped():
    data = pd.DataFrame({"x": [1.0, np.nan]})
    request = ApprovedOperation("constant_imputation", 0, {"value": 0}, approved=False)
    _, _, result = _run(data, [request])
    assert result.status == "partial"
    assert result.executed_transformations == []
    assert len(result.skipped_transformations) == 1
    assert result.data["x"].isna().sum() == 1


def test_target_column_is_protected_unless_caller_allows_it():
    data = pd.DataFrame({"target": [1.0, np.nan, 3.0], "feature": [1.0, np.nan, 3.0]})
    _, _, blocked = _run(data, [_approved("median_imputation", 0)], target="target")
    assert not blocked.executed_transformations
    assert "Target columns are protected" in blocked.skipped_transformations[0].reason

    _, _, allowed = _run(
        data,
        [_approved("median_imputation", 0)],
        target="target",
        allow_target_operations=True,
    )
    assert allowed.data["target"].isna().sum() == 0


def test_duplicate_column_labels_are_addressed_by_original_position():
    data = pd.DataFrame([[1.0, np.nan], [3.0, 2.0]], columns=["dup", "dup"])
    _, _, result = _run(data, [_approved("mean_imputation", 1)])
    assert result.data.iloc[:, 1].tolist() == [2.0, 2.0]
    assert result.executed_transformations[0].column_name == "dup"
    assert result.executed_transformations[0].column_position == 1


def test_all_null_and_empty_columns_are_handled():
    data = pd.DataFrame({"empty": [np.nan, np.nan], "x": [1.0, 2.0]})
    _, _, failed_fit = _run(data, [_approved("median_imputation", 0)])
    assert failed_fit.status == "error"
    assert "no finite numerical values" in failed_fit.errors[0]
    _, _, filled = _run(data, [_approved("constant_imputation", 0, value=0)])
    assert filled.data["empty"].tolist() == [0.0, 0.0]

    empty = pd.DataFrame()
    _, _, no_op = _run(empty, [])
    assert no_op.status == "no_op"
    assert no_op.data.empty


def test_original_dataframe_is_never_modified():
    data = pd.DataFrame({"x": [1.0, np.nan, 100.0], "group": ["a", "b", "a"]})
    original = data.copy(deep=True)
    original_dtypes = data.dtypes.copy()
    _run(data, [_approved("median_imputation"), _approved("standard_scaling")])
    pd.testing.assert_frame_equal(data, original)
    pd.testing.assert_series_equal(data.dtypes, original_dtypes)


def test_reproducible_transformation_sequence_tracks_original_positions():
    train = pd.DataFrame({"category": ["a", "b", "a"], "value": [1.0, np.nan, 3.0]})
    requests = [_approved("one_hot_encoding", 0), _approved("median_imputation", 1)]
    _, _, result = _run(train, requests)
    validation = pd.DataFrame({"category": ["c"], "value": [np.nan]})
    transformed = apply_fitted_transformations(validation, result.transformation_metadata)
    assert transformed.columns.tolist() == ["category__a", "category__b", "value"]
    assert transformed.iloc[0].tolist() == [0, 0, 2.0]


def test_invalid_and_unsupported_operations_are_rejected_with_errors():
    data = pd.DataFrame({"x": [1, 2]})
    requests = [
        _approved("not_a_real_operation", 0),
        _approved("standard_scaling", 5),
        _approved("datetime_extraction", 0),
    ]
    _, _, result = _run(data, requests)
    assert result.status == "error"
    assert len(result.skipped_transformations) == 3
    assert any("Unsupported operation" in error for error in result.errors)
    assert any("outside the input DataFrame" in error for error in result.errors)
    assert any("requires a datetime column" in error for error in result.errors)


def test_transformations_record_before_after_statistics_and_metadata():
    data = pd.DataFrame({"x": [1.0, np.nan, 3.0]})
    _, _, result = _run(data, [_approved("constant_imputation", value=-1)])
    record = result.executed_transformations[0]
    assert record.before_statistics["missing_count"] == 1
    assert record.after_statistics["missing_count"] == 0
    assert result.transformation_metadata[0].fitted_parameters["fill_value"] == -1
