"""Tests for reusable tabular dataset profiling."""

import numpy as np
import pandas as pd
import pytest

from backend.profiler.tabular_profiler import ColumnRef, profile_tabular_dataset


def test_basic_dataset_overview():
    data = pd.DataFrame({
        "number": [1, 2, 3],
        "category": ["a", "b", "a"],
        "flag": [True, False, True],
        "date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]),
    })
    profile = profile_tabular_dataset(data)

    assert profile.overview.rows == 3
    assert profile.overview.columns == 4
    assert profile.overview.memory_usage_bytes > 0
    assert profile.overview.memory_usage_mb > 0
    assert profile.overview.numerical_columns == 1
    assert profile.overview.categorical_columns == 1
    assert profile.overview.boolean_columns == 1
    assert profile.overview.datetime_columns == 1
    assert profile.overview.duplicate_rows == 0


def test_missing_value_counts_and_percentages():
    profile = profile_tabular_dataset(pd.DataFrame({"a": [1, None, 3, None], "b": ["x", "y", None, "z"]}))

    assert profile.missing_values.total_missing_cells == 3
    assert profile.missing_values.overall_missing_percentage == pytest.approx(37.5)
    assert [(item.missing_count, item.missing_percentage, item.non_missing_count)
            for item in profile.missing_values.columns] == [
                (2, 50.0, 2), (1, 25.0, 3),
            ]


def test_numerical_statistics():
    stats = profile_tabular_dataset(pd.DataFrame({"x": [1, 2, 3, 4]})).numerical_statistics[0]
    assert stats.mean == pytest.approx(2.5)
    assert stats.median == pytest.approx(2.5)
    assert stats.standard_deviation == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    assert stats.minimum == 1
    assert stats.maximum == 4
    assert stats.percentile_25 == pytest.approx(1.75)
    assert stats.percentile_50 == pytest.approx(2.5)
    assert stats.percentile_75 == pytest.approx(3.25)
    assert stats.unique_values == 4


def test_iqr_outlier_detection():
    profile = profile_tabular_dataset(pd.DataFrame({"x": [1, 2, 2, 3, 100]}))
    assert profile.numerical_statistics[0].outlier_count == 1
    assert profile.data_quality.columns_with_potential_outliers[0].name == "x"


def test_categorical_frequency_analysis():
    stats = profile_tabular_dataset(pd.DataFrame({"label": ["a", "b", "a", "c", "a", "b"]})).categorical_statistics[0]
    assert stats.unique_values == 3
    assert stats.most_frequent_value == "a"
    assert stats.most_frequent_count == 3
    assert [(item.value, item.frequency) for item in stats.top_5] == [("a", 3), ("b", 2), ("c", 1)]
    assert stats.cardinality_percentage == pytest.approx(50.0)


def test_duplicate_row_detection():
    profile = profile_tabular_dataset(pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]}))
    assert profile.overview.duplicate_rows == 1


def test_empty_dataframe():
    profile = profile_tabular_dataset(pd.DataFrame())
    assert profile.overview.rows == profile.overview.columns == 0
    assert profile.overview.duplicate_rows == 0
    assert profile.missing_values.overall_missing_percentage == 0
    assert profile.column_classifications == []


def test_completely_empty_column():
    profile = profile_tabular_dataset(pd.DataFrame({"empty": [None, np.nan], "filled": [1, 2]}))
    assert [column.name for column in profile.data_quality.completely_empty_columns] == ["empty"]
    assert profile.missing_values.columns[0].missing_count == 2
    empty_numeric = profile.numerical_statistics[0]
    assert empty_numeric.mean is None
    assert empty_numeric.unique_values == 0
    assert empty_numeric.outlier_count == 0


def test_constant_and_near_constant_columns():
    data = pd.DataFrame({"constant": ["x"] * 20, "near": ["x"] * 19 + ["y"]})
    profile = profile_tabular_dataset(data)
    assert [column.name for column in profile.data_quality.constant_columns] == ["constant"]
    assert [column.name for column in profile.data_quality.near_constant_columns] == ["near"]
    assert profile.data_quality.near_constant_threshold == 0.95


def test_high_cardinality_detection_and_configurable_threshold():
    data = pd.DataFrame({"id": [f"id-{index}" for index in range(60)]})
    profile = profile_tabular_dataset(data)
    assert [column.name for column in profile.data_quality.high_cardinality_categorical_columns] == ["id"]
    relaxed = profile_tabular_dataset(data, high_cardinality_threshold=1.0)
    assert relaxed.data_quality.high_cardinality_categorical_columns == []


def test_boolean_and_datetime_classification_are_not_numerical():
    data = pd.DataFrame({
        "flag": [True, False],
        "when": pd.to_datetime(["2025-01-01", "2025-01-02"]),
    })
    profile = profile_tabular_dataset(data)
    assert [item.kind for item in profile.column_classifications] == ["boolean", "datetime"]
    assert profile.overview.numerical_columns == 0
    assert profile.overview.boolean_columns == 1
    assert profile.overview.datetime_columns == 1


def test_target_distribution_and_class_imbalance():
    profile = profile_tabular_dataset(
        pd.DataFrame({"label": ["yes", "yes", "yes", "no", None]}),
        target_column="label",
    )
    target = profile.target_analysis
    assert target is not None
    assert target.is_classification_target
    assert target.missing_count == 1
    assert [(item.value, item.frequency) for item in target.class_distribution] == [("yes", 3), ("no", 1)]
    assert target.class_imbalance_ratio == 3
    assert target.majority_class_percentage == 75


def test_numeric_target_gets_distribution_without_classification_metrics():
    target = profile_tabular_dataset(pd.DataFrame({"y": [1, 1, 2]}), target_column="y").target_analysis
    assert target is not None
    assert not target.is_classification_target
    assert [(item.value, item.frequency) for item in target.class_distribution] == [(1, 2), (2, 1)]
    assert target.class_imbalance_ratio is None


def test_mixed_type_column_is_safely_profiled():
    data = pd.DataFrame({"mixed": pd.Series([1, "1", {"key": "value"}, None], dtype=object)})
    profile = profile_tabular_dataset(data)
    assert profile.column_classifications[0].kind == "categorical"
    assert profile.categorical_statistics[0].unique_values == 3
    assert profile.missing_values.columns[0].missing_count == 1


def test_infinite_numeric_values_are_excluded_from_numeric_statistics():
    profile = profile_tabular_dataset(pd.DataFrame({"x": [1.0, 2.0, np.inf, -np.inf, np.nan]}))
    stats = profile.numerical_statistics[0]
    assert stats.mean == pytest.approx(1.5)
    assert stats.minimum == 1
    assert stats.maximum == 2
    assert stats.unique_values == 2
    assert stats.outlier_count == 0
    # Infinities are non-missing cells, while NaN is counted as missing.
    assert profile.missing_values.columns[0].missing_count == 1


def test_original_dataframe_is_unchanged():
    data = pd.DataFrame({"number": [1.0, np.inf, np.nan], "category": ["a", "b", "a"]})
    before = data.copy(deep=True)
    before_dtypes = data.dtypes.copy()
    profile_tabular_dataset(data, target_column="category")
    pd.testing.assert_frame_equal(data, before)
    pd.testing.assert_series_equal(data.dtypes, before_dtypes)


def test_duplicate_column_labels_remain_distinguishable_by_position():
    data = pd.DataFrame([[1, "x"], [2, "y"]], columns=["same", "same"])
    profile = profile_tabular_dataset(data)
    assert [(item.column.name, item.column.position) for item in profile.column_classifications] == [
        ("same", 0), ("same", 1),
    ]


def test_single_observation_numeric_column_has_no_standard_deviation():
    stats = profile_tabular_dataset(pd.DataFrame({"x": [4]})).numerical_statistics[0]
    assert stats.mean == 4
    assert stats.standard_deviation is None
    assert stats.outlier_count == 0


def test_identifier_detection_uses_name_and_sequence_evidence_not_uniqueness_alone():
    rows = 100
    data = pd.DataFrame({
        "Customer Id": [f"CUST-{i:04d}" for i in range(rows)],
        "Index": range(1, rows + 1),
        "First Name": [f"Name {i}" for i in range(rows)],
        "Company": [f"Company {i}" for i in range(rows)],
    })
    profile = profile_tabular_dataset(data)
    candidates = {item.column.name: item for item in profile.data_quality.identifier_candidates}
    assert candidates["Customer Id"].candidate_type == "identifier"
    assert candidates["Customer Id"].strength == "strong"
    assert candidates["Customer Id"].confidence >= 0.9
    assert any("identifier token" in evidence for evidence in candidates["Customer Id"].evidence)
    assert candidates["Index"].candidate_type == "row_index"
    assert candidates["Index"].sequential_integer
    assert candidates["Index"].column.position == 1
    assert "First Name" not in candidates
    assert "Company" not in candidates


def test_numeric_domain_identifier_names_use_integer_value_evidence():
    rows = 1000
    data = pd.DataFrame({
        "agent": [float((index % 20) + 1) for index in range(rows)],
        "company": [float((index % 12) + 100) for index in range(rows)],
        "lead_time": range(rows),
        "measurement": range(rows),
    })
    data.loc[::11, "agent"] = np.nan
    data.loc[::3, "company"] = np.nan

    profile = profile_tabular_dataset(data)
    candidates = {item.column.name: item for item in profile.data_quality.identifier_candidates}

    assert candidates["agent"].candidate_type == "identifier"
    assert candidates["company"].candidate_type == "identifier"
    assert candidates["agent"].uniqueness_ratio < 0.1
    assert candidates["company"].uniqueness_ratio < 0.1
    assert any("integer-like" in item for item in candidates["agent"].evidence)
    # Identifier detection supplements the physical dtype classification.
    assert [item.kind for item in profile.column_classifications] == [
        "numerical", "numerical", "numerical", "numerical",
    ]
    assert "lead_time" not in candidates
    assert "measurement" not in candidates


def test_high_cardinality_numeric_measurement_is_not_identifier_by_uniqueness_alone():
    profile = profile_tabular_dataset(pd.DataFrame({
        "lead_time": range(1000),
        "booking_changes": range(1000),
    }))
    assert profile.column_classifications[0].kind == "numerical"
    assert profile.column_classifications[1].kind == "numerical"
    assert profile.data_quality.identifier_candidates == []


def test_explicit_numeric_identifier_hint_is_explainable_and_does_not_change_other_kinds():
    data = pd.DataFrame({
        "temperature": [10.2, 11.5, 12.0, 13.1],
        "humidity": [30.0, 31.0, 40.0, 45.0],
        "pressure": [1001.0, 1002.0, 1000.0, 1003.0],
        "station_code": [101, 102, 103, 104],
    })
    default = profile_tabular_dataset(data)
    assert not any(item.column.name == "station_code" for item in default.data_quality.identifier_candidates)

    hinted = profile_tabular_dataset(data, identifier_column_hints=["station_code"])
    candidates = {item.column.name: item for item in hinted.data_quality.identifier_candidates}
    assert candidates["station_code"].candidate_type == "identifier"
    assert any("Explicit identifier-column hint" in evidence for evidence in candidates["station_code"].evidence)
    assert [(item.column.name, item.kind) for item in hinted.column_classifications] == [
        ("temperature", "numerical"), ("humidity", "numerical"),
        ("pressure", "numerical"), ("station_code", "numerical"),
    ]


def test_identifier_hints_support_position_refs_and_validate_duplicate_names():
    data = pd.DataFrame([[1, 2], [2, 3]], columns=["station_code", "station_code"])
    profile = profile_tabular_dataset(data, identifier_column_hints=[ColumnRef("station_code", 1)])
    candidates = profile.data_quality.identifier_candidates
    assert [(item.column.name, item.column.position) for item in candidates] == [("station_code", 1)]
    assert profile.column_classifications[0].kind == profile.column_classifications[1].kind == "numerical"
    with pytest.raises(ValueError, match="is duplicated"):
        profile_tabular_dataset(data, identifier_column_hints=["station_code"])


def test_identifier_hints_do_not_change_existing_identifier_rules_or_defaults():
    data = pd.DataFrame({
        "employee_code": ["E-1001", "E-1002", "E-1003"],
        "Customer Id": ["CUST-1001", "CUST-1002", "CUST-1003"],
        "measurement": [1.2, 2.5, 3.1],
    })
    default = profile_tabular_dataset(data)
    hinted = profile_tabular_dataset(data, identifier_column_hints=["measurement"])
    default_candidates = {item.column.name for item in default.data_quality.identifier_candidates}
    hinted_candidates = {item.column.name for item in hinted.data_quality.identifier_candidates}
    assert {"employee_code", "Customer Id"}.issubset(default_candidates)
    assert default_candidates == {"employee_code", "Customer Id"}
    assert hinted_candidates == default_candidates | {"measurement"}


def test_string_datetime_inference_supports_day_month_year_and_ignores_missing():
    data = pd.DataFrame({"Subscription Date": [
        "12-06-2022", "06-12-2020", "25-09-2022", None,
    ]})
    before = data.copy(deep=True)
    profile = profile_tabular_dataset(data)
    classification = profile.column_classifications[0]
    assert classification.kind == "datetime"
    assert classification.datetime_inference.inferred_format == "%d-%m-%Y"
    assert classification.datetime_inference.parse_success_ratio == 1.0
    assert profile.missing_values.columns[0].missing_count == 1
    pd.testing.assert_frame_equal(data, before)


def test_invalid_or_partially_parseable_dates_do_not_become_datetime():
    data = pd.DataFrame({"date": ["12-06-2022", "not a date", "31-11-2020", "unknown"]})
    profile = profile_tabular_dataset(data, minimum_datetime_parse_success_ratio=0.8)
    classification = profile.column_classifications[0]
    assert classification.kind == "categorical"
    assert classification.datetime_inference.parse_success_ratio == 0.25
    assert not classification.datetime_inference.meets_threshold


def test_ambiguous_day_month_dates_are_flagged_without_choosing_an_interpretation():
    data = pd.DataFrame({"date": ["01-02-2024", "03-04-2024", "05-06-2024"]})
    classification = profile_tabular_dataset(data).column_classifications[0]
    assert classification.kind == "categorical"
    assert classification.datetime_inference.ambiguous
    assert classification.datetime_inference.inferred_format is None
    assert set(classification.datetime_inference.candidate_formats) == {"%d-%m-%Y", "%m-%d-%Y"}


def test_numeric_and_ordinary_categorical_values_are_not_inferred_as_dates():
    data = pd.DataFrame({
        "numeric_text": ["1", "2", "3", "4"],
        "category": ["north", "south", "east", "west"],
    })
    profile = profile_tabular_dataset(data)
    assert [item.kind for item in profile.column_classifications] == ["categorical", "categorical"]
    assert all(item.datetime_inference.parse_success_ratio == 0 for item in profile.column_classifications)


def test_identifier_candidates_preserve_duplicate_column_positions():
    data = pd.DataFrame(
        [["A-100", "B-200"], ["A-101", "B-201"], ["A-102", "B-202"]],
        columns=["Customer Id", "Customer Id"],
    )
    profile = profile_tabular_dataset(data)
    assert [(item.column.name, item.column.position) for item in profile.data_quality.identifier_candidates] == [
        ("Customer Id", 0), ("Customer Id", 1),
    ]
