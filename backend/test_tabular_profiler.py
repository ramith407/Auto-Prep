"""Tests for reusable tabular dataset profiling."""

import numpy as np
import pandas as pd
import pytest

from backend.profiler.tabular_profiler import profile_tabular_dataset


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
