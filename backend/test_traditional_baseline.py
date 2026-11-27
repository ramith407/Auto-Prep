"""Behavioral tests for the Scikit-learn + Feature-engine baseline."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from backend.benchmarking.traditional_baseline import (
    TraditionalBaselineConfig,
    fit_transform_traditional_baseline,
)
from backend.impact_measurement.tabular_impact import (
    ModelEvaluationConfig,
    measure_tabular_impact,
)
from backend.policy_engine.tabular_policy import generate_tabular_policy
from backend.profiler.tabular_profiler import profile_tabular_dataset


def test_numerical_median_imputation_uses_training_median():
    train = pd.DataFrame({"amount": [0.0, 2.0, np.nan, 4.0]})
    test = pd.DataFrame({"amount": [100.0, np.nan]})
    result = fit_transform_traditional_baseline(train, test)
    assert result.status == "success", result.errors
    imputer = result.fitted_pipeline.named_steps["preprocess"].named_transformers_["numeric"].named_steps["imputer"]
    assert imputer.imputer_dict_["amount"] == 2.0
    assert result.processed_test_features.isna().sum().sum() == 0


def test_categorical_mode_imputation_and_one_hot_encoding():
    train = pd.DataFrame({"group": ["blue", "red", "blue", None]})
    test = pd.DataFrame({"group": ["red", None]})
    result = fit_transform_traditional_baseline(train, test)
    assert result.status == "success", result.errors
    assert result.processed_train_features.shape[1] == 2
    assert result.processed_test_features.shape[1] == 2
    assert result.processed_train_features.isna().sum().sum() == 0
    imputer = result.fitted_pipeline.named_steps["preprocess"].named_transformers_["categorical"].named_steps["imputer"]
    assert imputer.statistics_[0] == "blue"
    assert any(
        record.operation == "categorical_most_frequent_imputation"
        for record in result.transformation_history
    )


def test_tied_categorical_modes_are_imputed_deterministically():
    train = pd.DataFrame({"category": ["red", "blue", "red", "blue", None]})
    test = pd.DataFrame({"category": [None, "green"]})
    first = fit_transform_traditional_baseline(train, test)
    second = fit_transform_traditional_baseline(train, test)
    assert first.status == second.status == "success"
    imputer = first.fitted_pipeline.named_steps["preprocess"].named_transformers_[
        "categorical"
    ].named_steps["imputer"]
    # sklearn's most-frequent strategy resolves ties consistently by sorting
    # comparable categories; the fitted fill value is reused on test rows.
    assert imputer.statistics_[0] == "blue"
    pd.testing.assert_frame_equal(first.processed_train_features, second.processed_train_features)
    pd.testing.assert_frame_equal(first.processed_test_features, second.processed_test_features)
    assert first.processed_test_features.iloc[0].tolist() == [1.0, 0.0]
    assert first.processed_test_features.iloc[1].tolist() == [0.0, 0.0]


def test_unknown_test_categories_are_ignored_safely():
    train = pd.DataFrame({"color": ["red", "blue", "red"]})
    test = pd.DataFrame({"color": ["green"]})
    result = fit_transform_traditional_baseline(train, test)
    assert result.status == "success", result.errors
    assert result.processed_train_features.columns.tolist() == result.processed_test_features.columns.tolist()
    assert result.processed_test_features.iloc[0].tolist() == [0.0, 0.0]


def test_standard_scaling_is_applied_to_numeric_features():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    result = fit_transform_traditional_baseline(train, train.iloc[:2].copy())
    assert result.status == "success", result.errors
    assert result.processed_train_features["numeric__x"].mean() == pytest.approx(0.0)
    assert result.processed_train_features["numeric__x"].std(ddof=0) == pytest.approx(1.0)


def test_feature_engine_winsorizer_caps_training_outlier():
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0, 100.0]})
    config = TraditionalBaselineConfig(winsorize_outliers=True)
    result = fit_transform_traditional_baseline(train, train.iloc[:2].copy(), config=config)
    assert result.status == "success", result.errors
    numeric_pipeline = result.fitted_pipeline.named_steps["preprocess"].named_transformers_["numeric"]
    capper = numeric_pipeline.named_steps["winsorizer"]
    scaler = numeric_pipeline.named_steps["scaler"]
    inverse_values = scaler.inverse_transform(result.processed_train_features[["numeric__x"]])
    assert inverse_values.max() == pytest.approx(capper.right_tail_caps_["x"])
    assert inverse_values.max() < 100


def test_feature_engine_can_remove_constant_encoded_features_when_enabled():
    train = pd.DataFrame({"varying": [1, 2, 3], "constant": [7, 7, 7]})
    config = TraditionalBaselineConfig(drop_constant_features=True)
    result = fit_transform_traditional_baseline(train, train.iloc[:1].copy(), config=config)
    assert result.status == "success", result.errors
    dropper = result.fitted_pipeline.named_steps["drop_constants"]
    assert "numeric__constant" in dropper.features_to_drop_
    assert "numeric__constant" not in result.processed_train_features.columns


def test_rare_category_grouping_is_optional_and_uses_feature_engine():
    values = ["A"] * 11 + ["B"] * 8 + ["C", "D"]
    train = pd.DataFrame({"kind": values})
    test = pd.DataFrame({"kind": ["D", "new"]})
    config = TraditionalBaselineConfig(
        group_rare_categories=True,
        rare_category_tolerance=0.1,
        rare_category_min_categories=3,
    )
    result = fit_transform_traditional_baseline(train, test, config=config)
    assert result.status == "success", result.errors
    rare_encoder = result.fitted_pipeline.named_steps["preprocess"].named_transformers_["categorical"].named_steps["rare_labels"]
    assert "A" in rare_encoder.encoder_dict_["kind"]
    assert "B" in rare_encoder.encoder_dict_["kind"]
    assert "C" not in rare_encoder.encoder_dict_["kind"]
    assert "D" not in rare_encoder.encoder_dict_["kind"]
    assert "categorical__kind_Rare" in result.processed_train_features.columns
    assert result.processed_train_features.columns.tolist() == result.processed_test_features.columns.tolist()


def test_transformers_fit_on_train_and_transform_test_without_refitting():
    train = pd.DataFrame({"x": [0.0, 10.0, np.nan]})
    test = pd.DataFrame({"x": [1000.0, np.nan]})
    result = fit_transform_traditional_baseline(train, test)
    assert result.status == "success", result.errors
    imputer = result.fitted_pipeline.named_steps["preprocess"].named_transformers_["numeric"].named_steps["imputer"]
    assert imputer.imputer_dict_["x"] == 5.0
    assert result.processed_test_features.iloc[1, 0] < result.processed_test_features.iloc[0, 0]


def test_categorical_imputer_uses_training_mode_not_test_distribution():
    train = pd.DataFrame({"category": ["zebra", "zebra", "apple", None]})
    test = pd.DataFrame({"category": [None, "apple", "apple", "apple", "aardvark"]})
    result = fit_transform_traditional_baseline(train, test)
    assert result.status == "success", result.errors
    categorical = result.fitted_pipeline.named_steps["preprocess"].named_transformers_["categorical"]
    imputer = categorical.named_steps["imputer"]
    encoder = categorical.named_steps["one_hot_encoder"]
    assert imputer.statistics_[0] == "zebra"
    # The missing test row is filled with training's mode, even though the
    # test partition contains more "apple" values; unknown values stay ignored.
    assert result.processed_test_features.columns.tolist() == [
        f"categorical__category_{category}" for category in encoder.categories_[0]
    ]
    assert result.processed_test_features.iloc[0].tolist() == [0.0, 1.0]
    assert result.processed_test_features.iloc[-1].tolist() == [0.0, 0.0]


def test_targets_and_original_frames_are_preserved():
    train = pd.DataFrame({"x": [1.0, np.nan, 3.0], "category": ["a", "b", "a"]})
    test = pd.DataFrame({"x": [4.0], "category": ["unknown"]})
    y_train = pd.Series([0, 1, 0], name="target")
    y_test = pd.Series([1], name="target")
    train_before, test_before = train.copy(deep=True), test.copy(deep=True)
    y_train_before, y_test_before = y_train.copy(deep=True), y_test.copy(deep=True)
    result = fit_transform_traditional_baseline(train, test, y_train, y_test)
    assert result.status == "success", result.errors
    pd.testing.assert_frame_equal(train, train_before)
    pd.testing.assert_frame_equal(test, test_before)
    pd.testing.assert_series_equal(y_train, y_train_before)
    pd.testing.assert_series_equal(y_test, y_test_before)
    pd.testing.assert_series_equal(result.train_target, y_train_before)
    pd.testing.assert_series_equal(result.test_target, y_test_before)


def test_fit_is_reproducible_and_result_reports_library_and_dimensions():
    train = pd.DataFrame({"x": [1.0, 2.0, np.nan], "kind": ["a", "b", "a"]})
    test = pd.DataFrame({"x": [4.0], "kind": ["new"]})
    first = fit_transform_traditional_baseline(train, test)
    second = fit_transform_traditional_baseline(train, test)
    assert first.status == second.status == "success"
    pd.testing.assert_frame_equal(first.processed_train_features, second.processed_train_features)
    pd.testing.assert_frame_equal(first.processed_test_features, second.processed_test_features)
    assert first.input_dimensions == {"train": (3, 2), "test": (1, 2)}
    assert first.output_dimensions == {"train": first.processed_train_features.shape,
                                      "test": first.processed_test_features.shape}
    assert first.fit_duration_seconds >= 0
    assert first.transform_duration_seconds >= 0
    assert first.total_preprocessing_duration_seconds >= first.fit_duration_seconds
    assert {"scikit-learn", "feature-engine", "pandas", "numpy"} <= set(first.library_versions)


def test_missing_and_all_null_features_are_handled_explicitly():
    train = pd.DataFrame({"empty": [None, None], "x": [1.0, np.nan]})
    test = pd.DataFrame({"empty": ["appears only in test"], "x": [np.nan]})
    result = fit_transform_traditional_baseline(train, test)
    assert result.status == "success", result.errors
    assert any("All-null training feature" in warning for warning in result.warnings)
    assert result.processed_train_features.isna().sum().sum() == 0
    assert result.processed_test_features.shape[1] == 1


def test_boolean_features_are_supported_as_categories():
    train = pd.DataFrame({"active": [True, False, True, None]})
    test = pd.DataFrame({"active": [False, True]})
    result = fit_transform_traditional_baseline(train, test)
    assert result.status == "success", result.errors
    assert result.processed_train_features.shape == (4, 2)
    assert result.processed_test_features.shape == (2, 2)


def test_empty_input_duplicate_labels_and_mismatched_schema_return_errors():
    empty = fit_transform_traditional_baseline(pd.DataFrame(), pd.DataFrame())
    assert empty.status == "error"
    assert "training features" in empty.errors[0]

    duplicate = fit_transform_traditional_baseline(
        pd.DataFrame([[1, 2]], columns=["same", "same"]),
        pd.DataFrame([[1, 2]], columns=["same", "same"]),
    )
    assert duplicate.status == "error"
    assert "duplicate feature column labels" in duplicate.errors[0]

    mismatch = fit_transform_traditional_baseline(
        pd.DataFrame({"a": [1]}), pd.DataFrame({"b": [1]})
    )
    assert mismatch.status == "error"
    assert "identical names and order" in mismatch.errors[0]


def test_integration_uses_existing_shared_impact_split_and_same_model():
    rows = 80
    x = np.arange(rows, dtype=float)
    data = pd.DataFrame({
        "value": x,
        "kind": np.where(x.astype(int) % 2 == 0, "even", "odd"),
        "target": np.where(x < rows / 2, "low", "high"),
    })
    profile = profile_tabular_dataset(data, target_column="target")
    policy = generate_tabular_policy(profile, target_column="target", task_type="classification")
    evaluation = ModelEvaluationConfig(
        target_column="target",
        task_type="classification",
        model=LogisticRegression(max_iter=500),
        compare_baseline=True,
        random_state=13,
    )
    report = measure_tabular_impact(
        data,
        data.copy(),
        evaluation=evaluation,
        policy=policy,
    )
    assert report.baseline_comparison is not None
    assert report.traditional_baseline_result.status == "success"
    assert report.baseline_comparison.baseline.status == "success"
    assert report.baseline_comparison.baseline.train_indices == report.baseline_comparison.autoprep.train_indices
    assert report.baseline_comparison.baseline.test_indices == report.baseline_comparison.autoprep.test_indices
    numeric_pipeline = report.traditional_baseline_result.fitted_pipeline.named_steps[
        "preprocess"
    ].named_transformers_["numeric"]
    scaler = numeric_pipeline.named_steps["scaler"]
    assert scaler.n_samples_seen_ == report.baseline_comparison.baseline.train_rows
    assert report.traditional_baseline_result.train_target.tolist() == data.loc[
        report.baseline_comparison.baseline.train_indices, "target"
    ].tolist()
