"""Tests for dataset impact reports and leakage-aware model evaluation."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from backend.impact_measurement.tabular_impact import (
    ModelEvaluationConfig,
    measure_tabular_impact,
)
from backend.policy_engine.tabular_policy import generate_tabular_policy
from backend.preprocessing.tabular_preprocessor import (
    ApprovedOperation,
    preprocess_tabular_dataset,
)
from backend.profiler.tabular_profiler import profile_tabular_dataset


def _filled_pipeline(data: pd.DataFrame, target: str | None = None):
    profile = profile_tabular_dataset(data, target_column=target)
    policy = generate_tabular_policy(profile, target_column=target)
    requests = [
        ApprovedOperation("median_imputation", 0, approved=True),
    ]
    return policy, preprocess_tabular_dataset(data, policy, requests, allow_target_operations=True)


def _classification_data(rows: int = 80) -> pd.DataFrame:
    x = np.arange(rows, dtype=float)
    return pd.DataFrame({
        "value": x,
        "kind": np.where((x.astype(int) % 2) == 0, "even", "odd"),
        "target": np.where(x < rows / 2, "low", "high"),
    })


def test_dataset_dimensions_memory_and_processing_duration():
    original = pd.DataFrame({"x": [1.0, np.nan, 3.0], "category": ["a", "b", "c"]})
    _, processed = _filled_pipeline(original)
    report = measure_tabular_impact(
        original,
        processed,
        processing_duration_seconds=0.125,
    )
    assert report.dataset_impact.original.rows == 3
    assert report.dataset_impact.processed.rows == 3
    assert report.dataset_impact.original.columns == 2
    assert report.dataset_impact.processed.columns == 2
    assert report.dataset_impact.original.memory_usage_bytes > 0
    assert report.dataset_impact.processed.memory_usage_bytes > 0
    assert report.processing_duration_seconds == 0.125
    assert report.dataset_impact.transformations_executed == 1
    assert report.transformation_summary == {"median_imputation": 1}


def test_missing_value_reduction_and_duplicate_counts():
    original = pd.DataFrame({"x": [1.0, np.nan, 1.0, 4.0]})
    policy, processed = _filled_pipeline(original)
    report = measure_tabular_impact(
        original,
        processed,
        policy=policy,
        processing_duration_seconds=0.01,
    )
    impact = report.dataset_impact
    assert impact.original.missing_cells == 1
    assert impact.processed.missing_cells == 0
    assert impact.missing_cells_change == -1
    assert impact.original.duplicate_rows == 1
    assert impact.processed.duplicate_rows == 2
    assert impact.duplicate_rows_change == 1


def test_classification_metrics_and_baseline_comparison():
    data = _classification_data()
    profile = profile_tabular_dataset(data, target_column="target")
    policy = generate_tabular_policy(profile, target_column="target", task_type="classification")
    evaluation = ModelEvaluationConfig(
        target_column="target",
        task_type="classification",
        model=LogisticRegression(max_iter=500),
        test_size=0.25,
        random_state=13,
        compare_baseline=True,
    )
    report = measure_tabular_impact(
        data,
        data.copy(),
        evaluation=evaluation,
        policy=policy,
        processing_duration_seconds=0.02,
    )
    assert report.ml_evaluation.status == "success"
    assert set(report.ml_evaluation.metrics) == {
        "accuracy", "precision_weighted", "recall_weighted", "f1_weighted", "roc_auc",
    }
    assert report.ml_evaluation.metrics["roc_auc"] is not None
    assert 0.0 <= report.ml_evaluation.metrics["roc_auc"] <= 1.0
    assert report.ml_evaluation.model_fit_duration_seconds >= 0
    assert report.ml_evaluation.prediction_duration_seconds >= 0
    assert report.ml_evaluation.evaluation_duration_seconds >= 0
    assert report.ml_evaluation.model_input_fit_duration_seconds >= 0
    assert report.ml_evaluation.model_input_transform_duration_seconds >= 0
    comparison = report.baseline_comparison
    assert comparison is not None
    assert comparison.baseline.status == comparison.autoprep.status == "success"
    assert comparison.baseline.train_indices == comparison.autoprep.train_indices
    assert comparison.baseline.test_indices == comparison.autoprep.test_indices
    assert set(comparison.metric_differences) == set(comparison.baseline.metrics)
    assert "do not by themselves establish improvement" in comparison.comparison_note


def test_regression_metrics():
    x = np.linspace(0, 10, 60)
    data = pd.DataFrame({"x": x, "target": 3 * x + 2})
    evaluation = ModelEvaluationConfig(
        target_column="target",
        task_type="regression",
        model=LinearRegression(),
        test_size=0.2,
        random_state=7,
    )
    report = measure_tabular_impact(data, data.copy(), evaluation=evaluation)
    assert report.ml_evaluation.status == "success"
    assert set(report.ml_evaluation.metrics) == {"mae", "rmse", "r2"}
    assert report.ml_evaluation.metrics["mae"] < 1e-8
    assert report.ml_evaluation.metrics["r2"] == 1.0


def test_small_dataset_returns_clear_evaluation_error_but_keeps_impact_report():
    data = pd.DataFrame({"x": [1, 2], "target": ["a", "b"]})
    evaluation = ModelEvaluationConfig(target_column="target", task_type="classification")
    report = measure_tabular_impact(data, data.copy(), evaluation=evaluation)
    assert report.ml_evaluation.status == "error"
    assert "At least three rows" in report.ml_evaluation.error
    assert report.dataset_impact.original.rows == 2
    assert report.errors


def test_missing_targets_are_removed_before_shared_split():
    data = _classification_data(50)
    data.loc[[0, 4, 8], "target"] = None
    evaluation = ModelEvaluationConfig(
        target_column="target",
        task_type="classification",
        model=LogisticRegression(max_iter=500),
        compare_baseline=True,
        random_state=4,
    )
    report = measure_tabular_impact(data, data.copy(), evaluation=evaluation)
    assert report.ml_evaluation.status == "success"
    assert report.ml_evaluation.train_rows + report.ml_evaluation.test_rows == 47
    assert any("Excluded 3 row(s)" in warning for warning in report.warnings)
    assert report.baseline_comparison.baseline.train_indices == report.ml_evaluation.train_indices


def test_reproducible_split_and_model_results():
    data = _classification_data()
    evaluation = ModelEvaluationConfig(
        target_column="target",
        task_type="classification",
        model=LogisticRegression(max_iter=500),
        random_state=29,
    )
    first = measure_tabular_impact(data, data.copy(), evaluation=evaluation).ml_evaluation
    second = measure_tabular_impact(data, data.copy(), evaluation=evaluation).ml_evaluation
    assert first.train_indices == second.train_indices
    assert first.test_indices == second.test_indices
    assert first.metrics == second.metrics


def test_preprocessing_fit_uses_training_rows_only_and_replays_fitted_parameters():
    data = _classification_data(40)
    # Force a training-fitted scaler operation on the feature; target remains separate.
    profile = profile_tabular_dataset(data, target_column="target")
    policy = generate_tabular_policy(profile, target_column="target", task_type="classification")
    approved = [ApprovedOperation("standard_scaling", 0, approved=True)]
    evaluation = ModelEvaluationConfig(
        target_column="target",
        task_type="classification",
        model=LogisticRegression(max_iter=500),
        random_state=17,
        compare_baseline=True,
    )
    report = measure_tabular_impact(
        data,
        data.copy(),
        evaluation=evaluation,
        policy=policy,
        approved_operations=approved,
    )
    autoprep = report.ml_evaluation
    comparison = report.baseline_comparison
    assert autoprep.status == "success"
    assert autoprep.preprocessing_fit_rows == autoprep.train_rows
    assert autoprep.train_indices == comparison.baseline.train_indices
    assert autoprep.test_indices == comparison.baseline.test_indices
    fit_mean = autoprep.transformation_metadata[0].fitted_parameters["mean"]
    expected_training_mean = data.iloc[autoprep.train_indices]["value"].mean()
    assert fit_mean == expected_training_mean
    assert fit_mean != data["value"].mean()


def test_numeric_identifier_is_categorical_in_model_adapter_and_keeps_missing_category():
    rows = 80
    data = pd.DataFrame({
        "agent": [float(index % 5) for index in range(rows)],
        "signal": np.arange(rows, dtype=float),
        "target": np.where(np.arange(rows) % 2 == 0, 1, 0),
    })
    data.loc[::9, "agent"] = np.nan
    profile = profile_tabular_dataset(data, target_column="target")
    policy = generate_tabular_policy(profile, target_column="target", task_type="classification")
    report = measure_tabular_impact(
        data,
        data.copy(deep=True),
        evaluation=ModelEvaluationConfig(
            target_column="target", task_type="classification",
            model=LogisticRegression(max_iter=300), random_state=17,
        ),
        policy=policy,
        approved_operations=(),
    )

    evaluation_result = report.ml_evaluation
    assert evaluation_result.status == "success", evaluation_result.error
    assert evaluation_result.transformation_metadata == []
    assert any(
        "numeric identifiers as categorical" in warning
        and "__AUTOPREP_MISSING__" in warning
        for warning in evaluation_result.warnings
    )


def test_invalid_target_is_reported_without_raising():
    data = _classification_data(20)
    evaluation = ModelEvaluationConfig(target_column="missing", task_type="classification")
    report = measure_tabular_impact(data, data.copy(), evaluation=evaluation)
    assert report.ml_evaluation.status == "error"
    assert "not found" in report.ml_evaluation.error
    assert report.errors


def test_processing_duration_missing_is_reported_as_warning():
    data = pd.DataFrame({"x": [1, 2]})
    report = measure_tabular_impact(data, data.copy())
    assert report.processing_duration_seconds is None
    assert any("duration was not supplied" in warning for warning in report.warnings)

