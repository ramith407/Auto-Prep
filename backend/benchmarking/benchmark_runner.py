"""Run repeatable, leakage-aware comparisons of AutoPrep and a traditional baseline.

The runner composes the existing loader, profiler, policy, preprocessor,
traditional baseline, and impact measurement APIs. Its approval configuration
is deliberately explicit: only enabled rule mappings are approved, and the
defaults limit AutoPrep to training-fitted numerical median and categorical
mode imputation. Impact evaluation owns the model fitting and reports both
approaches on an identical split.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
import json
from importlib.metadata import PackageNotFoundError, version
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split, StratifiedGroupKFold, GroupKFold

from backend.data_loader.tabular_loader import (
    detect_excel_header_row,
    load_tabular_dataset,
)
from backend.impact_measurement.tabular_impact import (
    ModelEvaluationConfig,
    TabularImpactResult,
    measure_tabular_impact,
)
from backend.policy_engine.tabular_policy import (
    PolicyRecommendation,
    TabularPolicyResult,
    generate_tabular_policy,
)
from backend.preprocessing.tabular_preprocessor import (
    ApprovedOperation,
    apply_fitted_transformations,
    preprocess_tabular_dataset,
)
from backend.profiler.tabular_profiler import profile_tabular_dataset
from backend.benchmarking.traditional_baseline import TraditionalBaselineConfig


TaskType = Literal["classification", "regression"]


def _row_group_ids(features: pd.DataFrame) -> np.ndarray:
    """Return deterministic, missing-safe IDs for identical typed predictor rows."""
    try:
        return pd.util.hash_pandas_object(features, index=False, categorize=True).to_numpy()
    except (TypeError, ValueError):
        keys = []
        for row in features.itertuples(index=False, name=None):
            key = []
            for value in row:
                try:
                    missing = pd.isna(value)
                    if np.ndim(missing) == 0 and bool(missing):
                        key.append(("<missing>",))
                        continue
                except (TypeError, ValueError):
                    pass
                key.append((type(value).__module__, type(value).__qualname__, repr(value)))
            keys.append(tuple(key))
        return pd.util.hash_pandas_object(pd.Series(keys, dtype="object"), index=False).to_numpy()


@dataclass(frozen=True)
class BenchmarkApprovalConfig:
    """Explicit AutoPrep benchmark approvals, keyed by issue type.

    Safe, commonly needed imputations are enabled by default. Clipping,
    dropping, encoding and date extraction remain disabled because those
    decisions can discard or substantially alter feature information.
    """

    approve_numeric_median_imputation: bool = True
    approve_categorical_mode_imputation: bool = True
    approve_iqr_clipping: bool = False
    approve_constant_feature_drop: bool = False
    approve_low_cardinality_one_hot: bool = False
    approve_datetime_extraction: bool = False
    one_hot_max_categories: int = 20
    datetime_components: tuple[str, ...] = ("year", "month", "day", "weekday")


@dataclass
class RecommendationDecision:
    recommendation: PolicyRecommendation
    status: str
    operation: Optional[ApprovedOperation]
    explanation: str


@dataclass
class ApproachMeasurement:
    name: str
    status: str
    preprocessing_duration_seconds: Optional[float]
    fit_duration_seconds: Optional[float]
    transform_duration_seconds: Optional[float]
    memory_usage_bytes: dict[str, int]
    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int
    missing_values_before: int
    missing_values_after: int
    duplicate_rows_before: int
    duplicate_rows_after: int
    transformation_count: int
    transformation_summary: dict[str, int]
    metrics: dict[str, Optional[float]] = field(default_factory=dict)
    profile_duration_seconds: Optional[float] = None
    policy_generation_duration_seconds: Optional[float] = None
    model_evaluation_duration_seconds: Optional[float] = None
    total_pipeline_duration_seconds: Optional[float] = None
    total_pipeline_including_shared_load_seconds: Optional[float] = None
    error: Optional[str] = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class BenchmarkRun:
    run_number: int
    random_seed: int
    train_indices: list[int]
    test_indices: list[int]
    traditional: ApproachMeasurement
    autoprep: ApproachMeasurement
    recommendation_decisions: list[RecommendationDecision]
    policy_summary: dict[str, int]
    autoprep_transformations: list[Any] = field(default_factory=list)
    traditional_transformations: list[Any] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    operation_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class BenchmarkReport:
    dataset_name: str
    target_column: str
    task_type: TaskType
    random_seed: int
    number_of_runs: int
    created_at_utc: str
    dataset_load_duration_seconds: float
    configuration: dict[str, Any]
    library_versions: dict[str, str]
    runs: list[BenchmarkRun]
    aggregate: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    csv_report_path: Optional[str] = None
    json_report_path: Optional[str] = None


def _resolve_target(data: pd.DataFrame, target: str) -> int:
    matches = [i for i, label in enumerate(data.columns) if str(label) == target]
    if not matches:
        raise ValueError(f"Target column {target!r} was not found.")
    if len(matches) != 1:
        raise ValueError(f"Target column {target!r} is duplicated; choose a unique target column.")
    return matches[0]


def _matching_split(
    data: pd.DataFrame, target_position: int, task_type: TaskType,
    test_size: float, random_seed: int, *, group_aware: bool = False,
    excluded_feature_columns: tuple[str, ...] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Mirror the existing impact module's target filtering/stratification split."""
    target = data.iloc[:, target_position].reset_index(drop=True)
    valid = target.notna().to_numpy().copy()
    if task_type == "regression":
        target = pd.to_numeric(target, errors="coerce")
        values = target.to_numpy(dtype=float, na_value=np.nan)
        valid &= np.isfinite(values)
    valid_rows = np.flatnonzero(valid)
    warnings = []
    if len(valid_rows) < len(data):
        warnings.append(f"Excluded {len(data) - len(valid_rows)} row(s) with missing or invalid target values from evaluation.")
    if len(valid_rows) < 3:
        raise ValueError("At least three rows with valid target values are needed for a train/test evaluation.")
    y = target.iloc[valid_rows].reset_index(drop=True)
    stratify = None
    if task_type == "classification":
        try:
            counts = y.value_counts(dropna=True)
            class_count = len(counts)
            test_count = int(math.ceil(len(y) * test_size))
            train_count = len(y) - test_count
            if class_count > 1 and counts.min() >= 2 and test_count >= class_count and train_count >= class_count:
                stratify = y
        except (TypeError, ValueError):
            pass
        if stratify is None and y.nunique(dropna=True) > 1:
            warnings.append("Could not safely stratify this small or unusual classification target; using a random split.")
    relative = np.arange(len(valid_rows))
    if group_aware:
        feature_positions = [i for i, label in enumerate(data.columns)
                             if i != target_position and str(label) not in excluded_feature_columns]
        features = data.iloc[valid_rows, feature_positions].reset_index(drop=True)
        # Hash typed, missing-safe row values so duplicate predictor records form a single group.
        groups = _row_group_ids(features)
        n_splits = max(2, min(10, int(round(1 / test_size))))
        splitter = (StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
                    if stratify is not None else GroupKFold(n_splits=n_splits))
        try:
            train_relative, test_relative = next(splitter.split(relative, y if stratify is not None else None, groups))
        except ValueError as error:
            raise ValueError(f"Group-aware split failed: {error}") from error
        warnings.append("Used group-aware stratified splitting by identical predictor rows after exclusions; group allocation may make test size approximate.")
    else:
        train_relative, test_relative = train_test_split(
            relative, test_size=test_size, random_state=random_seed,
            shuffle=True, stratify=stratify,
        )
    return valid_rows[train_relative], valid_rows[test_relative], valid_rows, warnings


def _approve_recommendations(
    policy: TabularPolicyResult,
    config: BenchmarkApprovalConfig,
) -> tuple[list[ApprovedOperation], list[RecommendationDecision]]:
    """Map policy issue labels to explicitly configured supported operations."""
    enabled: dict[str, tuple[bool, str, Optional[dict[str, Any]]]] = {
        "missing numerical values": (config.approve_numeric_median_imputation, "median_imputation", None),
        "missing categorical values": (config.approve_categorical_mode_imputation, "mode_imputation", None),
        "potential numerical outliers": (config.approve_iqr_clipping, "iqr_clipping", None),
        "constant feature": (config.approve_constant_feature_drop, "drop_column", None),
        "datetime feature": (config.approve_datetime_extraction, "datetime_extraction", {"components": list(config.datetime_components)}),
    }
    approved: list[ApprovedOperation] = []
    decisions: list[RecommendationDecision] = []
    seen: set[tuple[str, int]] = set()
    for recommendation in policy.dataset_recommendations + policy.column_recommendations:
        issue = recommendation.issue_detected
        if issue == "high-cardinality categorical feature":
            if config.approve_low_cardinality_one_hot:
                enabled[issue] = (True, "one_hot_encoding", {"max_categories": config.one_hot_max_categories})
            else:
                enabled[issue] = (False, "one_hot_encoding", {"max_categories": config.one_hot_max_categories})
        setting = enabled.get(issue)
        if setting is None:
            decisions.append(RecommendationDecision(recommendation, "skipped", None,
                "No benchmark operation is mapped to this issue; it requires review or has no safe supported automatic rule."))
            continue
        is_enabled, operation_name, parameters = setting
        if recommendation.column_position is None:
            decisions.append(RecommendationDecision(recommendation, "skipped", None,
                "Dataset-level recommendation has no single feature position to transform."))
            continue
        identity = (operation_name, recommendation.column_position)
        if identity in seen:
            decisions.append(RecommendationDecision(recommendation, "skipped", None,
                "A matching operation for this feature was already selected."))
            continue
        seen.add(identity)
        if not is_enabled:
            decisions.append(RecommendationDecision(recommendation, "rejected", None,
                "The benchmark approval configuration does not approve this operation."))
            continue
        operation = ApprovedOperation(
            operation=operation_name,
            column_position=recommendation.column_position,
            column_name=recommendation.column_name,
            parameters=parameters,
            approved=True,
        )
        approved.append(operation)
        decisions.append(RecommendationDecision(recommendation, "approved", operation,
            "Enabled by BenchmarkApprovalConfig; operation is fitted on this run's training partition."))
    return approved, decisions


def _safe(value: Any) -> Any:
    if is_dataclass(value):
        return {key: _safe(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, (Path, datetime)):
        return value.isoformat() if isinstance(value, datetime) else str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _mean_std(values: list[Optional[float]]) -> dict[str, Optional[float]]:
    usable = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not usable:
        return {"mean": None, "standard_deviation": None, "successful_runs": 0}
    return {
        "mean": statistics.mean(usable),
        "standard_deviation": statistics.stdev(usable) if len(usable) > 1 else 0.0,
        "successful_runs": len(usable),
    }


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def _aggregate(runs: list[BenchmarkRun]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for approach in ("traditional", "autoprep"):
        measurements = [getattr(run, approach) for run in runs]
        metric_keys = sorted({key for item in measurements for key in item.metrics})
        fields = ["preprocessing_duration_seconds", "fit_duration_seconds", "transform_duration_seconds",
                  "profile_duration_seconds", "policy_generation_duration_seconds",
                  "model_evaluation_duration_seconds", "total_pipeline_duration_seconds",
                  "total_pipeline_including_shared_load_seconds",
                  "rows_after", "columns_after", "missing_values_after", "duplicate_rows_after",
                  "transformation_count"]
        result[approach] = {
            key: _mean_std([
                getattr(item, key) if item.status == "success" else None
                for item in measurements
            ])
            for key in fields
        }
        result[approach]["metrics"] = {
            metric: _mean_std([
                item.metrics.get(metric) if item.status == "success" else None
                for item in measurements
            ])
            for metric in metric_keys
        }
    return result


def _measurement_from_impact(
    name: str,
    impact: TabularImpactResult,
    *,
    original: pd.DataFrame,
    processed: pd.DataFrame,
    fit_duration: Optional[float],
    transform_duration: Optional[float],
    dataset_load_duration: float,
    profile_duration: Optional[float],
    policy_duration: Optional[float],
    metrics: dict[str, Optional[float]],
    baseline_result: Any = None,
) -> ApproachMeasurement:
    # Measure model-input frames with target columns kept separate. This makes
    # the dimensionality, missingness and duplicate comparisons refer to the
    # same valid-target rows for each approach.
    if baseline_result is None:
        duration = impact.processing_duration_seconds
        output_frame = processed
        evaluation_result = impact.baseline_comparison.autoprep if impact.baseline_comparison else impact.ml_evaluation
        # The runner passes a processed DataFrame into impact reporting, so its
        # dataset snapshot has no transformation records. Count only records
        # emitted by the training-fitted AutoPrep evaluation path.
        executed_transformations = (
            evaluation_result.transformation_metadata if evaluation_result is not None else []
        )
        transformation_count = len(executed_transformations)
        summary: dict[str, int] = {}
        for record in executed_transformations:
            summary[record.operation] = summary.get(record.operation, 0) + 1
    else:
        transformation_count = len(baseline_result.transformation_history)
        summary = {}
        for step in baseline_result.transformation_history:
            summary[step.operation] = summary.get(step.operation, 0) + 1
        duration = baseline_result.total_preprocessing_duration_seconds
        output_frame = pd.concat([
            baseline_result.processed_train_features,
            baseline_result.processed_test_features,
        ], axis=0)
        evaluation_result = impact.baseline_comparison.baseline if impact.baseline_comparison else None
    evaluation_duration = (
        evaluation_result.evaluation_duration_seconds if evaluation_result is not None else None
    )
    base_preprocessing_duration = duration or 0.0
    model_input_fit_duration = (
        evaluation_result.model_input_fit_duration_seconds
        if evaluation_result is not None else None
    )
    model_input_transform_duration = (
        evaluation_result.model_input_transform_duration_seconds
        if evaluation_result is not None else None
    )
    if baseline_result is None:
        duration = base_preprocessing_duration + (model_input_fit_duration or 0.0) + (
            model_input_transform_duration or 0.0
        )
        fit_duration = (fit_duration or 0.0) + (model_input_fit_duration or 0.0)
        transform_duration = (transform_duration or 0.0) + (
            model_input_transform_duration or 0.0
        )
    # Evaluation duration already includes the AutoPrep model-input adapter;
    # use the base preprocessing time here to avoid counting it twice.
    total_pipeline = base_preprocessing_duration + (evaluation_duration or 0.0)
    if profile_duration is not None:
        total_pipeline += profile_duration
    if policy_duration is not None:
        total_pipeline += policy_duration
    memory = {
        "input": int(original.memory_usage(index=True, deep=True).sum()),
        "output": int(output_frame.memory_usage(index=True, deep=True).sum()),
    }
    return ApproachMeasurement(
        name=name, status="success", preprocessing_duration_seconds=duration,
        fit_duration_seconds=fit_duration, transform_duration_seconds=transform_duration,
        memory_usage_bytes=memory,
        rows_before=int(original.shape[0]), rows_after=int(output_frame.shape[0]),
        columns_before=int(original.shape[1]), columns_after=int(output_frame.shape[1]),
        missing_values_before=int(original.isna().to_numpy().sum()),
        missing_values_after=int(output_frame.isna().to_numpy().sum()),
        duplicate_rows_before=int(original.duplicated().sum()),
        duplicate_rows_after=int(output_frame.duplicated().sum()) if not output_frame.empty else 0,
        transformation_count=transformation_count, transformation_summary=summary, metrics=metrics,
        profile_duration_seconds=profile_duration,
        policy_generation_duration_seconds=policy_duration,
        model_evaluation_duration_seconds=evaluation_duration,
        total_pipeline_duration_seconds=total_pipeline,
        total_pipeline_including_shared_load_seconds=total_pipeline + dataset_load_duration,
    )


def _operation_counts(
    decisions: list[RecommendationDecision],
    executed_transformations: list[Any],
    preprocessing_skipped: int = 0,
) -> dict[str, int]:
    """Summarize recommendations and execution outcomes without conflating them."""
    return {
        "recommended": len(decisions),
        "approved": sum(
            decision.operation is not None and decision.operation.approved
            for decision in decisions
        ),
        "executed": len(executed_transformations),
        "skipped": sum(decision.status == "skipped" for decision in decisions),
        "rejected": sum(decision.status == "rejected" for decision in decisions),
        "failed": sum(decision.status == "failed" for decision in decisions),
        "preprocessing_skipped": preprocessing_skipped,
    }


def run_benchmark(
    dataset_path: str | Path,
    target_column: str,
    task_type: TaskType,
    *,
    random_seed: int = 42,
    number_of_runs: int = 5,
    test_size: float = 0.2,
    approval_config: Optional[BenchmarkApprovalConfig] = None,
    traditional_config: Optional[TraditionalBaselineConfig] = None,
    model: Any = None,
    report_directory: str | Path = "benchmark_results",
    sheet_name: str | int = 0,
    header_row: Optional[int] = None,
    excluded_feature_columns: tuple[str, ...] = (),
    group_aware_split: bool = False,
    suspected_leakage_feature_columns: tuple[str, ...] = (),
) -> BenchmarkReport:
    """Load a dataset and run paired repeated baseline/AutoPrep experiments."""
    path = Path(dataset_path)
    if not isinstance(number_of_runs, int) or isinstance(number_of_runs, bool) or number_of_runs < 1:
        raise ValueError("number_of_runs must be a positive integer")
    if task_type not in {"classification", "regression"}:
        raise ValueError("task_type must be classification or regression")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    approval_config = approval_config or BenchmarkApprovalConfig()
    load_started = time.perf_counter()
    selected_header_row = header_row
    if path.suffix.lower() in {".xlsx", ".xls"} and selected_header_row is None:
        # Use the shared, content-based loader heuristic unless the caller
        # supplies an explicit zero-based header row.
        selected_header_row = detect_excel_header_row(path, sheet_name=sheet_name)
    load_kwargs: dict[str, Any] = {}
    if path.suffix.lower() in {".xlsx", ".xls"}:
        load_kwargs.update(sheet_name=sheet_name, header_row=selected_header_row or 0)
    loaded = load_tabular_dataset(path, **load_kwargs)
    if loaded.status != "success" or loaded.data is None:
        raise ValueError(f"Dataset loading failed: {loaded.error or 'no DataFrame returned'}")
    dataset_load_duration = time.perf_counter() - load_started
    data = loaded.data.copy(deep=True).reset_index(drop=True)
    target_position = _resolve_target(data, target_column)
    excluded_feature_columns = tuple(excluded_feature_columns)
    suspected_leakage_feature_columns = tuple(suspected_leakage_feature_columns)
    if target_column in excluded_feature_columns:
        raise ValueError("The target column cannot also be excluded as a feature.")
    if target_column in suspected_leakage_feature_columns:
        raise ValueError("The target column cannot be listed as a suspected leakage feature.")
    unknown_exclusions = sorted(set(excluded_feature_columns) - {str(c) for c in data.columns})
    if unknown_exclusions:
        raise ValueError(f"Unknown excluded feature column(s): {unknown_exclusions}")
    unknown_suspected = sorted(set(suspected_leakage_feature_columns) - {str(c) for c in data.columns})
    if unknown_suspected:
        raise ValueError(f"Unknown suspected leakage feature column(s): {unknown_suspected}")
    all_runs: list[BenchmarkRun] = []
    global_warnings: list[str] = []

    for run_number in range(1, number_of_runs + 1):
        seed = random_seed + run_number - 1
        run_errors: list[str] = []
        run_warnings: list[str] = []
        decisions: list[RecommendationDecision] = []
        train_result = None
        try:
            train_indices, test_indices, valid_rows, split_warnings = _matching_split(
                data, target_position, task_type, test_size, seed,
                group_aware=group_aware_split, excluded_feature_columns=excluded_feature_columns,
            )
            run_warnings.extend(split_warnings)
            input_columns = [str(c) for i, c in enumerate(data.columns)
                             if i != target_position and str(c) not in excluded_feature_columns]
            excluded_remaining = sorted(set(excluded_feature_columns).intersection(input_columns))
            if excluded_remaining:
                raise RuntimeError(f"Explicitly excluded feature(s) reached model input: {excluded_remaining}")
            leakage_check_status = (
                "not assessed" if not suspected_leakage_feature_columns else
                "passed" if not set(suspected_leakage_feature_columns).intersection(input_columns) else
                "failed"
            )
            target_values = data.iloc[:, target_position]
            run_warnings.append(
                "Validation: model_input_columns=" + json.dumps(input_columns) +
                "; excluded_columns=" + json.dumps(list(excluded_feature_columns)) +
                "; suspected_leakage_columns=" + json.dumps(list(suspected_leakage_feature_columns)) +
                f"; caller_leakage_check={leakage_check_status}."
            )
            run_warnings.append(
                "Validation: train_class_distribution=" + json.dumps({str(k): int(v) for k, v in target_values.iloc[train_indices].value_counts(dropna=False).items()}) +
                "; test_class_distribution=" + json.dumps({str(k): int(v) for k, v in target_values.iloc[test_indices].value_counts(dropna=False).items()}) +
                f"; train_rows={len(train_indices)}; test_rows={len(test_indices)}."
            )
            if group_aware_split:
                positions = [i for i, c in enumerate(data.columns) if i != target_position and str(c) not in excluded_feature_columns]
                keys = pd.Series(_row_group_ids(data.iloc[:, positions]))
                crossing = set(keys.iloc[train_indices]).intersection(keys.iloc[test_indices])
                run_warnings.append(f"Validation: duplicate_feature_groups_crossing_partitions={len(crossing)}.")
            train = data.iloc[train_indices].copy()

            profile_started = time.perf_counter()
            profile = profile_tabular_dataset(train, target_column=target_column)
            model_train = train.drop(columns=list(excluded_feature_columns))
            profile_duration = time.perf_counter() - profile_started
            policy_started = time.perf_counter()
            policy = generate_tabular_policy(
                profile_tabular_dataset(model_train, target_column=target_column), target_column=target_column, task_type=task_type
            )
            policy_duration = time.perf_counter() - policy_started
            operations, decisions = _approve_recommendations(policy, approval_config)

            # Fit and replay the approved operations on the exact split that
            # impact measurement will use. Rows with invalid targets are kept
            # unchanged and excluded from model-input measurements.
            fit_start = time.perf_counter()
            train_result = preprocess_tabular_dataset(model_train, policy, operations)
            fit_duration = time.perf_counter() - fit_start
            run_warnings.append(
                "AutoPrep fit_duration_seconds includes fitting and transforming the training frame because "
                "the existing preprocessor API combines those steps; transform_duration_seconds measures "
                "replay on the held-out test frame."
            )
            if train_result.errors:
                run_errors.extend(train_result.errors)
                failed_positions = {
                    (item.operation, item.column_position)
                    for item in train_result.skipped_transformations
                }
                for decision in decisions:
                    if decision.operation is not None and (
                        decision.operation.operation,
                        decision.operation.column_position,
                    ) in failed_positions:
                        decision.status = "failed"
                        decision.explanation = "The approved operation was rejected during training-only preprocessing; see run errors."
            transform_start = time.perf_counter()
            test_processed = apply_fitted_transformations(
                data.iloc[test_indices].drop(columns=list(excluded_feature_columns)).copy(), train_result.transformation_metadata
            )
            transform_duration = time.perf_counter() - transform_start
            invalid_target_indices = np.asarray(
                [i for i in range(len(data)) if i not in set(valid_rows)], dtype=int
            )
            processed = pd.concat([
                train_result.data, test_processed,
                data.iloc[invalid_target_indices].copy(),
            ]).sort_index(kind="stable")
            if list(processed.index) != list(range(len(data))):
                raise RuntimeError("Preprocessed rows could not be restored to the original row order.")
            processed.index = data.index

            evaluation = ModelEvaluationConfig(
                target_column=target_column, task_type=task_type, model=model,
                test_size=test_size, random_state=seed, compare_baseline=True,
                traditional_baseline_config=traditional_config,
                excluded_feature_columns=excluded_feature_columns,
                split_indices=(train_indices.tolist(), test_indices.tolist()),
            )
            impact = measure_tabular_impact(
                data, processed, processing_duration_seconds=fit_duration + transform_duration,
                evaluation=evaluation, policy=policy, approved_operations=operations,
            )
            comparison = impact.baseline_comparison
            if comparison is None:
                raise ValueError("Impact measurement did not return the requested baseline comparison.")
            if comparison.autoprep.train_indices != train_indices.tolist() or comparison.autoprep.test_indices != test_indices.tolist():
                raise RuntimeError("Runner and impact module produced different train/test splits.")
            if comparison.baseline.train_indices != comparison.autoprep.train_indices or comparison.baseline.test_indices != comparison.autoprep.test_indices:
                raise RuntimeError("Traditional baseline and AutoPrep used different evaluation splits.")
            if impact.errors:
                run_errors.extend(impact.errors)
            run_warnings.extend(impact.warnings)
            run_warnings.extend(train_result.warnings)
            baseline_detail = impact.traditional_baseline_result
            feature_positions = [i for i in range(data.shape[1]) if i != target_position and str(data.columns[i]) not in excluded_feature_columns]
            valid_feature_input = data.iloc[valid_rows, feature_positions].copy().reset_index(drop=True)
            valid_feature_output = processed.iloc[valid_rows, feature_positions].copy().reset_index(drop=True)
            baseline_features = pd.concat([
                baseline_detail.processed_train_features,
                baseline_detail.processed_test_features,
            ], axis=0, ignore_index=True) if baseline_detail is not None else pd.DataFrame()
            traditional = _measurement_from_impact(
                "traditional", impact, original=valid_feature_input, processed=baseline_features,
                fit_duration=(baseline_detail.fit_duration_seconds if baseline_detail else None),
                transform_duration=(baseline_detail.transform_duration_seconds if baseline_detail else None),
                dataset_load_duration=dataset_load_duration,
                profile_duration=None, policy_duration=None,
                metrics=comparison.baseline.metrics, baseline_result=baseline_detail,
            )
            autoprep = _measurement_from_impact(
                "autoprep", impact, original=valid_feature_input, processed=valid_feature_output,
                fit_duration=fit_duration, transform_duration=transform_duration,
                dataset_load_duration=dataset_load_duration,
                profile_duration=profile_duration, policy_duration=policy_duration,
                metrics=comparison.autoprep.metrics,
            )
            if comparison.baseline.status != "success":
                traditional.status = comparison.baseline.status
                traditional.error = comparison.baseline.error
            if comparison.autoprep.status != "success":
                autoprep.status = comparison.autoprep.status
                autoprep.error = comparison.autoprep.error
            all_runs.append(BenchmarkRun(
                run_number, seed, comparison.autoprep.train_indices,
                comparison.autoprep.test_indices, traditional, autoprep,
                decisions, dict(policy.summary_counts),
                autoprep_transformations=comparison.autoprep.transformation_metadata,
                traditional_transformations=(baseline_detail.transformation_history if baseline_detail else []),
                warnings=run_warnings, errors=run_errors,
                operation_counts=_operation_counts(
                    decisions,
                    comparison.autoprep.transformation_metadata,
                    len(train_result.skipped_transformations),
                ),
            ))
        except Exception as error:
            run_errors.append(str(error))
            failed = ApproachMeasurement(
                name="failed", status="error", preprocessing_duration_seconds=None,
                fit_duration_seconds=None, transform_duration_seconds=None,
                memory_usage_bytes={}, rows_before=len(data), rows_after=0,
                columns_before=data.shape[1], columns_after=0,
                missing_values_before=int(data.isna().to_numpy().sum()), missing_values_after=0,
                duplicate_rows_before=int(data.duplicated().sum()), duplicate_rows_after=0,
                transformation_count=0, transformation_summary={}, error=str(error),
            )
            all_runs.append(BenchmarkRun(run_number, seed, [], [],
                ApproachMeasurement(**{**asdict(failed), "name": "traditional"}),
                ApproachMeasurement(**{**asdict(failed), "name": "autoprep"}),
                decisions, {}, warnings=run_warnings, errors=run_errors,
                operation_counts=_operation_counts(
                    decisions,
                    train_result.executed_transformations if train_result is not None else [],
                    len(train_result.skipped_transformations) if train_result is not None else 0,
                )))

    aggregate = _aggregate(all_runs)
    report = BenchmarkReport(
        dataset_name=loaded.file_name, target_column=target_column, task_type=task_type,
        random_seed=random_seed, number_of_runs=number_of_runs,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        dataset_load_duration_seconds=dataset_load_duration,
        configuration={"test_size": test_size, "approval": asdict(approval_config),
                       "excluded_feature_columns": list(excluded_feature_columns),
                       "suspected_leakage_feature_columns": list(suspected_leakage_feature_columns),
                       "leakage_check_status": (
                           "not assessed" if not suspected_leakage_feature_columns else
                           "passed" if not set(suspected_leakage_feature_columns).intersection(
                               [str(c) for i, c in enumerate(data.columns)
                                if i != target_position and str(c) not in excluded_feature_columns]
                           ) else "failed"
                       ),
                       "group_aware_split": group_aware_split,
                       "split_method": "stratified_group_kfold" if group_aware_split else "stratified_train_test_split",
                       "actual_model_input_columns": [str(c) for i, c in enumerate(data.columns) if i != target_position and str(c) not in excluded_feature_columns],
                       "traditional_baseline": asdict(traditional_config or TraditionalBaselineConfig()),
                       "excel_sheet_name": sheet_name if path.suffix.lower() in {".xlsx", ".xls"} else None,
                       "excel_header_row": selected_header_row,
                       "excel_header_row_source": (
                           "automatic detection" if path.suffix.lower() in {".xlsx", ".xls"} and header_row is None
                           else "user selected" if path.suffix.lower() in {".xlsx", ".xls"}
                           else None
                       ),
                       "model": type(model).__name__ if model is not None else "impact_module_default",
                       "model_description": (
                           f"{type(model).__name__} supplied by caller" if model is not None
                           else "RandomForestClassifier(n_estimators=100, random_state=run_seed) for classification"
                           if task_type == "classification"
                           else "RandomForestRegressor(n_estimators=100, random_state=run_seed) for regression"
                       ),
                       "classification_metrics": {
                           "accuracy": "standard accuracy",
                           "precision": "weighted average, zero_division=0",
                           "recall": "weighted average, zero_division=0",
                           "f1": "weighted average, zero_division=0",
                           "roc_auc": "binary positive class is the second sorted model class; multiclass uses weighted one-vs-rest",
                       } if task_type == "classification" else {},
                       "dataset_rows": int(data.shape[0]),
                       "dataset_columns": int(data.shape[1]),
                       "dataset_memory_usage_bytes_deep": int(data.memory_usage(index=True, deep=True).sum()),
                       "target_missing_rows": int(data.iloc[:, target_position].isna().sum()),
                       "target_distribution": {
                           str(label): int(count)
                           for label, count in data.iloc[:, target_position].value_counts(dropna=False).items()
                       },
                       "dataset_duplicate_rows": int(data.duplicated().sum()),
                       "memory_measurement_method": (
                           "Pandas DataFrame.memory_usage(index=True, deep=True) for input/output frames; "
                           "this is measured frame size, not peak process memory."
                       ),
                       "split_strategy": (
                           "Group-aware StratifiedGroupKFold by identical predictor records after feature exclusions when enabled; "
                           "otherwise stratified classification split when class counts and requested split size permit; "
                           "otherwise a warning records the random fallback. Regression uses a random split."
                       ),
                       "transformation_difference": (
                           "Traditional preprocessing uses its existing Feature-engine/scikit-learn pipeline; "
                           "AutoPrep applies only policy-mapped, explicitly approved operations. "
                           "Unsupported datetimes/features and unapproved recommendations may therefore differ."
                       ),
                       "seed_policy": "run_seed = random_seed + run_number - 1",
                       "comparison_note": "Paired runs are measurements; repeated-run mean and standard deviation do not alone establish superiority."},
        library_versions={"python": sys.version.split()[0], "pandas": pd.__version__,
                          "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                          "feature-engine": _package_version("feature-engine")},
        runs=all_runs, aggregate=aggregate, warnings=global_warnings,
        errors=[error for run in all_runs for error in run.errors],
    )
    report_directory = Path(report_directory)
    report_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    stem = f"{path.stem}_{timestamp}"
    csv_path, json_path = report_directory / f"{stem}.csv", report_directory / f"{stem}.json"
    _write_csv(report, csv_path)
    report.csv_report_path, report.json_report_path = str(csv_path), str(json_path)
    json_path.write_text(json.dumps(_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report)
    return report


def _write_csv(report: BenchmarkReport, path: Path) -> None:
    rows = []
    for run in report.runs:
        for measurement in (run.traditional, run.autoprep):
            rows.append({
                "dataset": report.dataset_name, "target": report.target_column,
                "task_type": report.task_type, "run": run.run_number,
                "random_seed": run.random_seed, "approach": measurement.name,
                "excluded_feature_columns": json.dumps(report.configuration.get("excluded_feature_columns", [])),
                "suspected_leakage_feature_columns": json.dumps(report.configuration.get("suspected_leakage_feature_columns", [])),
                "leakage_check_status": report.configuration.get("leakage_check_status", "not assessed"),
                "model_input_columns": json.dumps(report.configuration.get("actual_model_input_columns", [])),
                "split_method": report.configuration.get("split_method"),
                "dataset_load_duration_seconds": report.dataset_load_duration_seconds,
                "status": measurement.status,
                "preprocessing_duration_seconds": measurement.preprocessing_duration_seconds,
                "fit_duration_seconds": measurement.fit_duration_seconds,
                "transform_duration_seconds": measurement.transform_duration_seconds,
                "profile_duration_seconds": measurement.profile_duration_seconds,
                "policy_generation_duration_seconds": measurement.policy_generation_duration_seconds,
                "model_evaluation_duration_seconds": measurement.model_evaluation_duration_seconds,
                "total_pipeline_duration_seconds": measurement.total_pipeline_duration_seconds,
                "total_pipeline_including_shared_load_seconds": measurement.total_pipeline_including_shared_load_seconds,
                "rows_before": measurement.rows_before, "rows_after": measurement.rows_after,
                "columns_before": measurement.columns_before, "columns_after": measurement.columns_after,
                "missing_values_before": measurement.missing_values_before,
                "missing_values_after": measurement.missing_values_after,
                "duplicate_rows_before": measurement.duplicate_rows_before,
                "duplicate_rows_after": measurement.duplicate_rows_after,
                "transformation_count": measurement.transformation_count,
                "transformation_summary": json.dumps(measurement.transformation_summary),
                "recommended_operation_count": run.operation_counts.get("recommended", 0),
                "approved_operation_count": run.operation_counts.get("approved", 0),
                "executed_operation_count": run.operation_counts.get("executed", 0),
                "skipped_operation_count": run.operation_counts.get("skipped", 0),
                "rejected_operation_count": run.operation_counts.get("rejected", 0),
                "failed_operation_count": run.operation_counts.get("failed", 0),
                "preprocessing_skipped_operation_count": run.operation_counts.get("preprocessing_skipped", 0),
                "memory_usage_bytes": json.dumps(measurement.memory_usage_bytes),
                **measurement.metrics,
                "error": measurement.error,
            })
    pd.DataFrame(rows).to_csv(path, index=False)


def print_summary(report: BenchmarkReport) -> None:
    """Print compact run-level metrics and paired repeated-run aggregates."""
    print(f"Benchmark: {report.dataset_name} | target={report.target_column!r} | task={report.task_type}")
    print(f"Runs: {report.number_of_runs} | initial seed: {report.random_seed}")
    print(f"Shared dataset load: {report.dataset_load_duration_seconds:.3f}s")
    for run in report.runs:
        print(f"\nRun {run.run_number} (seed={run.random_seed})")
        for measurement in (run.traditional, run.autoprep):
            metric_text = ", ".join(f"{key}={value:.4f}" for key, value in measurement.metrics.items() if value is not None)
            print(f"  {measurement.name}: {measurement.status}; prep={measurement.preprocessing_duration_seconds}; "
                  f"fit={measurement.fit_duration_seconds}; transform={measurement.transform_duration_seconds}; "
                  f"total={measurement.total_pipeline_duration_seconds}; {metric_text}")
            if measurement.error:
                print(f"    error: {measurement.error}")
    print("\nRepeated-run summary (mean ± standard deviation)")
    for approach, values in report.aggregate.items():
        print(f"  {approach}")
        for metric, stats in values.get("metrics", {}).items():
            print(f"    {metric}: {stats['mean']} ± {stats['standard_deviation']} ({stats['successful_runs']} runs)")
    print(f"\nCSV report: {report.csv_report_path}\nJSON report: {report.json_report_path}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="CSV, XLSX, XLS or JSON dataset path")
    parser.add_argument("--target", required=True, help="Target column name")
    parser.add_argument("--task", required=True, choices=("classification", "regression"))
    parser.add_argument("--seed", type=int, default=42, help="Initial random seed (default: 42)")
    parser.add_argument("--runs", type=int, default=5, help="Number of paired runs (default: 5)")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--exclude-feature", action="append", default=[], metavar="COLUMN",
                        help="Exclude a predictor column (repeatable)")
    parser.add_argument("--suspected-leakage-feature", action="append", default=[], metavar="COLUMN",
                        help="Record a caller-specified leakage check (repeatable)")
    parser.add_argument("--group-aware-split", action="store_true",
                        help="Keep identical predictor rows in one partition")
    parser.add_argument("--output-dir", default="benchmark_results")
    parser.add_argument("--sheet", default="0", help="Excel worksheet name or zero-based index (default: 0)")
    parser.add_argument("--header-row", type=int, default=None,
                        help="Excel header row, zero-based; defaults to loader detection")
    parser.add_argument("--approve-iqr-clipping", action="store_true",
                        help="Approve policy-recommended IQR clipping (default: off)")
    parser.add_argument("--approve-constant-drop", action="store_true",
                        help="Approve policy-recommended constant feature drops (default: off)")
    parser.add_argument("--approve-low-cardinality-one-hot", action="store_true",
                        help="Approve policy-recommended one-hot encoding up to the configured limit")
    parser.add_argument("--approve-datetime-extraction", action="store_true",
                        help="Approve policy-recommended datetime component extraction")
    args = parser.parse_args(argv)
    try:
        sheet: str | int = int(args.sheet) if args.sheet.isdigit() else args.sheet
        approvals = BenchmarkApprovalConfig(
            approve_iqr_clipping=args.approve_iqr_clipping,
            approve_constant_feature_drop=args.approve_constant_drop,
            approve_low_cardinality_one_hot=args.approve_low_cardinality_one_hot,
            approve_datetime_extraction=args.approve_datetime_extraction,
        )
        run_benchmark(args.dataset, args.target, args.task, random_seed=args.seed,
                      number_of_runs=args.runs, test_size=args.test_size,
                      report_directory=args.output_dir, approval_config=approvals,
                      sheet_name=sheet, header_row=args.header_row,
                      excluded_feature_columns=tuple(args.exclude_feature),
                      suspected_leakage_feature_columns=tuple(args.suspected_leakage_feature),
                      group_aware_split=args.group_aware_split)
        return 0
    except Exception as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
