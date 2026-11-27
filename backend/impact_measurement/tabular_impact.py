"""Dataset impact reports and leakage-aware tabular model evaluation."""

from dataclasses import dataclass, field, replace
import math
import time
from typing import Any, Literal, Optional, Sequence

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_string_dtype,
)

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from backend.policy_engine.tabular_policy import TabularPolicyResult
from backend.preprocessing.tabular_preprocessor import (
    ApprovedOperation,
    TabularPreprocessingResult,
    TransformationRecord,
    apply_fitted_transformations,
    preprocess_tabular_dataset,
)
from backend.profiler.tabular_profiler import ColumnRef


TaskType = Literal["classification", "regression"]
TRADITIONAL_BASELINE_DESCRIPTION = (
    "Training-only Feature-engine median imputation and Scikit-learn standard scaling "
    "for numeric features; Scikit-learn most-frequent imputation and Scikit-learn "
    "one-hot encoding with unknown categories ignored for categorical/boolean features; "
    "datetime features omitted with warnings. Optional Feature-engine Winsorizer, "
    "DropConstantFeatures, and RareLabelEncoder steps are disabled by default."
)


@dataclass
class DatasetSnapshot:
    rows: int
    columns: int
    memory_usage_bytes: int
    memory_usage_mb: float
    missing_cells: int
    duplicate_rows: int


@dataclass
class DatasetImpactReport:
    original: DatasetSnapshot
    processed: DatasetSnapshot
    row_count_change: int
    column_count_change: int
    memory_change_bytes: int
    missing_cells_change: int
    duplicate_rows_change: int
    transformations_executed: int
    transformation_summary: dict[str, int]


@dataclass
class ModelEvaluationResult:
    status: str
    task_type: TaskType
    model_name: str
    metrics: dict[str, Optional[float]] = field(default_factory=dict)
    train_rows: int = 0
    test_rows: int = 0
    preprocessing_fit_rows: int = 0
    train_indices: list[int] = field(default_factory=list)
    test_indices: list[int] = field(default_factory=list)
    transformation_metadata: list[TransformationRecord] = field(default_factory=list)
    model_fit_duration_seconds: Optional[float] = None
    prediction_duration_seconds: Optional[float] = None
    evaluation_duration_seconds: Optional[float] = None
    model_input_fit_duration_seconds: Optional[float] = None
    model_input_transform_duration_seconds: Optional[float] = None
    error: Optional[str] = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class BaselineComparison:
    baseline: ModelEvaluationResult
    autoprep: ModelEvaluationResult
    metric_differences: dict[str, Optional[float]] = field(default_factory=dict)
    comparison_note: str = (
        "Differences are AutoPrep pipeline metrics minus baseline metrics; "
        "they are measurements and do not by themselves establish improvement."
    )
    baseline_definition: str = TRADITIONAL_BASELINE_DESCRIPTION
    traditional_baseline_result: Any = None


@dataclass
class ModelEvaluationConfig:
    target_column: str | ColumnRef
    task_type: TaskType
    model: Any = None
    test_size: float = 0.2
    random_state: int = 42
    compare_baseline: bool = False
    traditional_baseline_config: Any = None
    excluded_feature_columns: Sequence[str] = field(default_factory=tuple)
    split_indices: Optional[tuple[Sequence[int], Sequence[int]]] = None


@dataclass
class TabularImpactResult:
    dataset_impact: DatasetImpactReport
    processing_duration_seconds: Optional[float]
    transformations: list[TransformationRecord] = field(default_factory=list)
    transformation_summary: dict[str, int] = field(default_factory=dict)
    ml_evaluation: Optional[ModelEvaluationResult] = None
    baseline_comparison: Optional[BaselineComparison] = None
    traditional_baseline_result: Any = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _duplicate_rows(data: pd.DataFrame) -> int:
    try:
        return int(data.duplicated().sum())
    except (TypeError, ValueError):
        seen: set[tuple[str, ...]] = set()
        count = 0
        for row in data.itertuples(index=False, name=None):
            key = tuple(
                "<missing>" if _is_missing(value) else f"{type(value).__qualname__}:{value!r}"
                for value in row
            )
            if key in seen:
                count += 1
            else:
                seen.add(key)
        return count


def _is_missing(value: Any) -> bool:
    try:
        result = pd.isna(value)
        return bool(result) if np.ndim(result) == 0 else False
    except (TypeError, ValueError):
        return False


def _snapshot(data: pd.DataFrame) -> DatasetSnapshot:
    memory = int(data.memory_usage(index=True, deep=True).sum())
    return DatasetSnapshot(
        rows=int(data.shape[0]),
        columns=int(data.shape[1]),
        memory_usage_bytes=memory,
        memory_usage_mb=memory / (1024 ** 2),
        missing_cells=int(data.isna().to_numpy().sum()),
        duplicate_rows=_duplicate_rows(data),
    )


def _transformation_records(
    processed_data: pd.DataFrame | TabularPreprocessingResult,
    transformations: Optional[Sequence[TransformationRecord]],
) -> tuple[pd.DataFrame, list[TransformationRecord]]:
    if isinstance(processed_data, TabularPreprocessingResult):
        records = list(transformations if transformations is not None else processed_data.executed_transformations)
        return processed_data.data, records
    records = list(transformations or [])
    return processed_data, records


def measure_tabular_impact(
    original_data: pd.DataFrame,
    processed_data: pd.DataFrame | TabularPreprocessingResult,
    *,
    processing_duration_seconds: Optional[float] = None,
    transformations: Optional[Sequence[TransformationRecord]] = None,
    evaluation: Optional[ModelEvaluationConfig] = None,
    policy: Optional[TabularPolicyResult] = None,
    approved_operations: Sequence[ApprovedOperation] = (),
) -> TabularImpactResult:
    """Compare datasets and optionally evaluate an approved train-only pipeline.

    Pass the measured preprocessing duration explicitly; this function does
    not mislabel report-generation time as preprocessing time. If evaluation
    is requested, rows with missing targets are excluded before one shared
    train/test split. The AutoPrep operations are refit on training features
    only and replayed on test features. Baseline preprocessing is also fit on
    training features only.

    The defined traditional baseline is median imputation and standard
    scaling for numeric features, scikit-learn most-frequent imputation and one-hot
    encoding for categorical/boolean features; unsupported datetime columns
    are omitted with warnings. The same evaluation model is used for both
    pipelines, with an evaluation-only adapter after the AutoPrep pipeline.
    """
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(original_data, pd.DataFrame):
        raise TypeError("original_data must be a pandas DataFrame")
    if isinstance(processed_data, TabularPreprocessingResult):
        processed_frame, records = _transformation_records(processed_data, transformations)
        if processed_data.errors:
            warnings.extend(f"Preprocessor reported: {error}" for error in processed_data.errors)
    elif isinstance(processed_data, pd.DataFrame):
        processed_frame, records = _transformation_records(processed_data, transformations)
    else:
        raise TypeError("processed_data must be a DataFrame or TabularPreprocessingResult")

    original_snapshot = _snapshot(original_data)
    processed_snapshot = _snapshot(processed_frame)
    summary = _summarize_transformations(records)
    impact = DatasetImpactReport(
        original=original_snapshot,
        processed=processed_snapshot,
        row_count_change=processed_snapshot.rows - original_snapshot.rows,
        column_count_change=processed_snapshot.columns - original_snapshot.columns,
        memory_change_bytes=processed_snapshot.memory_usage_bytes - original_snapshot.memory_usage_bytes,
        missing_cells_change=processed_snapshot.missing_cells - original_snapshot.missing_cells,
        duplicate_rows_change=processed_snapshot.duplicate_rows - original_snapshot.duplicate_rows,
        transformations_executed=len(records),
        transformation_summary=summary,
    )

    if processing_duration_seconds is not None:
        if not isinstance(processing_duration_seconds, (int, float)) or not math.isfinite(float(processing_duration_seconds)) or processing_duration_seconds < 0:
            errors.append("processing_duration_seconds must be a finite, non-negative number")
            processing_duration_seconds = None
        else:
            processing_duration_seconds = float(processing_duration_seconds)
    else:
        warnings.append("Processing duration was not supplied; only dataset/report measurements are available.")

    ml_result = None
    baseline_result = None
    comparison = None
    if evaluation is not None:
        if records and not approved_operations:
            warnings.append(
                "Leakage-safe ML evaluation refits only the supplied approved_operations on training data; "
                "full-data transformation records are used for impact reporting, not reused for model evaluation."
            )
        autoprep_result, baseline_result, evaluation_warnings, baseline_pipeline_result = _evaluate(
            original_data,
            evaluation,
            policy=policy,
            approved_operations=approved_operations,
        )
        ml_result = autoprep_result
        warnings.extend(evaluation_warnings)
        if autoprep_result.error:
            errors.append(f"AutoPrep ML evaluation failed: {autoprep_result.error}")
        if baseline_result is not None and baseline_result.error:
            errors.append(f"Baseline ML evaluation failed: {baseline_result.error}")
        if evaluation.compare_baseline and baseline_result is not None:
            metric_names = set(baseline_result.metrics) | set(autoprep_result.metrics)
            comparison = BaselineComparison(
                baseline=baseline_result,
                autoprep=autoprep_result,
                traditional_baseline_result=baseline_pipeline_result,
                metric_differences={
                    key: (
                        autoprep_result.metrics[key] - baseline_result.metrics[key]
                        if autoprep_result.metrics.get(key) is not None
                        and baseline_result.metrics.get(key) is not None
                        else None
                    )
                    for key in sorted(metric_names)
                },
            )

    return TabularImpactResult(
        dataset_impact=impact,
        processing_duration_seconds=processing_duration_seconds,
        transformations=records,
        transformation_summary=summary,
        ml_evaluation=ml_result,
        baseline_comparison=comparison,
        traditional_baseline_result=baseline_pipeline_result if evaluation is not None else None,
        errors=errors,
        warnings=warnings,
    )


def _summarize_transformations(records: Sequence[TransformationRecord]) -> dict[str, int]:
    summary: dict[str, int] = {}
    for record in records:
        summary[record.operation] = summary.get(record.operation, 0) + 1
    return summary


def _resolve_target(data: pd.DataFrame, target: str | ColumnRef) -> int:
    if isinstance(target, ColumnRef):
        if target.position < 0 or target.position >= data.shape[1]:
            raise ValueError(f"Target position {target.position} is outside the input DataFrame.")
        if str(data.columns[target.position]) != target.name:
            raise ValueError("Target ColumnRef name does not match the column at its position.")
        return target.position
    matches = [index for index, name in enumerate(data.columns) if str(name) == target]
    if not matches:
        raise ValueError(f"Target column {target!r} was not found.")
    if len(matches) > 1:
        raise ValueError(f"Target column {target!r} is duplicated; pass a ColumnRef with a position.")
    return matches[0]


def _stringify_categories(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=object)
    output = np.empty(array.shape, dtype=object)
    for index, value in np.ndenumerate(array):
        output[index] = np.nan if _is_missing(value) else str(value)
    return output


def _stringify_identifier_categories(values: Any) -> np.ndarray:
    """Keep missing numeric IDs as an explicit model-input category."""
    array = np.asarray(values, dtype=object)
    output = np.empty(array.shape, dtype=object)
    for index, value in np.ndenumerate(array):
        output[index] = "__AUTOPREP_MISSING__" if _is_missing(value) else str(value)
    return output


def _replace_infinities(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=float).copy()
    array[~np.isfinite(array)] = np.nan
    return array


def _expand_datetimes(data: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Replace datetime columns with deterministic numeric date-part columns."""
    pieces: list[pd.DataFrame] = []
    warnings: list[str] = []
    used = {str(name) for name in data.columns}
    for position in range(data.shape[1]):
        series = data.iloc[:, position]
        if is_datetime64_any_dtype(series.dtype):
            base = str(data.columns[position])
            new_columns = {}
            for component, values in (
                ("year", series.dt.year),
                ("month", series.dt.month),
                ("day", series.dt.day),
                ("weekday", series.dt.day_of_week),
            ):
                candidate = f"{base}__{component}"
                suffix = 2
                while candidate in used:
                    candidate = f"{base}__{component} [{suffix}]"
                    suffix += 1
                used.add(candidate)
                new_columns[candidate] = values
            pieces.append(pd.DataFrame(new_columns, index=data.index))
        elif is_numeric_dtype(series.dtype) or is_bool_dtype(series.dtype) or isinstance(series.dtype, pd.CategoricalDtype) or is_string_dtype(series.dtype) or series.dtype == object:
            pieces.append(series.to_frame(name=str(data.columns[position])))
        else:
            warnings.append(f"Ignored unsupported model input column at position {position} (dtype {series.dtype}).")
    if not pieces:
        return pd.DataFrame(index=data.index), warnings
    return pd.concat(pieces, axis=1), warnings


def _build_model_adapter(
    train: pd.DataFrame,
    identifier_positions: Sequence[int] = (),
) -> tuple[ColumnTransformer, list[str]]:
    """Build a training-fitted model adapter, respecting identified numeric IDs."""
    identifier_set = set(identifier_positions)
    numeric_positions: list[int] = []
    categorical_positions: list[int] = []
    identifier_categorical_positions: list[int] = []
    for position in range(train.shape[1]):
        dtype = train.iloc[:, position].dtype
        if position in identifier_set and is_numeric_dtype(dtype):
            identifier_categorical_positions.append(position)
        elif is_numeric_dtype(dtype) and not is_bool_dtype(dtype) and not pd.api.types.is_complex_dtype(dtype):
            numeric_positions.append(position)
        elif is_bool_dtype(dtype) or isinstance(dtype, pd.CategoricalDtype) or is_string_dtype(dtype) or dtype == object:
            categorical_positions.append(position)

    transformers = []
    if numeric_positions:
        numeric_pipeline = Pipeline([
            ("finite", FunctionTransformer(_replace_infinities, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_positions))
    if categorical_positions:
        categorical_pipeline = Pipeline([
            ("stringify", FunctionTransformer(_stringify_categories, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipeline, categorical_positions))
    if identifier_categorical_positions:
        identifier_pipeline = Pipeline([
            ("stringify_with_missing_category", FunctionTransformer(
                _stringify_identifier_categories, feature_names_out="one-to-one"
            )),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("numeric_identifiers", identifier_pipeline, identifier_categorical_positions))
    if not transformers:
        raise ValueError("No supported numerical, categorical, boolean, or datetime features remain.")

    adapter = ColumnTransformer(transformers, remainder="drop", sparse_threshold=1.0)
    warnings = []
    if identifier_categorical_positions:
        warnings.append(
            "Evaluation-only model adapter encodes profiler-identified numeric identifiers as categorical values "
            "and retains missingness as the explicit '__AUTOPREP_MISSING__' category. This is separate from "
            "approved AutoPrep preprocessing and does not alter the preprocessing result."
        )
    return adapter, warnings


def _default_model(task_type: TaskType, random_state: int):
    if task_type == "classification":
        return RandomForestClassifier(n_estimators=100, random_state=random_state)
    return RandomForestRegressor(n_estimators=100, random_state=random_state)


def _failed_evaluation(task_type: TaskType, model_name: str, message: str) -> ModelEvaluationResult:
    return ModelEvaluationResult(
        status="error", task_type=task_type, model_name=model_name, error=message
    )


def _evaluate(
    data: pd.DataFrame,
    config: ModelEvaluationConfig,
    *,
    policy: Optional[TabularPolicyResult],
    approved_operations: Sequence[ApprovedOperation],
) -> tuple[ModelEvaluationResult, Optional[ModelEvaluationResult], list[str], Any]:
    warnings: list[str] = []
    if config.task_type not in {"classification", "regression"}:
        failed = _failed_evaluation(str(config.task_type), "unknown", "task_type must be classification or regression")
        return failed, (_failed_evaluation(str(config.task_type), "unknown", failed.error) if config.compare_baseline else None), warnings, None
    if not 0 < config.test_size < 1:
        failed = _failed_evaluation(config.task_type, "unknown", "test_size must be between 0 and 1")
        return failed, (_failed_evaluation(config.task_type, "unknown", failed.error) if config.compare_baseline else None), warnings, None

    requested_model = (
        config.model
        if config.model is not None
        else _default_model(config.task_type, config.random_state)
    )
    model_name = type(requested_model).__name__
    try:
        target_position = _resolve_target(data, config.target_column)
    except ValueError as error:
        failed = _failed_evaluation(config.task_type, model_name, str(error))
        return failed, (_failed_evaluation(config.task_type, model_name, str(error)) if config.compare_baseline else None), warnings, None

    target = data.iloc[:, target_position].reset_index(drop=True)
    excluded = set(config.excluded_feature_columns)
    if config.target_column in excluded:
        message = "The target column cannot also be an excluded feature."
        failed = _failed_evaluation(config.task_type, model_name, message)
        return failed, (_failed_evaluation(config.task_type, model_name, message) if config.compare_baseline else None), warnings, None
    labels = [str(label) for label in data.columns]
    unknown = excluded.difference(labels)
    if unknown:
        message = f"Unknown excluded feature column(s): {sorted(unknown)}"
        failed = _failed_evaluation(config.task_type, model_name, message)
        return failed, (_failed_evaluation(config.task_type, model_name, message) if config.compare_baseline else None), warnings, None
    feature_positions = [position for position in range(data.shape[1]) if position != target_position and str(data.columns[position]) not in excluded]
    features = data.iloc[:, feature_positions].reset_index(drop=True).copy()
    valid_target = target.notna().to_numpy().copy()
    if config.task_type == "regression":
        numeric_target = pd.to_numeric(target, errors="coerce")
        numeric_values = numeric_target.to_numpy(dtype=float, na_value=np.nan)
        valid_target &= np.isfinite(numeric_values)
        target = pd.Series(numeric_values, name=target.name)
    removed_targets = int((~valid_target).sum())
    if removed_targets:
        warnings.append(f"Excluded {removed_targets} row(s) with missing or invalid target values before splitting.")
    valid_rows = np.flatnonzero(valid_target)
    features = features.iloc[valid_rows].reset_index(drop=True)
    target = target.iloc[valid_rows].reset_index(drop=True)
    if len(valid_rows) < 3:
        message = "At least three rows with valid target values are needed for a train/test evaluation."
        failed = _failed_evaluation(config.task_type, model_name, message)
        baseline = _failed_evaluation(config.task_type, model_name, message) if config.compare_baseline else None
        return failed, baseline, warnings, None

    if config.split_indices is not None:
        source_train, source_test = (np.asarray(part, dtype=int) for part in config.split_indices)
        row_to_valid = {source: row for row, source in enumerate(valid_rows)}
        try:
            train_indices = np.asarray([row_to_valid[i] for i in source_train], dtype=int)
            test_indices = np.asarray([row_to_valid[i] for i in source_test], dtype=int)
            if set(train_indices) & set(test_indices) or len(train_indices) + len(test_indices) != len(valid_rows):
                raise ValueError("provided split indices do not partition all valid target rows")
        except (KeyError, ValueError) as error:
            message = f"Invalid supplied train/test split: {error}"
            failed = _failed_evaluation(config.task_type, model_name, message)
            return failed, (_failed_evaluation(config.task_type, model_name, message) if config.compare_baseline else None), warnings, None
    elif config.task_type == "classification":
        try:
            class_counts = target.value_counts(dropna=True)
            class_count = len(class_counts)
            test_count = int(math.ceil(len(target) * config.test_size))
            train_count = len(target) - test_count
            can_stratify = (
                class_count > 1
                and class_counts.min() >= 2
                and test_count >= class_count
                and train_count >= class_count
            )
            stratify = target if can_stratify else None
        except (TypeError, ValueError):
            stratify = None
        if stratify is None and target.nunique(dropna=True) > 1:
            warnings.append("Could not safely stratify this small or unusual classification target; using a random split.")
    else:
        stratify = None

    if config.split_indices is None:
      indices = np.arange(len(features))
      try:
        train_indices, test_indices = train_test_split(
            indices,
            test_size=config.test_size,
            random_state=config.random_state,
            shuffle=True,
            stratify=stratify,
        )
      except ValueError as error:
        message = f"Could not create a train/test split: {error}"
        failed = _failed_evaluation(config.task_type, model_name, message)
        baseline = _failed_evaluation(config.task_type, model_name, message) if config.compare_baseline else None
        return failed, baseline, warnings, None

    train_source_indices = valid_rows[train_indices]
    test_source_indices = valid_rows[test_indices]

    x_train = features.iloc[train_indices].copy()
    x_test = features.iloc[test_indices].copy()
    y_train = target.iloc[train_indices]
    y_test = target.iloc[test_indices]
    if config.task_type == "classification" and y_train.nunique(dropna=True) < 2:
        message = "Training split contains fewer than two classes; classification metrics cannot be computed."
        failed = _failed_evaluation(config.task_type, model_name, message)
        failed.train_rows, failed.test_rows = len(train_indices), len(test_indices)
        failed.train_indices, failed.test_indices = train_source_indices.tolist(), test_source_indices.tolist()
        baseline = _failed_evaluation(config.task_type, model_name, message) if config.compare_baseline else None
        return failed, baseline, warnings, None

    autoprep_train = x_train.copy()
    autoprep_test = x_test.copy()
    feature_policy = replace(policy, target_columns=[]) if policy is not None else TabularPolicyResult(task_type=config.task_type)
    identifier_source_positions = {
        item.column_position
        for item in (policy.column_recommendations if policy is not None else [])
        if item.issue_detected == "identifier-like column" and item.column_position is not None
    }
    identifier_feature_positions = {
        feature_positions.index(position)
        for position in identifier_source_positions
        if position in feature_positions
    }
    remapped_operations: list[ApprovedOperation] = []
    for operation in approved_operations:
        if not isinstance(operation, ApprovedOperation):
            warnings.append("Ignored an invalid approved-operation entry during evaluation.")
            continue
        if operation.column_position is None:
            remapped_operations.append(operation)
            continue
        if operation.column_position == target_position:
            warnings.append(f"Ignored operation {operation.operation!r} on the target during feature-only evaluation.")
            continue
        try:
            feature_position = feature_positions.index(operation.column_position)
        except ValueError:
            warnings.append(f"Ignored operation {operation.operation!r} with invalid source position {operation.column_position}.")
            continue
        remapped_operations.append(replace(operation, column_position=feature_position))

    try:
        prep_result = preprocess_tabular_dataset(
            autoprep_train,
            feature_policy,
            remapped_operations,
            allow_target_operations=True,
        )
        if prep_result.errors:
            raise ValueError("Approved AutoPrep operation failed: " + "; ".join(prep_result.errors))
        if prep_result.skipped_transformations:
            warnings.extend(
                f"AutoPrep operation skipped during evaluation: {item.reason}"
                for item in prep_result.skipped_transformations
            )
        autoprep_train = prep_result.data
        autoprep_test = apply_fitted_transformations(autoprep_test, prep_result.transformation_metadata)
        dropped_positions = {
            item.column_position for item in prep_result.transformation_metadata
            if item.operation == "drop_column"
        }
        identifier_feature_positions = {
            position - sum(dropped < position for dropped in dropped_positions)
            for position in identifier_feature_positions
            if position not in dropped_positions
        }
    except Exception as error:
        failed = _failed_evaluation(config.task_type, model_name, str(error))
        failed.train_rows, failed.test_rows = len(train_indices), len(test_indices)
        failed.train_indices, failed.test_indices = train_source_indices.tolist(), test_source_indices.tolist()
        baseline = None
        baseline_pipeline_result = None
        if config.compare_baseline:
            baseline, baseline_pipeline_result = _evaluate_traditional_baseline(
                x_train, x_test, y_train, y_test, train_source_indices, test_source_indices,
                requested_model, config, model_name,
            )
        return failed, baseline, warnings, baseline_pipeline_result

    autoprep_eval = _run_model_evaluation(
        autoprep_train, autoprep_test, y_train, y_test, train_source_indices, test_source_indices,
        requested_model, config.task_type, model_name,
        identifier_feature_positions=identifier_feature_positions,
    )
    autoprep_eval.preprocessing_fit_rows = len(train_indices)
    autoprep_eval.transformation_metadata = list(prep_result.transformation_metadata)
    warnings.extend(f"AutoPrep model evaluation: {item}" for item in autoprep_eval.warnings)

    baseline_eval = None
    baseline_pipeline_result = None
    if config.compare_baseline:
        baseline_eval, baseline_pipeline_result = _evaluate_traditional_baseline(
            x_train, x_test, y_train, y_test, train_source_indices, test_source_indices,
            requested_model, config, model_name,
        )
        baseline_eval.preprocessing_fit_rows = len(train_indices)
        warnings.extend(f"Traditional model evaluation: {item}" for item in baseline_eval.warnings)
    return autoprep_eval, baseline_eval, warnings, baseline_pipeline_result


def _run_model_evaluation(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    requested_model: Any,
    task_type: TaskType,
    model_name: str,
    *,
    model_input_preprocessed: bool = False,
    identifier_feature_positions: Sequence[int] = (),
) -> ModelEvaluationResult:
    result = ModelEvaluationResult(
        status="error",
        task_type=task_type,
        model_name=model_name,
        train_rows=len(train_indices),
        test_rows=len(test_indices),
        preprocessing_fit_rows=len(train_indices),
        train_indices=train_indices.tolist(),
        test_indices=test_indices.tolist(),
    )
    evaluation_started = time.perf_counter()
    try:
        if model_input_preprocessed:
            x_train_encoded = x_train
            x_test_encoded = x_test
        else:
            train_features, adapter_warnings = _expand_datetimes(x_train)
            test_features, _ = _expand_datetimes(x_test)
            result.warnings.extend(adapter_warnings)
            result.warnings.append(
                "The impact evaluator fits a training-only model-input adapter after AutoPrep operations "
                "(numeric median imputation/scaling and categorical mode imputation/one-hot encoding); "
                "these evaluation steps are separate from approved AutoPrep transformations and do not "
                "change the reported processed DataFrame."
            )
            if train_features.shape[1] != test_features.shape[1]:
                raise ValueError("Train/test feature preparation produced different column counts.")
            adapter, adapter_warnings = _build_model_adapter(
                train_features, identifier_positions=identifier_feature_positions
            )
            result.warnings.extend(adapter_warnings)
            adapter_fit_started = time.perf_counter()
            adapter.fit(train_features)
            result.model_input_fit_duration_seconds = time.perf_counter() - adapter_fit_started
            adapter_transform_started = time.perf_counter()
            x_train_encoded = adapter.transform(train_features)
            x_test_encoded = adapter.transform(test_features)
            result.model_input_transform_duration_seconds = time.perf_counter() - adapter_transform_started
        model = clone(requested_model)
        fit_started = time.perf_counter()
        model.fit(x_train_encoded, y_train)
        result.model_fit_duration_seconds = time.perf_counter() - fit_started
        prediction_started = time.perf_counter()
        predictions = model.predict(x_test_encoded)
        if task_type == "classification":
            auc = None
            try:
                if hasattr(model, "predict_proba"):
                    scores = model.predict_proba(x_test_encoded)
                    classes = np.asarray(model.classes_)
                    if len(classes) == 2:
                        auc = float(roc_auc_score(y_test, scores[:, 1]))
                    else:
                        auc = float(roc_auc_score(
                            y_test, scores, labels=classes,
                            multi_class="ovr", average="weighted",
                        ))
                elif hasattr(model, "decision_function"):
                    scores = model.decision_function(x_test_encoded)
                    auc = float(roc_auc_score(y_test, scores))
                else:
                    result.warnings.append(
                        "ROC-AUC is unavailable because the evaluation model exposes neither predict_proba nor decision_function."
                    )
            except (ValueError, IndexError) as error:
                result.warnings.append(f"ROC-AUC could not be computed: {error}")
            result.prediction_duration_seconds = time.perf_counter() - prediction_started
            result.metrics = {
                "accuracy": float(accuracy_score(y_test, predictions)),
                "precision_weighted": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
                "recall_weighted": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
                "f1_weighted": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
                "roc_auc": auc,
            }
            result.warnings.append("Precision, recall, and F1 use weighted averaging.")
        else:
            result.prediction_duration_seconds = time.perf_counter() - prediction_started
            result.metrics = {
                "mae": float(mean_absolute_error(y_test, predictions)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
                "r2": float(r2_score(y_test, predictions)) if len(y_test) >= 2 else None,
            }
            if len(y_test) < 2:
                result.warnings.append("R2 is unavailable because the test set has fewer than two rows.")
        result.status = "success"
        result.error = None
    except Exception as error:
        result.error = str(error)
        result.status = "error"
    finally:
        result.evaluation_duration_seconds = time.perf_counter() - evaluation_started
    return result


def _evaluate_traditional_baseline(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    requested_model: Any,
    config: ModelEvaluationConfig,
    model_name: str,
) -> tuple[ModelEvaluationResult, Any]:
    """Fit the Feature-engine baseline on the shared training split."""
    from backend.benchmarking.traditional_baseline import fit_transform_traditional_baseline

    baseline = fit_transform_traditional_baseline(
        x_train,
        x_test,
        y_train,
        y_test,
        config=config.traditional_baseline_config,
    )
    if baseline.status != "success":
        failed = _failed_evaluation(
            config.task_type,
            model_name,
            "; ".join(baseline.errors) or "Traditional baseline preprocessing failed.",
        )
        failed.train_rows, failed.test_rows = len(train_indices), len(test_indices)
        failed.train_indices, failed.test_indices = train_indices.tolist(), test_indices.tolist()
        failed.preprocessing_fit_rows = len(train_indices)
        return failed, baseline

    evaluation = _run_model_evaluation(
        baseline.processed_train_features,
        baseline.processed_test_features,
        y_train,
        y_test,
        train_indices,
        test_indices,
        requested_model,
        config.task_type,
        model_name,
        model_input_preprocessed=True,
    )
    evaluation.preprocessing_fit_rows = len(train_indices)
    evaluation.warnings.extend(baseline.warnings)
    return evaluation, baseline
