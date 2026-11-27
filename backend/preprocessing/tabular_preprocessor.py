"""Approved, reproducible tabular transformations for AutoPrep.

This module only executes operations explicitly supplied as approved. It does
not apply the recommendations in a policy result automatically.
"""

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_string_dtype,
)

from backend.policy_engine.tabular_policy import TabularPolicyResult


SUPPORTED_OPERATIONS = {
    "median_imputation",
    "mean_imputation",
    "mode_imputation",
    "constant_imputation",
    "drop_column",
    "iqr_clipping",
    "one_hot_encoding",
    "standard_scaling",
    "min_max_scaling",
    "datetime_extraction",
}
_DATETIME_COMPONENTS = {"year", "month", "day", "weekday"}


@dataclass(frozen=True)
class ApprovedOperation:
    """A requested operation; ``approved`` must be true to execute it.

    ``column_position`` refers to the original input DataFrame. Supported
    operation names and their parameters are documented in
    :func:`preprocess_tabular_dataset`.
    """

    operation: str
    column_position: Optional[int] = None
    parameters: Optional[dict[str, Any]] = None
    approved: bool = False
    column_name: Optional[str] = None


@dataclass
class TransformationRecord:
    """Executed operation and fitted parameters for reproducible replay."""

    operation: str
    column_name: str
    column_position: int
    fitted_parameters: dict[str, Any] = field(default_factory=dict)
    before_statistics: dict[str, Any] = field(default_factory=dict)
    after_statistics: dict[str, Any] = field(default_factory=dict)


@dataclass
class SkippedTransformation:
    operation: str
    column_name: Optional[str]
    column_position: Optional[int]
    reason: str


@dataclass
class TabularPreprocessingResult:
    data: pd.DataFrame
    status: str
    executed_transformations: list[TransformationRecord] = field(default_factory=list)
    skipped_transformations: list[SkippedTransformation] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    transformation_metadata: list[TransformationRecord] = field(default_factory=list)


def _is_missing_scalar(value: Any) -> bool:
    try:
        result = pd.isna(value)
        return bool(result) if np.ndim(result) == 0 else False
    except (TypeError, ValueError):
        return False


def _category_token(value: Any) -> tuple[Any, ...]:
    tag = (type(value).__module__, type(value).__qualname__)
    try:
        hash(value)
    except (TypeError, ValueError) as error:
        raise ValueError("One-hot encoding requires hashable category values.") from error
    return (*tag, value)


def _column_statistics(series: pd.Series) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "dtype": str(series.dtype),
        "missing_count": int(series.isna().sum()),
        "non_missing_count": int(series.notna().sum()),
    }
    try:
        stats["unique_values"] = int(series.nunique(dropna=True))
    except (TypeError, ValueError):
        stats["unique_values"] = len({_category_token(v) for v in series.array if not _is_missing_scalar(v)})
    if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
        numeric = pd.to_numeric(series, errors="coerce")
        values = numeric.to_numpy(dtype=float, na_value=np.nan)
        finite = values[np.isfinite(values)]
        stats["minimum"] = float(np.min(finite)) if finite.size else None
        stats["maximum"] = float(np.max(finite)) if finite.size else None
        stats["mean"] = float(np.mean(finite)) if finite.size else None
    return stats


def _replace_series(data: pd.DataFrame, position: int, series: pd.Series) -> pd.DataFrame:
    """Replace one column by position, safely supporting duplicate labels."""
    left = data.iloc[:, :position].copy()
    right = data.iloc[:, position + 1:].copy()
    replacement = series.rename(data.columns[position]).to_frame()
    return pd.concat([left, replacement, right], axis=1)


def _new_column_name(base: str, existing: Sequence[Any]) -> str:
    used = {str(label) for label in existing}
    if base not in used:
        return base
    suffix = 2
    while f"{base} [{suffix}]" in used:
        suffix += 1
    return f"{base} [{suffix}]"


def _ordered_categories(series: pd.Series) -> list[Any]:
    categories: list[Any] = []
    tokens: set[tuple[Any, ...]] = set()
    for value in series.array:
        if _is_missing_scalar(value):
            continue
        token = _category_token(value)
        if token not in tokens:
            tokens.add(token)
            categories.append(value)
    return categories


def _one_hot_frame(
    series: pd.Series,
    categories: Sequence[Any],
    names: Sequence[str],
) -> pd.DataFrame:
    columns: dict[str, pd.Series] = {}
    tokens = [_category_token(category) for category in categories]
    value_tokens = [
        None if _is_missing_scalar(value) else _category_token(value)
        for value in series.array
    ]
    for token, name in zip(tokens, names):
        columns[name] = pd.Series(
            np.fromiter((value_token == token for value_token in value_tokens), dtype=np.int8),
            index=series.index,
        )
    return pd.DataFrame(columns, index=series.index)


def _check_numeric(series: pd.Series) -> None:
    if (
        not is_numeric_dtype(series.dtype)
        or is_bool_dtype(series.dtype)
        or pd.api.types.is_complex_dtype(series.dtype)
    ):
        raise ValueError(f"operation requires a numerical column, got dtype {series.dtype}")


def _parse_datetime_series(series: pd.Series, date_format: str) -> pd.Series:
    """Parse strings strictly with a caller- or profiler-selected format."""
    if not isinstance(date_format, str) or not date_format:
        raise ValueError("datetime_extraction on string values requires a non-empty date_format")
    non_missing = series.notna()
    if not series[non_missing].map(lambda value: isinstance(value, str)).all():
        raise ValueError("string datetime parsing requires every non-missing value to be a string")
    try:
        parsed = pd.to_datetime(series, format=date_format, errors="coerce", exact=True)
    except (TypeError, ValueError) as error:
        raise ValueError(f"could not parse datetime values with format {date_format!r}: {error}") from error
    failed = non_missing & parsed.isna()
    failure_count = int(failed.sum())
    if failure_count:
        examples = series[failed].astype(str).head(3).tolist()
        raise ValueError(
            f"{failure_count} non-missing datetime value(s) could not be parsed with "
            f"format {date_format!r}; examples: {examples}"
        )
    return parsed


def _resolve_datetime_parameters(
    series: pd.Series,
    column_position: int,
    policy: TabularPolicyResult,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    """Use clear profiler evidence or require an explicit format resolution."""
    resolved = dict(parameters)
    if is_datetime64_any_dtype(series.dtype):
        return resolved
    if not series.dropna().map(lambda value: isinstance(value, str)).all():
        raise ValueError(
            f"datetime_extraction requires a datetime column or string date values, got dtype {series.dtype}"
        )

    explicit_format = resolved.get("date_format")
    inference_metadata = None
    for recommendation in policy.column_recommendations:
        if recommendation.column_position != column_position or not recommendation.metadata:
            continue
        candidate = recommendation.metadata.get("datetime_inference")
        if candidate is not None:
            inference_metadata = candidate
            break

    if inference_metadata and inference_metadata.get("ambiguous") and not explicit_format:
        formats = ", ".join(inference_metadata.get("candidate_formats", []))
        raise ValueError(
            "datetime format is ambiguous; explicitly resolve it by supplying "
            f"parameters['date_format'] (candidate formats: {formats})"
        )
    if explicit_format is None and inference_metadata:
        explicit_format = inference_metadata.get("inferred_format")
    if not explicit_format:
        raise ValueError(
            "datetime_extraction on a string column requires a clear profiler-inferred "
            "format or an explicit parameters['date_format']"
        )
    resolved["date_format"] = explicit_format
    resolved["date_format_source"] = "explicit" if parameters.get("date_format") else "profiler_inference"
    if inference_metadata and inference_metadata.get("parse_success_ratio") is not None:
        resolved["inference_parse_success_ratio"] = inference_metadata["parse_success_ratio"]
    return resolved


def _fit_and_apply(
    data: pd.DataFrame,
    position: int,
    operation: str,
    parameters: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any], list[str], bool]:
    """Apply one operation to a private working frame and return fitted values."""
    series = data.iloc[:, position]
    fitted: dict[str, Any] = {}
    generated: list[str] = []

    if operation in {"median_imputation", "mean_imputation"}:
        _check_numeric(series)
        values = pd.to_numeric(series, errors="coerce")
        fill_value = values.median() if operation == "median_imputation" else values.mean()
        if pd.isna(fill_value) or not np.isfinite(float(fill_value)):
            raise ValueError("cannot fit imputation on a column with no finite numerical values")
        fitted["fill_value"] = fill_value
        try:
            transformed = series.fillna(fill_value)
        except (TypeError, ValueError):
            transformed = series.astype(float).fillna(float(fill_value))
        return _replace_series(data, position, transformed), fitted, generated, True

    if operation == "mode_imputation":
        if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
            raise ValueError("mode_imputation is intended for categorical or boolean columns")
        if is_datetime64_any_dtype(series.dtype):
            raise ValueError("mode_imputation is intended for categorical or boolean columns")
        counts: Counter[tuple[Any, ...]] = Counter()
        values_by_token: dict[tuple[Any, ...], Any] = {}
        for value in series.array:
            if _is_missing_scalar(value):
                continue
            token = _category_token(value)
            counts[token] += 1
            values_by_token.setdefault(token, value)
        if not counts:
            raise ValueError("cannot fit mode imputation on an all-null column")
        token, _ = counts.most_common(1)[0]
        fill_value = values_by_token[token]
        fitted["fill_value"] = fill_value
        try:
            transformed = series.fillna(fill_value)
        except (TypeError, ValueError):
            transformed = series.astype(object).fillna(fill_value)
        return _replace_series(data, position, transformed), fitted, generated, True

    if operation == "constant_imputation":
        if "value" not in parameters:
            raise ValueError("constant_imputation requires parameters['value']")
        fill_value = parameters["value"]
        fitted["fill_value"] = fill_value
        try:
            transformed = series.fillna(fill_value)
        except (TypeError, ValueError):
            transformed = series.astype(object).fillna(fill_value)
        return _replace_series(data, position, transformed), fitted, generated, True

    if operation == "drop_column":
        fitted["dropped"] = True
        transformed = pd.concat([data.iloc[:, :position], data.iloc[:, position + 1:]], axis=1)
        return transformed, fitted, generated, False

    if operation == "iqr_clipping":
        _check_numeric(series)
        numeric = pd.to_numeric(series, errors="coerce")
        as_float = numeric.to_numpy(dtype=float, na_value=np.nan)
        finite = as_float[np.isfinite(as_float)]
        if finite.size == 0:
            raise ValueError("cannot fit IQR bounds without finite numerical values")
        q1, q3 = np.quantile(finite, [0.25, 0.75]).tolist()
        iqr = q3 - q1
        lower, upper = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
        if not np.isfinite(lower) or not np.isfinite(upper):
            raise ValueError("computed IQR bounds are not finite")
        fitted.update({"lower_bound": lower, "upper_bound": upper})
        transformed = numeric.clip(lower=lower, upper=upper)
        return _replace_series(data, position, transformed), fitted, generated, True

    if operation == "one_hot_encoding":
        is_categorical = (
            is_bool_dtype(series.dtype)
            or isinstance(series.dtype, pd.CategoricalDtype)
            or is_string_dtype(series.dtype)
            or series.dtype == object
        )
        if not is_categorical:
            raise ValueError("one_hot_encoding requires a categorical or boolean column")
        max_categories = parameters.get("max_categories", 20)
        if isinstance(max_categories, bool) or not isinstance(max_categories, int) or max_categories < 1:
            raise ValueError("max_categories must be a positive integer")
        categories = _ordered_categories(series)
        if not categories:
            raise ValueError("cannot one-hot encode a column with no non-null categories")
        if len(categories) > max_categories:
            raise ValueError(
                f"column has {len(categories)} categories, exceeding max_categories={max_categories}"
            )
        base = str(data.columns[position])
        remaining_names = [label for index, label in enumerate(data.columns) if index != position]
        names: list[str] = []
        for category in categories:
            names.append(_new_column_name(f"{base}__{category}", [*remaining_names, *names]))
        dummies = _one_hot_frame(series, categories, names)
        transformed = pd.concat(
            [data.iloc[:, :position], dummies, data.iloc[:, position + 1:]], axis=1
        )
        fitted.update({"categories": categories, "output_columns": names})
        generated.extend(names)
        return transformed, fitted, generated, False

    if operation in {"standard_scaling", "min_max_scaling"}:
        _check_numeric(series)
        numeric = pd.to_numeric(series, errors="coerce")
        array = numeric.to_numpy(dtype=float, na_value=np.nan).copy()
        finite_mask = np.isfinite(array)
        finite = array[finite_mask]
        if finite.size == 0:
            raise ValueError("cannot fit scaling parameters without finite numerical values")
        if operation == "standard_scaling":
            center = float(np.mean(finite))
            scale = float(np.std(finite, ddof=0))
            if scale == 0 or not np.isfinite(scale):
                scale = 1.0
            fitted.update({"mean": center, "scale": scale})
            array[finite_mask] = (finite - center) / scale
        else:
            minimum, maximum = float(np.min(finite)), float(np.max(finite))
            scale = maximum - minimum
            if scale == 0 or not np.isfinite(scale):
                scale = 1.0
            fitted.update({"minimum": minimum, "maximum": maximum, "scale": scale})
            array[finite_mask] = (finite - minimum) / scale
        transformed = pd.Series(array, index=series.index, name=series.name)
        return _replace_series(data, position, transformed), fitted, generated, True

    if operation == "datetime_extraction":
        if is_datetime64_any_dtype(series.dtype):
            datetime_series = series
        else:
            date_format = parameters.get("date_format")
            datetime_series = _parse_datetime_series(series, date_format)
            fitted["date_format"] = date_format
            fitted["date_format_source"] = parameters.get("date_format_source", "explicit")
            if "inference_parse_success_ratio" in parameters:
                fitted["inference_parse_success_ratio"] = parameters["inference_parse_success_ratio"]
        requested = parameters.get("components", ["year", "month", "day", "weekday"])
        if not isinstance(requested, (list, tuple)) or not requested:
            raise ValueError("components must be a non-empty list of year, month, day, weekday")
        components = list(dict.fromkeys(requested))
        unsupported = sorted(set(components) - _DATETIME_COMPONENTS)
        if unsupported:
            raise ValueError(f"unsupported datetime component(s): {', '.join(unsupported)}")
        base = str(data.columns[position])
        existing = list(data.columns)
        extracted: dict[str, pd.Series] = {}
        for component in components:
            output_name = _new_column_name(f"{base}__{component}", [*existing, *generated])
            values = {
                "year": datetime_series.dt.year,
                "month": datetime_series.dt.month,
                "day": datetime_series.dt.day,
                "weekday": datetime_series.dt.day_of_week,
            }[component]
            extracted[output_name] = values
            generated.append(output_name)
        additions = pd.DataFrame(extracted, index=series.index)
        transformed = pd.concat(
            [data.iloc[:, :position], datetime_series.rename(data.columns[position]).to_frame(),
             additions, data.iloc[:, position + 1:]], axis=1
        )
        fitted.update({"components": components, "output_columns": generated.copy()})
        return transformed, fitted, generated, True

    raise ValueError(f"Unsupported operation: {operation}")


def preprocess_tabular_dataset(
    data: pd.DataFrame,
    policy: TabularPolicyResult,
    approved_operations: Sequence[ApprovedOperation],
    *,
    allow_target_operations: bool = False,
) -> TabularPreprocessingResult:
    """Execute only approved operations and return a new processed DataFrame.

    Operation names are ``median_imputation``, ``mean_imputation``,
    ``mode_imputation``, ``constant_imputation`` (parameter ``value``),
    ``drop_column``, ``iqr_clipping``, ``one_hot_encoding`` (optional
    ``max_categories``, default 20), ``standard_scaling``, ``min_max_scaling``,
    and ``datetime_extraction`` (optional ``components`` list and, for string
    date columns, an explicit ``date_format``). Clear profiler-inferred formats
    are used when policy metadata is supplied. Ambiguous formats require the
    caller to supply ``date_format`` explicitly. Column
    positions always refer to the original input frame; use ``column_name``
    as an additional check when helpful. Target transformations are denied
    unless ``allow_target_operations=True``.

    Failed operations are rejected independently; other approved operations
    continue on the private working copy. Results are suitable for review
    before use. Fitted parameters can be replayed with
    :func:`apply_fitted_transformations`.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if not isinstance(policy, TabularPolicyResult):
        raise TypeError("policy must be a TabularPolicyResult")

    working = data.copy(deep=True)
    original_names = [str(name) for name in data.columns]
    origins: list[Optional[int]] = list(range(data.shape[1]))
    executed: list[TransformationRecord] = []
    skipped: list[SkippedTransformation] = []
    errors: list[str] = []
    warnings: list[str] = []
    target_positions = {target.position for target in policy.target_columns}

    for request_index, request in enumerate(approved_operations):
        if not isinstance(request, ApprovedOperation):
            message = f"Operation #{request_index + 1} must be an ApprovedOperation instance."
            errors.append(message)
            skipped.append(SkippedTransformation(str(request), None, None, message))
            continue
        operation = request.operation
        requested_position = request.column_position
        name = (
            request.column_name
            if request.column_name is not None
            else (
                original_names[requested_position]
                if isinstance(requested_position, int)
                and 0 <= requested_position < len(original_names)
                else None
            )
        )

        if not request.approved:
            reason = "Operation was not explicitly approved."
            skipped.append(SkippedTransformation(operation, name, requested_position, reason))
            warnings.append(f"Skipped {operation}: {reason}")
            continue
        if operation not in SUPPORTED_OPERATIONS:
            reason = f"Unsupported operation {operation!r}. Supported operations: {', '.join(sorted(SUPPORTED_OPERATIONS))}."
            skipped.append(SkippedTransformation(operation, name, requested_position, reason))
            errors.append(reason)
            continue
        if isinstance(requested_position, bool) or not isinstance(requested_position, int):
            reason = "A valid original column_position is required for this operation."
            skipped.append(SkippedTransformation(operation, name, requested_position, reason))
            errors.append(f"{operation}: {reason}")
            continue
        if requested_position < 0 or requested_position >= len(original_names):
            reason = f"Original column position {requested_position} is outside the input DataFrame."
            skipped.append(SkippedTransformation(operation, name, requested_position, reason))
            errors.append(f"{operation}: {reason}")
            continue
        if request.column_name is not None and str(request.column_name) != original_names[requested_position]:
            reason = (
                f"Column name {request.column_name!r} does not match original position "
                f"{requested_position} ({original_names[requested_position]!r})."
            )
            skipped.append(SkippedTransformation(operation, name, requested_position, reason))
            errors.append(f"{operation}: {reason}")
            continue
        if requested_position in target_positions and not allow_target_operations:
            reason = "Target columns are protected; pass allow_target_operations=True to explicitly permit this operation."
            skipped.append(SkippedTransformation(operation, name, requested_position, reason))
            warnings.append(f"Skipped {operation} on target {name!r}: {reason}")
            continue
        if requested_position not in origins:
            reason = "This original column was already removed by an earlier approved operation."
            skipped.append(SkippedTransformation(operation, name, requested_position, reason))
            errors.append(f"{operation}: {reason}")
            continue

        current_position = origins.index(requested_position)
        before = _column_statistics(working.iloc[:, current_position])
        try:
            candidate, fitted, generated, retains_source = _fit_and_apply(
                working,
                current_position,
                operation,
                (
                    _resolve_datetime_parameters(
                        working.iloc[:, current_position], requested_position,
                        policy, dict(request.parameters or {}),
                    )
                    if operation == "datetime_extraction"
                    else dict(request.parameters or {})
                ),
            )
            if operation == "drop_column":
                after = {"exists": False}
                origins.pop(current_position)
            elif operation == "one_hot_encoding":
                after = {"exists": False, "generated_columns": generated}
                origins = origins[:current_position] + [None] * len(generated) + origins[current_position + 1:]
            elif operation == "datetime_extraction":
                after = {
                    **_column_statistics(candidate.iloc[:, current_position]),
                    "generated_columns": generated,
                }
                origins = origins[:current_position + 1] + [None] * len(generated) + origins[current_position + 1:]
            else:
                after = _column_statistics(candidate.iloc[:, current_position])
                if not retains_source:
                    raise RuntimeError("Internal operation mapping error")

            working = candidate
            executed.append(TransformationRecord(
                operation=operation,
                column_name=original_names[requested_position],
                column_position=requested_position,
                fitted_parameters=fitted,
                before_statistics=before,
                after_statistics=after,
            ))
        except Exception as error:
            reason = str(error)
            skipped.append(SkippedTransformation(operation, name, requested_position, reason))
            errors.append(f"{operation} on column {name!r} at position {requested_position}: {reason}")

    if not approved_operations:
        status = "no_op"
    elif errors and executed:
        status = "partial"
    elif errors:
        status = "error"
    elif skipped:
        status = "partial"
    else:
        status = "success"

    return TabularPreprocessingResult(
        data=working,
        status=status,
        executed_transformations=executed,
        skipped_transformations=skipped,
        errors=errors,
        warnings=warnings,
        transformation_metadata=list(executed),
    )


def _apply_fitted_one(
    data: pd.DataFrame,
    position: int,
    record: TransformationRecord,
    origins: list[Optional[int]],
) -> tuple[pd.DataFrame, list[Optional[int]]]:
    """Replay a record using saved fit parameters; returns updated provenance."""
    operation = record.operation
    series = data.iloc[:, position]
    params = record.fitted_parameters
    if operation in {"median_imputation", "mean_imputation", "mode_imputation", "constant_imputation"}:
        fill = params["fill_value"]
        try:
            transformed = series.fillna(fill)
        except (TypeError, ValueError):
            transformed = series.astype(object).fillna(fill)
        return _replace_series(data, position, transformed), origins
    if operation == "drop_column":
        transformed = pd.concat([data.iloc[:, :position], data.iloc[:, position + 1:]], axis=1)
        origins.pop(position)
        return transformed, origins
    if operation == "iqr_clipping":
        transformed = pd.to_numeric(series, errors="coerce").clip(
            lower=params["lower_bound"], upper=params["upper_bound"]
        )
        return _replace_series(data, position, transformed), origins
    if operation in {"standard_scaling", "min_max_scaling"}:
        numeric = pd.to_numeric(series, errors="coerce")
        values = numeric.to_numpy(dtype=float, na_value=np.nan).copy()
        finite = np.isfinite(values)
        if operation == "standard_scaling":
            values[finite] = (values[finite] - params["mean"]) / params["scale"]
        else:
            values[finite] = (values[finite] - params["minimum"]) / params["scale"]
        transformed = pd.Series(values, index=series.index, name=series.name)
        return _replace_series(data, position, transformed), origins
    if operation == "one_hot_encoding":
        categories = params["categories"]
        names = params["output_columns"]
        dummies = _one_hot_frame(series, categories, names)
        transformed = pd.concat(
            [data.iloc[:, :position], dummies, data.iloc[:, position + 1:]], axis=1
        )
        origins = origins[:position] + [None] * len(names) + origins[position + 1:]
        return transformed, origins
    if operation == "datetime_extraction":
        components = params["components"]
        names = params["output_columns"]
        if is_datetime64_any_dtype(series.dtype):
            datetime_series = series
        else:
            datetime_series = _parse_datetime_series(series, params.get("date_format"))
        extracted: dict[str, pd.Series] = {}
        for component, name in zip(components, names):
            extracted[name] = {
                "year": datetime_series.dt.year,
                "month": datetime_series.dt.month,
                "day": datetime_series.dt.day,
                "weekday": datetime_series.dt.day_of_week,
            }[component]
        additions = pd.DataFrame(extracted, index=series.index)
        transformed = pd.concat(
            [data.iloc[:, :position], datetime_series.rename(data.columns[position]).to_frame(),
             additions, data.iloc[:, position + 1:]], axis=1
        )
        origins = origins[:position + 1] + [None] * len(names) + origins[position + 1:]
        return transformed, origins
    raise ValueError(f"Cannot replay unsupported operation {operation!r}.")


def apply_fitted_transformations(
    data: pd.DataFrame,
    transformations: Sequence[TransformationRecord],
) -> pd.DataFrame:
    """Apply training-fitted transformation records to validation/test data.

    The input must have the same original column ordering and labels as the
    training data for each referenced position. Values used to fit imputation,
    clipping, scaling, and one-hot encoding are reused; they are never refit.
    Unknown one-hot categories produce all-zero indicator columns.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    working = data.copy(deep=True)
    origins: list[Optional[int]] = list(range(data.shape[1]))
    original_names = [str(name) for name in data.columns]

    for record in transformations:
        original_position = record.column_position
        if original_position < 0 or original_position >= len(original_names):
            raise ValueError(f"Fitted position {original_position} is outside the input DataFrame.")
        if original_names[original_position] != record.column_name:
            raise ValueError(
                f"Fitted column {record.column_name!r} at position {original_position} "
                f"does not match input column {original_names[original_position]!r}."
            )
        if original_position not in origins:
            raise ValueError(f"Fitted operation refers to a column already removed at position {original_position}.")
        current_position = origins.index(original_position)
        working, origins = _apply_fitted_one(working, current_position, record, origins)
    return working
