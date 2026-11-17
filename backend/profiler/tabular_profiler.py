"""Reusable, UI-independent profiling for Pandas tabular datasets."""

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Any, Optional

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_string_dtype,
)


@dataclass(frozen=True)
class ColumnRef:
    """Column identity that remains unambiguous when labels are duplicated."""

    name: str
    position: int


@dataclass
class DatasetOverview:
    rows: int
    columns: int
    memory_usage_bytes: int
    memory_usage_mb: float
    numerical_columns: int
    categorical_columns: int
    datetime_columns: int
    boolean_columns: int
    other_columns: int
    duplicate_rows: int


@dataclass
class ColumnClassification:
    column: ColumnRef
    kind: str


@dataclass
class MissingValueStats:
    column: ColumnRef
    missing_count: int
    missing_percentage: float
    non_missing_count: int


@dataclass
class MissingValueReport:
    columns: list[MissingValueStats] = field(default_factory=list)
    total_missing_cells: int = 0
    overall_missing_percentage: float = 0.0


@dataclass
class NumericalColumnStats:
    column: ColumnRef
    mean: Optional[float]
    median: Optional[float]
    standard_deviation: Optional[float]
    minimum: Optional[float]
    maximum: Optional[float]
    percentile_25: Optional[float]
    percentile_50: Optional[float]
    percentile_75: Optional[float]
    unique_values: int
    outlier_count: int


@dataclass
class ValueFrequency:
    value: Any
    frequency: int


@dataclass
class CategoricalColumnStats:
    column: ColumnRef
    unique_values: int
    most_frequent_value: Any
    most_frequent_count: int
    top_5: list[ValueFrequency]
    cardinality_percentage: float


@dataclass
class DataQualityFlags:
    completely_empty_columns: list[ColumnRef] = field(default_factory=list)
    constant_columns: list[ColumnRef] = field(default_factory=list)
    near_constant_columns: list[ColumnRef] = field(default_factory=list)
    high_cardinality_categorical_columns: list[ColumnRef] = field(default_factory=list)
    columns_with_missing_values: list[ColumnRef] = field(default_factory=list)
    columns_with_potential_outliers: list[ColumnRef] = field(default_factory=list)
    near_constant_threshold: float = 0.95
    high_cardinality_threshold: float = 0.5
    high_cardinality_min_unique: int = 50


@dataclass
class TargetAnalysis:
    column: ColumnRef
    is_classification_target: bool
    class_distribution: list[ValueFrequency]
    missing_count: int
    class_imbalance_ratio: Optional[float] = None
    majority_class_percentage: Optional[float] = None
    error: Optional[str] = None


@dataclass
class TabularProfile:
    overview: DatasetOverview
    column_classifications: list[ColumnClassification]
    missing_values: MissingValueReport
    numerical_statistics: list[NumericalColumnStats]
    categorical_statistics: list[CategoricalColumnStats]
    data_quality: DataQualityFlags
    target_analysis: Optional[TargetAnalysis] = None


def _column_kind(series: pd.Series) -> str:
    """Classify a series without treating booleans as numeric."""
    dtype = series.dtype
    if is_bool_dtype(dtype):
        return "boolean"
    if is_datetime64_any_dtype(dtype):
        return "datetime"
    if is_numeric_dtype(dtype) and not is_bool_dtype(dtype):
        # Complex values have no meaningful min/max or IQR ordering.
        if not pd.api.types.is_complex_dtype(dtype):
            return "numerical"
        return "other"
    if isinstance(dtype, pd.CategoricalDtype) or is_string_dtype(dtype) or dtype == object:
        return "categorical"
    return "other"


def _is_missing_scalar(value: Any) -> bool:
    try:
        missing = pd.isna(value)
        return bool(missing) if np.ndim(missing) == 0 else False
    except (TypeError, ValueError):
        return False


def _value_token(value: Any) -> tuple[Any, ...]:
    """Make a counter key that also supports list/dict values in object columns."""
    type_tag = (type(value).__module__, type(value).__qualname__)
    try:
        hash(value)
    except (TypeError, ValueError):
        return (*type_tag, repr(value))
    return (*type_tag, value)


def _value_counts(series: pd.Series) -> tuple[int, list[ValueFrequency]]:
    counts: Counter[tuple[Any, ...]] = Counter()
    values: dict[tuple[Any, ...], Any] = {}
    for value in series.array:
        if _is_missing_scalar(value):
            continue
        token = _value_token(value)
        counts[token] += 1
        values.setdefault(token, value)

    # Counter preserves first-seen order for ties, making reports repeatable.
    ordered = counts.most_common()
    return len(counts), [ValueFrequency(values[token], count) for token, count in ordered]


def _finite_numeric_values(series: pd.Series) -> np.ndarray:
    """Return finite numeric values as floats, ignoring nulls and infinities."""
    numeric = pd.to_numeric(series, errors="coerce")
    try:
        values = numeric.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError, OverflowError):
        values = np.asarray(numeric, dtype=float)
    return values[np.isfinite(values)]


def _numeric_stats(column: ColumnRef, series: pd.Series) -> NumericalColumnStats:
    values = _finite_numeric_values(series)
    if values.size == 0:
        return NumericalColumnStats(column, None, None, None, None, None, None, None, None, 0, 0)

    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75]).tolist()
    iqr = q3 - q1
    outlier_count = int(np.count_nonzero((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)))
    std = float(np.std(values, ddof=1)) if values.size > 1 else None

    def finite_or_none(value: float) -> Optional[float]:
        result = float(value)
        return result if math.isfinite(result) else None

    return NumericalColumnStats(
        column=column,
        mean=finite_or_none(np.mean(values)),
        median=finite_or_none(median),
        standard_deviation=finite_or_none(std) if std is not None else None,
        minimum=finite_or_none(np.min(values)),
        maximum=finite_or_none(np.max(values)),
        percentile_25=finite_or_none(q1),
        percentile_50=finite_or_none(median),
        percentile_75=finite_or_none(q3),
        unique_values=int(np.unique(values).size),
        outlier_count=outlier_count,
    )


def _duplicate_row_count(data: pd.DataFrame) -> int:
    """Count duplicate rows, with a fallback for unhashable object cells."""
    try:
        return int(data.duplicated().sum())
    except (TypeError, ValueError):
        seen: set[tuple[tuple[Any, ...], ...]] = set()
        duplicates = 0
        for row in data.itertuples(index=False, name=None):
            key = tuple(
                ("<missing>",) if _is_missing_scalar(value) else _value_token(value)
                for value in row
            )
            if key in seen:
                duplicates += 1
            else:
                seen.add(key)
        return duplicates


def profile_tabular_dataset(
    data: pd.DataFrame,
    target_column: Any = None,
    *,
    near_constant_threshold: float = 0.95,
    high_cardinality_threshold: float = 0.5,
    high_cardinality_min_unique: int = 50,
) -> TabularProfile:
    """Profile a DataFrame without modifying it.

    A near-constant column has a single value present in at least the given
    fraction of its non-missing rows. A categorical column is flagged as high
    cardinality when its unique-value count is at least ``high_cardinality_min_unique``
    and its unique count divided by total dataset rows exceeds the configured
    threshold. Missing values are excluded from uniqueness and frequency counts.

    Duplicate labels are reported using their positional identity in
    ``ColumnRef``. Thresholds are proportions in the inclusive range [0, 1].
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    for label, threshold in (
        ("near_constant_threshold", near_constant_threshold),
        ("high_cardinality_threshold", high_cardinality_threshold),
    ):
        if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
            raise ValueError(f"{label} must be between 0 and 1")
    if isinstance(high_cardinality_min_unique, bool) or high_cardinality_min_unique < 1:
        raise ValueError("high_cardinality_min_unique must be at least 1")

    rows, column_count = data.shape
    refs = [ColumnRef(str(label), position) for position, label in enumerate(data.columns)]
    classifications: list[ColumnClassification] = []
    missing_stats: list[MissingValueStats] = []
    numerical_stats: list[NumericalColumnStats] = []
    categorical_stats: list[CategoricalColumnStats] = []
    quality = DataQualityFlags(
        near_constant_threshold=float(near_constant_threshold),
        high_cardinality_threshold=float(high_cardinality_threshold),
        high_cardinality_min_unique=high_cardinality_min_unique,
    )

    kind_counts = Counter()
    total_missing = 0
    outlier_positions: set[int] = set()
    for ref in refs:
        series = data.iloc[:, ref.position]
        kind = _column_kind(series)
        classifications.append(ColumnClassification(ref, kind))
        kind_counts[kind] += 1

        missing_count = int(series.isna().sum())
        non_missing = rows - missing_count
        total_missing += missing_count
        missing_stats.append(MissingValueStats(
            ref, missing_count,
            (missing_count / rows * 100) if rows else 0.0,
            non_missing,
        ))
        if missing_count:
            quality.columns_with_missing_values.append(ref)
        if non_missing == 0:
            quality.completely_empty_columns.append(ref)

        unique_count, frequencies = _value_counts(series)
        if unique_count == 1:
            quality.constant_columns.append(ref)
        if frequencies and frequencies[0].frequency / non_missing >= near_constant_threshold:
            # A constant column is already called out separately.
            if unique_count > 1:
                quality.near_constant_columns.append(ref)

        if kind == "numerical":
            stats = _numeric_stats(ref, series)
            numerical_stats.append(stats)
            if stats.outlier_count:
                outlier_positions.add(ref.position)
        elif kind == "categorical":
            cardinality = (unique_count / rows * 100) if rows else 0.0
            categorical_stats.append(CategoricalColumnStats(
                column=ref,
                unique_values=unique_count,
                most_frequent_value=frequencies[0].value if frequencies else None,
                most_frequent_count=frequencies[0].frequency if frequencies else 0,
                top_5=frequencies[:5],
                cardinality_percentage=cardinality,
            ))
            if (
                unique_count >= high_cardinality_min_unique
                and rows > 0
                and unique_count / rows > high_cardinality_threshold
            ):
                quality.high_cardinality_categorical_columns.append(ref)

    quality.columns_with_potential_outliers = [
        refs[position] for position in sorted(outlier_positions)
    ]
    total_cells = rows * column_count
    memory_bytes = int(data.memory_usage(index=True, deep=True).sum())
    overview = DatasetOverview(
        rows=rows,
        columns=column_count,
        memory_usage_bytes=memory_bytes,
        memory_usage_mb=memory_bytes / (1024 ** 2),
        numerical_columns=kind_counts["numerical"],
        categorical_columns=kind_counts["categorical"],
        datetime_columns=kind_counts["datetime"],
        boolean_columns=kind_counts["boolean"],
        other_columns=kind_counts["other"],
        duplicate_rows=_duplicate_row_count(data),
    )
    missing_report = MissingValueReport(
        columns=missing_stats,
        total_missing_cells=total_missing,
        overall_missing_percentage=(total_missing / total_cells * 100) if total_cells else 0.0,
    )
    target_result = _profile_target(data, refs, classifications, target_column) if target_column is not None else None

    return TabularProfile(
        overview=overview,
        column_classifications=classifications,
        missing_values=missing_report,
        numerical_statistics=numerical_stats,
        categorical_statistics=categorical_stats,
        data_quality=quality,
        target_analysis=target_result,
    )


def _profile_target(
    data: pd.DataFrame,
    refs: list[ColumnRef],
    classifications: list[ColumnClassification],
    target_column: Any,
) -> TargetAnalysis:
    """Create target distribution details, flagging ambiguous labels safely."""
    matches = [ref for ref in refs if ref.name == str(target_column)]
    if len(matches) != 1:
        fallback = ColumnRef(str(target_column), -1)
        message = "Target column was not found." if not matches else "Target column label is duplicated; use a unique column name."
        return TargetAnalysis(fallback, False, [], 0, error=message)

    ref = matches[0]
    series = data.iloc[:, ref.position]
    kind = classifications[ref.position].kind
    missing_count = int(series.isna().sum())
    _, distribution = _value_counts(series)
    classification_target = kind in {"categorical", "boolean"}
    imbalance_ratio = None
    majority_percentage = None
    if classification_target and distribution:
        class_counts = [item.frequency for item in distribution]
        smallest = min(class_counts)
        imbalance_ratio = max(class_counts) / smallest if smallest else None
        majority_percentage = max(class_counts) / sum(class_counts) * 100
    return TargetAnalysis(
        column=ref,
        is_classification_target=classification_target,
        class_distribution=distribution,
        missing_count=missing_count,
        class_imbalance_ratio=imbalance_ratio,
        majority_class_percentage=majority_percentage,
    )
