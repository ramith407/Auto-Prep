"""Reusable, UI-independent profiling for Pandas tabular datasets."""

from collections import Counter
from dataclasses import dataclass, field
import math
import re
from typing import Any, Optional, Sequence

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
    datetime_inference: Optional["DatetimeInference"] = None


@dataclass
class DatetimeInference:
    """Evidence from deterministic parsing attempts on a string column."""

    parse_success_ratio: float
    inferred_format: Optional[str] = None
    candidate_formats: list[str] = field(default_factory=list)
    meets_threshold: bool = False
    ambiguous: bool = False


@dataclass
class IdentifierCandidate:
    """Explainable identifier or row-index signal for one column position."""

    column: ColumnRef
    candidate_type: str
    confidence: float
    strength: str
    uniqueness_ratio: float
    sequential_integer: bool
    evidence: list[str] = field(default_factory=list)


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
    identifier_candidates: list[IdentifierCandidate] = field(default_factory=list)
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


def format_percentage(value: float) -> str:
    """Format a percentage to four significant figures without hiding small values."""
    return f"{value:.4g}%"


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


_DATETIME_FORMATS = (
    "%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y",
    "%m-%d-%Y", "%m/%d/%Y", "%Y-%m-%d %H:%M:%S",
    "%d-%b-%Y", "%b %d, %Y",
)

# These standalone labels commonly describe numeric reference keys rather than
# measured quantities. Longer names such as ``booking_changes`` are not IDs.
# The values must also be integer-like; uniqueness alone is never sufficient.
_NUMERIC_IDENTIFIER_NAME_TOKENS = {
    "account", "agent", "booking", "company", "employee", "property",
    "reservation", "supplier", "transaction", "user", "vendor",
}


def _infer_string_datetime(
    series: pd.Series, minimum_parse_success_ratio: float
) -> Optional[DatetimeInference]:
    """Try known formats without changing the source series."""
    values = series.dropna()
    if values.empty or not values.map(lambda value: isinstance(value, str)).all():
        return None

    attempts: list[tuple[str, pd.Series, float]] = []
    for date_format in _DATETIME_FORMATS:
        parsed = pd.to_datetime(values, format=date_format, errors="coerce", exact=True)
        ratio = float(parsed.notna().sum() / len(values))
        if ratio > 0:
            attempts.append((date_format, parsed, ratio))
    if not attempts:
        return DatetimeInference(0.0)

    best_ratio = max(item[2] for item in attempts)
    best = [item for item in attempts if item[2] == best_ratio]
    meets = best_ratio >= minimum_parse_success_ratio
    interpretations = {
        tuple(parsed.astype("int64").tolist())
        for _, parsed, _ in best
    }
    ambiguous = meets and len(interpretations) > 1
    return DatetimeInference(
        parse_success_ratio=best_ratio,
        inferred_format=best[0][0] if meets and not ambiguous else None,
        candidate_formats=[item[0] for item in best],
        meets_threshold=meets,
        ambiguous=ambiguous,
    )


def _identifier_candidate(
    column: ColumnRef, series: pd.Series, *, explicit_hint: bool = False
) -> Optional[IdentifierCandidate]:
    """Use semantic name/pattern evidence plus value shape, not uniqueness alone."""
    non_missing = series.dropna()
    if non_missing.empty:
        if explicit_hint:
            return IdentifierCandidate(
                column, "identifier", 0.99, "strong", 0.0, False,
                ["Explicit identifier-column hint supplied by caller; no non-missing values were available."],
            )
        return None
    try:
        unique_count = int(non_missing.nunique(dropna=True))
    except (TypeError, ValueError):
        unique_count = len({_value_token(value) for value in non_missing.array})
    uniqueness = unique_count / len(non_missing)
    tokens = re.findall(r"[a-z0-9]+", column.name.casefold())
    id_name = bool(set(tokens) & {"id", "identifier", "uuid", "guid"})
    index_name = "index" in tokens
    sequential = False
    integer_like = False
    if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
        numeric = pd.to_numeric(non_missing, errors="coerce").to_numpy(dtype=float)
        if numeric.size == len(non_missing) and np.isfinite(numeric).all():
            integer_like = bool(np.equal(numeric, np.floor(numeric)).mean() >= 0.95)
        if integer_like and np.equal(numeric, np.floor(numeric)).all():
            sorted_values = np.sort(numeric)
            sequential = bool(
                len(sorted_values) > 0
                and np.array_equal(sorted_values, np.arange(sorted_values[0], sorted_values[0] + len(sorted_values)))
            )

    string_pattern = False
    if non_missing.map(lambda value: isinstance(value, str)).all() and uniqueness >= 0.8:
        string_values = non_missing.astype(str)
        uuid_matches = string_values.str.fullmatch(
            r"(?i)[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}"
        ).mean()
        prefixed_id_matches = string_values.str.fullmatch(
            r"(?i)[a-z]{1,10}[-_][0-9]{3,}"
        ).mean()
        string_pattern = max(float(uuid_matches), float(prefixed_id_matches)) >= 0.8

    if index_name and (sequential or uniqueness >= 0.8):
        evidence = [f"Column name contains the index token; uniqueness ratio is {uniqueness:.1%}."]
        if sequential:
            evidence.append("Non-missing integer values form a consecutive sequence, consistent with a row index.")
        return IdentifierCandidate(
            column, "row_index", 0.98 if sequential else 0.82,
            "strong" if sequential else "possible", uniqueness, sequential, evidence,
        )
    numeric_identifier_name = (
        len(tokens) == 1 and tokens[0] in _NUMERIC_IDENTIFIER_NAME_TOKENS
    )
    numeric_identifier = (
        is_numeric_dtype(series.dtype)
        and not is_bool_dtype(series.dtype)
        and integer_like
        and (id_name or numeric_identifier_name)
    )
    high_uniqueness_named_id = (
        id_name
        and uniqueness >= 0.8
        and (not is_numeric_dtype(series.dtype) or integer_like)
    )
    if explicit_hint or high_uniqueness_named_id or string_pattern or numeric_identifier:
        evidence = (["Explicit identifier-column hint supplied by caller."] if explicit_hint else [])
        evidence.append(f"Uniqueness ratio is {uniqueness:.1%}.")
        if id_name:
            evidence.append(f"Column name contains an identifier token ({', '.join(tokens)}).")
        if numeric_identifier_name and integer_like:
            evidence.append(
                f"Numeric column name contains a domain identifier term ({', '.join(tokens)}), "
                "and non-missing values are integer-like."
            )
        if is_numeric_dtype(series.dtype):
            evidence.append(
                "At least 95% of non-missing numeric values are integer-like."
                if integer_like else "Numeric values are not consistently integer-like."
            )
        if string_pattern:
            evidence.append("Values match a repeated UUID or prefixed-numeric identifier pattern.")
        strong = explicit_hint or uniqueness >= 0.9 or (id_name and numeric_identifier)
        return IdentifierCandidate(
            column, "identifier", 0.99 if explicit_hint else 0.94 if strong else 0.84,
            "strong" if strong else "possible", uniqueness, sequential, evidence,
        )
    return None


def profile_tabular_dataset(
    data: pd.DataFrame,
    target_column: Any = None,
    *,
    near_constant_threshold: float = 0.95,
    high_cardinality_threshold: float = 0.5,
    high_cardinality_min_unique: int = 50,
    minimum_datetime_parse_success_ratio: float = 0.8,
    identifier_column_hints: Optional[Sequence[str | ColumnRef]] = None,
) -> TabularProfile:
    """Profile a DataFrame without modifying it.

    A near-constant column has a single value present in at least the given
    fraction of its non-missing rows. A categorical column is flagged as high
    cardinality when its unique-value count is at least ``high_cardinality_min_unique``
    and its unique count divided by total dataset rows exceeds the configured
    threshold. Missing values are excluded from uniqueness and frequency counts.

    String columns are checked against a fixed set of common date formats.
    ``minimum_datetime_parse_success_ratio`` is measured over non-missing
    string values. If multiple equally successful formats produce different
    dates, the column remains categorical and its inference is marked ambiguous.
    Identifier candidates require semantic name or value-pattern evidence in
    addition to uniqueness; uniqueness alone never marks an identifier.
    ``identifier_column_hints`` lets callers explicitly identify columns by
    unique name or positional ``ColumnRef``. Positional refs are required when
    a hinted label is duplicated; hints are reported as candidate evidence.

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
    if (
        isinstance(minimum_datetime_parse_success_ratio, bool)
        or not isinstance(minimum_datetime_parse_success_ratio, (int, float))
        or not 0 < minimum_datetime_parse_success_ratio <= 1
    ):
        raise ValueError("minimum_datetime_parse_success_ratio must be in (0, 1]")

    refs = [ColumnRef(str(label), position) for position, label in enumerate(data.columns)]
    hinted_positions: set[int] = set()
    hints = identifier_column_hints or ()
    if isinstance(hints, (str, ColumnRef)):
        hints = (hints,)
    for hint in hints:
        if isinstance(hint, ColumnRef):
            if hint.position < 0 or hint.position >= len(refs) or refs[hint.position].name != hint.name:
                raise ValueError(f"Identifier hint {hint!r} does not match a column position in the dataset.")
            hinted_positions.add(hint.position)
        else:
            name = str(hint)
            matches = [ref for ref in refs if ref.name == name]
            if not matches:
                raise ValueError(f"Identifier hint column {name!r} was not found.")
            if len(matches) > 1:
                raise ValueError(
                    f"Identifier hint column {name!r} is duplicated; use ColumnRef with a position."
                )
            hinted_positions.add(matches[0].position)

    rows, column_count = data.shape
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
        inference = None
        if kind == "categorical":
            inference = _infer_string_datetime(series, float(minimum_datetime_parse_success_ratio))
            if inference and inference.meets_threshold and not inference.ambiguous:
                kind = "datetime"
        classifications.append(ColumnClassification(ref, kind, inference))
        kind_counts[kind] += 1
        identifier = _identifier_candidate(
            ref, series, explicit_hint=ref.position in hinted_positions
        )
        if identifier:
            quality.identifier_candidates.append(identifier)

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
