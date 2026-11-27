"""Conventional, train-fitted tabular preprocessing baseline.

This module does not split data. Callers pass training and test features from
their shared split; every fitted transformation learns from training data and
is then reused on test data.
"""

from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
import time
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_string_dtype,
)
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feature_engine.encoding import RareLabelEncoder
from feature_engine.imputation import MeanMedianImputer
from feature_engine.outliers import Winsorizer
from feature_engine.selection import DropConstantFeatures


NumericImputation = Literal["median", "mean"]


@dataclass(frozen=True)
class TraditionalBaselineConfig:
    """Baseline defaults and opt-in Feature-engine operations."""

    numerical_imputation: NumericImputation = "median"
    winsorize_outliers: bool = False
    winsorizer_capping_method: str = "iqr"
    winsorizer_tail: str = "both"
    winsorizer_fold: float = 1.5
    drop_constant_features: bool = False
    group_rare_categories: bool = False
    rare_category_tolerance: float = 0.01
    rare_category_min_categories: int = 10
    rare_category_label: str = "Rare"


@dataclass
class BaselineTransformation:
    operation: str
    columns: list[str]
    description: str


@dataclass
class TraditionalBaselineResult:
    status: str
    processed_train_features: pd.DataFrame
    processed_test_features: pd.DataFrame
    train_target: Optional[pd.Series] = None
    test_target: Optional[pd.Series] = None
    fitted_pipeline: Optional[Pipeline] = None
    transformation_history: list[BaselineTransformation] = field(default_factory=list)
    fit_duration_seconds: Optional[float] = None
    transform_duration_seconds: Optional[float] = None
    total_preprocessing_duration_seconds: Optional[float] = None
    memory_usage_bytes: dict[str, int] = field(default_factory=dict)
    input_dimensions: dict[str, tuple[int, int]] = field(default_factory=dict)
    output_dimensions: dict[str, tuple[int, int]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    library_versions: dict[str, str] = field(default_factory=dict)


def _version(distribution: str) -> str:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "unknown"


def _validate_inputs(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    config: TraditionalBaselineConfig,
) -> tuple[list[str], list[str], list[str]]:
    if not isinstance(train_features, pd.DataFrame) or not isinstance(test_features, pd.DataFrame):
        raise TypeError("train_features and test_features must be pandas DataFrames")
    if train_features.empty or train_features.shape[0] == 0:
        raise ValueError("training features must contain at least one row")
    if train_features.shape[1] == 0:
        raise ValueError("training features must contain at least one column")
    if train_features.columns.has_duplicates or test_features.columns.has_duplicates:
        raise ValueError("duplicate feature column labels are not supported by the traditional baseline")
    if list(train_features.columns) != list(test_features.columns):
        raise ValueError("training and test feature columns must have identical names and order")
    if config.numerical_imputation not in {"median", "mean"}:
        raise ValueError("numerical_imputation must be 'median' or 'mean'")
    if config.winsorize_outliers:
        if config.winsorizer_capping_method not in {"gaussian", "iqr", "mad", "quantiles"}:
            raise ValueError("winsorizer_capping_method must be gaussian, iqr, mad, or quantiles")
        if config.winsorizer_tail not in {"left", "right", "both"}:
            raise ValueError("winsorizer_tail must be left, right, or both")
        if not isinstance(config.winsorizer_fold, (int, float)) or config.winsorizer_fold <= 0:
            raise ValueError("winsorizer_fold must be positive")
    if not 0 <= config.rare_category_tolerance < 1:
        raise ValueError("rare_category_tolerance must be in [0, 1)")
    if isinstance(config.rare_category_min_categories, bool) or config.rare_category_min_categories < 2:
        raise ValueError("rare_category_min_categories must be at least 2")

    numeric: list[str] = []
    categorical: list[str] = []
    warnings: list[str] = []
    for position, name in enumerate(train_features.columns):
        series = train_features.iloc[:, position]
        if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype) and not pd.api.types.is_complex_dtype(series.dtype):
            numeric.append(name)
        elif is_bool_dtype(series.dtype) or isinstance(series.dtype, pd.CategoricalDtype) or is_string_dtype(series.dtype) or series.dtype == object:
            non_missing = series.dropna()
            if not non_missing.empty and non_missing.map(type).nunique() > 1:
                raise ValueError(f"mixed-type categorical values are not supported in column {name!r}")
            categorical.append(name)
        elif is_datetime64_any_dtype(series.dtype):
            warnings.append(f"Datetime feature {name!r} is omitted; this baseline does not perform date-part extraction.")
        else:
            warnings.append(f"Unsupported feature {name!r} (dtype {series.dtype}) is omitted.")

    # Drop columns that have no observed training values so library imputers
    # never need to guess a fill value; the same training decision is applied
    # to test features, even if values appear there.
    all_null_numeric = [name for name in numeric if train_features[name].notna().sum() == 0]
    all_null_categorical = [name for name in categorical if train_features[name].notna().sum() == 0]
    all_null = all_null_numeric + all_null_categorical
    if all_null:
        warnings.append("All-null training feature(s) omitted: " + ", ".join(repr(name) for name in all_null))
    numeric = [name for name in numeric if name not in all_null]
    categorical = [name for name in categorical if name not in all_null]
    if not numeric and not categorical:
        raise ValueError("no supported non-empty numerical or categorical training features remain")
    return numeric, categorical, warnings


def _build_pipeline(
    numeric: list[str],
    categorical: list[str],
    config: TraditionalBaselineConfig,
) -> tuple[Pipeline, list[BaselineTransformation]]:
    transformers = []
    history: list[BaselineTransformation] = []
    if numeric:
        numeric_steps: list[tuple[str, Any]] = [
            ("imputer", MeanMedianImputer(
                imputation_method=config.numerical_imputation,
                variables=numeric,
            )),
        ]
        history.append(BaselineTransformation(
            f"numerical_{config.numerical_imputation}_imputation",
            list(numeric),
            f"Feature-engine MeanMedianImputer fitted on training data using {config.numerical_imputation}.",
        ))
        if config.winsorize_outliers:
            numeric_steps.append(("winsorizer", Winsorizer(
                capping_method=config.winsorizer_capping_method,
                tail=config.winsorizer_tail,
                fold=config.winsorizer_fold,
                variables=numeric,
                missing_values="raise",
            )))
            history.append(BaselineTransformation(
                "winsorization", list(numeric),
                "Feature-engine Winsorizer caps training-fitted outlier limits.",
            ))
        numeric_steps.append(("scaler", StandardScaler()))
        history.append(BaselineTransformation(
            "standard_scaling", list(numeric), "Scikit-learn StandardScaler fitted on training data."
        ))
        transformers.append(("numeric", Pipeline(numeric_steps), numeric))

    if categorical:
        categorical_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(
                strategy="most_frequent",
                keep_empty_features=True,
            )),
        ]
        history.append(BaselineTransformation(
            "categorical_most_frequent_imputation", list(categorical),
            "Scikit-learn SimpleImputer(strategy='most_frequent') fits modes on training data; ties are resolved deterministically by scikit-learn.",
        ))
        if config.group_rare_categories:
            categorical_steps.append(("rare_labels", RareLabelEncoder(
                tol=config.rare_category_tolerance,
                n_categories=config.rare_category_min_categories,
                replace_with=config.rare_category_label,
                variables=categorical,
            )))
            history.append(BaselineTransformation(
                "rare_category_grouping", list(categorical),
                "Feature-engine RareLabelEncoder groups training-defined infrequent labels.",
            ))
        categorical_steps.append(("one_hot_encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )))
        history.append(BaselineTransformation(
            "one_hot_encoding", list(categorical),
            "Scikit-learn OneHotEncoder uses handle_unknown='ignore'.",
        ))
        transformers.append(("categorical", Pipeline(categorical_steps), categorical))

    column_transformer = ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )
    # ColumnTransformer receives DataFrames from Feature-engine and returns a
    # DataFrame with stable, namespaced feature names for impact reporting.
    column_transformer.set_output(transform="pandas")
    steps: list[tuple[str, Any]] = [("preprocess", column_transformer)]
    if config.drop_constant_features:
        steps.append(("drop_constants", DropConstantFeatures(tol=1.0)))
        history.append(BaselineTransformation(
            "drop_constant_features", [],
            "Feature-engine DropConstantFeatures removes constant encoded features fitted on training data.",
        ))
    return Pipeline(steps), history


def fit_transform_traditional_baseline(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    train_target: Optional[pd.Series] = None,
    test_target: Optional[pd.Series] = None,
    config: Optional[TraditionalBaselineConfig] = None,
) -> TraditionalBaselineResult:
    """Fit the traditional baseline on training features and transform both sets.

    Default flow: Feature-engine median imputation; Scikit-learn standard
    scaling and most-frequent categorical imputation; and Scikit-learn
    one-hot encoding with unknown categories ignored. Winsorization,
    constant-feature removal, and rare-label grouping are opt-in through
    :class:`TraditionalBaselineConfig`.

    Target series are copied unchanged and never passed into the fitted
    preprocessing pipeline. Duplicate feature names are rejected because
    sklearn's name-based ColumnTransformer selectors cannot disambiguate them.
    """
    config = config or TraditionalBaselineConfig()
    train_target_copy = train_target.copy(deep=True) if train_target is not None else None
    test_target_copy = test_target.copy(deep=True) if test_target is not None else None
    train_copy = train_features.copy(deep=True) if isinstance(train_features, pd.DataFrame) else pd.DataFrame()
    test_copy = test_features.copy(deep=True) if isinstance(test_features, pd.DataFrame) else pd.DataFrame()
    versions = {
        "scikit-learn": _version("scikit-learn"),
        "feature-engine": _version("feature-engine"),
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    base = TraditionalBaselineResult(
        status="error",
        processed_train_features=train_copy,
        processed_test_features=test_copy,
        train_target=train_target_copy,
        test_target=test_target_copy,
        library_versions=versions,
        input_dimensions={
            "train": tuple(train_copy.shape),
            "test": tuple(test_copy.shape),
        },
        output_dimensions={
            "train": tuple(train_copy.shape),
            "test": tuple(test_copy.shape),
        },
    )
    try:
        numeric, categorical, warnings = _validate_inputs(train_copy, test_copy, config)
        base.warnings.extend(warnings)
        used_columns = numeric + categorical
        train_selected = train_copy.loc[:, used_columns].copy()
        test_selected = test_copy.loc[:, used_columns].copy()
        # Normalize categorical missing sentinels (including None) to sklearn's
        # default NaN marker. This also keeps booleans categorical. Changes are
        # limited to private working copies.
        for name in categorical:
            train_selected[name] = train_selected[name].astype(object).where(
                train_selected[name].notna(), np.nan
            )
            test_selected[name] = test_selected[name].astype(object).where(
                test_selected[name].notna(), np.nan
            )
        pipeline, history = _build_pipeline(numeric, categorical, config)

        started = time.perf_counter()
        fit_started = time.perf_counter()
        pipeline.fit(train_selected)
        fit_duration = time.perf_counter() - fit_started
        transform_started = time.perf_counter()
        transformed_train = pipeline.transform(train_selected)
        transformed_test = pipeline.transform(test_selected)
        transform_duration = time.perf_counter() - transform_started
        total_duration = time.perf_counter() - started

        base.status = "success"
        base.processed_train_features = transformed_train
        base.processed_test_features = transformed_test
        base.fitted_pipeline = pipeline
        base.transformation_history = history
        base.fit_duration_seconds = fit_duration
        base.transform_duration_seconds = transform_duration
        base.total_preprocessing_duration_seconds = total_duration
        base.memory_usage_bytes = {
            "train": int(transformed_train.memory_usage(index=True, deep=True).sum()),
            "test": int(transformed_test.memory_usage(index=True, deep=True).sum()),
        }
        base.output_dimensions = {
            "train": tuple(transformed_train.shape),
            "test": tuple(transformed_test.shape),
        }
    except Exception as error:
        base.errors.append(str(error))
    return base
