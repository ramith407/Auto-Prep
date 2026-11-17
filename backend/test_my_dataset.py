"""Load and profile a user-supplied tabular dataset from the command line.

Examples (run from the AutoPrep project root)::

    python -m backend.test_my_dataset "datasets/test/students.csv"
    python -m backend.test_my_dataset "datasets/test/students.csv" --target "Passed"

The script is intended for manual use and is not part of the pytest suite.
"""

import argparse
from pathlib import Path
import sys
from typing import Sequence

from backend.data_loader.tabular_loader import load_tabular_dataset
from backend.profiler.tabular_profiler import TabularProfile, profile_tabular_dataset


def _format_column_refs(columns) -> str:
    """Format positional column references, including duplicate labels."""
    if not columns:
        return "None"
    return ", ".join(
        f"{column.name!r} (position {column.position})" for column in columns
    )


def _print_profile(profile: TabularProfile) -> None:
    """Print the profile using the dataclass structure returned by the profiler."""
    overview = profile.overview
    print("\nProfile report")
    print("-------------")
    print(f"Dimensions: {overview.rows} rows x {overview.columns} columns")
    print(
        f"Memory usage: {overview.memory_usage_mb:.4f} MB "
        f"({overview.memory_usage_bytes:,} bytes)"
    )
    print(
        "Column counts: "
        f"numerical={overview.numerical_columns}, "
        f"categorical={overview.categorical_columns}, "
        f"boolean={overview.boolean_columns}, "
        f"datetime={overview.datetime_columns}, "
        f"other={overview.other_columns}"
    )

    print("\nColumn classifications:")
    if not profile.column_classifications:
        print("  None")
    for classification in profile.column_classifications:
        column = classification.column
        print(f"  - {column.name!r} (position {column.position}): {classification.kind}")

    missing = profile.missing_values
    print(
        "\nMissing-value analysis: "
        f"{missing.total_missing_cells:,} missing cells "
        f"({missing.overall_missing_percentage:.2f}% overall)"
    )
    for column_stats in missing.columns:
        print(
            f"  - {column_stats.column.name!r}: "
            f"{column_stats.missing_count} missing "
            f"({column_stats.missing_percentage:.2f}%), "
            f"{column_stats.non_missing_count} non-missing"
        )

    print("\nNumerical statistics and outlier counts:")
    if not profile.numerical_statistics:
        print("  None")
    for stats in profile.numerical_statistics:
        print(
            f"  - {stats.column.name!r}: mean={stats.mean}, median={stats.median}, "
            f"std={stats.standard_deviation}, min={stats.minimum}, max={stats.maximum}, "
            f"Q1={stats.percentile_25}, Q2={stats.percentile_50}, "
            f"Q3={stats.percentile_75}, unique={stats.unique_values}, "
            f"potential outliers={stats.outlier_count}"
        )

    print("\nCategorical frequency analysis:")
    if not profile.categorical_statistics:
        print("  None")
    for stats in profile.categorical_statistics:
        print(
            f"  - {stats.column.name!r}: unique={stats.unique_values}, "
            f"most frequent={stats.most_frequent_value!r} "
            f"({stats.most_frequent_count}), "
            f"cardinality={stats.cardinality_percentage:.2f}%"
        )
        if stats.top_5:
            print("    Top values:")
            for item in stats.top_5:
                print(f"      {item.value!r}: {item.frequency}")
        else:
            print("    Top values: None")

    quality = profile.data_quality
    print(f"\nDuplicate rows: {overview.duplicate_rows}")
    print(f"Completely empty columns: {_format_column_refs(quality.completely_empty_columns)}")
    print(f"Constant columns: {_format_column_refs(quality.constant_columns)}")
    print(
        f"Near-constant columns (threshold {quality.near_constant_threshold:.0%}): "
        f"{_format_column_refs(quality.near_constant_columns)}"
    )
    print(
        "High-cardinality categorical columns "
        f"(threshold > {quality.high_cardinality_threshold:.0%}, "
        f"minimum {quality.high_cardinality_min_unique} unique values): "
        f"{_format_column_refs(quality.high_cardinality_categorical_columns)}"
    )
    print(f"Columns with missing values: {_format_column_refs(quality.columns_with_missing_values)}")
    print(f"Columns with potential outliers: {_format_column_refs(quality.columns_with_potential_outliers)}")

    target = profile.target_analysis
    print("\nTarget-column analysis:")
    if target is None:
        print("  Not requested")
    elif target.error:
        print(f"  Error for {target.column.name!r}: {target.error}")
    else:
        print(
            f"  Column: {target.column.name!r}; "
            f"classification target: {target.is_classification_target}; "
            f"missing values: {target.missing_count}"
        )
        if target.class_distribution:
            print("  Value distribution:")
            for item in target.class_distribution:
                print(f"    {item.value!r}: {item.frequency}")
        else:
            print("  Value distribution: no non-missing values")
        if target.is_classification_target:
            print(f"  Class imbalance ratio: {target.class_imbalance_ratio}")
            if target.majority_class_percentage is not None:
                print(f"  Majority-class share: {target.majority_class_percentage:.2f}%")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Load and profile a CSV, XLSX, XLS, or JSON dataset with AutoPrep."
    )
    parser.add_argument("dataset_path", help="Path to the dataset file")
    parser.add_argument(
        "--target",
        dest="target_column",
        help="Optional target column name for value distribution analysis",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    dataset_path = Path(args.dataset_path).expanduser()

    print(f"Dataset path: {dataset_path}")
    result = load_tabular_dataset(dataset_path)
    print(f"Loader status: {result.status}")
    print(f"Loader dimensions: {result.rows} rows x {result.columns} columns")

    if result.status != "success" or result.data is None:
        details = result.error or "The loader returned no DataFrame."
        print(f"Loading error: {details}", file=sys.stderr)
        if not dataset_path.exists():
            print("Check that the path exists and is accessible.", file=sys.stderr)
        elif dataset_path.suffix.lower() not in {".csv", ".xlsx", ".xls", ".json"}:
            print("Supported extensions are .csv, .xlsx, .xls, and .json.", file=sys.stderr)
        return 1

    print(f"Loaded file: {result.file_name} ({result.file_format}, {result.source_type})")
    if args.target_column is not None:
        print(f"Requested target column: {args.target_column!r}")

    try:
        # Pass the exact DataFrame returned by the loader directly to the profiler.
        profile = profile_tabular_dataset(
            result.data,
            target_column=args.target_column,
        )
    except Exception as error:
        print(f"Profiling error: {error}", file=sys.stderr)
        return 1

    _print_profile(profile)
    if profile.target_analysis is not None and profile.target_analysis.error:
        print("Target-column error: " + profile.target_analysis.error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
