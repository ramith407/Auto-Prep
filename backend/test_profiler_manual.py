"""Manual end-to-end checks for AutoPrep's tabular profiler.

Run from the project root with:
    python -m backend.test_profiler_manual

This is an informational script, separate from the pytest suite.
"""

from pathlib import Path
import tempfile

import pandas as pd

from backend.data_loader.tabular_loader import load_tabular_dataset
from backend.profiler.tabular_profiler import TabularProfile, profile_tabular_dataset


def _column_names(columns) -> str:
    """Format positional column references for readable console output."""
    if not columns:
        return "None"
    return ", ".join(f"{column.name} (position {column.position})" for column in columns)


def _print_profile(profile: TabularProfile, *, title: str) -> None:
    """Print the profile fields exposed by the current profiler result."""
    overview = profile.overview
    print(f"\n{title}")
    print("=" * len(title))
    print(f"Dimensions: {overview.rows} rows x {overview.columns} columns")
    print(
        "Memory: "
        f"{overview.memory_usage_mb:.4f} MB ({overview.memory_usage_bytes:,} bytes)"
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
    for item in profile.column_classifications:
        print(f"  - {item.column.name} [position {item.column.position}]: {item.kind}")

    missing = profile.missing_values
    print(
        "\nMissing values: "
        f"{missing.total_missing_cells:,} cells total "
        f"({missing.overall_missing_percentage:.2f}% overall)"
    )
    for item in missing.columns:
        print(
            f"  - {item.column.name}: {item.missing_count} missing "
            f"({item.missing_percentage:.2f}%), "
            f"{item.non_missing_count} non-missing"
        )

    print("\nNumerical statistics:")
    if not profile.numerical_statistics:
        print("  None")
    for item in profile.numerical_statistics:
        print(
            f"  - {item.column.name}: mean={item.mean}, median={item.median}, "
            f"std={item.standard_deviation}, min={item.minimum}, max={item.maximum}, "
            f"Q1={item.percentile_25}, Q2={item.percentile_50}, "
            f"Q3={item.percentile_75}, unique={item.unique_values}, "
            f"outliers={item.outlier_count}"
        )

    print("\nCategorical frequencies:")
    if not profile.categorical_statistics:
        print("  None")
    for item in profile.categorical_statistics:
        frequencies = ", ".join(
            f"{frequency.value!r}: {frequency.frequency}"
            for frequency in item.top_5
        ) or "None"
        print(
            f"  - {item.column.name}: unique={item.unique_values}, "
            f"most frequent={item.most_frequent_value!r} "
            f"({item.most_frequent_count}), "
            f"cardinality={item.cardinality_percentage:.2f}%"
        )
        print(f"    Top values: {frequencies}")

    quality = profile.data_quality
    print(f"\nDuplicate rows: {overview.duplicate_rows}")
    print(f"Completely empty columns: {_column_names(quality.completely_empty_columns)}")
    print(f"Constant columns: {_column_names(quality.constant_columns)}")
    print(
        f"Near-constant columns (threshold {quality.near_constant_threshold:.0%}): "
        f"{_column_names(quality.near_constant_columns)}"
    )
    print(
        "High-cardinality categorical columns "
        f"(>{quality.high_cardinality_threshold:.0%}, at least "
        f"{quality.high_cardinality_min_unique} unique): "
        f"{_column_names(quality.high_cardinality_categorical_columns)}"
    )
    print(f"Columns with missing values: {_column_names(quality.columns_with_missing_values)}")
    print(f"Columns with potential outliers: {_column_names(quality.columns_with_potential_outliers)}")

    target = profile.target_analysis
    print("\nTarget analysis:")
    if target is None:
        print("  Not requested")
    elif target.error:
        print(f"  Could not analyze {target.column.name!r}: {target.error}")
    else:
        print(
            f"  {target.column.name}: classification target="
            f"{target.is_classification_target}, missing={target.missing_count}"
        )
        for item in target.class_distribution:
            print(f"  - {item.value!r}: {item.frequency}")
        if target.is_classification_target:
            print(f"  Class imbalance ratio: {target.class_imbalance_ratio}")
            print(f"  Majority class: {target.majority_class_percentage:.2f}%" if target.majority_class_percentage is not None else "  Majority class: unavailable")


def _make_synthetic_dataset() -> pd.DataFrame:
    """Build a dataset with examples for the requested profile sections."""
    rows = []
    base_date = pd.Timestamp("2025-01-01")
    departments = ["Engineering", "Finance", "Operations", "Sales"]
    for index in range(59):
        rows.append({
            "Age": 250 if index == 58 else 20 + index % 35,
            "Salary": None if index % 13 == 0 else 42000 + index * 350,
            "Department": departments[index % len(departments)],
            "Constant Flag": "same value",
            "Record ID": f"record-{index:03d}",
            "Active": index % 2 == 0,
            "Joined": base_date + pd.Timedelta(days=index),
            "Service Tier": "standard" if index != 58 else "premium",
        })
    # Include a full duplicate row while retaining one obvious age outlier.
    rows.append(rows[0].copy())
    return pd.DataFrame(rows)


def _test_synthetic_dataset() -> pd.DataFrame:
    print("TEST 1 - Synthetic dataset")
    data = _make_synthetic_dataset()
    profile = profile_tabular_dataset(data, target_column="Department")
    _print_profile(profile, title="Synthetic dataset profile")
    return data


def _test_real_csv_dataset() -> None:
    print("\n\nTEST 2 - CSV loaded through AutoPrep's tabular loader")
    fixture = Path(__file__).with_name("test_data.csv")

    try:
        if fixture.is_file():
            result = load_tabular_dataset(fixture)
        else:
            with tempfile.TemporaryDirectory(prefix="autoprep-profiler-") as directory:
                temporary_csv = Path(directory) / "manual_profiler_sample.csv"
                pd.DataFrame({
                    "Age": [24, 35, 42],
                    "Department": ["Engineering", "Finance", "Engineering"],
                }).to_csv(temporary_csv, index=False)
                result = load_tabular_dataset(temporary_csv)

        print(
            "Loader result: "
            f"status={result.status}, file={result.file_name}, "
            f"format={result.file_format}, source={result.source_type}, "
            f"rows={result.rows}, columns={result.columns}"
        )
        if result.status != "success" or result.data is None:
            raise RuntimeError(result.error or "The loader returned no DataFrame.")

        profile = profile_tabular_dataset(result.data)
        _print_profile(profile, title="Loaded CSV profile summary")
    except Exception as error:
        print(f"CSV manual test failed: {error}")


def _test_input_protection(data: pd.DataFrame) -> None:
    print("\n\nTEST 3 - Original DataFrame protection")
    before = data.copy(deep=True)
    before_dtypes = data.dtypes.copy()
    try:
        profile_tabular_dataset(data, target_column="Department")
        pd.testing.assert_frame_equal(data, before)
        pd.testing.assert_series_equal(data.dtypes, before_dtypes)
        print("PASS: profiling left the original DataFrame values, index, columns, and dtypes unchanged.")
    except AssertionError as error:
        print(f"FAIL: profiling modified the input DataFrame: {error}")


def main() -> None:
    try:
        synthetic_data = _test_synthetic_dataset()
    except Exception as error:
        print(f"Synthetic profiling test failed: {error}")
        synthetic_data = None

    _test_real_csv_dataset()

    if synthetic_data is not None:
        _test_input_protection(synthetic_data)
    print("\nManual profiler checks finished.")


if __name__ == "__main__":
    main()
