"""End-to-end validation on the checked-in customers-100 CSV fixture."""

import pandas as pd

from backend.data_loader.tabular_loader import load_tabular_dataset
from backend.policy_engine.tabular_policy import generate_tabular_policy
from backend.preprocessing.tabular_preprocessor import (
    ApprovedOperation,
    apply_fitted_transformations,
    preprocess_tabular_dataset,
)
from backend.profiler.tabular_profiler import profile_tabular_dataset


def test_customer_csv_loader_profiler_policy_and_approved_datetime_extraction(tmp_path):
    # Keep this clean-data workflow independent of the editable example CSV.
    # It still exercises the real loader using a deterministic local CSV.
    row_count = 100
    clean_data = pd.DataFrame({
        "Index": range(1, row_count + 1),
        "Customer Id": [f"CUST-{index:04d}" for index in range(row_count)],
        "First Name": [f"First{index}" for index in range(row_count)],
        "Last Name": [f"Last{index}" for index in range(row_count)],
        "Company": [f"Company {index % 10}" for index in range(row_count)],
        "City": [f"City {index % 12}" for index in range(row_count)],
        "Country": [f"Country {index % 5}" for index in range(row_count)],
        "Phone 1": [f"555-{index:07d}" for index in range(row_count)],
        "Phone 2": [f"666-{index:07d}" for index in range(row_count)],
        "Email": [f"customer{index}@example.test" for index in range(row_count)],
        "Subscription Date": pd.date_range("2020-01-01", periods=row_count).strftime("%d-%m-%Y"),
        "Website": [f"https://example{index}.test" for index in range(row_count)],
    })
    dataset_path = tmp_path / "customers-clean.csv"
    clean_data.to_csv(dataset_path, index=False)
    loaded = load_tabular_dataset(dataset_path)
    assert loaded.status == "success", loaded.error
    assert loaded.data is not None
    data = loaded.data
    original = data.copy(deep=True)

    profile = profile_tabular_dataset(data)
    policy = generate_tabular_policy(profile)

    identifiers = {item.column.name: item for item in profile.data_quality.identifier_candidates}
    assert identifiers["Customer Id"].candidate_type == "identifier"
    assert identifiers["Customer Id"].strength == "strong"
    assert identifiers["Index"].candidate_type == "row_index"
    assert identifiers["Index"].sequential_integer
    assert profile.missing_values.total_missing_cells == 0
    assert profile.overview.duplicate_rows == 0

    date_position = loaded.column_names.index("Subscription Date")
    date_classification = next(
        item for item in profile.column_classifications
        if item.column.name == "Subscription Date"
    )
    assert date_classification.kind == "datetime"
    assert date_classification.datetime_inference.inferred_format == "%d-%m-%Y"
    assert date_classification.datetime_inference.parse_success_ratio == 1.0
    date_recommendation = next(
        item for item in policy.column_recommendations
        if item.column_position == date_position and item.issue_detected == "datetime feature"
    )
    assert date_recommendation.metadata["datetime_inference"]["inferred_format"] == "%d-%m-%Y"

    # Use the first 80 unchanged records for fitting and replay the approved
    # operation over the remaining records using its stored fitted format.
    train = data.iloc[:80].copy(deep=True)
    test = data.iloc[80:].copy(deep=True)
    train_profile = profile_tabular_dataset(train)
    train_policy = generate_tabular_policy(train_profile)
    approved = ApprovedOperation(
        operation="datetime_extraction",
        column_position=date_position,
        column_name="Subscription Date",
        approved=True,
    )
    trained = preprocess_tabular_dataset(train, train_policy, [approved])
    assert trained.status == "success", trained.errors
    record = trained.transformation_metadata[0]
    assert record.fitted_parameters["date_format"] == "%d-%m-%Y"
    assert record.fitted_parameters["date_format_source"] == "profiler_inference"
    assert record.fitted_parameters["components"] == ["year", "month", "day", "weekday"]

    replayed = apply_fitted_transformations(test, trained.transformation_metadata)
    expected_train_dates = pd.to_datetime(train["Subscription Date"], format="%d-%m-%Y")
    expected_test_dates = pd.to_datetime(test["Subscription Date"], format="%d-%m-%Y")
    for component, expected in (
        ("year", expected_train_dates.dt.year),
        ("month", expected_train_dates.dt.month),
        ("day", expected_train_dates.dt.day),
        ("weekday", expected_train_dates.dt.day_of_week),
    ):
        pd.testing.assert_series_equal(
            trained.data[f"Subscription Date__{component}"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )
        test_expected = {
            "year": expected_test_dates.dt.year,
            "month": expected_test_dates.dt.month,
            "day": expected_test_dates.dt.day,
            "weekday": expected_test_dates.dt.day_of_week,
        }[component]
        pd.testing.assert_series_equal(
            replayed[f"Subscription Date__{component}"].reset_index(drop=True),
            test_expected.reset_index(drop=True),
            check_names=False,
        )
    assert pd.api.types.is_datetime64_any_dtype(replayed["Subscription Date"].dtype)

    # A separate policy marks the date column as the target; even an explicitly
    # approved request remains blocked by the preprocessor's target guard.
    target_profile = profile_tabular_dataset(data, target_column="Subscription Date")
    target_policy = generate_tabular_policy(target_profile, target_column="Subscription Date")
    protected = preprocess_tabular_dataset(data, target_policy, [approved])
    assert protected.status == "partial"
    assert protected.executed_transformations == []
    assert "Target columns are protected" in protected.skipped_transformations[0].reason
    assert protected.data["Subscription Date"].dtype == data["Subscription Date"].dtype

    pd.testing.assert_frame_equal(data, original)
