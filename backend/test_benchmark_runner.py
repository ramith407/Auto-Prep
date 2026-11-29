"""Integration coverage for the real-world paired benchmark runner."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.benchmarking.benchmark_runner import (
    BenchmarkApprovalConfig,
    run_benchmark,
)
from backend.data_loader.tabular_loader import load_tabular_dataset


def _classification_data(rows: int = 80) -> pd.DataFrame:
    n = np.arange(rows)
    signal = n.astype(float)
    # Keep enough missing values to exceed the profiler's configured missing
    # rate threshold so the policy emits a median-imputation recommendation.
    signal[3:12] = np.nan
    return pd.DataFrame({
        "signal": signal,
        "department": np.where(n % 3 == 0, "ops", "sales"),
        "target": np.where(n % 2 == 0, "yes", "no"),
    })


@pytest.mark.parametrize("extension", ["csv", "xlsx", "json"])
def test_supported_loader_formats_run_paired_benchmark_and_write_reports(tmp_path, extension):
    frame = _classification_data()
    source = tmp_path / f"fixture.{extension}"
    if extension == "csv":
        frame.to_csv(source, index=False)
    elif extension == "xlsx":
        frame.to_excel(source, index=False)
    else:
        frame.to_json(source, orient="records")

    result = run_benchmark(
        source, "target", "classification", number_of_runs=1,
        random_seed=10, report_directory=tmp_path / "benchmark_results",
    )
    assert result.runs[0].traditional.status == "success"
    assert result.runs[0].autoprep.status == "success"
    assert result.runs[0].traditional.metrics.keys() == result.runs[0].autoprep.metrics.keys()
    assert "roc_auc" in result.runs[0].autoprep.metrics
    assert result.dataset_load_duration_seconds >= 0
    assert result.runs[0].autoprep.profile_duration_seconds >= 0
    assert result.runs[0].autoprep.policy_generation_duration_seconds >= 0
    assert result.runs[0].autoprep.total_pipeline_duration_seconds >= 0
    assert "not peak process memory" in result.configuration["memory_measurement_method"]
    assert "weighted" in result.configuration["classification_metrics"]["precision"]
    assert not set(result.runs[0].train_indices) & set(result.runs[0].test_indices)
    assert len(result.runs[0].train_indices) + len(result.runs[0].test_indices) == len(frame)
    assert result.csv_report_path and (tmp_path / "benchmark_results").joinpath(
        result.csv_report_path.split("/")[-1].split("\\")[-1]
    ).exists()
    payload = json.loads(open(result.json_report_path, encoding="utf-8").read())
    assert payload["number_of_runs"] == 1
    assert payload["runs"][0]["traditional"]["metrics"]
    assert len(pd.read_csv(result.csv_report_path)) == 2


def test_shared_split_target_protection_and_repeatability(tmp_path):
    source = tmp_path / "data.csv"
    _classification_data().to_csv(source, index=False)
    first = run_benchmark(source, "target", "classification", number_of_runs=5,
                          random_seed=21, report_directory=tmp_path / "r1")
    second = run_benchmark(source, "target", "classification", number_of_runs=5,
                           random_seed=21, report_directory=tmp_path / "r2")
    loaded_frame = pd.read_csv(source)
    for run_a, run_b in zip(first.runs, second.runs):
        assert set(run_a.autoprep.metrics) == set(run_a.traditional.metrics)
        assert run_a.train_indices == run_b.train_indices
        assert run_a.test_indices == run_b.test_indices
        train_share = loaded_frame.iloc[run_a.train_indices]["target"].value_counts(normalize=True)
        test_share = loaded_frame.iloc[run_a.test_indices]["target"].value_counts(normalize=True)
        assert train_share["yes"] == test_share["yes"] == 0.5
        assert all(item.recommendation.column_position != 2
                   for item in run_a.recommendation_decisions if item.operation)
        assert run_a.autoprep.fit_duration_seconds is not None
        assert run_a.autoprep.transform_duration_seconds is not None
        fitted_median = next(
            item.fitted_parameters["fill_value"]
            for item in run_a.autoprep_transformations
            if item.operation == "median_imputation"
        )
        expected_train_median = loaded_frame.iloc[run_a.train_indices]["signal"].median()
        assert fitted_median == expected_train_median
    assert first.aggregate["autoprep"]["metrics"]["roc_auc"]["successful_runs"] == 5
    assert first.runs[0].autoprep.total_pipeline_including_shared_load_seconds >= (
        first.runs[0].autoprep.total_pipeline_duration_seconds
    )


def test_regression_missing_targets_and_approval_decisions(tmp_path):
    n = np.arange(90, dtype=float)
    target = 2 * n + 1
    target[0] = np.nan
    frame = pd.DataFrame({"x": n, "category": np.where(n % 2, "a", "b"), "outcome": target})
    source = tmp_path / "regression.json"
    frame.to_json(source, orient="records")
    report = run_benchmark(source, "outcome", "regression", number_of_runs=1,
                           approval_config=BenchmarkApprovalConfig(approve_iqr_clipping=True),
                           report_directory=tmp_path / "reports")
    run = report.runs[0]
    assert run.traditional.status == run.autoprep.status == "success"
    assert set(run.traditional.metrics) == {"mae", "rmse", "r2"}
    assert any("Excluded 1 row" in warning for warning in run.warnings)
    assert all(item.status in {"approved", "rejected", "skipped", "failed"}
               for item in run.recommendation_decisions)
    assert run.traditional.rows_before == run.autoprep.rows_before


def test_invalid_target_fails_clearly(tmp_path):
    source = tmp_path / "input.csv"
    _classification_data().to_csv(source, index=False)
    with pytest.raises(ValueError, match="Target column.*not found"):
        run_benchmark(source, "missing", "classification", number_of_runs=1,
                      report_directory=tmp_path / "reports")


def test_exclusions_and_group_split_prevent_feature_leakage(tmp_path):
    rows = []
    for i in range(100):
        rows.append({"signal": i % 10, "reservation_status": "Canceled" if i % 2 else "Check-Out",
                     "reservation_status_date": f"2025-01-{i % 28 + 1:02d}",
                     "is_canceled": i % 2})
    frame = pd.DataFrame(rows + rows[:20])
    source = tmp_path / "hotels.csv"
    frame.to_csv(source, index=False)
    report = run_benchmark(
        source, "is_canceled", "classification", number_of_runs=1,
        excluded_feature_columns=("reservation_status", "reservation_status_date"),
        group_aware_split=True, report_directory=tmp_path / "reports",
    )
    run = report.runs[0]
    assert report.target_column == "is_canceled"
    assert report.configuration["excluded_feature_columns"] == ["reservation_status", "reservation_status_date"]
    assert report.configuration["actual_model_input_columns"] == ["signal"]
    assert len(run.train_indices) + len(run.test_indices) == len(frame)
    predictor = frame[["signal"]]
    groups = pd.util.hash_pandas_object(predictor.astype("string").fillna("<NA>"), index=False)
    assert not set(groups.iloc[run.train_indices]).intersection(groups.iloc[run.test_indices])
    assert run.traditional.status == run.autoprep.status == "success"
    assert "reservation_status" not in report.configuration["actual_model_input_columns"]
    assert "reservation_status_date" not in report.configuration["actual_model_input_columns"]
    assert "is_canceled" not in report.configuration["actual_model_input_columns"]
    csv = pd.read_csv(report.csv_report_path)
    assert csv["excluded_feature_columns"].iloc[0] == '["reservation_status", "reservation_status_date"]'


@pytest.mark.parametrize("exclusions, message", [
    (("unknown",), "Unknown excluded"),
    (("target",), "target column cannot"),
])
def test_exclusions_validate_names_and_target_conflicts(tmp_path, exclusions, message):
    source = tmp_path / "input.csv"
    _classification_data().to_csv(source, index=False)
    with pytest.raises(ValueError, match=message):
        run_benchmark(source, "target", "classification", number_of_runs=1,
                      excluded_feature_columns=exclusions, report_directory=tmp_path / "reports")


def test_benchmark_logic_has_no_hotel_specific_column_references():
    source = Path(__file__).with_name("benchmarking") / "benchmark_runner.py"
    implementation = source.read_text(encoding="utf-8")
    assert "reservation_status" not in implementation
    assert "reservation_status_date" not in implementation


def test_arbitrary_exclusions_and_suspected_leakage_metadata_are_reported(tmp_path):
    n = np.arange(100)
    frame = pd.DataFrame({
        "signal": n.astype(float),
        "internal_flag": np.where(n % 2, "odd", "even"),
        "outcome": np.where(n % 2, "positive", "negative"),
    })
    source = tmp_path / "unrelated-schema.csv"
    frame.to_csv(source, index=False)
    report = run_benchmark(
        source, "outcome", "classification", number_of_runs=1,
        excluded_feature_columns=("internal_flag",),
        suspected_leakage_feature_columns=("internal_flag",),
        report_directory=tmp_path / "reports",
    )
    assert report.configuration["actual_model_input_columns"] == ["signal"]
    assert report.configuration["excluded_feature_columns"] == ["internal_flag"]
    assert report.configuration["suspected_leakage_feature_columns"] == ["internal_flag"]
    assert report.configuration["leakage_check_status"] == "passed"
    text = "\n".join(report.runs[0].warnings)
    assert "caller_leakage_check=passed" in text
    csv = pd.read_csv(report.csv_report_path)
    assert set(csv["leakage_check_status"]) == {"passed"}
    with open(report.json_report_path, encoding="utf-8") as file:
        saved = json.load(file)
    assert saved["configuration"]["leakage_check_status"] == "passed"


def test_benchmark_counts_only_executed_autoprep_transformations_and_replays_on_test(
    tmp_path, monkeypatch,
):
    from backend.impact_measurement import tabular_impact

    n = np.arange(120)
    frame = pd.DataFrame({
        "amount": n.astype(float) + 0.5,
        "channel": np.where(n % 3 == 0, "web", np.where(n % 3 == 1, "store", "phone")),
        "target": np.where(n % 2, "yes", "no"),
    })
    frame.loc[::6, "amount"] = np.nan
    frame.loc[::7, "channel"] = None
    source = tmp_path / "two-approved-operations.csv"
    frame.to_csv(source, index=False)

    replayed = []
    original_replay = tabular_impact.apply_fitted_transformations

    def capture_replay(test_features, transformations):
        output = original_replay(test_features, transformations)
        replayed.append((test_features.copy(), list(transformations), output.copy()))
        return output

    monkeypatch.setattr(tabular_impact, "apply_fitted_transformations", capture_replay)
    report = run_benchmark(
        source, "target", "classification", number_of_runs=1,
        random_seed=17, report_directory=tmp_path / "reports",
    )
    run = report.runs[0]

    assert run.autoprep.status == run.traditional.status == "success"
    assert run.autoprep.missing_values_after < run.autoprep.missing_values_before
    assert run.autoprep.transformation_count == 2
    assert run.autoprep.transformation_summary == {
        "median_imputation": 1,
        "mode_imputation": 1,
    }
    assert [(item.operation, item.column_name) for item in run.autoprep_transformations] == [
        ("median_imputation", "amount"),
        ("mode_imputation", "channel"),
    ]

    fitted = {item.column_name: item.fitted_parameters["fill_value"]
              for item in run.autoprep_transformations}
    train = frame.iloc[run.train_indices]
    assert fitted["amount"] == train["amount"].median()
    assert fitted["channel"] == train["channel"].mode().iloc[0]
    assert len(replayed) == 1
    test_input, replay_records, test_output = replayed[0]
    assert [(item.operation, item.column_name) for item in replay_records] == [
        ("median_imputation", "amount"),
        ("mode_imputation", "channel"),
    ]
    assert test_input["amount"].isna().any()
    assert test_input["channel"].isna().any()
    assert test_output[["amount", "channel"]].isna().sum().sum() == 0

    assert run.operation_counts["recommended"] == len(run.recommendation_decisions)
    assert run.operation_counts["approved"] == 2
    assert run.operation_counts["executed"] == 2
    assert run.operation_counts["preprocessing_skipped"] == 0
    payload = json.loads(Path(report.json_report_path).read_text(encoding="utf-8"))
    assert payload["runs"][0]["operation_counts"]["executed"] == 2
    csv = pd.read_csv(report.csv_report_path)
    assert set(csv["executed_operation_count"]) == {2}


@pytest.mark.parametrize("suspected, expected", [
    ((), "not assessed"),
    (("review_me",), "failed"),
])
def test_leakage_check_status_is_explicit_when_unassessed_or_feature_remains(
    tmp_path, suspected, expected,
):
    frame = pd.DataFrame({
        "signal": np.arange(100, dtype=float),
        "review_me": np.where(np.arange(100) % 2, "odd", "even"),
        "target": np.where(np.arange(100) % 2, "yes", "no"),
    })
    source = tmp_path / "leakage-status.csv"
    frame.to_csv(source, index=False)
    report = run_benchmark(
        source, "target", "classification", number_of_runs=1,
        suspected_leakage_feature_columns=suspected,
        report_directory=tmp_path / expected.replace(" ", "-"),
    )
    assert report.configuration["leakage_check_status"] == expected
    assert any(f"caller_leakage_check={expected}" in warning for warning in report.runs[0].warnings)


def test_excel_metadata_rows_auto_detect_actual_header_and_progress_target(tmp_path):
    source = tmp_path / "Project-Management-Sample-Data.xlsx"
    records = [
        ["Project Alpha" if i < 45 else "Project Beta",
         "Task Main" if i % 3 else "Task Other",
         "Person A" if i < 45 else "Person B",
         pd.Timestamp("2025-01-01") + pd.Timedelta(days=i),
         i % 7 + 1, pd.Timestamp("2025-01-01") + pd.Timedelta(days=i + 4),
         float((i * 7) % 101)]
        for i in range(60)
    ]
    raw_rows = [
        ["Excel Sample Data", None, None, None, None, None, None],
        [None] * 7,
        ["Project Management Data", None, None, None, None, None, None],
        [None] * 7,
        ["Project Name", "Task Name", "Assigned to", "Start Date",
         "Days Required", "End Date", "Progress"],
        *records,
    ]
    pd.DataFrame(raw_rows).to_excel(source, index=False, header=False)

    report = run_benchmark(
        source, "Progress", "regression", number_of_runs=1,
        report_directory=tmp_path / "reports",
    )

    assert report.configuration["excel_header_row"] == 4
    assert report.configuration["excel_header_row_source"] == "automatic detection"
    loaded = load_tabular_dataset(
        source, sheet_name=report.configuration["excel_sheet_name"],
        header_row=report.configuration["excel_header_row"],
    )
    assert loaded.status == "success"
    assert loaded.column_names == [
        "Project Name", "Task Name", "Assigned to", "Start Date",
        "Days Required", "End Date", "Progress",
    ]
    assert report.runs[0].traditional.status == "success"
    assert report.runs[0].autoprep.status == "success"
    assert set(report.runs[0].traditional.metrics) == {"mae", "rmse", "r2"}


def test_failed_approved_preprocessing_is_recorded(tmp_path):
    # The detected category count is above the configured encoding limit; the
    # approved policy operation is rejected by the existing preprocessing API.
    rows = 200
    frame = pd.DataFrame({
        "category": ["common"] * 80 + [f"label-{i}" for i in range(rows - 80)],
        "target": ["yes", "no"] * (rows // 2),
    })
    source = tmp_path / "high-cardinality.csv"
    frame.to_csv(source, index=False)
    report = run_benchmark(
        source, "target", "classification", number_of_runs=1,
        approval_config=BenchmarkApprovalConfig(approve_low_cardinality_one_hot=True,
                                                one_hot_max_categories=3),
        report_directory=tmp_path / "reports",
    )
    run = report.runs[0]
    assert run.autoprep.status == "error"
    assert run.traditional.status == "success"
    assert any(decision.status == "failed" for decision in run.recommendation_decisions)
    assert run.errors


def test_numeric_identifier_columns_are_not_auto_imputed_or_removed(tmp_path):
    n = np.arange(100)
    frame = pd.DataFrame({
        "agent": (n % 10).astype(float),
        "company": np.where(n < 6, n + 100, np.nan),
        "signal": n.astype(float),
        "target": np.where(n % 2 == 0, 1, 0),
    })
    frame.loc[::8, "agent"] = np.nan
    source = tmp_path / "numeric-identifiers.csv"
    frame.to_csv(source, index=False)
    report = run_benchmark(source, "target", "classification", number_of_runs=1,
                           random_seed=5, report_directory=tmp_path / "reports")
    run = report.runs[0]

    for name in ("agent", "company"):
        decisions = [
            item for item in run.recommendation_decisions
            if item.recommendation.column_name == name
        ]
        assert any(item.recommendation.issue_detected == "identifier-like column" for item in decisions)
        assert not any(
            item.operation is not None
            and item.operation.operation in {"median_imputation", "mean_imputation", "drop_column"}
            for item in decisions
        )
        assert not any(
            item.operation in {"median_imputation", "mean_imputation", "drop_column"}
            and item.column_position == next(
                index for index, column in enumerate(frame.columns) if column == name
            )
            for item in run.autoprep_transformations
        )
    assert run.autoprep.status == run.traditional.status == "success"
    assert any("numeric identifiers as categorical" in warning for warning in run.warnings)
