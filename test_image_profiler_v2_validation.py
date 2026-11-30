"""Integration checks for the independent Image Profiler V2 validator."""

import csv
import json

from PIL import Image

from validate_image_profiler_v2 import run_validation


def _write_grayscale(path, value=100):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (40, 40), color=value).save(path, format="PNG")


def test_validator_uses_real_apis_groups_rows_and_continues_after_a_failure(tmp_path):
    import struct

    dataset = tmp_path / "synthetic_dataset"
    broken = dataset / "class_one" / "broken.png"
    broken.parent.mkdir(parents=True)
    broken.write_bytes(b"not an image")
    grayscale = dataset / "class_one" / "gray.png"
    rgb = dataset / "class_two" / "rgb.png"
    rgba = dataset / "class_three" / "rgba.png"
    uint16 = dataset / "class_three" / "uint16.png"
    unsupported = dataset / "class_three" / "unsupported.gif"
    _write_grayscale(grayscale, 100)
    rgb.parent.mkdir(parents=True)
    Image.new("RGB", (40, 40), color=(30, 60, 90)).save(rgb, format="PNG")
    rgba.parent.mkdir(parents=True)
    Image.new("RGBA", (40, 40), color=(30, 60, 90, 255)).save(rgba, format="PNG")
    Image.frombytes("I;16", (40, 40), struct.pack("<" + "H" * 1600, *([1000] * 1600))).save(uint16, format="PNG")
    Image.new("L", (40, 40), color=123).save(unsupported, format="GIF")
    source_paths = (broken, grayscale, rgb, rgba, uint16, unsupported)
    source_bytes_before = {path: path.read_bytes() for path in source_paths}

    out = tmp_path / "reports"
    summary = run_validation(dataset, out)

    assert summary["class_directory_count"] == 3
    assert summary["total_image_count"] == 6
    assert summary["successful_load_count"] == 4
    assert summary["successful_profile_count"] == 4
    assert summary["load_failure_count"] == 2
    assert summary["profiling_failure_count"] == 0
    assert summary["failure_count"] == 2
    assert summary["per_class"]["class_one"]["total_image_count"] == 2
    assert summary["per_class"]["class_one"]["successful_load_count"] == 1
    assert summary["per_class"]["class_one"]["failure_count"] == 1
    assert summary["per_class"]["class_two"]["successful_profile_count"] == 1
    assert summary["per_class"]["class_three"]["successful_profile_count"] == 2
    assert summary["source_integrity_verified"] is True
    assert all(path.read_bytes() == source_bytes_before[path] for path in source_paths)
    assert summary["per_class"]["class_one"]["pooled_pixel_statistics"]["minimum_endpoint_pixel_percentage"] == 0
    assert summary["per_class"]["class_one"]["pooled_pixel_statistics"]["border_contribution_percentage"] is None
    assert summary["backward_compatibility"]["legacy_quality_field_available"] is True
    assert summary["backward_compatibility"]["endpoint_measurements_populated_count"] == 4
    assert summary["backward_compatibility"]["border_analysis_available_count"] == 4
    assert summary["backward_compatibility"]["images_with_insufficient_evidence_warnings"] == 4

    result_csv = out / "image_profiles.csv"
    summary_json = out / "dataset_summary.json"
    errors_csv = out / "errors.csv"
    assert all(path.is_file() for path in (result_csv, summary_json, errors_csv))
    with result_csv.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    valid_gray = next(row for row in rows if row["filename"] == "gray.png")
    assert float(valid_gray["mean_intensity"]) == 100.0
    assert valid_gray["border_contribution_percentage"] == ""
    assert json.loads(valid_gray["reliability_warnings"])
    mode_by_filename = {row["filename"]: row["decoded_mode"] for row in rows}
    assert mode_by_filename["gray.png"] == "L"
    assert mode_by_filename["rgb.png"] == "RGB"
    assert mode_by_filename["rgba.png"] == "RGBA"
    uint16_row = next(row for row in rows if row["filename"] == "uint16.png")
    assert uint16_row["dtype"] == "uint16" and uint16_row["bit_depth"] == "16"
    assert {row["class_label"] for row in rows if row["filename"] == "rgb.png"} == {"class_two"}
    with errors_csv.open(newline="", encoding="utf-8") as stream:
        errors = list(csv.DictReader(stream))
    assert len(errors) == 2 and {row["filename"] for row in errors} == {"broken.png", "unsupported.gif"}
    assert all(row["stage"] == "load" for row in errors)
    saved_summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert saved_summary["total_image_count"] == 6
    assert saved_summary["execution_time_seconds"] > 0
    assert "per_image_statistics" in saved_summary["overall"]
    assert "pooled_pixel_statistics" in saved_summary["overall"]
