"""Validate image datasets with AutoPrep's production loader and profiler.

Class-directory names are attached to report rows only after loading and
profiling. They are never passed into image profiling or policy APIs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any, Callable

from backend.data_loader.image_loader import ImageLoadResult, load_image
from backend.profiler.image_profiler import (
    ImageProfileResult,
    ImageProfilerConfig,
    ImageQualityIndicators,
    profile_image,
)


DEFAULT_OUTPUT_DIR = Path("image_analysis_results/generic")

PER_IMAGE_METRICS = (
    "width", "height", "channels", "bit_depth", "memory_usage_bytes",
    "mean_intensity", "median_intensity", "standard_deviation",
    "minimum_intensity", "maximum_intensity", "percentile_1", "percentile_25",
    "percentile_75", "percentile_99", "brightness_normalized",
    "contrast_standard_deviation_normalized", "entropy_bits",
    "sharpness_laplacian_variance", "minimum_endpoint_pixel_count",
    "minimum_endpoint_pixel_percentage", "maximum_endpoint_pixel_count",
    "maximum_endpoint_pixel_percentage", "total_endpoint_pixel_count",
    "total_endpoint_pixel_percentage", "border_area_pixels", "interior_area_pixels",
    "border_minimum_intensity_pixel_count", "interior_minimum_intensity_pixel_count",
    "border_minimum_intensity_pixel_percentage",
    "interior_minimum_intensity_pixel_percentage", "border_contribution_percentage",
)

RESULT_FIELDS = (
    "filename", "class_label", "load_status", "profile_status", "load_time_seconds",
    "profile_time_seconds", "width", "height", "original_mode", "decoded_mode",
    "channels", "dtype", "bit_depth", "memory_usage_bytes", "mean_intensity",
    "median_intensity", "standard_deviation", "minimum_intensity", "maximum_intensity",
    "percentile_1", "percentile_25", "percentile_75", "percentile_99",
    "brightness_normalized", "contrast_standard_deviation_normalized", "entropy_bits",
    "sharpness_laplacian_variance", "minimum_endpoint_pixel_count",
    "minimum_endpoint_pixel_percentage", "maximum_endpoint_pixel_count",
    "maximum_endpoint_pixel_percentage", "total_endpoint_pixel_count",
    "total_endpoint_pixel_percentage", "border_area_pixels", "interior_area_pixels",
    "border_minimum_intensity_pixel_count", "interior_minimum_intensity_pixel_count",
    "border_minimum_intensity_pixel_percentage",
    "interior_minimum_intensity_pixel_percentage", "border_contribution_percentage",
    "border_ratio", "reliability_warnings", "profile_warnings",
    "detected_characteristics", "legacy_finding_ids",
)

ERROR_FIELDS = ("class_label", "filename", "stage", "error")


def discover_images(dataset_root: Path) -> dict[str, list[Path]]:
    """Discover every regular file under each immediate class directory.

    Unsupported formats are intentionally included: ``load_image`` decides
    whether each source is supported, and its failure is recorded per file.
    """
    dataset_root = Path(dataset_root)
    if not dataset_root.is_dir():
        raise NotADirectoryError(f"Dataset root is not a directory: {dataset_root}")
    return {
        folder.name: sorted(
            (path for path in folder.rglob("*") if path.is_file()),
            key=lambda path: str(path).casefold(),
        )
        for folder in sorted(dataset_root.iterdir(), key=lambda item: item.name.casefold())
        if folder.is_dir()
    }


def _source_digest(path: Path) -> str | None:
    """Hash encoded source bytes for a before/after immutability check."""
    try:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _number(value: Any) -> int | float | None:
    """Return JSON/CSV-safe scalar numbers, preserving undefined values as None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        result = float(value) if isinstance(value, float) else value
        return result if math.isfinite(float(result)) else None
    return None


def _measurements(profile: ImageProfileResult) -> dict[str, Any]:
    """Extract measurements from production result dataclasses without recalculation."""
    basic = profile.basic_properties
    intensity = profile.intensity_statistics
    quality = profile.quality_indicators
    endpoint = profile.endpoint_statistics
    border = profile.border_statistics
    findings = profile.detected_characteristics
    return {
        "width": basic.width,
        "height": basic.height,
        "original_mode": basic.original_mode,
        "decoded_mode": basic.decoded_mode,
        "channels": basic.channels,
        "dtype": basic.dtype,
        "bit_depth": basic.bit_depth,
        "memory_usage_bytes": basic.memory_usage_bytes,
        "mean_intensity": _number(intensity.mean),
        "median_intensity": _number(intensity.median),
        "standard_deviation": _number(intensity.standard_deviation),
        "minimum_intensity": _number(intensity.minimum),
        "maximum_intensity": _number(intensity.maximum),
        "percentile_1": _number(intensity.percentile_1),
        "percentile_25": _number(intensity.percentile_25),
        "percentile_75": _number(intensity.percentile_75),
        "percentile_99": _number(intensity.percentile_99),
        "brightness_normalized": _number(quality.mean_brightness_normalized),
        "contrast_standard_deviation_normalized": _number(quality.contrast_standard_deviation_normalized),
        "entropy_bits": _number(quality.entropy_bits),
        "sharpness_laplacian_variance": _number(quality.laplacian_variance_normalized),
        "minimum_endpoint_pixel_count": endpoint.minimum_intensity_pixel_count if endpoint else None,
        "minimum_endpoint_pixel_percentage": _number(endpoint.minimum_intensity_pixel_percentage) if endpoint else None,
        "maximum_endpoint_pixel_count": endpoint.maximum_intensity_pixel_count if endpoint else None,
        "maximum_endpoint_pixel_percentage": _number(endpoint.maximum_intensity_pixel_percentage) if endpoint else None,
        "total_endpoint_pixel_count": endpoint.total_endpoint_pixel_count if endpoint else None,
        "total_endpoint_pixel_percentage": _number(endpoint.total_endpoint_pixel_percentage) if endpoint else None,
        "border_area_pixels": border.border_area_pixels if border else None,
        "interior_area_pixels": border.interior_area_pixels if border else None,
        "border_minimum_intensity_pixel_count": border.minimum_intensity_pixel_count_border if border else None,
        "interior_minimum_intensity_pixel_count": border.minimum_intensity_pixel_count_interior if border else None,
        "border_minimum_intensity_pixel_percentage": _number(border.minimum_intensity_pixel_percentage_border) if border else None,
        "interior_minimum_intensity_pixel_percentage": _number(border.minimum_intensity_pixel_percentage_interior) if border else None,
        "border_contribution_percentage": _number(border.border_contribution_percentage) if border else None,
        "border_ratio": _number(border.border_ratio) if border else None,
        "reliability_warnings": list(border.insufficient_evidence_reasons) if border else [],
        "profile_warnings": list(profile.warnings),
        "detected_characteristics": [
            {"finding_id": finding.finding_id, "description": finding.description,
             "evidence": finding.evidence, "severity": finding.severity}
            for finding in findings
        ],
        "legacy_finding_ids": [
            finding.finding_id for finding in findings
            if finding.finding_id == "high_saturation_or_clipping"
        ],
        "endpoint_sample_count": endpoint.sample_count if endpoint else None,
    }


def analyze_one(
    path: Path,
    *,
    loader: Callable[..., ImageLoadResult] | None = None,
    profiler: Callable[..., ImageProfileResult] | None = None,
) -> tuple[dict[str, Any], dict[str, str] | None, ImageProfileResult | None]:
    """Load and profile one source independently of its enclosing class folder."""
    loader = loader or load_image
    profiler = profiler or profile_image
    row: dict[str, Any] = {
        "filename": path.name,
        "load_status": "failed",
        "profile_status": "not_attempted",
        "load_time_seconds": None,
        "profile_time_seconds": None,
    }

    started = time.perf_counter()
    try:
        loaded = loader(path)
    except Exception as error:
        row["load_time_seconds"] = time.perf_counter() - started
        return row, {"filename": path.name, "stage": "load", "error": f"{type(error).__name__}: {error}"}, None
    row["load_time_seconds"] = time.perf_counter() - started
    if not loaded.success:
        message = loaded.error or f"Loader returned status {loaded.status!r}."
        return row, {"filename": path.name, "stage": "load", "error": message}, None

    row["load_status"] = "success"
    row["profile_status"] = "failed"
    started = time.perf_counter()
    try:
        profile = profiler(loaded)
    except Exception as error:
        row["profile_time_seconds"] = time.perf_counter() - started
        return row, {"filename": path.name, "stage": "profile", "error": f"{type(error).__name__}: {error}"}, None
    row["profile_time_seconds"] = time.perf_counter() - started
    row["profile_status"] = "success"
    row.update(_measurements(profile))
    return row, None, profile


def _per_image_statistics(rows: list[dict[str, Any]]) -> dict[str, dict[str, int | float | None]]:
    result = {}
    for metric in PER_IMAGE_METRICS:
        values = [float(row[metric]) for row in rows if row.get(metric) is not None]
        if not values:
            result[metric] = {
                "mean": None, "median": None, "minimum": None, "maximum": None,
                "available_image_count": 0,
            }
            continue
        result[metric] = {
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "minimum": min(values),
            "maximum": max(values),
            "available_image_count": len(values),
        }
    return result


def _pooled_statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    endpoint_rows = [row for row in rows if row.get("endpoint_sample_count") is not None]
    total_samples = sum(int(row["endpoint_sample_count"]) for row in endpoint_rows)
    minimum_count = sum(int(row["minimum_endpoint_pixel_count"]) for row in endpoint_rows)
    maximum_count = sum(int(row["maximum_endpoint_pixel_count"]) for row in endpoint_rows)
    total_endpoints = sum(int(row["total_endpoint_pixel_count"]) for row in endpoint_rows)
    border_rows = [row for row in rows if row.get("border_minimum_intensity_pixel_count") is not None]
    pooled_border_minimum = sum(int(row["border_minimum_intensity_pixel_count"]) for row in border_rows)
    pooled_minimum = sum(int(row["minimum_endpoint_pixel_count"]) for row in border_rows)

    def percentage(count: int, denominator: int) -> float | None:
        return 100.0 * count / denominator if denominator else None

    return {
        "profiled_image_count_with_endpoint_data": len(endpoint_rows),
        "endpoint_sample_count": total_samples,
        "minimum_endpoint_pixel_count": minimum_count,
        "minimum_endpoint_pixel_percentage": percentage(minimum_count, total_samples),
        "maximum_endpoint_pixel_count": maximum_count,
        "maximum_endpoint_pixel_percentage": percentage(maximum_count, total_samples),
        "total_endpoint_pixel_count": total_endpoints,
        "total_endpoint_pixel_percentage": percentage(total_endpoints, total_samples),
        "images_with_border_data": len(border_rows),
        "border_minimum_intensity_pixel_count": pooled_border_minimum,
        "minimum_endpoint_pixel_count_for_border_pool": pooled_minimum,
        "border_contribution_percentage": percentage(pooled_border_minimum, pooled_minimum),
    }


def summarize_class(rows: list[dict[str, Any]], discovered_count: int) -> dict[str, Any]:
    profiled = [row for row in rows if row["profile_status"] == "success"]
    return {
        "total_image_count": discovered_count,
        "successful_load_count": sum(row["load_status"] == "success" for row in rows),
        "successful_profile_count": len(profiled),
        "load_failure_count": sum(row["load_status"] != "success" for row in rows),
        "profiling_failure_count": sum(
            row["load_status"] == "success" and row["profile_status"] == "failed"
            for row in rows
        ),
        "failure_count": sum(row["profile_status"] != "success" for row in rows),
        "per_image_statistics": _per_image_statistics(profiled),
        "pooled_pixel_statistics": _pooled_statistics(profiled),
    }


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(row[key], ensure_ascii=False, allow_nan=False)
                if isinstance(row.get(key), (list, dict)) else row.get(key)
                for key in fields
            })


def run_validation(
    dataset_root: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    loader: Callable[..., ImageLoadResult] | None = None,
    profiler: Callable[..., ImageProfileResult] | None = None,
) -> dict[str, Any]:
    """Validate every file in dynamically discovered class subdirectories."""
    run_started = time.perf_counter()
    dataset_root, output_dir = Path(dataset_root), Path(output_dir)
    discovered = discover_images(dataset_root)
    paths = [path for members in discovered.values() for path in members]
    hashes_before = {path: _source_digest(path) for path in paths}
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    profiles: dict[str, ImageProfileResult] = {}

    for class_name, members in discovered.items():
        for path in members:
            row, error, profile = analyze_one(path, loader=loader, profiler=profiler)
            # Attach the folder label only after the production APIs return.
            row["class_label"] = class_name
            rows.append(row)
            if error is not None:
                error["class_label"] = class_name
                errors.append(error)
            if profile is not None:
                profiles[str(path)] = profile

    hashes_after = {path: _source_digest(path) for path in paths}
    known_hashes = all(hashes_before[path] is not None and hashes_after[path] is not None for path in paths)
    source_integrity_verified = (
        all(hashes_before[path] == hashes_after[path] for path in paths) if known_hashes else None
    )
    if source_integrity_verified is False:
        errors.append({"class_label": "", "filename": "", "stage": "source_integrity",
                       "error": "One or more source image hashes changed during validation."})

    rows_by_class = {
        class_name: [row for row in rows if row["class_label"] == class_name]
        for class_name in discovered
    }
    overall = summarize_class(rows, len(rows))
    per_class = {
        class_name: summarize_class(rows_by_class[class_name], len(members))
        for class_name, members in discovered.items()
    }
    profiled_rows = [row for row in rows if row["profile_status"] == "success"]
    profiled_objects = list(profiles.values())
    legacy_finding_count = sum(
        "high_saturation_or_clipping" in row.get("legacy_finding_ids", [])
        for row in profiled_rows
    )
    insufficient_rows = [row for row in profiled_rows if row.get("reliability_warnings")]
    summary = {
        "dataset_root": str(dataset_root),
        "class_directory_count": len(discovered),
        "total_image_count": len(rows),
        "successful_load_count": sum(row["load_status"] == "success" for row in rows),
        "successful_profile_count": len(profiled_rows),
        "load_failure_count": sum(row["load_status"] != "success" for row in rows),
        "profiling_failure_count": sum(
            row["load_status"] == "success" and row["profile_status"] == "failed"
            for row in rows
        ),
        "failure_count": sum(row["profile_status"] != "success" for row in rows),
        "execution_time_seconds": None,
        "source_integrity_verified": source_integrity_verified,
        "default_border_ratio": ImageProfilerConfig().border_ratio,
        "per_class": per_class,
        "overall": overall,
        "backward_compatibility": {
            "legacy_quality_field_available": "high_saturation_or_clipping" in ImageQualityIndicators.__dataclass_fields__,
            "legacy_finding_id": "high_saturation_or_clipping",
            "legacy_finding_image_count": legacy_finding_count,
            "endpoint_measurements_populated_count": sum(profile.endpoint_statistics is not None for profile in profiled_objects),
            "border_analysis_available_count": sum(profile.border_statistics is not None for profile in profiled_objects),
            "images_with_insufficient_evidence_warnings": len(insufficient_rows),
            "insufficient_evidence_files": [
                {"class_label": row["class_label"], "filename": row["filename"]}
                for row in insufficient_rows
            ],
        },
        "limitations": [
            "Class labels are used only to group report rows after image profiling.",
            "Per-image averages and pooled pixel statistics are separate summary sections.",
            "Endpoint values alone do not establish information loss.",
            "Border statistics are geometric heuristics, not segmentation; no transformations are applied.",
            "Undefined percentages are null when their denominator is zero.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    profiles_path = output_dir / "image_profiles.csv"
    summary_path = output_dir / "dataset_summary.json"
    errors_path = output_dir / "errors.csv"
    _write_csv(profiles_path, RESULT_FIELDS, rows)
    _write_csv(errors_path, ERROR_FIELDS, errors)
    summary["generated_files"] = {
        "image_profiles_csv": str(profiles_path),
        "dataset_summary_json": str(summary_path),
        "errors_csv": str(errors_path),
    }
    summary["execution_time_seconds"] = time.perf_counter() - run_started
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path, help="Dataset root containing one directory per class")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    summary = run_validation(args.dataset_root, args.output_dir)
    print(f"Classes: {summary['class_directory_count']}")
    print(f"Images: {summary['total_image_count']}; loaded: {summary['successful_load_count']}; "
          f"profiled: {summary['successful_profile_count']}; failures: {summary['failure_count']}")
    print(f"Profiling failures: {summary['profiling_failure_count']}")
    print(f"Execution time: {summary['execution_time_seconds']:.3f} seconds")
    print(f"Source integrity verified: {summary['source_integrity_verified']}")
    for name, path in summary["generated_files"].items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
