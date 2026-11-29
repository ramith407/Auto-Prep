"""Bounded, lossless ZIP export helpers for image batches."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath
import re
from tempfile import SpooledTemporaryFile
from typing import Iterable
import zipfile

from dashboard.components.image_upload import encode_processed_png
from dashboard.image_batch_workflow import ImageBatchItemResult


DEFAULT_MAX_BATCH_ZIP_BYTES = 256 * 1024 * 1024
_SPOOL_MEMORY_BYTES = 8 * 1024 * 1024
_WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


@dataclass
class ImageBatchExportResult:
    """Archive data plus per-image include, exclusion, and encoding outcomes."""

    archive_bytes: bytes | None
    included: list[dict[str, str]] = field(default_factory=list)
    excluded: list[dict[str, str]] = field(default_factory=list)
    failures: list[dict[str, str]] = field(default_factory=list)
    archive_error: str | None = None


def safe_batch_archive_name(filename: str, index: int) -> str:
    """Create deterministic basename-only PNG names safe for ZIP consumers."""
    normalized = str(filename or "").replace("\\", "/")
    basename = PurePosixPath(normalized).name
    stem = PurePosixPath(basename).stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip(" ._")
    if not safe_stem:
        safe_stem = "image"
    if safe_stem.upper() in _WINDOWS_RESERVED_NAMES:
        safe_stem = f"image_{safe_stem.lower()}"
    safe_stem = safe_stem[:100].rstrip(" ._") or "image"
    return f"{index:04d}_{safe_stem}_processed.png"


def _export_eligibility(item: ImageBatchItemResult) -> str | None:
    result = item.preprocessing_result
    if item.status == "no_operations_executed":
        return "no successful transformation was executed"
    if result is None:
        return "no preprocessing result is available"
    if item.status not in {"processed", "processed_with_review"}:
        return f"status is {item.status}; only completed preprocessing can be exported"
    if result.status != "success":
        return f"preprocessing status is {result.status}"
    if result.operation_counts.get("failed", 0) or result.failed_operations:
        return "one or more approved operations failed"
    executed = result.operation_counts.get("executed", 0)
    if executed <= 0 or not result.transformation_history:
        return "no successful transformation was executed"
    if executed != len(result.transformation_history):
        return "executed count does not match successful transformation history"
    return None


def build_image_batch_zip(
    items: Iterable[ImageBatchItemResult],
    *,
    max_zip_bytes: int = DEFAULT_MAX_BATCH_ZIP_BYTES,
) -> ImageBatchExportResult:
    """Encode eligible images independently and create a bounded ZIP archive.

    PNG payloads are already compressed, so ZIP_STORED keeps size accounting
    predictable. A spooled file bounds in-memory archive construction; the
    final bytes remain bounded for Streamlit's download interface.
    """
    if isinstance(max_zip_bytes, bool) or not isinstance(max_zip_bytes, int) or max_zip_bytes < 1:
        raise ValueError("max_zip_bytes must be a positive integer")
    export = ImageBatchExportResult(archive_bytes=None)
    entries = list(items)
    if not entries:
        return export

    included_items: list[ImageBatchItemResult] = []
    # End-of-central-directory record is written once after all members.
    estimated_size = 22
    archive_name_seen: set[str] = set()
    current_item: ImageBatchItemResult | None = None
    try:
        with SpooledTemporaryFile(max_size=_SPOOL_MEMORY_BYTES, mode="w+b") as archive_file:
            with zipfile.ZipFile(archive_file, mode="w", compression=zipfile.ZIP_STORED) as archive:
                for index, item in enumerate(entries, start=1):
                    item.export_error = None
                    reason = _export_eligibility(item)
                    if reason:
                        item.export_status = "excluded"
                        export.excluded.append({"filename": item.filename, "reason": reason})
                        continue
                    assert item.preprocessing_result is not None
                    archive_name = safe_batch_archive_name(item.filename, index)
                    if archive_name.casefold() in archive_name_seen:
                        archive_name = safe_batch_archive_name(
                            f"{item.filename}_{index}", index + len(entries)
                        )
                    archive_name_seen.add(archive_name.casefold())
                    try:
                        payload = encode_processed_png(item.preprocessing_result.image)
                    except Exception as error:
                        item.export_status = "export_failed"
                        item.export_error = f"{type(error).__name__}: {error}"
                        export.failures.append({"filename": item.filename, "reason": item.export_error})
                        continue

                    name_bytes_length = len(archive_name.encode("utf-8"))
                    # ZIP_STORED has fixed local and central headers; reserve
                    # both when checking the bounded output size.
                    member_size = len(payload) + 76 + 2 * name_bytes_length
                    if estimated_size + member_size > max_zip_bytes:
                        item.export_status = "excluded"
                        reason = f"adding this image would exceed the {max_zip_bytes}-byte ZIP limit"
                        export.excluded.append({"filename": item.filename, "reason": reason})
                        continue
                    current_item = item
                    archive.writestr(archive_name, payload)
                    current_item = None
                    estimated_size += member_size
                    item.export_status = "exported"
                    included_items.append(item)
                    export.included.append({"filename": item.filename, "archive_name": archive_name})
                    del payload

            if included_items:
                archive_size = archive_file.tell()
                if archive_size > max_zip_bytes:
                    raise ValueError(f"ZIP size {archive_size} exceeds configured limit {max_zip_bytes}")
                archive_file.seek(0)
                export.archive_bytes = archive_file.read(max_zip_bytes + 1)
    except Exception as error:
        export.archive_bytes = None
        export.archive_error = f"{type(error).__name__}: {error}"
        for item in included_items:
            item.export_status = "export_failed"
            item.export_error = export.archive_error
            export.failures.append({"filename": item.filename, "reason": export.archive_error})
        if current_item is not None and current_item not in included_items:
            current_item.export_status = "export_failed"
            current_item.export_error = export.archive_error
            export.failures.append({"filename": current_item.filename, "reason": export.archive_error})
        export.included.clear()
    return export
