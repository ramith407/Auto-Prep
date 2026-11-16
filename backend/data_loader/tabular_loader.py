"""Load tabular files into a consistent result structure."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd

SUPPORTED_FORMATS = {".csv", ".xlsx", ".xls", ".json"}


@dataclass
class DatasetLoadResult:
    status: str
    file_name: str
    file_format: str
    source_type: str
    rows: int
    columns: int
    column_names: list
    data_types: dict
    memory_usage_mb: float
    data: Optional[pd.DataFrame] = None
    error: Optional[str] = None


def _excel_source(source: Any) -> Any:
    """Return a seekable workbook source, rewinding uploaded files."""
    if hasattr(source, "seek"):
        source.seek(0)
    return source


def get_excel_sheet_names(source: Any) -> list[str]:
    """List worksheet names from an XLS/XLSX path or uploaded file."""
    try:
        with pd.ExcelFile(_excel_source(source)) as workbook:
            return list(workbook.sheet_names)
    except Exception as error:
        raise ValueError(f"Could not read Excel workbook: {error}") from error


def detect_excel_header_row(
    source: Any, sheet_name: str | int = 0, scan_rows: int = 30
) -> int:
    """Suggest a zero-based header row from initial worksheet content.

    The heuristic favors rows with several non-empty, distinct cells and
    penalizes rows that look like sparse titles. Review the suggestion for
    ambiguous workbooks; callers can always supply a manual row.
    """
    try:
        preview = pd.read_excel(
            _excel_source(source), sheet_name=sheet_name, header=None,
            nrows=scan_rows,
        )
    except Exception as error:
        raise ValueError(f"Could not inspect Excel worksheet: {error}") from error

    if preview.empty:
        raise ValueError("The selected Excel worksheet is empty.")

    candidates: list[tuple[float, int]] = []
    for index, row in preview.iterrows():
        values = [value for value in row.tolist() if not pd.isna(value)]
        nonempty = len(values)
        unique = len({str(value).strip().casefold() for value in values})
        if nonempty < 2:
            continue
        # More populated and unique rows are likelier headers. The small
        # density term discourages title rows spanning only one cell.
        score = unique * 2 + nonempty + (unique / nonempty)
        candidates.append((score, int(index)))

    if not candidates:
        return 0
    return max(candidates, key=lambda item: (item[0], -item[1]))[1]


def read_json_dataset(source):
    """Read common JSON tabular structures."""
    if isinstance(source, (str, Path)):
        with open(source, "r", encoding="utf-8-sig") as file:
            content = json.load(file)
    else:
        source.seek(0)
        content = json.loads(source.read().decode("utf-8-sig"))

    if isinstance(content, list):
        return pd.json_normalize(content)
    if isinstance(content, dict):
        record_fields = [
            value for value in content.values()
            if isinstance(value, list) and all(isinstance(item, dict) for item in value)
        ]
        if len(record_fields) == 1:
            return pd.json_normalize(record_fields[0])
        if len(record_fields) > 1:
            raise ValueError("JSON contains multiple record arrays. Please provide an unambiguous tabular structure.")
        if content and all(isinstance(value, list) for value in content.values()):
            return pd.DataFrame(content)
        return pd.json_normalize([content])
    raise ValueError("Unsupported JSON structure.")


def _normalize_column_names(data: pd.DataFrame) -> list[str]:
    """Convert labels to strings and disambiguate collisions without dropping data.

    When distinct labels stringify to the same value (for example ``1`` and
    ``"1"``), the later column receives a visible ``[duplicate N]`` suffix.
    The DataFrame's values and dtypes are not modified.
    """
    normalized: list[str] = []
    used: set[str] = set()
    for label in data.columns:
        name = str(label)
        if name in used:
            duplicate_number = 2
            candidate = f"{name} [duplicate {duplicate_number}]"
            while candidate in used:
                duplicate_number += 1
                candidate = f"{name} [duplicate {duplicate_number}]"
            name = candidate
        used.add(name)
        normalized.append(name)

    data.columns = normalized
    return normalized


def load_tabular_dataset(
    source: Any, sheet_name: str | int = 0, header_row: int = 0
) -> DatasetLoadResult:
    """Load CSV, Excel, or JSON from a path or UploadedFile.

    ``header_row`` is a zero-based worksheet row index and defaults to zero
    for backwards compatibility. Entirely blank Excel rows and columns are
    removed after parsing; non-empty data is retained.
    """
    file_name = getattr(source, "name", str(source))
    source_type = "unknown"
    extension = "unknown"
    try:
        if isinstance(source, (str, Path)):
            file_path = Path(source)
            if not file_path.exists():
                raise FileNotFoundError(f"File not found: {file_path}")
            if not file_path.is_file():
                raise ValueError("Provided path is not a file.")
            extension, file_name, source_type = file_path.suffix.lower(), file_path.name, "local"
            load_source = file_path
        elif hasattr(source, "read") and hasattr(source, "name"):
            file_name = Path(source.name).name
            extension, source_type = Path(file_name).suffix.lower(), "upload"
            load_source = source
        else:
            raise TypeError("Source must be a file path or uploaded file.")

        if extension not in SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format: {extension}. Supported formats: {SUPPORTED_FORMATS}")

        if extension == ".csv":
            if hasattr(load_source, "seek"):
                load_source.seek(0)
            data = pd.read_csv(load_source)
        elif extension in {".xlsx", ".xls"}:
            if isinstance(header_row, bool) or not isinstance(header_row, int) or header_row < 0:
                raise ValueError("Header row must be a non-negative integer (zero-based).")
            try:
                data = pd.read_excel(
                    _excel_source(load_source), sheet_name=sheet_name, header=header_row
                )
            except ValueError as error:
                raise ValueError(f"Could not load Excel worksheet/header row: {error}") from error
            data = data.dropna(axis=0, how="all").dropna(axis=1, how="all")
        else:
            data = read_json_dataset(load_source)

        if data.empty or len(data.columns) == 0:
            raise ValueError("The selected dataset or worksheet is empty.")

        column_names = _normalize_column_names(data)

        memory_usage = data.memory_usage(deep=True).sum() / (1024 ** 2)
        return DatasetLoadResult(
            status="success", file_name=file_name, file_format=extension,
            source_type=source_type, rows=len(data), columns=len(data.columns),
            column_names=column_names,
            data_types={str(col): str(dtype) for col, dtype in data.dtypes.items()},
            memory_usage_mb=round(memory_usage, 4), data=data,
        )
    except Exception as error:
        return DatasetLoadResult(
            status="error", file_name=Path(str(file_name)).name,
            file_format=extension, source_type=source_type, rows=0, columns=0,
            column_names=[], data_types={}, memory_usage_mb=0.0, error=str(error),
        )
