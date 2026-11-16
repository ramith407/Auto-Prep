"""Automated coverage for tabular loading and Excel header handling."""

from io import BytesIO

import pandas as pd
from openpyxl import Workbook

from backend.data_loader.tabular_loader import (
    detect_excel_header_row,
    load_tabular_dataset,
)


class UploadedBytes(BytesIO):
    def __init__(self, content: bytes, name: str):
        super().__init__(content)
        self.name = name


def workbook_bytes(sheets: dict[str, list[list[object]]]) -> bytes:
    workbook = Workbook()
    first = True
    for name, rows in sheets.items():
        worksheet = workbook.active if first else workbook.create_sheet()
        first = False
        worksheet.title = name
        for row in rows:
            worksheet.append(row)
    buffer = BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def test_csv_upload():
    upload = UploadedBytes(b"x,y\n1,2\n", "sample.csv")
    result = load_tabular_dataset(upload)
    assert result.status == "success"
    assert result.data.iloc[0].tolist() == [1, 2]


def test_json_upload():
    upload = UploadedBytes(b'[{"x":1,"y":"a"}]', "sample.json")
    result = load_tabular_dataset(upload)
    assert result.status == "success"
    assert result.column_names == ["x", "y"]


def test_excel_header_row_zero_upload():
    content = workbook_bytes({"Data": [["Name", "Value"], ["a", 2]]})
    result = load_tabular_dataset(UploadedBytes(content, "sample.xlsx"))
    assert result.status == "success"
    assert result.column_names == ["Name", "Value"]


def test_excel_header_row_four_detection_and_load():
    columns = ["Project Name", "Task Name", "Assigned to", "Start Date", "Days Required", "End Date", "Progress"]
    content = workbook_bytes({"Projects": [
        ["Excel Sample Data"], [], ["Project Management Data"], [], columns,
        ["Project A", "Planning", "Alex", "2026-01-01", 3, "2026-01-04", 0.5],
    ]})
    upload = UploadedBytes(content, "projects.xlsx")
    assert detect_excel_header_row(upload, "Projects") == 4
    result = load_tabular_dataset(upload, sheet_name="Projects", header_row=4)
    assert result.status == "success"
    assert result.column_names == columns
    assert len(result.data) == 1
    assert "Excel Sample Data" not in result.data.astype(str).values


def test_excel_multiple_sheets_and_local_path(tmp_path):
    content = workbook_bytes({"First": [["a"], [1]], "Second": [["b"], [2]]})
    path = tmp_path / "multi.xlsx"
    path.write_bytes(content)
    result = load_tabular_dataset(path, sheet_name="Second")
    assert result.status == "success"
    assert result.column_names == ["b"]
    assert result.source_type == "local"


def test_invalid_sheet_selection():
    content = workbook_bytes({"Data": [["a"], [1]]})
    result = load_tabular_dataset(UploadedBytes(content, "sample.xlsx"), sheet_name="Missing")
    assert result.status == "error"
    assert result.error


def test_invalid_header_row():
    content = workbook_bytes({"Data": [["a"], [1]]})
    result = load_tabular_dataset(UploadedBytes(content, "sample.xlsx"), header_row=-1)
    assert result.status == "error"
    assert "non-negative" in result.error


def test_empty_worksheet():
    content = workbook_bytes({"Empty": []})
    result = load_tabular_dataset(UploadedBytes(content, "empty.xlsx"))
    assert result.status == "error"


def test_empty_columns_removed_without_losing_mixed_data():
    content = workbook_bytes({"Data": [["name", "unused", "value"], ["A", None, 1], ["B", None, "two"]]})
    result = load_tabular_dataset(UploadedBytes(content, "mixed.xlsx"))
    assert result.status == "success"
    assert result.column_names == ["name", "value"]
    assert result.data["value"].tolist() == [1, "two"]


def test_mixed_type_column_labels_normalized_without_changing_values_or_dtypes(monkeypatch):
    frame = pd.DataFrame([[7, "x"], [8, "y"]])
    frame.columns = [1, "name"]
    original_values = frame.copy(deep=True)
    original_dtypes = frame.dtypes.copy()
    monkeypatch.setattr(pd, "read_csv", lambda *_args, **_kwargs: frame)

    result = load_tabular_dataset(UploadedBytes(b"ignored", "mixed.csv"))

    assert result.status == "success"
    assert result.column_names == ["1", "name"]
    assert result.data.columns.tolist() == result.column_names
    assert result.data_types == {
        "1": str(original_dtypes.iloc[0]),
        "name": str(original_dtypes.iloc[1]),
    }
    pd.testing.assert_frame_equal(result.data, original_values.set_axis(["1", "name"], axis=1))
    assert result.data.dtypes.tolist() == original_dtypes.tolist()


def test_duplicate_names_after_string_normalization_are_disambiguated(monkeypatch):
    frame = pd.DataFrame([[10, 20, 30], [11, 21, 31]])
    frame.columns = [1, "1", "value"]
    monkeypatch.setattr(pd, "read_csv", lambda *_args, **_kwargs: frame)

    result = load_tabular_dataset(UploadedBytes(b"ignored", "duplicate.csv"))

    assert result.status == "success"
    assert result.column_names == ["1", "1 [duplicate 2]", "value"]
    assert result.columns == 3
    assert result.data.iloc[0].tolist() == [10, 20, 30]
    assert len(set(result.data.columns)) == 3
    assert list(result.data_types) == result.column_names
