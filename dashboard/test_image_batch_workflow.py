"""Regression tests for explicit, batch-scoped image policy approval."""

from io import BytesIO
import zipfile

import numpy as np
from PIL import Image
from pathlib import Path
from streamlit.testing.v1 import AppTest

from backend.policy_engine.image_policy import ImagePolicyConfig
from dashboard.image_batch_export import build_image_batch_zip, safe_batch_archive_name
from dashboard.image_batch_workflow import (
    process_image_batch,
    sync_image_batch_selection,
    sync_image_batch_signature,
)


def _png(array: np.ndarray) -> bytes:
    stream = BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return stream.getvalue()


def test_batch_allowlist_executes_only_recommended_approved_operations_and_measures():
    source = np.tile(np.arange(100, 121, dtype=np.uint8), (24, 1))
    encoded = _png(source)
    source_stream = BytesIO(encoded)
    source_stream.seek(3)
    result = process_image_batch(
        [("low-contrast.png", source_stream)],
        policy_config=ImagePolicyConfig(),
        approved_operations=["clahe"],
    )

    assert (result.total, result.succeeded, result.needs_review, result.failed) == (1, 1, 0, 0)
    item = result.items[0]
    assert item.status == "processed"
    assert item.profile_result is not None and item.policy_result is not None
    assert item.preprocessing_result is not None and item.impact_result is not None
    assert item.approved_recommendation_ids == ["image:clahe"]
    assert item.preprocessing_result.operation_counts["executed"] == 1
    assert [record.recommendation_id for record in item.preprocessing_result.transformation_history] == ["image:clahe"]
    assert item.impact_result.transformation_accounting.executed == 1
    assert item.load_result is None
    assert source_stream.getvalue() == encoded
    assert source_stream.tell() == 3


def test_unselected_recommendation_is_held_for_review_without_execution():
    source = np.tile(np.arange(100, 121, dtype=np.uint8), (24, 1))
    result = process_image_batch(
        [("needs-review.png", BytesIO(_png(source)))],
        policy_config=ImagePolicyConfig(),
        approved_operations=[],
    )
    item = result.items[0]
    assert item.status == "needs_review"
    assert item.preprocessing_result.operation_counts["executed"] == 0
    assert item.review_reasons == ["clahe: not included in the approved batch policy"]


def test_batch_isolates_bad_files_and_preserves_review_reasons():
    source = np.tile(np.arange(100, 121, dtype=np.uint8), (24, 1))
    result = process_image_batch(
        [("bad.png", BytesIO(b"not an image")), ("good.png", BytesIO(_png(source)))],
        policy_config=ImagePolicyConfig(),
        approved_operations=["clahe"],
    )
    assert result.total == 2
    assert result.failed == 1
    assert result.succeeded == 1
    assert result.items[0].error


def test_batch_rejects_unknown_operation_names():
    try:
        process_image_batch(
            [], policy_config=ImagePolicyConfig(), approved_operations=["custom_filter"]
        )
    except ValueError as error:
        assert "custom_filter" in str(error)
    else:
        raise AssertionError("unknown operation should be rejected")


def test_dashboard_exposes_multiple_image_upload_and_explicit_batch_run():
    entrypoint = Path(__file__).resolve().parents[1] / "main.py"
    app = AppTest.from_file(entrypoint, default_timeout=30).run()
    assert not app.exception
    uploader = next(item for item in app.get("file_uploader") if item.key == "image_batch_upload")
    assert uploader.accept_multiple_files is True
    app = uploader.upload("batch.png", _png(np.zeros((8, 8), dtype=np.uint8)), "image/png").run()
    assert not app.exception
    assert any(item.key and item.key.startswith("image_batch_run_") for item in app.button)


def test_partial_preprocessing_failure_has_distinct_status_and_preserves_successes():
    source = np.tile(np.arange(100, 121, dtype=np.uint8), (24, 1))
    result = process_image_batch(
        [("partial.png", BytesIO(_png(source)))],
        policy_config=ImagePolicyConfig(
            resize_target_size=(20, 20), resize_interpolation="invalid-interpolation"
        ),
        approved_operations=["clahe", "resizing"],
    )
    item = result.items[0]
    assert item.status == "partial_failure"
    assert item.preprocessing_result.status == "partial_failure"
    assert len(item.preprocessing_result.transformation_history) == 1
    assert item.preprocessing_result.operation_counts["failed"] == 1


def test_no_operation_images_are_not_counted_as_processed_or_exported():
    source = np.indices((16, 16)).sum(axis=0).astype(np.uint8) % 2 * 255
    result = process_image_batch(
        [("constant.png", BytesIO(_png(source)))],
        policy_config=ImagePolicyConfig(), approved_operations=["clahe"],
    )
    item = result.items[0]
    assert item.status == "no_operations_executed"
    export = build_image_batch_zip(result.items)
    assert export.archive_bytes is None
    assert export.excluded[0]["filename"] == "constant.png"
    assert "no successful transformation" in export.excluded[0]["reason"]


def test_processed_with_review_keeps_completed_output_exportable():
    source = np.tile(np.arange(100, 121, dtype=np.uint8), (24, 1))
    result = process_image_batch(
        [("review.png", BytesIO(_png(source)))],
        policy_config=ImagePolicyConfig(resize_target_size=(20, 20)),
        approved_operations=["clahe"],
    )
    item = result.items[0]
    assert item.status == "processed_with_review"
    assert item.review_reasons
    export = build_image_batch_zip(result.items)
    assert len(export.included) == 1
    assert export.archive_bytes


def test_failed_images_are_excluded_from_zip_even_if_partial_result_exists():
    source = np.tile(np.arange(100, 121, dtype=np.uint8), (24, 1))
    result = process_image_batch(
        [("bad-op.png", BytesIO(_png(source)))],
        policy_config=ImagePolicyConfig(resize_target_size=(20, 20), resize_interpolation="invalid"),
        approved_operations=["resizing"],
    )
    item = result.items[0]
    assert item.status == "failed"
    assert item.preprocessing_result is not None
    export = build_image_batch_zip(result.items)
    assert export.archive_bytes is None
    assert not export.included
    assert "status is failed" in export.excluded[0]["reason"]


def test_float32_export_failure_does_not_abort_other_image_exports():
    values = np.tile(np.arange(80, 120, dtype=np.uint8), (24, 1))
    normal_result = process_image_batch(
        [("normal.png", BytesIO(_png(values)))],
        policy_config=ImagePolicyConfig(normalization_output_range=(0.0, 1.0)),
        approved_operations=["intensity_normalization"],
    )
    float_item = normal_result.items[0]
    assert float_item.preprocessing_result.image.dtype == np.float32
    rgb = np.repeat(values[..., None], 3, axis=2)
    good_result = process_image_batch(
        [("good.png", BytesIO(_png(rgb)))],
        policy_config=ImagePolicyConfig(), approved_operations=["clahe"],
    )
    export = build_image_batch_zip([float_item, good_result.items[0]])
    assert export.archive_bytes
    assert [item["filename"] for item in export.included] == ["good.png"]
    assert [item["filename"] for item in export.failures] == ["normal.png"]
    assert float_item.export_status == "export_failed"


def test_export_filename_sanitization_and_duplicates_are_deterministic():
    names = [
        safe_batch_archive_name("../same.png", 1),
        safe_batch_archive_name("..\\same.jpg", 2),
        safe_batch_archive_name("", 3),
        safe_batch_archive_name("folder/odd name:*?.jpeg", 4),
        safe_batch_archive_name("same.jpeg", 5),
    ]
    assert len(names) == len(set(names))
    assert all("/" not in name and "\\" not in name for name in names)
    assert names[0].startswith("0001_same_")
    assert names[2] == "0003_image_processed.png"
    assert ":" not in names[3] and "?" not in names[3] and "*" not in names[3]


def test_zip_has_unique_basename_entries_for_duplicate_upload_names():
    pixels = np.tile(np.arange(100, 121, dtype=np.uint8), (24, 1))
    result = process_image_batch(
        [("same.png", BytesIO(_png(pixels))), ("same.png", BytesIO(_png(pixels)))],
        policy_config=ImagePolicyConfig(), approved_operations=["clahe"],
    )
    export = build_image_batch_zip(result.items)
    with zipfile.ZipFile(BytesIO(export.archive_bytes)) as archive:
        names = archive.namelist()
    assert len(names) == 2
    assert len(set(names)) == 2
    assert all("/" not in name and "\\" not in name for name in names)


def test_empty_batch_is_a_valid_empty_result():
    result = process_image_batch([], policy_config=ImagePolicyConfig(), approved_operations=[])
    assert (result.total, result.succeeded, result.needs_review, result.failed) == (0, 0, 0, 0)
    assert result.items == []


def test_batch_selection_clear_reselect_and_allowlist_changes_invalidate_results():
    state = {"image_batch_result": object(), "image_batch_export_result": object()}
    identity = (("one.png", "digest"),)
    generation = sync_image_batch_selection(state, identity)
    state["image_batch_result"] = object()
    state["image_batch_signature"] = "old-settings"
    assert sync_image_batch_selection(state, identity) == generation
    sync_image_batch_selection(state, None)
    assert "image_batch_result" not in state
    assert "image_batch_export_result" not in state
    assert "image_batch_signature" not in state
    assert state["image_batch_identity"] is None
    next_generation = sync_image_batch_selection(state, identity)
    assert next_generation > generation
    state["image_batch_result"] = object()
    assert sync_image_batch_signature(state, "new-allowlist") is True
    assert "image_batch_result" not in state
    assert sync_image_batch_signature(state, "new-allowlist") is False


def test_preflight_preserves_upload_stream_position_and_mixed_images():
    gray = np.tile(np.arange(100, 121, dtype=np.uint8), (24, 1))
    rgb = np.repeat(gray[:12, :10, None], 3, axis=2)
    first, second = BytesIO(_png(gray)), BytesIO(_png(rgb))
    first.seek(4)
    second.seek(7)
    result = process_image_batch(
        [("gray.png", first), ("rgb.png", second)],
        policy_config=ImagePolicyConfig(), approved_operations=["clahe"],
    )
    assert first.tell() == 4 and second.tell() == 7
    assert result.items[0].profile_result.basic_properties.array_shape == gray.shape
    assert result.items[1].profile_result.basic_properties.array_shape == rgb.shape
    assert result.items[0].preprocessing_result.image.shape == gray.shape
    assert result.items[1].preprocessing_result.image.shape == rgb.shape


def test_batch_count_and_aggregate_size_limits_reject_before_decoding(monkeypatch):
    from dashboard import image_batch_workflow

    def should_not_decode(_source):
        raise AssertionError("limit checks must precede decoding")

    monkeypatch.setattr(image_batch_workflow, "load_image", should_not_decode)
    try:
        process_image_batch(
            [("one.png", b"1"), ("two.png", b"2")],
            policy_config=ImagePolicyConfig(), approved_operations=[], max_images=1,
        )
    except ValueError as error:
        assert "maximum is 1" in str(error)
    else:
        raise AssertionError("image count limit was not enforced")
    try:
        process_image_batch(
            [("one.png", b"1234")], policy_config=ImagePolicyConfig(),
            approved_operations=[], max_total_encoded_bytes=3,
        )
    except ValueError as error:
        assert "No images were decoded" in str(error)
    else:
        raise AssertionError("aggregate encoded-size limit was not enforced")


def test_zip_size_limit_excludes_items_and_reports_reason():
    pixels = np.tile(np.arange(100, 121, dtype=np.uint8), (24, 1))
    result = process_image_batch(
        [("large.png", BytesIO(_png(pixels)))],
        policy_config=ImagePolicyConfig(), approved_operations=["clahe"],
    )
    export = build_image_batch_zip(result.items, max_zip_bytes=1)
    assert export.archive_bytes is None
    assert not export.included
    assert "ZIP limit" in export.excluded[0]["reason"]


def test_zip_creation_failure_is_reported_and_marks_each_export_failed(monkeypatch):
    pixels = np.tile(np.arange(100, 121, dtype=np.uint8), (24, 1))
    result = process_image_batch(
        [("image.png", BytesIO(_png(pixels)))],
        policy_config=ImagePolicyConfig(), approved_operations=["clahe"],
    )

    def fail_writing(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(zipfile.ZipFile, "writestr", fail_writing)
    export = build_image_batch_zip(result.items)
    assert export.archive_bytes is None
    assert "disk full" in export.archive_error
    assert result.items[0].export_status == "export_failed"


def test_dashboard_batch_reruns_do_not_reprocess_and_clear_selection_resets(monkeypatch):
    from dashboard import image_app

    calls = []
    original = image_app.process_image_batch

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(image_app, "process_image_batch", counted)
    entrypoint = Path(__file__).resolve().parents[1] / "main.py"
    app = AppTest.from_file(entrypoint, default_timeout=30).run()
    uploader = next(item for item in app.get("file_uploader") if item.key == "image_batch_upload")
    pixels = np.tile(np.arange(100, 121, dtype=np.uint8), (24, 1))
    app = uploader.upload("rerun.png", _png(pixels), "image/png").run()
    run = next(item for item in app.button if item.key.startswith("image_batch_run_"))
    app = run.click().run()
    assert len(calls) == 1
    assert "image_batch_result" in app.session_state
    app = app.run()
    assert len(calls) == 1
    uploader = next(item for item in app.get("file_uploader") if item.key == "image_batch_upload")
    app = uploader.clear().run()
    assert "image_batch_result" not in app.session_state
    assert "image_batch_identity" not in app.session_state or app.session_state["image_batch_identity"] is None
    uploader = next(item for item in app.get("file_uploader") if item.key == "image_batch_upload")
    app = uploader.upload("rerun.png", _png(pixels), "image/png").run()
    assert "image_batch_result" not in app.session_state
    assert len(calls) == 1
