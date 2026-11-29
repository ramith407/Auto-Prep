"""Image dashboard helpers, isolated state, export, and explicit execution tests."""

from dataclasses import asdict
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from backend.data_loader.image_loader import load_image
from backend.policy_engine.image_policy import ImagePolicyConfig, generate_image_policy
from backend.profiler.image_profiler import profile_image
from dashboard.components.image_impact import image_impact_display_data
from dashboard.components.image_profile import image_profile_display_data
from dashboard.components.image_recommendations import (
    approved_image_recommendation_ids,
    decision_signature,
    image_policy_config_signature,
    image_recommendation_display_data,
    policy_with_decisions,
    recommendation_decision_key,
)
from dashboard.components.image_upload import (
    display_only_image,
    encode_processed_png,
    image_file_identity,
    processed_png_filename,
)
from dashboard.image_workflow import execute_image_workflow
from dashboard.state import (
    reset_image_analysis,
    sync_image_approval_signature,
    sync_image_policy_signature,
    sync_image_profile_signature,
    sync_image_upload_identity,
)


def png_bytes(array, mode=None):
    stream = BytesIO()
    Image.fromarray(array, mode=mode).save(stream, format="PNG")
    return stream.getvalue()


class FakeUpload(BytesIO):
    def __init__(self, payload, name="scan.png"):
        super().__init__(payload)
        self.name = name


def load_pixels(array):
    raw = png_bytes(array)
    result = load_image(BytesIO(raw))
    assert result.success
    return result


def test_upload_identity_and_loader_handle_success_and_corrupt_uploads():
    content = png_bytes(np.array([[1, 2], [3, 4]], dtype=np.uint8))
    upload = FakeUpload(content, "xray.png")
    original_position = upload.tell()
    identity = image_file_identity(upload)
    result = load_image(upload)
    assert identity is not None and identity[0] == "xray.png" and len(identity[1]) == 64
    assert result.success
    assert result.image.shape == (2, 2)
    assert upload.tell() == original_position
    assert image_file_identity(FakeUpload(content + b"changed", "xray.png")) != identity
    assert image_file_identity(FakeUpload(content, "other.png")) != identity
    corrupt = load_image(FakeUpload(b"not an image", "bad.jpg"))
    assert not corrupt.success
    assert corrupt.error
    with pytest.raises(ValueError, match="non-empty"):
        display_only_image(np.empty((0, 2), dtype=np.uint8))


def test_display_only_scaling_preserves_source_values_and_uses_actual_float_range():
    pixels16 = np.array([[1000, 2000], [4000, 5000]], dtype=np.uint16)
    before = pixels16.copy()
    display16, note16 = display_only_image(pixels16)
    assert display16.dtype == np.uint8
    assert display16.min() == 0 and display16.max() == 255
    assert "Display-only" in note16
    np.testing.assert_array_equal(pixels16, before)

    floating = np.array([[2.0, 3.0], [4.0, 6.0]], dtype=np.float32)
    display_float, note_float = display_only_image(floating, intensity_range=(2.0, 6.0))
    assert display_float[0, 0] == 0 and display_float[-1, -1] == 255
    assert "[2, 6]" in note_float
    np.testing.assert_array_equal(floating, [[2, 3], [4, 6]])


def test_profile_and_recommendation_rendering_data_are_plain_and_stable():
    source = load_pixels(np.tile(np.arange(20, 31, dtype=np.uint8), (10, 1)))
    profile = profile_image(source)
    view = image_profile_display_data(profile)
    assert view["basic"]["width"] == 11
    assert view["intensity"]["mean"] is not None
    assert len(view["histogram"]["counts"]) == 256
    policy = generate_image_policy(profile, ImagePolicyConfig())
    cards = image_recommendation_display_data(policy)
    assert cards
    assert cards[0]["recommendation_id"] == "image:clahe"
    rec_id = cards[0]["recommendation_id"]
    assert recommendation_decision_key("token", rec_id) == recommendation_decision_key("token", rec_id)
    assert recommendation_decision_key("token", rec_id) != recommendation_decision_key("other", rec_id)
    decisions = {rec_id: "Approved"}
    assert approved_image_recommendation_ids(policy, decisions) == [rec_id]
    assert decision_signature(policy, decisions) == ((rec_id, "Approved"),)
    effective = policy_with_decisions(policy, decisions)
    assert effective.recommendations[0].approval_status == "approved"
    assert policy.recommendations[0].approval_status == "pending"


def test_image_state_invalidates_dependent_results_without_touching_tabular_state():
    state = {
        "loaded_dataset": object(), "profile": object(), "policy": object(),
        "preprocessing_result": object(), "impact_result": object(),
        "image_state_load_result": object(), "image_state_profile": object(),
        "image_state_policy": object(), "image_state_preprocessing_result": object(),
        "image_state_impact_result": object(), "image_decision_token": "Approved",
    }
    assert sync_image_upload_identity(state, ("a.png", "hash-a"))
    assert "image_state_load_result" not in state
    assert "image_decision_token" not in state
    assert "loaded_dataset" in state and "profile" in state and "preprocessing_result" in state

    state.update(image_state_load_result=object(), image_state_profile=object(),
                 image_state_policy=object(), image_state_impact_result=object())
    assert sync_image_profile_signature(state, ("hash-a", "profile-config-a"))
    assert "image_state_load_result" in state
    assert "image_state_profile" not in state and "image_state_policy" not in state
    state.update(image_state_profile=object(), image_state_policy=object(),
                 image_state_preprocessing_result=object(), image_state_impact_result=object())
    assert sync_image_policy_signature(state, "policy-config-a")
    assert "image_state_profile" in state
    assert "image_state_policy" not in state and "image_state_preprocessing_result" not in state
    assert sync_image_policy_signature(state, "policy-config-b")

    state["image_state_preprocessing_result"] = object()
    assert sync_image_approval_signature(state, (("image:clahe", "Approved"),))
    assert "image_state_preprocessing_result" not in state
    assert "profile" in state and "preprocessing_result" in state


def test_fresh_analysis_clears_image_outputs_but_keeps_source_and_tabular_state():
    state = {
        "image_state_load_result": object(), "image_state_profile": object(),
        "image_state_policy": object(), "image_state_preprocessing_result": object(),
        "image_state_impact_result": object(), "image_state_upload_identity": ("a", "hash"),
        "profile": object(), "policy": object(), "preprocessing_result": object(),
    }
    reset_image_analysis(state)
    assert "image_state_load_result" in state
    assert "image_state_profile" not in state and "image_state_policy" not in state
    assert "image_state_impact_result" not in state
    assert "profile" in state and "policy" in state and "preprocessing_result" in state


def test_png_export_round_trips_lossless_modes_and_rejects_float32():
    cases = [
        np.array([[0, 127], [255, 3]], dtype=np.uint8),
        np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8),
        np.array([[[1, 2, 3, 4], [5, 6, 7, 8]]], dtype=np.uint8),
        np.array([[0, 257], [32768, 65535]], dtype=np.uint16),
    ]
    for source in cases:
        payload = encode_processed_png(source)
        with Image.open(BytesIO(payload)) as decoded:
            restored = np.asarray(decoded)
        np.testing.assert_array_equal(restored, source)
        assert restored.dtype == source.dtype
    with pytest.raises(ValueError, match="float32"):
        encode_processed_png(np.array([[0.0, 1.0]], dtype=np.float32))
    assert processed_png_filename("chest.scan.jpeg") == "chest.scan_processed.png"


def test_export_handles_grayscale_alpha_png():
    source = np.array([[[20, 0], [200, 255]]], dtype=np.uint8)
    payload = encode_processed_png(source)
    with Image.open(BytesIO(payload)) as decoded:
        assert decoded.mode == "LA"
        np.testing.assert_array_equal(np.asarray(decoded), source)


def test_execute_helper_never_runs_during_non_execution_rerun(monkeypatch):
    import dashboard.image_workflow as workflow

    calls = []
    monkeypatch.setattr(workflow, "preprocess_image", lambda *args, **kwargs: calls.append("called"))
    result = workflow.execute_image_workflow(None, None, [], execute_requested=False)
    assert result is None
    assert calls == []


def test_execute_helper_retains_partial_result_and_impact_accounting():
    source = load_pixels(np.arange(64, dtype=np.uint8).reshape(8, 8))
    profile = profile_image(source)
    # Use explicit policy records to create one successful operation followed by a failure.
    from backend.policy_engine.image_policy import ImagePolicyRecommendation, ImagePolicyResult

    good = ImagePolicyRecommendation("step:good", "denoising", "test", {},
                                     {"method": "gaussian", "kernel_size": 3, "sigma": 1},
                                     "medium", "medium")
    bad = ImagePolicyRecommendation("step:bad", "resizing", "test", {},
                                    {"target_size": [0, 20]}, "medium", "medium")
    policy = ImagePolicyResult([good, bad], [], [], {}, "ready", {})
    bundle = execute_image_workflow(source, policy, ["step:good", "step:bad"], execute_requested=True)
    assert bundle.preprocessing_result.status == "partial_failure"
    assert bundle.impact_result.transformation_accounting.executed == 1
    assert bundle.impact_result.transformation_accounting.failed == 1
    assert bundle.processing_duration_seconds >= 0


def test_impact_display_helper_exposes_counts_and_unavailable_pixel_reason():
    source = load_pixels(np.zeros((4, 4, 3), dtype=np.uint8))
    from backend.policy_engine.image_policy import ImagePolicyRecommendation, ImagePolicyResult

    rec = ImagePolicyRecommendation("gray", "grayscale_conversion", "test", {},
                                    {"method": "Rec. 709 luminance"}, "medium", "medium")
    policy = ImagePolicyResult([rec], [], [], {}, "ready", {})
    bundle = execute_image_workflow(source, policy, ["gray"], execute_requested=True)
    view = image_impact_display_data(bundle.impact_result)
    assert view["operation_counts"]["Recommended"] == 1
    assert view["operation_counts"]["Executed"] == 1
    assert "modes differ" in view["pixel_difference_skip_reason"]


def test_policy_control_signature_changes_when_any_parameter_changes():
    first = image_policy_config_signature(ImagePolicyConfig())
    second = image_policy_config_signature(ImagePolicyConfig(require_grayscale=True))
    assert first != second
