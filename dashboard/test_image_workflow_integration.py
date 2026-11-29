"""Streamlit-level integration tests for image and tabular workflow isolation."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from backend.data_loader.image_loader import ImageLoadResult
from backend.impact_measurement.image_impact import ImageImpactResult
from backend.policy_engine.image_policy import ImagePolicyResult
from backend.preprocessing.image_preprocessor import ImagePreprocessingResult
from backend.profiler.image_profiler import ImageProfileResult
from backend.profiler.tabular_profiler import TabularProfile
from dashboard.components.image_recommendations import recommendation_decision_key
from dashboard.state import analysis_token


def _png_fixture() -> bytes:
    stream = BytesIO()
    pixels = np.tile(np.arange(90, 111, dtype=np.uint8), (24, 1))
    Image.fromarray(pixels).save(stream, format="PNG")
    return stream.getvalue()


def _app():
    entrypoint = Path(__file__).resolve().parents[1] / "main.py"
    return AppTest.from_file(entrypoint, default_timeout=30).run()


def test_streamlit_image_tab_calls_backend_layers_only_after_explicit_actions():
    app = _app()
    uploader = next(item for item in app.get("file_uploader") if item.key == "image_upload")
    app = uploader.upload("synthetic.png", _png_fixture(), "image/png").run()
    assert not app.exception
    loaded = app.session_state["image_state_load_result"]
    assert isinstance(loaded, ImageLoadResult)
    assert loaded.metadata.filename == "synthetic.png"

    token = analysis_token(app.session_state["image_state_upload_identity"])
    profile_button = next(item for item in app.button if item.key == f"image_profile_{token}")
    app = profile_button.click().run()
    assert not app.exception
    assert isinstance(app.session_state["image_state_profile"], ImageProfileResult)

    generate_button = next(item for item in app.button if item.key == f"image_generate_policy_{token}")
    app = generate_button.click().run()
    assert not app.exception
    assert isinstance(app.session_state["image_state_policy"], ImagePolicyResult)
    assert "image_state_preprocessing_result" not in app.session_state

    # A policy-control change invalidates old recommendations but does not execute.
    normalization_control = next(item for item in app.checkbox
                                 if item.key == f"image_policy_control_{token}_normalize")
    app = normalization_control.set_value(True).run()
    assert not app.exception
    assert "image_state_policy" not in app.session_state
    assert "image_state_profile" in app.session_state
    assert "image_state_preprocessing_result" not in app.session_state

    generate_button = next(item for item in app.button if item.key == f"image_generate_policy_{token}")
    app = generate_button.click().run()
    policy = app.session_state["image_state_policy"]
    assert any(item.operation == "intensity_normalization" for item in policy.recommendations)
    clahe = next(item for item in policy.recommendations if item.operation == "clahe")
    decision = next(item for item in app.selectbox
                    if item.key == recommendation_decision_key(token, clahe.recommendation_id))
    app = decision.set_value("Approved").run()
    assert "image_state_preprocessing_result" not in app.session_state
    assert "image_state_impact_result" not in app.session_state

    execute_button = next(item for item in app.button if item.key == f"image_execute_{token}")
    app = execute_button.click().run()
    assert not app.exception
    assert isinstance(app.session_state["image_state_preprocessing_result"], ImagePreprocessingResult)
    assert isinstance(app.session_state["image_state_impact_result"], ImageImpactResult)
    result = app.session_state["image_state_preprocessing_result"]
    assert [record.recommendation_id for record in result.transformation_history] == [clahe.recommendation_id]
    assert result.operation_counts["executed"] == 1
    assert result.operation_counts["pending"] >= 1
    assert any(item.key.startswith("image_download_") for item in app.get("download_button"))

    # Changing profiler configuration clears the profile and all downstream output.
    bins = next(item for item in app.selectbox if item.key == f"image_profile_control_{token}_bins")
    app = bins.set_value(128).run()
    assert not app.exception
    assert "image_state_profile" not in app.session_state
    assert "image_state_policy" not in app.session_state
    assert "image_state_preprocessing_result" not in app.session_state
    assert "image_state_load_result" in app.session_state


def test_streamlit_tabular_upload_still_uses_isolated_tabular_state():
    app = _app()
    uploader = next(item for item in app.get("file_uploader") if item.key == "dataset_upload")
    csv = b"age,income,segment\n20,100,a\n30,200,b\n40,300,a\n50,400,b\n"
    app = uploader.upload("tiny.csv", csv, "text/csv").run()
    assert not app.exception
    assert isinstance(app.session_state["profile"], TabularProfile)
    assert app.session_state["loaded_dataset"].data.shape == (4, 3)
    assert "image_state_load_result" not in app.session_state
