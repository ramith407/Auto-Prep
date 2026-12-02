"""Task-aware image dashboard policy, state, and output integration tests."""

from io import BytesIO

import numpy as np

from PIL import Image

from backend.data_loader.image_loader import load_image
from backend.policy_engine.image_policy import evaluate_image_workflow_policy
from backend.policy_engine.image_requirements import (
    ColorRepresentationRequirement,
    ImageDimensionRequirement,
    ImageWorkflowRequirements,
)
from backend.preprocessing.image_preprocessor import preprocess_image
from backend.profiler.image_profiler import profile_image
from dashboard.components.image_recommendations import approved_image_recommendation_ids, policy_with_decisions
from dashboard.components.image_workflow_requirements import (
    image_workflow_requirements_signature,
    sync_image_task_approval_signature,
    sync_image_workflow_requirements,
)
from dashboard.image_workflow import profile_preprocessed_image
from dashboard.state import (
    sync_image_policy_signature,
    sync_image_profile_signature,
    sync_image_upload_identity,
)


def loaded_rgb():
    ramp = np.tile(np.arange(8, dtype=np.uint8) * 32, (4, 1))
    pixels = np.stack((ramp, np.flipud(ramp), ramp), axis=2)
    stream = BytesIO()
    Image.fromarray(pixels).save(stream, format="PNG")
    result = load_image(stream.getvalue())
    assert result.success
    return result


def test_task_requirements_state_change_invalidates_policy_decisions_and_execution():
    state = {
        "image_state_task_policy": object(),
        "image_state_task_policy_signature": "old",
        "image_state_task_effective_policy": object(),
        "image_state_task_preprocessing_result": object(),
        "image_state_task_impact_result": object(),
        "image_state_task_post_profile": object(),
        "image_state_task_approval_signature": "approved-old",
        "image_decision_task_token": "Approved",
        "image_state_profile": object(),
    }
    assert sync_image_workflow_requirements(state, "requirements-a")
    assert "image_state_profile" in state
    for key in (
        "image_state_task_policy", "image_state_task_effective_policy",
        "image_state_task_preprocessing_result", "image_state_task_impact_result",
        "image_state_task_post_profile", "image_decision_task_token",
    ):
        assert key not in state
    assert not sync_image_workflow_requirements(state, "requirements-a")

    state.update(image_state_task_preprocessing_result=object(), image_state_task_impact_result=object())
    assert sync_image_task_approval_signature(state, (("id", "Approved"),))
    assert "image_state_task_preprocessing_result" not in state


def test_upload_and_profile_changes_invalidate_task_policy_but_keep_tabular_state():
    state = {
        "image_state_task_policy": object(), "image_state_task_preprocessing_result": object(),
        "image_state_task_requirements_signature": "x", "profile": object(),
    }
    sync_image_upload_identity(state, ("image.png", "digest"))
    assert "image_state_task_policy" not in state
    assert "profile" in state
    state.update(image_state_task_policy=object(), image_state_task_post_profile=object())
    sync_image_profile_signature(state, ("image", "new-profile-config"))
    assert "image_state_task_policy" not in state
    assert "image_state_task_post_profile" not in state


def test_legacy_policy_control_change_does_not_discard_task_approval_or_result():
    state = {
        "image_state_task_policy": object(),
        "image_state_task_preprocessing_result": object(),
        "image_state_task_approval_signature": "task-approval",
        "image_decision_task_token": "Approved",
        "image_decision_legacy_token": "Approved",
    }
    sync_image_policy_signature(state, "changed-legacy-settings")
    assert "image_state_task_policy" in state
    assert "image_state_task_preprocessing_result" in state
    assert state["image_decision_task_token"] == "Approved"
    assert "image_decision_legacy_token" not in state


def test_policy_re_evaluation_reuses_stored_profile_and_explicit_execution_satisfies_requirement(monkeypatch):
    source = loaded_rgb()
    profile_calls = []
    real_profile = profile_image

    def track_profile(*args, **kwargs):
        profile_calls.append(1)
        return real_profile(*args, **kwargs)

    monkeypatch.setattr("dashboard.image_workflow.profile_image", track_profile)
    # One stored source profile is used for policy evaluations at differing
    # requirement signatures; policy evaluation does not load or profile again.
    stored_profile = real_profile(source)
    profile_before = len(profile_calls)
    first_requirements = ImageWorkflowRequirements(
        dimensions=ImageDimensionRequirement(8, 8, padding="reflect"),
    )
    second_requirements = ImageWorkflowRequirements(
        color_representation=ColorRepresentationRequirement("grayscale"),
    )
    assert image_workflow_requirements_signature(first_requirements) != image_workflow_requirements_signature(second_requirements)
    policy = evaluate_image_workflow_policy(stored_profile, second_requirements)
    assert len(profile_calls) == profile_before
    rec = policy.recommendations[0]
    decisions = {rec.recommendation_id: "Approved"}
    effective = policy_with_decisions(policy, decisions)
    approved = approved_image_recommendation_ids(policy, decisions)
    assert approved == [rec.recommendation_id]
    output = preprocess_image(source, effective, approved)
    assert output.operation_counts["executed"] == 1
    post_profile = profile_preprocessed_image(source, output)
    post_check = evaluate_image_workflow_policy(post_profile, second_requirements)
    color_check = next(item for item in post_check.requirement_checks if item.requirement == "color_representation")
    assert color_check.status == "satisfied"
    assert len(profile_calls) == profile_before + 1


def test_empty_satisfied_mismatched_and_unsupported_requirement_evaluations():
    source = loaded_rgb()
    profile = profile_image(source)

    empty = evaluate_image_workflow_policy(profile, ImageWorkflowRequirements())
    assert empty.requirement_checks == []

    satisfied = evaluate_image_workflow_policy(profile, ImageWorkflowRequirements(
        dimensions=ImageDimensionRequirement(8, 4),
        color_representation=ColorRepresentationRequirement("rgb"),
    ))
    assert all(item.status == "satisfied" for item in satisfied.requirement_checks)
    assert not [item for item in satisfied.recommendations if item.operation in {"resizing", "grayscale_conversion"}]

    mismatch = evaluate_image_workflow_policy(profile, ImageWorkflowRequirements(
        dimensions=ImageDimensionRequirement(8, 8, padding="reflect"),
    ))
    dimension_check = next(item for item in mismatch.requirement_checks if item.requirement == "dimensions")
    assert dimension_check.status == "mismatch"
    assert dimension_check.recommendation_id == "image:resizing"

    unsupported = evaluate_image_workflow_policy(profile, ImageWorkflowRequirements(
        color_representation=ColorRepresentationRequirement("rgba"),
    ))
    color_check = next(item for item in unsupported.requirement_checks if item.requirement == "color_representation")
    assert color_check.status == "unsupported"
    assert color_check.recommendation_id is None
