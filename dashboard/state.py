"""Session-state invalidation helpers for the tabular workflow."""

from __future__ import annotations

import hashlib
from typing import Any, MutableMapping


_DATASET_DEPENDENT_KEYS = (
    "loaded_dataset",
    "loaded_dataset_identity",
    "profile",
    "policy",
    "analysis_identity",
    "approval_selection_signature",
    "preprocessing_result",
    "impact_result",
    "processing_duration_seconds",
)
_ANALYSIS_DEPENDENT_KEYS = (
    "profile",
    "policy",
    "analysis_identity",
    "approval_selection_signature",
    "preprocessing_result",
    "impact_result",
    "processing_duration_seconds",
)
_IMAGE_DATA_KEYS = (
    "image_state_load_result",
    "image_state_profile",
    "image_state_profile_signature",
    "image_state_policy",
    "image_state_policy_signature",
    "image_state_approval_signature",
    "image_state_preprocessing_result",
    "image_state_impact_result",
    "image_state_processing_duration_seconds",
    "image_state_profile_config",
    "image_state_policy_config",
    "image_state_effective_policy",
    "image_state_policy_generation",
    "image_state_task_requirements_signature",
    "image_state_task_policy",
    "image_state_task_policy_signature",
    "image_state_task_approval_signature",
    "image_state_task_effective_policy",
    "image_state_task_preprocessing_result",
    "image_state_task_impact_result",
    "image_state_task_processing_duration_seconds",
    "image_state_task_post_profile",
)


def uploaded_file_identity(uploaded_file: Any) -> tuple[str, str] | None:
    """Return a content-sensitive identity without changing the upload cursor."""
    if uploaded_file is None:
        return None
    content = uploaded_file.getvalue()
    return (
        str(getattr(uploaded_file, "name", "uploaded dataset")),
        hashlib.sha256(content).hexdigest(),
    )


def analysis_token(identity: Any) -> str:
    """Return a short stable token suitable for Streamlit widget keys."""
    return hashlib.sha256(repr(identity).encode("utf-8")).hexdigest()[:12]


def _remove_widget_selections(session_state: MutableMapping[str, Any]) -> None:
    for key in list(session_state):
        if str(key).startswith(("approval_", "date_format_")):
            session_state.pop(key, None)


def sync_dataset_identity(
    session_state: MutableMapping[str, Any], identity: Any
) -> bool:
    """Clear the complete downstream workflow when the source/settings change."""
    if session_state.get("dataset_identity") == identity:
        return False
    for key in _DATASET_DEPENDENT_KEYS:
        session_state.pop(key, None)
    _remove_widget_selections(session_state)
    session_state["dataset_identity"] = identity
    return True


def sync_uploaded_file_identity(
    session_state: MutableMapping[str, Any], identity: Any
) -> bool:
    """Invalidate all dataset-derived state when the uploaded file changes."""
    if session_state.get("uploaded_file_identity") == identity:
        return False
    for key in _DATASET_DEPENDENT_KEYS:
        session_state.pop(key, None)
    _remove_widget_selections(session_state)
    session_state["uploaded_file_identity"] = identity
    session_state.pop("dataset_identity", None)
    return True


def sync_analysis_identity(
    session_state: MutableMapping[str, Any], identity: Any
) -> bool:
    """Clear profile, policy, approvals and outputs when the target changes."""
    if session_state.get("analysis_identity") == identity:
        return False
    for key in _ANALYSIS_DEPENDENT_KEYS:
        session_state.pop(key, None)
    _remove_widget_selections(session_state)
    session_state["analysis_identity"] = identity
    return True


def sync_approval_signature(
    session_state: MutableMapping[str, Any], signature: Any
) -> bool:
    """Invalidate processed output when approval decisions or options change."""
    if session_state.get("approval_selection_signature") == signature:
        return False
    session_state.pop("preprocessing_result", None)
    session_state.pop("impact_result", None)
    session_state.pop("processing_duration_seconds", None)
    session_state["approval_selection_signature"] = signature
    return True


def _clear_image_widget_state(session_state: MutableMapping[str, Any], *, include_controls: bool = True) -> None:
    for key in list(session_state):
        prefixes = ("image_decision_", "image_profile_control_", "image_policy_control_") if include_controls else ("image_decision_",)
        if str(key).startswith(prefixes):
            session_state.pop(key, None)


def _clear_image_outputs(session_state: MutableMapping[str, Any]) -> None:
    for key in (
        "image_state_policy", "image_state_policy_signature",
        "image_state_approval_signature", "image_state_effective_policy",
        "image_state_preprocessing_result", "image_state_impact_result",
        "image_state_processing_duration_seconds",
    ):
        session_state.pop(key, None)


def sync_image_upload_identity(
    session_state: MutableMapping[str, Any], identity: Any
) -> bool:
    """Reset only image-pipeline state when uploaded image content changes."""
    if session_state.get("image_state_upload_identity") == identity:
        return False
    for key in _IMAGE_DATA_KEYS:
        session_state.pop(key, None)
    _clear_image_widget_state(session_state)
    session_state["image_state_upload_identity"] = identity
    return True


def sync_image_profile_signature(
    session_state: MutableMapping[str, Any], signature: Any
) -> bool:
    """Invalidate profile and every downstream image result on profile changes."""
    if session_state.get("image_state_profile_signature") == signature:
        return False
    for key in (
        "image_state_profile", "image_state_policy", "image_state_policy_signature",
        "image_state_approval_signature", "image_state_effective_policy",
        "image_state_preprocessing_result", "image_state_impact_result",
        "image_state_processing_duration_seconds",
        "image_state_task_requirements_signature", "image_state_task_policy",
        "image_state_task_policy_signature", "image_state_task_approval_signature",
        "image_state_task_effective_policy", "image_state_task_preprocessing_result",
        "image_state_task_impact_result", "image_state_task_processing_duration_seconds",
        "image_state_task_post_profile",
    ):
        session_state.pop(key, None)
    _clear_image_widget_state(session_state, include_controls=False)
    session_state["image_state_profile_signature"] = signature
    return True


def sync_image_policy_signature(
    session_state: MutableMapping[str, Any], signature: Any
) -> bool:
    """Invalidate recommendations, decisions and outputs on policy config changes."""
    if session_state.get("image_state_policy_signature") == signature:
        return False
    _clear_image_outputs(session_state)
    # Legacy preference changes should not clear task-aware approval widgets.
    for key in list(session_state):
        if str(key).startswith("image_decision_") and not str(key).startswith("image_decision_task_"):
            session_state.pop(key, None)
    session_state["image_state_policy_signature"] = signature
    return True


def sync_image_approval_signature(
    session_state: MutableMapping[str, Any], signature: Any
) -> bool:
    """Discard processed output when any image recommendation decision changes."""
    if session_state.get("image_state_approval_signature") == signature:
        return False
    session_state.pop("image_state_preprocessing_result", None)
    session_state.pop("image_state_impact_result", None)
    session_state.pop("image_state_processing_duration_seconds", None)
    session_state.pop("image_state_effective_policy", None)
    session_state["image_state_approval_signature"] = signature
    return True


def reset_image_analysis(session_state: MutableMapping[str, Any]) -> None:
    """Keep the loaded source image but clear its profile and all derived state."""
    for key in _IMAGE_DATA_KEYS:
        if key != "image_state_load_result":
            session_state.pop(key, None)
    _clear_image_widget_state(session_state, include_controls=False)
