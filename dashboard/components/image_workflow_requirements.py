"""Optional downstream image requirements controls and display helpers."""

from __future__ import annotations

from dataclasses import asdict
import json
from typing import Any, MutableMapping

import streamlit as st

from backend.policy_engine.image_requirements import (
    ColorRepresentationRequirement,
    ExternalNoiseAssessmentRequirement,
    ImageAspectRatioRequirement,
    ImageDataTypeRequirement,
    ImageDimensionRequirement,
    ImageIntensityRangeRequirement,
    ImageWorkflowRequirements,
)


def image_workflow_requirements_signature(requirements: ImageWorkflowRequirements) -> str:
    return json.dumps(asdict(requirements), sort_keys=True, separators=(",", ":"), default=str)


def sync_image_workflow_requirements(state: MutableMapping[str, Any], signature: str) -> bool:
    """Invalidate only task-aware policy, its approvals, and dependent output."""
    if state.get("image_state_task_requirements_signature") == signature:
        return False
    for key in (
        "image_state_task_policy", "image_state_task_policy_signature",
        "image_state_task_effective_policy", "image_state_task_preprocessing_result",
        "image_state_task_impact_result", "image_state_task_processing_duration_seconds",
        "image_state_task_post_profile", "image_state_task_approval_signature",
    ):
        state.pop(key, None)
    for key in list(state):
        if str(key).startswith("image_decision_task_"):
            state.pop(key, None)
    state["image_state_task_requirements_signature"] = signature
    return True


def sync_image_task_approval_signature(state: MutableMapping[str, Any], signature: Any) -> bool:
    if state.get("image_state_task_approval_signature") == signature:
        return False
    for key in (
        "image_state_task_effective_policy", "image_state_task_preprocessing_result",
        "image_state_task_impact_result", "image_state_task_processing_duration_seconds",
        "image_state_task_post_profile",
    ):
        state.pop(key, None)
    state["image_state_task_approval_signature"] = signature
    return True


def workflow_requirement_controls(widget_token: str) -> tuple[ImageWorkflowRequirements | None, str, list[str]]:
    """Render optional constraints; inactive controls never become requirements."""
    errors: list[str] = []
    values: dict[str, Any] = {}
    with st.expander("Downstream Workflow Requirements", expanded=False):
        st.caption("Declare only constraints required by the downstream workflow. These settings do not approve or execute operations.")

        if st.checkbox("Require target dimensions", key=f"image_req_{widget_token}_dimensions"):
            columns = st.columns(2)
            width = int(columns[0].number_input("Target width", min_value=1, value=224, step=1, key=f"image_req_{widget_token}_width"))
            height = int(columns[1].number_input("Target height", min_value=1, value=224, step=1, key=f"image_req_{widget_token}_height"))
            match = st.selectbox("Dimension matching", ["exact_canvas", "fit_within"], key=f"image_req_{widget_token}_match")
            padding = None
            padding_value = None
            if match == "exact_canvas" and st.checkbox("Pad to exact canvas", key=f"image_req_{widget_token}_use_padding"):
                padding = st.selectbox("Padding strategy", ["constant", "reflect", "reflect_101", "replicate"], key=f"image_req_{widget_token}_padding")
                if padding == "constant":
                    padding_value = float(st.number_input("Padding value", min_value=0.0, value=0.0, key=f"image_req_{widget_token}_padding_value"))
            values["dimensions"] = ImageDimensionRequirement(width, height, match=match, padding=padding, padding_value=padding_value)

        if st.checkbox("Require an aspect ratio", key=f"image_req_{widget_token}_aspect_enabled"):
            columns = st.columns(2)
            ratio = float(columns[0].number_input("Required aspect ratio (width / height)", min_value=0.0001, value=1.0, step=0.1, key=f"image_req_{widget_token}_aspect"))
            tolerance = float(columns[1].number_input("Aspect ratio tolerance", min_value=0.0, value=0.0, step=0.01, key=f"image_req_{widget_token}_aspect_tolerance"))
            scope = st.selectbox("Aspect ratio scope", ["content", "canvas"], key=f"image_req_{widget_token}_aspect_scope")
            values["aspect_ratio"] = ImageAspectRatioRequirement(ratio, tolerance, scope)

        if st.checkbox("Require a color representation", key=f"image_req_{widget_token}_color_enabled"):
            representation = st.selectbox("Required representation", ["grayscale", "rgb", "rgba"], key=f"image_req_{widget_token}_color")
            values["color_representation"] = ColorRepresentationRequirement(representation)
            if representation in {"rgb", "rgba"}:
                st.info("Supported conversion: RGB to grayscale. Grayscale-to-RGB, RGB-to-RGBA, RGBA-to-RGB, and RGBA-to-grayscale are reported as unsupported.")
            elif representation == "grayscale":
                st.info("RGB-to-grayscale is supported. RGBA-to-grayscale is reported as unsupported because alpha is preserved as a second channel.")

        if st.checkbox("Require an output data type", key=f"image_req_{widget_token}_dtype_enabled"):
            dtype = st.selectbox("Required dtype", ["uint8", "uint16", "float32"], key=f"image_req_{widget_token}_dtype")
            values["data_type"] = ImageDataTypeRequirement(dtype)

        if st.checkbox("Require an intensity range", key=f"image_req_{widget_token}_range_enabled"):
            columns = st.columns(2)
            minimum = float(columns[0].number_input("Required minimum", value=0.0, key=f"image_req_{widget_token}_range_min"))
            maximum = float(columns[1].number_input("Required maximum", value=1.0, key=f"image_req_{widget_token}_range_max"))
            scope = st.selectbox("Intensity channel scope", ["color_channels", "all_channels"], key=f"image_req_{widget_token}_range_scope")
            if minimum < maximum:
                values["intensity_range"] = ImageIntensityRangeRequirement(minimum, maximum, scope)
            else:
                errors.append("Required intensity maximum must be greater than its minimum.")
            if scope == "all_channels":
                st.caption("For RGBA images this includes alpha; alpha scaling may be unsupported.")

        if st.checkbox("Provide an external noise assessment", key=f"image_req_{widget_token}_noise_enabled"):
            assessment = st.selectbox("Noise assessment", ["positive", "negative"], key=f"image_req_{widget_token}_noise_assessment")
            evidence = st.text_input("Assessment evidence", key=f"image_req_{widget_token}_noise_evidence")
            assessor = st.text_input("Assessor", key=f"image_req_{widget_token}_noise_assessor")
            method = None
            kernel = None
            sigma = None
            if assessment == "positive":
                method = st.selectbox("Denoising method", ["gaussian", "median"], key=f"image_req_{widget_token}_noise_method")
                kernel = int(st.number_input("Kernel size (odd)", min_value=3 if method == "median" else 1, value=3, step=2, key=f"image_req_{widget_token}_noise_kernel"))
                if method == "gaussian":
                    sigma = float(st.number_input("Gaussian sigma", min_value=0.0, value=1.0, step=0.1, key=f"image_req_{widget_token}_noise_sigma"))
            if evidence.strip() and assessor.strip():
                values["noise_assessment"] = ExternalNoiseAssessmentRequirement(
                    assessment, evidence, assessor, method=method, kernel_size=kernel, sigma=sigma,
                )
            else:
                errors.append("An external noise assessment requires evidence and an assessor.")

    requirements = None
    try:
        requirements = ImageWorkflowRequirements(**values)
    except (TypeError, ValueError) as error:
        errors.append(str(error))
    # Include raw widget selections in the signature. Invalid drafts must also
    # invalidate an earlier task policy instead of leaving it executable.
    raw = {key: value for key, value in st.session_state.items() if str(key).startswith(f"image_req_{widget_token}_")}
    signature = json.dumps(raw, sort_keys=True, separators=(",", ":"), default=str)
    if requirements is not None and not values:
        signature = image_workflow_requirements_signature(requirements)
    return requirements, signature, errors


def display_requirement_checks(policy) -> None:
    if not policy.requirement_checks:
        st.info("No downstream workflow requirements were declared.")
        return
    st.markdown("**Requirement checks**")
    st.dataframe([{
        "Requirement": check.requirement,
        "Required": check.required_value,
        "Observed": check.observed_value,
        "Status": check.status,
        "Evidence / explanation": check.reason,
        "Evidence source": check.evidence_source,
    } for check in policy.requirement_checks], hide_index=True, use_container_width=True)
    st.markdown("**Policy decision trace**")
    st.json([asdict(item) for item in policy.decision_trace])
    if not policy.recommendations and all(item.status == "satisfied" for item in policy.requirement_checks):
        st.success("All declared workflow requirements are satisfied; no requirement-driven operation was recommended.")
