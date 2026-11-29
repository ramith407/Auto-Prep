"""Image policy configuration and stable-ID approval controls."""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
from typing import Optional

import streamlit as st

from backend.policy_engine.image_policy import ImagePolicyConfig, ImagePolicyResult


def image_policy_config_signature(config: ImagePolicyConfig) -> str:
    """Create a stable signature so stale image recommendations are invalidated."""
    return json.dumps(asdict(config), sort_keys=True, separators=(",", ":"), default=str)


def recommendation_decision_key(widget_token: str, recommendation_id: str) -> str:
    digest = hashlib.sha256(recommendation_id.encode("utf-8")).hexdigest()[:12]
    return f"image_decision_{widget_token}_{digest}"


def image_recommendation_display_data(policy: ImagePolicyResult) -> list[dict]:
    return [{
        "recommendation_id": item.recommendation_id,
        "operation": item.operation.replace("_", " ").title(),
        "explanation": item.explanation,
        "supporting_evidence": item.supporting_evidence,
        "suggested_parameters": item.suggested_parameters,
        "risk_level": item.risk_level,
        "priority": item.priority,
        "approval_status": item.approval_status,
    } for item in policy.recommendations]


def approved_image_recommendation_ids(
    policy: ImagePolicyResult,
    decisions: dict[str, str],
) -> list[str]:
    """Return only recommendations explicitly set to Approved, in policy order."""
    return [item.recommendation_id for item in policy.recommendations
            if decisions.get(item.recommendation_id, "Pending") == "Approved"]


def decision_signature(policy: ImagePolicyResult, decisions: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple((item.recommendation_id, decisions.get(item.recommendation_id, "Pending"))
                 for item in policy.recommendations)


def policy_with_decisions(policy: ImagePolicyResult, decisions: dict[str, str]) -> ImagePolicyResult:
    """Return a decision-tagged copy; the generated policy object is untouched."""
    status_by_ui = {"Pending": "pending", "Approved": "approved", "Rejected": "rejected"}
    updated = [replace(item, approval_status=status_by_ui[decisions.get(item.recommendation_id, "Pending")])
               for item in policy.recommendations]
    return replace(policy, recommendations=updated)


def image_policy_controls(widget_token: str) -> tuple[ImagePolicyConfig, list[str]]:
    """Render optional image workflow preferences; unset controls stay unset."""
    notes: list[str] = []
    with st.expander("Optional recommendation settings", expanded=False):
        st.caption("Settings request recommendations; they do not execute or approve operations.")
        clip_limit = st.number_input("CLAHE clip limit", min_value=0.1, value=2.0, step=0.1,
                                     key=f"image_policy_control_{widget_token}_clahe_clip")
        grid_columns = st.columns(2)
        tile_width = int(grid_columns[0].number_input("CLAHE tile columns", min_value=1, value=8,
                                                     step=1, key=f"image_policy_control_{widget_token}_tile_x"))
        tile_height = int(grid_columns[1].number_input("CLAHE tile rows", min_value=1, value=8,
                                                      step=1, key=f"image_policy_control_{widget_token}_tile_y"))

        normalization_enabled = st.checkbox("Request per-image intensity normalization", value=False,
                                            key=f"image_policy_control_{widget_token}_normalize")
        normalization_range: Optional[tuple[float, float]] = None
        if normalization_enabled:
            columns = st.columns(2)
            low = columns[0].number_input("Normalization output minimum", value=0.0,
                                          key=f"image_policy_control_{widget_token}_norm_low")
            high = columns[1].number_input("Normalization output maximum", value=1.0,
                                           key=f"image_policy_control_{widget_token}_norm_high")
            if low < high:
                normalization_range = (float(low), float(high))
            else:
                notes.append("Normalization output maximum must be greater than its minimum.")

        resize_enabled = st.checkbox("Request resizing", value=False,
                                     key=f"image_policy_control_{widget_token}_resize")
        resize_target = None
        preserve_aspect = True
        resize_padding = None
        resize_interpolation = None
        if resize_enabled:
            st.caption("Enter a target canvas size. The engine preserves aspect ratio and does not crop.")
            columns = st.columns(2)
            width_text = columns[0].text_input("Target width (pixels)", value="",
                                               key=f"image_policy_control_{widget_token}_resize_width",
                                               placeholder="Required")
            height_text = columns[1].text_input("Target height (pixels)", value="",
                                                key=f"image_policy_control_{widget_token}_resize_height",
                                                placeholder="Required")
            try:
                width, height = int(width_text), int(height_text)
                if width <= 0 or height <= 0:
                    raise ValueError
                resize_target = (width, height)
            except ValueError:
                notes.append("Resizing is selected; enter positive target width and height values to create its recommendation.")
            use_padding = st.checkbox("Pad to the exact target canvas", value=False,
                                      key=f"image_policy_control_{widget_token}_resize_padding")
            if use_padding:
                resize_padding = st.selectbox("Padding strategy", ["constant", "reflect", "reflect_101", "replicate"],
                                              key=f"image_policy_control_{widget_token}_padding_mode")
            resize_interpolation = st.selectbox("Interpolation", ["linear", "area", "cubic", "nearest", "lanczos4"],
                                                key=f"image_policy_control_{widget_token}_interpolation")

        require_grayscale = st.checkbox("This workflow requires grayscale", value=False,
                                        key=f"image_policy_control_{widget_token}_grayscale")
        noise_assessment = st.text_input(
            "Optional caller-supplied noise assessment",
            key=f"image_policy_control_{widget_token}_noise_assessment",
            placeholder="Leave blank unless noise has been assessed independently",
        ).strip()
        denoising_method = None
        denoising_parameters = {}
        if noise_assessment:
            method_choice = st.selectbox("Denoising method", ["Choose method", "Gaussian", "Median"],
                                         key=f"image_policy_control_{widget_token}_denoise_method")
            if method_choice == "Gaussian":
                denoising_method = "gaussian"
                kernel = int(st.number_input("Gaussian kernel size (odd)", min_value=1, value=3, step=2,
                                             key=f"image_policy_control_{widget_token}_gaussian_kernel"))
                sigma = st.number_input("Gaussian sigma", min_value=0.0, value=1.0, step=0.1,
                                        key=f"image_policy_control_{widget_token}_gaussian_sigma")
                denoising_parameters = {"kernel_size": kernel, "sigma": float(sigma)}
            elif method_choice == "Median":
                denoising_method = "median"
                denoising_parameters = {"kernel_size": int(st.number_input(
                    "Median kernel size (odd, at least 3)", min_value=3, value=3, step=2,
                    key=f"image_policy_control_{widget_token}_median_kernel"))}
            else:
                notes.append("A noise assessment is present; choose a denoising method before a denoising recommendation can be made.")

    return ImagePolicyConfig(
        clahe_clip_limit=float(clip_limit), clahe_tile_grid_size=(tile_width, tile_height),
        normalization_output_range=normalization_range,
        noise_assessment=noise_assessment or None, denoising_method=denoising_method,
        denoising_parameters=denoising_parameters,
        resize_target_size=resize_target, preserve_aspect_ratio=preserve_aspect,
        resize_padding=resize_padding, resize_interpolation=resize_interpolation,
        require_grayscale=require_grayscale,
    ), notes


def display_image_recommendations(
    policy: ImagePolicyResult,
    *,
    widget_token: str,
) -> dict[str, str]:
    """Render recommendation cards and collect pending/approved/rejected states."""
    decisions: dict[str, str] = {}
    if not policy.recommendations:
        st.info("No configured image policy rules matched this profile or the optional settings.")
        return decisions
    for recommendation in policy.recommendations:
        heading = f"{recommendation.operation.replace('_', ' ').title()} · {recommendation.priority} priority · {recommendation.risk_level} risk"
        with st.expander(heading, expanded=True):
            st.write(recommendation.explanation)
            st.caption(f"Recommendation ID: {recommendation.recommendation_id}")
            st.markdown("**Supporting profile evidence**")
            st.json(recommendation.supporting_evidence)
            st.markdown("**Suggested parameters**")
            st.json(recommendation.suggested_parameters)
            decision = st.selectbox(
                "Decision", ["Pending", "Approved", "Rejected"], index=0,
                key=recommendation_decision_key(widget_token, recommendation.recommendation_id),
            )
            decisions[recommendation.recommendation_id] = decision
    return decisions
