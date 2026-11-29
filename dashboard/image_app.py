"""Streamlit orchestration for the independent single-image workflow."""

from __future__ import annotations

from dataclasses import asdict
import json

import streamlit as st

from backend.data_loader.image_loader import load_image
from backend.policy_engine.image_policy import ImagePolicyConfig, generate_image_policy
from backend.preprocessing.image_preprocessor import ImagePreprocessingResult
from backend.profiler.image_profiler import ImageProfilerConfig, profile_image
from dashboard.components.image_comparison import display_image_comparison
from dashboard.components.image_impact import display_image_impact
from dashboard.components.image_profile import display_image_profile
from dashboard.components.image_recommendations import (
    approved_image_recommendation_ids,
    decision_signature,
    display_image_recommendations,
    image_policy_config_signature,
    image_policy_controls,
    policy_with_decisions,
)
from dashboard.components.image_upload import (
    display_loaded_image,
    encode_processed_png,
    image_file_identity,
    processed_png_filename,
)
from dashboard.image_workflow import execute_image_workflow
from dashboard.state import (
    analysis_token,
    reset_image_analysis,
    sync_image_approval_signature,
    sync_image_policy_signature,
    sync_image_profile_signature,
    sync_image_upload_identity,
)


def _profile_config_controls(widget_token: str) -> ImageProfilerConfig:
    with st.expander("Profile settings", expanded=False):
        bins = st.selectbox("Histogram bins", [64, 128, 256, 512], index=2,
                            key=f"image_profile_control_{widget_token}_bins")
        transparency = st.selectbox(
            "Transparent-pixel policy", ["exclude_fully_transparent", "include"], index=0,
            key=f"image_profile_control_{widget_token}_transparency",
            help="By default fully transparent pixels are excluded from intensity metrics; alpha is always measured separately.",
        )
        enable_blur = st.checkbox("Configure a possible-blur screening threshold", value=False,
                                  key=f"image_profile_control_{widget_token}_blur_enable")
        blur_threshold = None
        if enable_blur:
            blur_threshold = st.number_input(
                "Laplacian variance threshold", min_value=0.0, value=0.01, step=0.01,
                key=f"image_profile_control_{widget_token}_blur_threshold",
                help="Content- and resolution-dependent heuristic; not a medical standard.",
            )
    return ImageProfilerConfig(
        histogram_bins=int(bins), transparent_pixel_policy=transparency,
        blur_laplacian_variance_threshold=None if blur_threshold is None else float(blur_threshold),
    )


def _signature(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _show_execution_status(result: ImagePreprocessingResult) -> None:
    if result.status == "success":
        st.success("Approved preprocessing operations completed.")
    elif result.status == "partial_failure":
        st.warning("Preprocessing stopped after a failure. Successful earlier operations are retained in the partial result.")
    elif result.status == "failed":
        st.error("Preprocessing failed before any operation completed.")
    elif result.status == "skipped":
        st.info("No pixel operation was needed; the approved request was already satisfied.")
    else:
        st.info("No recommendation was approved, so no transformation was executed.")
    counts = st.columns(4)
    counts[0].metric("Executed", result.operation_counts.get("executed", 0))
    counts[1].metric("Skipped", result.operation_counts.get("skipped", 0))
    counts[2].metric("Failed", result.operation_counts.get("failed", 0))
    counts[3].metric("Pending", result.operation_counts.get("pending", 0))
    for warning in result.warnings:
        st.warning(warning)


def run_image_app() -> None:
    """Render upload, profile, recommendations, approval, execution and impact."""
    st.header("2D Image Preprocessing")
    st.caption("A separate PNG/JPEG workflow. Review the profile and recommendations before explicitly approving execution.")
    uploaded = st.file_uploader(
        "Upload one PNG, JPG, or JPEG image", type=["png", "jpg", "jpeg"],
        accept_multiple_files=False, key="image_upload",
    )
    identity = image_file_identity(uploaded)
    sync_image_upload_identity(st.session_state, identity)
    if uploaded is None:
        st.info("Upload a PNG or JPEG image to begin.")
        return

    if st.session_state.get("image_state_load_result") is None:
        with st.spinner("Loading and validating image..."):
            load_result = load_image(uploaded)
        st.session_state["image_state_load_result"] = load_result
    load_result = st.session_state["image_state_load_result"]
    if not load_result.success:
        st.error(load_result.error or "The image could not be loaded.")
        return
    display_loaded_image(load_result)

    widget_token = analysis_token(identity)
    profile_config = _profile_config_controls(widget_token)
    profile_signature = (identity, _signature(asdict(profile_config)))
    sync_image_profile_signature(st.session_state, profile_signature)

    fresh_col, profile_col = st.columns(2)
    if fresh_col.button("Start fresh analysis", key=f"image_fresh_{widget_token}"):
        reset_image_analysis(st.session_state)
        sync_image_profile_signature(st.session_state, profile_signature)
        st.rerun()

    profile_clicked = profile_col.button(
        "Profile image" if st.session_state.get("image_state_profile") is None else "Re-profile image",
        type="primary", key=f"image_profile_{widget_token}",
    )
    if profile_clicked:
        reset_image_analysis(st.session_state)
        sync_image_profile_signature(st.session_state, profile_signature)
        try:
            with st.spinner("Calculating image profile..."):
                st.session_state["image_state_profile"] = profile_image(load_result, config=profile_config)
        except Exception as error:
            st.error(f"Image profiling failed: {error}")
            return

    profile = st.session_state.get("image_state_profile")
    if profile is None:
        st.info("Choose Profile image to calculate the image statistics and quality indicators.")
        return
    display_image_profile(profile)

    st.subheader("Policy recommendations")
    policy_config, config_notes = image_policy_controls(widget_token)
    for note in config_notes:
        st.info(note)
    policy_signature = (
        st.session_state.get("image_state_profile_signature"),
        image_policy_config_signature(policy_config),
        int(st.session_state.get("image_state_policy_generation", 0)),
    )
    sync_image_policy_signature(st.session_state, policy_signature)
    if st.button("Generate recommendations", key=f"image_generate_policy_{widget_token}"):
        generation = int(st.session_state.get("image_state_policy_generation", 0)) + 1
        st.session_state["image_state_policy_generation"] = generation
        policy_signature = (
            st.session_state.get("image_state_profile_signature"),
            image_policy_config_signature(policy_config), generation,
        )
        sync_image_policy_signature(st.session_state, policy_signature)
        try:
            st.session_state["image_state_policy"] = generate_image_policy(profile, policy_config)
        except Exception as error:
            st.error(f"Image policy generation failed: {error}")
            return

    policy = st.session_state.get("image_state_policy")
    if policy is None:
        st.info("Set any optional preferences, then choose Generate recommendations.")
        return
    decisions = display_image_recommendations(policy, widget_token=widget_token)
    decisions_sig = decision_signature(policy, decisions)
    sync_image_approval_signature(st.session_state, decisions_sig)
    approved_ids = approved_image_recommendation_ids(policy, decisions)
    st.caption(f"{len(approved_ids)} recommendation(s) explicitly approved. Recommendations are not executions.")

    if st.button("Execute approved recommendations", type="primary", key=f"image_execute_{widget_token}"):
        effective_policy = policy_with_decisions(policy, decisions)
        try:
            with st.spinner("Executing explicitly approved image operations..."):
                bundle = execute_image_workflow(
                    load_result, effective_policy, approved_ids, execute_requested=True,
                )
            if bundle is not None:
                st.session_state["image_state_effective_policy"] = effective_policy
                st.session_state["image_state_preprocessing_result"] = bundle.preprocessing_result
                st.session_state["image_state_impact_result"] = bundle.impact_result
                st.session_state["image_state_processing_duration_seconds"] = bundle.processing_duration_seconds
        except Exception as error:
            st.error(f"Image preprocessing could not be completed: {error}")

    result: ImagePreprocessingResult | None = st.session_state.get("image_state_preprocessing_result")
    if result is None:
        return
    _show_execution_status(result)
    display_image_comparison(load_result, result)
    impact = st.session_state.get("image_state_impact_result")
    if impact is not None:
        display_image_impact(impact)
    try:
        png_bytes = encode_processed_png(result.image)
    except ValueError as error:
        st.info(f"PNG download unavailable: {error}")
    else:
        filename = processed_png_filename(load_result.metadata.filename if load_result.metadata else None)
        st.download_button(
            "Download processed PNG", data=png_bytes, file_name=filename,
            mime="image/png", key=f"image_download_{widget_token}",
        )
