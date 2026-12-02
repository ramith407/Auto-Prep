"""Streamlit orchestration for the independent single-image workflow."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json

import pandas as pd

import streamlit as st

from backend.data_loader.image_loader import load_image
from backend.policy_engine.image_policy import (
    ImagePolicyConfig, evaluate_image_workflow_policy, generate_image_policy,
)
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
from dashboard.image_workflow import execute_image_workflow, profile_preprocessed_image
from dashboard.components.image_workflow_requirements import (
    display_requirement_checks,
    sync_image_task_approval_signature,
    sync_image_workflow_requirements,
    workflow_requirement_controls,
)
from dashboard.image_batch_workflow import (
    DEFAULT_MAX_BATCH_ENCODED_BYTES,
    DEFAULT_MAX_BATCH_IMAGES,
    process_image_batch,
    sync_image_batch_selection,
    sync_image_batch_signature,
)
from dashboard.image_batch_export import (
    DEFAULT_MAX_BATCH_ZIP_BYTES,
    build_image_batch_zip,
)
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


def _batch_upload_identity(uploads) -> tuple[tuple[str, str], ...] | None:
    """Hash uploaded content in chunks without changing stream positions."""
    if not uploads:
        return None
    identity = []
    for upload in uploads:
        stream_hash = sha256()
        original_position = upload.tell()
        try:
            upload.seek(0)
            while True:
                chunk = upload.read(1024 * 1024)
                if not chunk:
                    break
                stream_hash.update(chunk)
        finally:
            upload.seek(original_position)
        identity.append((str(upload.name), stream_hash.hexdigest()))
    return tuple(identity)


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
    _run_batch_section()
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
                st.session_state["image_state_profile_config"] = profile_config
        except Exception as error:
            st.error(f"Image profiling failed: {error}")
            return

    profile = st.session_state.get("image_state_profile")
    if profile is None:
        st.info("Choose Profile image to calculate the image statistics and quality indicators.")
        return
    display_image_profile(profile)

    task_requirements, raw_requirements_signature, requirement_errors = workflow_requirement_controls(widget_token)
    task_signature = _signature((st.session_state.get("image_state_profile_signature"), raw_requirements_signature))
    sync_image_workflow_requirements(st.session_state, task_signature)
    for error in requirement_errors:
        st.error(error)
    if st.button("Evaluate workflow requirements", key=f"image_task_evaluate_{widget_token}", disabled=bool(requirement_errors)):
        try:
            with st.spinner("Comparing the stored profile with workflow requirements..."):
                st.session_state["image_state_task_policy"] = evaluate_image_workflow_policy(profile, task_requirements)
            st.session_state["image_state_task_policy_signature"] = task_signature
        except Exception as error:
            st.error(f"Task-aware policy evaluation failed: {error}")

    task_policy = st.session_state.get("image_state_task_policy")
    if task_policy is not None and st.session_state.get("image_state_task_policy_signature") == task_signature:
        st.subheader("Task-aware policy evaluation")
        display_requirement_checks(task_policy)
        task_decisions = display_image_recommendations(task_policy, widget_token=f"task_{widget_token}")
        task_decisions_signature = decision_signature(task_policy, task_decisions)
        sync_image_task_approval_signature(st.session_state, task_decisions_signature)
        task_approved_ids = approved_image_recommendation_ids(task_policy, task_decisions)
        st.caption(f"{len(task_approved_ids)} task-aware recommendation(s) explicitly approved.")
        if st.button("Execute approved task-aware recommendations", type="primary", key=f"image_task_execute_{widget_token}"):
            effective_task_policy = policy_with_decisions(task_policy, task_decisions)
            try:
                with st.spinner("Executing explicitly approved task-aware operations..."):
                    task_bundle = execute_image_workflow(
                        load_result, effective_task_policy, task_approved_ids, execute_requested=True,
                    )
                if task_bundle is not None:
                    st.session_state["image_state_task_effective_policy"] = effective_task_policy
                    st.session_state["image_state_task_preprocessing_result"] = task_bundle.preprocessing_result
                    st.session_state["image_state_task_impact_result"] = task_bundle.impact_result
                    st.session_state["image_state_task_processing_duration_seconds"] = task_bundle.processing_duration_seconds
                    st.session_state["image_state_task_post_profile"] = profile_preprocessed_image(
                        load_result, task_bundle.preprocessing_result,
                        st.session_state.get("image_state_profile_config"),
                    )
            except Exception as error:
                st.error(f"Task-aware preprocessing could not be completed: {error}")

        task_result: ImagePreprocessingResult | None = st.session_state.get("image_state_task_preprocessing_result")
        if task_result is not None:
            st.markdown("**Task-aware execution result**")
            _show_execution_status(task_result)
            display_image_comparison(load_result, task_result)
            task_impact = st.session_state.get("image_state_task_impact_result")
            if task_impact is not None:
                display_image_impact(task_impact)
            post_profile = st.session_state.get("image_state_task_post_profile")
            if post_profile is not None:
                st.markdown("**Postprocessing workflow requirement check**")
                post_policy = evaluate_image_workflow_policy(post_profile, task_requirements)
                display_requirement_checks(post_policy)
            try:
                task_png = encode_processed_png(task_result.image)
            except ValueError as error:
                st.info(f"Task-aware PNG download unavailable: {error}")
            else:
                st.download_button(
                    "Download task-aware processed PNG", data=task_png,
                    file_name=processed_png_filename(load_result.metadata.filename if load_result.metadata else None),
                    mime="image/png", key=f"image_task_download_{widget_token}",
                )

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


def _run_batch_section() -> None:
    """Offer one-time operation approval for an explicitly selected image batch."""
    with st.expander("Batch processing · reusable policy for multiple images", expanded=False):
        st.caption(
            "Choose image files and approve operation types once for this batch. "
            "Each image still gets its own profile and recommendations; anything outside the selected policy is held for review."
        )
        uploads = st.file_uploader(
            "Select multiple PNG, JPG, or JPEG images", type=["png", "jpg", "jpeg"],
            accept_multiple_files=True, key="image_batch_upload",
        )
        identity = _batch_upload_identity(uploads)
        generation = sync_image_batch_selection(st.session_state, identity)
        if not uploads:
            st.info("Select multiple images to configure a batch.")
            return
        token = analysis_token((identity, generation))
        config, notes = image_policy_controls(f"batch_{token}")
        for note in notes:
            st.info(note)
        supported = ["clahe", "intensity_normalization", "denoising", "resizing", "grayscale_conversion"]
        approved_operations = st.multiselect(
            "Approve these operation types for this batch",
            supported,
            key=f"image_batch_operations_{token}",
            help="This is an explicit, batch-scoped allowlist. Only operations recommended for an individual image can run.",
        )
        limit_columns = st.columns(3)
        max_images = int(limit_columns[0].number_input(
            "Maximum images", min_value=1, max_value=1000, value=DEFAULT_MAX_BATCH_IMAGES,
            step=1, key=f"image_batch_limit_count_{token}",
        ))
        max_upload_mib = int(limit_columns[1].number_input(
            "Maximum total upload (MiB)", min_value=1, max_value=1024,
            value=DEFAULT_MAX_BATCH_ENCODED_BYTES // (1024 * 1024), step=16,
            key=f"image_batch_limit_upload_{token}",
        ))
        max_zip_mib = int(limit_columns[2].number_input(
            "Maximum ZIP output (MiB)", min_value=1, max_value=1024,
            value=DEFAULT_MAX_BATCH_ZIP_BYTES // (1024 * 1024), step=16,
            key=f"image_batch_limit_zip_{token}",
        ))
        batch_signature = _signature((
            identity, asdict(config), approved_operations, max_images, max_upload_mib, max_zip_mib,
        ))
        sync_image_batch_signature(st.session_state, batch_signature)
        st.warning(
            "Review the chosen operations and limits before running. A selected operation may affect each image where the policy recommends it. "
            f"Defaults: {DEFAULT_MAX_BATCH_IMAGES} images, "
            f"{DEFAULT_MAX_BATCH_ENCODED_BYTES // (1024 * 1024)} MiB encoded upload, "
            f"{DEFAULT_MAX_BATCH_ZIP_BYTES // (1024 * 1024)} MiB ZIP."
        )
        if st.button("Run batch policy", type="primary", key=f"image_batch_run_{token}"):
            try:
                with st.spinner(f"Profiling and processing {len(uploads)} images..."):
                    st.session_state["image_batch_result"] = process_image_batch(
                        [(item.name, item) for item in uploads],
                        policy_config=config,
                        approved_operations=approved_operations,
                        max_images=max_images,
                        max_total_encoded_bytes=max_upload_mib * 1024 * 1024,
                    )
                    st.session_state.pop("image_batch_export_result", None)
            except Exception as error:
                st.error(f"Batch could not be started: {error}")
        result = st.session_state.get("image_batch_result")
        if result is None:
            return
        st.write(
            f"Batch contains {result.total} image(s): {result.succeeded} completed with transformations "
            f"({result.processed_with_review} also have recommendations for review), "
            f"{result.needs_review} need review before processing, "
            f"{result.partial_failure} partial failure(s), {result.failed} failed, "
            f"{result.no_operations_executed} with no executed operations. "
            f"Encoded upload total: {result.encoded_upload_bytes:,} bytes."
        )
        rows = []
        for item in result.items:
            counts = item.preprocessing_result.operation_counts if item.preprocessing_result else {}
            rows.append({
                "Image": item.filename,
                "Status": item.status,
                "Recommended": len(item.policy_result.recommendations) if item.policy_result else 0,
                "Executed": counts.get("executed", 0),
                "Review reasons": "; ".join(item.review_reasons),
                "Error": item.error or "",
                "Impact error": item.impact_error or "",
                "Export": item.export_status,
                "Export error": item.export_error or "",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        review_items = [item for item in result.items if item.status == "needs_review"]
        if review_items:
            with st.expander("Review queue", expanded=True):
                for item in review_items:
                    st.markdown(f"**{item.filename}**")
                    for reason in item.review_reasons:
                        st.write(f"- {reason}")
                    if item.policy_result:
                        st.dataframe(pd.DataFrame([
                            {"Operation": rec.operation, "Risk": rec.risk_level,
                             "Explanation": rec.explanation,
                             "Additional configuration": "; ".join(rec.additional_configuration_needed)}
                            for rec in item.policy_result.recommendations
                        ]), hide_index=True, width="stretch")
        if "image_batch_export_result" not in st.session_state:
            try:
                st.session_state["image_batch_export_result"] = build_image_batch_zip(
                    result.items, max_zip_bytes=max_zip_mib * 1024 * 1024,
                )
            except Exception as error:
                st.error(f"Could not build the batch ZIP: {type(error).__name__}: {error}")
                return
        export = st.session_state["image_batch_export_result"]
        st.markdown("**ZIP export summary**")
        st.write(f"Included: {len(export.included)} · Excluded: {len(export.excluded)} · Export failures: {len(export.failures)}")
        if export.included:
            st.dataframe(pd.DataFrame(export.included), hide_index=True, width="stretch")
        if export.excluded:
            st.dataframe(pd.DataFrame(export.excluded), hide_index=True, width="stretch")
        if export.failures:
            st.error("Some images could not be encoded or added to the ZIP.")
            st.dataframe(pd.DataFrame(export.failures), hide_index=True, width="stretch")
        if export.archive_error:
            st.error(f"ZIP archive creation failed: {export.archive_error}")
        if export.archive_bytes is not None:
            st.download_button(
                "Download processed batch as ZIP", data=export.archive_bytes,
                file_name="autoprep_processed_images.zip", mime="application/zip",
                key=f"image_batch_download_{token}",
            )
        else:
            st.info("No successfully processed images are available to export.")
