"""Orchestrate AutoPrep's existing tabular backend in Streamlit."""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from backend.data_loader.tabular_loader import (
    detect_excel_header_row,
    get_excel_sheet_names,
    load_tabular_dataset,
)
from backend.impact_measurement.tabular_impact import measure_tabular_impact
from backend.policy_engine.tabular_policy import (
    TabularPolicyResult,
    generate_tabular_policy,
)
from backend.preprocessing.tabular_preprocessor import (
    ApprovedOperation,
    TabularPreprocessingResult,
    preprocess_tabular_dataset,
)
from backend.profiler.tabular_profiler import (
    ColumnRef,
    TabularProfile,
    profile_tabular_dataset,
)

from dashboard.components.impact import display_impact
from dashboard.components.profile import display_frame_copy, display_profile
from dashboard.components.recommendations import (
    display_recommendations,
    recommendation_table,
)
from dashboard.state import (
    analysis_token,
    sync_analysis_identity,
    sync_approval_signature,
    sync_dataset_identity,
    sync_uploaded_file_identity,
    uploaded_file_identity,
)


def _select_target(data: pd.DataFrame, token: str) -> ColumnRef | None:
    refs = [ColumnRef(str(name), position) for position, name in enumerate(data.columns)]
    choices: list[int | None] = [None, *range(len(refs))]
    selected = st.selectbox(
        "Target column (optional)",
        choices,
        format_func=lambda position: "No target" if position is None else f"{refs[position].name} · column {position}",
        key=f"target_{token}",
        help="Select by position so duplicate column labels remain distinguishable.",
    )
    return None if selected is None else refs[selected]


def _execute_preprocessing(
    data: pd.DataFrame,
    policy: TabularPolicyResult,
    operations: list[ApprovedOperation],
) -> tuple[TabularPreprocessingResult, float]:
    started = time.perf_counter()
    result = preprocess_tabular_dataset(data, policy, operations)
    return result, time.perf_counter() - started


def _show_preprocessing_result(result: TabularPreprocessingResult) -> None:
    if result.status == "success":
        st.success("Preprocessing completed.")
    elif result.status == "partial_success":
        st.warning("Preprocessing completed with some skipped or failed operations.")
    else:
        st.error(f"Preprocessing status: {result.status}")

    if result.executed_transformations:
        st.markdown("**Executed transformations**")
        st.dataframe(pd.DataFrame([
            {"Operation": item.operation, "Column": item.column_name,
             "Position": item.column_position,
             "Before": repr(item.before_statistics), "After": repr(item.after_statistics)}
            for item in result.executed_transformations
        ]), hide_index=True, width="stretch")
    if result.skipped_transformations:
        st.markdown("**Skipped transformations**")
        st.dataframe(pd.DataFrame([
            {"Operation": item.operation, "Column": item.column_name,
             "Position": item.column_position, "Reason": item.reason}
            for item in result.skipped_transformations
        ]), hide_index=True, width="stretch")
    for warning in result.warnings:
        st.warning(warning)
    for error in result.errors:
        st.error(error)
    st.markdown("**Processed data preview**")
    st.dataframe(display_frame_copy(result.data), hide_index=True, width="stretch")


def _run_tabular_app() -> None:
    """Render upload, profile, approval, preprocessing, impact and export steps."""
    st.title("AutoPrep")
    st.caption("Inspect data quality, review each recommendation, then approve and run selected transformations.")

    uploaded_file = st.file_uploader(
        "Upload a tabular dataset", type=["csv", "xlsx", "xls", "json"],
        key="dataset_upload",
    )
    file_identity = uploaded_file_identity(uploaded_file)
    sync_uploaded_file_identity(st.session_state, file_identity)

    if uploaded_file is None:
        st.info("Upload a CSV, Excel, or JSON file to begin.")
        return

    is_excel = uploaded_file.name.lower().endswith((".xlsx", ".xls"))
    sheet_name: str | int = 0
    header_row = 0
    if is_excel:
        try:
            sheet_names = get_excel_sheet_names(uploaded_file)
            if not sheet_names:
                st.error("This workbook has no worksheets.")
                return
            excel_token = analysis_token(file_identity)
            sheet_name = st.selectbox("Worksheet", sheet_names, key=f"sheet_{excel_token}")
            suggested = detect_excel_header_row(uploaded_file, sheet_name)
            st.caption(f"Suggested header: Excel row {suggested + 1}. Review the suggestion; metadata-heavy sheets may need manual selection.")
            header_token = analysis_token((file_identity, sheet_name))
            header_row = int(st.number_input(
                "Header row (Excel row number)", min_value=1, value=suggested + 1,
                step=1, key=f"header_{header_token}",
            )) - 1
        except Exception as error:
            st.error(f"Could not inspect the Excel workbook: {error}")
            return

    dataset_identity = (file_identity, sheet_name, header_row)
    changed = sync_dataset_identity(st.session_state, dataset_identity)
    if changed or "loaded_dataset" not in st.session_state:
        try:
            with st.spinner("Loading dataset..."):
                loaded = load_tabular_dataset(
                    uploaded_file, sheet_name=sheet_name, header_row=header_row,
                )
            if loaded.status != "success" or loaded.data is None:
                st.error(loaded.error or "The selected dataset could not be loaded.")
                return
            st.session_state["loaded_dataset"] = loaded
        except Exception as error:
            st.error(f"Could not load the dataset: {error}")
            return

    loaded = st.session_state["loaded_dataset"]
    data = loaded.data
    if data is None:
        st.error("The loader returned no DataFrame.")
        return

    st.success(f"Loaded {loaded.file_name} · {loaded.rows:,} rows × {loaded.columns:,} columns · {loaded.memory_usage_mb:.3f} MB")
    token = analysis_token(dataset_identity)
    target_column = _select_target(data, token)
    analysis_identity = (dataset_identity, None if target_column is None else target_column.position)
    sync_analysis_identity(st.session_state, analysis_identity)

    if st.session_state.get("analysis_identity") != analysis_identity or "profile" not in st.session_state:
        try:
            profile = profile_tabular_dataset(data, target_column=target_column)
            policy = generate_tabular_policy(profile, target_column=target_column)
            st.session_state["profile"] = profile
            st.session_state["policy"] = policy
            st.session_state["analysis_identity"] = analysis_identity
        except Exception as error:
            st.error(f"Profiling or policy generation failed: {error}")
            return

    profile: TabularProfile = st.session_state["profile"]
    policy: TabularPolicyResult = st.session_state["policy"]
    tab_profile, tab_actions, tab_impact = st.tabs(["Dataset & profile", "Recommendations & preprocessing", "Impact & export"])

    with tab_profile:
        st.subheader("Dataset preview")
        st.dataframe(display_frame_copy(data), hide_index=True, width="stretch")
        st.subheader("Quality profile")
        display_profile(profile)

    with tab_actions:
        st.subheader("Policy recommendations")
        st.caption("Recommendations are advisory. Only operations you explicitly approve and execute will run.")
        st.dataframe(recommendation_table(policy), hide_index=True, width="stretch")
        operations, mapping_notes, signature = display_recommendations(policy, widget_token=token)
        sync_approval_signature(st.session_state, signature)
        for note in mapping_notes:
            st.info(note)
        if st.button("Execute approved operations", type="primary", key=f"execute_{token}"):
            if not operations:
                st.info("No supported operations are approved. Approve at least one supported recommendation first.")
            else:
                try:
                    result, duration = _execute_preprocessing(data, policy, operations)
                    st.session_state["preprocessing_result"] = result
                    st.session_state["processing_duration_seconds"] = duration
                    st.session_state["impact_result"] = measure_tabular_impact(
                        data, result, processing_duration_seconds=duration,
                    )
                except Exception as error:
                    st.error(f"Preprocessing failed: {error}")
        result = st.session_state.get("preprocessing_result")
        if result is not None:
            _show_preprocessing_result(result)

    with tab_impact:
        st.subheader("Measured impact")
        impact_result = st.session_state.get("impact_result")
        preprocessing_result = st.session_state.get("preprocessing_result")
        if impact_result is None or preprocessing_result is None:
            st.info("Execute at least one approved operation to see before-and-after impact and export the processed dataset.")
        else:
            display_impact(impact_result)
            csv_bytes = preprocessing_result.data.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download processed CSV", data=csv_bytes,
                file_name=f"{loaded.file_name.rsplit('.', 1)[0]}_processed.csv",
                mime="text/csv", key=f"download_{token}",
            )


def run_app() -> None:
    """Expose independent tabular and image workflows in the application."""
    from dashboard.image_app import run_image_app

    tabular_tab, image_tab = st.tabs(["Tabular Preprocessing", "2D Image Preprocessing"])
    with tabular_tab:
        _run_tabular_app()
    with image_tab:
        run_image_app()

