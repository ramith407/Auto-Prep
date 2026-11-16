import pandas as pd
import streamlit as st

from backend.data_loader.tabular_loader import (
    detect_excel_header_row,
    get_excel_sheet_names,
    load_tabular_dataset,
)

st.set_page_config(
    page_title="AutoPrep",
    page_icon="👾",
    layout="wide"
)

st.title("AutoPrep")
st.subheader(
    "Intelligent Data Preprocessing System"
)

st.write("Upload a tabular dataset to get started.")

uploaded_file = st.file_uploader(
    "Choose your dataset",
    type=["csv", "xlsx", "xls", "json"]
)

if uploaded_file is not None:

    excel_options = {}
    is_excel = uploaded_file.name.lower().endswith((".xlsx", ".xls"))
    if is_excel:
        try:
            sheet_names = get_excel_sheet_names(uploaded_file)
            selected_sheet = st.selectbox("Worksheet", sheet_names, key="excel_sheet")
            suggestion = detect_excel_header_row(uploaded_file, selected_sheet)
            st.caption(f"Suggested header row: {suggestion + 1} (Excel row numbering). Review and adjust if needed.")
            header_row = st.number_input(
                "Header row (Excel row number)", min_value=1,
                value=suggestion + 1, step=1, key="excel_header_row",
                help="Choose the row containing the column names.",
            )
            excel_options = {"sheet_name": selected_sheet, "header_row": int(header_row) - 1}
        except Exception as error:
            st.error(str(error))
            st.stop()

    with st.spinner("Loading dataset..."):

        result = load_tabular_dataset(uploaded_file, **excel_options)

    if result.status == "success":

        st.success("Dataset loaded successfully!")

        col1, col2, col3 = st.columns(3)

        col1.metric("Rows", result.rows)
        col2.metric("Columns", result.columns)
        col3.metric(
            "Memory Usage",
            f"{result.memory_usage_mb:.3f} MB"
        )

        st.subheader("Dataset Preview")

        display_df = result.data.head(10).copy()

        # Convert mixed object columns to strings for display only
        for col in display_df.columns:
            if display_df[col].dtype == "object":
                display_df[col] = display_df[col].map(
                    lambda value: (
                        str(value) if pd.notna(value) else None
                    )
                )

        st.dataframe(
            display_df,
            width="stretch"
        )

        st.subheader("Column Information")

        st.json(result.data_types)

    else:
        st.error(result.error)
