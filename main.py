
import streamlit as st

st.set_page_config(
    page_title="AutoPrep",
    page_icon="🧠",
    layout="wide"
)

st.title("AutoPrep")
st.subheader(
    "A Task-Aware, Cross-Modal Data Preprocessing "
    "Intelligence System"
)

st.write(
    "Welcome to AutoPrep. Upload your dataset "
    "to begin intelligent preprocessing."
)

st.success("Application initialized successfully!")
