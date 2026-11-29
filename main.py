"""Streamlit entry point for the AutoPrep tabular workflow."""

import streamlit as st

from dashboard.app import run_app


st.set_page_config(page_title="AutoPrep", page_icon="👾", layout="wide")
run_app()
