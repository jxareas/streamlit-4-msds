# app.py

import streamlit as st

from siprogen.ui.risk import render_risk_tab
from siprogen.ui.chat import inject_chat_css

st.set_page_config(page_title="GenAI PoC", layout="wide")
inject_chat_css()

disclaimer_text = (
    "ℹ️ **Demo Mode**: This application uses public & synthetic data **for demonstration purposes** only. No proprietary company data is being used."
)
st.info(disclaimer_text)

tab1, = st.tabs(["📊 Home Credit Risk"])

# %% ------------- Tab 1: Home Credit Default Risk Prediction -----------------------------------------------------------------

with tab1:
    render_risk_tab()