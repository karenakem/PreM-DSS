import streamlit as st
import pandas as pd
import sqlite3
from pathlib import Path
import base64
from datetime import datetime, timezone

import plotly.graph_objects as go
from plotly.subplots import make_subplots


APP_DIR = Path(__file__).resolve().parent
DATABASE_PATH = APP_DIR / "predictive_maintenance.db"

from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="PreM-DSS | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# VISUAL DESIGN — PreM-DSS
# ==================================================

st.markdown(
    """
    <style>
    /* ---------- App shell ---------- */
    .stApp {
    background: var(--background-color, #F6F8FC);
    color: var(--text-color, #17233C);
    }

    [data-testid="stHeader"] {
        background: rgba(246, 248, 252, 0.92);
    }

    .block-container {
        max-width: 1500px;
        padding-top: 1.7rem;
        padding-bottom: 3rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] {
        background: #F0F3F8;
        border-right: 1px solid #E0E6EF;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.25rem;
    }

    [data-testid="stSidebar"] h1 {
        color: #102A56;
        font-size: 1.65rem;
        letter-spacing: -0.02em;
    }

    [data-testid="stSidebar"] p {
        color: #667085;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        border-radius: 9px;
        padding: 0.28rem 0.45rem;
        margin-bottom: 0.08rem;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: #E5ECF8;
    }

    /* ---------- Typography ---------- */
    h1, h2, h3 {
        color: #102A56;
        letter-spacing: -0.02em;
    }

    h1 {
        font-size: 2.15rem !important;
        margin-bottom: 0.15rem !important;
    }

    h2 {
        font-size: 1.45rem !important;
    }

    h3 {
        font-size: 1.12rem !important;
    }

    /* ---------- Metric cards ---------- */
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E5EAF2;
        border-radius: 14px;
        padding: 1rem 1.05rem;
        box-shadow: 0 3px 12px rgba(16, 42, 86, 0.055);
        min-height: 105px;
    }

    [data-testid="stMetricLabel"] {
        color: #667085;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: #102A56;
        font-weight: 750;
    }

    /* ---------- Data / chart surfaces ---------- */
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        background: #FFFFFF;
        border: 1px solid #E5EAF2;
        border-radius: 12px;
        overflow: hidden;
    }

    [data-testid="stVegaLiteChart"],
    [data-testid="stArrowVegaLiteChart"] {
        background: #FFFFFF;
        border: 1px solid #E5EAF2;
        border-radius: 14px;
        padding: 0.65rem;
        box-shadow: 0 2px 10px rgba(16, 42, 86, 0.035);
    }

    /* ---------- Inputs ---------- */
    [data-baseweb="select"] > div,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input {
        border-radius: 9px !important;
    }

    /* ---------- Buttons ---------- */
    .stButton > button {
        border-radius: 9px;
        min-height: 2.7rem;
        font-weight: 650;
        border: 1px solid #2E7DE9;
    }

    .stButton > button[kind="primary"] {
        background: #2E7DE9;
        color: white;
    }

    .stButton > button[kind="primary"]:hover {
        background: #246AC8;
        border-color: #246AC8;
    }

    /* ---------- Alerts ---------- */
    [data-testid="stAlert"] {
        border-radius: 12px;
        border-width: 1px;
    }

    /* ---------- Dividers ---------- */
    hr {
        border-color: #E5EAF2 !important;
        margin-top: 1.5rem !important;
        margin-bottom: 1.5rem !important;
    }

    /* ---------- Custom brand/header ---------- */
    .prem-brand {
        padding: 0.2rem 0 0.65rem 0;
    }

    .prem-brand-title {
        color: #102A56;
        font-size: 1.72rem;
        font-weight: 800;
        line-height: 1.05;
        letter-spacing: -0.03em;
    }

    .prem-brand-subtitle {
        color: #667085;
        font-size: 0.82rem;
        line-height: 1.35;
        margin-top: 0.35rem;
    }

    .prem-page-header {
        background: linear-gradient(90deg, #FFFFFF 0%, #F1F6FD 100%);
        border: 1px solid #E4EAF3;
        border-radius: 16px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 3px 14px rgba(16, 42, 86, 0.045);
    }

    .prem-page-title {
        color: #102A56;
        font-size: 2rem;
        font-weight: 800;
        line-height: 1.15;
        letter-spacing: -0.03em;
        margin-bottom: 0.28rem;
    }

    .prem-page-subtitle {
        color: #667085;
        font-size: 0.98rem;
        line-height: 1.45;
    }

    .prem-eyebrow {
        color: #2E7DE9;
        font-size: 0.75rem;
        font-weight: 750;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.3rem;
    }

    /* ---------- Dashboard KPI cards ---------- */
    .prem-kpi {
        border-radius: 14px;
        padding: 1rem 1.05rem;
        min-height: 112px;
        border: 1px solid rgba(16,42,86,0.06);
        box-shadow: 0 3px 12px rgba(16,42,86,0.04);
    }

    .prem-kpi.blue { background: #EAF5FF; }
    .prem-kpi.green { background: #EAF8F1; }
    .prem-kpi.red { background: #FFF0F0; }
    .prem-kpi.purple { background: #F2EEFF; }

    .prem-kpi-label {
        color: #5F6B7A;
        font-size: 0.83rem;
        font-weight: 650;
        margin-bottom: 0.32rem;
    }

    .prem-kpi-value {
        color: #102A56;
        font-size: 1.75rem;
        line-height: 1.1;
        font-weight: 800;
    }

    .prem-kpi-note {
        color: #667085;
        font-size: 0.76rem;
        margin-top: 0.28rem;
    }

    /* ---------- Small-screen handling ---------- */
    @media (max-width: 900px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }
        .prem-page-title {
            font-size: 1.65rem;
        }
    }

    /* ---------- Professional sidebar navigation ---------- */
    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 0.18rem;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label {
        position: relative;
        min-height: 42px;
        border-radius: 9px;
        padding: 0.58rem 0.65rem 0.58rem 2.75rem !important;
        margin: 0.02rem 0;
        cursor: pointer;
        transition: background 0.15s ease, box-shadow 0.15s ease;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label:hover {
        background: #E4ECF8;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
        background: #2E7DE9 !important;
        box-shadow: 0 3px 8px rgba(46,125,233,0.18);
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label p {
        color: #26364F !important;
        font-size: 0.91rem !important;
        font-weight: 540 !important;
        margin: 0 !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) p {
        color: #FFFFFF !important;
        font-weight: 650 !important;
    }

    /* Hide Streamlit radio control itself, but keep label clickable */
    [data-testid="stSidebar"] [role="radiogroup"] > label [data-testid="stRadio"] {
        display: none !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child:not(:last-child) {
        display: none !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label::before {
        content: "";
        position: absolute;
        left: 0.88rem;
        top: 50%;
        transform: translateY(-50%);
        width: 18px;
        height: 18px;
        background-color: #26364F;
        -webkit-mask-repeat: no-repeat;
        -webkit-mask-position: center;
        -webkit-mask-size: contain;
        mask-repeat: no-repeat;
        mask-position: center;
        mask-size: contain;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked)::before {
        background-color: #FFFFFF;
    }

    /* 1 Dashboard */
    [data-testid="stSidebar"] [role="radiogroup"] > label:nth-of-type(1)::before {
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M12 3 2.5 11h2.2v10h5.8v-6h3v6h5.8V11h2.2L12 3Z'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M12 3 2.5 11h2.2v10h5.8v-6h3v6h5.8V11h2.2L12 3Z'/%3E%3C/svg%3E");
    }

    /* 2 Prediction */
    [data-testid="stSidebar"] [role="radiogroup"] > label:nth-of-type(2)::before {
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M4 19h16v2H2V3h2v16Zm2-3.2 4.1-4.1 3 3 5.5-6.2 1.5 1.3-6.9 7.8-3.1-3.1-2.7 2.7L6 15.8Z'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M4 19h16v2H2V3h2v16Zm2-3.2 4.1-4.1 3 3 5.5-6.2 1.5 1.3-6.9 7.8-3.1-3.1-2.7 2.7L6 15.8Z'/%3E%3C/svg%3E");
    }

    /* 3 Risk */
    [data-testid="stSidebar"] [role="radiogroup"] > label:nth-of-type(3)::before {
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M12 2 1 21h22L12 2Zm1 15h-2v2h2v-2Zm0-7h-2v5h2v-5Z'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M12 2 1 21h22L12 2Zm1 15h-2v2h2v-2Zm0-7h-2v5h2v-5Z'/%3E%3C/svg%3E");
    }

    /* 4 Live */
    [data-testid="stSidebar"] [role="radiogroup"] > label:nth-of-type(4)::before {
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M2 13h4l2-7 4 13 3-9 2 3h5v2h-6l-.5-.5-2.8 8.4L8 9.5 7.5 15H2v-2Z'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M2 13h4l2-7 4 13 3-9 2 3h5v2h-6l-.5-.5-2.8 8.4L8 9.5 7.5 15H2v-2Z'/%3E%3C/svg%3E");
    }

    /* 5 Analysis */
    [data-testid="stSidebar"] [role="radiogroup"] > label:nth-of-type(5)::before {
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M3 20h18v2H1V2h2v18Zm3-2H4v-6h2v6Zm5 0H8V8h3v10Zm5 0h-3V4h3v14Zm5 0h-3v-8h3v8Z'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M3 20h18v2H1V2h2v18Zm3-2H4v-6h2v6Zm5 0H8V8h3v10Zm5 0h-3V4h3v14Zm5 0h-3v-8h3v8Z'/%3E%3C/svg%3E");
    }

    /* 6 Validation */
    [data-testid="stSidebar"] [role="radiogroup"] > label:nth-of-type(6)::before {
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M12 2 4 5v6c0 5.1 3.4 9.8 8 11 4.6-1.2 8-5.9 8-11V5l-8-3Zm-1 14-4-4 1.4-1.4L11 13.2l4.6-4.6L17 10l-6 6Z'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M12 2 4 5v6c0 5.1 3.4 9.8 8 11 4.6-1.2 8-5.9 8-11V5l-8-3Zm-1 14-4-4 1.4-1.4L11 13.2l4.6-4.6L17 10l-6 6Z'/%3E%3C/svg%3E");
    }

    /* 7 Performance */
    [data-testid="stSidebar"] [role="radiogroup"] > label:nth-of-type(7)::before {
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M12 3a9 9 0 0 0-9 9c0 2.5 1 4.8 2.6 6.4l1.4-1.4A7 7 0 1 1 19 12c0 1.9-.8 3.7-2 5l1.4 1.4A9 9 0 0 0 12 3Zm5 5-6 3 2 2 4-5Z'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M12 3a9 9 0 0 0-9 9c0 2.5 1 4.8 2.6 6.4l1.4-1.4A7 7 0 1 1 19 12c0 1.9-.8 3.7-2 5l1.4 1.4A9 9 0 0 0 12 3Zm5 5-6 3 2 2 4-5Z'/%3E%3C/svg%3E");
    }

    /* 8 Data */
    [data-testid="stSidebar"] [role="radiogroup"] > label:nth-of-type(8)::before {
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M12 2C7 2 3 3.8 3 6v12c0 2.2 4 4 9 4s9-1.8 9-4V6c0-2.2-4-4-9-4Zm0 2c4.3 0 7 .9 7 2s-2.7 2-7 2-7-.9-7-2 2.7-2 7-2Zm0 16c-4.3 0-7-.9-7-2v-2.2c1.7 1 4.2 1.7 7 1.7s5.3-.7 7-1.7V18c0 1.1-2.7 2-7 2Zm0-4.5c-4.3 0-7-.9-7-2v-2.2c1.7 1 4.2 1.7 7 1.7s5.3-.7 7-1.7v2.2c0 1.1-2.7 2-7 2Z'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M12 2C7 2 3 3.8 3 6v12c0 2.2 4 4 9 4s9-1.8 9-4V6c0-2.2-4-4-9-4Zm0 2c4.3 0 7 .9 7 2s-2.7 2-7 2-7-.9-7-2 2.7-2 7-2Zm0 16c-4.3 0-7-.9-7-2v-2.2c1.7 1 4.2 1.7 7 1.7s5.3-.7 7-1.7V18c0 1.1-2.7 2-7 2Zm0-4.5c-4.3 0-7-.9-7-2v-2.2c1.7 1 4.2 1.7 7 1.7s5.3-.7 7-1.7v2.2c0 1.1-2.7 2-7 2Z'/%3E%3C/svg%3E");
    }

    /* Dashboard hero */
    .prem-hero {
        min-height: 175px;
        border-radius: 16px;
        padding: 1.65rem 1.7rem;
        margin-bottom: 1.25rem;
        border: 1px solid #E4EAF3;
        background-size: cover;
        background-position: center right;
        box-shadow: 0 3px 14px rgba(16,42,86,0.05);
        display: flex;
        align-items: center;
    }

    .prem-hero-content {
        max-width: 58%;
    }

    .prem-hero-kicker {
        color: #2E7DE9;
        font-size: 0.76rem;
        font-weight: 750;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.32rem;
    }

    .prem-hero-title {
        color: #102A56;
        font-size: 2.45rem;
        font-weight: 850;
        letter-spacing: -0.04em;
        line-height: 1.05;
        margin-bottom: 0.3rem;
    }

    .prem-hero-subtitle {
        color: #102A56;
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 0.38rem;
    }

    .prem-hero-copy {
        color: #5F6B7A;
        font-size: 0.9rem;
        line-height: 1.45;
        max-width: 560px;
    }


    .prem-brand-title {
        display: flex;
        align-items: center;
        gap: 0.55rem;
    }
    .prem-brand-title::before {
        content: "";
        width: 22px;
        height: 22px;
        display: inline-block;
        background-color: #102A56;
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M19.4 13a7.8 7.8 0 0 0 .1-1 7.8 7.8 0 0 0-.1-1l2.1-1.6-2-3.4-2.5 1a7.2 7.2 0 0 0-1.7-1L15 3.3h-4L10.6 6a7.2 7.2 0 0 0-1.7 1l-2.5-1-2 3.4L6.5 11a7.8 7.8 0 0 0-.1 1 7.8 7.8 0 0 0 .1 1l-2.1 1.6 2 3.4 2.5-1a7.2 7.2 0 0 0 1.7 1l.4 2.7h4l.4-2.7a7.2 7.2 0 0 0 1.7-1l2.5 1 2-3.4L19.4 13ZM13 15.5A3.5 3.5 0 1 1 13 8a3.5 3.5 0 0 1 0 7.5Z'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='black' d='M19.4 13a7.8 7.8 0 0 0 .1-1 7.8 7.8 0 0 0-.1-1l2.1-1.6-2-3.4-2.5 1a7.2 7.2 0 0 0-1.7-1L15 3.3h-4L10.6 6a7.2 7.2 0 0 0-1.7 1l-2.5-1-2 3.4L6.5 11a7.8 7.8 0 0 0-.1 1 7.8 7.8 0 0 0 .1 1l-2.1 1.6 2 3.4 2.5-1a7.2 7.2 0 0 0 1.7 1l.4 2.7h4l.4-2.7a7.2 7.2 0 0 0 1.7-1l2.5 1 2-3.4L19.4 13ZM13 15.5A3.5 3.5 0 1 1 13 8a3.5 3.5 0 0 1 0 7.5Z'/%3E%3C/svg%3E");
        -webkit-mask-repeat: no-repeat;
        -webkit-mask-position: center;
        -webkit-mask-size: contain;
        mask-repeat: no-repeat;
        mask-position: center;
        mask-size: contain;
    }


    /* Reliable menu icon treatment */
    [data-testid="stSidebar"] [role="radiogroup"] > label::before {
        display: none !important;
        content: none !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label {
        padding-left: 0.75rem !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child {
        display: none !important;
        width: 0 !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label p {
        font-family: Arial, "Segoe UI Symbol", sans-serif !important;
        font-size: 0.91rem !important;
        letter-spacing: 0 !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
        background: #2E7DE9 !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) p {
        color: white !important;
    }

</style>
    """,
    unsafe_allow_html=True
)


def get_banner_data_uri():
    """Load the local factory banner and return a browser-safe data URI."""
    banner_path = Path(__file__).resolve().parent / "prem_dss_factory_banner.png"
    if not banner_path.exists():
        return ""
    encoded = base64.b64encode(banner_path.read_bytes()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def page_header(title, subtitle, eyebrow="PreM-DSS"):
    st.markdown(
        f"""
        <div class="prem-page-header">
            <div class="prem-eyebrow">{eyebrow}</div>
            <div class="prem-page-title">{title}</div>
            <div class="prem-page-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# 2. LOAD DATA FROM SQLITE DATABASE
# ==================================================

@st.cache_data(show_spinner=False)
def load_machine_data(database_signature):
    # Signature invalidates the cache when the SQLite file changes.
    with sqlite3.connect(DATABASE_PATH) as connection:
        return pd.read_sql_query("SELECT * FROM machine_data", connection)


def database_signature():
    # Stable across engineer-decision writes; restart/redeploy after changing source data.
    return "machine_data_v1"


df = load_machine_data(database_signature())

# Train once per dataset version, rather than on every Streamlit rerun.
@st.cache_resource(show_spinner="Preparing LightGBM model...")
def prepare_lightgbm_model(database_version):
    training_df = load_machine_data(database_version)
    feature_columns = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    X = training_df[feature_columns].copy()

    y = training_df["Machine failure"]

    # One-hot encode product type
    X_encoded = pd.get_dummies(
        X,
        columns=["Type"],
        dtype=int
    )

    # Rename columns to safe feature names
    X_encoded = X_encoded.rename(
        columns={
            "Air temperature [K]": "Air_temperature",
            "Process temperature [K]": "Process_temperature",
            "Rotational speed [rpm]": "Rotational_speed",
            "Torque [Nm]": "Torque",
            "Tool wear [min]": "Tool_wear"
        }
    )

    # Same 90/10 split used in our experiments
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded,
        y,
        test_size=0.10,
        random_state=42,
        stratify=y
    )

    # Create LightGBM model
    model = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=-1,
        random_state=42,
        class_weight="balanced",
        verbosity=-1,
        n_jobs=2
    )

    # Train model
    model.fit(
        X_train,
        y_train
    )
    y_prob = model.predict_proba(X_test)[:, 1]

    return model, X_train, X_test, y_train, y_test, y_prob


model, X_train, X_test, y_train, y_test, y_prob = prepare_lightgbm_model(database_signature())

# ==========================================
# LIGHTGBM MODEL VALIDATION
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Provisional alert threshold; the test-set comparison is exploratory.
ALERT_THRESHOLD = 0.60

def risk_category(probability_percent):
    if probability_percent < 20:
        return "LOW"
    if probability_percent < 40:
        return "MODERATE"
    if probability_percent < 70:
        return "HIGH"
    return "CRITICAL"


def evaluation_at(threshold):
    predicted = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
    return {"threshold": threshold, "tn": int(tn), "fp": int(fp),
            "fn": int(fn), "tp": int(tp),
            "accuracy": accuracy_score(y_test, predicted),
            "precision": precision_score(y_test, predicted, zero_division=0),
            "recall": recall_score(y_test, predicted, zero_division=0),
            "f1": f1_score(y_test, predicted, zero_division=0)}


alert_evaluation = evaluation_at(ALERT_THRESHOLD)
standard_evaluation = evaluation_at(0.50)
threshold_evaluations = [evaluation_at(t) for t in
                         [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]]

# ==================================================
# 4. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.markdown(
    """
    <div class="prem-brand">
        <div class="prem-brand-title">PreM-DSS</div>
        <div class="prem-brand-subtitle">
            Predictive Maintenance<br>Decision Support System
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

menu_options = {
    "Dashboard": "Dashboard",
    "Check a Reading": "Check a Reading",
    "Machine Monitor — Simulation": "Simulated Control Room",
    "Historical Analysis": "Historical Analysis",
    "Model Results & Limitations": "Model Results & Limitations",
}

if st.session_state.get("main_navigation") not in menu_options:
    st.session_state["main_navigation"] = "Dashboard"

selected_menu = st.sidebar.radio(
    "Navigation",
    list(menu_options.keys()),
    key="main_navigation"
)

page = menu_options[selected_menu]

st.sidebar.divider()
st.sidebar.caption("AI4I Predictive Maintenance Project")

# ==================================================
# PAGE 1 — DASHBOARD
# ==================================================


# Detailed, plain-language help. Collapsed by default to keep the working screen compact.
PAGE_GUIDES = {'dashboard': [('Start here — What is PreM-DSS, and what problem does it address?',
                'PreM-DSS means **Predictive Maintenance Decision Support System**. The project '
                'explores how operating readings can help a person identify conditions associated '
                'with machine failure and decide what to inspect.\n'
                '\n'
                'Imagine a production machine turning a cutting tool. A worker wants to know '
                'whether the operating conditions deserve attention. The application brings '
                'together recorded examples, an AI prediction method, a monitoring demonstration, '
                'and human review.\n'
                '\n'
                '**Maintenance** means checking, servicing, or repairing equipment. **Predictive '
                'maintenance** uses condition information to guide attention. This prototype '
                'estimates failure-related scores from operating conditions. It does not predict '
                'an exact breakdown date, remaining working hours, or a guaranteed repair action.\n'
                '\n'
                'Use the menu in this order: **Dashboard** for the data overview; **Check a '
                'Reading** for one prediction; **Machine Monitor — Simulation** for the '
                'demonstration; **Historical Analysis** for recorded examples; **Model Results & '
                'Limitations** to assess what the model gets right and wrong.'),
               ('Understand the dashboard cards — Records, normal examples, failures, and failure '
                'rate',
                'The cards describe the **AI4I dataset stored in the database**. One row is one '
                'operating example. A row count is not a count of separate physical machines.\n'
                '\n'
                '**Machine Records** is the total number of examples. **Normal Operations** counts '
                'rows whose recorded Machine failure label is 0. **Machine Failures** counts rows '
                'whose label is 1. These labels are dataset answers, not new predictions produced '
                'by the dashboard.\n'
                '\n'
                '**Failure rate = failure-labelled records ÷ total records × 100.** For example, 4 '
                'failures among 100 records gives 4%. This is an illustration of the calculation, '
                'not a result being claimed for your current data.\n'
                '\n'
                'A low overall failure rate means there are many more normal than failure '
                'examples. That matters when assessing the AI: a method that nearly always says '
                '“normal” may have high accuracy while still missing failures. Read recall, '
                'precision, and missed-failure counts on the results page too.'),
               ('Read the charts — What each axis and bar means',
                'In **Machine Failure Distribution**, the horizontal categories are normal and '
                'failure; bar height is the number of records in each category. In **Failure Mode '
                'Distribution**, categories are recorded failure-mode labels and height is how '
                'often each flag occurs.\n'
                '\n'
                'The mode abbreviations mean: **TWF** tool wear failure, **HDF** heat dissipation '
                'failure, **PWF** power failure, **OSF** overstrain failure, and **RNF** random '
                'failure. Multiple mode flags can occur in one example. Do not add the bars and '
                'assume the result must equal the number of distinct failure-labelled records; '
                'examine the flags and overall label separately.\n'
                '\n'
                'For charts grouped by product or operating range, read the vertical label '
                'carefully: **count** and **percentage** answer different questions. A count shows '
                'how many examples; a rate shows the share within a group. A larger group can '
                'contain more failure records without having a higher failure rate.\n'
                '\n'
                '**L, M, and H are product quality variants**. They are not machine identities and '
                'not low, medium, and high warning levels.'),
               ('Dataset, AI, and simulation — What is real in this project?',
                'AI4I is a **synthetic dataset**: its values were generated to resemble aspects of '
                'manufacturing conditions. “Historical” in this application means existing stored '
                'examples, not verified live factory telemetry.\n'
                '\n'
                'The app uses six inputs: product type, air temperature, process temperature, '
                'rotational speed, torque, and tool wear. **LightGBM** is the method that learns '
                'patterns from examples. Here, 90% of the records are used for training and 10% '
                'are reserved from fitting as test records.\n'
                '\n'
                'The control-room demonstration creates a separate sequence of readings in code. '
                'The model checks them, but they are not original dataset rows or measurements '
                'from connected equipment.\n'
                '\n'
                'The dashboard and workflow are application work. Dataset definitions and the '
                'chosen AI method come from their respective sources. Do not call every '
                'application feature a feature of the research paper, or claim an exact '
                'reproduction of the paper without comparing its preprocessing, model settings, '
                'and evaluation procedure.')],
 'prediction': [('What happens when I check a reading?',
                 'This page checks **one set of operating conditions**. Enter the six inputs and '
                 'click **Analyze Machine**. The application sends these values to the trained '
                 'LightGBM model, receives a score, and displays an interpretation.\n'
                 '\n'
                 'The dataset contains readings and answers: the recorded failure label is 0 or 1. '
                 '**Training** means using examples to learn relationships between readings and '
                 'those answers. A **trained model** is the resulting prediction system. It is not '
                 'a separate physical machine or a person monitoring the factory.\n'
                 '\n'
                 'The current code trains on 90% of the dataset, using a reproducible split and '
                 'class weighting to give failure examples greater emphasis. A submitted reading '
                 'is processed using the same feature names and product-type encoding used for '
                 'training.\n'
                 '\n'
                 'This page does not watch a sequence or learn a new model from your single entry. '
                 'Changing a value lets you examine how the existing model responds.'),
                ('Understand all six inputs — Including K, °C, rpm, Nm, and minutes',
                 '**Product type:** choose L, M, or H. These are product quality variants, not '
                 'risk levels or different named machines.\n'
                 '\n'
                 '**Air temperature [K]:** the temperature around the process. **Process '
                 'temperature [K]:** the temperature associated with the manufacturing process. '
                 '**K means kelvin**, a temperature scale. Convert using **°C = K − 273.15**. For '
                 'example, 300 K is 26.85°C. **°C means degrees Celsius**. Enter kelvin on this '
                 'page; do not type 27 when the box expects about 300 K.\n'
                 '\n'
                 '**Rotational speed [rpm]:** revolutions per minute. At 1,500 rpm, a rotating '
                 'part makes 1,500 complete turns in one minute.\n'
                 '\n'
                 '**Torque [Nm]:** turning force, measured in newton-metres. Greater torque means '
                 'greater turning effort, although whether a value is concerning depends on the '
                 'full operating situation.\n'
                 '\n'
                 '**Tool wear [min]:** accumulated tool-use time used as a wear indicator in this '
                 'dataset. It is not remaining tool life, a countdown to failure, or the sampling '
                 'interval. The app has no vibration or pressure input.'),
                ('Interpret the output — Score, risk category, and warning threshold',
                 "The failure score summarizes the model's response to your input combination. A "
                 'higher score means the model associates those inputs more strongly with '
                 'failure-labelled examples.\n'
                 '\n'
                 'Although some labels say “probability,” do not treat the value as a verified '
                 'real-world breakdown chance. The model has not been established as a calibrated '
                 'predictor for a connected factory machine. A score of 80% does not mean 80% '
                 'physical damage, 80 minutes remaining, or failure within the next hour.\n'
                 '\n'
                 'The existing category bands are **LOW: below 20%**, **MODERATE: 20% to below '
                 '40%**, **HIGH: 40% to below 70%**, and **CRITICAL: 70% and above**. Separately, '
                 "the application's provisional single-record alert threshold is **60%**. "
                 'Therefore, a record can be called HIGH while still being below the alert '
                 'threshold.\n'
                 '\n'
                 'A recommendation is a prompt for review. It does not automatically stop '
                 'equipment, contact an engineer, or prove that a particular part needs replacing. '
                 'A low score can also be wrong.'),
                ('One result case — What influenced the prediction?',
                 "After a prediction, the explanation chart uses LightGBM's feature contributions "
                 'to show which inputs pushed this particular model result upward or downward. The '
                 'product-type contributions are combined for readability.\n'
                 '\n'
                 'A positive contribution pushes the model toward failure classification; a '
                 "negative contribution pushes it away. These contributions are on the model's "
                 '**raw score, or log-odds, scale**. They are not direct percentage-point changes, '
                 'percentages of damage, or physical measurements. The baseline and contributions '
                 'combine before conversion into the displayed probability-like score.\n'
                 '\n'
                 'A feature that influenced this prediction is not proven to have physically '
                 'caused a failure. Similarly, global feature importance on the results page '
                 'answers a different question from a contribution for this one input.\n'
                 '\n'
                 'For a simple demonstration: state the inputs, click Analyze Machine, read the '
                 'score and warning, explain the strongest displayed influences, and finish with '
                 'the human decision. Changing one input at a time is a useful sensitivity '
                 'illustration, but it does not establish causation or validate all possible '
                 'operating combinations.')],
 'control_room': [('What is running? — One fictional machine and a practice dashboard',
                   '**Demo Machine A is fictional. No real motor, cutting tool, sensor, or '
                   'production line is connected.** The code generates readings so you can '
                   'practice the monitoring workflow.\n'
                   '\n'
                   'Your dataset is still used to train the LightGBM model. The new moving '
                   'readings are generated separately, and the trained model checks them. In '
                   "everyday terms: the AI studied the dataset's examples, then checks the new "
                   'practice examples created by the simulator.\n'
                   '\n'
                   'Product type stays at M. A scripted 120-second cycle includes ordinary '
                   'operation, a brief load spike, increasing load, sustained high load, and '
                   'recovery. The sequence repeats so the demonstration can continue. This pattern '
                   'was chosen for teaching; it is not a validated physical model of a real '
                   'machine.\n'
                   '\n'
                   'There are no verified actual failures in this simulation. A warning is an '
                   'alert-rule result, not proof of a breakdown. Use Historical Analysis to '
                   'inspect original dataset failure labels.'),
                  ('Read the four panels — Temperature, speed, AI score, and status',
                   '**Temperature panel:** shows the generated process temperature. Its graph has '
                   'simulated seconds horizontally and degrees Celsius vertically. °C measures '
                   'temperature; 33°C means thirty-three degrees Celsius. The app converts the '
                   'display value from kelvin but still supplies kelvin to the model.\n'
                   '\n'
                   '**Speed panel:** shows rotational speed. Its horizontal axis is simulated '
                   'seconds and vertical axis is rpm, or complete turns per minute. A value of '
                   '1,200 rpm means 1,200 turns in one minute. A rising or falling line simply '
                   'means that displayed reading changes; direction alone does not establish a '
                   'fault.\n'
                   '\n'
                   "**AI score gauge:** shows the model's individual-reading failure score from 0% "
                   'to 100%. It is not machine health percentage or remaining useful life. The '
                   'mark at 60% identifies the provisional warning threshold.\n'
                   '\n'
                   '**Status and action panel:** communicates what the rule and pending-review '
                   'list currently require. Because the model uses temperature, speed, torque, '
                   'tool wear, air temperature, and product type together, the visible temperature '
                   'graph alone does not explain every score change. Additional inputs are '
                   'available below.'),
                  ('Use Start, Pause, Next reading, and playback speed',
                   'Press **Start** to advance readings automatically. Press **Pause** to stop '
                   'automatic advancement so you can inspect a point or submit a decision. While '
                   'paused, **Next reading** advances by one simulated sample.\n'
                   '\n'
                   'The simulation assumes **one reading per simulated second**. At 1× playback it '
                   'aims to advance at normal demonstration speed; 2× and 5× show the same '
                   'sequence faster. Browser load may affect how smoothly the screen updates. This '
                   'is an animation setting, not a recovered measurement interval from AI4I.\n'
                   '\n'
                   'The sensor plots show a moving window of the latest 60 simulated seconds. '
                   'Early in the run, part of the axis is empty because those future readings have '
                   'not been generated. Once the window fills, old points move off the left while '
                   'new ones appear on the right. The displayed time keeps increasing when the '
                   'scripted cycle repeats.\n'
                   '\n'
                   'Pending warnings belong to the current browser session. Reloading or opening a '
                   'new session can reset this practice state. Submitted reviews are saved '
                   'separately in the database.'),
                  ('Understand the colours and three-reading rule — Including a worked example',
                   '**Green MONITORING** means no new sustained warning has triggered and no '
                   'warning is pending. It does not guarantee safety. **Orange WATCH** means an '
                   'individual score is high but has not yet met the full rule, or that the '
                   'current high condition has already been reviewed. **Red INSPECTION REQUESTED** '
                   'means a triggered warning still needs review.\n'
                   '\n'
                   'The experimental rule requires **three consecutive individual scores at or '
                   'above 60%**. For example, 70%, 75%, 80% triggers a warning on the third '
                   'reading. A sequence of 90%, 10%, 15% does not. These numbers illustrate the '
                   'rule; they are not measured results.\n'
                   '\n'
                   'The rule uses individual scores, not the moving average. Waiting can suppress '
                   'a brief spike, but can also delay or miss a useful warning. A real machine may '
                   'require immediate action for some conditions; this teaching rule is not a '
                   'validated operating procedure.\n'
                   '\n'
                   'Once triggered, a warning remains pending even when the latest score drops. '
                   'That prevents an unresolved task disappearing while a person is going to check '
                   'the equipment.'),
                  ('Record a decision and read the extra charts — What is saved?',
                   'Pause playback, choose the pending warning, select a decision, enter a reason, '
                   'and submit. **Inspect machine** records an intention to inspect; **Continue '
                   'monitoring** records that choice; **Schedule maintenance** records a plan. '
                   'None of these buttons physically repairs or stops a machine, calls anyone, or '
                   'changes the generated readings.\n'
                   '\n'
                   '**False alarm suspected** is a human assessment, not verified ground truth. '
                   'Confirming a false alarm requires evidence about what actually happened and a '
                   'defined evaluation period. A falling score alone is insufficient.\n'
                   '\n'
                   'Submitted reviews store the warning identifier, simulated trigger time, '
                   'trigger score, decision, note, and review timestamp in a separate SQLite '
                   'table. The original AI4I operating records are not edited. Pending tasks are '
                   'session-only; saved reviews can be inspected in the history expander. Local '
                   'Streamlit Cloud storage may reset after redeployment.\n'
                   '\n'
                   'The extra score graph displays individual scores and an average of up to five '
                   'readings. Orange vertical lines mark warning triggers, not actual failures. '
                   'Smoothing can reduce jumps but can also hide or delay sharp changes; it does '
                   'not improve accuracy merely by looking smoother.')],
 'historical_intro': [('Choose a tab — What belongs in Historical Analysis?',
                       'This page groups analysis of your **stored AI4I operating examples**. It '
                       'is separate from the fictional-machine demonstration.\n'
                       '\n'
                       '**Prediction Replay** displays dataset rows in order, their model scores, '
                       'and recorded failure markers. It also contains a test-record warning '
                       'evaluation. **Record Risk** provides filtering and individual-record '
                       'inspection. **Risk Factors** shows group-level associations between '
                       'operating ranges and recorded failures. **View Dataset** displays the '
                       'source table.\n'
                       '\n'
                       'The tabs offer different views of the same project data. They do not '
                       'represent different factories, different machine fleets, or independent '
                       'datasets. Reading the same record in several tabs does not create '
                       'additional evidence.\n'
                       '\n'
                       'The underlying table has no verified per-machine sampling timeline. '
                       'Product IDs identify products, and record IDs identify rows. Neighbouring '
                       'records must not automatically be treated as successive measurements of '
                       'one machine.')],
 'historical_replay': [('What is being replayed, and what does playback speed mean?',
                        'This replay reads operating examples from the complete AI4I table and '
                        'calculates a LightGBM score for each row. It is a demonstration of '
                        'navigating stored examples, not live sensor monitoring.\n'
                        '\n'
                        "The cards show the current record's product ID, type, temperatures, "
                        'speed, torque, tool wear, and model score. The product ID is not a '
                        'machine identifier. A change in readings between steps is a change '
                        'between examples; it is not verified deterioration or recovery of the '
                        'same physical equipment.\n'
                        '\n'
                        'Start, Pause, and Restart control the presentation. **Seconds per '
                        'observation** controls how long the app waits before displaying another '
                        'row. It does not tell you how frequently the original values were '
                        'measured. Tool wear in minutes also does not supply that interval.\n'
                        '\n'
                        'The window view displays recent replayed records; Full Dataset displays '
                        'all stored examples, including rows beyond the current playback point. '
                        'The graph is not restricted to independent test records.'),
                       ('Read every graph element — Axes, green and blue lines, red dots, and '
                        'shading',
                        '**Horizontal axis:** observation number in the replay. It is not clock '
                        'time. **Vertical axis:** model failure score, displayed as a percentage.\n'
                        '\n'
                        'The **green line** shows the score for each record. The **blue line** '
                        'averages the latest five record scores, using fewer at the beginning. It '
                        "smooths values in row order, but is not evidence of one machine's trend "
                        'because that sequence is not established.\n'
                        '\n'
                        '**Red dots** mark records whose dataset failure label is 1. Their height '
                        "follows the model's score at that record. A failure marker can therefore "
                        'appear low if the model missed it. The dots indicate recorded labels; '
                        'they do not establish exact failure timestamps or advance warning.\n'
                        '\n'
                        'The **dashed orange line** marks the 60% single-record threshold. '
                        '**Orange shading** marks where that immediate rule triggers. The blue '
                        'average is displayed for comparison and does not control this shading. A '
                        'score rising before a red dot in row order is not sufficient evidence '
                        'that a breakdown was forecast in time.'),
                       ('Compare warning rules and thresholds — What is actually evaluated?',
                        'The replay cards compare a single-record warning with an experimental '
                        'three-consecutive-record warning. Three adjacent rows are not verified '
                        'repeated readings of one machine, so that comparison demonstrates a '
                        'calculation rather than validating a temporal policy.\n'
                        '\n'
                        'The section **Warning Evaluation — Unseen Test Records** uses only '
                        'records excluded from fitting the model. Its totals cover the entire test '
                        'split, independent of the current graph position or playback window. It '
                        'evaluates single-record classifications against failure labels at those '
                        'same records; it does not evaluate engineer visits, warning lead time, or '
                        'failures prevented.\n'
                        '\n'
                        '**Correct warnings** flag failure-labelled rows. **False warnings** flag '
                        'normal-labelled rows. **Missed failure records** have label 1 but no '
                        'warning. **Correct normal records** have label 0 and no warning.\n'
                        '\n'
                        'The trial slider changes the comparison table only. It does not change '
                        "the graph's current 60% rule or the simulation rule. Selecting a "
                        'preferred threshold after inspecting test results means the test data '
                        'influenced the choice; use a separate untouched set for final '
                        'evaluation.'),
                       ('What should I do with a replay warning?',
                        'A warning is a reason to review operating conditions, not an automatic '
                        'instruction to replace a component. Read the current record, its score, '
                        'relevant inputs, and the known limitations before deciding how to '
                        'describe the result.\n'
                        '\n'
                        'The engineer-review form records a decision and explanatory note for the '
                        'current replay record. Pause the replay so the target does not change '
                        'while you submit. Saved decisions go to a separate database table and can '
                        'be viewed in the log. They do not change the historical failure labels or '
                        'verify that maintenance happened.\n'
                        '\n'
                        'The persistent pending-warning queue is implemented in **Machine Monitor '
                        '— Simulation**. This historical form is a record-review tool; do not '
                        'assume it supplies that same task queue.\n'
                        '\n'
                        'For your presentation, distinguish “the model correctly classified this '
                        'stored failure example” from “the system warned before a real machine '
                        'failed.” The second statement needs a verified machine timeline and a '
                        'defined prediction horizon, which this replay does not provide.')],
 'risk_records': [('What is a risk record? — Overview and counts',
                   'This tab scores the stored dataset examples and groups their model scores into '
                   'risk categories. It helps you locate records for inspection; it is not a '
                   'register of separately identified factory machines.\n'
                   '\n'
                   '**Records Monitored** counts operating examples. Risk-category totals count '
                   'records within each score band. A maintenance-alert total counts rows crossing '
                   "the application's threshold, not unique fault events, engineer visits, or "
                   'physical machines needing repair.\n'
                   '\n'
                   'The categories are LOW below 20%, MODERATE from 20% to below 40%, HIGH from '
                   '40% to below 70%, and CRITICAL from 70% upward. The single-record warning '
                   'threshold is separately set to 60%. Consequently, some HIGH records trigger a '
                   'warning and some do not.\n'
                   '\n'
                   'All records can be explored here, including training records. Good-looking '
                   'scores or distributions in this tab must not be reported as independent model '
                   'performance. Use Model Results & Limitations for test-split results.'),
                  ('Use the distribution, filters, and individual-record inspection',
                   'The risk-distribution chart has risk categories horizontally and the number of '
                   'records vertically. A tall bar means more examples in that category, not more '
                   'severe physical damage. A product-type comparison groups records by L, M, or '
                   'H; those letters describe product variants.\n'
                   '\n'
                   'Use the risk filter to narrow the table to a band or to maintenance-alert '
                   'records. A filtered table can be empty; that simply means no stored record '
                   'matches the chosen condition. Sorting by model score helps locate high-scoring '
                   'examples.\n'
                   '\n'
                   'In individual inspection, the selected entry is a dataset record even if an '
                   'existing label says “machine.” Read the product ID and operating values as '
                   'record attributes. Compare its predicted score with its recorded failure label '
                   'where provided. A high score with label 0 is a false positive under the '
                   'matching threshold; a low score with label 1 is a miss.\n'
                   '\n'
                   'Any action text is decision support. The screen does not establish the true '
                   'cause of a fault or automatically perform maintenance.'),
                  ('How should I use this tab in my presentation?',
                   'Use this tab to show that the application can organize a large table into '
                   'manageable examples. First show the full record count, then filter, select one '
                   'example, and explain its readings and score in ordinary language.\n'
                   '\n'
                   'Keep three quantities separate: **failure rate** is the share of recorded '
                   'failures within a group; **model score** is an output for an input example; '
                   '**risk category** is a label assigned using chosen boundaries. None is the '
                   'number of minutes before breakdown.\n'
                   '\n'
                   'Filtering does not change the trained model or add new sensor measurements. A '
                   'large number of high-scoring rows also does not tell you how many distinct '
                   'problems occurred, because row-to-machine and row-to-event links are not '
                   'established.\n'
                   '\n'
                   'If you want to show a warning being reviewed after the current score falls, '
                   'use the separate simulation page. If you want to discuss errors, open the '
                   'validation examples in Model Results & Limitations.')],
 'risk_factors': [('What is a historical risk factor? — Association, not a diagnosis',
                   'This tab groups recorded examples by tool wear, torque, rotational speed, and '
                   'product type, then displays observed failure rates. It answers “Which groups '
                   'in the stored data contain a larger share of failure-labelled examples?”\n'
                   '\n'
                   'A group association is not proof that changing that feature causes a fault. '
                   'Features can be related to each other, and the synthetic dataset itself was '
                   'generated using particular mechanisms. This tab is descriptive analysis, not a '
                   'controlled experiment on real machines.\n'
                   '\n'
                   "These charts load the project's saved analysis CSV files. Their group "
                   'definitions and source dataset must match the current database. If the '
                   'database changes, regenerate and verify those saved analyses; do not assume a '
                   'saved percentage has automatically updated.\n'
                   '\n'
                   'The displayed historical percentages are not individual LightGBM predictions, '
                   'safe operating limits, manufacturer specifications, or validated maintenance '
                   'triggers.'),
                  ('How to read the four chart groups and their tables',
                   'For **tool wear**, the horizontal groups are accumulated-use ranges in '
                   'minutes. Tool wear is a proxy based on usage time, not remaining life. For '
                   '**torque**, the groups are turning-force ranges in Nm. For **speed**, they are '
                   'rpm ranges. For **product type**, the groups are L, M, and H quality '
                   'variants.\n'
                   '\n'
                   'When the vertical axis is failure rate, its value is **failure-labelled '
                   'records in the group ÷ total records in the group × 100**. For example, 5 '
                   'failures among 50 group records is 10%, not 5%. That example explains the '
                   'calculation only.\n'
                   '\n'
                   'Read the accompanying count columns as well as percentages. A high rate based '
                   'on a small group is less stable than a rate calculated from many examples. Do '
                   'not compare raw failure counts alone when groups have different sizes.\n'
                   '\n'
                   'An increasing line or taller bar across categories does not represent elapsed '
                   'time. It compares groups; it does not track a named machine approaching '
                   'failure.'),
                  ('What conclusions can I explain, and what should I avoid claiming?',
                   'A suitable conclusion is: “In this stored analysis, examples in this operating '
                   'range have a higher observed failure rate, so that range is useful context for '
                   'reviewing model warnings.” Name the range, rate, and group size when '
                   'available.\n'
                   '\n'
                   'Avoid saying “every machine above this value will fail,” “this value is the '
                   'physical cause,” or “maintenance at this value will prevent a stated '
                   'percentage of failures.” Those conclusions require other evidence.\n'
                   '\n'
                   'The model evaluates combinations of inputs. A record can have an ordinary '
                   'value for one feature but still receive a high model score because of the '
                   'other features. Conversely, one unusual value does not automatically establish '
                   'failure.\n'
                   '\n'
                   'Use the tab to provide context, then demonstrate an individual prediction on '
                   "Check a Reading. Use validation results to discuss whether that model's "
                   'warnings match recorded labels; descriptive charts alone do not measure '
                   'prediction accuracy.')],
 'dataset': [('What does one row represent? — IDs, product type, and labels',
              'One row is one synthetic operating example from AI4I. The complete source dataset '
              'has 10,000 examples. This does not establish 10,000 physical machines or one '
              'verified sequence from a single machine.\n'
              '\n'
              '**UDI** identifies the record. **Product ID** identifies a product using a type '
              'letter and serial number. Neither supplies a verified persistent machine identity. '
              '**Type** is L, M, or H, representing product quality variants.\n'
              '\n'
              '**Machine failure** is the target answer: 0 means the example is labelled without '
              'overall failure; 1 means labelled failure. It is not a percentage. TWF, HDF, PWF, '
              'OSF, and RNF are individual failure-mode flags. Inspect them separately; they are '
              'not additional independent operating readings.\n'
              '\n'
              'The table has no explicit measurement timestamp or verified sampling interval. '
              'Record order and accumulated tool wear do not recover those missing fields. Do not '
              'rename UDI to machine ID or plot it as minutes.'),
             ('Column dictionary — Understand the measurements and units',
              '**Air temperature [K]** describes the surrounding air temperature. **Process '
              'temperature [K]** describes the process temperature. K is kelvin; subtract 273.15 '
              'to display Celsius. A Celsius conversion changes the unit, not the underlying '
              'measurement.\n'
              '\n'
              '**Rotational speed [rpm]** is the number of complete turns per minute. **Torque '
              '[Nm]** is turning effort in newton-metres. **Tool wear [min]** is the '
              'accumulated-use indicator for the tool, measured in minutes. It is not a '
              'time-to-failure target or a timestamp.\n'
              '\n'
              'The current LightGBM inputs are exactly those five numeric columns plus Type. UDI '
              'and Product ID are identifiers; the overall failure label is the answer the model '
              'learns to classify. Failure-mode flags are outcomes and are not included as '
              'predictor inputs in this app.\n'
              '\n'
              'Including outcome flags as if they were sensor inputs would reveal information '
              'about the answer and make evaluation misleading. The dataset contains no vibration '
              'or pressure columns.'),
             ('Use the filter and understand where the data goes',
              'Choose All to display every source record, or L, M, or H to view one product-type '
              'subset. The displayed “Showing … records” count is the size of that view. Filtering '
              'does not delete or modify the database and does not retrain the model on the '
              'visible subset.\n'
              '\n'
              'The operating table is loaded from the local SQLite database. SQLite is a '
              'file-based database: the application queries the machine_data table to read rows '
              'into memory. Separate tables store human review notes; those notes are not source '
              'failure labels.\n'
              '\n'
              'Training uses the designated training split, while evaluation uses the held-out '
              'test split. This table contains both. A screenshot of the full table is not '
              'independent validation, and viewing the source label is different from the AI '
              'predicting it.\n'
              '\n'
              'If you replace the source database, restart the app and verify the model, saved '
              'analyses, and record counts together. Keep identifiers and units consistent when '
              'moving files between computers.')],
 'results_intro': [('What do these results tell me? — Choose a tab',
                    'This page helps you assess errors as well as successes. **Model Performance** '
                    'shows metrics, a confusion matrix, threshold comparisons, and global feature '
                    'importance. **Validation & Limitations** shows the provisional 60% rule, '
                    'examples of correct and incorrect classifications, and limits of the '
                    'prototype.\n'
                    '\n'
                    'The current code uses a 90/10 stratified split: 90% of examples fit the model '
                    'and 10% are excluded from fitting. Stratification keeps failure-class '
                    'proportions similar across the split. The split is reproducible using the '
                    'configured random seed.\n'
                    '\n'
                    'Values here are computed for the current model and data. They are not '
                    "automatically the paper's reported numbers or earlier project results. "
                    'Thresholds, weighting, split settings, and package versions can affect '
                    'results. Always state which threshold and evaluation sample accompany a '
                    'result.\n'
                    '\n'
                    'Testing one-reading classification is different from validating a real-time '
                    'maintenance policy. These results do not establish warning lead time, '
                    'prevented breakdowns, repair costs, or real industrial reliability.')],
 'performance': [('Understand training, testing, and the current LightGBM model',
                  'LightGBM builds an ensemble of decision trees to learn patterns relating '
                  'operating inputs to the failure label. “Training” is fitting those patterns '
                  'using examples with known answers. “Prediction” is applying the fitted model to '
                  'input values.\n'
                  '\n'
                  'The app uses six input fields, encodes Type into numeric indicator columns, and '
                  'trains on 90% of the records. The remaining 10% are excluded from model '
                  'fitting. Class weighting gives minority failure examples greater weight during '
                  'training; it does not turn synthetic examples into real factory measurements.\n'
                  '\n'
                  'The default performance summary and confusion matrix on this tab use a **50% '
                  'threshold**. Other parts of the app use a provisional **60% alert threshold**. '
                  'A metric at 50% is not directly interchangeable with one at 60%.\n'
                  '\n'
                  'An output percentage is a model score. It has not been demonstrated to be a '
                  'calibrated chance of breakdown within a defined future period. No exact '
                  'remaining life or forecast horizon is learned by this classifier.'),
                 ('Accuracy, precision, recall, and F1 — With simple meanings and formulas',
                  '**Accuracy = (correct failure predictions + correct normal predictions) ÷ all '
                  'evaluated records.** It answers how often the classification is correct '
                  'overall. With rare failures, a high accuracy can coexist with many missed '
                  'failures.\n'
                  '\n'
                  '**Precision = correct warnings ÷ all warnings.** It answers: “When the model '
                  'warns, how often does the record actually have a failure label?” Low precision '
                  'means many warnings are false positives.\n'
                  '\n'
                  '**Recall = detected failure-labelled records ÷ all failure-labelled records.** '
                  'It answers: “Of the recorded failures, how many did the model flag?” Low recall '
                  'means many failures were missed.\n'
                  '\n'
                  '**F1 = 2 × precision × recall ÷ (precision + recall).** It combines those two '
                  'measures, but does not express downtime saved, cost, or safety. Some metric '
                  'functions display zero when a denominator is zero; other tables leave undefined '
                  'percentages blank. Read counts too.\n'
                  '\n'
                  'For an illustrative example, detecting 8 of 10 failure records gives 80% '
                  'recall. If those 8 correct warnings are among 20 total warnings, precision is '
                  '40%. These figures are teaching examples, not current app results.'),
                 ('Confusion matrix and threshold comparison — The false-alarm trade-off',
                  'The confusion matrix separates four outcomes. **True positive:** warning and '
                  'recorded failure. **False positive:** warning but recorded normal. **False '
                  'negative:** no warning but recorded failure. **True negative:** no warning and '
                  'recorded normal.\n'
                  '\n'
                  'A threshold converts a score into a warning. At 60%, a score of 65% warns and '
                  '55% does not. A lower threshold generally flags more examples: it may detect '
                  'more failure records, but also create more false warnings. A higher threshold '
                  'generally flags fewer and may miss more failures. Compare the actual counts '
                  'rather than assuming a particular threshold is best.\n'
                  '\n'
                  'The table compares fixed-model classifications on the same test split. Trying '
                  'thresholds does not retrain LightGBM. If you pick a setting by inspecting this '
                  'table, the test set has influenced selection; assess the final choice on an '
                  'untouched evaluation set.\n'
                  '\n'
                  'These are same-record label comparisons. They do not determine whether a '
                  'warning arrived early enough for a field engineer to act.'),
                 ('Feature importance and limits — What does the model rely on?',
                  'Global feature importance summarizes how much the fitted LightGBM model uses '
                  "different input features across its trees. The chart's height represents "
                  'built-in model importance, not physical units or a percentage probability of '
                  'failure. Encoded product types may appear as separate indicator features.\n'
                  '\n'
                  'A high-importance feature can be useful to the model without being a proven '
                  'physical cause. A low-importance feature is not necessarily irrelevant in every '
                  'operating situation. Correlated inputs can also share or substitute for '
                  'predictive information.\n'
                  '\n'
                  'This global chart differs from the individual contribution explanation on Check '
                  'a Reading. The former summarizes the fitted model; the latter explains one '
                  'particular prediction.\n'
                  '\n'
                  'Performance is based on synthetic data and a random split, not verified future '
                  'readings from previously unseen industrial assets. Threshold exploration and '
                  'past experimentation may influence apparent results. Use this prototype to '
                  'demonstrate analysis and decision support, and describe what further validation '
                  'would be needed before field use.')],
 'validation': [('Read the 60% alert evaluation — What each count means',
                 'This tab evaluates the provisional **60% single-record alert rule** against '
                 'failure labels for the records excluded from training. The sample is the test '
                 'split, not the entire source dataset or the current simulation window.\n'
                 '\n'
                 'True positives are failure-labelled records that triggered an alert. False '
                 'negatives are failure-labelled records the rule missed. False positives are '
                 'normal-labelled records that triggered an alert. True negatives are '
                 'normal-labelled records without an alert. The four counts should sum to the '
                 'number of evaluated records.\n'
                 '\n'
                 'Failures Detected expresses true positives out of all failure-labelled examples. '
                 'Recall gives the same detection proportion as a percentage. F1 combines '
                 'precision and recall. These values are specific to the model, split, and '
                 'threshold shown.\n'
                 '\n'
                 'A “failure record” is not necessarily a unique physical breakdown event. The '
                 'dataset does not establish machine identities and event boundaries needed to '
                 'count engineer visits, false-alarm episodes, or failures prevented.'),
                ('Inspect a correct prediction, false warning, or missed failure',
                 'Use **Select Validation Outcome** to choose True Positive, False Negative, False '
                 'Positive, or True Negative. The table then shows matching test records, their '
                 'inputs, recorded answer, score, alert decision, and classification result.\n'
                 '\n'
                 'For a false positive, explain: “The score crossed the alert threshold, but this '
                 "record's label is normal.” For a false negative, explain: “The recorded label is "
                 'failure, but the score did not cross the threshold.” A high score followed by a '
                 'low score is not itself the definition of a false positive.\n'
                 '\n'
                 'The table may be empty for an outcome with no examples. That is not a software '
                 'error. Do not invent a case to fill it.\n'
                 '\n'
                 "An engineer's suspected-false-alarm note in the simulation is not this table's "
                 'verified dataset label. Human review records a judgment; evaluating that '
                 'judgment requires appropriate inspection evidence and a defined outcome period.'),
                ('What are the major limitations, and how do I explain them?',
                 '**Synthetic source:** AI4I examples imitate aspects of industrial operation; '
                 'performance does not establish reliability on real equipment.\n'
                 '\n'
                 '**No verified machine timeline:** there is no explicit per-machine timestamp '
                 "sequence and sampling interval for this app's replay. Adjacent rows do not "
                 'establish deterioration, recovery, or advance warning. Tool-use minutes are not '
                 'sample timestamps.\n'
                 '\n'
                 '**Threshold selection:** comparing thresholds using test results is exploratory. '
                 'Selecting a threshold using those results means that set is no longer untouched '
                 'for selection purposes. A separate validation strategy and final holdout are '
                 'needed for stronger claims.\n'
                 '\n'
                 '**Generated monitoring scenario:** the control room demonstrates an interface '
                 'and workflow. Its scripted sequence has no verified real failures and cannot '
                 'prove false-alarm reduction, prevented downtime, or maintenance effectiveness.\n'
                 '\n'
                 '**Human decision support:** a warning is a signal to review. The app does not '
                 'diagnose a particular broken part, guarantee safety, or automatically maintain '
                 'equipment. Pending warnings are session-based; review persistence depends on '
                 'where the database is hosted.'),
                ('What can I present confidently, and what remains future work?',
                 'You can demonstrate entering readings, calculating an individual score, '
                 'exploring stored examples, reporting test-split classification errors, viewing '
                 'changing generated readings, and recording a human review decision.\n'
                 '\n'
                 'Keep three sources separate: the dataset supplies operating examples and labels; '
                 'the fitted AI supplies scores; the application supplies visualization, alert '
                 'logic, and review controls. If discussing the paper, identify its actual methods '
                 'separately rather than attributing your extensions to it.\n'
                 '\n'
                 'A defensible statement is: “The prototype demonstrates how AI scores and '
                 'warnings could support maintenance review. Its current evaluation measures '
                 'record classification; further work is required to validate a real-time '
                 'maintenance policy.”\n'
                 '\n'
                 'Useful future data would include persistent machine IDs, timestamps, known '
                 'sample intervals, inspection outcomes, maintenance events, and defined failure '
                 'times. With those, a study could evaluate warning lead time, event-level false '
                 'alarms, missed failures, and costs. They cannot be established by simply '
                 'smoothing the existing replay graph.')]}

def show_page_guide(section):
    for title, explanation in PAGE_GUIDES[section]:
        with st.expander("Help: " + title, expanded=False):
            st.markdown(explanation)


def render_dashboard():
    banner_uri = get_banner_data_uri()

       if banner_uri:
        hero_background = (
            "linear-gradient(90deg, var(--background-color, white) 0%, "
            "color-mix(in srgb, var(--background-color, white) 96%, transparent) 37%, "
            "color-mix(in srgb, var(--background-color, white) 54%, transparent) 60%, "
            "color-mix(in srgb, var(--background-color, white) 8%, transparent) 100%), "
            f"url('{banner_uri}')"
        )
    else:
        hero_background = "linear-gradient(90deg, var(--background-color, white) 0%, var(--secondary-background-color, #EAF2FC) 100%)"

    st.markdown(
        f"""
        <div class="prem-hero" style="background-image:{hero_background};">
            <div class="prem-hero-content">
                <div class="prem-hero-kicker">Predictive Maintenance Decision Support System</div>
                <div class="prem-hero-title">PreM-DSS</div>
                <div class="prem-hero-subtitle">AI-powered maintenance intelligence</div>
                <div class="prem-hero-copy">
                    Use machine data and AI to predict failures, analyze risk,
                    monitor operating conditions, and support maintenance decisions.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ----------------------------------------------
    # SYSTEM OVERVIEW
    # ----------------------------------------------

    total_records = len(df)

    total_failures = int(
        df["Machine failure"].sum()
    )

    normal_operations = (
            total_records - total_failures
    )

    failure_rate = (
                           total_failures / total_records
                   ) * 100


    st.subheader("System Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            f"""<div class="prem-kpi blue">
            <div class="prem-kpi-label">Machine Records</div>
            <div class="prem-kpi-value">{total_records:,}</div>
            <div class="prem-kpi-note">Total AI4I observations</div>
            </div>""",
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""<div class="prem-kpi green">
            <div class="prem-kpi-label">Normal Operations</div>
            <div class="prem-kpi-value">{normal_operations:,}</div>
            <div class="prem-kpi-note">{(normal_operations / total_records) * 100:.2f}% of records</div>
            </div>""",
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            f"""<div class="prem-kpi red">
            <div class="prem-kpi-label">Machine Failures</div>
            <div class="prem-kpi-value">{total_failures:,}</div>
            <div class="prem-kpi-note">Observed failure records</div>
            </div>""",
            unsafe_allow_html=True
        )

    with col4:
        st.markdown(
            f"""<div class="prem-kpi purple">
            <div class="prem-kpi-label">Failure Rate</div>
            <div class="prem-kpi-value">{failure_rate:.2f}%</div>
            <div class="prem-kpi-note">Overall dataset rate</div>
            </div>""",
            unsafe_allow_html=True
        )

    # ----------------------------------------------
    # FAILURE ANALYSIS
    # ----------------------------------------------

    st.divider()

    st.subheader("Failure Analysis")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        st.write(
            "#### Machine Failure Distribution"
        )

        failure_distribution = (
            df["Machine failure"]
            .value_counts()
            .rename(
                index={
                    0: "Normal Operation",
                    1: "Machine Failure"
                }
            )
        )

        st.bar_chart(
            failure_distribution
        )

    with chart_col2:

        st.write(
            "#### Failure Mode Distribution"
        )

        failure_modes = pd.DataFrame(
            {
                "Failure Mode": [
                    "Tool Wear Failure",
                    "Heat Dissipation Failure",
                    "Power Failure",
                    "Overstrain Failure",
                    "Random Failure"
                ],

                "Count": [
                    df["TWF"].sum(),
                    df["HDF"].sum(),
                    df["PWF"].sum(),
                    df["OSF"].sum(),
                    df["RNF"].sum()
                ]
            }
        )

        failure_modes = failure_modes.set_index(
            "Failure Mode"
        )

        st.bar_chart(
            failure_modes
        )

    # ----------------------------------------------
    # OPERATIONAL RISK ANALYSIS
    # ----------------------------------------------

    st.divider()

    st.subheader(
        "Operational Risk Analysis"
    )

    analysis_col1, analysis_col2 = st.columns(2)

    with analysis_col1:

        st.write(
            "#### Failure Rate by Product Type"
        )

        product_analysis = (
            df.groupby("Type")
            .agg(
                Total_Records=(
                    "Machine failure",
                    "count"
                ),

                Failures=(
                    "Machine failure",
                    "sum"
                )
            )
            .reset_index()
        )

        product_analysis[
            "Failure Rate (%)"
        ] = (
                product_analysis["Failures"]
                / product_analysis["Total_Records"]
                * 100
        )

        product_analysis = (
            product_analysis.sort_values(
                "Failure Rate (%)",
                ascending=False
            )
        )

        st.bar_chart(
            product_analysis,
            x="Type",
            y="Failure Rate (%)"
        )

        st.dataframe(
            product_analysis,
            width="stretch",
            hide_index=True
        )

    with analysis_col2:

        st.write(
            "#### Average Conditions: Normal vs Failure"
        )

        condition_columns = [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]

        condition_analysis = (
            df[["Machine failure"] + condition_columns]
            .groupby("Machine failure")
            .mean()
            .round(2)
            .reset_index()
        )

        condition_analysis[
            "Machine failure"
        ] = (
            condition_analysis[
                "Machine failure"
            ]
            .replace(
                {
                    0: "Normal",
                    1: "Failure"
                }
            )
        )

        st.dataframe(
            condition_analysis,
            width="stretch",
            hide_index=True
        )

    # ----------------------------------------------
    # KEY OBSERVATIONS
    # ----------------------------------------------

    st.write(
        "#### Key Observations"
    )

    insight_col1, insight_col2, insight_col3 = (
        st.columns(3)
    )

    with insight_col1:

        st.info(
            """
            **Product Type Risk**

            Type L has the highest observed
            failure rate in the dataset at
            approximately **3.92%**.
            """
        )

    with insight_col2:

        st.info(
            """
            **Torque**

            Failure observations have higher
            average torque: approximately
            **50.17 Nm**, compared with
            **39.63 Nm** during normal operation.
            """
        )

    with insight_col3:

        st.info(
            """
            **Tool Wear**

            Failure observations have higher
            average tool wear: approximately
            **143.78 min**, compared with
            **106.69 min** during normal operation.
            """
        )


def render_prediction():
    page_header(
        "Check a Reading",
        "Enter machine operating conditions to estimate failure probability and receive maintenance decision support.",
        "Prediction"
    )

    st.divider()

    st.subheader(
        "Machine Operating Conditions"
    )

    input_col1, input_col2 = st.columns(2)

    with input_col1:

        product_type = st.selectbox(
            "Product Type",
            ["L", "M", "H"]
        )

        air_temperature = st.number_input(
            "Air Temperature [K]",
            min_value=290.0,
            max_value=310.0,
            value=300.0,
            step=0.1
        )

        process_temperature = st.number_input(
            "Process Temperature [K]",
            min_value=300.0,
            max_value=320.0,
            value=310.0,
            step=0.1
        )

    with input_col2:

        rotational_speed = st.number_input(
            "Rotational Speed [rpm]",
            min_value=1000,
            max_value=3000,
            value=1500,
            step=10
        )

        torque = st.number_input(
            "Torque [Nm]",
            min_value=0.0,
            max_value=100.0,
            value=40.0,
            step=0.5
        )

        tool_wear = st.number_input(
            "Tool Wear [min]",
            min_value=0,
            max_value=300,
            value=100,
            step=1
        )

    st.divider()

    if st.button(
            "Analyze Machine",
            type="primary"
    ):

        input_data = pd.DataFrame(
            {
                "Air_temperature": [
                    air_temperature
                ],

                "Process_temperature": [
                    process_temperature
                ],

                "Rotational_speed": [
                    rotational_speed
                ],

                "Torque": [
                    torque
                ],

                "Tool_wear": [
                    tool_wear
                ],

                "Type_H": [
                    1 if product_type == "H" else 0
                ],

                "Type_L": [
                    1 if product_type == "L" else 0
                ],

                "Type_M": [
                    1 if product_type == "M" else 0
                ]
            }
        )

        input_data = input_data[
            X_train.columns
        ]

        failure_probability = (
            model.predict_proba(
                input_data
            )[0][1]
        )

        probability_percent = (
                failure_probability * 100
        )

        if probability_percent < 20:

            risk_level = "LOW"

        elif probability_percent < 40:

            risk_level = "MODERATE"

        elif probability_percent < 70:

            risk_level = "HIGH"

        else:

            risk_level = "CRITICAL"

        st.subheader(
            "Prediction Result"
        )

        result_col1, result_col2 = (
            st.columns(2)
        )

        with result_col1:

            st.metric(
                "Failure Probability",
                f"{probability_percent:.2f}%"
            )

        with result_col2:

            st.metric(
                "Risk Level",
                risk_level
            )

        st.subheader(
            "Maintenance Decision"
        )

        if failure_probability >= ALERT_THRESHOLD:

            maintenance_alert = "YES"

            st.error(
                "MAINTENANCE ALERT — The predicted failure "
                "probability has reached or exceeded the "
                "provisional maintenance-alert threshold of 60%. "
                "Inspection and maintenance assessment are "
                "recommended."
            )

        else:

            maintenance_alert = "NO"

            if failure_probability >= 0.20:

                st.warning(
                    "ELEVATED RISK — The machine has not "
                    "reached the 60% maintenance-alert threshold, "
                    "but closer monitoring is recommended."
                )

            else:

                st.success(
                    "LOW RISK — The machine is below the "
                    "prototype maintenance-alert threshold. "
                    "Continue routine monitoring and scheduled "
                    "maintenance."
                )

        st.metric(
            "Maintenance Alert",
            maintenance_alert
        )

        st.caption(
            f"Provisional maintenance-alert threshold: {ALERT_THRESHOLD:.0%}. "
            f"In an exploratory test-set comparison, it detected "
            f"{alert_evaluation['tp']} of {alert_evaluation['tp'] + alert_evaluation['fn']} "
            f"failures with {alert_evaluation['fp']} false alarms. "
            "Threshold selection requires separate validation before deployment."
        )

        # ------------------------------------------
        # INDIVIDUAL LIGHTGBM PREDICTION EXPLANATION
        # ------------------------------------------

        st.divider()
        st.subheader("How LightGBM Reached This Prediction")

        st.write(
            "This explanation shows how each machine operating input "
            "influenced the model's predicted failure risk. "
            "It explains the AI prediction, not the physical cause of failure."
        )

        prediction_explanation_ready = False
        try:
            # Calculate SHAP-style contributions using LightGBM.
            contributions = model.booster_.predict(
                input_data,
                pred_contrib=True
            )

            contribution_row = contributions[0]

            feature_effects = pd.Series(
                contribution_row[:-1],
                index=X_train.columns,
                dtype=float
            )

            baseline_score = float(contribution_row[-1])

            # Combine the three product-type encoded features.
            readable_effects = pd.Series({
                "Product Type": feature_effects[
                    ["Type_H", "Type_L", "Type_M"]
                ].sum(),

                "Air Temperature": feature_effects[
                    "Air_temperature"
                ],

                "Process Temperature": feature_effects[
                    "Process_temperature"
                ],

                "Rotational Speed": feature_effects[
                    "Rotational_speed"
                ],

                "Torque": feature_effects[
                    "Torque"
                ],

                "Tool Wear": feature_effects[
                    "Tool_wear"
                ]
            })

            explanation_table = pd.DataFrame({
                "Operating Input": readable_effects.index,
                "Contribution (log-odds)": readable_effects.values
            })

            explanation_table["Effect on Predicted Risk"] = (
                explanation_table["Contribution (log-odds)"].apply(
                    lambda value:
                    "Increases" if value > 0.000001
                    else "Decreases" if value < -0.000001
                    else "Minimal"
                )
            )

            explanation_table["Absolute Impact"] = (
                explanation_table["Contribution (log-odds)"].abs()
            )

            explanation_table = explanation_table.sort_values(
                "Absolute Impact",
                ascending=False
            )

            st.write("#### Which Inputs Influenced the Prediction?")

            st.bar_chart(
                explanation_table.set_index("Operating Input")[
                    ["Contribution (log-odds)"]
                ]
            )

            st.dataframe(
                explanation_table.drop(
                    columns="Absolute Impact"
                ).round(4),
                width="stretch",
                hide_index=True
            )

            leading_input = explanation_table.iloc[0]

            st.info(
                f"**Largest model influence:** "
                f"{leading_input['Operating Input']} "
                f"({leading_input['Effect on Predicted Risk'].lower()} "
                "the predicted risk relative to the model baseline)."
            )

            prediction_explanation_ready = True

        except (AttributeError, ValueError, TypeError, KeyError, IndexError) as exc:
            st.warning(
                "The prediction was calculated, but its individual "
                f"feature contributions could not be displayed: {exc}"
            )

        # ------------------------------------------
        # HISTORICAL RISK INDICATORS
        # ------------------------------------------

        st.divider()

        st.subheader(
            "🔎 Historical Risk Indicators"
        )

        st.write(
            "These indicators compare the machine's current "
            "operating conditions with historical failure patterns "
            "observed in the AI4I dataset."
        )

        risk_indicators = []

        # High tool wear
        if tool_wear > 200:
            risk_indicators.append(
                "🔧 **High Tool Wear:** Tool wear is above "
                "200 minutes. Historical records in the 201+ "
                "minute range had a **15.49% observed failure rate**."
            )

        # Very high or very low torque
        if torque > 60:

            risk_indicators.append(
                "⚙️ **Very High Torque:** Torque is above "
                "60 Nm. Historical records above 60 Nm had a "
                "**41.95% observed failure rate**."
            )

        elif torque <= 20:

            risk_indicators.append(
                "⚙️ **Very Low Torque:** Torque is 20 Nm or "
                "lower. Historical records in this range had a "
                "**14.59% observed failure rate**."
            )

        # Very low or very high rotational speed
        if rotational_speed <= 1300:

            risk_indicators.append(
                "🔄 **Low Rotational Speed:** Speed is at or "
                "below 1300 rpm. Historical records in this range "
                "had a **22.69% observed failure rate**."
            )

        elif rotational_speed > 1900:

            risk_indicators.append(
                "🔄 **High Rotational Speed:** Speed is above "
                "1900 rpm. Historical records in this range had "
                "an **8.54% observed failure rate**."
            )

        # Product type
        if product_type == "L":
            risk_indicators.append(
                "🏷️ **Product Type L:** Type L had the highest "
                "historical failure rate among the three product "
                "types at **3.92%**."
            )

        if risk_indicators:

            for indicator in risk_indicators:
                st.warning(
                    indicator
                )

        else:

            st.success(
                "No major historical risk indicators from the "
                "current risk-factor analysis were detected for "
                "these operating conditions."
            )

        st.caption(
            "Historical risk indicators are descriptive associations "
            "from the AI4I dataset. They provide contextual decision "
            "support and should not be interpreted as proof that an "
            "operating condition caused a machine failure."
        )

        with st.expander(
                "View Machine Input"
        ):

            machine_input_summary = pd.DataFrame(
                {
                    "Parameter": [
                        "Product Type",
                        "Air Temperature",
                        "Process Temperature",
                        "Rotational Speed",
                        "Torque",
                        "Tool Wear"
                    ],
                    "Value": [
                        str(product_type),
                        f"{float(air_temperature):.1f} K",
                        f"{float(process_temperature):.1f} K",
                        f"{int(rotational_speed)} rpm",
                        f"{float(torque):.1f} Nm",
                        f"{int(tool_wear)} min"
                    ]
                }
            )

            st.dataframe(
                machine_input_summary,
                width="stretch",
                hide_index=True
            )

        if prediction_explanation_ready:
            with st.expander("How to Interpret This Explanation"):

                st.write(
                    "LightGBM starts with a baseline model score "
                    "and adds the contribution of each input. "
                    "Positive contributions increase predicted failure "
                    "risk, while negative contributions decrease it."
                )

                st.write(
                    "The contribution values are measured in "
                    "**log-odds**, not percentages. "
                    "They describe how the trained model behaves."
                )

                st.write(
                    f"Baseline score: {baseline_score:.4f}"
                )

                st.write(
                    f"Sum of contributions: "
                    f"{readable_effects.sum():+.4f}"
                )

                st.write(
                    f"Final raw model score: "
                    f"{baseline_score + readable_effects.sum():.4f}"
                )

                st.caption(
                    "These explanations do not prove causation. "
                    "A high predicted failure probability does not "
                    "guarantee that a machine will fail."
                )



def render_risk_records():
    st.subheader('Record Risk')

    st.divider()

    monitor_features = df[
        [
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]
    ].copy()

    monitor_encoded = pd.get_dummies(
        monitor_features,
        columns=["Type"],
        dtype=int
    )

    monitor_encoded = monitor_encoded.rename(
        columns={
            "Air temperature [K]": "Air_temperature",
            "Process temperature [K]": "Process_temperature",
            "Rotational speed [rpm]": "Rotational_speed",
            "Torque [Nm]": "Torque",
            "Tool wear [min]": "Tool_wear"
        }
    )

    monitor_encoded = monitor_encoded[
        X_train.columns
    ]

    monitor_probabilities = (
        model.predict_proba(
            monitor_encoded
        )[:, 1]
    )

    risk_df = df[
        [
            "UDI",
            "Product ID",
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]
    ].copy()

    risk_df[
        "Failure Probability (%)"
    ] = (
            monitor_probabilities * 100
    ).round(2)


    def assign_risk_level(probability):

        return risk_category(probability)


    risk_df[
        "Risk Level"
    ] = risk_df[
        "Failure Probability (%)"
    ].apply(
        assign_risk_level
    )

    risk_df[
        "Maintenance Alert"
    ] = risk_df[
        "Failure Probability (%)"
    ].apply(
        lambda probability:
        "YES"
        if probability >= ALERT_THRESHOLD * 100
        else "NO"
    )

    total_monitored = len(
        risk_df
    )

    maintenance_alerts = (
            risk_df[
                "Maintenance Alert"
            ] == "YES"
    ).sum()

    critical_records = (
            risk_df[
                "Risk Level"
            ] == "CRITICAL"
    ).sum()

    high_risk_records = (
            risk_df[
                "Risk Level"
            ] == "HIGH"
    ).sum()

    st.subheader(
        "Risk Overview"
    )

    metric1, metric2, metric3, metric4 = (
        st.columns(4)
    )

    with metric1:

        st.metric(
            "Records Monitored",
            f"{total_monitored:,}"
        )

    with metric2:

        st.metric(
            "Maintenance Alerts",
            f"{maintenance_alerts:,}"
        )

    with metric3:

        st.metric(
            "High Risk",
            f"{high_risk_records:,}"
        )

    with metric4:

        st.metric(
            "Critical Risk",
            f"{critical_records:,}"
        )

    st.divider()

    st.subheader(
        "Risk Distribution"
    )

    risk_order = [
        "LOW",
        "MODERATE",
        "HIGH",
        "CRITICAL"
    ]

    risk_distribution = (
        risk_df[
            "Risk Level"
        ]
        .value_counts()
        .reindex(
            risk_order,
            fill_value=0
        )
    )

    st.bar_chart(
        risk_distribution
    )

    st.divider()

    st.subheader(
        "Maintenance Priority"
    )

    priority_col1, priority_col2 = st.columns(2)

    with priority_col1:

        st.error(
            f"""
            **Immediate Priority — CRITICAL**

            **{critical_records:,} records** have a predicted
            failure probability of **70% or higher**.

            These records should receive the highest priority
            for inspection and maintenance assessment.
            """
        )

    with priority_col2:

        st.warning(
            f"""
            **Inspection Priority — HIGH**

            **{high_risk_records:,} records** have a predicted
            failure probability between **40% and 69.99%**.

            These records warrant closer monitoring; those at or above
            the 60% alert threshold generate a maintenance alert.
            """
        )

    st.caption(
        "Priority categories are prototype decision-support rules "
        "derived from model probabilities. They are not validated "
        "industrial maintenance standards."
    )

    st.divider()

    st.subheader(
        "Machine Risk Records"
    )

    selected_risk = st.selectbox(
        "Filter by Risk Level",
        [
            "All",
            "Maintenance Alerts Only",
            "CRITICAL",
            "HIGH",
            "MODERATE",
            "LOW"
        ]
    )

    if selected_risk == "All":

        filtered_risk_df = (
            risk_df.copy()
        )

    elif selected_risk == "Maintenance Alerts Only":

        filtered_risk_df = risk_df[
            risk_df[
                "Maintenance Alert"
            ] == "YES"
            ].copy()

    else:

        filtered_risk_df = risk_df[
            risk_df[
                "Risk Level"
            ] == selected_risk
            ].copy()

    filtered_risk_df = (
        filtered_risk_df.sort_values(
            "Failure Probability (%)",
            ascending=False
        )
    )

    st.write(
        f"Showing **{len(filtered_risk_df):,}** records."
    )

    st.dataframe(
        filtered_risk_df,
        width="stretch",
        hide_index=True
    )

    st.info(
        """
        **Decision Support**

        Records with a predicted failure probability of
        **60% or higher** generate a prototype maintenance alert.

        Higher-risk records are displayed first so that
        maintenance personnel can prioritize inspection and
        further assessment.

        The alert threshold is based on the project's threshold
        analysis and is intended for prototype decision support,
        not as a validated industrial maintenance standard.
        """
    )

    # ----------------------------------------------
    # INDIVIDUAL MACHINE INSPECTION
    # ----------------------------------------------

    st.divider()

    st.subheader(
        "🔎 Individual Machine Inspection"
    )

    st.write(
        "Select a machine record to review its operating "
        "conditions, predicted failure risk, and recommended "
        "maintenance action."
    )

    inspection_options = risk_df.sort_values(
        "Failure Probability (%)",
        ascending=False
    ).copy()

    inspection_options[
        "Selection Label"
    ] = inspection_options.apply(
        lambda row:
        f"UDI {int(row['UDI'])} | "
        f"{row['Product ID']} | "
        f"{row['Risk Level']} | "
        f"{float(row['Failure Probability (%)']):.2f}%",
        axis=1
    )

    selected_machine = st.selectbox(
        "Select Machine Record",
        inspection_options[
            "Selection Label"
        ].tolist()
    )

    selected_row = inspection_options[
        inspection_options[
            "Selection Label"
        ] == selected_machine
        ].iloc[0]
    selected_failure_probability = float(
        selected_row["Failure Probability (%)"]
    )

    selected_udi = int(
        selected_row["UDI"]
    )

    selected_rotational_speed = int(
        selected_row["Rotational speed [rpm]"]
    )

    selected_torque = float(
        selected_row["Torque [Nm]"]
    )

    selected_tool_wear = int(
        selected_row["Tool wear [min]"]
    )

    st.write(
        "#### Machine Identification"
    )

    id_col1, id_col2, id_col3 = st.columns(3)

    with id_col1:

        st.metric(
            "UDI",
            int(selected_row["UDI"])
        )

    with id_col2:

        st.metric(
            "Product ID",
            selected_row["Product ID"]
        )

    with id_col3:

        st.metric(
            "Product Type",
            selected_row["Type"]
        )

    st.write(
        "#### AI Risk Assessment"
    )

    risk_col1, risk_col2, risk_col3 = st.columns(3)

    with risk_col1:

        st.metric(
            "Failure Probability",
            f"{selected_failure_probability:.2f}%"
        )

    with risk_col2:

        st.metric(
            "Risk Level",
            selected_row["Risk Level"]
        )

    with risk_col3:

        st.metric(
            "Maintenance Alert",
            selected_row["Maintenance Alert"]
        )

    st.write(
        "#### Operating Conditions"
    )

    machine_conditions = pd.DataFrame(
        {
            "Parameter": [
                "Air Temperature",
                "Process Temperature",
                "Rotational Speed",
                "Torque",
                "Tool Wear"
            ],

            "Value": [
                f"{float(selected_row['Air temperature [K]']):.1f} K",
                f"{float(selected_row['Process temperature [K]']):.1f} K",
                f"{selected_rotational_speed} rpm",
                f"{selected_torque:.1f} Nm",
                f"{selected_tool_wear} min"
            ]
        }
    )

    st.dataframe(
        machine_conditions,
        width="stretch",
        hide_index=True
    )

    st.write(
        "#### Recommended Action"
    )

    selected_probability = selected_failure_probability

    if selected_probability >= 70:

        st.error(
            "CRITICAL PRIORITY — This record has a predicted "
            "failure probability of 70% or higher. Prioritize "
            "inspection and maintenance assessment."
        )


    elif selected_probability >= 60:

        st.warning(
            "MAINTENANCE ALERT — This record has crossed the "
            "60% provisional maintenance-alert threshold. "
            "Inspection and closer monitoring are recommended."
        )

    elif selected_probability >= 40:

        st.warning(
            "HIGH RISK — Below the 60% maintenance-alert threshold. "
            "Closer monitoring is recommended."
        )


    elif selected_probability >= 20:

        st.warning(
            "MODERATE RISK — This record has not crossed the "
            "maintenance-alert threshold, but closer monitoring "
            "is recommended."
        )


    else:

        st.success(
            "LOW RISK — This record is currently below the "
            "prototype maintenance-alert threshold. Continue "
            "routine monitoring and scheduled maintenance."
        )

    st.caption(
        "The maintenance recommendation is based on the LightGBM "
        "predicted failure probability and the application's "
        "prototype decision rules, including a provisional 60% "
        "maintenance-alert threshold. The recommendation is intended "
        "to support, not replace, engineering inspection and "
        "maintenance judgment."
    )


def render_control_room():
    import math
    import time
    import uuid

    page_header(
        "Machine Monitor",
        "Watch the readings. Check the status. Record your decision.",
        "Simulated Control Room"
    )
    st.caption(
        "Practice demo: these readings are generated by code, not live sensors or dataset rows. "
        "Your AI4I-trained AI checks them. One reading represents one simulated second."
    )

    def demo_reading(step):
        phase = step % 120
        # Independent, deliberately scripted load profile; never relabel AI4I rows as telemetry.
        load = 0.0
        if 22 <= phase <= 23:
            load = 1.0
        elif 45 <= phase <= 55:
            load = (phase - 44) / 12
        elif 56 <= phase <= 78:
            load = 1.0
        elif 79 <= phase <= 89:
            load = (90 - phase) / 12
        air = 300 + .25 * math.sin(step / 13)
        return {
            "step": step,
            "air": air,
            "process": air + 10 - 3 * load + .15 * math.sin(step / 7),
            "speed": 1500 - 300 * load + 12 * math.sin(step / 5),
            "torque": 40 + 32 * load + .4 * math.sin(step / 4),
            "wear": 110 + phase * .25,
            "phase": "Brief load spike" if 22 <= phase <= 23 else (
                "Load rising" if 45 <= phase <= 55 else (
                    "Sustained high load" if 56 <= phase <= 78 else (
                        "Load recovering" if 79 <= phase <= 89 else "Ordinary operation"))),
        }

    def demo_score(reading):
        features = pd.DataFrame([{
            "Air_temperature": reading["air"],
            "Process_temperature": reading["process"],
            "Rotational_speed": reading["speed"],
            "Torque": reading["torque"],
            "Tool_wear": reading["wear"],
            "Type_H": 0, "Type_L": 0, "Type_M": 1,
        }])[X_train.columns]
        return float(model.predict_proba(features)[0, 1]) * 100

    if "demo_room" not in st.session_state:
        st.session_state.demo_room = {
            "session_id": str(uuid.uuid4()), "step": -1, "running": False,
            "last_tick": time.monotonic(), "history": [], "events": [],
            "streak": 0, "warning_active": False, "advance": 1,
        }
    room = st.session_state.demo_room
    start_col, pause_col, next_col, speed_col = st.columns([1, 1, 1, 2])
    if start_col.button("▶ Start", key="demo_start", type="primary", use_container_width=True):
        room["running"] = True
        room["last_tick"] = time.monotonic()
    if pause_col.button("⏸ Pause", key="demo_pause", use_container_width=True):
        room["running"] = False
    if next_col.button("Next reading", key="demo_next", disabled=room["running"], use_container_width=True):
        room["advance"] += 1
    playback = speed_col.selectbox(
        "Playback", ["1× speed", "2× speed", "5× speed"], key="demo_speed"
    )
    tick_interval = {"1× speed": 1.0, "2× speed": .5, "5× speed": .2}[playback]

    @st.fragment(run_every="0.2s" if room["running"] else None)
    def demo_monitor():
        now = time.monotonic()
        count = room["advance"]
        room["advance"] = 0
        if room["running"]:
            elapsed_ticks = min(10, int((now - room["last_tick"]) / tick_interval))
            count += elapsed_ticks
            if elapsed_ticks:
                room["last_tick"] = now
        for _ in range(count):
            room["step"] += 1
            reading = demo_reading(room["step"])
            reading["score"] = demo_score(reading)
            room["streak"] = room["streak"] + 1 if reading["score"] >= 60 else 0
            reading["sustained"] = room["streak"] >= 3
            recent = room["history"][-4:] + [reading]
            reading["average"] = sum(r["score"] for r in recent) / len(recent)
            if reading["sustained"] and not room["warning_active"]:
                room["events"].append({
                    "warning_id": str(uuid.uuid4()), "step": reading["step"],
                    "score": reading["score"], "status": "Pending", "decision": "", "note": "",
                })
            room["warning_active"] = reading["sustained"]
            room["history"].append(reading)
            room["history"] = room["history"][-100:]
        latest = room["history"][-1]
        pending = [e for e in room["events"] if e["status"] == "Pending"]
        st.caption(
            f"Demo Machine A · {'RUNNING' if room['running'] else 'PAUSED'} · "
            f"Simulated second {room['step']} · Product type M"
        )
        history = pd.DataFrame(room["history"])
        top_left, top_right = st.columns(2)
        for column, label, field, unit, color in [
            (top_left, "Process temperature", "process", "°C", "#ed8a53"),
            (top_right, "Rotational speed", "speed", "rpm", "#45bce5"),
        ]:
            with column, st.container(border=True):
                values = history[field] - 273.15 if field == "process" else history[field]
                current_value = latest[field] - 273.15 if field == "process" else latest[field]
                st.markdown(f"**{label} · {current_value:.1f} {unit}**")
                chart = go.Figure(go.Scatter(
                    x=history["step"], y=values, mode="lines", fill="tozeroy",
                    line=dict(color=color, width=2.5), name=label))
                chart.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    height=185, margin=dict(l=10,r=10,t=5,b=15),
                    xaxis_title="Simulated seconds", yaxis_title=unit,
                    xaxis=dict(range=[max(0, room["step"] - 59), max(59, room["step"])]),
                    showlegend=False)
                if field == "process":
                    chart.update_yaxes(range=[float(values.min()) - 1, float(values.max()) + 1])
                st.plotly_chart(chart, theme="streamlit", width="stretch", key=f"simple_{field}_chart", config={"displayModeBar": False})
        bottom_left, bottom_right = st.columns(2)
        with bottom_left, st.container(border=True):
            st.markdown("**AI failure score**")
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=latest["score"],
                number={"suffix": "%", "font": {"size": 40}},
                gauge={"axis": {"range": [0, 100], "tickvals": [0, 60, 100]},
                       "bar": {"color": "#45bce5"}, "bgcolor": "rgba(128,128,128,0.18)",
                       "threshold": {"value": 60, "line": {"color": "#ffc857", "width": 3}}}))
            gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                height=195, margin=dict(l=30,r=30,t=20,b=5))
            st.plotly_chart(gauge, theme="streamlit", width="stretch", key="simple_score_gauge", config={"displayModeBar": False})
            st.caption("The AI's score for these readings—not percentage damage. Three scores in a row at 60% or above trigger a warning.")
        with bottom_right, st.container(border=True):
            st.markdown("**Machine status & action**")
            if pending:
                st.error(f"🔴 INSPECTION REQUESTED · {len(pending)} pending warning(s)")
                st.caption("A warning was triggered earlier. It still needs review, even if the score has fallen.")
            elif latest["sustained"]:
                st.warning("🟠 KEEP WATCHING · Warning reviewed; readings still trigger the rule.")
            elif latest["score"] >= 60:
                st.warning(f"🟠 WATCH · High score for {room['streak']} of 3 readings")
            else:
                st.success("🟢 MONITORING · No new warning")
                st.caption("This means no alert rule triggered; it does not guarantee the machine is safe.")
            st.markdown("**Your decision**")
            if pending:
                selected_warning = st.selectbox("Pending warning", [e["warning_id"] for e in pending],
                    format_func=lambda wid: next(f"Demo Machine A · second {e['step']} · score {e['score']:.1f}%" for e in pending if e['warning_id'] == wid), key="demo_warning")
                with st.form("demo_review_form"):
                    action = st.selectbox("Decision", ["Inspect machine", "Continue monitoring", "Schedule maintenance", "False alarm suspected"], key="demo_action")
                    note = st.text_input("Reason / inspection note", key="demo_note")
                    submitted = st.form_submit_button("Acknowledge and record decision", disabled=room["running"])
                st.caption("Pause playback to record a review. 'False alarm suspected' is a human note, not verified ground truth.")
                if submitted:
                    if not note.strip():
                        st.error("Enter a reason before recording your decision.")
                    else:
                        event = next(e for e in pending if e["warning_id"] == selected_warning)
                        try:
                            with sqlite3.connect(DATABASE_PATH) as conn:
                                conn.execute("""CREATE TABLE IF NOT EXISTS simulated_machine_reviews (
                                    warning_id TEXT PRIMARY KEY, session_id TEXT, reviewed_at_utc TEXT,
                                    simulated_second INTEGER, trigger_score REAL, decision TEXT, note TEXT)""")
                                conn.execute("INSERT INTO simulated_machine_reviews VALUES (?, ?, ?, ?, ?, ?, ?)", (
                                    event["warning_id"], room["session_id"], datetime.now(timezone.utc).isoformat(),
                                    event["step"], event["score"], action, note.strip()))
                            event.update(status="Reviewed", decision=action, note=note.strip())
                            st.rerun(scope="app")
                        except sqlite3.Error as exc:
                            st.error(f"Could not save the review; warning remains pending: {exc}")
            else:
                st.write("If a warning appears, pause the demo and record whether to inspect the machine or keep watching.")
        with st.expander("Extra readings and AI score history"):
            st.caption(
                f"Air temperature: {latest['air'] - 273.15:.1f} °C · "
                f"Torque: {latest['torque']:.1f} Nm · Tool wear: {latest['wear']:.1f} min. "
                "Temperatures are displayed in °C and supplied to the model in K."
            )
            chart = go.Figure()
            chart.add_trace(go.Scatter(x=history["step"], y=history["score"], name="Individual score", line=dict(color="#26a269", width=1.5)))
            chart.add_trace(go.Scatter(x=history["step"], y=history["average"], name="5-reading average", line=dict(color="#2563eb", width=2.5)))
            chart.add_hline(y=60, line_dash="dash", line_color="#d99b18", annotation_text="60% threshold")
            for event in room["events"]:
                if event["step"] >= max(0, room["step"] - 59):
                    chart.add_vline(x=event["step"], line_color="#e88c35", opacity=.5)
            chart.update_layout(height=260, margin=dict(l=15,r=15,t=25,b=30),
                xaxis_title="Simulated time (seconds)", yaxis_title="Model failure score (%)",
                yaxis=dict(range=[0,100]), legend=dict(orientation="h", y=1.18),
                xaxis=dict(range=[max(0, room["step"] - 59), max(59, room["step"])]))
            st.plotly_chart(chart, width="stretch", key="demo_score_chart")
            st.caption("Orange vertical lines mark warning triggers, not actual failures. Readings follow a repeating teaching scenario.")
        with st.expander("Warning history and saved reviews"):
            if room["events"]:
                st.dataframe(pd.DataFrame(room["events"])[["step", "score", "status", "decision", "note"]], hide_index=True)
            else:
                st.write("No warnings triggered in this session.")
            with sqlite3.connect(DATABASE_PATH) as conn:
                exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='simulated_machine_reviews'").fetchone()
                if exists:
                    st.dataframe(pd.read_sql_query("SELECT simulated_second, trigger_score, decision, note, reviewed_at_utc FROM simulated_machine_reviews ORDER BY reviewed_at_utc DESC LIMIT 50", conn), hide_index=True)
            st.caption("Pending warnings belong to this browser session. Submitted reviews are stored in SQLite; Streamlit Cloud local storage may reset on redeployment.")

    demo_monitor()

    with st.expander("How this demonstration works"):
        st.write(
            "Product type is fixed at M. Every 120 simulated seconds, a scripted cycle "
            "shows ordinary operation, a brief load spike, sustained high load, and recovery. "
            "This is a teaching scenario, not a validated physical machine model. "
            "Playback speed changes the animation speed, not the assumed sampling interval."
        )
        st.write(
            "The blue average uses up to five readings. The warning rule uses three "
            "consecutive individual scores at or above 60%. A brief spike can be suppressed; "
            "this rule can also delay or miss important warnings. No actual failure events "
            "or maintenance benefits are established by this simulation."
        )
        st.write(
            "Warnings remain pending until reviewed. Review decisions are saved separately "
            "from the AI4I data. Acknowledging a warning records a decision; it does not "
            "repair the simulated machine or change the model."
        )



def render_historical_replay():
    st.subheader('Historical Prediction Replay')
    st.info(
        "HOW TO READ THIS PAGE\n\n"
        "• Each step displays one operating record from the synthetic AI4I dataset.\n\n"
        "• The cards show that record's readings and the model's failure score.\n\n"
        "• Product ID identifies a product, not a machine. "
        "L, M and H are product quality categories.\n\n"
        "• Records are replayed in dataset order. They are not confirmed "
        "readings of one machine over time, and no actual sampling interval is provided.\n\n"
        "• Playback speed controls how quickly records appear on screen; "
        "it does not represent the original measurement interval."
    )

    # Prefer the existing historical monitoring records; fall back to the AI4I table
    # if the monitoring table is missing. Neither source is live sensor telemetry.
    @st.cache_data(show_spinner=False)
    def load_replay_observations(database_version):
        try:
            with sqlite3.connect(DATABASE_PATH) as replay_connection:
                return pd.read_sql_query(
                    "SELECT * FROM realtime_monitoring ORDER BY id ASC", replay_connection
                )
        except (sqlite3.Error, pd.errors.DatabaseError):
            return pd.DataFrame()


    # Use all 10,000 historical AI4I observations
    replay_df = df[[
        "UDI",
        "Product ID",
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure"
    ]].rename(columns={
        "UDI": "id",
        "Product ID": "product_id",
        "Type": "product_type",
        "Air temperature [K]": "air_temperature",
        "Process temperature [K]": "process_temperature",
        "Rotational speed [rpm]": "rotational_speed",
        "Torque [Nm]": "torque",
        "Tool wear [min]": "tool_wear",
        "Machine failure": "actual_failure"
    }).copy()

    st.caption(
        "Replay source: Complete AI4I dataset "
        "(10,000 historical observations)."
    )

    required_replay_columns = [
        "product_type",
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear"
    ]

    replay_df = replay_df.dropna(subset=required_replay_columns).reset_index(drop=True)
    if replay_df.empty:
        st.error("No complete historical observations are available for simulation.")
    else:
        # Match exactly the feature names and ordering used during model training.
        replay_features = pd.DataFrame({
            "Air_temperature": replay_df["air_temperature"].astype(float),
            "Process_temperature": replay_df["process_temperature"].astype(float),
            "Rotational_speed": replay_df["rotational_speed"].astype(float),
            "Torque": replay_df["torque"].astype(float),
            "Tool_wear": replay_df["tool_wear"].astype(float),
            "Type_H": (replay_df["product_type"] == "H").astype(int),
            "Type_L": (replay_df["product_type"] == "L").astype(int),
            "Type_M": (replay_df["product_type"] == "M").astype(int),
        })[X_train.columns]
        @st.cache_data(show_spinner=False)
        def score_replay_observations(database_version, _features):
            return model.predict_proba(_features)[:, 1]

        replay_probabilities = score_replay_observations(database_signature(), replay_features)
        replay_df["failure_probability"] = replay_probabilities * 100
        replay_df["risk_level"] = [risk_category(p) for p in replay_df["failure_probability"]]
        # ------------------------------------------
        # MAINTENANCE ALERT RULES
        # ------------------------------------------

        # Rule 1: Original single-observation alert
        replay_df["maintenance_alert"] = [
            "YES" if p >= ALERT_THRESHOLD else "NO"
            for p in replay_probabilities
        ]

        # Rule 2: Sustained alert
        # Requires 3 consecutive high-risk observations

        replay_df["high_risk_observation"] = (
                replay_df["failure_probability"] >= ALERT_THRESHOLD * 100
        )

        replay_df["sustained_alert"] = (
            replay_df["high_risk_observation"]
            .rolling(window=3, min_periods=3)
            .sum()
            .eq(3)
        )

        replay_df["sustained_maintenance_alert"] = (
            replay_df["sustained_alert"]
            .map({True: "YES", False: "NO"})
        )


        # Compare AI alerts with actual recorded failures
        def classify_prediction(row):
            predicted_failure = row["failure_probability"] >= ALERT_THRESHOLD * 100
            actual_failure = row["actual_failure"] == 1

            if predicted_failure and actual_failure:
                return "True Positive"
            elif predicted_failure and not actual_failure:
                return "False Positive"
            elif not predicted_failure and actual_failure:
                return "False Negative"
            else:
                return "True Negative"


        replay_df["prediction_outcome"] = replay_df.apply(
            classify_prediction,
            axis=1
        )

        print("\nPREDICTION OUTCOME SUMMARY")
        print(replay_df["prediction_outcome"].value_counts())
        print("Total classified:", len(replay_df))

        # All state belongs to the current Streamlit browser session.
        if "factory_step" not in st.session_state:
            st.session_state.factory_step = 0
        if "factory_running" not in st.session_state:
            st.session_state.factory_running = False
        # Create a separate review table; never modify historical machine records.
        with sqlite3.connect(DATABASE_PATH) as review_db:
            review_db.execute("""
                CREATE TABLE IF NOT EXISTS engineer_decisions (
                    review_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reviewed_at_utc TEXT NOT NULL,
                    replay_step INTEGER NOT NULL,
                    product_id TEXT NOT NULL,
                    failure_probability_percent REAL NOT NULL,
                    maintenance_alert TEXT NOT NULL,
                    engineer_decision TEXT NOT NULL,
                    reason TEXT NOT NULL
                )
            """)
        st.session_state.factory_step = min(
            st.session_state.factory_step, len(replay_df) - 1
        )

        st.subheader("Simulation Controls")
        control1, control2, control3, control4 = st.columns([1, 1, 1, 2])
        with control1:
            if st.button("▶ Start", use_container_width=True, type="primary"):
                if st.session_state.factory_step >= len(replay_df) - 1:
                    st.session_state.factory_step = 0
                st.session_state.factory_running = True
                st.session_state.factory_skip_first_tick = True
        with control2:
            if st.button("⏸ Pause", use_container_width=True):
                st.session_state.factory_running = False
        with control3:
            if st.button("↺ Restart", use_container_width=True):
                st.session_state.factory_running = False
                st.session_state.factory_step = 0
                st.session_state.factory_skip_first_tick = False
        with control4:
            speed_seconds = st.selectbox(
                "Seconds per observation", [1, 3, 5], index=0,
                help="Automatic replay speed; one historical observation per interval."
            )

        # Prevent Start from skipping the first observation on its own rerun.
        # Subsequent timed fragment reruns advance the replay.
        if "factory_skip_first_tick" not in st.session_state:
            st.session_state.factory_skip_first_tick = False


        # Streamlit fragments rerun this part automatically without a button click.
        # A stopped simulation still redraws but never advances its observation index.
        @st.fragment(run_every=f"{speed_seconds}s" if st.session_state.factory_running else None)
        def factory_replay_panel():
            if st.session_state.factory_running:
                if st.session_state.factory_skip_first_tick:
                    st.session_state.factory_skip_first_tick = False
                elif st.session_state.factory_step < len(replay_df) - 1:
                    st.session_state.factory_step += 1
                else:
                    st.session_state.factory_running = False

            position = st.session_state.factory_step
            current = replay_df.iloc[position]
            visible = replay_df.iloc[:position + 1].copy()
            status = "RUNNING" if st.session_state.factory_running else "PAUSED"
            st.write(
                f"**Simulation status:** {status}  |  "
                f"**Observation:** {position + 1:,} / {len(replay_df):,}  |  "
                f"**Alert threshold:** {ALERT_THRESHOLD:.0%}"
            )
            st.progress((position + 1) / len(replay_df))

            st.subheader("Current Operating Record")
            st.caption(
                "These values belong to the record currently displayed. "
                "The failure score is the model's estimate for these operating "
                "conditions—not the percentage of machine damage or time until failure."
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Product ID", str(current.get("product_id", current.get("id", "—"))))
            m2.metric("Product Type", str(current["product_type"]))
            m3.metric("Model Failure Score", f"{current['failure_probability']:.2f}%")
            m4.metric("Risk Level", str(current["risk_level"]))

            s1, s2, s3 = st.columns(3)
            s1.metric("Air Temperature", f"{current['air_temperature']:.1f} K")
            s2.metric("Process Temperature", f"{current['process_temperature']:.1f} K")
            s3.metric("Rotational Speed", f"{current['rotational_speed']:.0f} rpm")
            s4, s5 = st.columns(2)
            s4.metric("Torque", f"{current['torque']:.1f} Nm")
            s5.metric("Tool Wear", f"{current['tool_wear']:.0f} min")

            if current["maintenance_alert"] == "YES":
                st.error(
                    "🚨 MAINTENANCE ALERT — LightGBM predicted failure probability "
                    "has reached the provisional 60% threshold. Engineer review recommended."
                )
            elif current["failure_probability"] >= 20:
                st.warning("Elevated predicted risk — continue monitoring and assess operating conditions.")
            else:
                st.success("No maintenance alert for this observation.")

            # ------------------------------------------
            # SUSTAINED ALERT COMPARISON
            # ------------------------------------------

            st.write("#### Maintenance Alert Comparison")

            alert_col1, alert_col2 = st.columns(2)

            with alert_col1:
                st.metric(
                    "Original Alert (Single Observation)",
                    current["maintenance_alert"]
                )

            with alert_col2:
                st.metric(
                    "Sustained Alert (3 Consecutive)",
                    current["sustained_maintenance_alert"]
                )

            if current["sustained_alert"]:
                st.error(
                    "EXPERIMENTAL THREE-RECORD WARNING — "
                    "Three consecutive observations have exceeded "
                    "the 60% failure probability threshold."
                )

            elif current["maintenance_alert"] == "YES":
                st.warning(
                    "HIGH-RISK OBSERVATION — The original alert "
                    "threshold has been reached, but the sustained "
                    "warning condition has not been met."
                )

            st.caption(
                "Experimental comparison using historical AI4I "
                "observations. Consecutive dataset rows are not "
                "verified sequential measurements of one machine."
            )

            st.subheader("Central Machine Failure Monitoring")

            graph_view = st.radio(
                "Graph View",
                ["Live Window (Last 100)", "Full Dataset (10,000)"],
                horizontal=True,
                key="factory_graph_view"
            )

            if graph_view == "Full Dataset (10,000)":
                chart_history = replay_df.copy()

                chart_history["moving_average_5"] = (
                    chart_history["failure_probability"]
                    .rolling(window=5, min_periods=1)
                    .mean()
                )



            else:

                chart_history = visible.tail(100).copy()

                chart_history["moving_average_5"] = (

                    visible["failure_probability"]

                    .rolling(window=5, min_periods=1)

                    .mean()

                    .loc[chart_history.index]

                )

            # Use observation numbers for the horizontal axis
            chart_history["observation_number"] = (
                    chart_history.index + 1
            )

            st.caption(
                f"Displaying {len(chart_history):,} of "
                f"{len(replay_df):,} historical observations. "
                "Red dots indicate recorded machine failures."
            )

            # Create the central monitoring graph
            fig = go.Figure()

            # Green line: predicted failure probability
            fig.add_trace(go.Scatter(
                x=chart_history["observation_number"],
                y=chart_history["failure_probability"],
                mode="lines",
                name="Predicted Failure Probability",
                line=dict(color="#16A34A", width=2)
            ))

            # Red line: moving average
            fig.add_trace(go.Scatter(
                x=chart_history["observation_number"],
                y=chart_history["moving_average_5"],
                mode="lines",
                name="5-Observation Moving Average",
                line=dict(color="#2563EB", width=2)
            ))

            # Red dots: actual machine failures
            actual_failures = chart_history[
                chart_history["actual_failure"] == 1
                ]

            fig.add_trace(go.Scatter(
                x=actual_failures["observation_number"],
                y=actual_failures["failure_probability"],
                mode="markers",
                name="Actual Machine Failure",
                marker=dict(
                    color="#DC2626",
                    size=12,
                    symbol="circle",
                    line=dict(color="white", width=2)
                )
            ))

            # ------------------------------------------
            # SUSTAINED WARNING MARKERS
            # ------------------------------------------

            sustained_points = chart_history[
                chart_history["sustained_alert"]
            ]

            fig.add_trace(go.Scatter(
                x=sustained_points["observation_number"],
                y=sustained_points["failure_probability"],
                mode="markers",
                name="Sustained Warning (3 Observations)",
                marker=dict(
                    color="#F59E0B",
                    size=13,
                    symbol="diamond",
                    line=dict(color="#92400E", width=2)
                )
            ))

            # ------------------------------------------
            # HIGHLIGHT IMMEDIATE ALERT OBSERVATIONS
            # ------------------------------------------

            alert_points = chart_history[
                chart_history["maintenance_alert"] == "YES"
            ]

            for observation in alert_points["observation_number"]:
                fig.add_vrect(
                    x0=observation - 0.45,
                    x1=observation + 0.45,
                    fillcolor="#F59E0B",
                    opacity=0.15,
                    line_width=0,
                    layer="below"
                )

               

            # Maintenance alert threshold
            fig.add_hline(
                y=ALERT_THRESHOLD * 100,
                line_dash="dash",
                line_color="#D69E2E",
                annotation_text="Alert Threshold (60%)"
            )

            # ------------------------------------------
            # GRAPH LEGEND — ADD ONLY ONCE
            # ------------------------------------------

            fig.add_trace(go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name="Orange Shading: Immediate Alert",
                marker=dict(
                    symbol="square",
                    size=12,
                    color="#F59E0B",
                    opacity=0.35
                ),
                showlegend=True
            ))

            fig.add_trace(go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                name="Alert Threshold (60%)",
                line=dict(
                    color="#D69E2E",
                    dash="dash",
                    width=2
                ),
                showlegend=True
            ))

            fig.update_layout(
                title=None,
                xaxis_title="Observation Number (Not Actual Time)",
                yaxis_title="Failure Probability (%)",
                yaxis=dict(range=[0, 100]),
                hovermode="x unified",
                height=450,
                legend=dict(orientation="h", y=-0.25),
                margin=dict(l=20, r=20, t=60, b=80)
            )
            st.subheader("Failure Scores Across Operating Records")
            st.markdown(
                "**How to read this graph:**\n\n"
                "- **Horizontal axis:** operating record number, not elapsed time.\n"
                "- **Vertical axis:** model failure score, from 0% to 100%.\n"
                "- **Green line:** the model's score for each record.\n"
                "- **Blue line:** the average of the latest five record scores "
                "(fewer at the beginning).\n"
                "- **Red dots:** records labelled as failure in the dataset; "
                "their height follows the model score.\n"
                "- **Dashed orange line:** the 60% single-record warning threshold.\n"
                "- **Orange shading:** records where that warning triggers."
            )
            st.caption(
                "The blue line smooths neighbouring record scores. "
                "It does not establish deterioration of one machine over time "
                "or prove that failures were predicted in advance."
            )

            st.plotly_chart(
                fig,
                width="stretch",
                key="factory_failure_probability_chart"
            )

            # ------------------------------------------
            # COMPARISON OF MAINTENANCE ALERT RULES
            # ------------------------------------------


            # ------------------------------------------
            # INTERACTIVE ALERT THRESHOLD EXPERIMENT
            # ------------------------------------------

            st.subheader("Warning Evaluation — Unseen Test Records")
            st.caption(
                "The graph above replays all records. The evaluation below uses only "
                "the 10% test split that was excluded from model training. "
                "These totals cover the whole test set, regardless of playback position."
            )

            # Match test membership using source record IDs, not product type or playback order.
            test_record_ids = df.loc[X_test.index, "UDI"]
            test_records = replay_df.loc[replay_df["id"].isin(test_record_ids)].copy()
            if len(test_records) != len(X_test):
                st.error("Test record matching failed. Evaluation has been stopped.")
                st.stop()
            test_actual = test_records["actual_failure"].eq(1)
            st.write(
                f"**Evaluation sample:** {len(test_records):,} test records, including "
                f"{int(test_actual.sum()):,} failure-labelled records."
            )

            def test_warning_results(threshold_percent):
                warnings = test_records["failure_probability"].ge(threshold_percent)
                tp = int((warnings & test_actual).sum())
                fp = int((warnings & ~test_actual).sum())
                fn = int((~warnings & test_actual).sum())
                tn = int((~warnings & ~test_actual).sum())
                precision = tp / (tp + fp) if tp + fp else None
                recall = tp / (tp + fn) if tp + fn else None
                return tp, fp, fn, tn, precision, recall

            st.markdown(f"#### Current single-record rule: {ALERT_THRESHOLD:.0%}")
            tp, fp, fn, tn, precision, recall = test_warning_results(ALERT_THRESHOLD * 100)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Correct warnings", tp)
            c2.metric("False warnings", fp)
            c3.metric("Missed failure records", fn)
            c4.metric("Correct normal records", tn)
            st.info(
                f"Of {int(test_actual.sum()):,} test records labelled as failure, "
                f"the model warned on {tp:,} and missed {fn:,}. "
                f"It also warned on {fp:,} normal records. "
                "These are record classifications, not counts of machines, "
                "engineer visits, or failures prevented."
            )

            st.markdown("#### Explore another warning threshold")
            experiment_threshold = st.slider(
                "Experimental alert threshold (%)",
                min_value=20, max_value=90, value=60, step=5,
                key="experimental_alert_threshold",
                help="Changes the comparison below; the graph and replay warning rule stay at 60%."
            )
            def result_column(threshold_percent):
                a, b, c, d, p, r = test_warning_results(threshold_percent)
                return {
                    "Correct warnings": a,
                    "False warnings": b,
                    "Missed failure records": c,
                    "Correct normal records": d,
                    "Precision (%)": round(p * 100, 2) if p is not None else None,
                    "Recall (%)": round(r * 100, 2) if r is not None else None,
                }
            st.dataframe(pd.DataFrame({
                f"Current rule ({ALERT_THRESHOLD:.0%})": result_column(ALERT_THRESHOLD * 100),
                f"Trial rule ({experiment_threshold}%)": result_column(experiment_threshold),
            }), width="stretch")
            st.caption(
                "Precision: among warned records, how many have a failure label? "
                "Recall: among failure-labelled records, how many triggered a warning? "
                "An undefined percentage is left blank."
            )
            st.warning(
                "Trying thresholds here is exploratory. If you choose a threshold using "
                "these results, this test set has influenced that choice. Confirm the chosen "
                "rule on a separate untouched evaluation set before claiming final performance. "
                "This dataset does not establish how long before a failure an alert occurs."
            )


            chart_history.index = range(position + 2 - len(chart_history), position + 2)
            chart_history.index.name = "Replay Step"


            st.subheader("Maintenance Engineer Review")
            st.caption(
                "The AI recommends inspection; an engineer makes the final decision. "
                "Pause the simulation before submitting a review."
            )
            with st.form("factory_engineer_review"):
                engineer_decision = st.selectbox(
                    "Engineer decision",
                    ["Inspect machine", "Continue monitoring", "False alarm suspected",
                     "Schedule maintenance"]
                )
                engineer_note = st.text_area("Reason / inspection note")
                review_submitted = st.form_submit_button("Record Engineer Decision")
            if review_submitted:
                if st.session_state.factory_running:
                    st.warning("Pause the simulation first, then submit your decision.")
                elif not engineer_note.strip():
                    st.warning("Enter a reason before recording the decision.")
                else:
                    try:
                        with sqlite3.connect(DATABASE_PATH) as review_db:
                            review_db.execute("""
                                INSERT INTO engineer_decisions
                                (reviewed_at_utc, replay_step, product_id,
                                 failure_probability_percent, maintenance_alert,
                                 engineer_decision, reason)
                                VALUES (?, ?, ?, ?, ?, ?, ?)
                            """, (
                                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                position + 1,
                                str(current.get("product_id", current.get("id", "—"))),
                                round(float(current["failure_probability"]), 2),
                                str(current["maintenance_alert"]),
                                engineer_decision,
                                engineer_note.strip()
                            ))
                        load_engineer_decisions.clear()
                        st.success("Engineer decision saved to the SQLite database.")
                    except sqlite3.Error as exc:
                        st.error(f"Could not save the engineer decision: {exc}")

            st.subheader("Recent Replay History")
            st.dataframe(
                visible.tail(15).iloc[::-1][[
                    "product_type", "air_temperature", "process_temperature",
                    "rotational_speed", "torque", "tool_wear",
                    "failure_probability", "risk_level", "maintenance_alert"
                ]].round(2),
                width="stretch", hide_index=True
            )
            try:
                @st.cache_data(ttl=60, show_spinner=False)
                def load_engineer_decisions():
                    with sqlite3.connect(DATABASE_PATH) as review_db:
                        return pd.read_sql_query("""
                        SELECT review_id AS "Review ID",
                               reviewed_at_utc AS "Reviewed At (UTC)",
                               replay_step AS "Replay Step",
                               product_id AS "Product ID",
                               failure_probability_percent AS "Failure Probability (%)",
                               maintenance_alert AS "Maintenance Alert",
                               engineer_decision AS "Engineer Decision",
                               reason AS "Reason"
                        FROM engineer_decisions
                        ORDER BY review_id DESC
                        """, review_db)
                review_table = load_engineer_decisions()
                if not review_table.empty:
                    st.subheader("Engineer Decision Log (Saved in SQLite)")
                    st.dataframe(review_table, width="stretch", hide_index=True)
                    st.download_button(
                        "Download Engineer Decisions (CSV)",
                        review_table.to_csv(index=False).encode("utf-8"),
                        file_name="prem_dss_engineer_decisions.csv", mime="text/csv"
                    )
            except (sqlite3.Error, pd.errors.DatabaseError) as exc:
                st.error(f"Could not load engineer decision history: {exc}")
            st.caption(
                "LightGBM scores are computed from the stored observations and displayed "
                "as the replay advances. "
                "The 60% alert threshold is exploratory, not independently validated. "
                "This replay is a demonstration, not real-time sensor monitoring or "
                "independent evaluation of model performance. Engineer decisions "
                "are saved in the local SQLite engineer_decisions table."
            )

            with st.expander("Why the three-record rule is only a demonstration"):
                st.write(
                    "The three-record rule checks neighbouring rows in dataset order. "
                    "Those rows are not verified successive readings of one machine. "
                    "The five-record moving average has the same limitation. "
                    "Neither proves that temporal monitoring reduces false alarms."
                )
                st.write(
                    f"Across all {len(replay_df):,} replay records, including training records, "
                    f"the single-record rule flags {int(replay_df['maintenance_alert'].eq('YES').sum()):,} "
                    f"records and the three-record rule flags "
                    f"{int(replay_df['sustained_alert'].sum()):,}. "
                    "Fewer flagged records alone does not establish a better rule: "
                    "a rule can also suppress warnings on failure-labelled records."
                )



        factory_replay_panel()


def render_risk_factors():
    st.subheader('Risk Factors')

    st.info(
        """
        This analysis is descriptive. The observed relationships
        show associations between operating conditions and machine
        failures in the dataset. They should not be interpreted as
        proof that a particular operating condition directly caused
        a failure.
        """
    )

    st.divider()

    # ----------------------------------------------
    # LOAD SAVED ANALYSIS RESULTS
    # ----------------------------------------------

    required_files = ["tool_wear_risk_analysis.csv", "torque_risk_analysis.csv",
                      "speed_risk_analysis.csv", "product_type_risk_analysis.csv"]
    missing_files = [name for name in required_files if not (APP_DIR / name).is_file()]
    if missing_files:
        st.warning("To show saved risk-factor charts, keep these existing project files beside app.py: "
                   + ", ".join(missing_files))
        return

    tool_wear_risk = pd.read_csv(
        APP_DIR / "tool_wear_risk_analysis.csv"
    )

    torque_risk = pd.read_csv(
        APP_DIR / "torque_risk_analysis.csv"
    )

    speed_risk = pd.read_csv(
        APP_DIR / "speed_risk_analysis.csv"
    )

    product_risk = pd.read_csv(
        APP_DIR / "product_type_risk_analysis.csv"
    )

    # ----------------------------------------------
    # KEY RISK INDICATORS
    # ----------------------------------------------

    st.subheader(
        "Key Historical Risk Indicators"
    )

    indicator1, indicator2, indicator3 = st.columns(3)

    with indicator1:

        st.metric(
            "Tool Wear 201+ min",
            "15.49%",
            help=(
                "Observed machine failure rate among records "
                "with tool wear above 200 minutes."
            )
        )

    with indicator2:

        st.metric(
            "Torque 61+ Nm",
            "41.95%",
            help=(
                "Observed machine failure rate among records "
                "with torque above 60 Nm."
            )
        )

    with indicator3:

        st.metric(
            "Speed ≤1300 rpm",
            "22.69%",
            help=(
                "Observed machine failure rate among records "
                "with rotational speed at or below 1300 rpm."
            )
        )

    st.caption(
        "These percentages are observed historical failure "
        "rates within the AI4I dataset, not predicted "
        "probabilities for an individual machine."
    )

    # ----------------------------------------------
    # TOOL WEAR ANALYSIS
    # ----------------------------------------------

    st.divider()

    st.subheader(
        "1. Tool Wear and Failure Risk"
    )

    st.write(
        "Failure rates remain relatively low across most "
        "tool-wear ranges, but increase substantially once "
        "tool wear exceeds 200 minutes."
    )

    tool_col1, tool_col2 = st.columns(
        [1.4, 1]
    )

    with tool_col1:

        st.bar_chart(
            tool_wear_risk,
            x="Tool Wear Range",
            y="Failure Rate (%)"
        )

    with tool_col2:

        st.dataframe(
            tool_wear_risk,
            width="stretch",
            hide_index=True
        )

    st.warning(
        """
        **Historical insight:** Records with tool wear above
        200 minutes had an observed failure rate of **15.49%**,
        substantially higher than the approximately 2–3%
        observed across the lower tool-wear ranges.
        """
    )

    # ----------------------------------------------
    # TORQUE ANALYSIS
    # ----------------------------------------------

    st.divider()

    st.subheader(
        "2. Torque and Failure Risk"
    )

    st.write(
        "Torque shows a non-linear risk pattern. Failure rates "
        "are higher at both very low and very high torque levels."
    )

    torque_col1, torque_col2 = st.columns(
        [1.4, 1]
    )

    with torque_col1:

        st.bar_chart(
            torque_risk,
            x="Torque Range",
            y="Failure Rate (%)"
        )

    with torque_col2:

        st.dataframe(
            torque_risk,
            width="stretch",
            hide_index=True
        )

    st.warning(
        """
        **Historical insight:** The observed failure rate was
        **14.59%** at 0–20 Nm and increased to **41.95%**
        for records above 60 Nm. The intermediate torque
        ranges had considerably lower failure rates.
        """
    )

    # ----------------------------------------------
    # ROTATIONAL SPEED ANALYSIS
    # ----------------------------------------------

    st.divider()

    st.subheader(
        "3. Rotational Speed and Failure Risk"
    )

    st.write(
        "Rotational speed also shows higher observed failure "
        "rates at the extremes rather than a simple linear pattern."
    )

    speed_col1, speed_col2 = st.columns(
        [1.4, 1]
    )

    with speed_col1:

        st.bar_chart(
            speed_risk,
            x="Speed Range",
            y="Failure Rate (%)"
        )

    with speed_col2:

        st.dataframe(
            speed_risk,
            width="stretch",
            hide_index=True
        )

    st.warning(
        """
        **Historical insight:** Records at or below 1300 rpm
        had an observed failure rate of **22.69%**, while
        records above 1900 rpm had a failure rate of **8.54%**.
        The middle speed ranges showed much lower failure rates.
        """
    )

    # ----------------------------------------------
    # PRODUCT TYPE ANALYSIS
    # ----------------------------------------------

    st.divider()

    st.subheader(
        "4. Product Type and Failure Risk"
    )

    st.write(
        "Failure rates also differ across the three product "
        "quality categories represented in the dataset."
    )

    product_col1, product_col2 = st.columns(
        [1.4, 1]
    )

    with product_col1:

        st.bar_chart(
            product_risk,
            x="Type",
            y="Failure Rate (%)"
        )

    with product_col2:

        st.dataframe(
            product_risk,
            width="stretch",
            hide_index=True
        )

    st.info(
        """
        **Historical insight:** Type L had the highest observed
        failure rate at **3.92%**, followed by Type M at
        **2.77%** and Type H at **2.09%**.
        """
    )

    # ----------------------------------------------
    # BI INTERPRETATION
    # ----------------------------------------------

    st.divider()

    st.subheader(
        "Business Intelligence Interpretation"
    )

    st.write(
        """
        The analysis indicates that machine failure risk is not
        associated with only one operating variable or with a
        simple increase in every variable.

        Particularly notable historical risk conditions include
        very high torque, very low rotational speed, high tool
        wear, and extreme operating ranges.

        These insights can support maintenance personnel in
        identifying operating conditions that deserve closer
        attention and complement the machine-learning predictions
        provided elsewhere in the application.
        """
    )

    st.success(
        """
        **Decision-support implication**

        Predictive probabilities identify which machine records
        may require attention, while risk-factor analysis provides
        additional historical context for understanding operating
        conditions associated with machine failures.
        """
    )


def render_validation():
    st.subheader('Validation & Limitations')
    st.info("The 1,000-record test set was not used to fit the model. "
            "However, comparing thresholds on this same test set is exploratory; "
            "a separate validation set is required for unbiased threshold selection.")
    st.subheader("Maintenance Alert Evaluation — 60% Threshold")
    a, b, c, d = st.columns(4)
    a.metric("True Negatives", alert_evaluation["tn"])
    b.metric("False Positives", alert_evaluation["fp"])
    c.metric("False Negatives", alert_evaluation["fn"])
    d.metric("True Positives", alert_evaluation["tp"])
    a, b, c = st.columns(3)
    a.metric("Failures Detected", f"{alert_evaluation['tp']} / {alert_evaluation['tp'] + alert_evaluation['fn']}")
    b.metric("Recall", f"{alert_evaluation['recall']:.2%}")
    c.metric("F1-score", f"{alert_evaluation['f1']:.2%}")
    st.subheader("Validation Case Examples")
    validation_results = df.loc[X_test.index, ["UDI", "Product ID", "Type",
                                               "Air temperature [K]", "Process temperature [K]",
                                               "Rotational speed [rpm]",
                                               "Torque [Nm]", "Tool wear [min]", "Machine failure"]].copy()
    validation_results["Failure Probability (%)"] = (y_prob * 100).round(2)
    validation_results["Predicted Alert"] = ["YES" if p >= ALERT_THRESHOLD else "NO" for p in y_prob]
    actual = y_test.to_numpy()
    predicted = (y_prob >= ALERT_THRESHOLD).astype(int)
    validation_results["Validation Result"] = [
        "True Positive" if a == 1 and p == 1 else
        "False Negative" if a == 1 else
        "False Positive" if p == 1 else "True Negative"
        for a, p in zip(actual, predicted)]
    case_type = st.selectbox("Select Validation Outcome",
                             ["True Positive", "False Negative", "False Positive", "True Negative"])
    cases = validation_results[validation_results["Validation Result"] == case_type]
    st.write(f"Showing **{len(cases)}** {case_type} records.")
    st.dataframe(cases.sort_values("Failure Probability (%)", ascending=False),
                 width="stretch", hide_index=True)
    st.subheader("Prototype Limitations")
    st.warning(f"The provisional 60% rule missed {alert_evaluation['fn']} actual failures "
               f"and generated {alert_evaluation['fp']} false alarms in this test set.")
    st.warning("AI4I 2020 is a synthetic dataset. These results do not demonstrate "
               "reliability on real industrial equipment or live sensor data.")
    st.warning("The threshold was compared using the test set, so its apparent "
               "performance may be optimistic. Choose thresholds on validation data "
               "and reserve an untouched test set for final evaluation.")
    st.info("AI predictions are decision-support signals, not automatic maintenance orders. "
            "A qualified engineer should review alerts before acting.")


def render_performance():
    st.subheader('Model Performance')
    st.subheader("Deployed Prediction Model: LightGBM")
    st.info("The application uses a class-weighted LightGBM classifier. "
            "The metrics below are calculated from the current 90/10 split, "
            "not copied from earlier Random Forest experiments.")
    a, b, c, d = st.columns(4)
    a.metric("Accuracy (50%)", f"{standard_evaluation['accuracy']:.2%}")
    b.metric("Precision (50%)", f"{standard_evaluation['precision']:.2%}")
    c.metric("Recall (50%)", f"{standard_evaluation['recall']:.2%}")
    d.metric("F1-score (50%)", f"{standard_evaluation['f1']:.2%}")
    st.subheader("LightGBM Confusion Matrix — 50% Threshold")
    st.dataframe(pd.DataFrame({"Measure": ["True Negatives", "False Positives",
                                           "False Negatives", "True Positives"],
                               "Count": [standard_evaluation[k] for k in ["tn", "fp", "fn", "tp"]]}),
                 width="stretch", hide_index=True)
    st.subheader("Exploratory Threshold Comparison")
    threshold_table = pd.DataFrame([{
        "Threshold (%)": int(round(r["threshold"] * 100)),
        "Failures Detected": r["tp"], "Failures Missed": r["fn"],
        "False Alarms": r["fp"],
        "Precision (%)": round(r["precision"] * 100, 2),
        "Recall (%)": round(r["recall"] * 100, 2),
        "F1-score (%)": round(r["f1"] * 100, 2)}
        for r in threshold_evaluations])
    st.dataframe(threshold_table, width="stretch", hide_index=True)
    st.info(f"The application currently uses a provisional {ALERT_THRESHOLD:.0%} "
            "maintenance-alert threshold. Its test-set comparison is exploratory "
            "and should not be treated as independent threshold validation.")
    st.subheader("LightGBM Feature Importance — Current Model")
    importance = pd.DataFrame({"Feature": X_train.columns,
                               "Importance": model.feature_importances_})
    st.bar_chart(importance.set_index("Feature").sort_values("Importance", ascending=False))
    st.caption("Built-in LightGBM feature importance is model-specific and does not "
               "establish causation.")


def render_dataset():
    st.subheader('View Dataset')

    st.metric(
        "Database Records",
        f"{len(df):,}"
    )

    st.divider()

    selected_type = st.selectbox(
        "Filter by Product Type",
        [
            "All",
            "L",
            "M",
            "H"
        ]
    )

    if selected_type == "All":

        filtered_df = df

    else:

        filtered_df = df[
            df["Type"] == selected_type
            ]

    st.write(
        f"Showing **{len(filtered_df):,}** records."
    )

    st.dataframe(
        filtered_df,
        width="stretch",
        hide_index=True
    )


if page == "Dashboard":
    render_dashboard()
    show_page_guide('dashboard')
elif page == "Check a Reading":
    render_prediction()
    show_page_guide('prediction')
elif page == "Simulated Control Room":
    render_control_room()
    show_page_guide('control_room')
elif page == "Historical Analysis":
    page_header("Historical Analysis",
                "Explore recorded examples, model scores, and operating conditions.",
                "AI4I Dataset")
    replay_tab, risk_tab, factors_tab, data_tab = st.tabs(
        ["Prediction Replay", "Record Risk", "Risk Factors", "View Dataset"])
    with replay_tab:
        render_historical_replay()
        show_page_guide('historical_replay')
    with risk_tab:
        render_risk_records()
        show_page_guide('risk_records')
    with factors_tab:
        render_risk_factors()
        show_page_guide('risk_factors')
    with data_tab:
        render_dataset()
        show_page_guide('dataset')
    show_page_guide('historical_intro')
elif page == "Model Results & Limitations":
    page_header("Model Results & Limitations",
                "Review prediction performance, example outcomes, and prototype limits.",
                "Model Evaluation")
    results_tab, limits_tab = st.tabs(["Model Performance", "Validation & Limitations"])
    with results_tab:
        render_performance()
        show_page_guide('performance')
    with limits_tab:
        render_validation()
        show_page_guide('validation')
    show_page_guide('results_intro')
