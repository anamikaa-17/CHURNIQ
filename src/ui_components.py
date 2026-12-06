"""Enterprise SaaS UI theme, Inter typography, KPI cards, and layout components."""

from __future__ import annotations

import html
import streamlit as st

from src.config import APP_NAME, APP_TAGLINE, PALETTE


def inject_enterprise_css() -> None:
    """Inject ChurnIQ dark SaaS theme CSS using exact palette tokens and Inter font."""
    css = f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"], .stApp {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: {PALETTE['text']};
        }}

        [data-testid="stAppViewContainer"] {{
            background-color: {PALETTE['bg']};
        }}

        [data-testid="stHeader"] {{
            background-color: rgba(11, 17, 32, 0.85);
            backdrop-filter: blur(8px);
            border-bottom: 1px solid {PALETTE['border']};
        }}

        [data-testid="stSidebar"] {{
            background-color: {PALETTE['sidebar']};
            border-right: 1px solid {PALETTE['border']};
        }}

        [data-testid="stSidebar"] * {{
            font-family: 'Inter', sans-serif;
        }}

        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }}

        h1, h2, h3, h4 {{
            font-family: 'Inter', sans-serif;
            color: {PALETTE['text']};
            letter-spacing: -0.02em;
        }}

        /* Top Brand & Page Header */
        .churniq-topbar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: {PALETTE['card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 12px;
            padding: 16px 22px;
            margin-bottom: 18px;
        }}

        .churniq-topbar-left {{
            display: flex;
            flex-direction: column;
            gap: 4px;
        }}

        .churniq-page-title {{
            font-size: 1.38rem;
            font-weight: 700;
            color: {PALETTE['text']};
            margin: 0;
            line-height: 1.25;
        }}

        .churniq-page-sub {{
            font-size: 0.86rem;
            color: {PALETTE['text_muted']};
            margin: 0;
        }}

        .churniq-badge {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            background: {PALETTE['card_alt']};
            border: 1px solid {PALETTE['border']};
            color: {PALETTE['text']};
        }}

        .churniq-badge-accent {{
            background: linear-gradient(135deg, rgba(139,92,246,0.22), rgba(59,130,246,0.22));
            border: 1px solid rgba(139,92,246,0.55);
            color: #DDD6FE;
        }}

        /* Sidebar Brand Card */
        .sidebar-brand {{
            background: {PALETTE['card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 12px;
            padding: 14px 16px;
            margin-bottom: 14px;
        }}

        .sidebar-brand-row {{
            display: flex;
            align-items: center;
            gap: 10px;
        }}

        .sidebar-logo {{
            width: 34px;
            height: 34px;
            border-radius: 9px;
            background: linear-gradient(135deg, {PALETTE['purple']}, {PALETTE['blue']});
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 0.95rem;
            color: #FFFFFF;
            flex-shrink: 0;
        }}

        .sidebar-title {{
            font-size: 1.08rem;
            font-weight: 700;
            color: {PALETTE['text']};
            line-height: 1.1;
        }}

        .sidebar-tagline {{
            font-size: 0.72rem;
            color: {PALETTE['text_muted']};
            margin-top: 6px;
            line-height: 1.35;
        }}

        /* KPI Cards */
        .kpi-card {{
            background: {PALETTE['card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 12px;
            padding: 16px 18px;
            height: 100%;
            transition: border-color 0.15s ease;
        }}

        .kpi-card:hover {{
            border-color: rgba(139, 92, 246, 0.55);
        }}

        .kpi-card-highlight {{
            background: linear-gradient(145deg, rgba(139, 92, 246, 0.14), rgba(59, 130, 246, 0.08)), {PALETTE['card']};
            border: 1px solid rgba(139, 92, 246, 0.45);
        }}

        .kpi-label {{
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {PALETTE['text_muted']};
            margin-bottom: 8px;
        }}

        .kpi-value {{
            font-size: 1.68rem;
            font-weight: 700;
            color: {PALETTE['text']};
            line-height: 1.15;
            margin-bottom: 6px;
        }}

        .kpi-delta {{
            font-size: 0.78rem;
            font-weight: 500;
            color: {PALETTE['text_muted']};
        }}

        .kpi-delta.good {{ color: {PALETTE['green']}; }}
        .kpi-delta.warn {{ color: {PALETTE['amber']}; }}
        .kpi-delta.bad {{ color: {PALETTE['red']}; }}

        /* Section Cards */
        .section-card {{
            background: {PALETTE['card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 12px;
            padding: 18px 20px;
            margin-bottom: 14px;
        }}

        .section-header {{
            font-size: 0.98rem;
            font-weight: 600;
            color: {PALETTE['text']};
            margin-bottom: 4px;
        }}

        .section-caption {{
            font-size: 0.80rem;
            color: {PALETTE['text_muted']};
            margin-bottom: 12px;
        }}

        /* Strategy & Insight Items */
        .action-card {{
            background: {PALETTE['card_alt']};
            border: 1px solid {PALETTE['border']};
            border-left: 3px solid {PALETTE['purple']};
            border-radius: 8px;
            padding: 12px 14px;
            margin-bottom: 10px;
        }}

        .action-title {{
            font-size: 0.88rem;
            font-weight: 600;
            color: {PALETTE['text']};
            margin-bottom: 3px;
        }}

        .action-detail {{
            font-size: 0.80rem;
            color: {PALETTE['text_muted']};
            line-height: 1.4;
        }}

        /* Risk Pills */
        .risk-pill {{
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
        }}
        .risk-high {{ background: rgba(239, 68, 68, 0.16); color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.45); }}
        .risk-medium {{ background: rgba(245, 158, 11, 0.16); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.45); }}
        .risk-low {{ background: rgba(34, 197, 94, 0.16); color: #86EFAC; border: 1px solid rgba(34, 197, 94, 0.45); }}

        /* Streamlit native widgets dark refinement */
        div[data-testid="stMetric"] {{
            background-color: {PALETTE['card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 10px;
            padding: 12px 16px;
        }}

        div[data-baseweb="select"] > div,
        .stTextInput > div > div > input,
        .stNumberInput > div > div > input,
        .stTextArea textarea {{
            background-color: {PALETTE['card_alt']} !important;
            border-color: {PALETTE['border']} !important;
            color: {PALETTE['text']} !important;
        }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            border-bottom: 1px solid {PALETTE['border']};
        }}

        .stTabs [data-baseweb="tab"] {{
            background-color: {PALETTE['card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 8px 8px 0 0;
            color: {PALETTE['text_muted']};
            padding: 8px 16px;
            font-weight: 500;
        }}

        .stTabs [aria-selected="true"] {{
            background-color: {PALETTE['card_alt']} !important;
            border-color: {PALETTE['purple']} !important;
            color: {PALETTE['text']} !important;
        }}

        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, {PALETTE['purple']}, {PALETTE['blue']});
            border: none;
            color: #FFFFFF;
            font-weight: 600;
        }}

        .stButton > button[kind="secondary"] {{
            background-color: {PALETTE['card_alt']};
            border: 1px solid {PALETTE['border']};
            color: {PALETTE['text']};
        }}

        div[data-testid="stDataFrame"] {{
            border: 1px solid {PALETTE['border']};
            border-radius: 10px;
            overflow: hidden;
        }}

        div[data-testid="stExpander"] {{
            background-color: {PALETTE['card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 10px;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    """Render ChurnIQ brand header inside the sidebar."""
    st.sidebar.markdown(
        f"""
        <div class="sidebar-brand">
            <div class="sidebar-brand-row">
                <div class="sidebar-logo">CQ</div>
                <div>
                    <div class="sidebar-title">{html.escape(APP_NAME)}</div>
                </div>
            </div>
            <div class="sidebar-tagline">{html.escape(APP_TAGLINE)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge_text: str = "Enterprise Analytics") -> None:
    """Render a clean SaaS top header bar for the current module."""
    st.markdown(
        f"""
        <div class="churniq-topbar">
            <div class="churniq-topbar-left">
                <div class="churniq-page-title">{html.escape(title)}</div>
                <div class="churniq-page-sub">{html.escape(subtitle)}</div>
            </div>
            <div class="churniq-badge churniq-badge-accent">{html.escape(badge_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta: str = "",
    delta_tone: str = "neutral",
    highlight: bool = False,
) -> None:
    """Render a styled dark-theme KPI card."""
    card_cls = "kpi-card kpi-card-highlight" if highlight else "kpi-card"
    tone_cls = delta_tone if delta_tone in ("good", "warn", "bad") else ""
    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-delta {tone_cls}">{html.escape(delta)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_pill(tier: str) -> str:
    """Return HTML pill badge for High / Medium / Low risk."""
    cls = "risk-low"
    if tier == "High Risk":
        cls = "risk-high"
    elif tier == "Medium Risk":
        cls = "risk-medium"
    return f'<span class="risk-pill {cls}">{html.escape(tier)}</span>'
