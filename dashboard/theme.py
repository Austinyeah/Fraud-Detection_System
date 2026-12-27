"""Shared visual language for the investigator dashboard."""

from __future__ import annotations

import streamlit as st

DARK = {
    "bg": "#0B1016",
    "panel": "#121924",
    "raised": "#182231",
    "border": "#243044",
    "text": "#E8EEF6",
    "muted": "#93A0B5",
    "accent": "#4C8DFF",
    "high": "#D4534A",
    "medium": "#C4922A",
    "low": "#3D9A74",
    "input": "#0F1620",
}
LIGHT = {
    "bg": "#F3F6FA",
    "panel": "#FFFFFF",
    "raised": "#F7F9FC",
    "border": "#D5DEEA",
    "text": "#142033",
    "muted": "#5C6B80",
    "accent": "#1F5FBF",
    "high": "#B42318",
    "medium": "#9A6700",
    "low": "#0F7A4D",
    "input": "#FFFFFF",
}


def current_theme() -> dict[str, str]:
    return DARK


def apply_theme() -> None:
    palette = current_theme()
    st.html(
        f"""
        <style>
        :root {{
            --fi-bg: {palette["bg"]};
            --fi-panel: {palette["panel"]};
            --fi-raised: {palette["raised"]};
            --fi-border: {palette["border"]};
            --fi-text: {palette["text"]};
            --fi-muted: {palette["muted"]};
            --fi-accent: {palette["accent"]};
            --fi-high: {palette["high"]};
            --fi-medium: {palette["medium"]};
            --fi-low: {palette["low"]};
            --fi-input: {palette["input"]};
        }}
        html, body, .stApp, [data-testid="stAppViewContainer"] {{
            background: var(--fi-bg) !important;
            color: var(--fi-text);
            font-feature-settings: "tnum" 1, "ss01" 1;
        }}
        [data-testid="stHeader"] {{
            background: transparent;
        }}
        [data-testid="stSidebar"] {{
            background: var(--fi-panel) !important;
            border-right: 1px solid var(--fi-border);
        }}
        [data-testid="stSidebar"] * {{
            color: var(--fi-text);
        }}
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.4rem;
            max-width: 1280px;
        }}
        .fi-kicker {{
            color: var(--fi-muted);
            font-size: 0.72rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin-bottom: 0.3rem;
            font-weight: 600;
        }}
        .fi-title {{
            font-size: 1.65rem;
            font-weight: 650;
            letter-spacing: -0.02em;
            margin: 0 0 0.35rem 0;
            color: var(--fi-text);
        }}
        .fi-subtitle {{
            color: var(--fi-muted);
            margin-bottom: 1.15rem;
            max-width: 72ch;
            line-height: 1.45;
        }}
        .fi-risk-high {{ color: var(--fi-high); font-weight: 650; }}
        .fi-risk-medium {{ color: var(--fi-medium); font-weight: 650; }}
        .fi-risk-low {{ color: var(--fi-low); font-weight: 650; }}
        .fi-metric {{
            background: var(--fi-panel);
            border: 1px solid var(--fi-border);
            border-radius: 8px;
            padding: 0.85rem 0.95rem 0.9rem;
            min-height: 118px;
            margin-bottom: 0.65rem;
        }}
        .fi-metric-label {{
            color: var(--fi-muted);
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            margin-bottom: 0.35rem;
        }}
        .fi-metric-value {{
            color: var(--fi-text);
            font-size: 1.28rem;
            font-weight: 650;
            letter-spacing: -0.03em;
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
            white-space: nowrap;
        }}
        .fi-metric-help {{
            color: var(--fi-muted);
            font-size: 0.72rem;
            line-height: 1.35;
            margin-top: 0.4rem;
        }}
        div[data-testid="stMetric"] {{
            background: var(--fi-panel);
            border: 1px solid var(--fi-border);
            border-radius: 8px;
            padding: 0.8rem 0.9rem;
        }}
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
            overflow: visible !important;
            text-overflow: unset !important;
            white-space: normal !important;
        }}
        [data-testid="stDataFrame"], [data-testid="stTable"] {{
            border: 1px solid var(--fi-border);
            border-radius: 8px;
            overflow: hidden;
        }}
        .stButton > button, .stDownloadButton > button {{
            border-radius: 6px;
            border: 1px solid var(--fi-border);
            font-weight: 550;
        }}
        .stButton > button:focus, .stDownloadButton > button:focus, input:focus, textarea:focus {{
            outline: 2px solid var(--fi-accent);
            outline-offset: 1px;
        }}
        [data-testid="stExpander"] {{
            border: 1px solid var(--fi-border);
            border-radius: 8px;
            background: var(--fi-panel);
        }}
        div[data-testid="stAlert"] {{
            border-radius: 8px;
        }}
        .fi-story {{
            background: var(--fi-panel);
            border: 1px solid var(--fi-border);
            border-radius: 8px;
            padding: 1rem 1.1rem;
            line-height: 1.55;
            margin-bottom: 1rem;
        }}
        @media (prefers-reduced-motion: reduce) {{
            * {{
                animation: none !important;
                transition: none !important;
            }}
        }}
        @media (max-width: 768px) {{
            .fi-title {{ font-size: 1.35rem; }}
            .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
        }}
        </style>
        """
    )


def page_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(f'<div class="fi-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="fi-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="fi-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def risk_label(category: str) -> str:
    css = {"HIGH": "fi-risk-high", "MEDIUM": "fi-risk-medium", "LOW": "fi-risk-low"}.get(category, "")
    return f'<span class="{css}">{category}</span>'
