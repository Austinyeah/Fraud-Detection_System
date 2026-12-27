"""Reusable dashboard widgets."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st


def metric_row(items: list[tuple[str, str, str | None]]) -> None:
    columns = st.columns(len(items))
    for column, (label, value, help_text) in zip(columns, items, strict=False):
        help_html = f'<div class="fi-metric-help">{html.escape(help_text)}</div>' if help_text else ""
        column.markdown(
            (
                '<div class="fi-metric">'
                f'<div class="fi-metric-label">{html.escape(label)}</div>'
                f'<div class="fi-metric-value">{html.escape(value)}</div>'
                f"{help_html}"
                "</div>"
            ),
            unsafe_allow_html=True,
        )


def unavailable(title: str, detail: str) -> None:
    st.container(border=True).markdown(f"**{title}**\n\n{detail}")


def paginated_table(frame: pd.DataFrame, key: str, page_size: int = 25) -> None:
    if frame.empty:
        st.info("No records match the current filters.")
        return
    pages = max(1, (len(frame) - 1) // page_size + 1)
    page = st.number_input("Page", min_value=1, max_value=pages, value=1, key=f"{key}-page")
    start = (int(page) - 1) * page_size
    st.caption(f"Showing {start + 1}-{min(start + page_size, len(frame))} of {len(frame)}")
    st.dataframe(frame.iloc[start : start + page_size], use_container_width=True, hide_index=True)


def money(value: float | None) -> str:
    if value is None:
        return "Unavailable"
    return f"${value:,.0f}"
