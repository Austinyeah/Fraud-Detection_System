"""Plotly charts bound to scored claim tables."""

from __future__ import annotations

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.theme import current_theme

RISK_COLORS = {"HIGH": "#D4534A", "MEDIUM": "#C4922A", "LOW": "#3D9A74"}


def _layout(fig: go.Figure, title: str) -> go.Figure:
    palette = current_theme()
    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        paper_bgcolor=palette["panel"],
        plot_bgcolor=palette["panel"],
        font_color=palette["text"],
        margin=dict(l=48, r=20, t=56, b=48),
        height=380,
        legend_title_text="",
        hoverlabel=dict(bgcolor=palette["raised"], font_color=palette["text"]),
    )
    fig.update_xaxes(gridcolor=palette["border"], zeroline=False)
    fig.update_yaxes(gridcolor=palette["border"], zeroline=False)
    return fig


def risk_distribution(claims: pd.DataFrame) -> go.Figure:
    counts = (
        claims["risk_category"]
        .value_counts()
        .rename_axis("risk_category")
        .reset_index(name="claims")
    )
    fig = px.bar(
        counts,
        x="risk_category",
        y="claims",
        color="risk_category",
        color_discrete_map=RISK_COLORS,
        category_orders={"risk_category": ["HIGH", "MEDIUM", "LOW"]},
        labels={"risk_category": "Risk category", "claims": "Claims"},
    )
    fig.update_layout(showlegend=False)
    return _layout(fig, "Claims by risk category")


def trend_chart(claims: pd.DataFrame) -> go.Figure | None:
    if "incident_date" not in claims.columns or claims["incident_date"].dropna().empty:
        return None
    daily = (
        claims.dropna(subset=["incident_date"])
        .groupby([claims["incident_date"].dt.date, "risk_category"])
        .size()
        .reset_index(name="claims")
    )
    daily.columns = ["incident_date", "risk_category", "claims"]
    fig = px.line(
        daily,
        x="incident_date",
        y="claims",
        color="risk_category",
        color_discrete_map=RISK_COLORS,
        labels={"incident_date": "Incident date", "claims": "Claims", "risk_category": "Risk"},
    )
    fig.update_xaxes(tickformat="%d %b", nticks=6)
    return _layout(fig, "Claims by incident date")


def state_chart(claims: pd.DataFrame) -> go.Figure | None:
    if "incident_state" not in claims.columns:
        return None
    aggregations = {
        "claims": ("claim_id", "count"),
        "high_risk": ("risk_category", lambda values: int((values == "HIGH").sum())),
    }
    if "total_claim_amount" in claims.columns:
        aggregations["claimed_amount"] = ("total_claim_amount", "sum")
    grouped = claims.groupby("incident_state").agg(**aggregations).reset_index()
    hover = ["claims"] + (["claimed_amount"] if "claimed_amount" in grouped.columns else [])
    fig = px.choropleth(
        grouped,
        locations="incident_state",
        locationmode="USA-states",
        color="high_risk",
        hover_data=hover,
        color_continuous_scale=["#1B2838", "#C4922A", "#D4534A"],
        scope="usa",
        labels={"high_risk": "High-risk claims"},
    )
    fig = _layout(fig, "High-risk claims by incident state")
    palette = current_theme()
    fig.update_geos(bgcolor=palette["panel"], lakecolor=palette["panel"], landcolor=palette["raised"])
    return fig


def amount_chart(claims: pd.DataFrame) -> go.Figure | None:
    if "total_claim_amount" not in claims.columns:
        return None
    fig = px.box(
        claims,
        x="risk_category",
        y="total_claim_amount",
        color="risk_category",
        color_discrete_map=RISK_COLORS,
        category_orders={"risk_category": ["HIGH", "MEDIUM", "LOW"]},
        labels={"risk_category": "Risk category", "total_claim_amount": "Claimed amount"},
    )
    fig.update_layout(showlegend=False)
    return _layout(fig, "Claimed amount by risk")


def indicator_chart(indicators: pd.DataFrame) -> go.Figure | None:
    if indicators.empty:
        return None
    plotted = indicators.head(8).copy()
    plotted["label"] = plotted["indicator"].map(
        lambda text: text if len(text) <= 46 else text[:43] + "..."
    )
    fig = px.bar(
        plotted,
        x="claims",
        y="label",
        orientation="h",
        hover_data={"indicator": True, "label": False, "claims": True},
        labels={"claims": "Claims", "label": "Rule indicator"},
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    fig.update_traces(marker_color="#4C8DFF")
    fig = _layout(fig, "Most frequent rule indicators")
    fig.update_layout(margin=dict(l=220, r=20, t=56, b=40))
    return fig


def component_chart(component_scores: dict[str, float]) -> go.Figure:
    frame = pd.DataFrame(
        {
            "component": list(component_scores.keys()),
            "score": list(component_scores.values()),
        }
    )
    fig = px.bar(
        frame,
        x="score",
        y="component",
        orientation="h",
        labels={"score": "Score", "component": "Detector"},
    )
    fig.update_traces(marker_color="#4C8DFF")
    fig.update_xaxes(range=[0, 1])
    return _layout(fig, "Detector component scores")


def amount_vs_peers_chart(claim_amount: float, peer_amounts: pd.Series) -> go.Figure:
    frame = pd.DataFrame({"group": ["Similar claims"] * len(peer_amounts), "amount": peer_amounts.tolist()})
    fig = px.box(frame, x="group", y="amount", labels={"group": "", "amount": "Claimed amount"})
    fig.add_hline(y=claim_amount, line_color="#D4534A", annotation_text="This claim")
    return _layout(fig, "Claim amount compared with similar claims")


def timeline_chart(bind_date: str, incident_date: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[bind_date, incident_date],
            y=["Policy start", "Incident"],
            mode="markers+text",
            text=["Policy start", "Incident"],
            textposition="top center",
            marker=dict(size=14, color=["#4C8DFF", "#C4922A"]),
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[bind_date, incident_date],
            y=["Policy start", "Incident"],
            mode="lines",
            line=dict(color="#4C8DFF", width=2),
            showlegend=False,
        )
    )
    return _layout(fig, "Policy start and incident dates")


def claim_network_figure(claim_id: str, connected: list[str]) -> go.Figure | None:
    if not connected:
        return None
    others = [str(item).replace("claim:", "") for item in connected[:12]]
    fig = go.Figure()
    for index, other in enumerate(others):
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, index - (len(others) - 1) / 2],
                mode="lines",
                line=dict(color="#4C8DFF", width=1),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0] + [1] * len(others),
            y=[0] + [index - (len(others) - 1) / 2 for index in range(len(others))],
            mode="markers+text",
            text=[claim_id, *others],
            textposition="middle right",
            marker=dict(size=12, color=["#D4534A", *(["#C4922A"] * len(others))]),
            showlegend=False,
        )
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _layout(fig, "Claims that share a recorded detail")


def state_context_chart(book: pd.DataFrame, incident_state: str) -> go.Figure | None:
    if "incident_state" not in book.columns:
        return None
    grouped = (
        book.groupby("incident_state")
        .agg(claims=("claim_id", "count"), high_risk=("risk_category", lambda values: int((values == "HIGH").sum())))
        .reset_index()
    )
    grouped["this_claim"] = grouped["incident_state"].astype(str) == str(incident_state)
    fig = px.bar(
        grouped,
        x="incident_state",
        y="high_risk",
        color="this_claim",
        color_discrete_map={True: "#D4534A", False: "#4C8DFF"},
        labels={"incident_state": "Incident state", "high_risk": "High-risk claims", "this_claim": "This claim's state"},
    )
    return _layout(fig, "High-risk claims by incident state")


def network_figure(edges: pd.DataFrame, limit: int = 28) -> go.Figure | None:
    if edges.empty:
        return None
    subset = edges.head(limit)
    graph = nx.Graph()
    for _, row in subset.iterrows():
        graph.add_edge(str(row["source"]), str(row["target"]), attribute=row["attribute"])
    if graph.number_of_nodes() == 0:
        return None
    positions = nx.spring_layout(graph, seed=42, k=0.7)
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for source, target in graph.edges():
        edge_x.extend([positions[source][0], positions[target][0], None])
        edge_y.extend([positions[source][1], positions[target][1], None])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(color="#4C8DFF", width=1),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    nodes = list(graph.nodes())
    fig.add_trace(
        go.Scatter(
            x=[positions[node][0] for node in nodes],
            y=[positions[node][1] for node in nodes],
            mode="markers",
            marker=dict(size=12, color="#C4922A", line=dict(width=1, color="#0B1016")),
            hovertext=[f"Claim {node}<br>Degree {graph.degree(node)}" for node in nodes],
            hoverinfo="text",
            showlegend=False,
        )
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _layout(fig, "Shared-attribute links among assessed claims")
