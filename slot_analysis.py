"""slot_analysis.py - Portfolio > Draft slot analysis: how often you drafted from each slot vs the even split."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DEFAULT_SLOTS = 12
BAR = "#256abf"


def slot_counts(hist: pd.DataFrame, n_slots: int = DEFAULT_SLOTS) -> pd.Series:
    """Completed teams per draft slot (a team's slot = its first pick), for every slot 1..n."""
    first = hist.groupby("Draft Entry")["Pick Number"].min().astype(int)
    n = max(n_slots, int(first.max())) if len(first) else n_slots
    return first.value_counts().reindex(range(1, n + 1), fill_value=0).sort_index()


def slot_analysis(hist: pd.DataFrame) -> None:
    counts = slot_counts(hist)
    expected = counts.sum() / len(counts)
    fig = go.Figure(go.Bar(x=counts.index, y=counts.values, marker_color=BAR, text=counts.values, textposition="outside",
                           hovertemplate="Slot %{x}<br>%{y} teams<extra></extra>", name="Your teams"))
    fig.add_hline(y=expected, line_dash="dash", line_color="#8a8a8a",
                  annotation_text=f"Expected {expected:.1f} per slot", annotation_position="top left")
    fig.update_layout(height=460, margin=dict(l=10, r=10, t=30, b=10), showlegend=False, bargap=0.25,
                      xaxis=dict(title="Draft slot", dtick=1),
                      yaxis=dict(title="Teams drafted", range=[0, max(counts.max(), expected) * 1.2 + 0.5],
                                 tickformat="d", dtick=1 if counts.max() <= 10 else None))
    st.plotly_chart(fig, width="stretch")
