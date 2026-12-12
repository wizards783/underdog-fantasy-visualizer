"""portfolio.py - the Portfolio mode: your drafted teams (from an uploaded draft history) in two views."""
from __future__ import annotations

import streamlit as st

import exposure_board as eb

VIEWS = ["Exposure board", "Team lookup", "Draft slot analysis"]


def portfolio(rankings_raw: bytes | None, keyfn) -> None:
    st.title("Portfolio")
    if "pf_view" in st.session_state:  # keep the choice while on other pages
        st.session_state["pf_view"] = st.session_state["pf_view"]
    view = st.radio("View", VIEWS, horizontal=True, key="pf_view", label_visibility="collapsed")
    loaded = eb.load_portfolio(rankings_raw, keyfn)
    if loaded is None:
        return
    adp, hist, skipped = loaded
    if view == "Exposure board":
        eb.exposure_board(adp, hist, skipped)
    elif view == "Team lookup":
        from team_lookup import team_lookup
        team_lookup(adp, hist)
    else:
        from slot_analysis import slot_analysis
        slot_analysis(hist)
