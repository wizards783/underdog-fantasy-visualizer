"""draft_board.py - the Draft board mode: ADP board, value analysis and positional views.

Projected points are always OOPSY (your projections file). Underdog's rankings file only supplies ADP and
position. Players with no ADP are treated as ADP 240 (the end of the draft), so a projected player who is
not drafted anywhere shows up in the "undrafted" tables.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import adp_data as ad

CAP = ad.ADP_CAP
POS_COLORS = {"OF": "#2e86de", "IF": "#e67e22", "P": "#27ae60"}


# ----------------------------------------------------------------- pure logic (tested without Streamlit)
def _proj_rows(df, kind, min_vol):
    hitter = kind == "Hitter"
    vol = "PA" if hitter else "IP"
    real = df["ADP"] < CAP
    keep = real | (df[vol] >= min_vol)
    if hitter:
        keep &= df["Pos"].isin(["IF", "OF"])          # position unknown (not in the rankings file): left out
    d = df[keep]
    return pd.DataFrame({
        "Name": d["Name"], "Team": d["Team"], "Pos": d["Pos"], "ADP": d["ADP"], "UD Pts": d["UD Pts"],
        "UD Pts/PA": d["UD Pts/PA"] if hitter else np.nan, "UD Pts/G": np.nan if hitter else d["UD Pts/G"],
        "Vol": d[vol], "Kind": kind, "Match": d["ADP match"],
    })


def build_board(h_att, p_att, ranks, keyfn, min_pa=100, min_ip=30):
    """One row per player: everyone with a real ADP (projection blank if none was found) plus every projected
    player above the PA/IP floor with ADP set to 240. Adds positional rank by ADP (OF1, IF7, P3...)."""
    parts = []
    if h_att is not None:
        parts.append(_proj_rows(h_att, "Hitter", min_pa))
    if p_att is not None:
        parts.append(_proj_rows(p_att, "Pitcher", min_ip))
    hh = h_att if h_att is not None else pd.DataFrame(columns=["Name", "Team"])
    pp = p_att if p_att is not None else pd.DataFrame(columns=["Name", "Team"])
    if ranks is not None and not ranks.empty:
        um = ad.unmatched_with_adp(ranks, hh, pp, keyfn)
        if not um.empty:
            parts.append(pd.DataFrame({
                "Name": um["Name"], "Team": um["TeamFull"].map(ad.team_abbr), "Pos": um["Pos"],
                "ADP": um["ADP"].clip(upper=CAP), "UD Pts": np.nan, "UD Pts/PA": np.nan, "UD Pts/G": np.nan,
                "Vol": np.nan, "Kind": np.where(um["Pos"].eq("P"), "Pitcher", "Hitter"), "Match": "no projection"}))
    if not parts:
        return pd.DataFrame()
    b = pd.concat(parts, ignore_index=True)
    b = b.sort_values(["ADP", "UD Pts"], ascending=[True, False], na_position="last", kind="stable").reset_index(drop=True)
    b["Pos #"] = b.groupby("Pos").cumcount() + 1
    b["Pos rank"] = b["Pos"] + b["Pos #"].astype(str)
    b["Proj pos rank"] = b.groupby("Pos")["UD Pts"].rank(ascending=False, method="min")
    return b


def replacement_levels(board, k=5):
    """Replacement level per position = average projection of the top `k` undrafted (ADP 240+) players there."""
    out = {}
    und = board[(board["ADP"] >= CAP) & board["UD Pts"].notna()]
    drafted = board[(board["ADP"] < CAP) & board["UD Pts"].notna()]
    for pos in ["OF", "IF", "P"]:
        top = und[und["Pos"] == pos]["UD Pts"].nlargest(k)
        if len(top):
            out[pos] = float(top.mean())
        elif (drafted["Pos"] == pos).any():
            out[pos] = float(drafted[drafted["Pos"] == pos]["UD Pts"].min())
    return out


def _fit_curve(x, y):
    """Expected points as a smooth function of ADP: polynomial in log(ADP), quadratic if there is enough data."""
    deg = 2 if len(x) >= 15 else 1
    coef = np.polyfit(np.log(x), y, deg)
    return lambda a: np.polyval(coef, np.log(a))


def value_table(board, k=5):
    """Value measures for drafted players (real ADP) that have a projection. Higher = more undervalued.
      rank_gap  : ADP rank minus projection rank (overall)
      pos_gap   : same, within position
      par       : points over replacement; par_gap = ADP rank minus PAR rank
      resid_pos : projected points minus what a typical player at that ADP and position projects for
      resid_all : same against all positions pooled"""
    d = board[(board["ADP"] < CAP) & board["UD Pts"].notna()].copy()
    if len(d) < 10:
        return d, {}
    repl = replacement_levels(board, k)
    d["PAR"] = d["UD Pts"] - d["Pos"].map(repl)
    d["adp_rank"] = d["ADP"].rank(method="min")
    d["rank_gap"] = d["adp_rank"] - d["UD Pts"].rank(ascending=False, method="min")
    d["par_gap"] = d["adp_rank"] - d["PAR"].rank(ascending=False, method="min")
    d["pos_adp_rank"] = d.groupby("Pos")["ADP"].rank(method="min")
    d["pos_gap"] = d["pos_adp_rank"] - d.groupby("Pos")["UD Pts"].rank(ascending=False, method="min")
    d["resid_all"] = d["UD Pts"] - _fit_curve(d["ADP"].to_numpy(float), d["UD Pts"].to_numpy(float))(d["ADP"])
    d["resid_pos"] = np.nan
    for pos, g in d.groupby("Pos"):
        if len(g) >= 6:
            f = _fit_curve(g["ADP"].to_numpy(float), g["UD Pts"].to_numpy(float))
            d.loc[g.index, "resid_pos"] = g["UD Pts"] - f(g["ADP"])
    d["resid_pos"] = d["resid_pos"].fillna(d["resid_all"])
    return d, repl


MEASURES = {
    "Points over replacement vs ADP (rank gap)": ("par_gap", "places"),
    "Projection vs ADP curve, same position (points)": ("resid_pos", "pts"),
    "Projection vs ADP curve, all positions (points)": ("resid_all", "pts"),
    "Overall projection rank vs ADP rank (places)": ("rank_gap", "places"),
    "Positional projection rank vs ADP rank (places)": ("pos_gap", "places"),
}


# ----------------------------------------------------------------- grid
GRID_ROUNDS = 25
# points over replacement: (upper bound, fill, text, legend label) - red below, gray near, blue above
PAR_BINS = [(-150, "#b3261e", "#ffffff", "below -150"), (-50, "#f2a7a0", "#0b0b0b", "-150 to -50"),
            (50, "#e4e3df", "#0b0b0b", "-50 to +50"), (150, "#9ec5f4", "#0b0b0b", "+50 to +150"),
            (300, "#256abf", "#ffffff", "+150 to +300"), (np.inf, "#0d366b", "#ffffff", "above +300")]


def grid_cells(drafted, n_cols, highlight):
    """Snake board cells in ADP order. `drafted` has a PAR column; players whose index is not in `highlight`
    are dimmed rather than removed, so everyone keeps their draft slot."""
    cells = []
    for i, (idx, p) in enumerate(drafted.head(n_cols * GRID_ROUNDS).iterrows()):
        row, k = divmod(i, n_cols)
        fill, ink = "", ""
        if pd.notna(p["PAR"]):
            fill, ink = next((f, t) for hi, f, t, _ in PAR_BINS if p["PAR"] <= hi)
        if pd.isna(p["UD Pts"]):
            pts, rate = "no projection", ""
        else:
            pitcher = p["Kind"] == "Pitcher"
            r = p["UD Pts/G"] if pitcher else p["UD Pts/PA"]
            pts = f"{p['UD Pts']:.0f} pts"
            rate = "" if pd.isna(r) else f"{r:.2f}/{'G' if pitcher else 'PA'}"
        cells.append({"row": row + 1, "col": (k if row % 2 == 0 else n_cols - 1 - k) + 1,
                      "pick": f"{row + 1}.{k + 1:02d}", "adp": f"{p['ADP']:.1f}", "name": p["Name"],
                      "meta": f"{p['Pos rank']} · {p['Team']}", "pts": pts, "rate": rate,
                      "par": "" if pd.isna(p["PAR"]) else f"{p['PAR']:+.0f}",
                      "fill": fill, "ink": ink, "dim": idx not in highlight})
    return cells


_GRID_CSS = """
.wrap { overflow-x: auto; font-family: var(--st-font, sans-serif); color: var(--st-text-color, #222); }
.grid { display: grid; gap: 2px; }
.cell { border: 1px solid rgba(128,128,128,.3); border-radius: 4px; padding: 3px 5px; font-size: 11px;
        line-height: 1.3; overflow: hidden; }
.cell.dim { opacity: .18; }
.top, .stat { display: flex; justify-content: space-between; flex-wrap: wrap; column-gap: 4px; }
.top { font-size: 10px; opacity: .8; }
.name { font-weight: 600; font-size: 12px; overflow-wrap: anywhere; }
.par { font-weight: 700; }
.legend { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; font-size: 12px; margin-bottom: 8px; }
.sw { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 4px;
      vertical-align: -2px; border: 1px solid rgba(128,128,128,.4); }
"""

_GRID_JS = """
export default function ({ data, parentElement }) {
  const root = parentElement.querySelector(".wrap");
  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const legend = el("div", "legend");
  legend.append(el("span", "", "Points over replacement:"));
  for (const [label, color] of data.legend) {
    const item = el("span");
    const sw = el("span", "sw");
    sw.style.background = color;
    item.append(sw, label);
    legend.append(item);
  }
  const grid = el("div", "grid");
  grid.style.gridTemplateColumns = `repeat(${data.cols}, minmax(94px, 1fr))`;
  grid.style.minWidth = `${data.cols * 96}px`;
  for (const c of data.cells) {
    const cell = el("div", "cell" + (c.dim ? " dim" : ""));
    cell.style.gridRow = c.row;
    cell.style.gridColumn = c.col;
    if (c.fill) { cell.style.background = c.fill; cell.style.color = c.ink; }
    cell.title = [`${c.name} (${c.meta})`, `Pick ${c.pick} · ADP ${c.adp}`, `${c.pts} ${c.rate}`.trim(),
                  c.par ? `${c.par} over replacement` : ""].filter(Boolean).join("\\n");
    const top = el("div", "top");
    top.append(el("span", "", c.pick), el("span", "", "ADP " + c.adp));
    const stat = el("div", "stat");
    stat.append(el("span", "", c.pts), el("span", "", c.rate));
    cell.append(top, el("div", "name", c.name), el("div", "", c.meta), stat);
    if (c.par) cell.append(el("div", "par", "PAR " + c.par));
    grid.append(cell);
  }
  root.replaceChildren(legend, grid);
}
"""

_grid = st.components.v2.component("ud_projection_grid", html='<div class="wrap"></div>', css=_GRID_CSS, js=_GRID_JS)


# ----------------------------------------------------------------- UI
def draft_board(get_proj, get_ranks, attach, keyfn):
    """get_proj(kind, full=True) -> projection frame or None; get_ranks() -> rankings frame or None;
    attach(proj, ranks, kind) -> proj with ADP / Pos / ADP match."""
    st.caption("Projected points are OOPSY. ADP and position come from the Underdog rankings file; players with no "
               "ADP are treated as ADP 240.")
    for key in list(st.session_state.keys()):      # keep settings of widgets that are not drawn in the current view
        if key.startswith("d_"):
            st.session_state[key] = st.session_state[key]
    ranks = get_ranks()
    if ranks is None:
        st.info("Add the Underdog rankings CSV (sidebar, or `underdog_rankings.csv` next to `app.py`) to build the board.")
        return
    h_all, p_all = get_proj("Hitters", full=True), get_proj("Pitchers", full=True)
    if h_all is None and p_all is None:
        st.info("No projections found. Add projections_hitters.json / projections_pitchers.json next to app.py "
                "(or upload them on the Batters / Pitchers pages).")
        return

    for k_, v_ in (("d_minpa", 100), ("d_minip", 30), ("d_teams", 12)):
        st.session_state.setdefault(k_, v_)
    c1, c2, c3, c4 = st.columns(4)
    min_pa = c1.number_input("Min PA (hitters without an ADP)", min_value=0, max_value=700, step=10, key="d_minpa")
    min_ip = c2.number_input("Min IP (pitchers without an ADP)", min_value=0, max_value=250, step=5, key="d_minip")
    pos_sel = c3.multiselect("Position", ["OF", "IF", "P"], key="d_pos", help="Empty = all positions.")
    teams = c4.number_input("Teams in the draft", min_value=2, max_value=20, step=1, key="d_teams", help="Columns on the board; also used for draft rounds.")

    h_att = attach(h_all, ranks, "hitters") if h_all is not None else None
    p_att = attach(p_all, ranks, "pitchers") if p_all is not None else None
    board = build_board(h_att, p_att, ranks, keyfn, min_pa, min_ip)
    if board.empty:
        st.warning("Nothing to show.")
        return
    n_real = int((board["ADP"] < CAP).sum())
    n_noproj = int((board["Match"] == "no projection").sum())
    n_fuzzy = int((board["Match"] == "fuzzy").sum())
    st.caption(f"{n_real} players have an ADP; {len(board) - n_real} more projected players are undrafted (ADP 240). "
               f"{n_noproj} ADP players have no OOPSY projection" + (f"; {n_fuzzy} names matched by close spelling." if n_fuzzy else "."))

    view = st.radio("View", ["Board", "Value", "Positions"], horizontal=True, key="d_view", label_visibility="collapsed")
    k = st.session_state.get("d_k", 5)
    shown = board if not pos_sel else board[board["Pos"].isin(pos_sel)]

    # ------------------------------------------------------------ board
    if view == "Board":
        s1, s2 = st.columns([3, 1])
        q = s1.text_input("Search player or team", key="d_q")
        only_proj = s2.checkbox("Only with a projection", False, key="d_onlyproj")
        k = st.slider("Replacement level = average of the top K undrafted players at the position", 1, 20, 5, key="d_k")
        t = shown[shown["ADP"] < CAP]
        if q.strip():
            ql = q.strip().lower()
            t = t[t["Name"].str.lower().str.contains(ql, regex=False) | t["Team"].str.lower().eq(ql)]
        if only_proj:
            t = t[t["UD Pts"].notna()]
        vt, _ = value_table(board, k)
        t = t.join(vt[["PAR", "par_gap"]]) if not vt.empty else t.assign(PAR=np.nan, par_gap=np.nan)
        cols = {"ADP": "ADP", "Name": "Player", "Team": "Team", "Pos": "Pos", "Pos rank": "Pos rank (ADP)",
                "UD Pts": "UD Pts", "UD Pts/PA": "UD Pts/PA", "UD Pts/G": "UD Pts/G", "Proj pos rank": "Pos rank (proj)",
                "PAR": "Pts over repl.", "par_gap": "Value (places)"}
        drafted = board[board["ADP"] < CAP]
        drafted = drafted.join(vt["PAR"]) if "PAR" in vt.columns else drafted.assign(PAR=np.nan)
        _grid(key="d_grid", data={"cols": int(teams), "cells": grid_cells(drafted, int(teams), set(t.index)),
                                  "legend": [(label, fill) for _, fill, _, label in PAR_BINS]})
        st.caption("Snake order by ADP. Hitters show points per PA, pitchers points per game. Search, position and "
                   "projection filters fade the other players so everyone keeps their slot.")

        table = st.expander(f"Sortable table ({len(t)} players)")
        table.dataframe(t[list(cols)].rename(columns=cols), hide_index=True, use_container_width=True, height=620, column_config={
            "ADP": st.column_config.NumberColumn(format="%.1f"),
            "UD Pts": st.column_config.NumberColumn(format="%.0f"),
            "UD Pts/PA": st.column_config.NumberColumn(format="%.3f"),
            "UD Pts/G": st.column_config.NumberColumn(format="%.2f"),
            "Pos rank (proj)": st.column_config.NumberColumn(format="%.0f"),
            "Pts over repl.": st.column_config.NumberColumn(format="%.0f"),
            "Value (places)": st.column_config.NumberColumn(format="%+.0f",
                help="ADP rank minus rank by points over replacement. Positive = projects better than the draft slot.")})
        table.caption("Pos rank (ADP) counts players at that position in ADP order. Value is positive when the player's "
                   "projected points over replacement rank ahead of where he is being drafted.")

        und = shown[(shown["ADP"] >= CAP) & shown["UD Pts"].notna()]
        st.markdown("**Top 24 projected players per position with ADP 240+ (undrafted)**")
        pos_list = pos_sel or ["OF", "IF", "P"]
        cols_ = st.columns(len(pos_list))
        for col, pos in zip(cols_, pos_list):
            g = und[und["Pos"] == pos].nlargest(24, "UD Pts")
            rate = "UD Pts/G" if pos == "P" else "UD Pts/PA"
            g = g.assign(Rate=g[rate])[["Name", "Team", "UD Pts", "Rate"]].rename(columns={"Rate": rate})
            col.markdown(f"*{pos}*")
            col.dataframe(g, hide_index=True, use_container_width=True, height=560, column_config={
                "UD Pts": st.column_config.NumberColumn(format="%.0f"),
                rate: st.column_config.NumberColumn(format="%.3f" if pos != "P" else "%.2f")})

    # ------------------------------------------------------------ value
    if view == "Value":
        k = st.slider("Replacement level = average of the top K undrafted players at the position", 1, 20, 5, key="d_k")
        vt, repl = value_table(board, k)
        if vt.empty:
            st.warning("Not enough drafted players with projections to analyze.")
            return
        v1, v2 = st.columns([3, 1])
        label = v1.selectbox("Value measure", list(MEASURES), key="d_measure")
        topn = v2.slider("Players per list", 5, 25, 12, key="d_topn")
        col, unit = MEASURES[label]
        fmt = "%+.0f"
        cfg = {"ADP": st.column_config.NumberColumn(format="%.1f"), "UD Pts": st.column_config.NumberColumn(format="%.0f"),
               "Pts over repl.": st.column_config.NumberColumn(format="%.0f"),
               "Value": st.column_config.NumberColumn(format=fmt)}

        def tbl(d):
            return d[["Name", "Team", "Pos", "ADP", "Pos rank", "UD Pts", "PAR", col]].rename(
                columns={"PAR": "Pts over repl.", col: "Value"})
        a, b = st.columns(2)
        a.markdown(f"**Most undervalued** ({unit}, higher = better value)")
        a.dataframe(tbl(vt.nlargest(topn, col)), hide_index=True, use_container_width=True, column_config=cfg)
        b.markdown("**Most overvalued**")
        b.dataframe(tbl(vt.nsmallest(topn, col)), hide_index=True, use_container_width=True, column_config=cfg)
        st.caption("Undervalued = projects for more than the draft slot implies (positive); overvalued = projects for less. "
                   "Points over replacement compares a player with what you could get from the undrafted pool at his position. "
                   "The ADP-curve measures compare with the typical projection at that ADP. A big gap can also mean the "
                   "market knows something OOPSY does not (role, injury, playing time).")

        fig = go.Figure()
        for pos, g in vt.groupby("Pos"):
            fig.add_trace(go.Scatter(
                x=g["ADP"], y=g["UD Pts"], mode="markers", name=pos, marker=dict(size=8, color=POS_COLORS.get(pos)),
                customdata=np.c_[g["Name"], g["Pos rank"], g[col]],
                hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]})<br>ADP %{x:.1f}<br>%{y:.0f} pts"
                              "<br>value %{customdata[2]:+.1f}<extra></extra>"))
            if len(g) >= 6:
                f = _fit_curve(g["ADP"].to_numpy(float), g["UD Pts"].to_numpy(float))
                xs = np.linspace(g["ADP"].min(), g["ADP"].max(), 60)
                fig.add_trace(go.Scatter(x=xs, y=f(xs), mode="lines", name=f"{pos} trend", showlegend=False,
                                         line=dict(color=POS_COLORS.get(pos), dash="dot")))
        lab = pd.concat([vt.nlargest(5, col), vt.nsmallest(5, col)])
        fig.add_trace(go.Scatter(x=lab["ADP"], y=lab["UD Pts"], mode="text", text=lab["Name"], textposition="top center",
                                 hoverinfo="skip", showlegend=False, textfont=dict(size=11)))
        fig.update_layout(height=560, margin=dict(l=10, r=10, t=40, b=10), xaxis_title="ADP", yaxis_title="Projected UD points (OOPSY)",
                          title="Projected points vs ADP (dotted = typical projection at that ADP, by position)")
        st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------------------------ positions
    if view == "Positions":
        k = st.slider("Replacement level = average of the top K undrafted players at the position", 1, 20, 5, key="d_k")
        repl = replacement_levels(board, k)
        proj = board[board["UD Pts"].notna() & board["Pos"].isin(["OF", "IF", "P"])]
        fig = go.Figure()
        for pos in ["OF", "IF", "P"]:
            g = proj[proj["Pos"] == pos].sort_values("UD Pts", ascending=False).head(80).reset_index(drop=True)
            if g.empty:
                continue
            fig.add_trace(go.Scatter(x=np.arange(1, len(g) + 1), y=g["UD Pts"], mode="lines+markers", name=pos,
                                     line=dict(color=POS_COLORS[pos]), marker=dict(size=5),
                                     customdata=np.c_[g["Name"], g["ADP"]],
                                     hovertemplate="<b>%{customdata[0]}</b><br>%{x}th at the position<br>%{y:.0f} pts"
                                                   "<br>ADP %{customdata[1]:.1f}<extra></extra>"))
            if pos in repl:
                fig.add_hline(y=repl[pos], line_dash="dash", line_color=POS_COLORS[pos], opacity=0.6,
                              annotation_text=f"{pos} replacement {repl[pos]:.0f}", annotation_position="right")
        fig.update_layout(height=480, margin=dict(l=10, r=10, t=40, b=10), title="Projected points by positional projection rank",
                          xaxis_title="Rank by projection within position", yaxis_title="Projected UD points (OOPSY)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("A steeper drop means a scarcer position: the gap between the top players and replacement is bigger there.")

        dr = board[board["ADP"] < CAP].copy()
        dr["Round"] = np.ceil(dr["ADP"] / teams).astype(int)
        cnt = dr.groupby(["Round", "Pos"]).size().reset_index(name="Players")
        fr = px.bar(cnt, x="Round", y="Players", color="Pos", color_discrete_map=POS_COLORS, barmode="stack",
                    title=f"Positions drafted by round ({int(teams)}-team draft)")
        fr.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fr, use_container_width=True)

        rows = []
        for pos in ["OF", "IF", "P"]:
            g = board[(board["Pos"] == pos) & (board["ADP"] < CAP) & board["UD Pts"].notna()]
            rows.append({"Position": pos, "Drafted (ADP < 240)": int((board["Pos"].eq(pos) & board["ADP"].lt(CAP)).sum()),
                         "Replacement pts": repl.get(pos, np.nan),
                         "Best projection": float(g["UD Pts"].max()) if len(g) else np.nan,
                         "Avg projection, drafted": float(g["UD Pts"].mean()) if len(g) else np.nan})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, column_config={
            c: st.column_config.NumberColumn(format="%.0f") for c in ["Replacement pts", "Best projection", "Avg projection, drafted"]})