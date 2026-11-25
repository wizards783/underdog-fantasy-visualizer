"""
UD Projections Explorer
Run:  streamlit run app.py
Deps: pip install streamlit pandas plotly numpy
"""
import io
import os
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="UD Projections Explorer", layout="wide")

DEFAULT_CSV = "MLB UD Projs - Oopsy.csv"  # used if no file is uploaded and this file exists

# Edit these to match your scoring. Also adjustable live in the sidebar.
# Anything the weights don't explain shows up as "Other / unexplained" so the
# breakdown always sums to the UD Pts column.
DEFAULT_WEIGHTS = {
    "1B": 3.0, "2B": 6.0, "3B": 8.0, "HR": 10.0,
    "R": 2.0, "RBI": 2.0, "BB": 3.0, "IBB": 3.0, "HBP": 3.0, "SB": 4.0,
    "SO": 0.0, "SF": 0.0, "SH": 0.0, "CS": 0.0,
}
LABELS = {
    "1B": "Singles", "2B": "Doubles", "3B": "Triples", "HR": "Home runs",
    "R": "Runs", "RBI": "RBI", "BB": "Walks", "HBP": "HBP", "SB": "Steals",
    "IBB": "IBB", "SO": "Strikeouts", "SF": "Sac flies", "SH": "Sac bunts",
    "CS": "Caught stealing",
}
NON_NUMERIC = ["Name", "Team"]

# Baseball Savant batting percentile order (as on a player's Savant page), limited to the
# columns in the CSV. (CSV column name, label shown on chart). The CSV values are already
# percentiles (0-100), so they're plotted as-is. Matching ignores case/spaces/punctuation
# except "%", so "Hard Hit%" and "Hard Hit %" both match.
SAVANT_METRICS = [
    ("xWOBA", "xwOBA"),
    ("xBA", "xBA"),
    ("xSLG", "xSLG"),
    ("Avg Exit Velo", "Avg Exit Velocity"),
    ("Barrel %", "Barrel %"),
    ("Hard Hit%", "Hard-Hit %"),
    ("Bat Speed", "Bat Speed"),
    ("Squared Up %", "Squared-Up %"),
    ("Chase %", "Chase %"),
    ("Whiff %", "Whiff %"),
    ("K%", "K %"),
    ("BB%", "BB %"),
]
SV_PREFIX = "sv::"  # internal prefix so Savant columns never collide with projection columns


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9%]", "", str(name).lower())


# ----------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def load_data(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python")  # auto-detects comma/tab
    df.columns = [c.strip() for c in df.columns]

    # Savant percentile columns -> internal names; "n/a", blanks, "85%" etc. -> number or NaN
    lookup = {_norm(c): c for c in df.columns}
    for csv_col, label in SAVANT_METRICS:
        src = lookup.get(_norm(csv_col))
        if src is not None:
            df = df.rename(columns={src: SV_PREFIX + label})
            df[SV_PREFIX + label] = pd.to_numeric(
                df[SV_PREFIX + label].astype(str).str.replace("%", "", regex=False).str.strip(),
                errors="coerce")

    for c in df.columns:
        if c not in NON_NUMERIC and not c.startswith(SV_PREFIX):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Name"]).copy()  # drop blank rows
    df["Name"] = df["Name"].astype(str).str.strip()
    df["Team"] = df["Team"].fillna("N/A").astype(str).str.strip()
    if "UD Pts/PA" not in df.columns and {"UD Pts", "PA"} <= set(df.columns):
        df["UD Pts/PA"] = df["UD Pts"] / df["PA"]
    df = df.dropna(subset=["UD Pts", "UD Pts/PA", "PA"]).reset_index(drop=True)
    df["Label"] = df["Name"] + " (" + df["Team"] + ")"  # unique-ish key for lookups
    return df


def breakdown(df: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """Points contributed by each stat, plus an 'Other / unexplained' remainder."""
    out = pd.DataFrame(index=df.index)
    for stat, w in weights.items():
        if stat in df.columns and w != 0:
            out[LABELS[stat]] = df[stat].fillna(0) * w
    out["Other / unexplained"] = df["UD Pts"] - out.sum(axis=1)
    return out


def stat_counts(df: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """Raw stat totals for each component that has a non-zero weight."""
    out = pd.DataFrame(index=df.index)
    for stat, w in weights.items():
        if stat in df.columns and w != 0:
            out[LABELS[stat]] = df[stat].fillna(0)
    return out


def pct_color(p: float) -> str:
    """Baseball Savant-style blue -> gray -> red scale."""
    stops = [(0, (54, 97, 173)), (50, (150, 155, 170)), (100, (214, 34, 53))]
    p = max(0.0, min(100.0, float(p)))
    for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
        if p <= p1:
            t = (p - p0) / (p1 - p0)
            r, g, b = (round(a + (b_ - a) * t) for a, b_ in zip(c0, c1))
            return f"rgb({r},{g},{b})"
    return "rgb(214,34,53)"


def savant_values(row) -> dict:
    """Savant percentiles for one player in page order; NaN where missing / not qualified."""
    return {label: pd.to_numeric(row.get(SV_PREFIX + label, np.nan), errors="coerce")
            for _, label in SAVANT_METRICS}


def savant_chart(pcts: dict, title: str, show_labels: bool = True, row_h: int = 58,
                 marker: int = 34) -> go.Figure:
    """Percentile sliders: gray track, colored fill, numbered circle. NaN -> 'n/a', no bar."""
    names = list(pcts.keys())
    fig = go.Figure()
    for i, name in enumerate(names):
        raw = pcts[name]
        if raw is None or pd.isna(raw):
            fig.add_trace(go.Scatter(
                x=[50], y=[i], mode="text", text=["n/a"], hoverinfo="skip",
                textfont=dict(color="rgba(128,128,128,0.8)", size=14)))
            continue
        val = float(raw)
        col = pct_color(val)
        fig.add_trace(go.Scatter(x=[0, 100], y=[i, i], mode="lines", hoverinfo="skip",
                                 line=dict(width=9, color="rgba(128,128,128,0.28)")))
        fig.add_trace(go.Scatter(x=[0, val], y=[i, i], mode="lines", hoverinfo="skip",
                                 line=dict(width=9, color=col)))
        fig.add_trace(go.Scatter(
            x=[val], y=[i], mode="markers+text", text=[f"{val:.0f}"],
            textfont=dict(color="white", size=13 if marker >= 30 else 11, family="Arial Black"),
            marker=dict(size=marker, color=col, line=dict(width=2, color="white")),
            hovertemplate=f"{name}: {val:.0f}th percentile<extra></extra>",
        ))
    fig.add_vline(x=50, line_dash="dot", line_color="rgba(128,128,128,0.5)")
    fig.update_traces(cliponaxis=False)
    fig.update_layout(
        title=title, showlegend=False, height=max(300, row_h * len(names) + 90),
        xaxis=dict(range=[-6, 106], visible=False, fixedrange=True),
        yaxis=dict(tickmode="array", tickvals=list(range(len(names))),
                   ticktext=names if show_labels else [""] * len(names),
                   autorange="reversed", showgrid=False, zeroline=False, fixedrange=True,
                   automargin=True),
        margin=dict(l=10, r=10, t=60, b=10),
    )
    return fig


def pct_rank(series: pd.Series) -> pd.Series:
    return series.rank(pct=True) * 100


# ----------------------------------------------------------------- sidebar
st.sidebar.title("Projections")
upload = st.sidebar.file_uploader("Upload projections CSV", type=["csv", "tsv", "txt"])

if upload is not None:
    raw = upload.getvalue()
elif os.path.exists(DEFAULT_CSV):
    with open(DEFAULT_CSV, "rb") as f:
        raw = f.read()
    st.sidebar.caption(f"Using `{DEFAULT_CSV}`")
else:
    st.title("UD Projections Explorer")
    st.info("Upload a projections CSV in the sidebar to get started.")
    st.stop()

data = load_data(raw)
missing = [c for c in ["Name", "Team", "UD Pts", "UD Pts/PA", "PA"] if c not in data.columns]
if missing:
    st.error(f"CSV is missing required columns: {missing}")
    st.stop()

min_pa = st.sidebar.slider(
    "Minimum PA", 0, int(data["PA"].max()), int(min(100, data["PA"].max())), step=10
)
all_teams = sorted(data["Team"].unique())
teams_sel = st.sidebar.multiselect("Teams (empty = all)", all_teams)

with st.sidebar.expander("Scoring weights"):
    weights = {
        stat: st.number_input(LABELS[stat], value=w, step=0.5, key=f"w_{stat}")
        for stat, w in DEFAULT_WEIGHTS.items()
    }

# `pool` = everyone above the PA floor (used for percentiles / comparisons)
# `view` = pool further narrowed by team filter (used for leaderboard / team tabs)
pool = data[data["PA"] >= min_pa].copy()
pool["UD Pts pctile"] = pct_rank(pool["UD Pts"])
pool["UD Pts/PA pctile"] = pct_rank(pool["UD Pts/PA"])
pool["UD Pts rank"] = pool["UD Pts"].rank(ascending=False, method="min").astype(int)
pool["UD Pts/PA rank"] = pool["UD Pts/PA"].rank(ascending=False, method="min").astype(int)
view = pool[pool["Team"].isin(teams_sel)] if teams_sel else pool

st.title("UD Projections Explorer")
st.caption(f"{len(pool)} players with ≥ {min_pa} PA  ·  {len(view)} after team filter")

tab_lb, tab_lookup, tab_cmp, tab_team = st.tabs(
    ["🏆 Leaderboard", "🔍 Player lookup", "⚖️ Compare", "🏟️ Teams"]
)

# ----------------------------------------------------------------- leaderboard
with tab_lb:
    c1, c2 = st.columns([1, 2])
    metric = c1.radio("Metric", ["UD Pts", "UD Pts/PA"], horizontal=True)
    n = c2.slider("Top N", 5, min(100, max(5, len(view))), min(25, max(5, len(view))))

    top = view.sort_values(metric, ascending=False).head(n)
    fig = px.bar(
        top, x=metric, y="Label", color="Team", orientation="h",
        category_orders={"Label": top["Label"].tolist()},
        hover_data={"PA": True, "UD Pts": ":.0f", "UD Pts/PA": ":.3f", "Label": False},
    )
    fig.update_yaxes(title=None)
    fig.update_layout(height=max(350, 22 * len(top) + 120), legend_title_text="Team")
    st.plotly_chart(fig, use_container_width=True)

    cols = ["Name", "Team", "PA", "UD Pts", "UD Pts/PA", "UD Pts rank", "UD Pts/PA rank"]
    st.dataframe(
        top[cols].reset_index(drop=True),
        use_container_width=True, hide_index=True,
        column_config={
            "UD Pts": st.column_config.NumberColumn(format="%.0f"),
            "UD Pts/PA": st.column_config.NumberColumn(format="%.3f"),
        },
    )

# ----------------------------------------------------------------- lookup
with tab_lookup:
    labels = sorted(pool["Label"])
    if not labels:
        st.warning("No players match the current PA filter.")
    else:
        pick = st.selectbox("Search player (type to filter)", labels, index=None,
                            placeholder="Start typing a name…")
        if pick:
            p = pool[pool["Label"] == pick].iloc[0]
            m = st.columns(5)
            m[0].metric("UD Pts", f"{p['UD Pts']:.0f}", f"#{p['UD Pts rank']} of {len(pool)}", delta_color="off")
            m[1].metric("UD Pts/PA", f"{p['UD Pts/PA']:.3f}", f"#{p['UD Pts/PA rank']} of {len(pool)}", delta_color="off")
            m[2].metric("PA", f"{p['PA']:.0f}")
            m[3].metric("G", f"{p['G']:.0f}" if "G" in p else "–")
            m[4].metric("Team", p["Team"])

            left, right = st.columns(2)

            sel_row = pool[pool["Label"] == pick]
            bd = breakdown(sel_row, weights).iloc[0]
            cn = stat_counts(sel_row, weights).iloc[0]
            bd = bd[bd.abs() > 1e-9].sort_values()
            hover = [f"{k}: {cn[k]:.0f}" if k in cn.index else f"{k}: {bd[k]:.0f} pts"
                     for k in bd.index]
            labels_txt = [f"{bd[k]:.0f} ({cn[k]:.0f})" if k in cn.index else f"{bd[k]:.0f}"
                          for k in bd.index]
            fig = go.Figure(go.Bar(
                x=bd.values, y=bd.index, orientation="h",
                marker_color=["#c0392b" if k.startswith("Other") else "#2e86de" for k in bd.index],
                text=labels_txt, textposition="outside", cliponaxis=False,
                hovertext=hover, hoverinfo="text",
            ))
            lo = min(0, bd.min() * 1.3)
            hi = max(0, bd.max() * 1.3)
            fig.update_layout(title="Points breakdown — pts (count)", height=460,
                              xaxis=dict(range=[lo, hi]), margin=dict(r=40))
            left.plotly_chart(fig, use_container_width=True)
            if abs(bd.get("Other / unexplained", 0)) > 1:
                left.caption("⚠️ 'Other / unexplained' is non-trivial — your scoring weights "
                             "probably don't match the source of the UD Pts column.")

            pcts = {"UD Pts": p["UD Pts pctile"], "UD Pts/PA": p["UD Pts/PA pctile"]}
            for stat in ["HR", "R", "RBI", "SB", "BB"]:
                if stat in pool.columns:
                    pcts[f"{stat} / PA"] = pct_rank(pool[stat] / pool["PA"])[p.name]
            if {"H", "AB"} <= set(pool.columns):
                pcts["AVG"] = pct_rank(pool["H"] / pool["AB"])[p.name]
            if "SO" in pool.columns:  # inverted: fewer strikeouts = higher percentile
                pcts["K%"] = pct_rank(-(pool["SO"] / pool["PA"]))[p.name]
            pcts = {k: v for k, v in pcts.items() if pd.notna(v)}
            right.plotly_chart(
                savant_chart(pcts, f"Percentile vs. {len(pool)} players (≥ {min_pa} PA)"),
                use_container_width=True)

            # ---- Baseball Savant percentiles (full width)
            st.subheader("Baseball Savant percentile rankings")
            sv = savant_values(p)
            if all(pd.isna(v) for v in sv.values()):
                st.caption("No Savant data for this player (not a qualified hitter).")
            st.plotly_chart(savant_chart(sv, "Batting", row_h=46), use_container_width=True)

            with st.expander("Full projection line"):
                drop = ["Label"] + [c for c in p.index if str(c).startswith(SV_PREFIX)]
                st.dataframe(p.drop(drop).astype(str).to_frame("Value"), use_container_width=True)

# ----------------------------------------------------------------- compare
with tab_cmp:
    picks = st.multiselect("Pick 2–5 players", sorted(pool["Label"]), max_selections=5)
    if len(picks) < 2:
        st.info("Select at least two players to compare.")
    else:
        sel = pool[pool["Label"].isin(picks)]
        bd = breakdown(sel, weights)
        cn = stat_counts(sel, weights)
        bd["Player"] = sel["Label"]
        cn["Player"] = sel["Label"]
        long = bd.melt(id_vars="Player", var_name="Component", value_name="Pts")
        cl = cn.melt(id_vars="Player", var_name="Component", value_name="Count")
        long = long.merge(cl, on=["Player", "Component"], how="left")
        long = long[long.groupby("Component")["Pts"].transform(lambda s: s.abs().max()) > 1e-9]
        long["Hover"] = long.apply(
            lambda r: f"{r['Count']:.0f}" if pd.notna(r["Count"]) else f"{r['Pts']:.0f} pts", axis=1)

        fig = px.bar(long, x="Component", y="Pts", color="Player", barmode="group",
                     title="Points breakdown", custom_data=["Hover"])
        fig.update_traces(hovertemplate="%{x}: %{customdata[0]}<extra>%{fullData.name}</extra>")
        st.plotly_chart(fig, use_container_width=True)

        # Radar of per-PA rate percentiles
        rate_cols = {}
        for stat in ["HR", "SB", "BB", "R", "RBI", "H", "2B", "3B"]:
            if stat in pool.columns:
                rate_cols[f"{stat}/PA"] = pool[stat] / pool["PA"]
        if "SO" in pool.columns:
            rate_cols["K%"] = 1 - pool["SO"] / pool["PA"]
        rates = pd.DataFrame(rate_cols)
        rate_pct = rates.apply(pct_rank)
        rate_pct["UD Pts/PA"] = pool["UD Pts/PA pctile"]

        fig_r = go.Figure()
        cats = list(rate_pct.columns)
        for idx, row in sel.iterrows():
            vals = rate_pct.loc[idx, cats].tolist()
            fig_r.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=cats + cats[:1],
                                            fill="toself", name=row["Label"], opacity=0.55))
        fig_r.update_layout(polar=dict(radialaxis=dict(range=[0, 100])),
                            title="Per-PA rate percentiles (vs. pool)", height=500)
        st.plotly_chart(fig_r, use_container_width=True)

        st.subheader("Baseball Savant percentile rankings")
        sv_cols = st.columns(len(sel))
        for i, (col, (_, row)) in enumerate(zip(sv_cols, sel.iterrows())):
            sv = savant_values(row)
            col.plotly_chart(
                savant_chart(sv, row["Name"], show_labels=(i == 0), row_h=46, marker=28),
                use_container_width=True, key=f"sv_cmp_{i}")
            if all(pd.isna(v) for v in sv.values()):
                col.caption("No Savant data (not qualified).")

        show = ["Label", "PA", "UD Pts", "UD Pts/PA", "UD Pts rank", "UD Pts/PA rank"]
        st.dataframe(sel[show].set_index("Label"), use_container_width=True,
                     column_config={"UD Pts": st.column_config.NumberColumn(format="%.0f"),
                                    "UD Pts/PA": st.column_config.NumberColumn(format="%.3f")})

# ----------------------------------------------------------------- teams
with tab_team:
    top_k = st.slider("Count top K hitters per team", 1, 15, 9)
    t = view.sort_values("UD Pts", ascending=False).copy()
    t["Depth"] = t.groupby("Team").cumcount() + 1
    t = t[t["Depth"] <= top_k]
    t["Depth rank"] = "Hitter " + t["Depth"].astype(str)

    totals = t.groupby("Team")["UD Pts"].sum().sort_values(ascending=False)
    order = totals.index.tolist()

    fig = px.bar(t, x="Team", y="UD Pts", color="Depth rank", hover_name="Name",
                 category_orders={"Team": order,
                                  "Depth rank": [f"Hitter {i}" for i in range(1, top_k + 1)]},
                 hover_data={"UD Pts": ":.0f", "UD Pts/PA": ":.3f", "Depth rank": False},
                 title=f"Total projected UD Pts — top {top_k} hitters per team")
    fig.update_layout(height=520)
    st.plotly_chart(fig, use_container_width=True)

    summary = t.groupby("Team").apply(
        lambda g: pd.Series({
            "Total UD Pts": g["UD Pts"].sum(),
            "Total PA": g["PA"].sum(),
            "PA-wtd Pts/PA": g["UD Pts"].sum() / g["PA"].sum(),
            "Hitters": len(g),
        }), include_groups=False
    ).sort_values("Total UD Pts", ascending=False)
    st.dataframe(summary, use_container_width=True,
                 column_config={"Total UD Pts": st.column_config.NumberColumn(format="%.0f"),
                                "Total PA": st.column_config.NumberColumn(format="%.0f"),
                                "PA-wtd Pts/PA": st.column_config.NumberColumn(format="%.3f")})

    team_pick = st.selectbox("Team detail", order, index=None, placeholder="Pick a team…")
    if team_pick:
        d = view[view["Team"] == team_pick].sort_values("UD Pts", ascending=False)
        st.dataframe(d[["Name", "PA", "UD Pts", "UD Pts/PA", "UD Pts rank"]],
                     hide_index=True, use_container_width=True)