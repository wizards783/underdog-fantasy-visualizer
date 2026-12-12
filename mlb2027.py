"""
UD Projections Explorer  (batters + pitchers)
Run:  streamlit run app.py
Deps: pip install streamlit pandas plotly numpy

Expects, next to this file (or upload them in the sidebar):
  - "MLB UD Projs - Oopsy.csv"   (batters)
  - "Pitcher Projs - OOPSY.csv"   (pitchers)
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

NON_NUMERIC = ["Name", "Team"]
SV_PREFIX = "sv::"  # internal prefix so Savant columns never collide with projection columns


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9%]", "", str(name).lower())


# ================================================================= shared helpers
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


def savant_values(row, metrics) -> dict:
    """Savant percentiles for one player in page order; NaN where missing / not qualified."""
    return {label: pd.to_numeric(row.get(SV_PREFIX + label, np.nan), errors="coerce")
            for _, label in metrics}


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



# ================================================================= batters
H_DEFAULT_CSV = "MLB UD Projs - Oopsy.csv"  # used if no file is uploaded and this file exists

# Edit these to match your scoring. Also adjustable live in the sidebar.
# Anything the weights don't explain shows up as "Other / unexplained" so the
# breakdown always sums to the UD Pts column.
H_DEFAULT_WEIGHTS = {
    "1B": 3.0, "2B": 6.0, "3B": 8.0, "HR": 10.0,
    "R": 2.0, "RBI": 2.0, "BB": 3.0, "IBB": 3.0, "HBP": 3.0, "SB": 4.0,
    "SO": 0.0, "SF": 0.0, "SH": 0.0, "CS": 0.0,
}
H_LABELS = {
    "1B": "Singles", "2B": "Doubles", "3B": "Triples", "HR": "Home runs",
    "R": "Runs", "RBI": "RBI", "BB": "Walks", "HBP": "HBP", "SB": "Steals",
    "IBB": "IBB", "SO": "Strikeouts", "SF": "Sac flies", "SH": "Sac bunts",
    "CS": "Caught stealing",
}

# Baseball Savant batting percentile order (as on a player's Savant page), limited to the
# columns in the CSV. (CSV column name, label shown on chart). The CSV values are already
# percentiles (0-100), so they're plotted as-is. Matching ignores case/spaces/punctuation
# except "%", so "Hard Hit%" and "Hard Hit %" both match.
H_SAVANT_METRICS = [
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
    ("Pull Air Rate", "Pull Air Rate"),  # percentile (0-100) of Savant's pull_air_rate
]


# ----------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def h_load_data(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python")  # auto-detects comma/tab
    df.columns = [c.strip() for c in df.columns]

    # Savant percentile columns -> internal names; "n/a", blanks, "85%" etc. -> number or NaN
    lookup = {_norm(c): c for c in df.columns}
    for csv_col, label in H_SAVANT_METRICS:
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


# ----------------------------------------------------------------- pull air rate (auto-filled from Savant)
def _match_key(name: str) -> str:
    """Accent-, punctuation- and suffix-insensitive key for matching CSV names to Savant names."""
    import unicodedata
    n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    n = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", n)
    return re.sub(r"[^a-z0-9]", "", n)


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def h_pull_air_table(year: int):
    """(table, error). Savant batted-ball leaderboard -> Pull Air percentile by player. Needs mlb_data.py."""
    try:
        import mlb_data as md
        return md.fetch_pull_air(year), None
    except Exception as e:  # network, missing module, unexpected columns
        return None, f"{type(e).__name__}: {e}"


def h_fill_pull_air(data: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Fill 'sv::Pull Air Rate' by name when the CSV has no values for it. Returns a copy."""
    col = SV_PREFIX + "Pull Air Rate"
    if col in data.columns and data[col].notna().any():
        return data
    vals = dict(zip(table["name"].map(_match_key), table[SV_PREFIX + "Pull Air %"]))
    out = data.copy()
    out[col] = out["Name"].map(lambda n: vals.get(_match_key(n), np.nan))
    return out


# ----------------------------------------------------------------- FanGraphs OOPSY JSON files as the projection source
H_SRC_FG, H_SRC_CSV = "FanGraphs OOPSY (JSON)", "My CSV"
H_FG_JSON = "projections_hitters.json"   # saved from the link below; nothing is downloaded by the app
P_FG_JSON = "projections_pitchers.json"
H_FG_LINK = "https://www.fangraphs.com/api/projections?type=oopsy&stats=bat&pos=all&team=0&players=0&lg=all"
P_FG_LINK = "https://www.fangraphs.com/api/projections?type=oopsy&stats=pit&pos=&team=0&players=0&lg=all"


def _fg_json_help(label, link, filename):
    st.sidebar.markdown(f"Get the file: [{label} JSON]({link}). Open it, save the page as `{filename}` "
                        "next to `app.py`, or upload it below.")


@st.cache_data(show_spinner="Reading FanGraphs OOPSY hitters...", ttl=6 * 3600)
def h_fg_csv(top_n: int, rank_by: str, sv_year: int, json_bytes: bytes, src_label: str):
    """(csv bytes, note). Raises on failure so errors are never cached. Savant percentiles are best effort."""
    import fg_data
    tbl = fg_data.hitter_table(fg_data.parse_json_bytes(json_bytes, "hitters"), H_DEFAULT_WEIGHTS, top_n, rank_by)
    note = f"FanGraphs OOPSY hitters ({src_label}): top {len(tbl)} by {tbl.attrs.get('ranked_by')}"
    try:
        import mlb_data
        sv = mlb_data.fetch_savant(sv_year, "batter")
        pairs = [(c, l) for c, l in H_SAVANT_METRICS if l != "Pull Air Rate"]
        tbl = fg_data.add_savant(tbl, sv, pairs, _match_key)
        note += f"; Savant {sv_year} percentiles"
    except Exception as e:
        tbl = tbl.drop(columns=["mlbam"])
        note += f"; Savant percentiles unavailable ({type(e).__name__})"
    return tbl.to_csv(index=False).encode(), note


def _fg_bytes(upload_key, path):
    """Uploaded JSON (kept in session) first, then the file next to app.py."""
    up = st.session_state.get(upload_key)
    if up:
        return up, "uploaded JSON"
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read(), path
    raise FileNotFoundError(f"{path} not found next to app.py and nothing uploaded")


UD_RANK_CSV = "underdog_rankings.csv"  # Underdog rankings export (ADP + position), next to app.py


def _stash_upload(box, label, wkey, skey, types):
    """File uploader whose bytes survive switching pages (widget state does not). Returns bytes or None.
    A 'Remove' button swaps the uploader's key so the old file is really cleared."""
    n = st.session_state.get(skey + "_n", 0)
    up = box.file_uploader(label, type=types, key=f"{wkey}_{n}")
    if up is not None:
        st.session_state[skey], st.session_state[skey + "_name"] = up.getvalue(), up.name
    if st.session_state.get(skey):
        box.caption(f"Using uploaded file: {st.session_state.get(skey + '_name', '')}")
        if box.button("Remove uploaded file", key=f"{wkey}_rm"):
            st.session_state.pop(skey, None)
            st.session_state[skey + "_n"] = n + 1
            st.rerun()
    return st.session_state.get(skey)


@st.cache_data(show_spinner=False)
def ud_rankings(raw: bytes):
    import adp_data
    return adp_data.load_rankings(raw)


def ud_rankings_current():
    """Rankings frame from an uploaded CSV or underdog_rankings.csv; None if neither exists or it is unreadable."""
    raw = st.session_state.get("ud_rank_bytes")
    if raw is None and os.path.exists(UD_RANK_CSV):
        with open(UD_RANK_CSV, "rb") as f:
            raw = f.read()
    if raw is None:
        return None
    try:
        return ud_rankings(raw)
    except Exception as e:
        st.sidebar.warning(f"Underdog rankings file unusable ({type(e).__name__}: {e})")
        return None


def ud_rankings_sidebar():
    with st.sidebar.expander("Underdog ADP file"):
        _stash_upload(st, "Rankings CSV (ADP and position)", "ud_rankfile", "ud_rank_bytes", ["csv"])
    r = ud_rankings_current()
    if r is None:
        st.sidebar.caption(f"No ADP file: add `{UD_RANK_CSV}` next to app.py or upload one above.")
    return r


@st.cache_data(show_spinner=False)
def adp_attach(proj: pd.DataFrame, ranks: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Add ADP (240 when none), Pos and match type; accents, Jr./Sr. and punctuation are ignored in names."""
    import adp_data
    return adp_data.attach_adp(proj, ranks, kind, _match_key)


def h_fg_current(top_n=None):
    """Bytes + note for the FanGraphs hitter source using the sidebar settings (defaults if widgets are not drawn)."""
    from mlb_data import latest_completed_season
    raw, label = _fg_bytes("h_fgjson_bytes", H_FG_JSON)
    return h_fg_csv(int(top_n or st.session_state.get("h_fgn", 250)), st.session_state.get("h_fgrank", "FanGraphs WAR"),
                    latest_completed_season(), raw, label)


def h_breakdown(df: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """Points contributed by each stat, plus an 'Other / unexplained' remainder."""
    out = pd.DataFrame(index=df.index)
    for stat, w in weights.items():
        if stat in df.columns and w != 0:
            out[H_LABELS[stat]] = df[stat].fillna(0) * w
    out["Other / unexplained"] = df["UD Pts"] - out.sum(axis=1)
    return out


def h_stat_counts(df: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """Raw stat totals for each component that has a non-zero weight."""
    out = pd.DataFrame(index=df.index)
    for stat, w in weights.items():
        if stat in df.columns and w != 0:
            out[H_LABELS[stat]] = df[stat].fillna(0)
    return out




def batters():
    # ----------------------------------------------------------------- sidebar
    st.sidebar.title("Projections")
    src = st.sidebar.radio("Projection source", [H_SRC_FG, H_SRC_CSV], key="h_source")
    raw = None
    if src == H_SRC_FG:
        st.session_state.setdefault("h_fgn", 250)
        st.sidebar.number_input("Top N hitters", 50, 600, step=10, key="h_fgn")
        st.sidebar.radio("Rank by", ["FanGraphs WAR", "UD Pts"], horizontal=True, key="h_fgrank")
        _stash_upload(st.sidebar, "Or upload projections_hitters.json", "h_fgjson", "h_fgjson_bytes", ["json"])
        try:
            raw, note = h_fg_current()
            st.sidebar.caption(note)
        except Exception as e:
            st.sidebar.warning(f"Could not use the FanGraphs file ({type(e).__name__}: {e}). Using your CSV instead.")
        _fg_json_help("FanGraphs OOPSY hitters", H_FG_LINK, H_FG_JSON)
        st.sidebar.markdown(f"Pitchers: [FanGraphs OOPSY pitchers JSON]({P_FG_LINK}). Save it as `{P_FG_JSON}` "
                            "next to `app.py`, or upload it on the Pitchers page.")
    if raw is None:
        upload = st.sidebar.file_uploader("Upload projections CSV", type=["csv", "tsv", "txt"], key="h_upload")
        if upload is not None:
            raw = upload.getvalue()
        elif os.path.exists(H_DEFAULT_CSV):
            with open(H_DEFAULT_CSV, "rb") as f:
                raw = f.read()
            st.sidebar.caption(f"Using `{H_DEFAULT_CSV}`")
        else:
            st.info("Upload a projections CSV in the sidebar to get started.")
            st.stop()

    data = h_load_data(raw)
    if not (SV_PREFIX + "Pull Air Rate" in data.columns and data[SV_PREFIX + "Pull Air Rate"].notna().any()):
        try:
            from mlb_data import latest_completed_season
            pa_year = latest_completed_season()
        except Exception:
            pa_year = None
        if pa_year:
            pa_tbl, pa_err = h_pull_air_table(pa_year)
            if pa_tbl is not None:
                data = h_fill_pull_air(data, pa_tbl)
                st.sidebar.caption(f"Pull Air Rate: Savant {pa_year} (percentile, from Savant)")
            else:
                st.sidebar.caption(f"Pull Air Rate unavailable: {pa_err}")
    missing = [c for c in ["Name", "Team", "UD Pts", "UD Pts/PA", "PA"] if c not in data.columns]
    if missing:
        st.error(f"CSV is missing required columns: {missing}")
        st.stop()

    ranks = ud_rankings_sidebar()
    has_adp = ranks is not None
    if has_adp:
        data = adp_attach(data, ranks, "hitters")

    min_pa = st.sidebar.slider(
        "Minimum PA", 0, int(data["PA"].max()), int(min(100, data["PA"].max())), step=10, key="h_minpa"
    )
    all_teams = sorted(data["Team"].unique())
    teams_sel = st.sidebar.multiselect("Teams (empty = all)", all_teams, key="h_teams")
    pos_sel, adp_only = [], False
    if has_adp:
        pos_sel = st.sidebar.multiselect("Position (empty = all)", ["OF", "IF"], key="h_pos")
        adp_only = st.sidebar.checkbox("Only players with an ADP", key="h_adponly")

    with st.sidebar.expander("Scoring weights"):
        weights = {
            stat: st.number_input(H_LABELS[stat], value=w, step=0.5, key=f"h_w_{stat}")
            for stat, w in H_DEFAULT_WEIGHTS.items()
        }

    # `pool` = everyone above the PA floor (used for percentiles / comparisons)
    # `view` = pool further narrowed by team filter (used for leaderboard / team tabs)
    pool = data[data["PA"] >= min_pa].copy()
    pool["UD Pts pctile"] = pct_rank(pool["UD Pts"])
    pool["UD Pts/PA pctile"] = pct_rank(pool["UD Pts/PA"])
    pool["UD Pts rank"] = pool["UD Pts"].rank(ascending=False, method="min").astype(int)
    pool["UD Pts/PA rank"] = pool["UD Pts/PA"].rank(ascending=False, method="min").astype(int)
    view = pool[pool["Team"].isin(teams_sel)] if teams_sel else pool
    if pos_sel:
        view = view[view["Pos"].isin(pos_sel)]
    if adp_only:
        view = view[view["ADP"] < 240]

    st.caption(f"{len(pool)} players with ≥ {min_pa} PA  ·  {len(view)} after filters")

    tab_lb, tab_lookup, tab_cmp, tab_team = st.tabs(
        ["Leaderboard", "Player lookup", "Compare", "Teams"]
    )

    # ----------------------------------------------------------------- leaderboard
    with tab_lb:
        c1, c2, c3 = st.columns([1, 2, 1])
        metric = c1.radio("Metric", ["UD Pts", "UD Pts/PA"], horizontal=True, key="h_metric")
        n = c2.slider("Top N", 5, min(100, max(5, len(view))), min(25, max(5, len(view))), key="h_topn")
        by_adp = has_adp and c3.radio("Order by", ["Projection", "ADP"], horizontal=True, key="h_order") == "ADP"

        if by_adp:  # ADP order (ties, i.e. no ADP, fall back to projection)
            top = view.sort_values(["ADP", metric], ascending=[True, False]).head(n)
        else:
            top = view.sort_values(metric, ascending=False).head(n)
        fig = px.bar(
            top, x=metric, y="Label", color="Team", orientation="h",
            category_orders={"Label": top["Label"].tolist()},
            hover_data={"PA": True, "UD Pts": ":.0f", "UD Pts/PA": ":.3f", "Label": False},
        )
        fig.update_yaxes(title=None)
        fig.update_layout(height=max(350, 22 * len(top) + 120), legend_title_text="Team")
        st.plotly_chart(fig, use_container_width=True)

        cols = ["Name", "Team"] + (["Pos", "ADP"] if has_adp else []) + ["PA", "UD Pts", "UD Pts/PA", "UD Pts rank", "UD Pts/PA rank"]
        st.dataframe(
            top[cols].reset_index(drop=True),
            use_container_width=True, hide_index=True,
            column_config={
                "UD Pts": st.column_config.NumberColumn(format="%.0f"),
                "UD Pts/PA": st.column_config.NumberColumn(format="%.3f"),
                "ADP": st.column_config.NumberColumn(format="%.1f", help="240 = no ADP"),
            },
        )

    # ----------------------------------------------------------------- lookup
    with tab_lookup:
        labels = sorted(pool["Label"])
        if not labels:
            st.warning("No players match the current PA filter.")
        else:
            pick = st.selectbox("Search player (type to filter)", labels, index=None, key="h_pick",
                                placeholder="Start typing a name…")
            if pick:
                p = pool[pool["Label"] == pick].iloc[0]
                m = st.columns(5)
                m[0].metric("UD Pts", f"{p['UD Pts']:.0f}", f"#{p['UD Pts rank']} of {len(pool)}", delta_color="off")
                m[1].metric("UD Pts/PA", f"{p['UD Pts/PA']:.3f}", f"#{p['UD Pts/PA rank']} of {len(pool)}", delta_color="off")
                m[2].metric("PA", f"{p['PA']:.0f}")
                m[3].metric("G", f"{p['G']:.0f}" if "G" in p else "–")
                m[4].metric("Team", p["Team"])
                if has_adp:
                    a1 = st.columns(5)
                    a1[0].metric("ADP", f"{p['ADP']:.1f}" if p["ADP"] < 240 else "none (240)")
                    a1[1].metric("Position", p["Pos"])

                left, right = st.columns(2)

                sel_row = pool[pool["Label"] == pick]
                bd = h_breakdown(sel_row, weights).iloc[0]
                cn = h_stat_counts(sel_row, weights).iloc[0]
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
                big = max(bd.abs().max(), 1)  # leave room for the outside labels on both sides
                lo = bd.min() - 0.35 * big if bd.min() < 0 else 0
                hi = max(0, bd.max()) + 0.3 * big
                fig.update_layout(title="Points breakdown — pts (count)", height=460,
                                  xaxis=dict(range=[lo, hi]), margin=dict(r=40))
                left.plotly_chart(fig, use_container_width=True)
                if abs(bd.get("Other / unexplained", 0)) > 1:
                    left.caption("'Other / unexplained' is non-trivial — your scoring weights "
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
                sv = savant_values(p, H_SAVANT_METRICS)
                if all(pd.isna(v) for v in sv.values()):
                    st.caption("No Savant data for this player (not a qualified hitter).")
                st.plotly_chart(savant_chart(sv, "Batting", row_h=46), use_container_width=True)

                with st.expander("Full projection line"):
                    drop = ["Label"] + [c for c in p.index if str(c).startswith(SV_PREFIX)]
                    full = p.drop(drop).astype(object)
                    for k in full.index:
                        if str(k).endswith("pctile"):
                            full[k] = f"{float(full[k]):.1f}"
                    st.dataframe(full.astype(str).to_frame("Value"), use_container_width=True)

    # ----------------------------------------------------------------- compare
    with tab_cmp:
        picks = st.multiselect("Pick 2–5 players", sorted(pool["Label"]), max_selections=5, key="h_picks")
        if len(picks) < 2:
            st.info("Select at least two players to compare.")
        else:
            sel = pool[pool["Label"].isin(picks)]
            bd = h_breakdown(sel, weights)
            cn = h_stat_counts(sel, weights)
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
                sv = savant_values(row, H_SAVANT_METRICS)
                col.plotly_chart(
                    savant_chart(sv, row["Name"], show_labels=(i == 0), row_h=46, marker=28),
                    use_container_width=True, key=f"h_sv_cmp_{i}")
                if all(pd.isna(v) for v in sv.values()):
                    col.caption("No Savant data (not qualified).")

            show = ["Label"] + (["Pos", "ADP"] if has_adp else []) + ["PA", "UD Pts", "UD Pts/PA", "UD Pts rank", "UD Pts/PA rank"]
            st.dataframe(sel[show].set_index("Label"), use_container_width=True,
                         column_config={"UD Pts": st.column_config.NumberColumn(format="%.0f"),
                                        "UD Pts/PA": st.column_config.NumberColumn(format="%.3f"),
                                        "ADP": st.column_config.NumberColumn(format="%.1f")})

    # ----------------------------------------------------------------- teams
    with tab_team:
        top_k = st.slider("Count top K hitters per team", 1, 15, 9, key="h_topk")
        t = view[view["Team"] != "N/A"].sort_values("UD Pts", ascending=False).copy()  # no bar for team N/A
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

        team_pick = st.selectbox("Team detail", order, index=None, placeholder="Pick a team…", key="h_teampick")
        if team_pick:
            d = view[view["Team"] == team_pick].sort_values("UD Pts", ascending=False)
            st.dataframe(d[["Name", "PA", "UD Pts", "UD Pts/PA", "UD Pts rank"]],
                         hide_index=True, use_container_width=True)


# ================================================================= pitchers
P_DEFAULT_CSV = "Pitcher Projs - OOPSY.csv"  # used if no file is uploaded and this file exists

# Underdog pitcher scoring: 1 pt per out, +3 per K, 5 per QS, 5 per W, -3 per ER.
# "Outs" is derived from IP (baseball notation: 178.1 = 178 1/3). Weights are also adjustable live in the sidebar.
# Anything the weights don't explain shows up as "Other / unexplained" so the
# breakdown always sums to the UD Pts column.
P_DEFAULT_WEIGHTS = {"Outs": 1.0, "SO": 3.0, "QS": 5.0, "W": 5.0, "ER": -3.0}
P_LABELS = {"Outs": "Outs", "SO": "Strikeouts", "QS": "Quality starts", "W": "Wins", "ER": "Earned runs"}

# Baseball Savant pitching percentile order, limited to the columns in the CSV.
# (CSV column name, label shown on chart). Values are already percentiles (0-100) and are
# plotted as-is. Matching ignores case/spaces/punctuation except "%".
P_SAVANT_METRICS = [
    ("xERA", "xERA"),
    ("xWOBA", "xwOBA"),
    ("xBA", "xBA"),
    ("Fastball Velo", "Fastball Velo"),
    ("Avg Exit Velo", "Avg Exit Velocity"),
    ("Chase %", "Chase %"),
    ("Whiff %", "Whiff %"),
    ("K%", "K %"),
    ("BB%", "BB %"),
    ("Hard Hit%", "Hard-Hit %"),
    (["Barrel %", "Barrell %"], "Barrel %"),  # also matches the common "Barrell" misspelling
]

# Projection rate stats used for the percentile chart / radar: (column, higher_is_better).
# Percentiles are oriented so a higher number is always better.
P_RATE_STATS = [("K/9", True), ("BB/9", False), ("K/BB", True), ("HR/9", False),
              ("WHIP", False), ("ERA", False), ("FIP", False)]


# ----------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def p_load_data(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python")  # auto-detects comma/tab
    df.columns = [c.strip() for c in df.columns]

    # Savant percentile columns -> internal names; "n/a", blanks, "85%" etc. -> number or NaN
    lookup = {_norm(c): c for c in df.columns}
    for csv_col, label in P_SAVANT_METRICS:
        names = csv_col if isinstance(csv_col, list) else [csv_col]
        src = next((lookup[_norm(n)] for n in names if _norm(n) in lookup), None)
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
    if "UD Pts/G" not in df.columns and {"UD Pts", "G"} <= set(df.columns):
        df["UD Pts/G"] = df["UD Pts"] / df["G"]
    # IP is in baseball notation (178.1 = 178 1/3 innings), so convert to outs the same way the
    # sheet does: 10*IP - 7*INT(IP)  ==  3*whole innings + extra outs
    df["Outs"] = np.round(10 * df["IP"] - 7 * np.floor(df["IP"] + 1e-9))  # 1 point per out
    df = df.dropna(subset=["UD Pts", "UD Pts/G", "IP"]).reset_index(drop=True)
    df["Label"] = df["Name"] + " (" + df["Team"] + ")"  # unique-ish key for lookups
    return df


@st.cache_data(show_spinner="Reading FanGraphs OOPSY pitchers...", ttl=6 * 3600)
def p_fg_csv(top_n: int, rank_by: str, sv_year: int, json_bytes: bytes, src_label: str):
    """(csv bytes, note) for pitchers. Raises on failure so errors are never cached."""
    import fg_data
    tbl = fg_data.pitcher_table(fg_data.parse_json_bytes(json_bytes, "pitchers"), P_DEFAULT_WEIGHTS, top_n, rank_by)
    note = f"FanGraphs OOPSY pitchers ({src_label}): top {len(tbl)} by {tbl.attrs.get('ranked_by')}"
    if tbl.attrs.get("no_qs"):
        note += "; no QS column in the file, so QS points are not included"
    try:
        import mlb_data
        sv = mlb_data.fetch_savant(sv_year, "pitcher")
        pairs = [((c[0] if isinstance(c, list) else c), l) for c, l in P_SAVANT_METRICS]
        tbl = fg_data.add_savant(tbl, sv, pairs, _match_key)
        note += f"; Savant {sv_year} percentiles"
    except Exception as e:
        tbl = tbl.drop(columns=["mlbam"])
        note += f"; Savant percentiles unavailable ({type(e).__name__})"
    return tbl.to_csv(index=False).encode(), note


def p_fg_current(top_n=None):
    from mlb_data import latest_completed_season
    raw, label = _fg_bytes("p_fgjson_bytes", P_FG_JSON)
    return p_fg_csv(int(top_n or st.session_state.get("p_fgn", 200)), st.session_state.get("p_fgrank", "FanGraphs WAR"),
                    latest_completed_season(), raw, label)


def p_breakdown(df: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """Points contributed by each stat, plus an 'Other / unexplained' remainder."""
    out = pd.DataFrame(index=df.index)
    for stat, w in weights.items():
        if stat in df.columns and w != 0:
            out[P_LABELS[stat]] = df[stat].fillna(0) * w
    out["Other / unexplained"] = df["UD Pts"] - out.sum(axis=1)
    return out


def p_stat_counts(df: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """Raw stat totals for each component that has a non-zero weight."""
    out = pd.DataFrame(index=df.index)
    for stat, w in weights.items():
        if stat in df.columns and w != 0:
            out[P_LABELS[stat]] = df[stat].fillna(0)
    return out


def p_rate_percentiles(pool: pd.DataFrame) -> pd.DataFrame:
    """Percentile (0-100, higher = better) of each projection rate stat across the pool."""
    out = pd.DataFrame(index=pool.index)
    for col, higher_better in P_RATE_STATS:
        if col in pool.columns:
            out[col] = pct_rank(pool[col] if higher_better else -pool[col])
    return out




def pitchers():
    # ----------------------------------------------------------------- sidebar
    st.sidebar.title("Pitcher projections")
    src = st.sidebar.radio("Projection source", [H_SRC_FG, H_SRC_CSV], key="p_source")
    raw = None
    if src == H_SRC_FG:
        st.session_state.setdefault("p_fgn", 200)
        st.sidebar.number_input("Top N pitchers", 50, 600, step=10, key="p_fgn")
        st.sidebar.radio("Rank by", ["FanGraphs WAR", "UD Pts"], horizontal=True, key="p_fgrank")
        _stash_upload(st.sidebar, "Or upload projections_pitchers.json", "p_fgjson", "p_fgjson_bytes", ["json"])
        try:
            raw, note = p_fg_current()
            st.sidebar.caption(note)
        except Exception as e:
            st.sidebar.warning(f"Could not use the FanGraphs file ({type(e).__name__}: {e}). Using your CSV instead.")
        _fg_json_help("FanGraphs OOPSY pitchers", P_FG_LINK, P_FG_JSON)
    if raw is None:
        upload = st.sidebar.file_uploader("Upload projections CSV", type=["csv", "tsv", "txt"], key="p_upload")
        if upload is not None:
            raw = upload.getvalue()
        elif os.path.exists(P_DEFAULT_CSV):
            with open(P_DEFAULT_CSV, "rb") as f:
                raw = f.read()
            st.sidebar.caption(f"Using `{P_DEFAULT_CSV}`")
        else:
            st.info("Upload a pitcher projections CSV in the sidebar to get started.")
            st.stop()

    data = p_load_data(raw)
    missing = [c for c in ["Name", "Team", "UD Pts", "UD Pts/G", "IP"] if c not in data.columns]
    if missing:
        st.error(f"CSV is missing required columns: {missing}")
        st.stop()

    ranks = ud_rankings_sidebar()
    has_adp = ranks is not None
    if has_adp:
        data = adp_attach(data, ranks, "pitchers")

    min_ip = st.sidebar.slider(
        "Minimum IP", 0, int(data["IP"].max()), int(min(30, data["IP"].max())), step=5, key="p_minip"
    )
    all_teams = sorted(data["Team"].unique())
    teams_sel = st.sidebar.multiselect("Teams (empty = all)", all_teams, key="p_teams")
    adp_only = has_adp and st.sidebar.checkbox("Only pitchers with an ADP", key="p_adponly")

    with st.sidebar.expander("Scoring weights"):
        weights = {
            stat: st.number_input(P_LABELS[stat], value=w, step=0.5, key=f"p_w_{stat}")
            for stat, w in P_DEFAULT_WEIGHTS.items()
        }

    # `pool` = everyone above the IP floor (used for percentiles / comparisons)
    # `view` = pool further narrowed by team filter (used for the leaderboard)
    pool = data[data["IP"] >= min_ip].copy()
    pool["UD Pts pctile"] = pct_rank(pool["UD Pts"])
    pool["UD Pts/G pctile"] = pct_rank(pool["UD Pts/G"])
    pool["UD Pts rank"] = pool["UD Pts"].rank(ascending=False, method="min").astype(int)
    pool["UD Pts/G rank"] = pool["UD Pts/G"].rank(ascending=False, method="min").astype(int)
    view = pool[pool["Team"].isin(teams_sel)] if teams_sel else pool
    if adp_only:
        view = view[view["ADP"] < 240]
    rate_pct = p_rate_percentiles(pool)

    st.caption(f"{len(pool)} pitchers with ≥ {min_ip} IP  ·  {len(view)} after filters")

    tab_lb, tab_lookup, tab_cmp = st.tabs(["Leaderboard", "Pitcher lookup", "Compare"])

    # ----------------------------------------------------------------- leaderboard
    with tab_lb:
        c1, c2, c3 = st.columns([1, 2, 1])
        metric = c1.radio("Metric", ["UD Pts", "UD Pts/G"], horizontal=True, key="p_metric")
        n = c2.slider("Top N", 5, min(100, max(5, len(view))), min(25, max(5, len(view))), key="p_topn")
        by_adp = has_adp and c3.radio("Order by", ["Projection", "ADP"], horizontal=True, key="p_order") == "ADP"

        if by_adp:
            top = view.sort_values(["ADP", metric], ascending=[True, False]).head(n)
        else:
            top = view.sort_values(metric, ascending=False).head(n)
        fig = px.bar(
            top, x=metric, y="Label", color="Team", orientation="h",
            category_orders={"Label": top["Label"].tolist()},
            hover_data={"IP": ":.0f", "UD Pts": ":.0f", "UD Pts/G": ":.2f", "Label": False},
        )
        fig.update_yaxes(title=None)
        fig.update_layout(height=max(350, 22 * len(top) + 120), legend_title_text="Team")
        st.plotly_chart(fig, use_container_width=True)

        cols = ["Name", "Team"] + (["ADP"] if has_adp else []) + ["IP", "UD Pts", "UD Pts/G", "UD Pts rank", "UD Pts/G rank"]
        st.dataframe(
            top[cols].reset_index(drop=True),
            use_container_width=True, hide_index=True,
            column_config={
                "ADP": st.column_config.NumberColumn(format="%.1f", help="240 = no ADP"),
                "IP": st.column_config.NumberColumn(format="%.0f"),
                "UD Pts": st.column_config.NumberColumn(format="%.0f"),
                "UD Pts/G": st.column_config.NumberColumn(format="%.2f"),
            },
        )

    # ----------------------------------------------------------------- lookup
    with tab_lookup:
        labels = sorted(pool["Label"])
        if not labels:
            st.warning("No pitchers match the current IP filter.")
        else:
            pick = st.selectbox("Search pitcher (type to filter)", labels, index=None, key="p_pick",
                                placeholder="Start typing a name…")
            if pick:
                p = pool[pool["Label"] == pick].iloc[0]
                m = st.columns(5)
                m[0].metric("UD Pts", f"{p['UD Pts']:.0f}", f"#{p['UD Pts rank']} of {len(pool)}", delta_color="off")
                m[1].metric("UD Pts/G", f"{p['UD Pts/G']:.2f}", f"#{p['UD Pts/G rank']} of {len(pool)}", delta_color="off")
                m[2].metric("IP", f"{p['IP']:.0f}")
                m[3].metric("Starts", f"{p['GS']:.0f}" if "GS" in p and pd.notna(p["GS"]) else "–")
                m[4].metric("Team", p["Team"])

                left, right = st.columns(2)

                sel_row = pool[pool["Label"] == pick]
                bd = p_breakdown(sel_row, weights).iloc[0]
                cn = p_stat_counts(sel_row, weights).iloc[0]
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
                big = max(bd.abs().max(), 1)  # leave room for the outside labels on both sides
                lo = bd.min() - 0.35 * big if bd.min() < 0 else 0
                hi = max(0, bd.max()) + 0.3 * big
                fig.update_layout(title="Points breakdown — pts (count)", height=360,
                                  xaxis=dict(range=[lo, hi]), margin=dict(r=40))
                left.plotly_chart(fig, use_container_width=True)
                if abs(bd.get("Other / unexplained", 0)) > 1:
                    left.caption("'Other / unexplained' is non-trivial — your scoring weights "
                                 "probably don't match the source of the UD Pts column.")

                pcts = {"UD Pts": p["UD Pts pctile"], "UD Pts/G": p["UD Pts/G pctile"]}
                for col in rate_pct.columns:
                    pcts[col] = rate_pct.loc[p.name, col]
                pcts = {k: v for k, v in pcts.items() if pd.notna(v)}
                right.plotly_chart(
                    savant_chart(pcts, f"Percentile vs. {len(pool)} pitchers (≥ {min_ip} IP)",
                                 row_h=46),
                    use_container_width=True)

                # ---- Baseball Savant percentiles (full width)
                st.subheader("Baseball Savant percentile rankings")
                sv = savant_values(p, P_SAVANT_METRICS)
                if all(pd.isna(v) for v in sv.values()):
                    st.caption("No Savant data for this pitcher (not a qualified pitcher).")
                st.plotly_chart(savant_chart(sv, "Pitching", row_h=46), use_container_width=True)

                with st.expander("Full projection line"):
                    drop = ["Label", "G"] + [c for c in p.index if str(c).startswith(SV_PREFIX)]
                    full = p.drop([c for c in drop if c in p.index]).rename({"GS": "Starts"}).astype(object)
                    for k in full.index:
                        if str(k).endswith("pctile"):
                            full[k] = f"{float(full[k]):.1f}"
                    st.dataframe(full.astype(str).to_frame("Value"), use_container_width=True)

    # ----------------------------------------------------------------- compare
    with tab_cmp:
        picks = st.multiselect("Pick 2–5 pitchers", sorted(pool["Label"]), max_selections=5, key="p_picks")
        if len(picks) < 2:
            st.info("Select at least two pitchers to compare.")
        else:
            sel = pool[pool["Label"].isin(picks)]
            bd = p_breakdown(sel, weights)
            cn = p_stat_counts(sel, weights)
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

            # Radar of rate-stat percentiles
            radar = rate_pct.copy()
            radar["UD Pts/G"] = pool["UD Pts/G pctile"]
            cats = list(radar.columns)
            fig_r = go.Figure()
            for idx, row in sel.iterrows():
                vals = radar.loc[idx, cats].tolist()
                fig_r.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=cats + cats[:1],
                                                fill="toself", name=row["Label"], opacity=0.55))
            fig_r.update_layout(polar=dict(radialaxis=dict(range=[0, 100])),
                                title="Rate percentiles (vs. pool)", height=500)
            st.plotly_chart(fig_r, use_container_width=True)

            st.subheader("Baseball Savant percentile rankings")
            sv_cols = st.columns(len(sel))
            for i, (col, (_, row)) in enumerate(zip(sv_cols, sel.iterrows())):
                sv = savant_values(row, P_SAVANT_METRICS)
                col.plotly_chart(
                    savant_chart(sv, row["Name"], show_labels=(i == 0), row_h=46, marker=28),
                    use_container_width=True, key=f"p_sv_cmp_{i}")
                if all(pd.isna(v) for v in sv.values()):
                    col.caption("No Savant data (not qualified).")

            show = ["Label"] + (["ADP"] if has_adp else []) + ["IP", "UD Pts", "UD Pts/G", "UD Pts rank", "UD Pts/G rank"]
            st.dataframe(sel[show].set_index("Label"), use_container_width=True,
                         column_config={"ADP": st.column_config.NumberColumn(format="%.1f"),
                                        "IP": st.column_config.NumberColumn(format="%.0f"),
                                        "UD Pts": st.column_config.NumberColumn(format="%.0f"),
                                        "UD Pts/G": st.column_config.NumberColumn(format="%.2f")})


# ================================================================= main
st.title("UD Projections Explorer")
for _k in ("h_source", "h_fgn", "h_fgrank", "p_source", "p_fgn", "p_fgrank"):  # keep batter source settings while on other pages
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]
st.session_state.setdefault("mode", "Portfolio")  # page shown on first load
mode = st.radio("Player type", ["Batters", "Pitchers", "Draft board", "Portfolio", "Analysis", "Schedule"], horizontal=True,
                key="mode", label_visibility="collapsed")
if mode.endswith("Batters"):
    batters()
elif mode.endswith("Pitchers"):
    pitchers()
elif mode == "Portfolio":
    from portfolio import portfolio  # lazy: needs portfolio.py, exposure_board.py and team_lookup.py next to app.py
    ud_rankings_sidebar()
    rank_bytes = st.session_state.get("ud_rank_bytes")
    if rank_bytes is None and os.path.exists(UD_RANK_CSV):
        with open(UD_RANK_CSV, "rb") as f:
            rank_bytes = f.read()
    portfolio(rank_bytes, _match_key)
elif mode == "Schedule":
    from schedule_tab import schedule  # lazy: needs schedule_tab.py next to app.py
    schedule()
else:
    def get_proj(kind, full=False):
        """Projections for the Draft board / Analysis: FanGraphs JSON (all rows when full=True), else an upload
        still in session, else the default CSV. None if nothing is available."""
        if kind == "Hitters" and st.session_state.get("h_source", H_SRC_FG) == H_SRC_FG:
            try:
                return h_load_data(h_fg_current(2000 if full else None)[0])
            except Exception:
                pass  # fall through to the CSV
        if kind == "Pitchers" and st.session_state.get("p_source", H_SRC_FG) == H_SRC_FG:
            try:
                return p_load_data(p_fg_current(2000 if full else None)[0])
            except Exception:
                pass
        up = st.session_state.get("h_upload" if kind == "Hitters" else "p_upload")
        path = H_DEFAULT_CSV if kind == "Hitters" else P_DEFAULT_CSV
        loader = h_load_data if kind == "Hitters" else p_load_data
        if up is not None:
            return loader(up.getvalue())
        if os.path.exists(path):
            with open(path, "rb") as f:
                return loader(f.read())
        return None

    if mode == "Draft board":
        from draft_board import draft_board  # lazy: needs adp_data.py and draft_board.py next to app.py
        ud_rankings_sidebar()
        draft_board(get_proj, ud_rankings_current, adp_attach, _match_key)
    else:
        from analysis_tab import analysis  # lazy: needs mlb_data.py next to app.py
        analysis(H_DEFAULT_WEIGHTS, P_DEFAULT_WEIGHTS, get_proj, _match_key)