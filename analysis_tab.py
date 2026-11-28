"""analysis_tab.py - the Analysis mode of the UD Projections Explorer."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import mlb_data as md

KEY = "a_data"


def _dataset(data, kind):
    """Season + weekly tables for 'Hitters' or 'Pitchers', cached in session_state by settings."""
    return data["bat_games" if kind == "Hitters" else "pit_games"]


def _season_table(data, kind, weights, min_vol):
    games = md.score(_dataset(data, kind), weights)
    if kind == "Hitters":
        s = md.hitters_season(games)
        s = s[s["PA"] >= min_vol]
        sv = data["savant_bat"]
    else:
        s = md.pitchers_season(games)
        s = s[s["Outs"] >= min_vol * 3]
        sv = data["savant_pit"]
    s = md.attach_savant(s, sv)
    return games, s.merge(data["players"], on="mlbam", how="left")


def _bar_corr(corr, title):
    d = corr.head(25).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=d["r"], y=d["feature"], orientation="h",
        marker_color=["#d62235" if v > 0 else "#3661ad" for v in d["r"]],
        customdata=d["n"], hovertemplate="%{y}<br>r = %{x:.3f}<br>n = %{customdata}<extra></extra>"))
    fig.update_layout(title=title, height=max(320, 22 * len(d) + 120), margin=dict(l=10, r=10, t=50, b=10),
                      xaxis_title="Correlation", xaxis_range=[-1, 1])
    return fig


def _scatter(df, x, y):
    sub = df[["name", "year", x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    fig = px.scatter(sub, x=x, y=y, hover_data=["name", "year"], opacity=0.6)
    if len(sub) > 2 and sub[x].nunique() > 1:
        m, b = np.polyfit(sub[x], sub[y], 1)
        xs = np.array([sub[x].min(), sub[x].max()])
        fig.add_trace(go.Scatter(x=xs, y=m * xs + b, mode="lines", name="Fit", line=dict(color="#d62235")))
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
    return fig


def analysis(h_weights, p_weights):
    st.caption("Real MLB results scored with your UD weights, plus Baseball Savant percentiles from past seasons. "
               "Data comes from the MLB Stats API and Baseball Savant and is cached on disk after the first load.")

    last = md.latest_completed_season()
    c1, c2, c3 = st.columns([2, 3, 2])
    kind = c1.radio("Player type", ["Hitters", "Pitchers"], horizontal=True, key="a_kind")
    years = c2.multiselect("Seasons", list(range(last, 2014, -1)), default=[last, last - 1, last - 2], key="a_years")
    min_vol = c3.number_input("Min PA (hitters) / IP (pitchers) per season", 0, 700,
                              100 if kind == "Hitters" else 40, 10, key="a_minvol")

    b1, b2, _ = st.columns([1, 1, 4])
    go_btn = b1.button("Load data", type="primary", key="a_load")
    force = b2.checkbox("Re-download", key="a_force", help="Ignore the disk cache")

    if go_btn:
        if not years:
            st.error("Pick at least one season.")
        else:
            bar = st.progress(0.0, text="Starting")
            try:
                st.session_state[KEY] = md.load_all(
                    years, force=force, progress=lambda msg, f: bar.progress(min(max(f, 0.0), 1.0), text=msg))
                bar.empty()
            except md.DataError as e:
                bar.empty()
                st.error(f"Could not load data: {e}")
            except Exception as e:  # network libraries raise many types
                bar.empty()
                st.error(f"Unexpected error while loading: {type(e).__name__}: {e}")

    data = st.session_state.get(KEY)
    if not data:
        st.info("Choose seasons and click Load data. The first load of a season makes a few hundred requests "
                "and can take a few minutes; later loads read from the cache.")
        return
    for w in data["warnings"]:
        st.warning(w)

    weights = h_weights if kind == "Hitters" else p_weights
    games, season = _season_table(data, kind, weights, min_vol)
    if season.empty:
        st.warning("No player-seasons meet the minimum. Lower the threshold or load more seasons.")
        return
    per = "UD/PA" if kind == "Hitters" else "UD/G"

    t1, t2, t3 = st.tabs(["Correlations", "Weekly scoring", "Data"])

    # ------------------------------------------------------------ correlations
    with t1:
        d1, d2, d3 = st.columns(3)
        target = d1.selectbox("Target", [per, "UD"], key="a_target",
                              help=f"{per} is the rate; UD is the season total.")
        method = d2.radio("Method", ["pearson", "spearman"], horizontal=True, key="a_method")
        src = d3.radio("Savant percentiles from", ["Same season", "Prior season"], horizontal=True, key="a_src")
        prefix = md.SV if src == "Same season" else "prev::"
        sv_cols = [c for c in season.columns if c.startswith(prefix)]
        base = [c for c in season.columns if "/" in c or c in ("AVG", "ISO", "ERA", "WHIP", "IP")]
        base = [c for c in base if c != target and not (c.startswith("UD") and c != target)]
        feats = st.multiselect("Features", base + sv_cols, default=sv_cols or base, key="a_feats")
        corr = md.correlations(season, target, feats, method)
        if corr.empty:
            st.info("Nothing to correlate. Savant columns appear only if the Savant download succeeded.")
        else:
            corr["feature"] = corr["feature"].str.replace(md.SV, "", regex=False).str.replace("prev::", "Prior ", regex=False)
            st.plotly_chart(_bar_corr(corr, f"Correlation with {target} ({len(season)} player-seasons)"),
                            use_container_width=True)
            ren = {c: c.replace(md.SV, "").replace("prev::", "Prior ") for c in season.columns}
            pick = st.selectbox("Scatter against", corr["feature"].tolist(), key="a_scatter")
            inv = {v: k for k, v in ren.items()}
            st.plotly_chart(_scatter(season, inv.get(pick, pick), target), use_container_width=True)

        st.subheader("Year-over-year stickiness")
        yo = []
        for col in [per] + [c for c in ["HR/PA", "SB/PA", "BB/PA", "SO/PA", "K/9", "BB/9", "ERA", "Outs/G"] if c in season.columns]:
            r, n = md.year_over_year(season, col)
            if r is not None:
                yo.append({"Stat": col, "Correlation with prior season": round(r, 3), "Pairs": n})
        if yo:
            st.dataframe(pd.DataFrame(yo), hide_index=True, use_container_width=True)
        else:
            st.caption("Load at least two consecutive seasons to see year-over-year correlations.")

    # ------------------------------------------------------------ weekly
    with t2:
        w1, w2, w3 = st.columns(3)
        q = w1.slider("Boom-week percentile", 50, 99, 90, key="a_q") / 100
        min_g = w2.number_input("Min games in a week", 1, 7, 3 if kind == "Hitters" else 1, key="a_ming")
        min_w = w3.number_input("Min weeks for player tables", 1, 60, 15 if kind == "Hitters" else 8, key="a_minw")

        vol_ok = set(zip(season["mlbam"], season["year"]))
        gm = games[[(m, y) in vol_ok for m, y in zip(games["mlbam"], games["year"])]]
        pw = md.weekly_scores(gm, min_g)
        if pw.empty:
            st.warning("No qualifying weeks.")
        else:
            summ, thr = md.weekly_summary(pw, q)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(f"League {int(q*100)}th pct week", f"{thr:.1f}")
            k2.metric("Median week", f"{pw['UD'].median():.1f}")
            k3.metric("Mean week", f"{pw['UD'].mean():.1f}")
            k4.metric("Player-weeks", f"{len(pw):,}")

            h = px.histogram(pw, x="UD", nbins=60)
            h.add_vline(x=thr, line_dash="dash", line_color="#d62235",
                        annotation_text=f"{int(q*100)}th: {thr:.0f}")
            h.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="UD points in a week")
            st.plotly_chart(h, use_container_width=True)

            summ = summ[summ["weeks"] >= min_w].merge(data["players"], on="mlbam", how="left")
            show = summ.sort_values("boom_rate", ascending=False).head(50)
            st.markdown("**Most frequent boom weeks**")
            st.dataframe(show[["name", "pos", "weeks", "mean", "median", "p90", "best", "std", "boom_rate"]].rename(
                columns={"name": "Name", "pos": "Pos", "weeks": "Weeks", "mean": "Mean", "median": "Median",
                         "p90": "P90 week", "best": "Best", "std": "Std dev", "boom_rate": "Boom rate"}),
                hide_index=True, use_container_width=True,
                column_config={**{c: st.column_config.NumberColumn(format="%.1f") for c in
                                  ["Mean", "Median", "P90 week", "Best", "Std dev"]},
                               "Boom rate": st.column_config.ProgressColumn(format="%.2f", min_value=0.0, max_value=1.0)})

            st.markdown("**What predicts boom weeks?**")
            ps = md.player_season_boom(pw, thr)
            ps = ps[ps["weeks"] >= max(min_w // 3, 5)]
            joined = season.merge(ps, on=["mlbam", "year"], how="inner", suffixes=("", "_w"))
            joined["boom_rate"] = joined["boom_rate"] * 100
            tgt = st.selectbox("Outcome", ["boom_rate", "p90_week"], key="a_wtgt",
                               format_func=lambda v: {"boom_rate": "Boom-week rate (%)", "p90_week": "Player's P90 week"}[v])
            cols = [c for c in joined.columns if c.startswith(md.SV)] + \
                   [c for c in joined.columns if "/" in c or c in ("AVG", "ISO", "ERA", "WHIP")]
            wc = md.correlations(joined, tgt, cols, "spearman", min_n=20)
            if wc.empty:
                st.caption("Not enough overlap to correlate.")
            else:
                wc["feature"] = wc["feature"].str.replace(md.SV, "", regex=False)
                st.plotly_chart(_bar_corr(wc, f"Spearman correlation with {tgt} ({len(joined)} player-seasons)"),
                                use_container_width=True)

    # ------------------------------------------------------------ data
    with t3:
        st.markdown(f"**Season table** ({len(season)} player-seasons). Weights used: " +
                    ", ".join(f"{k} {v:g}" for k, v in weights.items() if v))
        disp = season.rename(columns=lambda c: c.replace(md.SV, "Savant ").replace("prev::", "Prior Savant "))
        disp = disp.sort_values("UD", ascending=False)
        st.dataframe(disp, hide_index=True, use_container_width=True)
        st.download_button("Download season table (CSV)", disp.to_csv(index=False).encode(),
                           f"season_{kind.lower()}.csv", "text/csv", key="a_dl")
        st.caption(f"Loaded seasons: {', '.join(map(str, data['years']))}. "
                   "Weeks run Monday to Sunday. Quality starts are derived (GS, 6+ IP, 3 or fewer ER).")