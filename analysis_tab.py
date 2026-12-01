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


def analysis(h_weights, p_weights, get_proj=None, norm=None):
    # Streamlit forgets widget values for widgets that were not drawn in the previous run. Sections are
    # drawn one at a time, so re-store every Analysis widget value to keep settings when switching views.
    for k in list(st.session_state.keys()):
        if k.startswith("a_") and k not in ("a_load", "a_dl"):
            st.session_state[k] = st.session_state[k]
    st.caption("Real MLB results scored with your UD weights, plus Baseball Savant percentiles from past seasons. "
               "Data comes from the MLB Stats API and Baseball Savant and is cached on disk after the first load.")

    last = md.latest_completed_season()
    c1, c2, c3 = st.columns([2, 3, 2])
    kind = c1.radio("Player type", ["Hitters", "Pitchers"], horizontal=True, key="a_kind")
    choices = [y for y in range(last, 2014, -1) if y != 2020]  # 2020 was a 60-game season
    years = c2.multiselect("Seasons", choices, default=choices[:3], key="a_years")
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

    # A radio (stored in session state) instead of st.tabs: tabs jump back to the first one on some reruns.
    view = st.radio("View", ["Correlations", "Weekly scoring", "Expected points model", "Model vs projections", "Data"],
                    horizontal=True, key="a_view", label_visibility="collapsed")

    # ------------------------------------------------------------ correlations
    if view == "Correlations":
        d1, d2, d3 = st.columns(3)
        target = d1.selectbox("Target", [per, "UD"], key="a_target",
                              help=f"{per} is the rate; UD is the season total.")
        method = d2.radio("Method", ["pearson", "spearman"], horizontal=True, key="a_method")
        src = d3.radio("Savant percentiles from", ["Same season", "Prior season"], horizontal=True, key="a_src")
        prefix = md.SV if src == "Same season" else "prev::"
        sv_cols = [c for c in season.columns if c.startswith(prefix)]
        base = [c for c in season.columns if "/" in c or c in ("AVG", "ISO", "ERA", "WHIP", "IP")]
        base = [c for c in base if c != target and not (c.startswith("UD") and c != target)]
        feats = st.multiselect("Features", base + sv_cols, default=sv_cols or base, key=f"a_feats_{src}")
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
    if view == "Weekly scoring":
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

    vol = "PA" if kind == "Hitters" else "G"
    svc = [c for c in season.columns if c.startswith(md.SV)]

    def model_fit_ui():
        """Metric controls + fit (shared by the model view and the projections view). None if not fittable."""
        if not svc:
            st.info("The model needs Savant percentiles, and none were loaded.")
            return None
        cov = season[svc].notna().mean()
        m1, m2, m3 = st.columns([2, 3, 2])
        min_cov = m1.slider("Min share of players with the metric", 0, 100, 30, 5, key="a_cov",
                            help="Savant only publishes most metrics for qualified players, so coverage of "
                                 "xwOBA etc. is well below 100% when low-PA players are included. "
                                 "Only raise this to drop sparse metrics.") / 100
        cands = [c for c in svc if cov[c] >= min_cov]
        # reset the selection only when the available metrics change (new load, other slider position)
        fkey, sig = f"a_mfeats_{kind}", (kind, tuple(cands))
        if st.session_state.get(f"a_msig_{kind}") != sig:
            st.session_state[fkey] = list(cands)
            st.session_state[f"a_msig_{kind}"] = sig
        feats = m2.multiselect("Savant metrics in the model", cands, key=fkey,
                               format_func=lambda c: c.replace(md.SV, ""))
        with st.expander("Metric coverage"):
            st.dataframe(pd.DataFrame({"Metric": [c.replace(md.SV, "") for c in svc],
                                       "Share of player-seasons": [float(cov[c]) * 100 for c in svc]})
                         .sort_values("Share of player-seasons", ascending=False),
                         hide_index=True, use_container_width=True,
                         column_config={"Share of player-seasons": st.column_config.ProgressColumn(
                             format="%.0f%%", min_value=0.0, max_value=100.0)})
        wt = m3.checkbox("Weight by playing time", True, key="a_mw",
                         help="Players with more PA (or games) count more because their results are less noisy.")
        fit = None
        if feats:
            try:
                fit = md.fit_expected_model(season, per, feats, vol if wt else None)
            except md.DataError as e:
                st.warning(str(e))
        return fit

    # ------------------------------------------------------------ expected-points model
    if view == "Expected points model":
        fit = model_fit_ui()
        if fit:
            st.markdown(f"**Model accuracy** ({fit['n']} player-seasons; every prediction is out-of-fold, "
                        "with all seasons of a player held out together)")
            mt = fit["metrics"].copy()
            st.dataframe(mt, hide_index=True, use_container_width=True, column_config={
                "CV RMSE": st.column_config.NumberColumn(format="%.4f"), "CV R2": st.column_config.NumberColumn(format="%.3f")})
            st.caption(f"In-sample R-squared {fit['insample_r2']:.3f} vs cross-validated {mt['CV R2'].iloc[2]:.3f}; "
                       "a big gap would mean overfitting. The shrinkage strength (alpha) was chosen by cross-validation, "
                       "not by hand.")

            c1_, c2_ = st.columns(2)
            co = fit["coef"].rename(index=lambda c: c.replace(md.SV, ""))
            fc = go.Figure(go.Bar(x=co.values, y=co.index, orientation="h",
                                  marker_color=["#d62235" if v > 0 else "#3661ad" for v in co.values]))
            fc.update_layout(title=f"Effect of +1 SD in percentile on {per}", height=max(300, 24 * len(co) + 100),
                             margin=dict(l=10, r=10, t=40, b=10))
            c1_.plotly_chart(fc, use_container_width=True)
            ud = md.underperformers(season, fit, per, vol)
            sc = px.scatter(ud, x="expected", y=per, hover_data=["name", "year"], opacity=0.5)
            lim = [float(min(ud["expected"].min(), ud[per].min())), float(max(ud["expected"].max(), ud[per].max()))]
            sc.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color="#d62235", dash="dash"), name="Perfect"))
            sc.update_layout(title="Actual vs expected (out-of-fold)", height=max(300, 24 * len(co) + 100),
                             margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
            c2_.plotly_chart(sc, use_container_width=True)

            st.subheader("Over- and underperformers")
            side = st.radio("Show", ["Underperformers", "Overperformers"], horizontal=True, key="a_side")
            under = side == "Underperformers"
            sgn = -1 if under else 1
            u1, u2, u3 = st.columns(3)
            yr = u1.selectbox("Season", sorted(ud["year"].unique(), reverse=True), key="a_uy")
            zc = u2.slider(f"{'Under' if under else 'Over'}performed by at least (SD)", 0.5, 3.0, 1.0, 0.25, key="a_uz")
            nmax = u3.number_input("Show up to", 5, 200, 40, 5, key="a_un")
            lst = ud[(ud["year"] == yr) & (sgn * ud["z"] >= zc)].sort_values("z", ascending=under).head(int(nmax))
            st.caption(f"{len(lst)} players scored at least {zc:g} SD {'below' if under else 'above'} what their Savant "
                       "profile predicts. Expected points use only same-season Savant percentiles, so context the model "
                       "cannot see (lineup spot, park, injuries, luck) is part of the gap. "
                       + ("" if under else "Overperformers are the players whose results look hardest to repeat on Savant "
                          "numbers alone, but that is a hypothesis to check, not a finding."))
            st.dataframe(lst[["name", "pos", "year", vol, per, "expected", "resid", "z", "pts_vs_exp"]].rename(columns={
                "name": "Name", "pos": "Pos", "year": "Season", per: f"Actual {per}", "expected": f"Expected {per}",
                "resid": "Difference", "z": "SD", "pts_vs_exp": "UD pts vs expected"}),
                hide_index=True, use_container_width=True, column_config={
                    f"Actual {per}": st.column_config.NumberColumn(format="%.3f"),
                    f"Expected {per}": st.column_config.NumberColumn(format="%.3f"),
                    "Difference": st.column_config.NumberColumn(format="%.3f"),
                    "SD": st.column_config.NumberColumn(format="%.2f"),
                    "UD pts vs expected": st.column_config.NumberColumn(format="%.0f")})

            if lst.empty:
                st.info("No players meet that cutoff.")
            else:
                pick = st.selectbox("Look up projection", lst["name"].tolist(), key=f"a_upick_{side}")
                row = lst[lst["name"] == pick].iloc[0]
                # what the model expects from this player's latest Savant profile
                latest = season[(season["mlbam"] == row["mlbam"]) & (season["year"] == row["year"])]
                exp_now = float(md.predict_expected(fit, latest)[0]) if len(latest) else float("nan")
                proj = get_proj(kind) if get_proj else None
                k1, k2, k3 = st.columns(3)
                k1.metric(f"{int(row['year'])} actual {per}", f"{row[per]:.3f}")
                k2.metric("Model expected", f"{exp_now:.3f}" if exp_now == exp_now else "n/a")
                k3.metric("Shortfall" if under else "Surplus", f"{row['resid']:+.3f}", f"{row['z']:+.1f} SD", delta_color="off")
                if proj is None:
                    st.caption("No projections file found. Upload one on the Batters or Pitchers page, or keep the "
                               "default CSV next to app.py, to see this player's projection here.")
                else:
                    nm = norm or (lambda x: str(x).lower())
                    hit = proj[proj["Name"].map(nm) == nm(pick)]
                    if hit.empty:
                        st.caption(f"No projection row matched '{pick}'.")
                    else:
                        pr = hit.iloc[0]
                        rate = "UD Pts/PA" if kind == "Hitters" else "UD Pts/G"
                        st.markdown(f"**Projection for {pr['Name']} ({pr['Team']})**")
                        cols = [c for c in ["UD Pts", rate, "PA" if kind == "Hitters" else "IP", "G", "GS"] if c in hit.columns]
                        st.dataframe(hit[["Name", "Team"] + cols], hide_index=True, use_container_width=True)
                        if rate in hit.columns and exp_now == exp_now:
                            diff = float(pr[rate]) - exp_now
                            st.caption(f"Projected {rate} is {pr[rate]:.3f}, {abs(diff):.3f} "
                                       f"{'above' if diff > 0 else 'below'} what the model expects from his {int(row['year'])} Savant profile.")
                        if len(hit) > 1:
                            st.caption("Several projection rows share this name; all are shown.")


    # ------------------------------------------------------------ model vs projections
    if view == "Model vs projections":
        rate = "UD Pts/PA" if kind == "Hitters" else "UD Pts/G"
        proj = get_proj(kind) if get_proj else None
        if proj is None or rate not in proj.columns:
            st.info("No projections file found. Upload one on the Batters or Pitchers page, or keep the default CSV "
                    "next to app.py, then come back here.")
        else:
            with st.expander("Model settings (shared with the Expected points model view)"):
                fit = model_fit_ui()
            if fit:
                ud = md.underperformers(season, fit, per, vol)
                nm = norm or (lambda x: str(x).lower())
                p1, p2, p3 = st.columns(3)
                yr = p1.selectbox("Savant season behind the expectation", sorted(ud["year"].unique(), reverse=True), key="a_pyr")
                volc = "PA" if kind == "Hitters" else "IP"
                floor = p2.number_input(f"Min projected {volc}", 0, 800, 150 if kind == "Hitters" else 40, 10, key="a_pfloor") \
                    if volc in proj.columns else 0
                center = p3.checkbox("Center on the average gap", False, key="a_pcenter",
                                     help="Projections and the model can differ by a constant (playing time, era). "
                                          "Centering shows who is high or low relative to everyone else.")
                py = md.latest_completed_season() + 1            # the projections are for the upcoming season
                st.info(f"Comparing **{int(yr)} expected** (the model applied to each player's {int(yr)} Savant profile) "
                        f"with **{py} projected** (your projections file).")
                pj = proj.copy()
                pj["_k"] = pj["Name"].map(nm)
                pj = pj.drop_duplicates("_k")
                cols_keep = ["_k", "Name", "Team", rate] + ([volc] if volc in pj.columns else [])
                cur = ud[ud["year"] == yr].copy()
                cur["_k"] = cur["name"].map(nm)
                m = cur.merge(pj[cols_keep].rename(columns={rate: "proj", "Name": "pname"}), on="_k", how="inner")
                if volc in m.columns:
                    m = m[m[volc] >= floor]
                m = m.dropna(subset=["proj", "expected"])
                if len(m) < 10:
                    st.warning(f"Only {len(m)} players matched between the {int(yr)} model and your {py} projections.")
                else:
                    shift = float((m["proj"] - m["expected"]).mean())
                    m["exp_plot"] = m["expected"] + (shift if center else 0.0)
                    m["gap"] = m["proj"] - m["exp_plot"]
                    r = float(m["proj"].corr(m["expected"]))
                    k1, k2, k3 = st.columns(3)
                    k1.metric("Players matched", f"{len(m)}")
                    k2.metric("Correlation", f"{r:.2f}")
                    k3.metric(f"Average gap ({py} projected minus {int(yr)} expected)", f"{shift:+.3f}")

                    zc_ = m["z"].clip(-2.5, 2.5)
                    fig = go.Figure()
                    lo = float(min(m["exp_plot"].min(), m["proj"].min())); hi = float(max(m["exp_plot"].max(), m["proj"].max()))
                    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", hoverinfo="skip",
                                             line=dict(color="rgba(128,128,128,0.7)", dash="dash"), showlegend=False))
                    fig.add_trace(go.Scatter(
                        x=m["exp_plot"], y=m["proj"], mode="markers",
                        marker=dict(size=9, color=zc_, colorscale="RdBu", cmin=-2.5, cmax=2.5, reversescale=True,
                                    line=dict(width=0.5, color="rgba(0,0,0,0.4)"),
                                    colorbar=dict(title=f"{int(yr)} actual<br>vs {int(yr)} expected (SD)")),
                        customdata=np.c_[m["name"], m[per], m["expected"], m["z"]],
                        hovertemplate="<b>%{customdata[0]}</b>"
                                      f"<br>{int(yr)} expected %{{x:.3f}}<br>{py} projected %{{y:.3f}}"
                                      f"<br>{int(yr)} actual %{{customdata[1]:.3f}}"
                                      f"<br>{int(yr)} actual vs expected %{{customdata[3]:+.1f}} SD<extra></extra>", showlegend=False))
                    lab = pd.concat([m.nlargest(5, "gap"), m.nsmallest(5, "gap")])
                    fig.add_trace(go.Scatter(x=lab["exp_plot"], y=lab["proj"], mode="text", text=lab["name"],
                                             textposition="top center", textfont=dict(size=11), hoverinfo="skip",
                                             showlegend=False))
                    fig.update_layout(height=560, margin=dict(l=10, r=10, t=40, b=10),
                                      title=f"{py} projected {rate} vs {int(yr)} model-expected {rate}",
                                      xaxis_title=f"{int(yr)} expected {rate} (model, from {int(yr)} Savant profile)",
                                      yaxis_title=f"{py} projected {rate}")
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption(f"Above the dashed line the {py} projection is higher than the player's {int(yr)} Savant profile supports; "
                               f"below it the projection is lower. Color shows how the player's actual {int(yr)} result "
                               f"compared with the {int(yr)} model: red = overperformed, blue = underperformed. "
                               "Labels mark the ten largest projection-versus-model gaps.")

                    n_top = st.slider("Players per list", 5, 25, 10, key="a_ptop")
                    c_act, c_exp, c_prj = f"{int(yr)} actual", f"{int(yr)} expected", f"{py} projected"
                    cfg = {c_act: st.column_config.NumberColumn(format="%.3f"),
                           c_exp: st.column_config.NumberColumn(format="%.3f"),
                           c_prj: st.column_config.NumberColumn(format="%.3f"),
                           "Proj - exp": st.column_config.NumberColumn(format="%+.3f"),
                           "SD": st.column_config.NumberColumn(format="%+.2f")}

                    def tbl(d):
                        return d[["name", per, "expected", "z", "proj", "gap"]].rename(columns={
                            "name": "Name", per: c_act, "expected": c_exp, "z": "SD", "proj": c_prj,
                            "gap": "Proj - exp"})
                    t_l, t_r = st.columns(2)
                    t_l.markdown(f"**Biggest {int(yr)} underperformers** (actual vs {int(yr)} expected)")
                    t_l.dataframe(tbl(m.nsmallest(n_top, "z")), hide_index=True, use_container_width=True, column_config=cfg)
                    t_r.markdown(f"**Biggest {int(yr)} overperformers** (actual vs {int(yr)} expected)")
                    t_r.dataframe(tbl(m.nlargest(n_top, "z")), hide_index=True, use_container_width=True, column_config=cfg)
                    g_l, g_r = st.columns(2)
                    g_l.markdown(f"**{py} projection furthest below the {int(yr)} model**")
                    g_l.dataframe(tbl(m.nsmallest(n_top, "gap")), hide_index=True, use_container_width=True, column_config=cfg)
                    g_r.markdown(f"**{py} projection furthest above the {int(yr)} model**")
                    g_r.dataframe(tbl(m.nlargest(n_top, "gap")), hide_index=True, use_container_width=True, column_config=cfg)

    # ------------------------------------------------------------ data
    if view == "Data":
        st.markdown(f"**Season table** ({len(season)} player-seasons). Weights used: " +
                    ", ".join(f"{k} {v:g}" for k, v in weights.items() if v))
        disp = season.rename(columns=lambda c: c.replace(md.SV, "Savant ").replace("prev::", "Prior Savant "))
        disp = disp.sort_values("UD", ascending=False)
        st.dataframe(disp, hide_index=True, use_container_width=True)
        st.download_button("Download season table (CSV)", disp.to_csv(index=False).encode(),
                           f"season_{kind.lower()}.csv", "text/csv", key="a_dl")
        st.caption(f"Loaded seasons: {', '.join(map(str, data['years']))}. "
                   "Weeks run Monday to Sunday. Quality starts are derived (GS, 6+ IP, 3 or fewer ER).")