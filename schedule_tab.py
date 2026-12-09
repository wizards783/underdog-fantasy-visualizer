"""schedule_tab.py - the Schedule mode: each team's games in the fantasy playoffs.

Playoffs = 3 rounds x 2 weeks (Mon-Sun), starting on the playoff start date (2027: Aug 2 - Sep 12).
Schedule source: https://statsapi.mlb.com/api/v1/schedule (regular season games only).
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import requests
import streamlit as st

API = "https://statsapi.mlb.com/api/v1"
N_ROUNDS = 3
WEEKS_PER_ROUND = 2
DEFAULT_START = dt.date(2027, 8, 2)
SKIP_STATES = {"Postponed", "Cancelled"}  # a postponed game shows up again on its makeup date


# ----------------------------------------------------------------- pure logic (tested without Streamlit)
def playoff_weeks(start: dt.date):
    """[(round, week_in_round, monday, sunday)] for every playoff week."""
    out = []
    for i in range(N_ROUNDS * WEEKS_PER_ROUND):
        mon = start + dt.timedelta(weeks=i)
        out.append((i // WEEKS_PER_ROUND + 1, i % WEEKS_PER_ROUND + 1, mon, mon + dt.timedelta(days=6)))
    return out


def _span(a: dt.date, b: dt.date) -> str:
    return f"{a:%b} {a.day}-{b.day}" if a.month == b.month else f"{a:%b} {a.day}-{b:%b} {b.day}"


def team_games(sched: dict, abbr: dict) -> pd.DataFrame:
    """Schedule API JSON -> one row per team per game: date, game_no, team, opp, home."""
    rows = []
    for day in sched.get("dates", []):
        for g in day.get("games", []):
            if g.get("status", {}).get("detailedState") in SKIP_STATES:
                continue
            d = dt.date.fromisoformat(g.get("officialDate") or day["date"])
            h, a = g["teams"]["home"]["team"]["id"], g["teams"]["away"]["team"]["id"]
            n = g.get("gameNumber", 1)
            rows.append((d, n, abbr.get(h, str(h)), abbr.get(a, str(a)), True))
            rows.append((d, n, abbr.get(a, str(a)), abbr.get(h, str(h)), False))
    return pd.DataFrame(rows, columns=["date", "game_no", "team", "opp", "home"])


def series_list(games: pd.DataFrame) -> list[str]:
    """One team's games (any order) -> ['@COLx3', 'SEAx4', ...]. A new series starts when the opponent
    or home/away changes."""
    out, key, n = [], None, 0
    for r in games.sort_values(["date", "game_no"]).itertuples():
        k = (r.opp, r.home)
        if k != key and key is not None:
            out.append(f"{'' if key[1] else '@'}{key[0]}x{n}")
            n = 0
        key, n = k, n + 1
    if key is not None:
        out.append(f"{'' if key[1] else '@'}{key[0]}x{n}")
    return out


def playoff_table(games: pd.DataFrame, start: dt.date) -> pd.DataFrame:
    """Per team: R{r} schedule string, R{r} week counts ('7, 6'), R{r} games, W{r}.{w} games, Total."""
    weeks = playoff_weeks(start)
    g = games.copy()
    g["rnd"], g["wk"] = 0, 0
    for r, w, mon, sun in weeks:
        m = (g["date"] >= mon) & (g["date"] <= sun)
        g.loc[m, "rnd"], g.loc[m, "wk"] = r, w
    g = g[g["rnd"] > 0]
    rows = []
    for team in sorted(set(games["team"])):
        tg = g[g["team"] == team]
        row = {"Team": team}
        for r in range(1, N_ROUNDS + 1):
            rg = tg[tg["rnd"] == r]
            counts = [int((rg["wk"] == w).sum()) for w in range(1, WEEKS_PER_ROUND + 1)]
            row[f"R{r} sched"] = ", ".join(series_list(rg))
            row[f"R{r} weeks"] = ", ".join(map(str, counts))
            row[f"R{r}"] = len(rg)
            for w, c in enumerate(counts, 1):
                row[f"W{r}.{w}"] = c
        row["Total"] = len(tg)
        row["Home"] = int(tg["home"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- data
@st.cache_data(show_spinner="Fetching MLB schedule...", ttl=12 * 3600)
def fetch_games(start: dt.date, end: dt.date) -> pd.DataFrame:
    teams = requests.get(f"{API}/teams", params={"sportId": 1, "season": start.year}, timeout=30)
    teams.raise_for_status()
    abbr = {t["id"]: t["abbreviation"] for t in teams.json().get("teams", [])}
    r = requests.get(f"{API}/schedule", params={"sportId": 1, "gameType": "R", "startDate": start.isoformat(),
                                                 "endDate": end.isoformat()}, timeout=60)
    r.raise_for_status()
    return team_games(r.json(), abbr)


# ----------------------------------------------------------------- UI
def schedule():
    st.title("Fantasy playoff schedule")
    c1, c2, c3 = st.columns([1, 1.4, 1.6])
    start = c1.date_input("Playoffs start (a Monday)", DEFAULT_START, key="sched_start")
    if start.weekday() != 0:
        start -= dt.timedelta(days=start.weekday())
        c1.caption(f"Snapped to Monday {start:%b} {start.day}.")
    weeks = playoff_weeks(start)
    end = weeks[-1][3]
    view = c2.radio("View", ["Full schedule", "Games per week"], horizontal=True, key="sched_view")
    rnd_opts = ["All rounds"] + [f"Round {r}" for r in range(1, N_ROUNDS + 1)]
    rnd_pick = c3.radio("Round", rnd_opts, horizontal=True, key="sched_round")

    try:
        games = fetch_games(start, end)
    except Exception as e:  # network / API problems
        st.error(f"Couldn't load the schedule from the MLB Stats API: {e}")
        return
    if games.empty:
        st.warning(f"No regular-season games found between {start} and {end}. The schedule may not be out yet.")
        return
    tbl = playoff_table(games, start)

    labels = {r: f"R{r} ({_span(weeks[(r - 1) * WEEKS_PER_ROUND][2], weeks[r * WEEKS_PER_ROUND - 1][3])})"
              for r in range(1, N_ROUNDS + 1)}
    st.caption(" · ".join(labels.values()) + f" · {_span(start, end)}: {len(games) // 2} games. "
               "Week counts are Mon-Sun; @ = away (no prefix = home), x = games in the series within that round.")

    rounds = range(1, N_ROUNDS + 1) if rnd_pick == "All rounds" else [int(rnd_pick.split()[-1])]
    sort_col = "Total" if rnd_pick == "All rounds" else f"R{rounds[0]}"
    cols, cfg = ["Team"], {"Team": st.column_config.TextColumn("Team", width="small")}
    for r in rounds:
        if view == "Full schedule":
            cols.append(f"R{r} sched")
            cfg[f"R{r} sched"] = st.column_config.TextColumn(labels[r], width="large")
        else:
            cols.append(f"R{r} weeks")
            cfg[f"R{r} weeks"] = st.column_config.TextColumn(f"{labels[r]} by week", width="small")
        cols.append(f"R{r}")
        cfg[f"R{r}"] = st.column_config.NumberColumn(f"R{r} G", format="%d", width="small")
    cols += ["Total", "Home"]
    cfg["Total"] = st.column_config.ProgressColumn("Total G", format="%d", min_value=0,
                                                   max_value=int(tbl["Total"].max()), width="small")
    cfg["Home"] = st.column_config.NumberColumn("Home G", format="%d", width="small",
                                                help="Home games across the whole playoffs")

    show = tbl.sort_values([sort_col, "Total", "Team"], ascending=[False, False, True])[cols]
    st.dataframe(show, hide_index=True, width="stretch", column_config=cfg,
                 height=min(38 + 35 * len(show), 1100))

    with st.expander("Games per week, all weeks"):
        wk_cols = [f"W{r}.{w}" for r, w, _, _ in weeks]
        wcfg = {f"W{r}.{w}": st.column_config.NumberColumn(f"R{r} W{w} ({_span(mon, sun)})", format="%d")
                for r, w, mon, sun in weeks}
        st.dataframe(tbl.sort_values(["Total", "Team"], ascending=[False, True])[["Team"] + wk_cols + ["Total"]],
                     hide_index=True, width="stretch", column_config=wcfg)
