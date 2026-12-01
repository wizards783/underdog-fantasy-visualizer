"""
mlb_data.py - fetch + cache Savant percentile ranks and MLB game logs, and compute UD points.

Endpoints (the same ones pybaseball and MLB-StatsAPI wrap; plain `requests` is used so there are
no extra dependencies beyond Streamlit's own):
  Savant percentile ranks : https://baseballsavant.mlb.com/leaderboard/percentile-rankings?type=batter|pitcher&year=YYYY&csv=true
  Rosters                 : https://statsapi.mlb.com/api/v1/sports/1/players?season=YYYY
  Game logs               : https://statsapi.mlb.com/api/v1/people?personIds=..&hydrate=stats(group=[hitting],type=[gameLog],season=YYYY)

Everything is cached on disk (folder `data_cache`, override with env MLB_CACHE_DIR). A season fetched
after Nov 1 of that year is treated as final and never re-downloaded; the in-progress season expires
after 12 hours.
"""
from __future__ import annotations

import datetime as dt
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

CACHE_DIR = os.environ.get("MLB_CACHE_DIR", "data_cache")
STATS_ROOT = "https://statsapi.mlb.com/api/v1"
SAVANT_URL = ("https://baseballsavant.mlb.com/leaderboard/percentile-rankings"
              "?type={kind}&year={year}&position=&team=&csv=true")
CURRENT_TTL = 12 * 3600

_session = requests.Session()
_session.headers.update({"User-Agent": "ud-projections-app/1.0 (personal analysis)"})
_sleep = time.sleep  # patched in tests


class DataError(RuntimeError):
    """A data source could not be reached or returned something unexpected."""


# ----------------------------------------------------------------- http + cache
def _get(url, params=None, tries=4, timeout=40):
    last = "no attempt made"
    for i in range(tries):
        try:
            r = _session.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
            if r.status_code not in (429, 500, 502, 503, 504):
                break
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
        _sleep(1.5 * (2 ** i))
    raise DataError(f"{last} for {url}")


def _path(name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, name)


def _fresh(path, year):
    """Final if the file was written after the season ended (Nov 1); otherwise 12h TTL."""
    if not os.path.exists(path):
        return False
    mtime = os.path.getmtime(path)
    if mtime >= dt.datetime(year, 11, 1).timestamp():
        return True
    return time.time() - mtime < CURRENT_TTL


def latest_completed_season(today=None):
    today = today or dt.date.today()
    return today.year if today.month >= 11 else today.year - 1


# ----------------------------------------------------------------- savant
SAVANT_LABELS = {
    "xwoba": "xwOBA", "xba": "xBA", "xslg": "xSLG", "xiso": "xISO", "xobp": "xOBP", "xera": "xERA",
    "exit_velocity": "Avg Exit Velocity", "max_ev": "Max EV", "brl_percent": "Barrel %", "brl": "Barrels",
    "hard_hit_percent": "Hard-Hit %", "bat_speed": "Bat Speed", "squared_up_rate": "Squared-Up %",
    "swing_length": "Swing Length", "chase_percent": "Chase %", "whiff_percent": "Whiff %",
    "k_percent": "K %", "bb_percent": "BB %", "fb_velocity": "Fastball Velo", "fb_spin": "Fastball Spin",
    "curve_spin": "Curve Spin", "sprint_speed": "Sprint Speed", "arm_strength": "Arm Strength",
    "oaa": "OAA", "groundballs_percent": "GB %", "extension": "Extension",
}
SV = "sv::"


def _flip_name(n):
    """'Witt Jr., Bobby' -> 'Bobby Witt Jr.'"""
    n = str(n)
    if "," in n:
        last, first = n.split(",", 1)
        return f"{first.strip()} {last.strip()}"
    return n.strip()


def clean_savant(df, year):
    """Savant percentile CSV -> mlbam, year, name and 'sv::<Label>' columns (0-100)."""
    if "player_id" not in df.columns:
        raise DataError("Unexpected Savant response: no player_id column")
    out = pd.DataFrame({
        "mlbam": pd.to_numeric(df["player_id"], errors="coerce"),
        "year": year,
        "name": df["player_name"].map(_flip_name) if "player_name" in df.columns else "",
    })
    for col in df.columns:
        if col in ("player_id", "player_name", "year"):
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.notna().sum() == 0:
            continue
        out[SV + SAVANT_LABELS.get(col, col.replace("_", " ").title())] = vals
    out = out.dropna(subset=["mlbam"])
    out["mlbam"] = out["mlbam"].astype(int)
    return out[out["mlbam"] != 999999].reset_index(drop=True)


def fetch_savant(year, kind, force=False):
    p = _path(f"savant_{kind}_{year}.csv")
    if not force and _fresh(p, year):
        raw = pd.read_csv(p)
    else:
        r = _get(SAVANT_URL.format(kind=kind, year=year))
        raw = pd.read_csv(io.StringIO(r.content.decode("utf-8-sig")))
        if "player_id" not in raw.columns:
            raise DataError(f"Unexpected Savant response for {kind} {year}")
        if "player_name" in raw.columns:
            raw = raw[raw["player_name"].notna()]
        raw.to_csv(p, index=False)
    return clean_savant(raw, year)


# ----------------------------------------------------------------- pull air % (Savant batted-ball profile)
BATTED_URL = "https://baseballsavant.mlb.com/leaderboard/batted-ball?type={kind}&year={year}&min=1&csv=true"
PULL_AIR_LABEL = "Pull Air %"


def parse_pull_air(df, year, min_bbe=50):
    """Batted-ball leaderboard -> mlbam, year, name, 'sv::Pull Air %' (percentile rank 0-100 within the year).
    Real header: id, name, year, bbe, gb_rate, air_rate, ..., pull_air_rate (exact match preferred; any
    column mentioning both 'pull' and 'air' is the fallback)."""
    cols = {c.lower().strip(): c for c in df.columns}
    id_col = next((cols[k] for k in ("id", "player_id", "batter", "mlbam", "playerid") if k in cols), None)
    if id_col is None:
        raise DataError(f"Batted-ball CSV has no player id column (columns: {list(df.columns)[:20]})")
    pa_col = cols.get("pull_air_rate") or next((c for k, c in cols.items() if "pull" in k and "air" in k), None)
    if pa_col is None:
        raise DataError(f"Batted-ball CSV has no pull-air column (columns: {list(df.columns)[:30]})")
    name_col = next((cols[k] for k in ("name", "player_name", "last_name, first_name") if k in cols), None)
    out = pd.DataFrame({"mlbam": pd.to_numeric(df[id_col], errors="coerce"),
                        "year": year, "raw": pd.to_numeric(df[pa_col].astype(str).str.rstrip("%"), errors="coerce")})
    out["name"] = df[name_col].map(_flip_name) if name_col else ""
    bbe_col = next((cols[k] for k in ("bbe", "bip", "batted_ball_events") if k in cols), None)
    if bbe_col is not None:
        out["bbe"] = pd.to_numeric(df[bbe_col], errors="coerce")
        out.loc[out["bbe"] < min_bbe, "raw"] = np.nan          # too few balls in play to rank fairly
    out = out.dropna(subset=["mlbam"])
    out["mlbam"] = out["mlbam"].astype(int)
    out[SV + PULL_AIR_LABEL] = out["raw"].rank(pct=True) * 100  # higher = more pulled air balls
    return out[["mlbam", "year", "name", SV + PULL_AIR_LABEL]].dropna(subset=[SV + PULL_AIR_LABEL]).reset_index(drop=True)


def fetch_pull_air(year, kind="batter", force=False):
    p = _path(f"battedball_{kind}_{year}.csv")
    if not force and _fresh(p, year):
        raw = pd.read_csv(p)
    else:
        r = _get(BATTED_URL.format(kind=kind, year=year))
        raw = pd.read_csv(io.StringIO(r.content.decode("utf-8-sig")))
        parse_pull_air(raw, year)       # validate columns before caching
        raw.to_csv(p, index=False)
    return parse_pull_air(raw, year)


def merge_savant(a, b):
    """Combine two per-year Savant frames on (mlbam, year); players in either frame are kept."""
    if a is None or a.empty:
        return b
    if b is None or b.empty:
        return a
    m = a.merge(b.drop(columns=["name"]), on=["mlbam", "year"], how="outer")
    nm = b.set_index(["mlbam", "year"])["name"]
    miss = m["name"].isna() | (m["name"] == "")
    m.loc[miss, "name"] = [nm.get((i, y), "") for i, y in zip(m.loc[miss, "mlbam"], m.loc[miss, "year"])]
    return m


# ----------------------------------------------------------------- roster
def fetch_roster(year, force=False):
    p = _path(f"roster_{year}.csv")
    if not force and _fresh(p, year):
        return pd.read_csv(p)
    people = _get(f"{STATS_ROOT}/sports/1/players", {"season": year}).json().get("people", [])
    if not people:
        raise DataError(f"Roster for {year} came back empty")
    rows = []
    for pe in people:
        pos = pe.get("primaryPosition") or {}
        rows.append({"mlbam": pe.get("id"), "name": pe.get("fullName", ""),
                     "pos": pos.get("abbreviation", ""), "pos_type": pos.get("type", "")})
    df = pd.DataFrame(rows).dropna(subset=["mlbam"])
    df["mlbam"] = df["mlbam"].astype(int)
    df.to_csv(p, index=False)
    return df


# ----------------------------------------------------------------- game logs
def _i(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def ip_to_outs(ip):
    """Baseball notation: '6.1' = 6 1/3 innings = 19 outs."""
    try:
        whole, _, frac = str(ip).partition(".")
        return int(whole or 0) * 3 + int(frac or 0)
    except ValueError:
        return 0


def parse_people(people, group):
    """Flatten StatsAPI people[].stats[].splits[] into one row per game."""
    out = []
    for person in people:
        pid = person.get("id")
        for blk in person.get("stats") or []:
            for sp in blk.get("splits") or []:
                gt = sp.get("gameType") or (sp.get("game") or {}).get("gameType")
                if gt and gt != "R":  # regular season only, when the API says which it is
                    continue
                date = sp.get("date")
                if not date:
                    continue
                s = sp.get("stat") or {}
                row = {"mlbam": pid, "date": date, "game_pk": (sp.get("game") or {}).get("gamePk")}
                if group == "hitting":
                    h, d2, d3, hr = _i(s.get("hits")), _i(s.get("doubles")), _i(s.get("triples")), _i(s.get("homeRuns"))
                    bb_all, ibb = _i(s.get("baseOnBalls")), _i(s.get("intentionalWalks"))
                    row.update({
                        "PA": _i(s.get("plateAppearances")), "AB": _i(s.get("atBats")), "H": h,
                        "1B": max(h - d2 - d3 - hr, 0), "2B": d2, "3B": d3, "HR": hr,
                        "R": _i(s.get("runs")), "RBI": _i(s.get("rbi")),
                        # API walks include intentional ones; score BB and IBB as separate categories
                        "BB": max(bb_all - ibb, 0), "IBB": ibb,
                        "HBP": _i(s.get("hitByPitch")), "SB": _i(s.get("stolenBases")),
                        "CS": _i(s.get("caughtStealing")), "SO": _i(s.get("strikeOuts")),
                        "SF": _i(s.get("sacFlies")), "SH": _i(s.get("sacBunts")),
                    })
                else:
                    outs, gs, er = ip_to_outs(s.get("inningsPitched")), _i(s.get("gamesStarted")), _i(s.get("earnedRuns"))
                    row.update({
                        "Outs": outs, "SO": _i(s.get("strikeOuts")), "ER": er, "W": _i(s.get("wins")),
                        "L": _i(s.get("losses")), "GS": gs, "H": _i(s.get("hits")),
                        "BB": _i(s.get("baseOnBalls")), "HR": _i(s.get("homeRuns")),
                        "BF": _i(s.get("battersFaced")), "SV": _i(s.get("saves")),
                        "QS": int(gs == 1 and outs >= 18 and er <= 3),
                    })
                out.append(row)
    return out


def _one_person(pid, group, year):
    try:
        r = _get(f"{STATS_ROOT}/people/{pid}/stats",
                 {"stats": "gameLog", "group": group, "season": year, "gameType": "R"})
        return {"id": pid, "stats": r.json().get("stats", [])}
    except DataError:
        return {"id": pid, "stats": []}


def fetch_game_logs(ids, year, group, progress=None, force=False, batch=40, workers=4):
    """One row per player-game for `group` ('hitting' or 'pitching') in `year`."""
    p = _path(f"gamelog_{group}_{year}.csv")
    if not force and _fresh(p, year):
        return pd.read_csv(p, parse_dates=["date"])
    ids = [int(i) for i in dict.fromkeys(ids)]
    chunks = [ids[i:i + batch] for i in range(0, len(ids), batch)]

    def work(chunk):
        r = _get(f"{STATS_ROOT}/people", {
            "personIds": ",".join(map(str, chunk)),
            "hydrate": f"stats(group=[{group}],type=[gameLog],season={year})"})
        people = r.json().get("people", [])
        if not any("stats" in pe for pe in people):  # batch hydrate not honoured: ask one by one
            people = [_one_person(pid, group, year) for pid in chunk]
        return parse_people(people, group)

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, out in enumerate(ex.map(work, chunks), 1):
            rows.extend(out)
            if progress:
                progress(i / len(chunks))
    if not rows:
        raise DataError(f"No {group} game logs came back for {year}")
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = year
    df.to_csv(p, index=False)
    return df


# ----------------------------------------------------------------- load everything
def load_all(years, force=False, progress=None, workers=4):
    """Fetch roster, hitting + pitching logs and Savant percentiles for each year."""
    bat, pit, sv_b, sv_p, players, warnings = [], [], [], [], [], []
    total = max(len(years) * 5, 1)
    step = [0]

    def tick(msg, sub=0.0):
        if progress:
            progress(msg, min((step[0] + sub) / total, 1.0))

    for y in sorted(years):
        tick(f"{y}: roster")
        roster = fetch_roster(y, force)
        players.append(roster)
        hit_ids = roster.loc[roster["pos_type"] != "Pitcher", "mlbam"].tolist()
        pit_ids = roster.loc[roster["pos_type"].isin(["Pitcher", "Two-Way Player"]), "mlbam"].tolist()
        step[0] += 1

        tick(f"{y}: hitter game logs")
        bat.append(fetch_game_logs(hit_ids, y, "hitting", lambda f: tick(f"{y}: hitter game logs", f), force, workers=workers))
        step[0] += 1
        tick(f"{y}: pitcher game logs")
        pit.append(fetch_game_logs(pit_ids, y, "pitching", lambda f: tick(f"{y}: pitcher game logs", f), force, workers=workers))
        step[0] += 1

        for kind, bucket in (("batter", sv_b), ("pitcher", sv_p)):
            tick(f"{y}: Savant {kind} percentiles")
            try:
                bucket.append(fetch_savant(y, kind, force))
            except DataError as e:  # Savant is optional; the game-log analysis still works
                warnings.append(f"Savant {kind} {y}: {e}")
            if kind == "batter":
                try:
                    pa_df = fetch_pull_air(y, "batter", force)
                    if bucket and (bucket[-1]["year"] == y).any():
                        bucket[-1] = merge_savant(bucket[-1], pa_df)   # same season: add the column
                    else:
                        bucket.append(pa_df)
                except DataError as e:
                    warnings.append(f"Pull Air % {y}: {e}")
            step[0] += 1
    tick("done")
    pl = pd.concat(players, ignore_index=True).drop_duplicates("mlbam", keep="last")[["mlbam", "name", "pos"]]
    return {
        "bat_games": pd.concat(bat, ignore_index=True), "pit_games": pd.concat(pit, ignore_index=True),
        "savant_bat": pd.concat(sv_b, ignore_index=True) if sv_b else pd.DataFrame(),
        "savant_pit": pd.concat(sv_p, ignore_index=True) if sv_p else pd.DataFrame(),
        "players": pl, "warnings": warnings, "years": sorted(years),
    }


# ----------------------------------------------------------------- scoring + tables
def score(games, weights):
    """Add a 'UD' column: sum(stat * weight) per game."""
    g = games.copy()
    g["UD"] = 0.0
    for k, w in weights.items():
        if w and k in g.columns:
            g["UD"] += g[k].fillna(0) * w
    return g


def add_week(df):
    """Monday-start week (Mon-Sun)."""
    d = pd.to_datetime(df["date"])
    out = df.copy()
    out["week"] = (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.normalize()
    return out


BAT_SUM = ["PA", "AB", "H", "1B", "2B", "3B", "HR", "R", "RBI", "BB", "IBB", "HBP", "SB", "CS", "SO", "SF", "SH", "UD"]
PIT_SUM = ["Outs", "SO", "ER", "W", "L", "QS", "GS", "H", "BB", "HR", "BF", "UD"]


def hitters_season(g):
    g = g[g["PA"] > 0]
    s = g.groupby(["mlbam", "year"], as_index=False).agg(G=("UD", "size"), **{c: (c, "sum") for c in BAT_SUM})
    pa, ab = s["PA"].replace(0, np.nan), s["AB"].replace(0, np.nan)
    s["UD/PA"] = s["UD"] / pa
    for c in ["HR", "SB", "R", "RBI", "BB", "SO", "1B", "2B", "3B"]:
        s[f"{c}/PA"] = s[c] / pa
    s["XBH/PA"] = (s["2B"] + s["3B"] + s["HR"]) / pa
    s["AVG"] = s["H"] / ab
    s["ISO"] = (s["2B"] + 2 * s["3B"] + 3 * s["HR"]) / ab
    return s


def pitchers_season(g):
    g = g[g["Outs"] > 0]
    s = g.groupby(["mlbam", "year"], as_index=False).agg(G=("UD", "size"), **{c: (c, "sum") for c in PIT_SUM})
    o = s["Outs"].replace(0, np.nan)
    s["IP"] = s["Outs"] / 3
    s["UD/G"] = s["UD"] / s["G"]
    s["K/9"], s["BB/9"] = s["SO"] * 27 / o, s["BB"] * 27 / o
    s["HR/9"], s["H/9"] = s["HR"] * 27 / o, s["H"] * 27 / o
    s["ERA"], s["WHIP"] = s["ER"] * 27 / o, (s["H"] + s["BB"]) * 3 / o
    s["Outs/G"] = s["Outs"] / s["G"]
    s["QS/GS"] = s["QS"] / s["GS"].replace(0, np.nan)
    return s


def weekly_scores(games, min_games=1):
    """UD points per player-week, counting only weeks with at least `min_games` games played."""
    g = add_week(games)
    pw = g.groupby(["mlbam", "week"], as_index=False).agg(games=("UD", "size"), UD=("UD", "sum"))
    pw = pw[pw["games"] >= min_games].copy()
    pw["year"] = pw["week"].dt.year
    return pw


def weekly_summary(pw, q=0.90):
    """Per player: distribution of weekly points and how often they beat the league's q-th percentile week."""
    thr = float(pw["UD"].quantile(q))
    flagged = pw.assign(boom=(pw["UD"] >= thr))
    s = flagged.groupby("mlbam").agg(
        weeks=("UD", "size"), mean=("UD", "mean"), median=("UD", "median"),
        p90=("UD", lambda x: x.quantile(0.9)), best=("UD", "max"), std=("UD", "std"),
        boom_rate=("boom", "mean"),
    ).reset_index()
    return s, thr


def player_season_boom(pw, thr):
    f = pw.assign(boom=(pw["UD"] >= thr))
    return f.groupby(["mlbam", "year"]).agg(
        boom_rate=("boom", "mean"), p90_week=("UD", lambda x: x.quantile(0.9)), weeks=("UD", "size")).reset_index()


def attach_savant(season, savant):
    """Join same-year ('sv::X') and prior-year ('prev::X') Savant percentiles onto a season table."""
    if savant is None or savant.empty:
        return season
    cols = [c for c in savant.columns if c.startswith(SV)]
    same = savant[["mlbam", "year"] + cols]
    prev = same.copy()
    prev["year"] = prev["year"] + 1
    prev = prev.rename(columns={c: "prev::" + c[len(SV):] for c in cols})
    return season.merge(same, on=["mlbam", "year"], how="left").merge(prev, on=["mlbam", "year"], how="left")


def correlations(df, target, features, method="pearson", min_n=30):
    rows = []
    for f in features:
        if f == target or f not in df.columns:
            continue
        sub = df[[target, f]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(sub) < min_n or sub[f].nunique() < 2 or sub[target].nunique() < 2:
            continue
        if method == "spearman":
            sub = sub.rank()
        rows.append({"feature": f, "r": float(sub[target].corr(sub[f])), "n": len(sub)})
    if not rows:
        return pd.DataFrame(columns=["feature", "r", "n"])
    return pd.DataFrame(rows).sort_values("r", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def year_over_year(df, col, min_n=30):
    """Correlation of `col` for the same player in consecutive seasons (stickiness)."""
    a = df[["mlbam", "year", col]].dropna()
    b = a.copy()
    b["year"] = b["year"] + 1
    m = a.merge(b, on=["mlbam", "year"], suffixes=("", "_prev"))
    if len(m) < min_n:
        return None, len(m)
    return float(m[col].corr(m[col + "_prev"])), len(m)



# ----------------------------------------------------------------- expected-points model (ridge, numpy only)
ALPHAS = [1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0]


def _fit_ridge(X, y, w, alpha):
    """Weighted ridge on standardized features. `alpha` is per observation (penalty = alpha * n)."""
    w = w / w.mean()
    mu = np.average(X, axis=0, weights=w)
    sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w))
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    ybar = np.average(y, weights=w)
    sw = np.sqrt(w)
    A = (Z * sw[:, None]).T @ (Z * sw[:, None]) + alpha * len(y) * np.eye(Z.shape[1])
    b = (Z * sw[:, None]).T @ ((y - ybar) * sw)
    beta = np.linalg.lstsq(A, b, rcond=None)[0]
    return {"mu": mu, "sd": sd, "ybar": ybar, "beta": beta}


def _predict_ridge(m, X):
    return ((X - m["mu"]) / m["sd"]) @ m["beta"] + m["ybar"]


def _group_folds(groups, k, seed):
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(ug)
    fold_of = {g: i % k for i, g in enumerate(ug)}
    return np.array([fold_of[g] for g in groups])


def _wrmse(y, p, w):
    return float(np.sqrt(np.average((y - p) ** 2, weights=w)))


def _best_alpha(X, y, w, groups, k, seed, alphas=ALPHAS):
    """Pick alpha by grouped CV (all seasons of a player stay in the same fold)."""
    folds = _group_folds(groups, k, seed)
    errs = []
    for a in alphas:
        oof = np.zeros(len(y))
        for f in range(k):
            tr, te = folds != f, folds == f
            oof[te] = _predict_ridge(_fit_ridge(X[tr], y[tr], w[tr], a), X[te])
        errs.append(_wrmse(y, oof, w))
    return alphas[int(np.argmin(errs))]


def fit_expected_model(df, target, feats, weight_col=None, k=5, seed=0):
    """Ridge model: target ~ Savant percentiles. Out-of-fold predictions are produced with nested CV
    (alpha chosen inside each training split, folds grouped by player) so residuals are honest.
    Returns dict(model, alpha, metrics, oof, coef, n, feats)."""
    d = df.copy()
    # complete cases only: a player missing any chosen metric is left out (nothing is imputed)
    ok = d[target].replace([np.inf, -np.inf], np.nan).notna() & d[feats].notna().all(axis=1)
    sub = d[ok]
    if len(sub) < max(60, 6 * len(feats)) or sub["mlbam"].nunique() < 30:
        raise DataError(f"Only {len(sub)} player-seasons have all {len(feats)} selected metrics - load more seasons, pick fewer metrics or raise the coverage slider")
    X = sub[feats].to_numpy(float)
    y = sub[target].to_numpy(float)
    w = np.ones(len(y)) if not weight_col else sub[weight_col].clip(lower=1).to_numpy(float)
    w = np.minimum(w, np.quantile(w, 0.95))                # cap so a few huge samples don't dominate
    g = sub["mlbam"].to_numpy()

    outer = _group_folds(g, k, seed + 1)
    ridge, ols, base = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for f in range(k):
        tr, te = outer != f, outer == f
        a = _best_alpha(X[tr], y[tr], w[tr], g[tr], max(3, k - 1), seed)
        ridge[te] = _predict_ridge(_fit_ridge(X[tr], y[tr], w[tr], a), X[te])
        ols[te] = _predict_ridge(_fit_ridge(X[tr], y[tr], w[tr], 1e-8), X[te])
        base[te] = np.average(y[tr], weights=w[tr])

    sst = float(np.average((y - np.average(y, weights=w)) ** 2, weights=w))
    alpha = _best_alpha(X, y, w, g, k, seed)
    final = _fit_ridge(X, y, w, alpha)
    insample = _predict_ridge(final, X)
    metrics = pd.DataFrame([
        {"Model": "League average only", "CV RMSE": _wrmse(y, base, w), "CV R2": 1 - _wrmse(y, base, w) ** 2 / sst},
        {"Model": "Plain regression (no shrinkage)", "CV RMSE": _wrmse(y, ols, w), "CV R2": 1 - _wrmse(y, ols, w) ** 2 / sst},
        {"Model": f"Ridge (alpha {alpha:g})", "CV RMSE": _wrmse(y, ridge, w), "CV R2": 1 - _wrmse(y, ridge, w) ** 2 / sst},
    ])
    oof = pd.Series(np.nan, index=d.index)
    oof.loc[sub.index] = ridge
    return {"model": final, "alpha": alpha, "metrics": metrics, "oof": oof, "feats": feats, "n": len(y),
            "coef": pd.Series(final["beta"], index=feats).sort_values(),
            "insample_r2": 1 - _wrmse(y, insample, w) ** 2 / sst}


def predict_expected(fit, df):
    """Expected value per row; NaN for any row missing a model metric (nothing is imputed)."""
    X = df[fit["feats"]].astype(float).to_numpy()
    complete = ~np.isnan(X).any(axis=1)
    out = np.full(len(df), np.nan)
    if complete.any():
        out[complete] = _predict_ridge(fit["model"], X[complete])
    return out


def underperformers(season, fit, target, vol_col):
    """Season rows with out-of-fold expectation, residual, z-score and points lost vs expectation."""
    d = season.copy()
    d["expected"] = fit["oof"]
    d["resid"] = d[target] - d["expected"]
    sd = d["resid"].std()
    d["z"] = d["resid"] / sd if sd else np.nan
    d["pts_vs_exp"] = d["resid"] * d[vol_col]
    return d.dropna(subset=["resid"])
