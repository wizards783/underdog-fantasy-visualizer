"""fg_data.py - FanGraphs OOPSY projections read from JSON files you save yourself (no network calls).

Hitters : https://www.fangraphs.com/api/projections?type=oopsy&stats=bat&pos=all&team=0&players=0&lg=all
Pitchers: https://www.fangraphs.com/api/projections?type=oopsy&stats=pit&pos=&team=0&players=0&lg=all
Open a link in your browser, save the page as projections_hitters.json / projections_pitchers.json next to app.py.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

HITTER_URL = "https://www.fangraphs.com/api/projections?type=oopsy&stats=bat&pos=all&team=0&players=0&lg=all"
PITCHER_URL = "https://www.fangraphs.com/api/projections?type=oopsy&stats=pit&pos=&team=0&players=0&lg=all"

HIT_COLS = ["G", "AB", "PA", "H", "1B", "2B", "3B", "HR", "R", "RBI", "BB", "IBB", "SO", "HBP", "SF", "SH", "SB", "CS"]
PIT_COLS = ["G", "GS", "QS", "W", "L", "SV", "IP", "H", "R", "ER", "HR", "BB", "SO", "ERA", "WHIP", "K/9", "BB/9",
            "K/BB", "HR/9", "FIP", "WAR"]
PIT_UD = {"Outs": 1.0, "SO": 3.0, "QS": 5.0, "W": 5.0, "ER": -3.0}


class FGError(RuntimeError):
    pass


def _strip(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return re.sub(r"<[^>]+>", "", str(v)).strip()


def _first(row_keys, *cands):
    low = {k.lower(): k for k in row_keys}
    return next((low[c.lower()] for c in cands if c.lower() in low), None)


def _base(rows):
    """Common frame: Name, Team, WAR, mlbam, plus the raw DataFrame and its keys."""
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        raise FGError("The file has no projection rows (expected a JSON list of players)")
    df = pd.DataFrame(rows)
    keys = list(df.columns)
    ncol = _first(keys, "PlayerName", "Name", "player_name")
    if ncol is None:
        raise FGError(f"No player name column (columns: {keys[:25]})")
    tcol = _first(keys, "Team", "ShortName", "team")
    team = df[tcol].map(_strip).replace({"": "N/A", "nan": "N/A", "None": "N/A"}) if tcol else "N/A"
    out = pd.DataFrame({"Name": df[ncol].map(_strip), "Team": team})
    wcol, mcol = _first(keys, "WAR"), _first(keys, "xMLBAMID", "mlbamid", "mlbam")
    out["WAR"] = pd.to_numeric(df[wcol], errors="coerce") if wcol else np.nan
    out["mlbam"] = pd.to_numeric(df[mcol], errors="coerce") if mcol else np.nan
    return out, df, keys


def _num(out, df, keys, cols):
    for c in cols:
        k = _first(keys, c)
        out[c] = pd.to_numeric(df[k], errors="coerce") if k else np.nan


def normalize(rows) -> pd.DataFrame:
    """Hitter projection dicts -> tidy frame."""
    out, df, keys = _base(rows)
    _num(out, df, keys, HIT_COLS)
    if out["1B"].isna().all():
        out["1B"] = out["H"] - out["2B"] - out["3B"] - out["HR"]
    missing = [c for c in ["PA", "H", "2B", "3B", "HR", "R", "RBI", "BB", "SB"] if out[c].isna().all()]
    if missing:
        raise FGError(f"Hitter file is missing columns {missing} (columns: {keys[:30]}). "
                      "Is this the hitters file (stats=bat)?")
    for c in ["IBB", "HBP", "SF", "SH", "CS", "SO"]:
        out[c] = out[c].fillna(0)
    return out[out["Name"].ne("") & out["PA"].fillna(0).gt(0)].reset_index(drop=True)


def normalize_pitchers(rows) -> pd.DataFrame:
    out, df, keys = _base(rows)
    _num(out, df, keys, PIT_COLS)
    missing = [c for c in ["IP", "SO", "ER", "W", "G"] if out[c].isna().all()]
    if missing:
        raise FGError(f"Pitcher file is missing columns {missing} (columns: {keys[:30]}). "
                      "Is this the pitchers file (stats=pit)?")
    return out[out["Name"].ne("") & out["IP"].fillna(0).gt(0)].reset_index(drop=True)


def parse_json_bytes(raw: bytes, kind="hitters") -> list:
    """Read and validate a saved projections JSON ('hitters' or 'pitchers')."""
    try:
        rows = json.loads(raw.decode("utf-8-sig"))
    except (ValueError, UnicodeDecodeError) as e:
        raise FGError(f"Not valid JSON: {e}")
    (normalize if kind == "hitters" else normalize_pitchers)(rows)
    return rows


def _top(df, top_n, rank_by):
    use_war = rank_by.endswith("WAR") and df["WAR"].notna().any()
    df = df.sort_values("WAR" if use_war else "UD Pts", ascending=False).head(int(top_n))
    return df, ("FanGraphs WAR" if use_war else "UD Pts")


def hitter_table(raw_rows, weights, top_n=250, rank_by="FanGraphs WAR") -> pd.DataFrame:
    """Top hitters with UD Pts and UD Pts/PA. FanGraphs BB includes IBB, so BB is reduced by IBB before
    scoring; both are then worth their weight and an intentional walk counts once."""
    df = normalize(raw_rows)
    df["BB"] = (df["BB"] - df["IBB"]).clip(lower=0)
    df["UD Pts"] = sum(df[k].fillna(0) * w for k, w in weights.items() if k in df.columns and w)
    df["UD Pts/PA"] = df["UD Pts"] / df["PA"]
    df, how = _top(df, top_n, rank_by)
    out = df[["Name", "Team", "UD Pts", "UD Pts/PA"] + HIT_COLS + ["mlbam"]].reset_index(drop=True)
    out.attrs["ranked_by"] = how
    return out


def ip_to_notation(ip):
    """True innings (180.333) -> baseball notation (180.1) as used in your CSV."""
    ip = np.asarray(ip, float)
    whole = np.floor(ip + 1e-9)
    thirds = np.round((ip - whole) * 3)
    whole = whole + (thirds == 3)
    thirds = np.where(thirds == 3, 0, thirds)
    return whole + thirds / 10


def pitcher_table(raw_rows, weights=None, top_n=200, rank_by="FanGraphs WAR") -> pd.DataFrame:
    """Top pitchers with UD Pts (1/out, 3/K, 5/QS, 5/W, -3/ER) and UD Pts/G. IP is written in baseball
    notation to match the app's loader. Without a QS column, QS points are left out (attrs['no_qs'])."""
    w = weights or PIT_UD
    df = normalize_pitchers(raw_rows)
    df["Outs"] = np.round(df["IP"] * 3)
    no_qs = df["QS"].isna().all()
    df["UD Pts"] = sum(df[k].fillna(0) * v for k, v in w.items() if k in df.columns and v)
    df["UD Pts/G"] = df["UD Pts"] / df["G"].replace(0, np.nan)
    df, how = _top(df, top_n, rank_by)
    df["IP"] = ip_to_notation(df["IP"])
    keep = [c for c in PIT_COLS if c in df.columns and df[c].notna().any()]
    out = df[["Name", "Team", "UD Pts", "UD Pts/G"] + keep + ["mlbam"]].reset_index(drop=True)
    out.attrs["ranked_by"], out.attrs["no_qs"] = how, bool(no_qs)
    return out


def add_savant(tbl, savant, pairs, keyfn):
    """Add Savant percentile columns named like your CSV's. `pairs` = [(csv column, savant label)];
    matched on MLBAM id when the projections carry one, otherwise on normalized name."""
    out = tbl.copy()
    by_id = savant.dropna(subset=["mlbam"]).drop_duplicates("mlbam").set_index("mlbam")
    by_nm = savant.assign(_k=savant["name"].map(keyfn)).drop_duplicates("_k").set_index("_k")
    ids, keys = out["mlbam"], out["Name"].map(keyfn)
    for csv_col, label in pairs:
        col = "sv::" + label
        if col not in savant.columns:
            continue
        v_id = ids.map(by_id[col]) if ids.notna().any() else pd.Series(np.nan, index=out.index)
        out[csv_col] = v_id.where(v_id.notna(), keys.map(by_nm[col]))
    return out.drop(columns=["mlbam"])