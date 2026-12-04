"""adp_data.py - Underdog rankings (ADP + position) matched to OOPSY projections.

The rankings CSV supplies only ADP and position (IF / OF / P). All projected points shown in the app are
your OOPSY projections; Underdog's own `projectedPoints` column is ignored. Players with no ADP get ADP 240.
"""
from __future__ import annotations

import difflib
import io

import numpy as np
import pandas as pd

ADP_CAP = 240.0

# Underdog team names -> abbreviations used by FanGraphs (and common alternates), used only to break name ties.
TEAM_ABBRS = {
    "Arizona Diamondbacks": {"ARI", "AZ", "ARZ"}, "Athletics": {"ATH", "OAK"}, "Atlanta Braves": {"ATL"},
    "Baltimore Orioles": {"BAL"}, "Boston Red Sox": {"BOS"}, "Chicago Cubs": {"CHC"},
    "Chicago White Sox": {"CHW", "CWS", "CHA"}, "Cincinnati Reds": {"CIN"}, "Cleveland Guardians": {"CLE"},
    "Colorado Rockies": {"COL"}, "Detroit Tigers": {"DET"}, "Houston Astros": {"HOU"},
    "Kansas City Royals": {"KCR", "KC", "KAN"}, "Los Angeles Angels": {"LAA", "ANA"},
    "Los Angeles Dodgers": {"LAD", "LA"}, "Miami Marlins": {"MIA", "FLA"}, "Milwaukee Brewers": {"MIL"},
    "Minnesota Twins": {"MIN"}, "New York Mets": {"NYM"}, "New York Yankees": {"NYY"},
    "Philadelphia Phillies": {"PHI"}, "Pittsburgh Pirates": {"PIT"}, "San Diego Padres": {"SDP", "SD"},
    "San Francisco Giants": {"SFG", "SF"}, "Seattle Mariners": {"SEA"}, "St. Louis Cardinals": {"STL", "SLN"},
    "Tampa Bay Rays": {"TBR", "TB", "TAM"}, "Texas Rangers": {"TEX"}, "Toronto Blue Jays": {"TOR"},
    "Washington Nationals": {"WSN", "WAS", "WSH"},
}
_PREFERRED_ABBR = {"Kansas City Royals": "KCR", "San Diego Padres": "SDP", "San Francisco Giants": "SFG",
                   "Tampa Bay Rays": "TBR", "Washington Nationals": "WSN", "Chicago White Sox": "CHW",
                   "Arizona Diamondbacks": "ARI", "Athletics": "ATH"}


def team_abbr(full) -> str:
    if full is None or (isinstance(full, float) and np.isnan(full)):
        return "N/A"
    if full in _PREFERRED_ABBR:
        return _PREFERRED_ABBR[full]
    s = TEAM_ABBRS.get(full)
    return sorted(s, key=len)[0] if s and len(s) == 1 else (sorted(s)[0] if s else str(full))


class ADPError(RuntimeError):
    pass


def load_rankings(raw: bytes) -> pd.DataFrame:
    """Underdog rankings CSV -> Name, Pos (IF/OF/P), TeamFull, ADP (NaN when '-')."""
    try:
        df = pd.read_csv(io.BytesIO(raw), dtype=str, encoding="utf-8-sig")
    except Exception as e:
        raise ADPError(f"Could not read the rankings CSV: {e}")
    need = ["firstName", "lastName", "adp", "slotName"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ADPError(f"Rankings CSV is missing columns {miss} (columns: {list(df.columns)[:15]})")
    out = pd.DataFrame({
        "Name": (df["firstName"].fillna("") + " " + df["lastName"].fillna("")).str.strip(),
        "Pos": df["slotName"].str.strip().str.upper(),
        "TeamFull": df["teamName"] if "teamName" in df.columns else np.nan,
        "ADP": pd.to_numeric(df["adp"], errors="coerce"),
        "_ud": pd.to_numeric(df["projectedPoints"], errors="coerce").fillna(0) if "projectedPoints" in df.columns else 0.0,
    })
    out = out[out["Name"].ne("") & out["Pos"].isin(["IF", "OF", "P"])].copy()
    # duplicate listings of the same player: keep the one with an ADP, else the one with a team / data
    out["_has_adp"] = out["ADP"].notna()
    out["_has_team"] = out["TeamFull"].notna()
    out = out.sort_values(["_has_adp", "_has_team", "_ud"], ascending=False)
    out = out.drop_duplicates(["Name", "Pos", "TeamFull"], keep="first")
    keep_team = out[out["_has_team"]].set_index(["Name", "Pos"]).index
    teamless_dupe = (~out["_has_team"]) & (~out["_has_adp"]) & out.set_index(["Name", "Pos"]).index.isin(keep_team)
    out = out[~teamless_dupe.to_numpy()]
    return out.drop(columns=["_ud", "_has_adp", "_has_team"]).reset_index(drop=True)


def match_ranks(ranks: pd.DataFrame, proj: pd.DataFrame, keyfn, fuzzy_cutoff=0.88) -> pd.DataFrame:
    """Match rankings rows to projection rows. Returns frame indexed like `ranks` with columns
    proj_idx (index label in `proj`, NaN if none) and how ('exact', 'team', 'fuzzy', '').
    Order of attempts: unique name -> name + team -> close spelling (same team when known)."""
    res = pd.DataFrame({"proj_idx": np.nan, "how": ""}, index=ranks.index, dtype=object)
    if proj.empty or ranks.empty:
        return res
    pk = proj["Name"].map(keyfn)
    p_by_key: dict = {}
    for idx, k in pk.items():
        p_by_key.setdefault(k, []).append(idx)
    p_team = proj["Team"].astype(str) if "Team" in proj.columns else pd.Series("", index=proj.index)
    rk = ranks["Name"].map(keyfn)
    r_count = rk.value_counts()
    used: set = set()
    order = ranks["ADP"].fillna(1e9).sort_values(kind="stable").index          # real-ADP players claim first
    for i in order:
        cands = [c for c in p_by_key.get(rk[i], []) if c not in used]
        if not cands:
            continue
        abbrs = TEAM_ABBRS.get(ranks.at[i, "TeamFull"], set())
        if len(cands) == 1 and r_count[rk[i]] == 1:
            pick, how = cands[0], "exact"
        else:
            by_team = [c for c in cands if p_team[c] in abbrs]
            if len(by_team) == 1:
                pick, how = by_team[0], "team"
            elif len(cands) == 1 and not abbrs:
                pick, how = cands[0], "exact"
            else:
                continue
        used.add(pick)
        res.at[i, "proj_idx"], res.at[i, "how"] = pick, how
    # close spellings, only for players that matter (have an ADP)
    for i in order:
        if pd.notna(res.at[i, "proj_idx"]) or pd.isna(ranks.at[i, "ADP"]):
            continue
        abbrs = TEAM_ABBRS.get(ranks.at[i, "TeamFull"], set())
        pool = [c for c in proj.index if c not in used]
        same = [c for c in pool if p_team[c] in abbrs] if abbrs else []
        for group in (same, pool):
            keys = {pk[c]: c for c in group}
            hit = difflib.get_close_matches(rk[i], list(keys), n=1, cutoff=fuzzy_cutoff)
            if hit:
                used.add(keys[hit[0]])
                res.at[i, "proj_idx"], res.at[i, "how"] = keys[hit[0]], "fuzzy"
                break
    return res


def attach_adp(proj: pd.DataFrame, ranks: pd.DataFrame | None, kind: str, keyfn) -> pd.DataFrame:
    """Add ADP (240 when none), Pos and 'ADP match' to a projection table. kind: 'hitters' or 'pitchers'."""
    out = proj.copy()
    out["ADP"], out["ADP match"] = ADP_CAP, ""
    out["Pos"] = "P" if kind == "pitchers" else "?"
    if ranks is None or ranks.empty:
        return out
    sub = ranks[ranks["Pos"].eq("P")] if kind == "pitchers" else ranks[ranks["Pos"].isin(["IF", "OF"])]
    m = match_ranks(sub, out, keyfn)
    for ri, row in m[m["proj_idx"].notna()].iterrows():
        pi = row["proj_idx"]
        adp = sub.at[ri, "ADP"]
        out.at[pi, "ADP"] = adp if pd.notna(adp) else ADP_CAP
        out.at[pi, "ADP match"] = row["how"]
        if kind == "hitters":
            out.at[pi, "Pos"] = sub.at[ri, "Pos"]
    out["ADP"] = out["ADP"].clip(upper=ADP_CAP)
    return out


def unmatched_with_adp(ranks: pd.DataFrame, hitters: pd.DataFrame, pitchers: pd.DataFrame, keyfn) -> pd.DataFrame:
    """Rankings rows that have a real ADP but no projection row."""
    rows = []
    for kind, proj in (("hitters", hitters), ("pitchers", pitchers)):
        sub = ranks[ranks["Pos"].eq("P")] if kind == "pitchers" else ranks[ranks["Pos"].isin(["IF", "OF"])]
        m = match_ranks(sub, proj, keyfn)
        miss = sub[m["proj_idx"].isna() & sub["ADP"].notna()]
        rows.append(miss)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=ranks.columns)