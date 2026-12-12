"""exposure_board.py - the Exposure board mode: an ADP snake board colored by how many of your teams have
each player.

Draft history = the CSV exported from Underdog, uploaded on the page. It is kept in the browser's localStorage
so it survives refreshes (nothing is written to the server's disk). ADP = underdog_rankings.csv.
"""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

N_COLS, N_ROWS = 12, 25
ROUNDS = 20  # only teams with this many picks are counted
STORAGE_KEY = "ud_exposure_draft_csv_v1"
KEEP_COLS = ["Picked At", "Pick Number", "Appearance", "First Name", "Last Name", "Team", "Position",
             "Draft", "Draft Entry", "Tournament Title", "Site"]
REQUIRED = ["Picked At", "Pick Number", "Appearance", "First Name", "Last Name", "Draft Entry"]
# rankings team names -> the abbreviations Underdog's draft export uses
ABBR = {
    "Arizona Diamondbacks": "AZ", "Athletics": "ATH", "Atlanta Braves": "ATL", "Baltimore Orioles": "BAL",
    "Boston Red Sox": "BOS", "Chicago Cubs": "CHC", "Chicago White Sox": "CWS", "Cincinnati Reds": "CIN",
    "Cleveland Guardians": "CLE", "Colorado Rockies": "COL", "Detroit Tigers": "DET", "Houston Astros": "HOU",
    "Kansas City Royals": "KC", "Los Angeles Angels": "LAA", "Los Angeles Dodgers": "LAD",
    "Miami Marlins": "MIA", "Milwaukee Brewers": "MIL", "Minnesota Twins": "MIN", "New York Mets": "NYM",
    "New York Yankees": "NYY", "Philadelphia Phillies": "PHI", "Pittsburgh Pirates": "PIT",
    "San Diego Padres": "SD", "San Francisco Giants": "SF", "Seattle Mariners": "SEA",
    "St. Louis Cardinals": "STL", "Tampa Bay Rays": "TB", "Texas Rangers": "TEX", "Toronto Blue Jays": "TOR",
    "Washington Nationals": "WSH",
}
# (upper bound of exposure %, fill, text) - one hue, light -> dark
BINS = [(10, "#cde2fb", "#0b0b0b"), (20, "#9ec5f4", "#0b0b0b"), (35, "#5598e7", "#0b0b0b"),
        (55, "#256abf", "#ffffff"), (100, "#0d366b", "#ffffff")]


# ----------------------------------------------------------------- pure logic (tested without Streamlit)
def parse_history(raw: bytes) -> str:
    """Underdog draft export -> the same CSV cut down to the columns used here (keeps browser storage small)."""
    df = pd.read_csv(io.BytesIO(raw), dtype=str, encoding="utf-8-sig")
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss:
        raise ValueError(f"not an Underdog draft export; missing columns {miss}")
    df["Site"] = "Underdog"  # the only site so far; DraftKings exports will set their own value
    return df[[c for c in KEEP_COLS if c in df.columns]].to_csv(index=False)


def load_history(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text), dtype=str)
    df["Pick Number"] = pd.to_numeric(df["Pick Number"], errors="coerce")
    df["Site"] = df["Site"].fillna("Underdog") if "Site" in df.columns else "Underdog"  # older saved files
    df = df.dropna(subset=["Pick Number", "Appearance", "Draft Entry"])
    df["Name"] = (df["First Name"].fillna("") + " " + df["Last Name"].fillna("")).str.strip()
    return df.drop_duplicates(["Draft Entry", "Pick Number"])


def completed_only(df: pd.DataFrame) -> pd.DataFrame:
    n = df.groupby("Draft Entry")["Pick Number"].transform("size")
    return df[n >= ROUNDS]


def load_adp(raw: bytes) -> pd.DataFrame:
    """Rankings CSV -> id, name, pos, team, adp in ADP order (players without an ADP keep file order, last)."""
    r = pd.read_csv(io.BytesIO(raw), dtype=str, encoding="utf-8-sig")
    out = pd.DataFrame({
        "id": r["id"],
        "name": (r["firstName"].fillna("") + " " + r["lastName"].fillna("")).str.strip(),
        "pos": r["slotName"].fillna(""),
        "team": r["teamName"].map(ABBR).fillna(""),
        "adp": pd.to_numeric(r["adp"], errors="coerce"),
    })
    return out.sort_values("adp", kind="stable", na_position="last").reset_index(drop=True)


def assign_ids(hist: pd.DataFrame, adp: pd.DataFrame, keyfn) -> pd.DataFrame:
    """Add 'pid': the rankings id (= 'Appearance' in the export). If an id is not in the rankings file
    (e.g. a different slate), fall back to a unique name match."""
    ids = set(adp["id"])
    keys = adp["name"].map(keyfn)
    unique = ~keys.duplicated(keep=False)
    by_name = dict(zip(keys[unique], adp["id"][unique]))
    out = hist.copy()
    out["pid"] = [a if a in ids else by_name.get(keyfn(n), a) for a, n in zip(out["Appearance"], out["Name"])]
    return out


def teams_with(hist: pd.DataFrame, selected: list) -> list:
    """Draft entries that have ALL selected players."""
    entries = set(hist["Draft Entry"])
    for pid in selected:
        entries &= set(hist.loc[hist["pid"] == pid, "Draft Entry"])
    return sorted(entries)


def snake_position(i: int) -> tuple[int, int]:
    """0-based overall pick -> (row, column) on a snake board."""
    row, k = divmod(i, N_COLS)
    return row, k if row % 2 == 0 else N_COLS - 1 - k


def board_cells(adp: pd.DataFrame, counts: dict, n_teams: int, selected: list) -> list[dict]:
    cells = []
    for i, p in enumerate(adp.head(N_COLS * N_ROWS).itertuples()):
        row, col = snake_position(i)
        n = int(counts.get(p.id, 0))
        pct = 100 * n / n_teams if n_teams else 0
        fill, ink = next(((f, t) for hi, f, t in BINS if pct <= hi), BINS[-1][1:]) if n else ("", "")
        cells.append({"id": p.id, "name": p.name, "meta": f"{p.pos} {p.team}".strip(),
                      "adp": "-" if pd.isna(p.adp) else f"{p.adp:.1f}", "pick": f"{row + 1}.{i % N_COLS + 1:02d}",
                      "row": row + 1, "col": col + 1, "n": n, "of": n_teams, "pct": round(pct),
                      "fill": fill, "ink": ink, "sel": p.id in selected})
    return cells


def local_time(values, tz: str | None = None) -> pd.Series:
    """UTC 'Picked At' strings -> datetimes in the browser's time zone (UTC if unknown or invalid)."""
    t = pd.to_datetime(values, utc=True, errors="coerce")
    try:
        return t.dt.tz_convert(tz or "UTC")
    except Exception:
        return t.dt.tz_convert("UTC")


def rosters(hist: pd.DataFrame, entries: list, tz: str | None = None) -> pd.DataFrame:
    """One column per team (newest first), one row per round."""
    cols, seen = {}, {}
    groups = [hist[hist["Draft Entry"] == e].sort_values("Pick Number") for e in entries]
    for g in sorted(groups, key=lambda g: g["Picked At"].min(), reverse=True):
        when = local_time(g["Picked At"], tz).min()
        label = "?" if pd.isna(when) else f"{when:%b} {when.day}"
        label += f" · slot {int(g['Pick Number'].iloc[0])}"
        seen[label] = seen.get(label, 0) + 1
        if seen[label] > 1:
            label += f" ({seen[label]})"
        cols[label] = pd.Series(g["Name"].to_list())
    out = pd.DataFrame(cols).fillna("")
    out.index = pd.RangeIndex(1, len(out) + 1, name="Rd")
    return out


# ----------------------------------------------------------------- browser components
_STORE_JS = """
export default function ({ data, setStateValue }) {
  const { key, action, value } = data;
  try {
    if (action === "load") setStateValue("stored", window.localStorage.getItem(key) || "");
    else if (action === "save") window.localStorage.setItem(key, value);
    else window.localStorage.removeItem(key);
  } catch (e) {
    if (action === "load") setStateValue("stored", "");
    setStateValue("error", String(e.name || e));
  }
}
"""

_BOARD_CSS = """
.wrap { overflow-x: auto; font-family: var(--st-font, sans-serif); color: var(--st-text-color, #222); }
.grid { display: grid; grid-template-columns: repeat(12, minmax(88px, 1fr)); gap: 2px; min-width: 1080px; }
.cell { border: 1px solid rgba(128,128,128,.28); border-radius: 4px; padding: 3px 5px; min-height: 46px;
        font-size: 11px; line-height: 1.25; text-align: left; background: transparent; color: inherit;
        font-family: inherit; overflow: hidden; }
button.cell { cursor: pointer; }
button.cell:hover { filter: brightness(1.12); }
.cell.sel { outline: 3px solid #eb6834; outline-offset: -3px; }
.top { display: flex; justify-content: space-between; gap: 4px; opacity: .8; font-size: 10px; }
.name { font-weight: 600; font-size: 12px; overflow-wrap: anywhere; }
.legend { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; font-size: 12px; margin-bottom: 8px; }
.sw { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 4px;
      vertical-align: -2px; border: 1px solid rgba(128,128,128,.4); }
"""

_BOARD_JS = """
export default function ({ data, parentElement, setTriggerValue }) {
  const root = parentElement.querySelector(".wrap");
  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const legend = el("div", "legend");
  legend.append(el("span", "", "Share of teams:"));
  for (const [label, color] of data.legend) {
    const item = el("span");
    const sw = el("span", "sw");
    sw.style.background = color;
    item.append(sw, label);
    legend.append(item);
  }
  const grid = el("div", "grid");
  for (const c of data.cells) {
    const clickable = c.n > 0 || c.sel;
    const cell = el(clickable ? "button" : "div", "cell" + (c.sel ? " sel" : ""));
    cell.style.gridRow = c.row;
    cell.style.gridColumn = c.col;
    if (c.fill) { cell.style.background = c.fill; cell.style.color = c.ink; }
    cell.title = `${c.name} (${c.meta})\\nPick ${c.pick} · ADP ${c.adp}\\nOn ${c.n} of ${c.of} teams (${c.pct}%)`;
    const top = el("div", "top");
    top.append(el("span", "", c.pick), el("span", "", c.n ? c.pct + "%" : ""));
    cell.append(top, el("div", "name", c.name), el("div", "", c.meta));
    if (clickable) cell.onclick = () => setTriggerValue("pick", c.id);
    grid.append(cell);
  }
  root.replaceChildren(legend, grid);
}
"""

_store = st.components.v2.component("ud_exposure_store", js=_STORE_JS)
_board = st.components.v2.component("ud_exposure_board", html='<div class="wrap"></div>', css=_BOARD_CSS,
                                    js=_BOARD_JS)


# ----------------------------------------------------------------- UI
def _sync_storage() -> None:
    """Restore the saved CSV once per session, then mirror session state into localStorage."""
    ss = st.session_state
    state = ss.get("exp_store") or {}
    if not ss.get("exp_loaded") and state.get("stored") is not None:
        ss["exp_loaded"] = True
        if state["stored"] and not ss.get("exp_csv"):
            ss["exp_csv"] = state["stored"]
    if not ss.get("exp_loaded"):
        action = "load"
    else:
        action = "save" if ss.get("exp_csv") else "clear"
    _store(key="exp_store", data={"key": STORAGE_KEY, "action": action, "value": ss.get("exp_csv") or ""},
           on_stored_change=lambda: None, on_error_change=lambda: None)
    if state.get("error"):
        st.warning(f"The browser would not save the file ({state['error']}), so it will be gone after a refresh.")


def _remove_saved() -> None:
    ss = st.session_state
    ss["exp_csv"], ss["exp_loaded"], ss["exp_sel"] = None, True, []
    ss["exp_upload_n"] = ss.get("exp_upload_n", 0) + 1  # new key = empty uploader


def _upload() -> None:
    ss = st.session_state
    key = f"exp_upload_{ss.get('exp_upload_n', 0)}"
    up = ss.get(key)
    if up is None:
        return
    try:
        ss["exp_csv"], ss["exp_loaded"] = parse_history(up.getvalue()), True
        ss.pop("exp_upload_error", None)
    except Exception as e:
        ss["exp_upload_error"] = f"Couldn't read {up.name}: {e}"


def _toggle_pick() -> None:
    pid = st.session_state["exp_board"].get("pick")
    if pid:
        sel = list(st.session_state.get("exp_sel", []))
        sel.remove(pid) if pid in sel else sel.append(pid)
        st.session_state["exp_sel"] = sel


def load_portfolio(rankings_raw: bytes | None, keyfn):
    """Draft-history upload / browser storage plus data prep, shared by the Portfolio views.
    Returns (adp, completed-team picks with 'pid', number of unfinished drafts), or None after showing why not."""
    _sync_storage()
    ss = st.session_state
    has_data = bool(ss.get("exp_csv"))
    with st.expander("Draft history file", expanded=not has_data):
        st.file_uploader("Upload your Underdog draft history CSV", type=["csv"],
                         key=f"exp_upload_{ss.get('exp_upload_n', 0)}", on_change=_upload)
        st.caption("Saved in this browser, so it is still here after a refresh. A new upload replaces it.")
        if has_data:
            st.button("Remove saved drafts", on_click=_remove_saved)
    if ss.get("exp_upload_error"):
        st.error(ss["exp_upload_error"])
    if not has_data:
        st.info("Upload a draft history CSV to build the board." if ss.get("exp_loaded")
                else "Looking for drafts saved in this browser...")
        return
    if rankings_raw is None:
        st.warning("No ADP file: add `underdog_rankings.csv` next to the app or upload one in the sidebar.")
        return
    try:
        adp = load_adp(rankings_raw)
        every = load_history(ss["exp_csv"])
    except Exception as e:
        st.error(f"Couldn't build the board: {e}")
        return
    hist = assign_ids(completed_only(every), adp, keyfn)
    skipped = every["Draft Entry"].nunique() - hist["Draft Entry"].nunique()
    if hist.empty:
        st.warning(f"No completed {ROUNDS}-round teams in this file ({skipped} unfinished).")
        return

    return adp, hist, skipped


def exposure_board(adp: pd.DataFrame, hist: pd.DataFrame, skipped: int) -> None:
    ss = st.session_state
    total = hist["Draft Entry"].nunique()
    overall = hist.groupby("pid")["Draft Entry"].nunique()
    names = dict(zip(hist["pid"], hist["Name"]))
    options = sorted(overall.index, key=lambda p: (-overall[p], names[p]))
    ss["exp_sel"] = [p for p in ss.get("exp_sel", []) if p in names]  # also keeps it across page switches
    selected = st.multiselect("Only show teams that have all of these players (or click players on the board)",
                              options, key="exp_sel",
                              format_func=lambda p: names[p])

    entries = teams_with(hist, selected)
    shown = hist[hist["Draft Entry"].isin(entries)]
    counts = shown.groupby("pid")["Draft Entry"].nunique().to_dict()
    note = f"**{len(entries)}** of {total} completed teams"
    if skipped:
        note += f" · {skipped} unfinished left out"
    st.markdown(note)
    if not entries:
        st.warning("No team has all of those players. Remove one to widen the filter.")

    lows = [0] + [hi for hi, _, _ in BINS[:-1]]
    legend = [("0%", "transparent")] + [(f"{'>0' if lo == 0 else f'>{lo}'}-{hi}%", fill)
                                        for lo, (hi, fill, _) in zip(lows, BINS)]
    _board(key="exp_board", data={"cells": board_cells(adp, counts, len(entries), selected), "legend": legend},
           on_pick_change=_toggle_pick)

    off = [p for p in counts if p not in set(adp["id"].head(N_COLS * N_ROWS))]
    if off:
        st.caption("On your teams but below the board's ADP cutoff: "
                   + ", ".join(f"{names[p]} ({counts[p]})" for p in sorted(off, key=lambda p: -counts[p])))
    if entries:
        with st.expander(f"Rosters of these {len(entries)} teams"):
            st.dataframe(rosters(hist, entries, getattr(st.context, "timezone", None)), width="stretch", height=740)
