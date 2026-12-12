"""team_lookup.py - Portfolio > Team lookup: filter your drafted teams, then open one team's roster.

Three panels: filters (left), matching teams (middle), the selected team (right). Works on the same completed-team
picks as the exposure board (see exposure_board.load_portfolio).
"""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from exposure_board import local_time

POS_ORDER = ["P", "IF", "OF"]
POS_COLORS = {"P": "#d062b8", "IF": "#4fae5d", "OF": "#e98a2f"}
# approximate team colors: (background, text)
TEAM_COLORS = {
    "AZ": ("#a71930", "#fff"), "ATH": ("#003831", "#efb21e"), "ATL": ("#ce1141", "#fff"), "BAL": ("#000000", "#df4601"),
    "BOS": ("#bd3039", "#fff"), "CHC": ("#0e3386", "#fff"), "CWS": ("#27251f", "#fff"), "CIN": ("#c6011f", "#fff"),
    "CLE": ("#e31937", "#fff"), "COL": ("#33006f", "#fff"), "DET": ("#0c2340", "#fa4616"), "HOU": ("#eb6e1f", "#fff"),
    "KC": ("#004687", "#fff"), "LAA": ("#ba0021", "#fff"), "LAD": ("#005a9c", "#fff"), "MIA": ("#000000", "#00a3e0"),
    "MIL": ("#12284b", "#ffc52f"), "MIN": ("#002b5c", "#fff"), "NYM": ("#002d72", "#ff5910"), "NYY": ("#0c2340", "#fff"),
    "PHI": ("#e81828", "#fff"), "PIT": ("#fdb827", "#000"), "SD": ("#2f241d", "#ffc425"), "SF": ("#fd5a1e", "#000"),
    "SEA": ("#0c2c56", "#fff"), "STL": ("#c41e3a", "#fff"), "TB": ("#092c5c", "#8fbce6"), "TEX": ("#003278", "#fff"),
    "TOR": ("#134a8e", "#fff"), "WSH": ("#ab0003", "#fff"),
}
_FALLBACK_POS = {"SP": "P", "RP": "P", "P": "P", "LF": "OF", "CF": "OF", "RF": "OF", "OF": "OF"}


# ----------------------------------------------------------------- pure logic (tested without Streamlit)
def enrich(hist: pd.DataFrame, adp: pd.DataFrame) -> pd.DataFrame:
    """Add per-pick 'pos' (P / IF / OF), current 'adp' and 'diff' (pick minus ADP; positive = taken later than ADP)."""
    info = adp.drop_duplicates("id").set_index("id")
    out = hist.copy()
    pos = out["pid"].map(info["pos"])
    fallback = out["Position"].map(_FALLBACK_POS).fillna("IF") if "Position" in out.columns else "IF"
    out["pos"] = pos.where(pos.isin(POS_ORDER), fallback)
    out["adp"] = out["pid"].map(info["adp"])
    out["diff"] = out["Pick Number"] - out["adp"]
    return out


def hitter_stacks(picks: pd.DataFrame) -> dict:
    """{MLB team: hitters} for every team with 2+ hitters on this roster, biggest first."""
    h = picks[(picks["pos"] != "P") & picks["Team"].notna() & picks["Team"].ne("")]
    counts = h["Team"].value_counts()
    counts = counts[counts >= 2].sort_index().sort_values(ascending=False, kind="stable")
    return {t: int(n) for t, n in counts.items()}


def stack_text(stacks: dict) -> str:
    return ", ".join(f"{t}\u00d7{n}" for t, n in stacks.items())


def team_summary(enriched: pd.DataFrame, tz: str | None = None) -> pd.DataFrame:
    """One row per drafted team, newest first: entry, when, Date, Site, Tournament, Slot, 'ADP +/-' (sum of
    pick minus ADP), stacks (dict) and Stacks (text)."""
    rows = []
    for entry, g in enriched.groupby("Draft Entry"):
        g = g.sort_values("Pick Number")
        tour = g["Tournament Title"].dropna() if "Tournament Title" in g.columns else []
        stacks = hitter_stacks(g)
        rows.append({"entry": entry, "when": local_time(g["Picked At"], tz).min(), "Site": g["Site"].iloc[0],
                     "Tournament": tour.iloc[0] if len(tour) else "", "Slot": int(g["Pick Number"].iloc[0]),
                     "ADP +/-": float(g["diff"].sum()), "stacks": stacks, "Stacks": stack_text(stacks),
                     "First picks": ", ".join(g["Name"].head(3))})
    out = pd.DataFrame(rows, columns=["entry", "when", "Site", "Tournament", "Slot", "ADP +/-", "stacks", "Stacks", "First picks"])
    out["Date"] = [f"{w:%b} {w.day}, {w.year}" if pd.notna(w) else "?" for w in out["when"]]
    return out.sort_values("when", ascending=False, kind="stable").reset_index(drop=True)


def filter_teams(enriched: pd.DataFrame, summary: pd.DataFrame, include=(), exclude=(), sites=(), tournaments=(),
                 slots=(), stack_teams=(), stack_min=2):
    """Teams with ALL `include` players, NONE of `exclude`, in the chosen sites / tournaments / draft slots, and a
    stack of at least `stack_min` hitters for EVERY team in `stack_teams` (empty list = no limit)."""
    keep = summary
    if sites:
        keep = keep[keep["Site"].isin(sites)]
    if tournaments:
        keep = keep[keep["Tournament"].isin(tournaments)]
    if slots:
        keep = keep[keep["Slot"].isin(slots)]
    if stack_teams:
        keep = keep[[all(st_.get(t, 0) >= stack_min for t in stack_teams) for st_ in keep["stacks"]]]
    ok = set(keep["entry"])
    for pid in include:
        ok &= set(enriched.loc[enriched["pid"] == pid, "Draft Entry"])
    for pid in exclude:
        ok -= set(enriched.loc[enriched["pid"] == pid, "Draft Entry"])
    return summary[summary["entry"].isin(ok)].reset_index(drop=True)


SORTS = {"Date": "when", "ADP +/-": "ADP +/-", "Draft slot": "Slot"}


def sort_teams(found: pd.DataFrame, by: str, ascending: bool) -> pd.DataFrame:
    """Order the team list; ties fall back to newest first."""
    ordered = found.sort_values("when", ascending=False, kind="stable")
    return ordered.sort_values(SORTS[by], ascending=ascending, kind="stable").reset_index(drop=True)


def next_sort(current, field: str):
    """Click on a sort box: off -> first direction -> other direction (-> back and forth). Draft slot starts
    ascending, the others descending. `current` is None or (field, 'asc'|'desc')."""
    first = "asc" if field == "Draft slot" else "desc"
    other = "desc" if first == "asc" else "asc"
    if current and current[0] == field:
        return (field, other if current[1] == first else first)
    return (field, first)


def _click_sort(field: str) -> None:
    st.session_state["tl_sort"] = next_sort(st.session_state.get("tl_sort"), field)


def _clear_sort() -> None:
    st.session_state["tl_sort"] = None


def _num(x: float) -> str:
    return f"{x:+.1f}".replace(".0", "") if abs(x) >= 0.05 else "0"


def team_rows(picks: pd.DataFrame) -> list[dict]:
    """One team's picks from an enriched frame, grouped P / IF / OF and ordered by pick."""
    out = [{"pos": r["pos"], "name": r["Name"], "team": str(r.get("Team") or ""), "pick": int(r["Pick Number"]),
            "adp": None if pd.isna(r["adp"]) else float(r["adp"]),
            "diff": None if pd.isna(r["diff"]) else float(r["diff"])} for r in picks.to_dict("records")]
    return sorted(out, key=lambda o: (POS_ORDER.index(o["pos"]), o["pick"]))


def team_html(rows: list[dict]) -> str:
    """Roster table in the template layout: Player | Team | Pick | ADP | +/-, a rule between position groups."""
    esc = html.escape
    th = "padding:6px 8px;font-weight:600;opacity:.75;border-bottom:1px solid rgba(128,128,128,.4);"
    parts = [f'<table style="width:100%;border-collapse:collapse;font-size:14px"><thead><tr>'
             f'<th style="{th}text-align:left">Player</th><th style="{th}text-align:center">Team</th>'
             f'<th style="{th}text-align:center">Pick</th><th style="{th}text-align:center">ADP</th>'
             f'<th style="{th}text-align:center">+/-</th></tr></thead><tbody>']
    prev = None
    for o in rows:
        rule = "border-top:1px solid rgba(128,128,128,.4);" if prev and o["pos"] != prev else ""
        prev = o["pos"]
        bg, fg = TEAM_COLORS.get(o["team"], ("#666666", "#ffffff"))
        d = o["diff"]
        adp_txt = "-" if o["adp"] is None else format(o["adp"], ".1f")
        diff_txt = "" if d is None else _num(d)
        color = "inherit" if d is None or abs(d) < 0.05 else ("#3fb950" if d > 0 else "#f85149")
        td = f"padding:5px 8px;{rule}"
        parts.append(
            f'<tr><td style="{td}"><b style="display:inline-block;width:28px;color:{POS_COLORS[o["pos"]]}">'
            f'{o["pos"]}</b>{esc(o["name"])}</td>'
            f'<td style="{td}text-align:center"><span style="background:{bg};color:{fg};border-radius:11px;'
            f'padding:2px 9px;font-size:12px;font-weight:600">{esc(o["team"] or "?")}</span></td>'
            f'<td style="{td}text-align:center">{o["pick"]}</td>'
            f'<td style="{td}text-align:center">{adp_txt}</td>'
            f'<td style="{td}text-align:center;color:{color}">{diff_txt}</td></tr>')
    parts.append("</tbody></table>")
    return "".join(parts)


# ----------------------------------------------------------------- UI
_LIST_CSS = """<style>
.st-key-tl_teams [data-testid="stRadioOption"] { padding-bottom: 6px; }
.st-key-tl_teams [class*="st-key-tl_sort"] button { padding: 0.25rem 0.3rem; white-space: nowrap; min-width: 0; }
.st-key-tl_teams [class*="st-key-tl_sort"] button p { font-size: 0.85rem; white-space: nowrap; }
.st-key-tl_teams [data-testid="stRadioOption"] > div { align-items: flex-start; }
.st-key-tl_teams [data-testid="stRadioOption"] > div > div:first-child { margin-top: 3px; }
</style>"""


FILTER_KEYS = ("tl_site", "tl_tour", "tl_slot", "tl_stack", "tl_inc", "tl_exc")


def team_lookup(adp: pd.DataFrame, hist: pd.DataFrame) -> None:
    ss = st.session_state
    enriched = enrich(hist, adp)
    summary = team_summary(enriched, getattr(st.context, "timezone", None))
    names = dict(zip(hist["pid"], hist["Name"]))
    overall = hist.groupby("pid")["Draft Entry"].nunique()
    players = sorted(overall.index, key=lambda p: (names[p], p))
    sites = sorted(summary["Site"].unique())
    tours = sorted(t for t in summary["Tournament"].unique() if t)
    slots = sorted(summary["Slot"].unique())
    hitter_teams = sorted(set(enriched.loc[enriched["pos"] != "P", "Team"].dropna()) - {""})
    valid = {"tl_site": sites, "tl_tour": tours, "tl_slot": slots, "tl_stack": hitter_teams,
             "tl_inc": players, "tl_exc": players}
    for k in FILTER_KEYS:  # keep values across page switches, drop ones that no longer exist (new upload)
        ss[k] = [v for v in ss.get(k, []) if v in valid[k]]
    ss["tl_stackmin"] = ss.get("tl_stackmin", 2)

    left, mid, right = st.columns(3, gap="medium")
    with left.container(border=True, height=760):
        st.markdown("**Filters**")
        st.multiselect("Site", sites, key="tl_site", placeholder="All sites")
        st.multiselect("Tournament", tours, key="tl_tour", placeholder="All tournaments")
        st.multiselect("Draft slot", slots, key="tl_slot", placeholder="All slots")
        st.multiselect("Has all of these players", players, key="tl_inc", format_func=names.get,
                       placeholder="Any players")
        st.multiselect("Has none of these players", players, key="tl_exc", format_func=names.get,
                       placeholder="No exclusions")
        c1, c2 = st.columns([2, 1])
        c1.multiselect("Hitter stack of these teams", hitter_teams, key="tl_stack", placeholder="Any stacks")
        c2.number_input("Min hitters", 2, 9, key="tl_stackmin")
    found = filter_teams(enriched, summary, ss["tl_inc"], ss["tl_exc"], ss["tl_site"], ss["tl_tour"], ss["tl_slot"],
                         ss["tl_stack"], ss["tl_stackmin"])
    left.caption(f"{len(found)} of {len(summary)} teams match")

    chosen = None
    with mid.container(border=True, height=760, key="tl_teams"):
        st.html(_LIST_CSS)  # multi-line options: put the radio dot beside the first line
        st.markdown(f"**Teams** ({len(found)})")
        active = ss.get("tl_sort")  # None (off) or (field, 'asc' | 'desc')
        spec = [w for field in SORTS for w in ([5, 1.3] if active and active[0] == field else [5])]
        cols = iter(st.columns(spec, gap="xsmall", vertical_alignment="center"))
        for i, field in enumerate(SORTS):
            on = bool(active) and active[0] == field
            arrow = (" ↓" if active[1] == "desc" else " ↑") if on else ""
            next(cols).button(field + arrow, key=f"tl_sort_{i}", type="primary" if on else "secondary",
                              width="stretch", on_click=_click_sort, args=(field,))
            if on:
                next(cols).button("✕", key=f"tl_sortx_{i}", type="tertiary", on_click=_clear_sort)
        found = sort_teams(found, *(active[0], active[1] == "asc") if active else ("Date", False))
        if found.empty:
            st.info("No teams match these filters.")
        else:
            def label(r):
                lines = [f"**{r['Date']}**  ·  Slot {r['Slot']}  ·  ADP {_num(r['ADP +/-'])}",
                         f":gray[{r['Site']}  ·  {r['Tournament'] or 'Draft'}]"]
                lines.append(f":gray[Start: {r['First picks']}]")
                if r["Stacks"]:
                    lines.append(f":gray[Stacks: {r['Stacks']}]")
                return "  \n".join(lines)
            labels = {r["entry"]: label(r) for r in found.to_dict("records")}
            if ss.get("tl_pick") not in labels:
                ss["tl_pick"] = None  # filtered out (or first visit)
            pick = st.radio("Teams", list(labels), index=None, format_func=labels.get, key="tl_pick",
                            label_visibility="collapsed")
            if pick is not None:
                chosen = found[found["entry"] == pick].iloc[0]

    with right.container(border=True, height=760):
        if chosen is None:
            st.markdown("**Team**")
            st.caption("Click a team in the list to see its roster.")
        else:
            st.markdown(f"**{chosen['Tournament'] or 'Draft'}**")
            st.caption(f"{chosen['Site']} · {chosen['Date']} · slot {chosen['Slot']} · "
                       f"ADP +/- {_num(chosen['ADP +/-'])}")
            if chosen["Stacks"]:
                st.caption(f"Hitter stacks: {chosen['Stacks']}")
            st.html(team_html(team_rows(enriched[enriched["Draft Entry"] == chosen["entry"]])))
