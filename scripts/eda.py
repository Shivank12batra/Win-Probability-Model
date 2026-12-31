#!/usr/bin/env python3
"""RESET_PLAN Step 2b: EDA on the fixed-grid windows. Writes reports/eda.md.

Anything touching goals uses seasons 2020-2022 only. Non-target distributions
use 2020-2025. Season 2026 is never loaded.

  PYTHONPATH=src python3 scripts/eda.py
"""
from __future__ import annotations

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, chi2

from wpm.features.clock import announced_added_from_events
from wpm.ingest.fotmob import FotMob

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "fotmob"
OUT = ROOT / "reports" / "eda.md"
TRAIN = [2020, 2021, 2022]
PHASES = ["0-15", "15-30", "30-45+", "45-60", "60-75", "75-90+"]
STATES = ["<=-2", "-1", "0", "+1", ">=+2"]


# ------------------------------------------------------------------ helpers
def pois(k, n):
    """Rate k/n with exact Poisson 95% interval."""
    lo = chi2.ppf(0.025, 2 * k) / 2 if k else 0.0
    hi = chi2.ppf(0.975, 2 * k + 2) / 2
    return k / n, lo / n, hi / n


def rate(k, n, d=4):
    r, lo, hi = pois(k, n)
    return f"{r:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def prop(k, n):
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return f"{100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def table(header, rows):
    out = ["| " + " | ".join(str(h) for h in header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# --------------------------------------------------------------- raw payloads
def read_raw(job):
    match_id, season = job
    with gzip.open(RAW / str(match_id) / "details.json.gz", "rt") as f:
        d = json.load(f)
    halfs = d["header"]["status"].get("halfs") or {}

    def length(a, b):
        try:
            fmt = "%d.%m.%Y %H:%M:%S"
            x = (datetime.strptime(halfs[b], fmt) - datetime.strptime(halfs[a], fmt)).total_seconds() / 60
        except (KeyError, ValueError):
            return np.nan
        return x - 45 if 44 <= x <= 75 else np.nan  # else a broken timestamp

    client = FotMob()
    ann = announced_added_from_events(client.events_from_details(d))
    events = d["content"]["matchFacts"]["events"]["events"]
    shots = (d["content"].get("shotmap") or {}).get("shots") or []
    row = dict(
        match_id=match_id, season=season,
        ann1=ann[1], ann2=ann[2],
        act1=length("firstHalfStarted", "firstHalfEnded"),
        act2=length("secondHalfStarted", "secondHalfEnded"),
        corrupt=sum(e["type"] == "AddedTime" and (e.get("minutesAddedInput") or 0) > 25 for e in events),
        shots=len(shots),
        shots_no_xg=sum(s.get("expectedGoals") is None for s in shots),
        own_shots=sum(bool(s.get("isOwnGoal")) for s in shots),
        subs=sum(e["type"] == "Substitution" for e in events),
        subs46=sum(e["type"] == "Substitution" and e.get("time") == 46 and not e.get("overloadTime") for e in events),
        goals=[], own_team=[], max_over1=0,
    )
    if season in TRAIN:  # outcome-bearing detail: training seasons only
        for e in events:
            if e.get("time") == 45:
                row["max_over1"] = max(row["max_over1"], e.get("overloadTime") or 0)
            if e["type"] == "Goal":
                row["goals"].append((e.get("time"), e.get("overloadTime") or 0))
        home_id = (d["general"].get("homeTeam") or {}).get("id")
        own_events = [(e["time"], e["isHome"]) for e in events if e["type"] == "Goal" and e.get("ownGoal")]
        for s in shots:
            if s.get("isOwnGoal"):
                for minute, is_home in own_events:
                    if minute == s.get("min"):
                        row["own_team"].append((s.get("teamId") == home_id) == bool(is_home))
                        break
    return row


def load():
    matches = pd.read_parquet(PROC / "matches.parquet")
    matches = matches[(matches.season <= 2025) & matches.usable & ~matches.awarded]
    windows = pd.read_parquet(PROC / "windows.parquet").drop(columns="league")
    windows = windows.merge(matches[["match_id", "season", "league", "home", "away", "date"]], on="match_id")
    with ProcessPoolExecutor(8) as pool:
        raw = pd.DataFrame(pool.map(read_raw, zip(matches.match_id, matches.season), chunksize=50))
    raw = raw.merge(matches[["match_id", "league"]], on="match_id")
    return matches, windows, raw


# -------------------------------------------------------------------- checks
def check1(tr, raw):
    g = tr.groupby("window_index").agg(n=("target_goals", "size"), k=("target_goals", "sum"), e=("exposure_minutes", "sum"))
    rows = [[i, int(r.n), int(r.k), rate(r.k, r.n), f"{r.e / r.n:.2f}", rate(r.k * 5, r.e)] for i, r in g.iterrows()]
    goals = [x for gl in raw[raw.season.isin(TRAIN)].goals for x in gl]
    n = raw.season.isin(TRAIN).sum()

    def minute(m, over=0):
        return sum(t == m and o == over for t, o in goals)

    mins = [[m, minute(m), rate(minute(m), n)] for m in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 43, 44, 45, 46, 47, 48, 49, 50, 88, 89, 90]]
    over = [[h, sum(t == h and o > 0 for t, o in goals), minute(h)] for h in (45, 90)]
    return (table(["window", "team-windows", "goals", "goals / team-window", "mean exposure", "goals per 5 exposure-min"], rows),
            table(["FotMob minute (no added time)", "goals", "goals per match"], mins),
            table(["half end", "goals tagged m+x", "goals tagged exactly m"], over), g)


def check2(tr, raw):
    r = raw[raw.season.isin(TRAIN)]
    w9 = tr[tr.window_index.isin([9, 19])].groupby(["match_id", "window_index"]).target_goals.sum()
    rows = []
    for half, idx in ((1, 9), (2, 19)):
        a, act = r[f"ann{half}"], r[f"act{half}"]
        groups = [("missing", a.isna())] + [(f"announced {v}", a == v) for v in (1, 2, 3)] + [("announced 4+", a >= 4), ("all announced", a.notna())]
        for name, mask in groups:
            s = r[mask]
            if not len(s):
                continue
            x = s[f"act{half}"].dropna()
            k = int(w9.reindex(pd.MultiIndex.from_product([s.match_id, [idx]])).sum())
            rows.append([half, name, len(s), len(x), f"{x.mean():.2f}", f"{x.median():.2f}",
                         f"{x.quantile(.1):.2f} to {x.quantile(.9):.2f}", rate(k, len(s))])
    bys = []
    for s, g in raw.groupby("season"):
        bys.append([s, len(g), prop(int(g.ann1.isna().sum()), len(g)), prop(int(g.ann2.isna().sum()), len(g)),
                    f"{g[g.ann1.isna()].act1.mean():.2f}", f"{g[g.ann1.notna()].act1.mean():.2f}"])
    miss = r[r.ann1.isna()]
    ev = prop(int((miss.max_over1 > 0).sum()), len(miss))
    return (table(["half", "group", "matches", "with timestamps", "actual stoppage mean (min)", "median", "p10-p90", "stoppage goals per match"], rows),
            table(["season", "matches", "1st half missing", "2nd half missing", "actual 1st stoppage if missing", "if announced"], bys), ev)


def check3(tr, raw):
    r = raw[raw.season.isin(TRAIN)]
    rows, rates = [], []
    for half, idx in ((1, 9), (2, 19)):
        s = r.dropna(subset=[f"ann{half}", f"act{half}"])
        diff = s[f"act{half}"] - s[f"ann{half}"]
        rows.append([half, len(s), f"{s[f'ann{half}'].mean():.2f}", f"{s[f'act{half}'].mean():.2f}",
                     f"{diff.mean():.2f} ± {1.96 * diff.std() / np.sqrt(len(s)):.2f}", f"{diff.median():.2f}",
                     f"{s[f'act{half}'].sum() / s[f'ann{half}'].sum():.2f}"])
        t = r.dropna(subset=[f"act{half}"])
        w = tr[(tr.window_index == idx) & tr.match_id.isin(t.match_id)]
        k = int(w.target_goals.sum())
        ref = tr[tr.window_index.isin([6, 7, 8] if half == 1 else [16, 17, 18])]
        rates.append([half, len(t), k, rate(k * 5, w.exposure_minutes.sum()), rate(k * 5, 2 * t[f"act{half}"].clip(lower=0).sum()),
                      rate(ref.target_goals.sum(), len(ref))])
    return (table(["half", "matches", "announced mean", "actual mean", "actual - announced, mean ± 95%", "median", "actual / announced"], rows),
            table(["half", "matches", "team-goals", "per 5 announced min", "per 5 actual min", "last 15' of regular time, per 5 min"], rates))


def add_state(tr):
    t = tr.copy()
    t["phase"] = pd.cut(t.window_index, [-1, 2, 5, 9, 12, 15, 19], labels=PHASES)
    t["state"] = pd.cut(t.score_diff, [-99, -2, -1, 0, 1, 99], labels=STATES)
    t["red"] = np.sign(t.red_diff)
    # Strength-adjusted expectation: window x home x pre-match Elo quintile.
    elo = pd.read_csv(PROC / "football_data" / "elo_matches.csv")
    t["date"] = t.date.astype(str)
    elo["date"] = elo.date.astype(str)
    t = t.merge(elo[["home", "away", "date", "elo_diff_pre"]], on=["home", "away", "date"], how="left", suffixes=("", "_e")) \
        if "home" in t else t
    t["elo_diff"] = np.where(t.is_home, t.elo_diff_pre, -t.elo_diff_pre)
    t["elo_q"] = pd.qcut(t.elo_diff, 5, labels=False)
    t["expected"] = t.groupby(["window_index", "is_home", "elo_q"], dropna=False).target_goals.transform("mean")
    return t


def cells(t, by, levels, names):
    raw_rows, adj_rows = [], []
    for level, name in zip(levels, names):
        a, b = [name], [name]
        for p in PHASES + [None]:
            s = t[(t[by] == level) & ((t.phase == p) if p else True)]
            if not len(s):
                a.append("-"); b.append("-"); continue
            k = int(s.target_goals.sum())
            a.append(f"{rate(k, len(s), 3)} n={len(s)}")
            r, lo, hi = pois(k, s.expected.sum())
            b.append(f"{r:.2f} [{lo:.2f}, {hi:.2f}]")
        raw_rows.append(a); adj_rows.append(b)
    head = [by] + PHASES + ["all"]
    return table(head, raw_rows), table(head, adj_rows)


def check4(tr):
    t = add_state(tr)
    out = dict(
        state=cells(t, "state", STATES, STATES),
        red=cells(t, "red", [-1, 0, 1], ["-1 (a man down)", "0", "+1 (a man up)"]),
        home=cells(t, "is_home", [True, False], ["home", "away"]),
    )
    return out, t.elo_diff.isna().mean()


def check5(tr, raw):
    out = []
    for col, label in (("ann1", "1st-half announced"), ("ann2", "2nd-half announced"), ("act1", "1st-half actual"), ("act2", "2nd-half actual")):
        rows = []
        for lg in sorted(raw.league.unique()) + ["ALL"]:
            s = raw if lg == "ALL" else raw[raw.league == lg]
            rows.append([lg] + [f"{x[col].mean():.2f} (n={x[col].count()})" for _, x in s.groupby("season")])
        out.append(f"**{label}, mean minutes**\n\n" + table(["league"] + sorted(raw.season.unique().tolist()), rows))
    dist = []
    for s, g in raw.groupby("season"):
        a = g.ann2.dropna()
        dist.append([s, len(a), f"{a.median():.0f}", f"{a.quantile(.9):.0f}", prop(int((a >= 6).sum()), len(a)), prop(int((a >= 8).sum()), len(a))])
    out.append("**2nd-half announcement distribution**\n\n" + table(["season", "n", "median", "p90", ">= 6 min", ">= 8 min"], dist))
    leagues = sorted(tr.league.unique())
    rows = []
    for i in list(range(20)) + ["all"]:
        s = tr if i == "all" else tr[tr.window_index == i]
        rows.append([i] + [rate(int(x.target_goals.sum()), len(x), 3) for _, x in s.groupby("league")])
    n = [f"{lg} ({tr[tr.league == lg].match_id.nunique()} matches)" for lg in leagues]
    return "\n\n".join(out), table(["window"] + n, rows)


SOURCE = {
    # column: (live source, train/serve note)
    "match_id": ("fixture id", "identifier"), "window_index": ("live clock + period", "same grid (clock.py)"),
    "window_start": ("derived", "duplicate clock"), "window_end": ("derived", "uses announced time; not a model input"),
    "team": ("fixture", "identifier"), "opponent": ("fixture", "identifier"), "is_home": ("fixture", "same"),
    "minute": ("derived", "dropped by plan"), "period": ("Half events", "same"), "in_stoppage": ("derived", "same"),
    "announced_added": ("AddedTime event", "same, if the live feed has published it when window 9/19 starts (not verified)"),
    "announced_missing": ("derived", "live: also 1 while the announcement is late"),
    "exposure_minutes": ("announced added time", "exposure/offset, announced not actual"),
    "minutes_remaining": ("derived", "same function; constants from 2020-22"),
    "score_diff": ("Goal events", "live VAR can reverse a goal"), "total_goals": ("Goal events", "as score_diff"),
    "goals_for": ("Goal events", "as score_diff"), "goals_against": ("Goal events", "as score_diff"),
    "half_time_score_diff": ("Goal events", "NaN in first half by design"),
    "time_since_last_goal": ("Goal events", "1st-half stoppage capped at 45'; live code must use event_clock"),
    "red_diff": ("Card events", "same"), "red_minutes_elapsed": ("Card events", "NaN when no red, by design"),
    "yellow_diff": ("Card events", "second yellow (YellowRed) counts as red only"),
    "subs_made_diff": ("Substitution events", "half-time subs stamped 46': absent at window 10 in training, visible live"),
    "xg_for": ("shotmap", "live xG can lag or be revised; null xG silently 0"), "xg_against": ("shotmap", "as xg_for"),
    "xg_diff": ("shotmap", "as xg_for"), "xg_overperformance": ("shotmap + goals", "own goals add goals without xG"),
    "shots_for": ("shotmap", "includes own-goal entries"), "shots_against": ("shotmap", "as shots_for"),
    "xg_window": ("shotmap", "previous two windows by index; spans stoppage window at 10-11"),
    "target_goals": ("target", "not a feature"),
}


def check6(w, raw):
    cols = pd.read_parquet(PROC / "windows.parquet").columns
    doc = (ROOT / "docs" / "FEATURE_AVAILABILITY.md").read_text()
    rows = []
    for c in cols:
        src, note = SOURCE.get(c, ("?", "not reviewed"))
        miss = f"{100 * w[c].isna().mean():.1f}%" if c in w else "-"
        rows.append([c, "yes" if f"`{c}`" in doc else "no", src, miss, note])
    seas = []
    for s, g in raw.groupby("season"):
        seas.append([s, len(g), int((g.shots == 0).sum()), prop(int(g.shots_no_xg.sum()), int(g.shots.sum())),
                     int(g.own_shots.sum()), prop(int(g.subs46.sum()), int(g.subs.sum())), prop(int((g.subs46 > 0).sum()), len(g))])
    own = [x for l in raw.own_team for x in l]
    return (table(["column", "named in FEATURE_AVAILABILITY.md", "live source", "NaN rate 2020-25", "train vs serve"], rows),
            table(["season", "matches", "matches with no shots", "shots with null xG", "own-goal shot entries", "subs stamped 46'", "matches with a 46' sub"], seas),
            (sum(own), len(own)))


def check7(tr):
    cols = [c for c in pd.read_parquet(PROC / "windows.parquet").columns
            if c in tr and pd.api.types.is_numeric_dtype(tr[c]) and c not in ("match_id", "target_goals")]
    c = tr[cols].astype(float).corr(method="spearman")
    pairs = [(a, b, c.loc[a, b]) for i, a in enumerate(cols) for b in cols[i + 1:] if abs(c.loc[a, b]) > 0.8]
    n = {col: tr[col].notna() for col in cols}
    return table(["feature a", "feature b", "Spearman r", "rows"],
                 [[a, b, f"{r:+.3f}", int((n[a] & n[b]).sum())] for a, b, r in sorted(pairs, key=lambda x: -abs(x[2]))])


def main():
    matches, w, raw = load()
    tr = w[w.season.isin(TRAIN)]
    t1, tmin, tover, _ = check1(tr, raw)
    t2, t2s, ev = check2(tr, raw)
    t3a, t3b = check3(tr, raw)
    s4, elo_missing = check4(tr)
    t5, t5l = check5(tr, raw)
    t6, t6s, own = check6(w, raw)
    t7 = check7(tr)
    n_tr, n_all = tr.match_id.nunique(), len(matches)
    body = f"""## 1. Target sanity ({n_tr} matches, 2020-2022)

{t1}

Goals by FotMob minute (raw events):

{tmin}

{tover}

{{N1}}

## 2. Missing announcements (2020-2022; actual = half length from timestamps minus 45)

{t2}

Missingness by season (no goal data, 2020-2025):

{t2s}

Missing-first-half matches with any event stamped 45+x (2020-2022): {ev}.

{{N2}}

## 3. Announced vs actual stoppage (2020-2022)

{t3a}

{t3b}

{{N3}}

## 4. State response (2020-2022)

Each cell: goals per team-window [95% Poisson], n team-windows. The second table of each pair is observed / expected,
where expected is the mean rate for the same window, venue and pre-match Elo quintile (Elo missing: {100 * elo_missing:.1f}%).
Intervals ignore within-match clustering and the uncertainty of the expectation.

### Score difference x phase
{s4['state'][0]}

Observed / expected:

{s4['state'][1]}

### Red-card difference x phase
{s4['red'][0]}

Observed / expected:

{s4['red'][1]}

### Home vs away
{s4['home'][0]}

Observed / expected (venue is part of the expectation, so this is 1.00 by construction and omitted).

{{N4}}

## 5. Drift

Added time, 2020-2025 ({n_all} matches):

{t5}

Goals per team-window by league, 2020-2022:

{t5l}

{{N5}}

## 6. Availability

{t6}

{t6s}

Own-goal shot entries whose teamId is the side credited with the goal (2020-2022): {own[0]} of {own[1]}.

{{N6}}

## 7. Redundancy (Spearman, 2020-2022 rows)

{t7}

{{N7}}
"""
    notes_path = ROOT / "reports" / "eda.md"
    for key, text in NOTES.items():
        body = body.replace("{" + key + "}", text)
    notes_path.write_text(HEAD + "\n" + body + "\n" + TAIL)
    print(f"wrote {OUT}")


# Written conclusions (reviewed against the tables above for this data build).
HEAD = "# EDA on the fixed grid (RESET_PLAN Step 2b)\n"
NOTES = {f"N{i}": "" for i in range(1, 8)}
TAIL = ""


if __name__ == "__main__":
    main()
