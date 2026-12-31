#!/usr/bin/env python3
"""Compare pre-match priors at kickoff (reset plan, step 5).

Everything is tuned on seasons <= 2022 and scored on 2023-2025. Season 2026 is
dropped at load time. Market probabilities are a benchmark only.

Run: PYTHONPATH=src python3 scripts/prior_eval.py
Writes data/processed/prior_features.parquet and prints the tables used in
reports/prior.md.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, gammaln
from sklearn.linear_model import LogisticRegression, PoissonRegressor

from wpm.config import DATA_DIR
from wpm.eval.metrics import log_loss, ranked_probability_score
from wpm.ratings.elo import _goal_multiplier, elo_three_way
from wpm.ratings.pi import build_pi

PROC = DATA_DIR / "processed"
TUNE = range(2015, 2023)
XG_TUNE = range(2020, 2023)
TEST = [2023, 2024, 2025]


def rps(p, y):
    return ranked_probability_score(p, y).mean()


# ---------------------------------------------------------------- data
def load():
    fd = pd.read_csv(PROC / "football_data" / "matches.csv")
    fd = fd[fd.season <= 2025].dropna(subset=["home_goals", "away_goals"])
    fd = fd.sort_values(["date", "home"], kind="stable").reset_index(drop=True)
    fd["y"] = np.where(fd.home_goals > fd.away_goals, 0, np.where(fd.home_goals == fd.away_goals, 1, 2))
    fd["key"] = fd.home + "|" + fd.away + "|" + fd.date.astype(str)
    return fd


# ---------------------------------------------------------------- Elo
def run_elo(fd, k, ha, margin, regression, entrant):
    """Elo difference (home advantage ``ha`` included).

    Regression is applied when a team's own season changes. ``entrant`` is the rating deficit given to a
    team that was not in the top division the season before.
    """
    ratings, last = {}, {}
    out = np.empty(len(fd))
    first = int(fd.season.iloc[0])
    for i, (s, h, a, hg, ag) in enumerate(zip(*(fd[c].tolist() for c in
                                                ["season", "home", "away", "home_goals", "away_goals"]))):
        for team in (h, a):
            seen = last.get(team)
            if seen != s:
                if seen is None or s - seen > 1:
                    if s > first:
                        ratings[team] = 1500.0 - entrant
                    else:
                        ratings[team] = 1500.0
                else:
                    ratings[team] = 1500.0 + (ratings[team] - 1500.0) * (1 - regression)
                last[team] = s
        diff = ratings[h] + ha - ratings[a]
        out[i] = diff
        actual = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        delta = k * (_goal_multiplier(abs(int(hg - ag))) if margin else 1.0) * (
            actual - 1.0 / (1.0 + 10 ** (-diff / 400.0)))
        ratings[h] += delta
        ratings[a] -= delta
    return out


def davidson(diff, nu):
    return np.column_stack(elo_three_way(diff, nu))


def fit_nu(diff, y):
    rows = np.arange(len(y))
    return minimize_scalar(lambda nu: -np.log(davidson(diff, nu)[rows, y]).mean(),
                           bounds=(0.05, 2.5), method="bounded", options={"xatol": 1e-3}).x


def tune_elo(fd):
    tune = fd.season.isin(TUNE).to_numpy()
    y = fd.y.to_numpy()[tune]
    league = fd.league.to_numpy()[tune]
    leagues = sorted(set(league))
    has = [30, 40, 50, 60, 70, 80, 90, 100]
    best_global = best_league = (np.inf, None)
    for k, margin, reg, entrant in itertools.product(
            [10, 14, 18, 22, 28], [True, False], [0.0, 0.1, 0.2, 0.33], [0, 50, 100, 150]):
        per_ha = []
        for ha in has:
            diff = run_elo(fd, k, ha, margin, reg, entrant)[tune]
            nu = fit_nu(diff, y)
            scores = ranked_probability_score(davidson(diff, nu), y)
            per_ha.append(scores)
            params = dict(k=k, ha=ha, margin=margin, regression=reg, entrant=entrant)
            if scores.mean() < best_global[0]:
                best_global = (scores.mean(), params)
        per_ha = np.array(per_ha)
        choice = {lg: int(np.argmin(per_ha[:, league == lg].sum(axis=1))) for lg in leagues}
        total = sum(per_ha[choice[lg], league == lg].sum() for lg in leagues) / len(y)
        if total < best_league[0]:
            best_league = (total, dict(k=k, ha={lg: has[i] for lg, i in choice.items()},
                                       margin=margin, regression=reg, entrant=entrant))
    return best_global, best_league


def elo_diffs(fd, p):
    if not isinstance(p["ha"], dict):
        return run_elo(fd, p["k"], p["ha"], p["margin"], p["regression"], p["entrant"])
    out = np.empty(len(fd))
    for lg, ha in p["ha"].items():  # leagues never play each other
        mask = (fd.league == lg).to_numpy()
        out[mask] = run_elo(fd[mask], p["k"], ha, p["margin"], p["regression"], p["entrant"])
    return out


# ---------------------------------------------------------------- ordered logit
def ordered_probs(x, theta):
    beta, c1, gap = theta
    away = expit(c1 - beta * x)
    not_home = expit(c1 + np.exp(gap) - beta * x)
    return np.column_stack([1 - not_home, not_home - away, away])


def fit_ordered(x, y, scale):
    rows = np.arange(len(y))
    z = x / scale
    res = minimize(lambda t: -np.log(np.clip(ordered_probs(z, t)[rows, y], 1e-12, 1)).mean(),
                   [1.0, -1.0, 0.0], method="BFGS")
    return lambda new: ordered_probs(new / scale, res.x)


# ---------------------------------------------------------------- goals model
def run_goals(fd, half_life, ridge, entrant, first_season=2015):
    """Time-decayed Poisson attack/defence ratings, refitted per match date.

    Each fit uses only matches strictly before that date. Teams not in the top
    division the previous season are shrunk towards a weaker-than-average prior.
    """
    lam = np.full((len(fd), 2), np.nan)
    days = pd.to_datetime(fd.date).to_numpy().astype("datetime64[D]").astype(int)
    for _, idx in fd.groupby("league").indices.items():
        sub = fd.iloc[idx]
        teams = {t: i for i, t in enumerate(sorted(set(sub.home) | set(sub.away)))}
        n = len(teams)
        h = sub.home.map(teams).to_numpy()
        a = sub.away.map(teams).to_numpy()
        hg, ag = sub.home_goals.to_numpy(), sub.away_goals.to_numpy()
        d, season = days[idx], sub.season.to_numpy()
        members = {s: set(h[season == s]) for s in np.unique(season)}
        theta = np.zeros(2 + 2 * n)  # base, home, attack[n], defence-weakness[n]
        theta[:2] = 0.1, 0.25
        for day in np.unique(d[season >= first_season]):
            today = np.flatnonzero(d == day)
            past = np.flatnonzero((d < day) & (d > day - 6 * half_life))
            w = 0.5 ** ((day - d[past]) / half_life)
            s = season[today[0]]
            new = np.array([t not in members.get(s - 1, members[s]) for t in range(n)])
            mean = np.zeros(2 + 2 * n)
            mean[2:2 + n][new] = -entrant
            mean[2 + n:][new] = entrant
            pen = np.r_[0.0, 0.0, np.full(2 * n, ridge)]
            hp, ap, x, z = h[past], a[past], hg[past], ag[past]
            # damped Newton on the penalised weighted Poisson likelihood. Each
            # row touches four parameters, so the Hessian is built by bincount.
            m, size = len(past), 2 + 2 * n
            base_col, home_col = np.zeros(m, int), np.ones(m, int)
            cols = np.vstack([
                np.column_stack([base_col, home_col, 2 + hp, 2 + n + ap]),
                np.column_stack([base_col, base_col, 2 + ap, 2 + n + hp]),
            ])
            used = np.ones(cols.shape)
            used[m:, 1] = 0  # away goals get no home advantage
            pairs = (cols[:, :, None] * size + cols[:, None, :]).ravel()
            pair_used = (used[:, :, None] * used[:, None, :]).reshape(len(cols), 16)
            goals, weight = np.r_[x, z], np.r_[w, w]
            for _ in range(25):
                mu = np.exp((theta[cols] * used).sum(1))
                grad = np.bincount(cols.ravel(), (used * (weight * (mu - goals))[:, None]).ravel(), size)
                grad += pen * (theta - mean)
                hess = np.bincount(pairs, (pair_used * (weight * mu)[:, None]).ravel(), size * size)
                hess = hess.reshape(size, size) + np.diag(pen + 1e-8)
                step = np.linalg.solve(hess, grad)
                biggest = np.abs(step).max()
                theta -= step * min(1.0, 0.5 / (biggest + 1e-12))
                if biggest < 1e-3:
                    break
            base, home = theta[0], theta[1]
            att, dfn = theta[2:2 + n], theta[2 + n:]
            lam[idx[today], 0] = np.exp(base + home + att[h[today]] + dfn[a[today]])
            lam[idx[today], 1] = np.exp(base + att[a[today]] + dfn[h[today]])
    return lam


def goals_probs(lam, rho, max_goals=12):
    k = np.arange(max_goals)
    pmf = lambda l: np.exp(k * np.log(l[:, None]) - l[:, None] - gammaln(k + 1))
    m = pmf(lam[:, 0])[:, :, None] * pmf(lam[:, 1])[:, None, :]
    lh, la = lam[:, 0], lam[:, 1]
    m[:, 0, 0] *= 1 - lh * la * rho
    m[:, 0, 1] *= 1 + lh * rho
    m[:, 1, 0] *= 1 + la * rho
    m[:, 1, 1] *= 1 - rho
    p = np.column_stack([np.tril(m, -1).sum((1, 2)), np.trace(m, axis1=1, axis2=2),
                         np.triu(m, 1).sum((1, 2))])
    return p / p.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- combiner
def combiner(X, y, season, usable, c):
    """Multinomial logistic. <=2022 rows are leave-one-season-out, later rows
    use the fit on all of 2020-2022."""
    out = np.full((len(y), 3), np.nan)
    fit = np.isin(season, XG_TUNE) & usable
    mean, std = X[fit].mean(0), X[fit].std(0)
    Z = (X - mean) / std
    for held in [*XG_TUNE, None]:
        train = np.isin(season, [s for s in XG_TUNE if s != held]) & usable
        target = season == held if held else season > max(XG_TUNE)
        model = LogisticRegression(C=c, max_iter=2000).fit(Z[train], y[train])
        out[target] = model.predict_proba(Z[target])
    return out


# ---------------------------------------------------------------- main
def main():
    fd = load()
    y, season = fd.y.to_numpy(), fd.season.to_numpy()
    tune = np.isin(season, TUNE)
    probs, diffs, chosen = {}, {}, {}

    base = pd.read_csv(PROC / "football_data" / "elo_matches.csv")
    base["key"] = base.home + "|" + base.away + "|" + base.date.astype(str)
    base = base.set_index("key").loc[fd.key]
    probs["baseline_elo"] = base[["elo_p_home", "elo_p_draw", "elo_p_away"]].to_numpy()

    (g_score, g_params), (l_score, l_params) = tune_elo(fd)
    print(f"elo global HA  tune RPS {g_score:.5f} {g_params}")
    print(f"elo league HA  tune RPS {l_score:.5f} {l_params}")
    for name, params in [("elo_tuned", g_params), ("elo_tuned_leagueHA", l_params)]:
        diff = elo_diffs(fd, params)
        nu = fit_nu(diff[tune], y[tune])
        options = {"davidson": davidson(diff, nu),
                   "ordered_logit": fit_ordered(diff[tune], y[tune], 400)(diff)}
        mapping = min(options, key=lambda m: rps(options[m][tune], y[tune]))
        probs[name], diffs[name] = options[mapping], diff
        chosen[name] = {**params, "mapping": mapping, "nu": round(float(nu), 3)}

    best = (np.inf,)
    for lam_, gamma in itertools.product([0.02, 0.028, 0.035, 0.045, 0.055, 0.07, 0.09, 0.12],
                                         [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]):
        diff = build_pi(fd, lam_, gamma).pi_diff.to_numpy()
        p = fit_ordered(diff[tune], y[tune], 1)(diff)
        score = rps(p[tune], y[tune])
        if score < best[0]:
            best = (score, lam_, gamma, p, diff)
    probs["pi"], diffs["pi"] = best[3], best[4]
    chosen["pi"] = {"lambda": best[1], "gamma": best[2], "mapping": "ordered_logit"}
    print(f"pi tune RPS {best[0]:.5f}")

    best = (np.inf,)
    for half_life, ridge, entrant in itertools.product([270, 390, 540, 730], [3.0, 6.0, 10.0, 15.0], [0.0, 0.15, 0.3]):
        lam_ = run_goals(fd, half_life, ridge, entrant)
        for rho in [0.0, -0.04, -0.08, -0.12]:
            p = goals_probs(lam_[tune], rho)
            score = rps(p, y[tune])
            # RPS barely moves with rho, so ties break on log loss
            key = score + 0.1 * log_loss(p, y[tune]).mean()
            if key < best[0]:
                best = (key, score, half_life, ridge, entrant, rho, lam_)
        print(f"  goals hl={half_life} ridge={ridge} entrant={entrant} done; best RPS {best[1]:.5f}", flush=True)
    _, score, half_life, ridge, entrant, rho, goals_lam = best
    known = ~np.isnan(goals_lam[:, 0])
    p = np.full((len(fd), 3), np.nan)
    p[known] = goals_probs(goals_lam[known], rho)
    probs["goals_dc"] = p
    diffs["goals_dc"] = np.log(goals_lam[:, 0] / goals_lam[:, 1])
    chosen["goals_dc"] = {"half_life_days": half_life, "ridge": ridge, "entrant_prior": entrant, "rho": rho}
    print(f"goals tune RPS {score:.5f}")

    # ---- evaluation frame: FotMob matches, 2020-2025
    fm = pd.read_parquet(PROC / "matches.parquet")
    fm = fm[fm.season.between(2020, 2025)].copy()
    fm["key"] = fm.home + "|" + fm.away + "|" + fm.date.astype(str)
    position = pd.Series(np.arange(len(fd)), index=fd.key)
    missing = ~fm.key.isin(position.index)
    print(f"FotMob matches without a football-data row: {missing.sum()}")
    fm = fm[~missing].reset_index(drop=True)
    row = position.loc[fm.key].to_numpy()

    xg = pd.read_csv(PROC / "pre_xg.csv")
    for side, flag in [("h", True), ("a", False)]:
        part = xg[xg.is_home == flag].set_index("match_id")
        for col in ["attack", "defence"]:
            fm[f"{side}_{col}"] = fm.match_id.map(part[f"pre_xg_{col}"])
    # a handful of awarded / unusable matches have no pre-xG row: treat as level
    print(f"matches without pre-xG: {fm.h_attack.isna().sum()} (usable: {fm.usable[fm.h_attack.isna()].sum()})")
    att = (fm.h_attack - fm.a_attack).fillna(0).to_numpy()
    dfn = (fm.h_defence - fm.a_defence).fillna(0).to_numpy()

    probs = {n: p[row] for n, p in probs.items()}
    diffs = {n: d[row] for n, d in diffs.items()}
    y, season = y[row], season[row]
    cv = np.isin(season, XG_TUNE) & fm.usable.to_numpy()

    rating_names = ["elo_tuned", "elo_tuned_leagueHA", "pi", "goals_dc"]
    best_rating = min(rating_names, key=lambda n: rps(probs[n][cv], y[cv]))
    inputs = {
        "combiner": np.column_stack([diffs[best_rating], att, dfn]),
        "combiner_all": np.column_stack([diffs["elo_tuned_leagueHA"], diffs["pi"], diffs["goals_dc"], att, dfn]),
    }
    for name, X in inputs.items():
        options = {c: combiner(X, y, season, fm.usable.to_numpy(), c) for c in [0.01, 0.03, 0.1, 0.3, 1.0, 10.0]}
        c = min(options, key=lambda c: rps(options[c][cv], y[cv]))
        probs[name] = options[c]
        chosen[name] = {"C": c, "rating_inputs": best_rating if name == "combiner" else "elo+pi+goals"}

    selection = {n: rps(p[cv], y[cv]) for n, p in probs.items()}
    winner = min((n for n in selection if n != "baseline_elo"), key=selection.get)
    print("\nselection RPS 2020-2022 (combiners leave-one-season-out):")
    for n, v in selection.items():
        print(f"  {n:20s} {v:.5f}")
    print(f"winner (chosen on <=2022): {winner}")
    print("chosen:", chosen)

    # ---- test results
    market = fd[["market_p_home", "market_p_draw", "market_p_away"]].to_numpy()[row]
    usable = fm.usable.to_numpy() & np.isin(season, TEST) & ~np.isnan(market).any(axis=1)
    print(f"\ntest matches: {usable.sum()} of {(fm.usable & fm.season.isin(TEST)).sum()} usable")
    probs["market (benchmark)"] = market / market.sum(axis=1, keepdims=True)
    rng = np.random.default_rng(0)
    groups = {str(s): np.flatnonzero(usable & (season == s)) for s in TEST}
    groups["pooled"] = np.flatnonzero(usable)
    draws = {g: rng.integers(0, len(i), (2000, len(i))) for g, i in groups.items()}
    base_scores = ranked_probability_score(probs["baseline_elo"][usable], y[usable])
    base_full = np.zeros(len(y))
    base_full[usable] = base_scores
    print("\n| candidate | season | n | RPS | dRPS vs baseline [95% CI] | log loss |\n|---|---|---|---|---|---|")
    for name, p in probs.items():
        for g, i in groups.items():
            scores = ranked_probability_score(p[i], y[i])
            d = scores - base_full[i]
            ci = np.percentile(d[draws[g]].mean(1), [2.5, 97.5])
            delta = "—" if name == "baseline_elo" else f"{d.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"
            print(f"| {name} | {g} | {len(i)} | {scores.mean():.4f} | {delta} | {log_loss(p[i], y[i]).mean():.4f} |")

    i = groups["pooled"]
    base_rps = base_full[i].mean()
    market_rps = rps(probs["market (benchmark)"][i], y[i])
    print("\ngap to market closed:")
    for name, p in probs.items():
        print(f"  {name:20s} {(base_rps - rps(p[i], y[i])) / (base_rps - market_rps):.0%}")
    d = ranked_probability_score(probs[winner][i], y[i]) - ranked_probability_score(probs[best_rating][i], y[i])
    print(f"{winner} - {best_rating}: {d.mean():+.5f} CI {np.percentile(d[draws['pooled']].mean(1), [2.5, 97.5])}")

    print("\ncalibration (pooled test): mean predicted / observed (n)")
    edges = {0: [0, .2, .35, .5, .65, 1], 1: [0, .18, .22, .26, .30, 1], 2: [0, .15, .25, .35, .5, 1]}
    for name in dict.fromkeys(["baseline_elo", best_rating, winner, "market (benchmark)"]):
        for c, label in enumerate(["home", "draw", "away"]):
            pc, obs = probs[name][i, c], y[i] == c
            cells = []
            for lo, hi in zip(edges[c][:-1], edges[c][1:]):
                m = (pc >= lo) & (pc < hi)
                if m.any():
                    cells.append(f"[{lo},{hi}) {pc[m].mean():.3f}/{obs[m].mean():.3f} ({m.sum()})")
            print(f"  {name:20s} {label}: all {pc.mean():.3f}/{obs.mean():.3f} | " + " | ".join(cells))

    # ---- output for the in-play model
    final = probs[winner]
    if winner == "goals_dc":
        xg_home, xg_away = goals_lam[row, 0], goals_lam[row, 1]
        rating_diff = diffs[winner]
    else:
        if winner.startswith("combiner"):
            score = np.log(final[:, 0] / final[:, 2])  # the winner's own rating scale
        else:
            score = diffs[winner]
        rating_diff = score
        goals = []
        for col in ["goals_home", "goals_away"]:
            model = PoissonRegressor(alpha=0.0, tol=1e-8, max_iter=1000)
            model.fit(score[cv][:, None], fm[col].to_numpy()[cv])
            goals.append(model.predict(score[:, None]))
            print(f"poisson {col}: intercept {model.intercept_:.4f} slope {model.coef_[0]:.4f}")
        xg_home, xg_away = goals
    out = pd.DataFrame({
        "match_id": fm.match_id, "season": fm.season,
        "prior_p_home": final[:, 0], "prior_p_draw": final[:, 1], "prior_p_away": final[:, 2],
        "prior_xg_home": xg_home, "prior_xg_away": xg_away, "rating_diff": rating_diff,
        # Dixon-Coles attack/defence expectations, exported whatever the winner,
        # because they vary in total goals (the Elo-derived ones barely do).
        "dc_xg_home": goals_lam[row, 0], "dc_xg_away": goals_lam[row, 1],
    })
    missing_dc = out["dc_xg_home"].isna() | out["dc_xg_away"].isna()
    print(f"matches without a Dixon-Coles expectation: {int(missing_dc.sum())} (filled with the Elo-derived values)")
    out.loc[missing_dc, "dc_xg_home"] = out.loc[missing_dc, "prior_xg_home"]
    out.loc[missing_dc, "dc_xg_away"] = out.loc[missing_dc, "prior_xg_away"]
    assert out.notna().all().all() and out.match_id.is_unique
    out.to_parquet(PROC / "prior_features.parquet", index=False)
    print(f"wrote prior_features.parquet: {len(out)} rows")


if __name__ == "__main__":
    main()
