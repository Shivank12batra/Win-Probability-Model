"""Score the final models at fixed match minutes instead of one pooled number.

Baseline "score + clock" = how often home/draw/away followed from the same goal
difference at the same minute in the training seasons (2020..test-2), smoothed.
Read-only: uses saved test predictions, never season 2026.
"""
import numpy as np
import pandas as pd

MINUTES = {0: "Kickoff", 3: "15'", 6: "30'", 10: "Half time", 13: "60'", 16: "75'", 18: "85'"}
K = ["match_id", "window_index"]
P = ["p_home", "p_draw", "p_away"]
RUNS = {"lgb": "FM-lgb-C", "base": "FM-base-C", "xt": "FM-xt-C"}  # the last is the model being judged


def rps(p, o):
    y = np.eye(3)[o]
    return ((np.cumsum(p, 1) - np.cumsum(y, 1))[:, :2] ** 2).sum(1) / 2


def boot(x, rng, n=4000):
    x = np.asarray(x)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def load():
    d = pd.read_parquet("data/processed/model_dataset.parquet",
                        filters=[("season", "<", 2026), ("is_home", "==", True)])
    d["outcome"] = np.select([d.final_goals_for > d.final_goals_against,
                              d.final_goals_for == d.final_goals_against], [0, 1], 2)
    d["sd"] = d.score_diff.clip(-3, 3).astype(int)
    base = []
    for test in (2023, 2024, 2025):
        tr = d[d.season <= test - 2]
        c = (tr.groupby(["window_index", "sd", "outcome"]).size().unstack(fill_value=0)
             .reindex(columns=[0, 1, 2], fill_value=0) + 0.5)
        c = c.div(c.sum(1), axis=0)
        # a lead never seen that early in training borrows the next minute it was seen
        c = c.reindex(pd.MultiIndex.from_product([range(20), range(-3, 4)], names=c.index.names))
        c = c.groupby("sd").bfill()
        c.columns = P
        base.append(d[d.season == test][K + ["sd"]].merge(c.reset_index(), on=["window_index", "sd"], how="left"))
    base = pd.concat(base)
    out = {"clock": base[K + P]}
    for n, r in RUNS.items():
        out[n] = pd.read_parquet(f"experiments/{r}/predictions.parquet")
    m = out["xt"][K + ["season", "outcome"]].merge(d[K + ["sd", "outcome"]], on=K, suffixes=("", "_chk"))
    assert (m.outcome == m.outcome_chk).all() and len(m) == len(out["xt"])
    for n, p in out.items():
        q = m[K].merge(p, on=K, how="left")[P].to_numpy()
        assert np.isfinite(q).all()
        m[f"rps_{n}"] = rps(q, m.outcome.to_numpy())
        for j, c in enumerate(P):
            m[f"{c}_{n}"] = q[:, j]
    return m


def main():
    m, rng = load(), np.random.default_rng(0)
    for label, sel in (("ALL", m.sd.abs() <= 3), ("CLOSE (within one goal)", m.sd.abs() <= 1)):
        print(f"\n== {label}")
        for w, name in MINUTES.items():
            g = m[sel & (m.window_index == w)]
            s = " ".join(f"{n} {g[f'rps_{n}'].mean():.4f}" for n in ("clock", "lgb", "base", "xt"))
            dd = {n: boot(g.rps_xt - g[f"rps_{n}"], rng) for n in ("clock", "lgb", "base")}
            t = " ".join(f"vs {n} {a:+.4f}[{b:+.4f},{c:+.4f}]" for n, (a, b, c) in dd.items())
            q = g[[f"{c}_xt" for c in P]].to_numpy()
            top, hit = q.max(1), q.argmax(1) == g.outcome
            print(f"{name:9s} n={len(g)} {s} | {t} | top pick said {top.mean():.3f} right {hit.mean():.3f}"
                  f" | draw said {q[:, 1].mean():.3f} was {(g.outcome == 1).mean():.3f}")
    print("\n== one-goal leaders: said vs won; level: favourite said vs won")
    for w, name in MINUTES.items():
        g = m[(m.window_index == w) & (m.sd.abs() == 1)]
        if len(g):
            p = np.where(g.sd > 0, g.p_home_xt, g.p_away_xt)
            won = np.where(g.sd > 0, g.outcome == 0, g.outcome == 2)
            d, lo, hi = boot(p - won, rng)
            print(f"{name:9s} lead1 n={len(g)} said {p.mean():.3f} won {won.mean():.3f} gap {d:+.3f}[{lo:+.3f},{hi:+.3f}]", end=" ")
        g = m[(m.window_index == w) & (m.sd == 0)]
        h = g.p_home_xt >= g.p_away_xt
        p, won = np.where(h, g.p_home_xt, g.p_away_xt), np.where(h, g.outcome == 0, g.outcome == 2)
        d, lo, hi = boot(p - won, rng)
        print(f"{name:9s} level n={len(g)} fav said {p.mean():.3f} won {won.mean():.3f} gap {d:+.3f}[{lo:+.3f},{hi:+.3f}]")


if __name__ == "__main__":
    main()
