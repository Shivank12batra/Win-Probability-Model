"""Checks for a forecast that updates through the match, beyond one pooled RPS.

    PYTHONPATH=src python3 scripts/live_metrics.py FM-xt-C [more ids]

1. Calibration error (ECE, 10 equal-count bins, mean of home/draw/away) at fixed minutes, with the
   value a perfectly calibrated model of the same size would show by luck.
2. Movement (Augenblick & Rabin 2021): for honest probabilities the squared moves
   add up, on average, to the uncertainty removed. Ratio > 1 = too jumpy, < 1 = too sluggish.
"""
import sys

import numpy as np

from wpm.harness.run import load_predictions

MINUTES = {0: "KO", 3: "15'", 6: "30'", 10: "HT", 13: "60'", 16: "75'", 18: "85'"}
PHASES = {"0-45+": (0, 9), "45-70": (10, 14), "70-90": (15, 18), "stoppage": (19, 19), "all": (0, 19)}
P = ["p_home", "p_draw", "p_away"]


def ece(q, y, bins=10):
    tot = 0.0
    for j in range(3):
        order = np.argsort(q[:, j], kind="stable")
        for idx in np.array_split(order, bins):
            tot += abs(q[idx, j].mean() - y[idx, j].mean()) * len(idx) / len(q)
    return tot / 3


def main(ids):
    rng = np.random.default_rng(0)
    for e in ids:
        d = load_predictions(e).sort_values(["match_id", "window_index"])
        q, y = d[P].to_numpy(), np.eye(3)[d["outcome"].to_numpy().astype(int)]
        w = d["window_index"].to_numpy()
        print(f"\n{e}\n  minute  ECE    by luck")
        for k, name in MINUTES.items():
            a, b = q[w == k], y[w == k]
            u = rng.random((200, len(a), 1))
            luck = [ece(a, np.eye(3)[np.minimum((r > a.cumsum(1)).sum(1), 2)]) for r in u]
            print(f"  {name:6s} {ece(a, b):.4f}  {np.mean(luck):.4f} (95%: {np.percentile(luck, 95):.4f})")
        path = np.concatenate([q.reshape(-1, 20, 3), y.reshape(-1, 20, 3)[:, :1]], axis=1)
        move = ((path[:, 1:] - path[:, :-1]) ** 2).sum(2)
        unc = (path * (1 - path)).sum(2)
        drop = unc[:, :-1] - unc[:, 1:]
        print("  movement / uncertainty removed")
        for name, (a, b) in PHASES.items():
            m, r = move[:, a : b + 1].sum(1), drop[:, a : b + 1].sum(1)
            i = rng.integers(0, len(m), (2000, len(m)))
            boot = m[i].mean(1) / r[i].mean(1)
            print(f"  {name:9s} {m.mean() / r.mean():.3f} [{np.percentile(boot, 2.5):.3f}, {np.percentile(boot, 97.5):.3f}]")


if __name__ == "__main__":
    main(sys.argv[1:] or ["FM-lgb-C", "FM-base-C", "FM-xt-C"])
