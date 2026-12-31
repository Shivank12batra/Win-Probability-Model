#!/usr/bin/env python3
"""Paired match-bootstrap comparison of two stored experiments (B against A).

    python3 scripts/compare.py ladder-state ladder-elo
"""

from __future__ import annotations

import sys

from wpm.harness.run import compare


def main() -> None:
    a, b = sys.argv[1], sys.argv[2]
    result = compare(a, b)
    print(f"{b} vs {a}  (dRPS < 0 means {b} is better)")
    rows = [("pooled", result["pooled"])] + list(result["by_phase"].items())
    for name, r in rows:
        print(f"  {name:>7}  dRPS {r['d_rps']:+.5f}  95% CI [{r['lo']:+.5f}, {r['hi']:+.5f}]  matches {r['n_matches']}")
    print(f"  d class-wise ECE {result['d_ece']:+.4f}")
    print(f"  verdict: {result['verdict']}")


if __name__ == "__main__":
    main()
