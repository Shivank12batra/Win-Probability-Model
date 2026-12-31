# ML protocol

This project follows a fixed sequence. No step is skipped, and no tuning happens
before the baselines and the ablation. The point is to stop ad-hoc reruns and
make every result interpretable.

**Basis.** This is a synthesis of standard applied-ML practice and the project's
own methodology, not a downloaded skill. The main external reference is Google's
*Rules of Machine Learning* (Zinkevich). The ablation and walk-forward rules are
standard evaluation practice. The football-specific choices come from the
KDD/ASA work in `METHODOLOGY.md`.

---

## 1. Data audit

- Coverage, duplicates, schema, target reconciliation.
- Leakage tests: future events must not enter a window row.
- Status: **done** (`reports/backfill_validation.md`).

## 2. EDA before modelling

- Target rate by phase, league and season.
- Missingness by feature.
- **Spearman correlation matrix** and **VIF** for linear redundancy.
- Flag every pair with `|r| > 0.8`; decide keep, drop, or orthogonalise.
- Status: **done for v1.** It found:
  - `score_diff × minutes_remaining` vs `score_diff`: 0.977
  - `elo_diff × fraction_elapsed` vs `elo_diff`: 0.880
  - `shots_for` vs `minute`: 0.812
  - `xg_for` vs `shots_for`: 0.877

## 3. Baselines and ablation are one matrix, not two work items

The additive ladder and the subtractive ablation are the same experiment:

```
state → + Elo → + xG/shots → full
```

Every rung is both a "baseline" and an ablation result.

**Market odds never enter a model.** They are the external benchmark and nothing
else: market-only (static closing probabilities, zero training) is scored on the
same folds. No variant, comparator or side run ever trains on market features.

Status: market-only done (`reports/market_benchmark.md`); ablation matrix done
(`data/processed/ablation_results.csv`); walk-forward done
(`data/processed/walkforward_results.csv`).

## 4. Feature engineering

- Time interactions must be **centered or orthogonalised**:
  `x × (t − mean(t))`, not `x × t`.
- Cumulative features must be checked against `minute`; prefer rate or
  trailing-window versions where the cumulative trend dominates.
- Every new feature group gets a correlation/VIF audit before training.

## 5. Validation

- Walk-forward by season, grouped by match.
- No conclusion from a single holdout.
- Status: single holdout done; walk-forward pending.

## 6. Training

- Fixed config, seed and early stopping on validation Poisson deviance.
- Log: config, git SHA, feature list, metrics, best iteration.
- Status: first run done; experiment log pending.

## 7. Evaluation

- Primary: RPS by 15-minute phase.
- Secondary: Brier, log loss, ECE, reliability diagrams.
- Goal model: Poisson deviance, PIT histogram, calibration slope.
- Slices: league, score state, red-card state, home/away, season phase.
- Uncertainty: cluster bootstrap by match.
- Status: RPS/Brier/log loss/ECE by phase done; calibration, PIT and bootstrap
  pending.

## 8. Attribution

- Grouped ablation (remove a group, retrain, measure ΔRPS/ΔECE).
- Permutation importance on validation.
- SHAP for direction and per-match explanations.
- **Never use LightGBM gain importance for decisions.**
- Status: pending.

## 9. Error analysis

- Worst matches by RPS.
- Late-game calibration.
- Draws and rare states.
- Cold starts (`pre_xg_matches = 0`, if pre-xG is added).
- Status: pending.

## 10. Model card

- Intended use, data, features, metrics, limitations, exclusions.
- Status: pending.

---

## Rules

1. **No tuning before baselines and ablation.** A better RPS from tuning a
   mis-specified model is not progress.
2. **No feature decisions from gain importance.** Use grouped ablation.
3. **No single-holdout claims.** Wait for walk-forward.
4. **Every experiment gets an ID, a config and a report.** No silent overwrites.
5. **Correlation/VIF audit before every new feature group.**
6. **If a feature is an interaction, check its correlation with the main effect.**

---

## References

- Zinkevich, M. *Rules of Machine Learning: Best Practices for ML Engineering.*
  Google, 2018. Rules 2 (metrics), 4 (simple first model), 12–14 (objective,
  metric, interpretability), 29 (train/serve skew), 41 (new sources when
  performance plateaus).
- *Ablation Study in Machine Learning: Purpose and Best Practice.* Leave-one-out
  removal, same splits and seeds, report the mean, and do not hide negative
  results.
- Standard walk-forward / time-aware validation and calibration guidance
  (scikit-learn calibration guide; Brier and ECE).
- Robberechts, Van Haaren, Davis. *A Bayesian Approach to In-Game Win
  Probability in Soccer.* KDD 2019.
- American Soccer Analysis. *We have a new win probability model.* 2021.
