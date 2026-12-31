# Goal recency, automatic redundancy pruning, and other model families

## Pre-registration (2026-12-23, written before any of these models were run)

Baseline for everything: `S-champ-C` (state+tuned, recursive projection C, full
frame, folds 2023/2024/2025, seeds 0/1/2). Adoption rule unchanged: the 95%
paired match-bootstrap interval of dRPS entirely below 0 and dECE <= +0.002.

### 1. Goal recency (primary)

Question: once the score, clock, red cards and strength are known, does *how
recently each team scored* help?

Two columns per row, from that team's point of view:

- `own_goal_age`: windows since this team last scored
- `opp_goal_age`: windows since the opponent last scored

Values: 1 = in the previous window, 2 = the one before, 3 = the one before
that, 4 = longer ago or never. "Never" needs no code of its own because the
score already says so. Two columns rather than one match-wide "time since last
goal" so the model knows *who* scored; the match-wide version is their minimum.
Coarse steps because the recursion only knows which window a simulated goal
fell in, so training and forecasting see exactly the same definition.

Projection: ages are part of the recursion's state. After each window a team
that scored goes to age 1, otherwise its age goes up by one (cap 4). Freezing
the ages would repeat the frozen-evidence bug from the first xT run.

Run: `GR-recency-C` (state+tuned+recency). Secondary: next-window deviance.

### 2. Automatic redundancy pruning

`wpm.harness.prune` picks columns on 2020-2021 only (inside every fold's
training data): go through candidates from strongest to weakest link with goals
per minute; reject a column if |Spearman| > 0.9 with a kept one, or kept
columns explain > 90% of it linearly (VIF > 10), or a single kept column fully
determines it. Then test the shorter list.

Run: `GR-pruned-C`. This is a simplification, so the bar is "not worse":
accept if the upper end of the dRPS interval is < +0.0002 and dECE <= +0.002.

### 3. Other model families (exploratory)

Same 9 columns, folds and projection C; only the rate model changes.

- `GR-glm-C`: Poisson regression with hand-made time and interaction terms (seed 0; deterministic)
- `GR-rf-C`: random forest with a Poisson split rule (seed 0)

Settings fixed in advance, no tuning; a loss means "not better out of the box".

Pruner output on 2020-2021 (before any run): keeps `window_index, is_home,
score_diff, goals_for, red_diff, tuned_rating_diff`; drops `minutes_remaining`
(Spearman -1.00 with window_index), `in_stoppage` (determined by window_index),
`goals_against` (exactly goals_for - score_diff).

## Combined run (added 2026-12-23, after seeing the four results below)

Recency passed the adoption rule and the pruned list passed its "not worse"
bar, each on its own. `GR-pruned-recency-C` (pruned+recency) is run to check
they hold together: it replaces `GR-recency-C` if the upper end of its dRPS
interval against `GR-recency-C` is < +0.0002 and dECE <= +0.002; otherwise
`GR-recency-C` is the champion.

## Results

`GR-champ-C` (the champion rerun with today's code) reproduces `S-champ-C`
exactly (max probability difference 0). Getting there needed a fix: `_slim` carried xT
columns even for models that never use them, so matches without xT stopped the
plain champion. Evidence columns are now kept only for models that read them.

| run | RPS | kickoff | dRPS vs champion [95% CI] | dECE | outcome |
|---|---|---|---|---|---|
| S-champ-C | 0.14290 | 0.1993 | | | baseline |
| **GR-recency-C** | 0.14282 | 0.1993 | **-0.00009 [-0.00015, -0.00003]** | -0.0008 | **adopt** |
| GR-pruned-C | 0.14297 | 0.1994 | +0.00006 [-0.00004, +0.00017] | -0.0007 | not worse: accept |
| GR-glm-C (exploratory) | 0.14266 | 0.1988 | -0.00024 [-0.00050, +0.00002] | +0.0006 | not adopted |
| GR-rf-C (exploratory, 1 seed) | 0.14318 | 0.1996 | +0.00028 [+0.00007, +0.00048] | +0.0008 | worse |

**Goal recency.** Clear but tiny (0.06% of RPS), better in all three seasons.
Next-window deviance -0.00008 [-0.00019, +0.00004], not clear on its own. The
effect: in the window after a goal both teams score less than the old champion
expected (scorers 0.91x, conceders 0.89x, against 0.97x overall). No sign that a
team is more vulnerable just after scoring. Cost: 17x slower to forecast
(16 age states), 4356 s vs 255 s for the full experiment.

**Pruning.** Three of nine columns carry nothing. Dropping them does no harm.

**Model families.** The hand-built Poisson formula has the best RPS of the four
new runs and the best draw rate (25.0% predicted vs 25.6% observed; champion
24.5%), with its gain before half time. Its interval just touches 0, so it is
not adopted. The LightGBM settings were never tuned, nor were the GLM's or
forest's, and XGBoost / CatBoost / neural nets were not tried. So "LightGBM is
the best family" is not established.

### Combined run result

`GR-pruned-recency-C`: RPS 0.14291. Against `GR-recency-C` +0.00010 [-0.00002,
+0.00022], dECE -0.0007: the upper end just misses the +0.0002 bar, so the
pruned list is **not** combined with recency. Against `S-champ-C` it is level
(+0.00001 [-0.00011, +0.00014]). By the rule the champion is `GR-recency-C` with all nine
base columns. Read it as provisional: the recency gain (0.00009) is no larger than
what swapping three redundant columns does, so it is within the size of
effects that come from model setup alone.
