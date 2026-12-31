"""Fixed settings shared by every experiment. Change only with a written reason."""

from __future__ import annotations

# Season codes: 2020 = 2020/21. 2026 (2026/27) is SEALED: never load it for
# development; it is touched once, to confirm the final champion.
SEALED_SEASON = 2026
TEST_SEASONS = (2023, 2024, 2025)
FIRST_SEASON = 2020


def fold(test_season: int) -> dict:
    """Walk-forward fold: train on everything before the validation season,
    early-stop on the season before the test season, score on the test season."""
    if test_season not in TEST_SEASONS:
        raise ValueError(f"{test_season} is not a development test season")
    return {
        "train": list(range(FIRST_SEASON, test_season - 1)),
        "valid": [test_season - 1],
        "test": [test_season],
    }


SEEDS = (0, 1, 2)

LGB_PARAMS = {
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 200,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "n_estimators": 3000,
    "verbose": -1,
    "n_jobs": 4,
}
EARLY_STOPPING_ROUNDS = 100

# Match phases by window_index (0-19 grid from wpm.features.clock).
PHASES = {
    "00-15": range(0, 3),
    "15-30": range(3, 6),
    "30-45+": range(6, 10),
    "45-60": range(10, 13),
    "60-75": range(13, 16),
    "75-90+": range(16, 20),
}


def phase_of(window_index: int) -> str:
    for name, indices in PHASES.items():
        if window_index in indices:
            return name
    raise ValueError(window_index)
