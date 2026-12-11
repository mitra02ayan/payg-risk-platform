"""Unit tests for the uplift evaluation logic. Fast, no warehouse needed."""

import numpy as np
import pandas as pd
from uplift import qini_curve, simulate_trial


def _toy_trial(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "risk_profile": rng.choice(["reliable", "irregular", "struggling", "defaulter"], n),
        "days_since_last_payment": rng.integers(0, 60, n),
        "coverage_ratio_90d": rng.uniform(0, 1.5, n),
        "known_dpd": rng.integers(1, 30, n),
        "mobile_money_share": rng.uniform(0, 1, n),
    })
    return simulate_trial(df, rng)


def test_trial_is_randomised_and_bounded():
    t = _toy_trial()
    assert 0.45 < t["called"].mean() < 0.55
    assert t["true_uplift"].between(0, 1).all()
    assert set(t["paid_within_14d"].unique()) <= {0, 1}


def test_defaulters_respond_least_to_calls():
    t = _toy_trial()
    effect = t.groupby("risk_profile")["true_uplift"].mean()
    assert effect["defaulter"] < effect["irregular"]
    assert effect.idxmax() == "irregular"


def test_qini_oracle_beats_random():
    t = _toy_trial(n=20000)
    tr, y = t["called"].to_numpy(), t["paid_within_14d"].to_numpy()
    rng = np.random.default_rng(1)
    _, q_oracle = qini_curve(t["true_uplift"].to_numpy(), tr, y)
    _, q_random = qini_curve(rng.random(len(t)), tr, y)
    # targeting the top 20% by true effect must capture more incremental payments than random
    k = len(q_oracle) // 5
    assert q_oracle[k] > q_random[k]
