"""
Collections uplift: WHO should an agent call, not just who is risky?

The risk model ranks accounts by how likely they are to roll into PAR30. But a call is only
worth making if it CHANGES the outcome. Some late customers pay anyway ("sure things"),
some never will ("lost causes"); the value is in the "persuadables" in between.

Setup
  1. Simulated randomised trial. Each month (May-Nov 2025) half of the late accounts
     (1-29 DPD) are randomly assigned a collections call. Outcome: the customer makes a
     payment within 14 days. The treatment effect is heterogeneous and partly hidden:
     it depends on the customer's (unobserved) behaviour profile, how reachable they are by
     phone, and how recently they lapsed (early-stage calls work best). Because we simulate it, the TRUE per-account effect is known, so every
     policy can be graded against ground truth, not just against noisy estimates.
  2. Train meta-learners on May-Oct, evaluate on Nov:
       - T-learner : separate outcome models for called / not called
       - X-learner : imputes individual effects, then blends with the propensity
  3. Compare targeting policies at a fixed call budget (top 20% of late accounts):
       random | call the riskiest (PAR30 model) | T-learner | X-learner | oracle
  4. Score the live December book -> ml.collections_call_list.

Run:  python ml/uplift.py
"""

import json
import warnings
from pathlib import Path

import duckdb
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from train import CATEGORICAL, FEATURES, load_features

warnings.filterwarnings("ignore", message=".*eval_set.*")

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
REPORTS = ROOT / "reports"
RISK_MODEL = ROOT / "data" / "ml" / "par30_roll_lgbm.txt"
SEED = 7
BUDGET = 0.20                    # share of late accounts the call centre can reach
EXPERIMENT_MONTHS = ["2025-05-31", "2025-06-30", "2025-07-31", "2025-08-31",
                     "2025-09-30", "2025-10-31", "2025-11-30"]
TEST_MONTH = "2025-11-30"

# hidden behaviour profile -> (baseline propensity to pay, effect of a call)
PROFILE_BASE = {"reliable": 1.0, "irregular": 0.0, "struggling": -0.8, "defaulter": -2.2}
PROFILE_EFFECT = {"reliable": 0.03, "irregular": 0.20, "struggling": 0.10, "defaulter": 0.01}


# ---------------------------------------------------------------- simulated trial

def simulate_trial(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Randomise calls and draw outcomes. Profile is used ONLY here, never as a model feature."""
    out = df.copy()
    logit = (
        -0.2
        + out["risk_profile"].map(PROFILE_BASE)
        - 0.05 * out["days_since_last_payment"].clip(upper=60)
        + 0.8 * out["coverage_ratio_90d"].clip(upper=1.5)
        - 0.03 * out["known_dpd"]
    )
    p0 = 1 / (1 + np.exp(-logit))
    reachability = 0.4 + 0.6 * out["mobile_money_share"].fillna(0.5)     # phone-first customers pick up
    # early-stage collections work best: a reminder lands with someone who lapsed days ago,
    # much less with someone who has not paid for over a month
    freshness = np.exp(-out["days_since_last_payment"].clip(lower=0) / 20)
    tau = (out["risk_profile"].map(PROFILE_EFFECT) * reachability * (0.3 + 1.4 * freshness)).clip(upper=1 - p0)
    out["called"] = rng.binomial(1, 0.5, len(out))
    out["true_uplift"] = tau
    out["paid_within_14d"] = rng.binomial(1, p0 + out["called"] * tau)
    return out


# ---------------------------------------------------------------- meta-learners

def _clf():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                              min_child_samples=80, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=SEED, verbose=-1)


def _reg():
    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15,
                             min_child_samples=80, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, random_state=SEED, verbose=-1)


class TLearner:
    def fit(self, X, t, y):
        self.m1 = _clf().fit(X[t == 1], y[t == 1])
        self.m0 = _clf().fit(X[t == 0], y[t == 0])
        return self

    def effect(self, X):
        return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]


class XLearner:
    def fit(self, X, t, y, propensity=0.5):
        m1 = _clf().fit(X[t == 1], y[t == 1])
        m0 = _clf().fit(X[t == 0], y[t == 0])
        d1 = y[t == 1] - m0.predict_proba(X[t == 1])[:, 1]   # treated: observed - predicted untreated
        d0 = m1.predict_proba(X[t == 0])[:, 1] - y[t == 0]   # control: predicted treated - observed
        self.tau1 = _reg().fit(X[t == 1], d1)
        self.tau0 = _reg().fit(X[t == 0], d0)
        self.g = propensity
        return self

    def effect(self, X):
        return self.g * self.tau0.predict(X) + (1 - self.g) * self.tau1.predict(X)


# ---------------------------------------------------------------- evaluation

def qini_curve(score, t, y, n_points=50):
    """Incremental payments vs share targeted, estimated from the randomised test month."""
    order = np.argsort(-score)
    t, y = t[order], y[order]
    n = len(t)
    xs, qs = [0.0], [0.0]
    for k in np.linspace(n / n_points, n, n_points).astype(int):
        nt, nc = t[:k].sum(), (1 - t[:k]).sum()
        yt, yc = (y[:k] * t[:k]).sum(), (y[:k] * (1 - t[:k])).sum()
        q = yt - yc * (nt / nc) if nc > 0 else 0.0
        xs.append(k / n)
        qs.append(q)
    return np.array(xs), np.array(qs)


def evaluate_policy(score, test, budget=BUDGET):
    """Grade a ranking by the TRUE incremental payments it buys at a fixed call budget."""
    k = int(len(test) * budget)
    top = np.argsort(-score)[:k]
    x, q = qini_curve(score, test["called"].to_numpy(), test["paid_within_14d"].to_numpy())
    return {
        "calls": k,
        "true_extra_payments": round(float(test["true_uplift"].to_numpy()[top].sum()), 1),
        "true_uplift_per_call": round(float(test["true_uplift"].to_numpy()[top].mean()), 4),
        "qini_auc": round(float(np.trapezoid(q, x)), 2),
        "profile_mix_called": test.iloc[top]["risk_profile"].value_counts(normalize=True).round(3).to_dict(),
    }, (x, q)


# ---------------------------------------------------------------- main

def main() -> dict:
    REPORTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    feats = load_features()
    truth = pd.read_csv(ROOT / "data" / "raw" / "_ground_truth_risk.csv")
    late = feats[feats["known_dpd"].between(1, 29)].merge(truth, on="account_id")

    risk_model = lgb.Booster(model_file=str(RISK_MODEL))
    late["risk_score"] = risk_model.predict(late[FEATURES])

    months = pd.to_datetime(EXPERIMENT_MONTHS)
    trial = simulate_trial(late[late["month_end"].isin(months)], rng)
    train = trial[trial["month_end"] < pd.Timestamp(TEST_MONTH)]
    test = trial[trial["month_end"] == pd.Timestamp(TEST_MONTH)].reset_index(drop=True)
    live = late[late["month_end"] == late["month_end"].max()].reset_index(drop=True)

    X, t, y = train[FEATURES], train["called"].to_numpy(), train["paid_within_14d"].to_numpy()
    learners = {"t_learner": TLearner().fit(X, t, y), "x_learner": XLearner().fit(X, t, y)}

    policies = {
        "random": rng.random(len(test)),
        "call_riskiest": test["risk_score"].to_numpy(),
        "t_learner": learners["t_learner"].effect(test[FEATURES]),
        "x_learner": learners["x_learner"].effect(test[FEATURES]),
        "oracle": test["true_uplift"].to_numpy(),
    }
    results, curves = {}, {}
    for name, score in policies.items():
        results[name], curves[name] = evaluate_policy(score, test)

    # observed average treatment effect from the randomisation (sanity check)
    ate_obs = test.loc[test.called == 1, "paid_within_14d"].mean() - test.loc[test.called == 0, "paid_within_14d"].mean()

    # Qini plot
    plt.figure(figsize=(6, 4.5))
    styles = {"random": ("grey", "--"), "call_riskiest": ("#c0392b", "-"), "t_learner": ("#2980b9", "-"),
              "x_learner": ("#27ae60", "-"), "oracle": ("black", ":")}
    for name, (x, q) in curves.items():
        c, ls = styles[name]
        plt.plot(x, q, ls, color=c, label=name.replace("_", " "))
    plt.axvline(BUDGET, color="grey", lw=0.8)
    plt.text(BUDGET + 0.01, plt.ylim()[1] * 0.05, "call budget", fontsize=8, color="grey")
    plt.xlabel("share of late accounts called")
    plt.ylabel("incremental payments (Qini)")
    plt.title("Who to call: uplift vs risk targeting (Nov test month)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(REPORTS / "qini_curve.png", dpi=150)
    plt.close()

    # live call list for December, using the X-learner
    best = max(("t_learner", "x_learner"), key=lambda n: results[n]["qini_auc"])
    live["expected_uplift"] = learners[best].effect(live[FEATURES])
    k = int(len(live) * BUDGET)
    live["call_rank"] = live["expected_uplift"].rank(ascending=False, method="first").astype(int)
    live["recommend_call"] = live["call_rank"] <= k
    call_list = live[["account_id", "agent_id", "month_end", "known_dpd", "risk_score",
                      "expected_uplift", "call_rank", "recommend_call"]].rename(columns={"month_end": "score_date"})
    with duckdb.connect(str(WAREHOUSE)) as con:
        con.execute("CREATE SCHEMA IF NOT EXISTS ml")
        con.register("call_df", call_list)
        con.execute("CREATE OR REPLACE TABLE ml.collections_call_list AS SELECT * FROM call_df")

    gain = results[best]["true_extra_payments"] / results["call_riskiest"]["true_extra_payments"] - 1
    summary = {
        "question": "Which late accounts (1-29 DPD) should get a collections call?",
        "experiment": {
            "design": "simulated randomised trial, 50% called, outcome = payment within 14 days",
            "train_months": EXPERIMENT_MONTHS[:-1], "test_month": TEST_MONTH,
            "rows": {"train": len(train), "test": len(test), "live": len(live)},
            "observed_ate_test": round(float(ate_obs), 4),
            "true_ate_test": round(float(test["true_uplift"].mean()), 4),
        },
        "budget_share": BUDGET,
        "policies": results,
        "chosen_learner": best,
        "uplift_vs_risk_targeting": f"{gain:+.0%} incremental payments for the same number of calls",
        "live_call_list": {"score_date": str(live["month_end"].max().date()), "accounts": len(live), "calls": k},
    }
    (REPORTS / "uplift_metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    s = main()
    e = s["experiment"]
    print(f"trial rows {e['rows']} | ATE observed {e['observed_ate_test']:.3f} vs true {e['true_ate_test']:.3f}")
    print(f"budget: call top {s['budget_share']:.0%} of late accounts")
    print(f"{'policy':<15}{'extra payments':>16}{'uplift/call':>13}{'qini AUC':>10}")
    for name, r in s["policies"].items():
        print(f"{name:<15}{r['true_extra_payments']:>16}{r['true_uplift_per_call']:>13}{r['qini_auc']:>10}")
    print(f"{s['chosen_learner']} vs call-the-riskiest: {s['uplift_vs_risk_targeting']}")
    print("who gets called (hidden profile mix):")
    for name in ["call_riskiest", s["chosen_learner"]]:
        print(f"  {name:<14}{s['policies'][name]['profile_mix_called']}")
    print(f"wrote ml.collections_call_list ({s['live_call_list']['accounts']:,} accounts, "
          f"{s['live_call_list']['calls']:,} calls) and reports/qini_curve.png")
