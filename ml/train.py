"""
30-day PAR30 roll model: which healthy PAYG accounts will be 30+ days past due next month?

Pipeline
  1. Load the point-in-time feature table (dbt model ml.ml_account_features).
  2. Time-based split (no shuffling): train on older snapshots, early-stop on a validation
     month, report on the two most recent labelled months.
  3. Compare three scorers on the same test set:
       - DPD rule      : rank by current days past due (what collections teams usually do)
       - Logistic reg. : interpretable linear baseline
       - LightGBM      : the production candidate
  4. Explain the model with SHAP (global importance + top-3 reason codes per account).
  5. Score the latest snapshot and write ml.account_risk_scores back to the warehouse.
  6. Sanity-check against the simulator's hidden risk profiles (never used in training).

Run:  python ml/train.py
"""

import argparse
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
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "data" / "ml"
SEED = 42
warnings.filterwarnings("ignore", category=UserWarning, module="shap")
warnings.filterwarnings("ignore", message=".*eval_set.*")

TARGET = "rolls_to_par30"
CATEGORICAL = ["region", "segment", "product_id"]
NUMERIC = [
    "price", "daily_rate", "deposit_ratio", "term_days", "account_age_days", "share_of_price_paid",
    "known_dpd", "known_dpd_30d_ago", "payments_30d", "payments_90d", "coverage_ratio_90d",
    "days_since_last_payment", "max_gap_days_90d", "avg_gap_days", "mobile_money_share",
    "agent_par30_rate_prev_month", "agent_collection_rate_prev_month",
]
FEATURES = NUMERIC + CATEGORICAL

FEATURE_LABELS = {
    "known_dpd": "days past due today",
    "known_dpd_30d_ago": "days past due a month ago",
    "days_since_last_payment": "days since last payment",
    "coverage_ratio_90d": "share of last 90 days paid for",
    "payments_30d": "payments in last 30 days",
    "payments_90d": "payments in last 90 days",
    "max_gap_days_90d": "longest gap between payments (90d)",
    "avg_gap_days": "average gap between payments",
    "share_of_price_paid": "share of device price paid",
    "agent_par30_rate_prev_month": "agent's PAR30 last month",
    "agent_collection_rate_prev_month": "agent's collection rate last month",
    "mobile_money_share": "share of payments via mobile money",
    "account_age_days": "account age",
}


# ---------------------------------------------------------------- data

def load_features() -> pd.DataFrame:
    with duckdb.connect(str(WAREHOUSE), read_only=True) as con:
        df = con.execute("SELECT * FROM ml.ml_account_features").df()
    df["month_end"] = pd.to_datetime(df["month_end"])
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def time_split(df: pd.DataFrame):
    labelled = df[df[TARGET].notna()].copy()
    labelled[TARGET] = labelled[TARGET].astype(int)
    months = sorted(labelled["month_end"].unique())
    test_months, valid_month = months[-2:], months[-3]
    train = labelled[labelled["month_end"] < valid_month]
    valid = labelled[labelled["month_end"] == valid_month]
    test = labelled[labelled["month_end"].isin(test_months)]
    live = df[df[TARGET].isna()].copy()
    return train, valid, test, live


# ---------------------------------------------------------------- metrics

def evaluate(y: np.ndarray, score: np.ndarray, top_frac: float = 0.10) -> dict:
    n_top = int(len(y) * top_frac)
    top_idx = np.argsort(-score)[:n_top]
    recall_top = y[top_idx].sum() / y.sum()
    precision_top = y[top_idx].mean()
    return {
        "roc_auc": round(roc_auc_score(y, score), 4),
        "pr_auc": round(average_precision_score(y, score), 4),
        "base_rate": round(y.mean(), 4),
        "top_frac": top_frac,
        "precision_at_top": round(precision_top, 4),
        "recall_at_top": round(recall_top, 4),
        "lift_at_top": round(precision_top / y.mean(), 2),
    }


# ---------------------------------------------------------------- models

def fit_logistic(train: pd.DataFrame):
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    model = make_pipeline(pre, LogisticRegression(max_iter=2000, class_weight="balanced"))
    model.fit(train[FEATURES], train[TARGET])
    return model


def fit_lightgbm(train: pd.DataFrame, valid: pd.DataFrame) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=SEED,
        verbose=-1,
    )
    model.fit(
        train[FEATURES], train[TARGET],
        eval_set=[(valid[FEATURES], valid[TARGET])],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return model


# ---------------------------------------------------------------- explainability

def reason_codes(model, X: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Top-k features pushing each account's risk UP, in plain language."""
    sv = shap.TreeExplainer(model).shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv
    names = np.array([FEATURE_LABELS.get(f, f.replace("_", " ")) for f in X.columns])
    top = np.argsort(-sv, axis=1)[:, :k]
    out = pd.DataFrame(names[top], columns=[f"reason_{i + 1}" for i in range(k)], index=X.index)
    # only keep reasons that actually increase risk
    for i in range(k):
        pushes_up = sv[np.arange(len(X)), top[:, i]] > 0
        out.loc[~pushes_up, f"reason_{i + 1}"] = None
    return out


def save_shap_summary(model, X: pd.DataFrame, path: Path):
    sample = X.sample(min(3000, len(X)), random_state=SEED)
    sv = shap.TreeExplainer(model).shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else sv
    plt.figure()
    shap.summary_plot(sv, sample, show=False, max_display=12)
    plt.title("What drives a PAR30 roll (SHAP, test set)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_calibration(y: np.ndarray, p: np.ndarray, path: Path) -> list:
    bins = pd.qcut(p, 10, labels=False, duplicates="drop")
    cal = pd.DataFrame({"bin": bins, "p": p, "y": y}).groupby("bin").agg(predicted=("p", "mean"), actual=("y", "mean"))
    plt.figure(figsize=(5, 5))
    plt.plot([0, cal.max().max()], [0, cal.max().max()], "--", color="grey", label="perfect")
    plt.plot(cal["predicted"], cal["actual"], "o-", label="LightGBM")
    plt.xlabel("predicted roll probability (decile mean)")
    plt.ylabel("actual roll rate")
    plt.title("Calibration, test set")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return cal.round(4).reset_index().to_dict(orient="records")


# ---------------------------------------------------------------- main

def main(write_scores: bool = True) -> dict:
    REPORTS.mkdir(exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    df = load_features()
    train, valid, test, live = time_split(df)
    y_test = test[TARGET].to_numpy()

    # 1. DPD rule baseline, ties broken by days since last payment
    rule_score = test["known_dpd"].to_numpy() + test["days_since_last_payment"].to_numpy() / 1000
    # 2. logistic regression
    logit = fit_logistic(pd.concat([train, valid]))
    logit_score = logit.predict_proba(test[FEATURES])[:, 1]
    # 3. LightGBM
    gbm = fit_lightgbm(train, valid)
    gbm_score = gbm.predict_proba(test[FEATURES])[:, 1]

    results = {
        "dpd_rule": evaluate(y_test, rule_score),
        "logistic_regression": evaluate(y_test, logit_score),
        "lightgbm": evaluate(y_test, gbm_score),
    }
    results["lightgbm"]["brier"] = round(brier_score_loss(y_test, gbm_score), 4)

    # the decision collections teams actually face: which LATE accounts (1-29 DPD) to call first
    late = (test["known_dpd"].to_numpy() > 0)
    results["late_accounts_dpd_rule"] = evaluate(y_test[late], rule_score[late], top_frac=0.20)
    results["late_accounts_lightgbm"] = evaluate(y_test[late], gbm_score[late], top_frac=0.20)
    results["late_accounts_share_of_test"] = round(late.mean(), 4)

    save_shap_summary(gbm, test[FEATURES], REPORTS / "shap_summary.png")
    calibration = save_calibration(y_test, gbm_score, REPORTS / "calibration.png")

    # score the live book
    live["roll_probability"] = gbm.predict_proba(live[FEATURES])[:, 1]
    live["risk_band"] = pd.qcut(live["roll_probability"].rank(method="first"), [0, 0.7, 0.9, 1.0],
                                labels=["low", "medium", "high"]).astype(str)
    live = live.join(reason_codes(gbm, live[FEATURES]))
    scores = live[["account_id", "agent_id", "month_end", "known_dpd", "roll_probability",
                   "risk_band", "reason_1", "reason_2", "reason_3"]].rename(columns={"month_end": "score_date"})

    # sanity check against the simulator's hidden behaviour profiles (never seen in training)
    truth = pd.read_csv(ROOT / "data" / "raw" / "_ground_truth_risk.csv")
    check = scores.merge(truth, on="account_id")
    profile_mix = (check.groupby("risk_band")["risk_profile"].value_counts(normalize=True)
                   .unstack().fillna(0).round(3))

    if write_scores:
        with duckdb.connect(str(WAREHOUSE)) as con:
            con.execute("CREATE SCHEMA IF NOT EXISTS ml")
            con.register("scores_df", scores)
            con.execute("CREATE OR REPLACE TABLE ml.account_risk_scores AS SELECT * FROM scores_df")

    gbm.booster_.save_model(str(ARTIFACTS / "par30_roll_lgbm.txt"))

    summary = {
        "target": "account is 30+ days past due at next month-end (given healthy today)",
        "split": {
            "train_months": f"{train.month_end.min():%Y-%m} to {train.month_end.max():%Y-%m}",
            "valid_month": f"{valid.month_end.min():%Y-%m}",
            "test_months": f"{test.month_end.min():%Y-%m} to {test.month_end.max():%Y-%m}",
            "rows": {"train": len(train), "valid": len(valid), "test": len(test), "live": len(live)},
        },
        "lightgbm_trees": int(gbm.best_iteration_ or gbm.n_estimators),
        "test_metrics": results,
        "calibration_deciles": calibration,
        "live_scores": {
            "score_date": f"{live.month_end.max():%Y-%m-%d}",
            "accounts_scored": len(scores),
            "hidden_profile_mix_by_band": profile_mix.to_dict(orient="index"),
        },
    }
    (REPORTS / "model_metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-write", action="store_true", help="skip writing scores to the warehouse")
    args = parser.parse_args()
    s = main(write_scores=not args.no_write)
    m = s["test_metrics"]
    print(f"test months {s['split']['test_months']} | rows {s['split']['rows']}")
    print(f"{'model':<22}{'ROC-AUC':>9}{'PR-AUC':>9}{'lift@10%':>10}{'recall@10%':>12}")
    for name in ["dpd_rule", "logistic_regression", "lightgbm"]:
        r = m[name]
        print(f"{name:<22}{r['roc_auc']:>9}{r['pr_auc']:>9}{r['lift_at_top']:>10}{r['recall_at_top']:>12}")
    print(f"late accounts only ({m['late_accounts_share_of_test']:.0%} of book), recall in top 20%:"
          f" DPD rule {m['late_accounts_dpd_rule']['recall_at_top']:.0%}"
          f" vs LightGBM {m['late_accounts_lightgbm']['recall_at_top']:.0%}")
    print("hidden profile mix by risk band:")
    print(pd.DataFrame(s["live_scores"]["hidden_profile_mix_by_band"]).T)
    print(f"wrote ml.account_risk_scores ({s['live_scores']['accounts_scored']:,} accounts) and reports/")
