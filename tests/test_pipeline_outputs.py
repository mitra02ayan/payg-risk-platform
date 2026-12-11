"""
End-to-end assertions on what the pipeline produced. These are the business rules a
reviewer would check by hand: nothing double-counted, metrics in sane ranges, models that
beat their baselines, and a call list that respects the budget.
"""

import json

import pytest
from conftest import ROOT, scalar

REPORTS = ROOT / "reports"


def test_staging_removes_every_duplicate_delivery(con):
    bronze_distinct = scalar(con, "SELECT COUNT(DISTINCT payment_id) FROM bronze.payments")
    bronze_total = scalar(con, "SELECT COUNT(*) FROM bronze.payments")
    staged = scalar(con, "SELECT COUNT(*) FROM staging.stg_payments")
    assert bronze_total > bronze_distinct, "simulator should inject duplicates"
    assert staged == bronze_distinct


def test_late_arrivals_are_kept_not_dropped(con):
    late = scalar(con, "SELECT COUNT(*) FROM staging.stg_payments WHERE is_late_arriving")
    assert late > 0


def test_portfolio_kpis_in_sane_ranges(con):
    par30, coll = con.execute("""
        SELECT SUM(par30_balance) / SUM(outstanding_balance), SUM(collected_in_month) / SUM(due_in_month)
        FROM marts.agent_portfolio_monthly
        WHERE month_end = (SELECT MAX(month_end) FROM marts.agent_portfolio_monthly)
    """).fetchone()
    assert 0.05 < par30 < 0.5
    assert 0.6 < coll < 1.2


def test_live_snapshot_has_no_labels(con):
    # the newest month cannot know its own future
    n = scalar(con, """SELECT COUNT(*) FROM ml.ml_account_features
                       WHERE month_end = (SELECT MAX(month_end) FROM ml.ml_account_features)
                         AND rolls_to_par30 IS NOT NULL""")
    assert n == 0


def test_risk_model_beats_dpd_rule():
    m = json.loads((REPORTS / "model_metrics.json").read_text())["test_metrics"]
    assert m["lightgbm"]["roc_auc"] >= 0.85
    assert m["lightgbm"]["pr_auc"] > m["dpd_rule"]["pr_auc"]


def test_risk_scores_are_valid_probabilities(con):
    lo, hi, bands = con.execute("""
        SELECT MIN(roll_probability), MAX(roll_probability), COUNT(DISTINCT risk_band)
        FROM ml.account_risk_scores""").fetchone()
    assert 0 <= lo <= hi <= 1
    assert bands == 3


def test_uplift_targeting_beats_baselines():
    u = json.loads((REPORTS / "uplift_metrics.json").read_text())
    p = u["policies"]
    ours = p[u["chosen_learner"]]["true_extra_payments"]
    assert ours > p["call_riskiest"]["true_extra_payments"]
    assert ours > p["random"]["true_extra_payments"]
    assert ours <= p["oracle"]["true_extra_payments"]


def test_call_list_respects_budget(con):
    total, calls = con.execute(
        "SELECT COUNT(*), SUM(recommend_call::INT) FROM ml.collections_call_list").fetchone()
    assert calls == pytest.approx(0.2 * total, abs=1)


def test_dashboard_renders_without_errors(con):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert len(at.metric) >= 5
