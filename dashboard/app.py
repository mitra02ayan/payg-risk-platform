"""
PAYG Risk Platform — portfolio & collections dashboard.

Reads straight from the DuckDB warehouse built by the pipeline (dbt marts + ML outputs).
Four views, one per decision-maker:
  Portfolio   - is the book getting healthier? (PAR30, collections, status mix)
  Agents      - which field agents need support? (league table, PAR30 vs collections)
  Risk        - who is about to roll into PAR30, and why? (model scores + reason codes)
  Collections - who should we call this week? (uplift-ranked call list)

Run:  streamlit run dashboard/app.py      (or: make dashboard)
"""

import json
from pathlib import Path

import altair as alt
import duckdb
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
REPORTS = ROOT / "reports"

st.set_page_config(page_title="PAYG Risk Platform", layout="wide")

STATUS_ORDER = ["current", "late", "par30", "default", "paid_off"]
STATUS_COLORS = ["#2e7d32", "#f9a825", "#ef6c00", "#c62828", "#90a4ae"]
BAND_ORDER = ["high", "medium", "low"]
BAND_COLORS = ["#c62828", "#f9a825", "#2e7d32"]


@st.cache_data(ttl=600)
def query(sql: str) -> pd.DataFrame:
    with duckdb.connect(str(WAREHOUSE), read_only=True) as con:
        return con.execute(sql).df()


def load_json(name: str) -> dict:
    p = REPORTS / name
    return json.loads(p.read_text()) if p.exists() else {}


def pct(x: float) -> str:
    return f"{x:.1%}"


if not WAREHOUSE.exists():
    st.error("Warehouse not found. Run `make pipeline` first.")
    st.stop()

# ---------------------------------------------------------------- sidebar
regions = query("SELECT DISTINCT region FROM staging.stg_agents ORDER BY 1")["region"].tolist()
st.sidebar.title("PAYG Risk Platform")
st.sidebar.caption("Synthetic pay-as-you-go solar portfolio · 20k accounts · 418 agents")
region = st.sidebar.selectbox("Region", ["All regions"] + regions)
region_sql = "" if region == "All regions" else f"AND ag.region = '{region}'"

months = query("SELECT DISTINCT month_end FROM marts.fct_account_monthly ORDER BY 1")["month_end"]
latest = months.max()
st.sidebar.markdown(f"**Snapshot:** {latest:%d %b %Y}")
st.sidebar.markdown("**Pipeline:** simulator → Parquet lake → dbt → LightGBM / uplift → Dagster")

# ---------------------------------------------------------------- data
book = query(f"""
    SELECT f.month_end,
           COUNT(*) FILTER (WHERE f.account_status <> 'paid_off')                       AS active_accounts,
           SUM(f.outstanding_balance) FILTER (WHERE f.account_status <> 'paid_off')     AS outstanding,
           SUM(f.outstanding_balance) FILTER (WHERE f.days_past_due >= 30
                                              AND f.account_status <> 'paid_off')      AS par30_balance,
           SUM(f.collected_in_month)                                                    AS collected,
           SUM(f.due_in_month)                                                          AS due
    FROM marts.fct_account_monthly f
    JOIN staging.stg_agents ag USING (agent_id)
    WHERE 1=1 {region_sql}
    GROUP BY 1 ORDER BY 1
""")
book["par30_rate"] = book["par30_balance"].astype(float) / book["outstanding"].astype(float)
book["collection_rate"] = book["collected"].astype(float) / book["due"].astype(float)

status_mix = query(f"""
    SELECT f.month_end, f.account_status, COUNT(*) AS accounts
    FROM marts.fct_account_monthly f JOIN staging.stg_agents ag USING (agent_id)
    WHERE 1=1 {region_sql}
    GROUP BY 1, 2
""")

agents = query(f"""
    SELECT a.agent_id, a.region, a.manager_id, a.active_accounts, a.par30_rate, a.collection_rate,
           CAST(a.outstanding_balance AS DOUBLE) AS outstanding_balance,
           p.par30_rate AS par30_rate_prev
    FROM marts.agent_portfolio_monthly a
    JOIN staging.stg_agents ag USING (agent_id)
    LEFT JOIN marts.agent_portfolio_monthly p
      ON p.agent_id = a.agent_id AND p.month_end = (SELECT MAX(month_end) FROM marts.agent_portfolio_monthly
                                                     WHERE month_end < a.month_end)
    WHERE a.month_end = (SELECT MAX(month_end) FROM marts.agent_portfolio_monthly) {region_sql}
""")

risk = query(f"""
    SELECT r.* FROM ml.account_risk_scores r JOIN staging.stg_agents ag USING (agent_id)
    WHERE 1=1 {region_sql}
""")

calls = query(f"""
    SELECT c.*, ag.region FROM ml.collections_call_list c JOIN staging.stg_agents ag USING (agent_id)
    WHERE 1=1 {region_sql}
""")

model = load_json("model_metrics.json")
uplift = load_json("uplift_metrics.json")

# ---------------------------------------------------------------- header + KPIs
st.title("Portfolio health & collections")
st.caption(f"{region} · month-end snapshot {latest:%B %Y}")

cur, prev = book.iloc[-1], book.iloc[-2]
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Active accounts", f"{int(cur.active_accounts):,}", f"{int(cur.active_accounts - prev.active_accounts):+,}")
k2.metric("PAR30 (balance-weighted)", pct(cur.par30_rate), f"{(cur.par30_rate - prev.par30_rate) * 100:+.1f} pp",
          delta_color="inverse")
k3.metric("Collection rate", pct(cur.collection_rate), f"{(cur.collection_rate - prev.collection_rate) * 100:+.1f} pp")
k4.metric("High-risk accounts", f"{(risk.risk_band == 'high').sum():,}", help="Top 10% by 30-day PAR30 roll probability")
k5.metric("Calls recommended", f"{int(calls.recommend_call.sum()):,}", help="Top 20% of late accounts by expected uplift")

tab_book, tab_agents, tab_risk, tab_calls = st.tabs(["Portfolio", "Agents", "Risk model", "Collections calls"])

# ---------------------------------------------------------------- portfolio
with tab_book:
    c1, c2 = st.columns(2)
    trend = book.melt("month_end", ["par30_rate", "collection_rate"], "metric", "value")
    trend["metric"] = trend["metric"].map({"par30_rate": "PAR30", "collection_rate": "Collection rate"})
    c1.subheader("PAR30 and collection rate")
    c1.altair_chart(
        alt.Chart(trend).mark_line(point=True).encode(
            x=alt.X("month_end:T", title=None),
            y=alt.Y("value:Q", axis=alt.Axis(format="%"), title=None),
            color=alt.Color("metric:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["month_end:T", "metric:N", alt.Tooltip("value:Q", format=".1%")],
        ).properties(height=320),
        width="stretch",
    )
    c2.subheader("Account status mix")
    c2.altair_chart(
        alt.Chart(status_mix).mark_bar().encode(
            x=alt.X("month_end:T", title=None),
            y=alt.Y("accounts:Q", stack="normalize", axis=alt.Axis(format="%"), title=None),
            color=alt.Color("account_status:N", scale=alt.Scale(domain=STATUS_ORDER, range=STATUS_COLORS),
                            sort=STATUS_ORDER, legend=alt.Legend(orient="bottom", title=None)),
            order=alt.Order("status_rank:Q"),
            tooltip=["month_end:T", "account_status:N", "accounts:Q"],
        ).transform_calculate(
            status_rank=f"indexof({STATUS_ORDER}, datum.account_status)"
        ).properties(height=320),
        width="stretch",
    )
    st.caption("PAR30 = outstanding balance of accounts 30+ days past due ÷ outstanding balance of the active book. "
               "The book is young (registrations Jan–Dec), so PAR30 rises as cohorts season.")

# ---------------------------------------------------------------- agents
with tab_agents:
    min_accts = st.slider("Minimum active accounts", 5, 60, 20)
    a = agents[agents.active_accounts >= min_accts].copy()
    a["par30_change_pp"] = (a["par30_rate"] - a["par30_rate_prev"]) * 100
    c1, c2 = st.columns([3, 2])
    c1.subheader("Agent league table (worst PAR30 first)")
    c1.dataframe(
        a.sort_values("par30_rate", ascending=False)[
            ["agent_id", "region", "active_accounts", "par30_rate", "par30_change_pp", "collection_rate"]
        ],
        column_config={
            "agent_id": "Agent",
            "region": "Region",
            "active_accounts": st.column_config.NumberColumn("Accounts"),
            "par30_rate": st.column_config.ProgressColumn("PAR30", format="percent", min_value=0, max_value=1),
            "par30_change_pp": st.column_config.NumberColumn("Δ PAR30 (pp)", format="%+.1f"),
            "collection_rate": st.column_config.NumberColumn("Collection rate", format="percent"),
        },
        hide_index=True, height=420, width="stretch",
    )
    c2.subheader("PAR30 vs collection rate")
    c2.altair_chart(
        alt.Chart(a).mark_circle(opacity=0.7).encode(
            x=alt.X("collection_rate:Q", title="Collection rate", scale=alt.Scale(zero=False)),
            y=alt.Y("par30_rate:Q", title="PAR30", axis=alt.Axis(format="%")),
            size=alt.Size("active_accounts:Q", legend=None),
            color=alt.Color("region:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["agent_id", "region", "active_accounts", alt.Tooltip("par30_rate:Q", format=".1%"),
                     alt.Tooltip("collection_rate:Q", format=".2f")],
        ).properties(height=420),
        width="stretch",
    )

# ---------------------------------------------------------------- risk
with tab_risk:
    m = model.get("test_metrics", {})
    if m:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test ROC-AUC", f"{m['lightgbm']['roc_auc']:.3f}", f"{m['lightgbm']['roc_auc'] - m['dpd_rule']['roc_auc']:+.3f} vs DPD rule")
        c2.metric("Test PR-AUC", f"{m['lightgbm']['pr_auc']:.3f}", f"{m['lightgbm']['pr_auc'] - m['dpd_rule']['pr_auc']:+.3f} vs DPD rule")
        c3.metric("Lift in top 10%", f"{m['lightgbm']['lift_at_top']:.1f}x")
        c4.metric("Recall in top 10%", pct(m["lightgbm"]["recall_at_top"]))
    c1, c2 = st.columns(2)
    c1.subheader("Accounts by risk band")
    band = risk.groupby("risk_band").agg(accounts=("account_id", "size"),
                                         avg_prob=("roll_probability", "mean")).reset_index()
    c1.altair_chart(
        alt.Chart(band).mark_bar().encode(
            x=alt.X("risk_band:N", sort=BAND_ORDER, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("accounts:Q", title="Accounts"),
            color=alt.Color("risk_band:N", scale=alt.Scale(domain=BAND_ORDER, range=BAND_COLORS), legend=None),
            tooltip=["risk_band", "accounts", alt.Tooltip("avg_prob:Q", format=".1%", title="avg roll probability")],
        ).properties(height=300),
        width="stretch",
    )
    c2.subheader("Top reason codes, high-risk accounts")
    reasons = (risk[risk.risk_band == "high"][["reason_1", "reason_2", "reason_3"]]
               .melt(value_name="reason").dropna()["reason"].value_counts().head(8).reset_index())
    reasons.columns = ["reason", "accounts"]
    c2.altair_chart(
        alt.Chart(reasons).mark_bar(color="#c62828").encode(
            x=alt.X("accounts:Q", title="Accounts where this pushes risk up"),
            y=alt.Y("reason:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        ).properties(height=300),
        width="stretch",
    )
    st.subheader("Highest-risk accounts")
    st.dataframe(
        risk.sort_values("roll_probability", ascending=False).head(200)[
            ["account_id", "agent_id", "known_dpd", "roll_probability", "risk_band", "reason_1", "reason_2", "reason_3"]
        ],
        column_config={
            "account_id": "Account", "agent_id": "Agent", "known_dpd": "DPD", "risk_band": "Band",
            "roll_probability": st.column_config.ProgressColumn("P(roll to PAR30)", format="percent",
                                                                min_value=0, max_value=1),
            "reason_1": "Reason 1", "reason_2": "Reason 2", "reason_3": "Reason 3",
        },
        hide_index=True, width="stretch",
    )
    with st.expander("Model diagnostics (SHAP, calibration)"):
        d1, d2 = st.columns(2)
        if (REPORTS / "shap_summary.png").exists():
            d1.image(str(REPORTS / "shap_summary.png"))
        if (REPORTS / "calibration.png").exists():
            d2.image(str(REPORTS / "calibration.png"))

# ---------------------------------------------------------------- collections
with tab_calls:
    p = uplift.get("policies", {})
    if p:
        best = uplift["chosen_learner"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Extra payments, uplift targeting", f"{p[best]['true_extra_payments']:.0f}",
                  uplift["uplift_vs_risk_targeting"].split(" ")[0] + " vs call-the-riskiest")
        c2.metric("Extra payments, call-the-riskiest", f"{p['call_riskiest']['true_extra_payments']:.0f}")
        c3.metric("Defaulters among calls", pct(p[best]["profile_mix_called"].get("defaulter", 0)),
                  f"{(p[best]['profile_mix_called'].get('defaulter', 0) - p['call_riskiest']['profile_mix_called'].get('defaulter', 0)) * 100:+.1f} pp",
                  delta_color="inverse")
        c1, c2 = st.columns(2)
        c1.subheader("Policy comparison (Nov test month, same call budget)")
        pol = pd.DataFrame([{"policy": k.replace("_", " "), "extra_payments": v["true_extra_payments"]}
                            for k, v in p.items()])
        c1.altair_chart(
            alt.Chart(pol).mark_bar().encode(
                x=alt.X("extra_payments:Q", title="Incremental payments within 14 days"),
                y=alt.Y("policy:N", sort="-x", title=None),
                color=alt.condition(alt.datum.policy == best.replace("_", " "), alt.value("#2e7d32"), alt.value("#90a4ae")),
            ).properties(height=260),
            width="stretch",
        )
        if (REPORTS / "qini_curve.png").exists():
            c2.image(str(REPORTS / "qini_curve.png"))
    st.subheader("This week's call list")
    st.caption("Late accounts (1–29 DPD) ranked by expected uplift: how much a call raises the chance of a payment. "
               "High risk ≠ worth calling.")
    show = calls[calls.recommend_call].sort_values("call_rank").copy()
    show["expected_uplift"] = show["expected_uplift"] * 100
    st.dataframe(
        show[["call_rank", "account_id", "agent_id", "region", "known_dpd", "risk_score", "expected_uplift"]],
        column_config={
            "call_rank": "Rank", "account_id": "Account", "agent_id": "Agent", "region": "Region", "known_dpd": "DPD",
            "risk_score": st.column_config.NumberColumn("P(roll to PAR30)", format="percent"),
            "expected_uplift": st.column_config.NumberColumn("Expected uplift (pp)", format="%+.1f"),
        },
        hide_index=True, width="stretch",
    )
    st.download_button("Download call list (CSV)", show.to_csv(index=False), "call_list.csv", "text/csv")
