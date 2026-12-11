# PAYG Risk Platform

[![CI](https://github.com/mitra02ayan/payg-risk-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/mitra02ayan/payg-risk-platform/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![dbt](https://img.shields.io/badge/dbt-duckdb-orange)
![Dagster](https://img.shields.io/badge/orchestration-Dagster-purple)

An end-to-end data and decision platform for a **pay-as-you-go (PAYG) solar business**: customers buy a solar home system on credit and pay daily via mobile money; the device unlocks only while they have paid-up credit.

It answers the two questions a PAYG credit team asks every morning:

1. **Who is about to fall behind?** A point-in-time ML model predicts which healthy accounts will roll into PAR30 (30+ days past due) next month, with reason codes.
2. **Who should we actually call?** A causal uplift model picks the late accounts where a collections call *changes* the outcome, not just the ones most likely to default.

Everything runs from one command, on a laptop, with every number reproducible, and CI rebuilds the whole platform from scratch on every push.

> **All data is synthetic.** A simulator generates a fictional business (20,000 customers, 418 agents, ~335k payments, 6 regions). No real company data, schemas or business rules are used. Because the data is simulated, the *true* effect of a collections call is known, so the uplift model can be graded against ground truth, which is impossible with real data.

---

## Results

| Question | Baseline | This platform |
|---|---|---|
| Rank accounts by risk of rolling into PAR30 next month | DPD rule: ROC-AUC 0.921, PR-AUC 0.399 | LightGBM: ROC-AUC **0.941**, PR-AUC **0.573** (+44%) |
| Choose who to call (same budget: 20% of late accounts) | Call the riskiest: 128 extra payments | X-learner uplift: **172 extra payments (~+35%)** |
| Waste calls on accounts that won't respond | Defaulters are ~12% of calls | Defaulters are **~4% of calls** |

Uplift gains vary between runs (+30% to +44% across random seeds); the CI job summary reports the figure for each run.

### Dashboard

| Portfolio health | Collections call list |
|---|---|
| ![Portfolio tab](docs/dashboard_portfolio.png) | ![Calls tab](docs/dashboard_calls.png) |

### Model diagnostics

| Feature drivers (SHAP) | Calibration | Uplift Qini curve |
|---|---|---|
| ![SHAP](reports/shap_summary.png) | ![Calibration](reports/calibration.png) | ![Qini](reports/qini_curve.png) |

---

## Architecture

```mermaid
flowchart LR
    S[Simulator<br/>customers, agents,<br/>accounts, payments] --> R[(Raw files<br/>duplicates +<br/>late arrivals)]
    R --> B[(Bronze lake<br/>Parquet by ingest_date<br/>idempotent manifest)]
    B --> ST[dbt staging<br/>dedup, incremental<br/>7-day lookback]
    ST --> M[dbt marts<br/>account-month snapshot<br/>PAR30, SCD2 status]
    M --> F[dbt ML features<br/>point-in-time,<br/>leakage-tested]
    F --> RM[PAR30 roll model<br/>LightGBM + SHAP]
    F --> UM[Uplift model<br/>T/X-learner]
    RM --> D[Streamlit dashboard]
    UM --> D
    M --> D

    Q{{Quality gates:<br/>volume anomaly, duplicate rate,<br/>late-arrival rate, 47 dbt tests,<br/>model gate, uplift gate}} -.-> B
    Q -.-> M
    Q -.-> RM
    Q -.-> UM
```

Orchestrated by **Dagster** as software-defined assets (daily schedule, lineage graph, asset checks). Storage is **DuckDB** over Parquet, so the whole warehouse is a single file and needs no cloud account. More detail: [docs/architecture.md](docs/architecture.md).

## Engineering details

**Messy data, handled the way production pipelines have to**
- The payment feed contains ~0.5% duplicate deliveries and ~3% late-arriving events, on purpose.
- Bronze ingestion is idempotent: re-running a day never double-loads it (manifest of loaded partitions).
- `stg_payments` is an incremental model (`delete+insert`) that reprocesses a 7-day lookback window, so a payment that lands days late is still captured and deduplicated.
- Tests prove it: duplicates are removed, late arrivals are kept.

**Analytics modelling**
- `fct_account_monthly`: one row per account per month-end with days past due, status buckets (current / late / PAR30 / default / paid off) and outstanding balance.
- `agent_portfolio_monthly`: balance-weighted PAR30 and collection rate per agent, for an agent league table.
- `dim_account_status_history`: SCD Type 2 history of account status, with tests for no overlapping periods and exactly one current row.

**ML that doesn't leak**
- Features are computed *as of* each month-end using only payments that had **arrived** by then (`ingested_ts`), not merely happened by then. A late payment can't leak into a past snapshot.
- A dbt test reconciles every feature row against the payments ingested by that date.
- Time-based split: train Jan to Aug 2025, validate Sep, test Oct to Nov, score Dec as the live book.
- Benchmarked against the rule the business already uses (DPD) and logistic regression; LightGBM must beat the rule on PR-AUC and clear ROC-AUC 0.85, or a **blocking** Dagster check stops the pipeline.
- Each scored account gets its top three SHAP reason codes and a risk band (top 10% high, next 20% medium).

**Causal targeting instead of risk targeting**
- A simulated randomised trial (50% of late accounts called, outcome = payment within 14 days) gives unbiased training data.
- T-learner and X-learner estimate each account's individual uplift; policies are compared on the same call budget using Qini curves and the known true effect.
- Main finding: the riskiest accounts are often the least persuadable (chronic defaulters), while recently-lapsed, mobile-money-active customers respond most. Targeting by uplift instead of risk recovers more payments with the same calls.

**Tested and continuously integrated**
- 47 dbt tests, 5 Dagster asset checks, 12 pytest tests (unit + end-to-end), ruff lint.
- GitHub Actions rebuilds everything from an empty environment on every push and weekly, fails if any quality check fails, posts the model results table to the job summary and uploads the reports as an artifact.

## Run it locally

Requires Python 3.12.

```bash
git clone https://github.com/mitra02ayan/payg-risk-platform.git
cd payg-risk-platform
python3.12 -m venv .venv && source .venv/bin/activate
make install      # pinned dependencies
make pipeline     # simulate -> lake -> dbt -> risk model -> uplift (~2 min)
make dashboard    # http://localhost:8501
```

| Command | What it does |
|---|---|
| `make ui` | Dagster UI with the asset lineage graph and check results |
| `make dbt-build` | Build and test only the dbt models |
| `make train` / `make uplift` | Retrain the risk model / rerun the uplift analysis |
| `make lint` / `make test` | Ruff and pytest |
| `make ci` | Exactly what GitHub Actions runs |

## Repository layout

```
simulator/        synthetic PAYG business generator (risk profiles, messy payment feed)
lakehouse/        idempotent bronze ingestion into partitioned Parquet + DuckDB views
dbt/models/
  staging/        cleaning, dedup, incremental payments with late-arrival lookback
  marts/          account-month snapshot, agent portfolio, SCD2 status history
  ml/             point-in-time feature table
ml/
  train.py        PAR30 roll model: LightGBM vs DPD rule vs logistic regression, SHAP, calibration
  uplift.py       collections uplift: simulated trial, T/X-learners, Qini evaluation, call list
orchestration/    Dagster assets, asset checks, daily schedule
dashboard/        Streamlit app: portfolio, agents, risk model, call list
tests/            unit + end-to-end tests
reports/          metrics JSON and charts written by each run
.github/workflows CI: lint, full rebuild, tests, results summary
```

## Limitations and next steps

- Synthetic data makes the true uplift observable, but real-world effects would be smaller and noisier; a real deployment would start with a live randomised pilot.
- Calibration is good in the high-risk deciles but over-predicts slightly at the low end; isotonic recalibration would be a cheap fix.
- DuckDB keeps this laptop-sized; the dbt models are adapter-agnostic and would move to Redshift, Snowflake or BigQuery with a profile change.
- Natural extensions: drift monitoring on live scores, a feedback loop from call outcomes into retraining, and agent-level targeting.

## License

See [LICENSE](LICENSE).
