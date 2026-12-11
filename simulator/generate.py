"""
PAYG synthetic data simulator.

Generates a fictional pay-as-you-go solar business:
products, an agent hierarchy, customers, accounts, devices and daily payment events.
Payment behaviour follows customer risk profiles, and the payment feed deliberately
contains duplicates and late-arriving events so downstream pipelines must handle them.

Usage:
    python simulator/generate.py --customers 20000 --days 365 --seed 42
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = ["Nairobi", "Rift Valley", "Western", "Coast", "Central", "Eastern"]
CHANNELS = ["mobile_money", "mobile_money", "mobile_money", "agent_cash", "bank"]

PRODUCTS = [
    # product_id, name, price, deposit, daily_rate, term_days
    ("P01", "Lantern Pro", 4500, 500, 25, 160),
    ("P02", "Home 40", 18000, 1500, 55, 300),
    ("P03", "Home 120 + Radio", 32000, 2500, 85, 365),
    ("P04", "Home 400 + TV", 68000, 5000, 150, 420),
    ("P05", "Smartphone", 21000, 2000, 60, 320),
]

# Risk profiles: share of customers, probability of paying on a given day while active,
# and probability per day of switching into a long non-payment spell.
PROFILES = {
    "reliable": dict(share=0.55, pay_prob=0.92, lapse_prob=0.002, recover_prob=0.30),
    "irregular": dict(share=0.25, pay_prob=0.65, lapse_prob=0.008, recover_prob=0.12),
    "struggling": dict(share=0.14, pay_prob=0.45, lapse_prob=0.020, recover_prob=0.05),
    "defaulter": dict(share=0.06, pay_prob=0.35, lapse_prob=0.060, recover_prob=0.00),
}


def build_agents(rng: np.random.Generator, n_agents: int) -> pd.DataFrame:
    """Agents in a three-level hierarchy: region manager -> area manager -> sales agent."""
    rows = []
    agent_seq = 0

    def new_id() -> str:
        nonlocal agent_seq
        agent_seq += 1
        return f"AG{agent_seq:05d}"

    n_areas_per_region = max(1, n_agents // (len(REGIONS) * 25))
    for region in REGIONS:
        rm = new_id()
        rows.append((rm, region, "region_manager", None))
        for _ in range(n_areas_per_region):
            am = new_id()
            rows.append((am, region, "area_manager", rm))
    managers = [r for r in rows if r[2] == "area_manager"]
    while sum(1 for r in rows if r[2] == "sales_agent") < n_agents:
        mgr = managers[rng.integers(len(managers))]
        rows.append((new_id(), mgr[1], "sales_agent", mgr[0]))

    df = pd.DataFrame(rows, columns=["agent_id", "region", "role", "manager_id"])
    start = date(2023, 1, 1)
    df["hire_date"] = [start + timedelta(days=int(d)) for d in rng.integers(0, 900, len(df))]
    # Agent quality nudges the risk mix of the customers they sell to.
    df["quality"] = np.round(rng.beta(5, 2, len(df)), 3)
    return df


def build_customers_accounts(rng, agents, n_customers, start_date, days):
    sales_agents = agents[agents.role == "sales_agent"].reset_index(drop=True)
    product_df = pd.DataFrame(PRODUCTS, columns=["product_id", "name", "price", "deposit", "daily_rate", "term_days"])

    idx = rng.integers(0, len(sales_agents), n_customers)
    sold_by = sales_agents.iloc[idx].reset_index(drop=True)

    # Lower-quality agents sell to riskier customers.
    names = list(PROFILES)
    base = np.array([PROFILES[p]["share"] for p in names])
    profiles = []
    for q in sold_by["quality"].to_numpy():
        tilt = base * np.array([0.6 + q, 1.0, 1.6 - q, 1.8 - q])
        profiles.append(rng.choice(names, p=tilt / tilt.sum()))

    signup_offsets = rng.integers(0, max(1, days - 30), n_customers)
    signup = [start_date + timedelta(days=int(o)) for o in signup_offsets]
    product_idx = rng.choice(len(PRODUCTS), n_customers, p=[0.30, 0.28, 0.20, 0.08, 0.14])

    customers = pd.DataFrame({
        "customer_id": [f"C{i:07d}" for i in range(1, n_customers + 1)],
        "region": sold_by["region"].to_numpy(),
        "signup_date": signup,
        "segment": rng.choice(["rural", "peri_urban", "urban"], n_customers, p=[0.55, 0.30, 0.15]),
    })
    accounts = pd.DataFrame({
        "account_id": [f"A{i:08d}" for i in range(1, n_customers + 1)],
        "customer_id": customers["customer_id"],
        "agent_id": sold_by["agent_id"].to_numpy(),
        "product_id": product_df.iloc[product_idx]["product_id"].to_numpy(),
        "registration_date": signup,
        "risk_profile": profiles,  # hidden ground truth; excluded from the "operational" exports
    })
    devices = pd.DataFrame({
        "device_id": [f"D{i:08d}" for i in range(1, n_customers + 1)],
        "account_id": accounts["account_id"],
        "serial": [f"SN{v:010d}" for v in rng.integers(10**9, 10**10, n_customers)],
    })
    return product_df, customers, accounts, devices


def simulate_payments(rng, accounts, product_df, start_date, days):
    """Day-by-day simulation of how PAYG customers really pay.

    A device works while it has credit. Customers top up when credit is about to run out
    (with a probability set by their risk profile), occasionally top up early, can fall into
    long non-payment spells (lapse) and may recover. The device unlocks permanently once the
    full price is paid.
    """
    prod = product_df.set_index("product_id")
    end_date = start_date + timedelta(days=days - 1)
    events = []
    pay_seq = 0
    topup_days = np.array([1, 3, 7, 7, 7, 14, 14, 30])

    for acc in accounts.itertuples(index=False):
        p = PROFILES[acc.risk_profile]
        pr = prod.loc[acc.product_id]
        rate = float(pr.daily_rate)
        balance = float(pr.price - pr.deposit)
        day = acc.registration_date

        # Deposit on registration day (includes a few days of starting credit)
        pay_seq += 1
        events.append((pay_seq, acc.account_id, float(pr.deposit), "mobile_money", day))
        credit_until = day + timedelta(days=7)
        lapsed = False

        day += timedelta(days=1)
        while day <= end_date and balance > 0:
            if lapsed:
                if rng.random() < p["recover_prob"] / 7:
                    lapsed = False
                else:
                    day += timedelta(days=1)
                    continue
            elif rng.random() < p["lapse_prob"] / 3:
                lapsed = True
                day += timedelta(days=1)
                continue

            needs_topup = (credit_until - day).days <= 1
            if (needs_topup and rng.random() < p["pay_prob"]) or (not needs_topup and rng.random() < 0.01):
                n_days = int(rng.choice(topup_days))
                amount = min(balance, n_days * rate)
                pay_seq += 1
                events.append((pay_seq, acc.account_id, round(amount, 2), str(rng.choice(CHANNELS)), day))
                balance -= amount
                credit_until = max(credit_until, day) + timedelta(days=int(round(amount / rate)))
            day += timedelta(days=1)

    df = pd.DataFrame(events, columns=["seq", "account_id", "amount", "channel", "event_date"])
    seconds = rng.integers(6 * 3600, 22 * 3600, len(df))
    df["event_ts"] = [datetime.combine(d, time()) + timedelta(seconds=int(s))
                      for d, s in zip(df["event_date"], seconds, strict=True)]
    df["payment_id"] = [f"PAY{s:010d}" for s in df["seq"]]

    # Ingestion lag: most arrive within minutes, ~3% arrive 1-5 days late (late-arriving data).
    lag_min = rng.exponential(4, len(df))
    late = rng.random(len(df)) < 0.03
    lag_min[late] = rng.integers(24 * 60, 5 * 24 * 60, late.sum())
    df["ingested_ts"] = df["event_ts"] + pd.to_timedelta(lag_min, unit="m")

    # ~0.5% duplicate deliveries of the same payment (same payment_id, later ingest time).
    dup = df.sample(frac=0.005, random_state=int(rng.integers(1_000_000_000)))
    dup = dup.assign(ingested_ts=dup["ingested_ts"] + pd.to_timedelta(rng.integers(1, 120, len(dup)), unit="m"))
    df = pd.concat([df, dup], ignore_index=True)

    return df[["payment_id", "account_id", "amount", "channel", "event_ts", "ingested_ts"]].sort_values("ingested_ts")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--customers", type=int, default=20000)
    ap.add_argument("--agents", type=int, default=400)
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--start", type=str, default="2025-01-01")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="data/raw")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    start_date = date.fromisoformat(args.start)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    agents = build_agents(rng, args.agents)
    products, customers, accounts, devices = build_customers_accounts(rng, agents, args.customers, start_date, args.days)
    payments = simulate_payments(rng, accounts, products, start_date, args.days)

    agents.drop(columns=["quality"]).to_csv(out / "agents.csv", index=False)
    products.to_csv(out / "products.csv", index=False)
    customers.to_csv(out / "customers.csv", index=False)
    accounts.drop(columns=["risk_profile"]).to_csv(out / "accounts.csv", index=False)
    devices.to_csv(out / "devices.csv", index=False)
    payments.to_csv(out / "payments.csv", index=False)
    # Ground truth kept separately for evaluating the risk model later.
    accounts[["account_id", "risk_profile"]].to_csv(out / "_ground_truth_risk.csv", index=False)

    dupes = payments["payment_id"].duplicated().sum()
    late = ((payments["ingested_ts"] - payments["event_ts"]) > pd.Timedelta(days=1)).sum()
    print(f"agents={len(agents):,} customers={len(customers):,} accounts={len(accounts):,}")
    print(f"payments={len(payments):,} (duplicates={dupes:,}, late_arriving={late:,})")
    print(f"written to {out.resolve()}")


if __name__ == "__main__":
    main()
