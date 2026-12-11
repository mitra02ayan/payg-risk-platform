"""
Bronze ingestion: raw CSV drops -> partitioned Parquet lake -> DuckDB warehouse views.

- Reference tables (agents, products, customers, accounts, devices) are snapshotted as-is.
- Payments are written as Parquet partitioned by ingest_date (Hive layout), so later
  incremental models can read only new partitions.
- Every run is idempotent: a manifest records which ingest_date partitions are loaded,
  and re-running skips them unless --full-refresh is passed.
- No cleaning happens here on purpose: bronze keeps the data exactly as received,
  duplicates and late arrivals included. Cleaning belongs to the staging layer (dbt).

Usage:
    python lakehouse/ingest_bronze.py
    python lakehouse/ingest_bronze.py --full-refresh
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb

RAW = Path("data/raw")
LAKE = Path("data/lake/bronze")
WAREHOUSE = Path("data/warehouse.duckdb")
MANIFEST = LAKE / "_manifest.json"
REFERENCE_TABLES = ["agents", "products", "customers", "accounts", "devices"]


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {"payments_partitions": [], "runs": []}


def save_manifest(m: dict) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-refresh", action="store_true", help="drop the bronze lake and reload everything")
    args = ap.parse_args()

    if args.full_refresh and LAKE.exists():
        shutil.rmtree(LAKE)
    LAKE.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    con = duckdb.connect(str(WAREHOUSE))
    started = time.perf_counter()

    # 1) Reference snapshots (small; always overwritten)
    for t in REFERENCE_TABLES:
        src = RAW / f"{t}.csv"
        dst = LAKE / t
        dst.mkdir(parents=True, exist_ok=True)
        con.execute(f"COPY (SELECT * FROM read_csv_auto('{src}', header=true)) "
                    f"TO '{dst}/{t}.parquet' (FORMAT parquet)")

    # 2) Payments: only partitions not already loaded
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE incoming AS
        SELECT *, CAST(ingested_ts AS DATE) AS ingest_date
        FROM read_csv_auto('{RAW / "payments.csv"}', header=true,
                           types={{'event_ts':'TIMESTAMP','ingested_ts':'TIMESTAMP'}})
    """)
    all_parts = [str(r[0]) for r in con.execute("SELECT DISTINCT ingest_date FROM incoming ORDER BY 1").fetchall()]
    loaded = set(manifest["payments_partitions"])
    new_parts = [p for p in all_parts if p not in loaded]

    rows_written = 0
    if new_parts:
        con.execute("CREATE OR REPLACE TEMP TABLE to_write AS SELECT * FROM incoming WHERE CAST(ingest_date AS VARCHAR) IN "
                    f"({','.join(repr(p) for p in new_parts)})")
        rows_written = con.execute("SELECT COUNT(*) FROM to_write").fetchone()[0]
        con.execute(f"COPY to_write TO '{LAKE / 'payments'}' "
                    "(FORMAT parquet, PARTITION_BY (ingest_date), APPEND true)")
        manifest["payments_partitions"] = sorted(loaded | set(new_parts))

    # 3) Warehouse views over the lake (schema 'bronze')
    con.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    for t in REFERENCE_TABLES:
        con.execute(f"CREATE OR REPLACE VIEW bronze.{t} AS SELECT * FROM read_parquet('{(LAKE / t).resolve()}/*.parquet')")
    con.execute(f"""CREATE OR REPLACE VIEW bronze.payments AS
        SELECT * FROM read_parquet('{(LAKE / 'payments').resolve()}/*/*.parquet', hive_partitioning=true)""")

    # 4) Run summary
    total = con.execute("SELECT COUNT(*) FROM bronze.payments").fetchone()[0]
    dupes = con.execute("SELECT COUNT(*) - COUNT(DISTINCT payment_id) FROM bronze.payments").fetchone()[0]
    late = con.execute("SELECT COUNT(*) FROM bronze.payments WHERE ingested_ts - event_ts > INTERVAL 1 DAY").fetchone()[0]
    elapsed = round(time.perf_counter() - started, 2)

    manifest["runs"].append({
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "new_partitions": len(new_parts), "rows_written": rows_written, "seconds": elapsed,
    })
    save_manifest(manifest)
    con.close()

    print(f"new payment partitions: {len(new_parts)} | rows written: {rows_written:,} | {elapsed}s")
    print(f"bronze.payments total: {total:,} (duplicate rows: {dupes:,}, late-arriving: {late:,})")
    print(f"warehouse: {WAREHOUSE}")


if __name__ == "__main__":
    main()
