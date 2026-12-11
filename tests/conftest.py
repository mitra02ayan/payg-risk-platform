import os
import sys
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"

# ml/ scripts import each other as top-level modules (python ml/uplift.py)
sys.path[:0] = [str(ROOT), str(ROOT / "ml")]


@pytest.fixture(scope="session")
def con():
    if not WAREHOUSE.exists():
        if os.getenv("REQUIRE_WAREHOUSE"):  # set in CI: a missing warehouse is a failure, not a skip
            pytest.fail("warehouse missing: the pipeline did not produce outputs")
        pytest.skip("warehouse not built; run `make pipeline` first")
    with duckdb.connect(str(WAREHOUSE), read_only=True) as c:
        yield c


def scalar(con, sql):
    return con.execute(sql).fetchone()[0]
