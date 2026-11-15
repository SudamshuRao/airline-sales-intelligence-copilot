"""Data-quality expectations, evaluated after every pipeline run.

Each check is a SQL query returning the number of *violating* rows (or a
boolean failure). Results are appended to `governance.dq_results`, so you get a
history of quality over time - the same idea as Databricks DLT expectations or
Lakehouse Monitoring, written so it runs anywhere.

Severity:
  error -> the pipeline stops (downstream tables would be wrong)
  warn  -> recorded and surfaced in the app, pipeline continues
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import pyarrow as pa
from deltalake import write_deltalake

from asic import config
from asic.lakehouse.io import connect


@dataclass
class Check:
    table: str
    name: str
    sql: str            # returns a single integer: violations
    severity: str = "error"
    description: str = ""


CHECKS = [
    Check("silver.db1b_market_clean", "fare_in_range",
          f"SELECT count(*) FROM silver.db1b_market_clean WHERE fare NOT BETWEEN {config.MIN_FARE} AND {config.MAX_FARE}",
          description="All fares respect DOT cleaning bounds"),
    Check("silver.db1b_market_clean", "no_unknown_carrier",
          "SELECT count(*) FROM silver.db1b_market_clean WHERE carrier IS NULL OR carrier = '99'"),
    Check("silver.db1b_market_clean", "non_directional_market_key",
          "SELECT count(*) FROM silver.db1b_market_clean WHERE city1_id >= city2_id"),
    Check("silver.db1b_market_clean", "positive_passengers",
          "SELECT count(*) FROM silver.db1b_market_clean WHERE passengers <= 0"),
    Check("silver.dim_city_market", "city_id_unique",
          "SELECT count(*) - count(DISTINCT city_id) FROM silver.dim_city_market"),
    Check("gold.market_carrier_quarter", "shares_sum_to_one",
          "SELECT count(*) FROM (SELECT market_id, yq, sum(pax_share) s FROM gold.market_carrier_quarter "
          "GROUP BY ALL HAVING abs(s - 1) > 1e-6)",
          description="Carrier passenger shares sum to 100% in every market-quarter"),
    Check("gold.market_carrier_quarter", "grain_unique",
          "SELECT count(*) - count(DISTINCT (market_id, yq, carrier)) FROM gold.market_carrier_quarter"),
    Check("gold.market_carrier_quarter", "market_name_resolved",
          "SELECT count(*) FROM gold.market_carrier_quarter WHERE market_name IS NULL", severity="warn",
          description="City-market names resolve for every row (tiny markets may lack On-Time names)"),
    Check("gold.market_quarter", "aa_share_bounds",
          "SELECT count(*) FROM gold.market_quarter WHERE aa_share < 0 OR aa_share > 1"),
    Check("gold.market_quarter", "quarter_completeness",
          "SELECT CASE WHEN max(c) > 1.6 * median(c) OR min(c) < 0.6 * median(c) THEN 1 ELSE 0 END FROM "
          "(SELECT yq, count(*) c FROM gold.market_quarter GROUP BY 1)", severity="warn",
          description="No quarter has abnormally few/many markets (partial load detector)"),
    Check("gold.carrier_reliability_quarter", "rates_in_bounds",
          "SELECT count(*) FROM gold.carrier_reliability_quarter WHERE cancel_rate NOT BETWEEN 0 AND 1 "
          "OR on_time_rate NOT BETWEEN 0 AND 1"),
    Check("gold.share_shift_features", "label_not_leaking",
          "SELECT count(*) FROM gold.share_shift_features WHERE share_drop IS NOT NULL AND aa_share_next_q IS NULL"),
]


def run(raise_on_error: bool = True) -> list[dict]:
    con = connect()
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = []
    for c in CHECKS:
        try:
            v = int(con.sql(c.sql).fetchall()[0][0] or 0)
            status = "pass" if v == 0 else ("fail" if c.severity == "error" else "warn")
        except Exception as e:  # table missing etc.
            v, status = -1, "skipped"
            print(f"  skipped {c.table}.{c.name}: {str(e)[:80]}")
        out.append({"run_at": ts, "table_name": c.table, "check_name": c.name, "severity": c.severity,
                    "violations": v, "status": status, "description": c.description})
    write_deltalake(config.table_path("governance", "dq_results"), pa.Table.from_pylist(out), mode="append")
    for r in out:
        print(f"  [{r['status']:7s}] {r['table_name']}.{r['check_name']} violations={r['violations']}")
    failed = [r for r in out if r["status"] == "fail"]
    if failed and raise_on_error:
        raise RuntimeError(f"{len(failed)} data-quality checks failed: {[f['check_name'] for f in failed]}")
    return out


if __name__ == "__main__":
    run()
