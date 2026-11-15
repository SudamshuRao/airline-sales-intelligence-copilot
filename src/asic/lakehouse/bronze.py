"""Bronze layer: land the raw BTS files as Delta tables, as close to source as possible.

* One Delta table per source (`bronze.db1b_market`, `bronze.ontime`).
* Partitioned by year/quarter (DB1B) or year/month (On-Time).
* Idempotent: each file replaces only its own partition (`predicate` overwrite),
  so re-running a quarter never duplicates rows - the incremental-load pattern
  you'd run as a Databricks Workflow task.
* Adds audit columns `_source_file` and `_ingested_at`.

Files are streamed zip -> temp CSV -> DuckDB -> Arrow record batches -> Delta, so
memory stays flat even though each DB1B quarter is ~1.5 GB of CSV.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pyarrow as pa
from deltalake import write_deltalake

from asic import config
from asic.lakehouse.io import _record_lineage, DeltaTable

DB1B_COLS = {
    "ItinID": "BIGINT", "MktID": "BIGINT", "MktCoupons": "INTEGER", "Year": "INTEGER", "Quarter": "INTEGER",
    "OriginAirportID": "INTEGER", "OriginCityMarketID": "INTEGER", "Origin": "VARCHAR", "OriginState": "VARCHAR",
    "DestAirportID": "INTEGER", "DestCityMarketID": "INTEGER", "Dest": "VARCHAR", "DestState": "VARCHAR",
    "AirportGroup": "VARCHAR", "TkCarrierChange": "DOUBLE", "TkCarrierGroup": "VARCHAR", "OpCarrierGroup": "VARCHAR",
    "RPCarrier": "VARCHAR", "TkCarrier": "VARCHAR", "OpCarrier": "VARCHAR", "BulkFare": "DOUBLE",
    "Passengers": "DOUBLE", "MktFare": "DOUBLE", "MktDistance": "DOUBLE", "MktMilesFlown": "DOUBLE",
    "NonStopMiles": "DOUBLE", "MktGeoType": "INTEGER",
}

ONTIME_COLS = {
    "Year": "INTEGER", "Quarter": "INTEGER", "Month": "INTEGER", "FlightDate": "DATE",
    "Reporting_Airline": "VARCHAR", "Flight_Number_Reporting_Airline": "VARCHAR",
    "Origin": "VARCHAR", "OriginCityMarketID": "INTEGER", "OriginCityName": "VARCHAR",
    "Dest": "VARCHAR", "DestCityMarketID": "INTEGER", "DestCityName": "VARCHAR",
    "DepDel15": "DOUBLE", "ArrDel15": "DOUBLE", "ArrDelay": "DOUBLE", "Cancelled": "DOUBLE",
    "Diverted": "DOUBLE", "CancellationCode": "VARCHAR", "Distance": "DOUBLE",
}


def _unzip_csv(zip_path: Path, tmp: Path) -> Path:
    names = subprocess.check_output(["unzip", "-Z1", str(zip_path)]).decode().split()
    csv = next(n for n in names if n.lower().endswith(".csv"))
    subprocess.check_call(["unzip", "-o", "-q", str(zip_path), csv, "-d", str(tmp)])
    return tmp / csv


def _select_list(cols: dict[str, str]) -> str:
    # quote source names (On-Time has one with a trailing space), emit clean snake-ish aliases
    return ", ".join(f'TRY_CAST("{c}" AS {t}) AS {c.strip().lower()}' for c, t in cols.items())


def ingest_file(zip_path: Path, source: str) -> int:
    cols = DB1B_COLS if source == "db1b_market" else ONTIME_COLS
    part_cols = ["year", "quarter"] if source == "db1b_market" else ["year", "month"]
    with tempfile.TemporaryDirectory(dir=config.DATA) as td:
        csv = _unzip_csv(zip_path, Path(td))
        con = duckdb.connect()
        con.execute("SET memory_limit='3GB'; SET threads=2")
        rel = con.sql(
            f"SELECT {_select_list(cols)}, '{zip_path.name}' AS _source_file, "
            f"TIMESTAMP '{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}' AS _ingested_at "
            f"FROM read_csv('{csv.as_posix()}', header=true, all_varchar=true, null_padding=true, "
            f"ignore_errors=false)")
        # which partition does this file hold?
        keys = con.sql(f"SELECT DISTINCT {', '.join(part_cols)} FROM rel").fetchall()
        assert len(keys) == 1, f"{zip_path.name}: expected one partition, got {keys}"
        pred = " AND ".join(f"{c} = {v}" for c, v in zip(part_cols, keys[0]))
        path = config.table_path("bronze", source)
        src = (rel.to_arrow_reader(500_000) if hasattr(rel, "to_arrow_reader")
               else rel.fetch_record_batch(rows_per_batch=500_000))
        counter = {"n": 0}

        def _batches():
            for b in src:
                counter["n"] += b.num_rows
                yield b
        reader = pa.RecordBatchReader.from_batches(src.schema, _batches())
        exists = (Path(path) / "_delta_log").exists()
        write_deltalake(path, reader, mode="overwrite" if exists else "append",
                        predicate=pred if exists else None, partition_by=part_cols,
                        name=f"bronze.{source}")
        n = counter["n"]
        _record_lineage(f"bronze.{source}", [f"file://{zip_path.name}"], n, DeltaTable(path).version())
        return n


def ingested_files(source: str) -> set[str]:
    path = config.table_path("bronze", source)
    if not (Path(path) / "_delta_log").exists():
        return set()
    con = duckdb.connect()
    con.register("t", DeltaTable(path).to_pyarrow_dataset())
    return {r[0] for r in con.sql("SELECT DISTINCT _source_file FROM t").fetchall()}


def run(force: bool = False) -> None:
    for source, sub in (("db1b_market", "db1b"), ("ontime", "ontime")):
        done = set() if force else ingested_files(source)
        for z in sorted((config.RAW / sub).glob("*.zip")):
            if z.name in done:
                print(f"skip   {z.name} (already in bronze)")
                continue
            n = ingest_file(z, source)
            print(f"bronze {source:12s} {z.name}: {n:,} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-ingest files already in bronze")
    run(ap.parse_args().force)
