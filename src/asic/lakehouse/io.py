"""Thin Delta Lake I/O layer (delta-rs) + DuckDB query helper.

Every write goes through `write_table`, which
  * writes a Delta table (ACID, versioned, time-travel - same format Databricks uses),
  * attaches table/column comments from the governance catalog as Delta metadata,
  * appends a lineage record (inputs -> output, row count, Delta version, code ref).

This is the local equivalent of a Unity Catalog managed table + system lineage.
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from typing import Iterable

import duckdb
import pyarrow as pa
from deltalake import DeltaTable, write_deltalake

from asic import config
from asic.governance import catalog


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "uncommitted"


def write_table(df, layer: str, name: str, inputs: Iterable[str] = (), mode: str = "overwrite",
                partition_by: list[str] | None = None) -> int:
    """Write an Arrow table / DuckDB relation / Polars frame to Delta and record lineage."""
    counter = {"n": 0}
    if isinstance(df, duckdb.DuckDBPyRelation):
        # stream record batches so 100M-row tables never sit in memory at once
        src = df.to_arrow_reader(250_000) if hasattr(df, "to_arrow_reader") else df.fetch_record_batch(250_000)

        def _gen():
            for b in src:
                counter["n"] += b.num_rows
                yield b
        data = pa.RecordBatchReader.from_batches(src.schema, _gen())
    else:
        if not isinstance(df, pa.Table):          # pandas / polars
            df = df.to_arrow() if hasattr(df, "to_arrow") else pa.Table.from_pandas(df, preserve_index=False)
        data, counter["n"] = df, df.num_rows
    path = config.table_path(layer, name)
    meta = catalog.table_meta(f"{layer}.{name}")
    write_deltalake(path, data, mode=mode, partition_by=partition_by, schema_mode="overwrite",
                    name=f"{layer}.{name}", description=meta.get("description", ""))
    version = DeltaTable(path).version()
    _record_lineage(f"{layer}.{name}", list(inputs), counter["n"], version)
    return counter["n"]


def _record_lineage(output: str, inputs: list[str], rows: int, version: int) -> None:
    rec = pa.table({
        "output_table": [output],
        "input_tables": [json.dumps(inputs)],
        "row_count": [rows],
        "delta_version": [version],
        "code_version": [_git_sha()],
        "written_at": [datetime.now(timezone.utc).isoformat(timespec="seconds")],
    })
    write_deltalake(config.table_path("governance", "lineage"), rec, mode="append")


def read_table(layer: str, name: str) -> pa.Table:
    return DeltaTable(config.table_path(layer, name)).to_pyarrow_table()


def connect(layers: tuple[str, ...] = ("bronze", "silver", "gold", "governance")) -> duckdb.DuckDBPyConnection:
    """DuckDB connection with every Delta table exposed as a view `<layer>.<table>`.

    delta-rs resolves the Delta log to a PyArrow dataset (so we always read the
    current snapshot), and DuckDB scans it lazily with predicate/projection pushdown.
    """
    con = duckdb.connect()
    for layer in layers:
        d = config.LAKE / layer
        if not d.exists():
            continue
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {layer}")
        for t in sorted(p for p in d.iterdir() if (p / "_delta_log").exists()):
            ds = DeltaTable(str(t)).to_pyarrow_dataset()
            tmp = f"__{layer}_{t.name}"
            con.register(tmp, ds)
            con.execute(f"CREATE OR REPLACE VIEW {layer}.{t.name} AS SELECT * FROM {tmp}")
    return con
