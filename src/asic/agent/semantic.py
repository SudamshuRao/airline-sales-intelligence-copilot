"""Query spec (what the LLM is allowed to emit) + compiler (spec -> SQL).

The LLM fills a `QuerySpec` (JSON-schema-constrained via Ollama `format=`).
`compile_spec` validates every name against semantic/metrics.yaml and builds
the SQL deterministically. Benefits:
  * no hallucinated columns or joins - invalid specs fail with an actionable error
    the agent feeds back to the LLM for one repair attempt
  * metric definitions can't drift between answers
  * the SQL is auditable and stored with every answer
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Literal

import duckdb
import yaml
from pydantic import BaseModel, Field

from asic import config


class Filter(BaseModel):
    field: str = Field(description="city | carrier | quarter | risk_tier | carrier_type | is_aa_hub_market")
    value: list[str] = Field(description="one or more values; for city use names, metro codes or airports")


class QuerySpec(BaseModel):
    dataset: Literal["sales", "reliability", "risk"]
    metrics: list[str] = Field(min_length=1)
    dimensions: list[str] = Field(default_factory=list)
    filters: list[Filter] = Field(default_factory=list)
    last_n_quarters: int | None = Field(default=None, description="restrict to the N most recent quarters")
    order_by: str | None = Field(default=None, description="a metric or dimension name")
    descending: bool = True
    limit: int = Field(default=15, ge=1, le=200)


class SpecError(ValueError):
    """Raised for specs that reference unknown names - message is shown to the LLM to repair."""


@lru_cache(maxsize=1)
def layer() -> dict:
    return yaml.safe_load((config.ROOT / "semantic" / "metrics.yaml").read_text())


def _q(v: str) -> str:
    return "'" + str(v).replace("'", "''") + "'"


def resolve_cities(con: duckdb.DuckDBPyConnection, term: str) -> list[int]:
    """Map 'Dallas' / 'DFW' / 'NYC' / 'LGA' / 'New York' to city-market ids."""
    t = term.strip()
    rows = con.execute("""
        SELECT DISTINCT city_id FROM silver.dim_city_market
        WHERE upper(city_code) = upper($1) OR upper(primary_airport) = upper($1)
        UNION
        SELECT DISTINCT city_id FROM silver.dim_airport WHERE upper(airport) = upper($1)
    """, [t]).fetchall()
    if not rows and len(t) > 3:
        rows = con.execute("""SELECT city_id FROM silver.dim_city_market
                              WHERE city_name ILIKE '%' || $1 || '%'""", [t]).fetchall()
    return [r[0] for r in rows]


def compile_spec(spec: QuerySpec, con: duckdb.DuckDBPyConnection) -> str:
    L = layer()
    ds = L["datasets"][spec.dataset]
    mdefs, dims = ds["metrics"], ds["dimensions"]
    bad_m = [m for m in spec.metrics if m not in mdefs]
    if bad_m:
        raise SpecError(f"Unknown metric(s) {bad_m} for dataset '{spec.dataset}'. Valid: {sorted(mdefs)}")
    bad_d = [d for d in spec.dimensions if d not in dims]
    if bad_d:
        raise SpecError(f"Unknown dimension(s) {bad_d} for dataset '{spec.dataset}'. Valid: {dims}")
    if spec.order_by and spec.order_by not in spec.metrics + spec.dimensions:
        raise SpecError(f"order_by '{spec.order_by}' must be one of the requested metrics or dimensions")

    where, carrier_vals, city_groups = [], [], []
    for f in spec.filters:
        vals = [str(v) for v in f.value if str(v).strip()]
        if not vals:
            continue
        if f.field == "city":
            for v in vals:
                ids = resolve_cities(con, v)
                if not ids:
                    raise SpecError(f"Could not resolve city/airport '{v}'. Use a city name, metro code or airport code.")
                city_groups.append(ids)
        elif f.field == "carrier":
            carrier_vals += [v.upper() for v in vals]
        elif f.field == "quarter":
            for v in vals:
                if not re.fullmatch(r"20\d\dQ[1-4]", v):
                    raise SpecError(f"quarter values look like 2024Q3, got '{v}'")
            where.append(f"yq IN ({', '.join(map(_q, vals))})")
        elif f.field == "risk_tier" and spec.dataset == "risk":
            where.append(f"risk_tier IN ({', '.join(_q(v.title()) for v in vals)})")
        elif f.field == "carrier_type" and spec.dataset == "sales":
            where.append(f"carrier_type IN ({', '.join(map(_q, vals))})")
        elif f.field == "is_aa_hub_market" and spec.dataset == "sales":
            where.append(f"is_aa_hub_market = {str(vals[0]).lower() in ('true', '1', 'yes')}")
        else:
            raise SpecError(f"Filter '{f.field}' is not valid for dataset '{spec.dataset}'")

    if len(city_groups) == 1:
        ids = ", ".join(map(str, city_groups[0]))
        where.append(f"(city1_id IN ({ids}) OR city2_id IN ({ids}))")
    elif len(city_groups) == 2:
        a, b = (", ".join(map(str, g)) for g in city_groups)
        where.append(f"((city1_id IN ({a}) AND city2_id IN ({b})) OR (city1_id IN ({b}) AND city2_id IN ({a})))")
    elif len(city_groups) > 2:
        raise SpecError("At most two city filters (one market) are supported")

    if spec.last_n_quarters:
        where.append(f"yq IN (SELECT DISTINCT yq FROM {ds['table']} ORDER BY yq DESC LIMIT {int(spec.last_n_quarters)})")

    dim_sql = ", ".join(spec.dimensions)
    order = spec.order_by or (spec.metrics[0] if not {"yq", "year"} & set(spec.dimensions) else
                              ("yq" if "yq" in spec.dimensions else "year"))
    direction = "DESC" if spec.descending else "ASC"
    if order in ("yq", "year", "quarter") and spec.order_by is None:
        direction = "ASC"
    metric_sql = ",\n       ".join(f"{mdefs[m]['sql']} AS {m}" for m in spec.metrics)

    if spec.dataset == "sales":
        needs_share = any(mdefs[m].get("requires_carrier") for m in spec.metrics)
        subject = {"carrier", "carrier_type"}      # "share OF what" dimensions
        type_filter = [w for w in where if w.startswith("carrier_type IN")]
        if needs_share and not carrier_vals and not type_filter and not subject & set(spec.dimensions):
            raise SpecError("market_share / revenue_share need a carrier filter (e.g. AA), a carrier_type filter, "
                            "or 'carrier' / 'carrier_type' as a dimension")
        # the share denominator is every carrier in the market, so carrier / carrier_type filters are applied
        # AFTER the totals window, never in the base WHERE
        where = [w for w in where if w not in type_filter]
        inner_dims = [d for d in spec.dimensions if d not in subject]
        part = ", ".join(inner_dims) if inner_dims else "1"
        base_where = " AND ".join(where) or "TRUE"
        post = ([f"carrier IN ({', '.join(map(_q, carrier_vals))})"] if carrier_vals else []) + type_filter
        cw = f"WHERE {' AND '.join(post)}" if post else ""
        sel_dims = (", ".join(inner_dims + ["carrier", "carrier_type"]))
        sql = f"""WITH base AS (
    SELECT {sel_dims}, market_id,
           SUM(est_passengers) AS pax, SUM(est_revenue) AS rev,
           SUM(est_passengers * avg_nonstop_miles) AS pax_miles
    FROM {ds['table']}
    WHERE {base_where}
    GROUP BY ALL
), totals AS (
    SELECT *, SUM(pax) OVER (PARTITION BY {part}) AS total_pax,
              SUM(rev) OVER (PARTITION BY {part}) AS total_rev
    FROM base
)
SELECT {dim_sql + ', ' if dim_sql else ''}{metric_sql}
FROM totals
{cw}
{'GROUP BY ' + dim_sql if dim_sql else ''}
ORDER BY {order} {direction} NULLS LAST
LIMIT {spec.limit}"""
        # ANY_VALUE(total_pax) is constant within each group because totals are partitioned by the same dims
        return _tidy(sql)

    if carrier_vals:
        if spec.dataset == "risk":
            raise SpecError("risk dataset is AA-only; drop the carrier filter")
        where.append(f"carrier IN ({', '.join(map(_q, carrier_vals))})")
    sql = f"""SELECT {dim_sql + ', ' if dim_sql else ''}{metric_sql}
FROM {ds['table']}
WHERE {' AND '.join(where) or 'TRUE'}
{'GROUP BY ' + dim_sql if dim_sql else ''}
ORDER BY {order} {direction} NULLS LAST
LIMIT {spec.limit}"""
    return _tidy(sql)


def _tidy(sql: str) -> str:
    return "\n".join(line for line in sql.splitlines() if line.strip())


def describe_for_prompt() -> str:
    """Compact text rendering of the semantic layer for the LLM system prompt."""
    L = layer()
    out = []
    for name, ds in L["datasets"].items():
        out.append(f"DATASET {name}: {' '.join(ds['description'].split())}")
        for m, d in ds["metrics"].items():
            out.append(f"  metric {m}: {' '.join(d['description'].split())}")
        out.append(f"  dimensions: {', '.join(ds['dimensions'])}")
    out.append("FILTERS:")
    for f, d in L["filters"].items():
        out.append(f"  {f}: {' '.join(d.split())}")
    out.append("CARRIERS: " + ", ".join(f"{k}={v}" for k, v in L["carriers"].items()))
    return "\n".join(out)
