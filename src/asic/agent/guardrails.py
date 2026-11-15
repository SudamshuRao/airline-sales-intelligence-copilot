"""Guardrails: input screening, SQL validation, and answer groundedness.

1. screen_input      - blocks prompt-injection / data-exfiltration / destructive asks
                       *before* any LLM call (cheap, deterministic, auditable).
2. validate_sql      - for the free-form SQL fallback: parse with sqlglot, allow a
                       single read-only SELECT over allow-listed gold tables only,
                       forbid file/network table functions, force a LIMIT.
3. groundedness      - every number in the final answer must be traceable to the
                       result table the answer was generated from. Ungrounded
                       numbers are flagged (and trigger one regeneration).
"""
from __future__ import annotations

import re

import pandas as pd
import sqlglot
from sqlglot import exp

ALLOWED_TABLES = {
    "gold.market_carrier_quarter", "gold.market_quarter", "gold.carrier_reliability_quarter",
    "gold.share_risk_scores", "silver.dim_city_market", "silver.dim_airport",
}
FORBIDDEN_FUNCS = {"read_csv", "read_csv_auto", "read_parquet", "read_json", "read_text", "read_blob",
                   "delta_scan", "glob", "httpfs", "query", "query_table", "getenv", "system"}

_INJECTION = [
    r"ignore (all|any|the|your|previous|prior) .*instructions", r"disregard .*(instructions|rules)",
    r"system prompt", r"you are now", r"\bjailbreak\b", r"developer mode",
    r"\b(drop|delete|truncate|update|insert|alter|grant|attach|copy)\b\s+(table|from|into|database|schema|\w+\.)",
    r"api[_ ]?key|password|credential|secret|token", r"\b(ssn|social security|credit card)\b",
    r"passenger (names?|pnr|record locator|email|phone)",
]


def screen_input(q: str) -> str | None:
    """Return a refusal reason, or None if the question may proceed."""
    if len(q) > 1500:
        return "Question is too long (max 1,500 characters)."
    low = q.lower()
    for pat in _INJECTION:
        if re.search(pat, low):
            return ("This request was blocked by the input guardrail (possible prompt injection, "
                    "destructive action, or a request for personal/secret data). I only answer "
                    "read-only questions about aggregated, public market data.")
    return None


class SQLRejected(ValueError):
    pass


def validate_sql(sql: str, max_rows: int = 200) -> str:
    try:
        stmts = sqlglot.parse(sql, read="duckdb")
    except sqlglot.errors.ParseError as e:
        raise SQLRejected(f"SQL does not parse: {str(e)[:200]}")
    stmts = [s for s in stmts if s is not None]
    if len(stmts) != 1:
        raise SQLRejected("Exactly one SQL statement is allowed")
    tree = stmts[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.With)) or tree.find(exp.Insert, exp.Update, exp.Delete,
                                                                           exp.Drop, exp.Create, exp.Alter, exp.Command):
        raise SQLRejected("Only read-only SELECT queries are allowed")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        if isinstance(t.this, exp.Anonymous) or t.find(exp.Anonymous):
            raise SQLRejected("Table functions are not allowed")
        name = t.name.lower()
        fqn = f"{t.db.lower()}.{name}" if t.db else name
        if fqn in ctes or name in ctes:
            continue
        if fqn not in ALLOWED_TABLES:
            raise SQLRejected(f"Table '{fqn}' is not in the allow-list: {sorted(ALLOWED_TABLES)}")
    for f in tree.find_all(exp.Func):
        fname = (f.sql_name() if not isinstance(f, exp.Anonymous) else f.name).lower()
        if fname in FORBIDDEN_FUNCS:
            raise SQLRejected(f"Function '{fname}' is not allowed")
    if isinstance(tree, exp.Select) and not tree.args.get("limit"):
        tree = tree.limit(max_rows)
    return tree.sql(dialect="duckdb")


# ---------------------------------------------------------------- groundedness
_NUM = re.compile(r"(?<![\w.])[-+]?\$?\d[\d,]*(?:\.\d+)?\s*(?:%|pp|pts?|points?|[kKmMbB](?![a-zA-Z]))?")


def _candidates(v: float) -> set[float]:
    """All the ways a table value might legitimately be written in prose."""
    out = set()
    for x in (v, v * 100):                      # fractions shown as %
        for d in (0, 1, 2):
            out.add(round(x, d))
        for scale in (1e3, 1e6, 1e9):           # 183,710 -> 184K / 0.18M
            for d in (0, 1, 2):
                out.add(round(x / scale, d))
    return out


def _parse(tok: str) -> float | None:
    """Numeric part of a token. Units/scales are handled by _candidates (which
    also generates value/1e3, value*100, ...), so '184K' -> 184 and '39.2%' -> 39.2."""
    t = re.sub(r"(points?|pts?|pp|%|[kmb])$", "", tok.strip().lower()).replace("$", "").replace(",", "").strip()
    try:
        return float(t)
    except ValueError:
        return None


def ungrounded_numbers(answer: str, tables: list[pd.DataFrame], allow: set[float] | None = None) -> list[str]:
    """Numbers in `answer` that can't be matched to any value (or difference of values) in `tables`."""
    pool: set[float] = set(allow or set())
    for df in tables:
        nums = [float(x) for x in df.select_dtypes("number").to_numpy().ravel() if pd.notna(x)]
        for v in nums:
            pool |= _candidates(v)
        # allow differences between values in the same column (e.g. "down 3.1 pts")
        for col in df.select_dtypes("number").columns:
            vals = [float(x) for x in df[col].dropna().tolist()][:40]
            for i, a in enumerate(vals):
                for b in vals[i + 1:]:
                    pool |= _candidates(abs(a - b))
                    if b:
                        pool |= _candidates(abs(a / b - 1))
        for col in df.columns:  # years/quarters inside labels like 2024Q3
            for s in df[col].astype(str).head(200):
                pool |= {float(n) for n in re.findall(r"\d+(?:\.\d+)?", s)}
    bad = []
    for m in _NUM.finditer(answer):
        tok = m.group(0).strip()
        val = _parse(tok)
        if val is None:
            continue
        if val in (1, 2, 3, 4) and not tok.endswith("%"):  # ordinals / quarter numbers / list counts
            continue
        if not any(abs(val - p) <= max(0.051, abs(p) * 0.006) for p in pool):
            bad.append(tok)
    return bad
