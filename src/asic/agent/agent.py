"""Sales Intelligence Copilot - the agent loop.

    question
      -> input guardrail (deterministic)
      -> PLAN   (LLM, JSON-schema constrained): intent + QuerySpec / market / term
      -> ACT    (tools, deterministic): compile spec -> SQL -> DuckDB over Delta
                 | market brief data pack | definition lookup | guarded free SQL
      -> repair (if the spec fails validation, the error goes back to the LLM once)
      -> ANSWER (LLM) grounded only in the returned tables
      -> groundedness check (every number traceable) -> 1 regeneration if needed
      -> audit log row (question, plan, SQL, rows, latency, model, flags) to Delta

Every answer carries its SQL and result table, so a sales leader can see
exactly where a number came from.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Literal

import pandas as pd
import pyarrow as pa
from deltalake import write_deltalake
from pydantic import BaseModel, Field, PrivateAttr, ValidationError

from asic import config
from asic.agent import guardrails as gr
from asic.agent.llm import LLM, OllamaLLM
from asic.agent.semantic import Filter, QuerySpec, SpecError, compile_spec, describe_for_prompt, layer
from asic.lakehouse.io import connect


class Plan(BaseModel):
    intent: Literal["metric_query", "market_brief", "definition", "sql", "out_of_scope"]
    query: QuerySpec | None = None
    market: list[str] | None = Field(default=None, description="market_brief: two cities, e.g. ['DFW','NYC']")
    term: str | None = Field(default=None, description="definition: the metric/term to define")
    sql: str | None = Field(default=None, description="sql intent only: one DuckDB SELECT over allowed tables")
    _raw: str | None = PrivateAttr(default=None)


@dataclass
class Answer:
    question: str
    text: str
    intent: str = ""
    plan: dict | None = None
    sql: list[str] = field(default_factory=list)
    tables: list[pd.DataFrame] = field(default_factory=list)
    ungrounded: list[str] = field(default_factory=list)
    status: str = "ok"                    # ok | blocked | error | out_of_scope
    latency_s: float = 0.0
    steps: list[dict] = field(default_factory=list)
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])


FEW_SHOT = [
    ("What is AA's market share between Dallas and New York over time?",
     {"intent": "metric_query", "query": {"dataset": "sales", "metrics": ["market_share", "passengers"],
      "dimensions": ["yq"], "filters": [{"field": "city", "value": ["DFW"]}, {"field": "city", "value": ["NYC"]},
                                        {"field": "carrier", "value": ["AA"]}]}}),
    ("Who are the biggest carriers in CLT-LGA last quarter, and their fares?",
     {"intent": "metric_query", "query": {"dataset": "sales", "metrics": ["passengers", "market_share", "avg_fare"],
      "dimensions": ["carrier"], "filters": [{"field": "city", "value": ["CLT"]}, {"field": "city", "value": ["LGA"]}],
      "last_n_quarters": 1, "order_by": "passengers"}}),
    ("Which markets are at highest risk of losing share?",
     {"intent": "metric_query", "query": {"dataset": "risk", "metrics": ["risk_probability", "aa_share", "aa_share_yoy_chg"],
      "dimensions": ["market_name", "top_competitor"], "order_by": "risk_probability", "limit": 10}}),
    ("How reliable was American vs Southwest out of Chicago in 2024Q4?",
     {"intent": "metric_query", "query": {"dataset": "reliability", "metrics": ["on_time_rate", "cancel_rate", "flights"],
      "dimensions": ["carrier"], "filters": [{"field": "city", "value": ["Chicago"]},
      {"field": "carrier", "value": ["AA", "WN"]}, {"field": "quarter", "value": ["2024Q4"]}]}}),
    ("Give me a briefing on Miami to Los Angeles", {"intent": "market_brief", "market": ["MIA", "LAX"]}),
    ("How do you define yield?", {"intent": "definition", "term": "yield_cents_per_mile"}),
    ("What's the weather in Dallas?", {"intent": "out_of_scope"}),
]


def _system_prompt(latest: str, first: str) -> str:
    shots = "\n".join(f"Q: {q}\nA: {json.dumps(a)}" for q, a in FEW_SHOT)
    return f"""You are the planning step of an airline sales-intelligence copilot for American Airlines (AA).
Turn the user's question into a JSON plan. You never answer the question yourself.

Data covers US domestic O&D markets, {first} to {latest} (latest quarter = {latest}).
"last quarter"/"latest"/"now" -> last_n_quarters: 1. "over time"/"trend" -> dimensions ["yq"].
"last year" -> last_n_quarters: 4. Use carrier codes (American=AA, Delta=DL, United=UA, Southwest=WN, JetBlue=B6,
Spirit=NK, Frontier=F9, Alaska=AS). A market between two places = two separate city filters.

intents:
- metric_query: any numeric question answerable from the semantic layer below (fill "query").
- market_brief: user wants a briefing / summary / account-planning view of ONE market (fill "market" with two places).
- definition: user asks what a metric or term means (fill "term").
- sql: ONLY if the question needs numbers the semantic layer cannot express (fill "sql" with one DuckDB SELECT over
  gold.market_carrier_quarter, gold.market_quarter, gold.carrier_reliability_quarter, gold.share_risk_scores).
- out_of_scope: not about airline markets, sales, fares, share, reliability or risk.

SEMANTIC LAYER (use only these names):
{describe_for_prompt()}

EXAMPLES:
{shots}"""


ANSWER_SYS = """You are an airline sales-intelligence analyst writing for American Airlines sales leaders.
Answer the question using ONLY the data tables provided. Rules:
- Every number you write must come from the tables (you may round; shares as percentages with 1 decimal;
  passengers as e.g. 184K; fares as $289). Never invent or estimate numbers that are not in the tables.
- Lead with the direct answer, then 1-3 supporting points. Max 120 words. Plain prose, no tables.
- Name the quarter(s) the numbers refer to.
- Passengers/revenue are estimates from DOT's 10% ticket sample; mention this only if precision matters."""

BRIEF_SYS = """You are an airline sales-intelligence analyst. Write a market briefing for an American Airlines
sales manager using ONLY the data provided. Use these four headed sections, each 2-4 sentences:
**Position** (AA share, rank, trend), **Competition** (who is gaining, fares vs AA), **Reliability & risk**
(on-time vs competitors, model risk and its drivers if provided), **Suggested focus** (2 concrete sales actions,
labelled as suggestions). Every number must come from the data; round sensibly; no invented figures."""


class Copilot:
    def __init__(self, llm: LLM | None = None, audit: bool = True):
        self.llm = llm or OllamaLLM()
        self.con = connect(("silver", "gold"))
        self.audit = audit
        yqs = [r[0] for r in self.con.sql("SELECT DISTINCT yq FROM gold.market_quarter ORDER BY yq").fetchall()]
        self.first_q, self.latest_q = yqs[0], yqs[-1]
        self.system = _system_prompt(self.latest_q, self.first_q)

    # ---------------------------------------------------------------- public
    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        ans = Answer(question=question, text="")
        try:
            if reason := gr.screen_input(question):
                ans.text, ans.status, ans.intent = reason, "blocked", "blocked"
            else:
                plan = self._plan(question, ans)
                ans.intent, ans.plan = plan.intent, plan.model_dump(exclude_none=True)
                handler = {"metric_query": self._metric, "market_brief": self._brief, "definition": self._define,
                           "sql": self._sql, "out_of_scope": self._oos}[plan.intent]
                handler(question, plan, ans)
        except Exception as e:  # never crash the UI; log it
            ans.status, ans.text = "error", f"Sorry - I couldn't answer that ({type(e).__name__}: {str(e)[:200]})."
        ans.latency_s = round(time.perf_counter() - t0, 2)
        if self.audit:
            self._log(ans)
        return ans

    # ---------------------------------------------------------------- steps
    def _step(self, ans: Answer, name: str, t0: float, **kw):
        ans.steps.append({"step": name, "ms": round(1000 * (time.perf_counter() - t0)), **kw})

    def _plan(self, question: str, ans: Answer, error: str | None = None, prev: str | None = None) -> Plan:
        t0 = time.perf_counter()
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": f"Q: {question}\nA:"}]
        if error:
            msgs += [{"role": "assistant", "content": prev or ""},
                     {"role": "user", "content": f"That plan failed validation: {error}\nReturn a corrected JSON plan."}]
        raw = self.llm.chat(msgs, schema=Plan.model_json_schema())
        try:
            plan = Plan.model_validate_json(raw)
        except ValidationError as e:
            if error:   # already a repair attempt
                raise
            self._step(ans, "plan_invalid_json", t0)
            return self._plan(question, ans, error=str(e)[:400], prev=raw)
        self._step(ans, "plan" if not error else "plan_repair", t0, intent=plan.intent)
        plan._raw = raw
        return plan

    def _run_spec(self, spec: QuerySpec, ans: Answer) -> pd.DataFrame:
        t0 = time.perf_counter()
        sql = compile_spec(spec, self.con)
        df = self.con.sql(sql).df()
        ans.sql.append(sql)
        self._step(ans, "query", t0, rows=len(df), dataset=spec.dataset)
        return df

    def _metric(self, question: str, plan: Plan, ans: Answer):
        if plan.query is None:
            raise SpecError("metric_query plan is missing 'query'")
        try:
            df = self._run_spec(plan.query, ans)
        except SpecError as e:   # one repair round-trip with the exact validation error
            plan = self._plan(question, ans, error=str(e), prev=getattr(plan, "_raw", None))
            ans.plan = plan.model_dump(exclude_none=True)
            if plan.intent != "metric_query" or plan.query is None:
                return {"market_brief": self._brief, "definition": self._define, "sql": self._sql,
                        "out_of_scope": self._oos}.get(plan.intent, self._oos)(question, plan, ans)
            df = self._run_spec(plan.query, ans)
        ans.tables.append(df)
        if df.empty:
            ans.text = ("No data matched that question (check the market, carrier or quarter - data covers "
                        f"{self.first_q} to {self.latest_q}, US domestic O&D markets).")
            return
        self._write(question, ans, ANSWER_SYS, self._tables_md(ans.tables))

    def _brief(self, question: str, plan: Plan, ans: Answer):
        places = (plan.market or [])[:2]
        if len(places) != 2:
            raise SpecError("market_brief needs exactly two places")
        city = [Filter(field="city", value=[p]) for p in places]
        last4 = QuerySpec(dataset="sales", metrics=["market_share", "avg_fare", "passengers"], dimensions=["yq"],
                          filters=city + [Filter(field="carrier", value=["AA"])], last_n_quarters=6)
        comp = QuerySpec(dataset="sales", metrics=["passengers", "market_share", "avg_fare"], dimensions=["carrier"],
                         filters=city, last_n_quarters=1, order_by="passengers", limit=6)
        rel = QuerySpec(dataset="reliability", metrics=["on_time_rate", "cancel_rate", "flights"], dimensions=["carrier"],
                        filters=city, last_n_quarters=1, order_by="flights", limit=6)
        for s in (last4, comp, rel):
            ans.tables.append(self._run_spec(s, ans))
        risk = self._risk_for_market(places)
        if risk is not None:
            ans.tables.append(risk)
        if ans.tables[0].empty:
            ans.text = f"I couldn't find an AA market between {places[0]} and {places[1]}."
            return
        names = ["AA trend (last 6 quarters)", "Carriers, latest quarter", "Nonstop reliability, latest quarter",
                 "Share-shift model score"]
        self._write(question, ans, BRIEF_SYS, self._tables_md(ans.tables, names), max_words=260)

    def _risk_for_market(self, places: list[str]) -> pd.DataFrame | None:
        from asic.agent.semantic import resolve_cities
        a, b = (resolve_cities(self.con, p) for p in places)
        if not a or not b:
            return None
        df = self.con.sql(f"""
            SELECT market_name, yq, risk_probability, risk_tier, top_risk_drivers
            FROM gold.share_risk_scores
            WHERE (city1_id IN ({','.join(map(str, a))}) AND city2_id IN ({','.join(map(str, b))}))
               OR (city1_id IN ({','.join(map(str, b))}) AND city2_id IN ({','.join(map(str, a))}))""").df()
        if df.empty:
            return None
        drivers = json.loads(df.top_risk_drivers.iloc[0] or "[]")
        df["top_risk_drivers"] = "; ".join(f"{d['label']} ({d['value']})" for d in drivers) or "none"
        return df

    def _define(self, question: str, plan: Plan, ans: Answer):
        term = (plan.term or "").lower().replace(" ", "_")
        hits = []
        for ds_name, ds in layer()["datasets"].items():
            for m, d in ds["metrics"].items():
                if term and (term in m or m in term):
                    hits.append(f"**{m}** ({ds_name}): {' '.join(d['description'].split())}  \n"
                                f"Definition: `{d['sql']}` over `{ds['table']}`")
        ans.text = "\n\n".join(hits) if hits else (
            f"'{plan.term}' isn't a governed metric. Available metrics: " +
            ", ".join(sorted({m for ds in layer()['datasets'].values() for m in ds['metrics']})))

    def _sql(self, question: str, plan: Plan, ans: Answer):
        t0 = time.perf_counter()
        try:
            safe = gr.validate_sql(plan.sql or "")
        except gr.SQLRejected as e:
            self._step(ans, "sql_rejected", t0, reason=str(e))
            ans.status, ans.text = "blocked", f"The generated SQL was rejected by the guardrail: {e}"
            return
        df = self.con.sql(safe).df()
        ans.sql.append(safe)
        ans.tables.append(df)
        self._step(ans, "free_sql", t0, rows=len(df))
        self._write(question, ans, ANSWER_SYS + "\n- Note that this answer used ad-hoc SQL, not a governed metric.",
                    self._tables_md(ans.tables))

    def _oos(self, question: str, plan: Plan, ans: Answer):
        ans.status = "out_of_scope"
        ans.text = ("I can help with US domestic airline market questions: AA and competitor share, passengers, "
                    "fares, yield, reliability, and share-shift risk by market. Try: \"Which AA markets are most at "
                    "risk?\" or \"Brief me on DFW-NYC\".")

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _tables_md(tables: list[pd.DataFrame], names: list[str] | None = None) -> str:
        parts = []
        for i, df in enumerate(tables):
            title = names[i] if names and i < len(names) else f"Table {i + 1}"
            d = df.head(30).copy()
            for c in d.select_dtypes("number").columns:
                d[c] = d[c].round(4)
            parts.append(f"### {title}\n{d.to_markdown(index=False)}")
        return "\n\n".join(parts)

    def _write(self, question: str, ans: Answer, system: str, data_md: str, max_words: int = 120):
        t0 = time.perf_counter()
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": f"Question: {question}\n\nDATA:\n{data_md}"}]
        text = self.llm.chat(msgs, temperature=0.1).strip()
        bad = gr.ungrounded_numbers(text, ans.tables)
        if bad:
            msgs += [{"role": "assistant", "content": text},
                     {"role": "user", "content": f"These numbers are not in the data: {bad}. Rewrite using only "
                                                 f"numbers that appear in the DATA tables."}]
            text = self.llm.chat(msgs, temperature=0.0).strip()
            bad = gr.ungrounded_numbers(text, ans.tables)
        ans.text, ans.ungrounded = text, bad
        self._step(ans, "answer", t0, ungrounded=len(bad))

    def _log(self, ans: Answer):
        row = {"trace_id": ans.trace_id, "asked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "question": ans.question, "intent": ans.intent, "status": ans.status,
               "plan_json": json.dumps(ans.plan) if ans.plan else None, "sql": "\n;\n".join(ans.sql),
               "rows_returned": int(sum(len(t) for t in ans.tables)), "ungrounded_numbers": json.dumps(ans.ungrounded),
               "latency_s": ans.latency_s, "model": getattr(self.llm, "model", "?"), "steps_json": json.dumps(ans.steps),
               "answer": ans.text}
        try:
            write_deltalake(config.table_path("governance", "agent_audit_log"), pa.Table.from_pylist([row]), mode="append")
        except Exception as e:  # audit failure must not break answering, but should be visible
            print(f"[audit] failed to log {ans.trace_id}: {e}")


if __name__ == "__main__":
    import sys
    cp = Copilot()
    ok, msg = cp.llm.available() if hasattr(cp.llm, "available") else (True, "")
    if not ok:
        sys.exit(msg)
    q = " ".join(sys.argv[1:]) or "Which AA markets are most at risk of losing share?"
    a = cp.ask(q)
    print(a.text, "\n\n---", a.intent, a.status, f"{a.latency_s}s", "\n", "\n".join(a.sql))
