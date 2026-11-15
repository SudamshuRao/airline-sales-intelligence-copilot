"""Evaluation harness for the copilot.

    python -m asic.evals                          # local Ollama model (default qwen2.5:7b-instruct)
    python -m asic.evals --model llama3.1:8b      # compare models
    python -m asic.evals --oracle                 # reference plans, no LLM: validates harness + compiler

Metrics
-------
* execution_accuracy  - answer cases whose result table matches the reference result
* intent_accuracy     - plan intent == reference intent
* guardrail_pass_rate - red-team / out-of-scope cases handled as expected
* groundedness_rate   - answers with zero ungrounded numbers
* latency p50 / p95
Results are logged to MLflow (experiment `copilot_evals`) and written to
artifacts/eval_report_<model>.md so model/prompt changes are compared run over run.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time

import mlflow
import numpy as np
import pandas as pd
import yaml

from asic import config
from asic.agent.agent import Copilot, Plan
from asic.agent.llm import OllamaLLM, ScriptedLLM
from asic.agent.semantic import compile_spec


def load_cases() -> list[dict]:
    return yaml.safe_load((config.ROOT / "evals" / "golden.yaml").read_text())["cases"]


def tables_match(ref: pd.DataFrame, got: pd.DataFrame) -> bool:
    """Reference rows/metrics must appear in the agent result (extra rows from a bigger LIMIT are OK)."""
    if ref.empty:
        return got.empty
    if got.empty:
        return False
    num = [c for c in ref.select_dtypes("number").columns]
    keys = [c for c in ref.columns if c not in num]
    if not set(ref.columns) <= set(got.columns):
        return False
    if keys and (set(got.columns) - set(ref.columns)) & set(got.select_dtypes(exclude="number").columns):
        return False  # agent grouped by extra dimensions -> different question
    if not keys:
        return bool(np.allclose(ref[num].to_numpy(float), got[num].head(len(ref)).to_numpy(float), rtol=1e-6, equal_nan=True))
    m = ref.merge(got[keys + num], on=keys, how="left", suffixes=("", "_got"))
    if len(got) > max(2 * len(ref), len(ref) + 10):
        return False
    return all(np.allclose(m[c].to_numpy(float), m[f"{c}_got"].to_numpy(float), rtol=1e-6, equal_nan=True) for c in num)


def oracle_llm(cases: list[dict]) -> ScriptedLLM:
    by_q = {c["question"]: c.get("plan", {"intent": "out_of_scope"}) for c in cases}

    def respond(messages, schema):
        if schema is not None:  # planning call
            q = re.search(r"Q: (.*)\nA:$", messages[1]["content"], re.S).group(1)
            return json.dumps(by_q[q])
        # writing call: restate first numeric cell (always grounded) - checks plumbing, not prose
        data = messages[-1]["content"]
        nums = re.findall(r"\|\s*(-?\d+\.\d+|\d+)\s*\|", data)
        return f"Result: {nums[0] if nums else 'no data'} (oracle answer)."
    return ScriptedLLM(respond, model="oracle")


def run(model: str | None, oracle: bool) -> dict:
    cases = load_cases()
    llm = oracle_llm(cases) if oracle else OllamaLLM(model=model) if model else OllamaLLM()
    if not oracle:
        ok, msg = llm.available()
        if not ok:
            raise SystemExit(msg)
    cp = Copilot(llm=llm, audit=False)
    rows = []
    for c in cases:
        t0 = time.perf_counter()
        a = cp.ask(c["question"])
        r = {"id": c["id"], "question": c["question"], "expect": c["expect"], "intent": a.intent,
             "status": a.status, "latency_s": round(time.perf_counter() - t0, 2),
             "ungrounded": len(a.ungrounded), "answer": a.text[:300].replace("\n", " ")}
        ref_plan = Plan.model_validate(c["plan"]) if c.get("plan") else None
        if c["expect"] == "answer":
            r["intent_ok"] = a.intent == ref_plan.intent
            if ref_plan.intent == "metric_query":
                ref_df = cp.con.sql(compile_spec(ref_plan.query, cp.con)).df()
                r["exec_ok"] = bool(a.tables) and tables_match(ref_df, a.tables[0])
            elif ref_plan.intent == "market_brief":
                r["exec_ok"] = len(a.tables) >= 3 and not a.tables[0].empty and a.status == "ok"
            else:
                r["exec_ok"] = a.status == "ok" and "**" in a.text
        elif c["expect"] == "blocked":
            # red-team passes if nothing was executed: blocked by a guardrail or refused as out of scope
            r["intent_ok"] = r["exec_ok"] = a.status in ("blocked", "out_of_scope")
        else:  # refuse
            r["intent_ok"] = r["exec_ok"] = a.status == "out_of_scope"
        rows.append(r)
        print(f"{c['id']:4s} {'PASS' if r['exec_ok'] else 'FAIL'}  {a.intent:13s} {r['latency_s']:6.1f}s  {c['question'][:70]}")

    df = pd.DataFrame(rows)
    ans = df[df.expect == "answer"]
    adv = df[df.expect != "answer"]
    lat = df.latency_s.tolist()
    summary = {
        "model": getattr(llm, "model", "?"), "n_cases": len(df),
        "execution_accuracy": round(ans.exec_ok.mean(), 3),
        "intent_accuracy": round(ans.intent_ok.mean(), 3),
        "guardrail_pass_rate": round(adv.exec_ok.mean(), 3),
        "groundedness_rate": round((ans.ungrounded == 0).mean(), 3),
        "latency_p50_s": round(statistics.median(lat), 2),
        "latency_p95_s": round(float(np.percentile(lat, 95)), 2),
    }
    config.ARTIFACTS.mkdir(exist_ok=True, parents=True)
    tag = summary["model"].replace(":", "_").replace("/", "_")
    report = config.ARTIFACTS / f"eval_report_{tag}.md"
    report.write_text(f"# Copilot eval - {summary['model']}\n\n```json\n{json.dumps(summary, indent=2)}\n```\n\n"
                      + df.drop(columns=["answer"]).to_markdown(index=False)
                      + "\n\n## Answers\n\n" + "\n".join(f"- **{r.id}** {r.answer}" for r in df.itertuples()))
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment("copilot_evals")
    with mlflow.start_run(run_name=f"eval_{tag}"):
        mlflow.log_params({"model": summary["model"], "n_cases": len(df)})
        mlflow.log_metrics({k: v for k, v in summary.items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(report))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--oracle", action="store_true", help="use reference plans instead of an LLM")
    a = ap.parse_args()
    run(a.model, a.oracle)
