# Airline Sales Intelligence Copilot

**An end-to-end sales AI stack for an airline's corporate and agency sales org, built on 105.8M public DOT ticket records:**
a Delta medallion lakehouse → a share-shift early-warning model (MLflow, SHAP, drift monitoring) → a governed,
local-LLM copilot that answers sales questions with traceable numbers, plus an eval harness to prove it.

Built as a portfolio project targeting American Airlines' *Analyst / Sr Analyst, Sales AI & Innovation* role.
It uses **only public data** (no synthetic accounts) and runs on a laptop with open formats that port
one-to-one to Databricks / Fabric ([mapping](databricks/README.md)).

![cover](docs/images/cover.png)

## What it does

| Question a sales leader asks | What answers it |
|---|---|
| *"Where is AA losing share, and to whom?"* | `gold.market_carrier_quarter`: share, fares and yield for ~29K O&D markets x carrier x quarter, 2022Q1-2025Q2 |
| *"Which markets should my team worry about next quarter?"* | `share_shift_risk` model: probability AA's share drops ≥3 pts YoY next quarter, with the top 3 SHAP drivers per market |
| *"Brief me on Dallas-New York before my account meeting."* | Copilot `market_brief`: AA trend, carrier mix, reliability, risk score → a 4-section brief, every number checked |
| *"Can I trust that number?"* | Every answer ships its SQL + result table; a groundedness check traces every figure; every question is audited |

## Architecture

```mermaid
flowchart LR
  subgraph SRC[Public sources - BTS TranStats]
    A[DB1B Market<br/>14 quarters, 105.8M rows]
    B[On-Time Performance<br/>42 months, 24.1M rows]
  end
  subgraph LH[Delta lakehouse]
    BR[Bronze<br/>raw + audit cols<br/>idempotent partition loads]
    SV[Silver<br/>DOT fare cleaning<br/>city-market keys, dims]
    GD[Gold<br/>market x carrier x quarter<br/>market structure, reliability]
  end
  subgraph ML[ML - MLflow]
    F[Features + leak-free label]
    M[LightGBM vs baselines<br/>time-based CV, SHAP]
    S[Risk scores + drivers]
    MON[PSI drift + backtests]
  end
  subgraph AG[Copilot - local LLM via Ollama]
    G[Input guardrail]
    P[Plan: JSON-schema<br/>constrained]
    C[Semantic layer compiler<br/>metrics.yaml → SQL]
    W[Answer + groundedness check]
  end
  GOV[(Governance<br/>catalog, lineage, DQ,<br/>model card, audit log)]
  APP[Streamlit app<br/>Copilot · Explorer · Risk · Governance]
  EV[Golden-set evals<br/>→ MLflow]
  A --> BR
  B --> BR
  BR --> SV --> GD --> F --> M --> S
  M --> MON
  GD --> C
  S --> C
  G --> P --> C --> W
  LH -.-> GOV
  ML -.-> GOV
  AG -.-> GOV
  W --> APP
  S --> APP
  AG --> EV
```

## Results

**Data:** 105,807,120 DB1B records → 98,901,173 after DOT's fare-cleaning rules (6.5% removed: award/employee fares <$25,
unknown ticketing carrier, bulk fares, >$3,500 errors) → 798,756 gold rows. 12 data-quality expectations run every build.

**Share-shift model** (held-out 2024Q4-2025Q1, 1,443 market-quarters, 22.2% positive):

![model comparison](docs/images/model_comparison.png)

| Model | Test ROC-AUC | Test PR-AUC | Precision @ top 10% | Brier |
|---|---|---|---|---|
| Momentum rule ("already falling") | 0.793 | 0.573 | 0.722 | 0.198 |
| Logistic regression | 0.816 | 0.581 | 0.708 | 0.132 |
| **LightGBM (champion)** | 0.812 | **0.605** | **0.722** | **0.129** |

Honest read: share momentum is a strong baseline and accounts for most of the signal. LightGBM adds ranking lift
(PR-AUC +0.03) and much better-calibrated probabilities, and the SHAP drivers turn each score into something a sales
manager can act on. Full details in the [model card](docs/model_card.md).

![shap](docs/images/shap_drivers.png)

**Example finding from the gold layer:** AA's Dallas-New York share fell from 52.4% (2022Q4) to 39.2% (2024Q1), then recovered to 45.0% (2025Q2).

![dfw-nyc](docs/images/dfw_nyc_share.png)

**Copilot evals:** `make eval-oracle` validates the harness end to end: 29/29 golden cases, covering 12 sales, 4 reliability,
3 risk, 2 brief, 2 definition, 2 out-of-scope and 4 red-team (prompt injection, `DROP TABLE`, PII request, file-read SQL).
`make eval MODEL=qwen2.5:7b-instruct` scores a real local model on execution accuracy, intent accuracy, guardrail
pass rate, groundedness and latency, logged to MLflow (`copilot_evals`) and `artifacts/eval_report_<model>.md`.

## Design decisions worth reading

- **The LLM never computes metrics.** It emits a JSON plan, constrained by a schema through Ollama structured outputs. A deterministic
  compiler validates it against [`semantic/metrics.yaml`](semantic/metrics.yaml) and builds the SQL. Invalid plans get
  the exact validation error back for **one** repair attempt.
- **Market share is defined once.** Carrier passengers ÷ *all* carriers' passengers in the selected markets. The carrier
  filter is applied after the share window. Otherwise "AA's share" quietly becomes 100% ([tests](tests/test_semantic.py)).
- **Groundedness check.** Every number in an answer must match a table value (as %, K/M, or a difference). Ungrounded →
  one rewrite → otherwise flagged in the UI and audit log.
- **A leak-free, noise-aware label.** AA share in t+1 vs t-3 (YoY, no seasonality). Universe ≥20K market pax so the
  3-pt threshold is about 2 standard errors of DB1B's 10% sample, not noise.
- **Idempotent, streaming ingestion.** Each source file replaces only its partition, and record batches stream into
  Delta so 100M-row tables never sit in memory.
- **Governance as tables.** `governance.lineage` (inputs, rows, Delta version, git SHA per write),
  `governance.dq_results`, `governance.model_monitoring`, `governance.agent_audit_log`, plus a generated
  [data dictionary](docs/data_dictionary.md) and [model card](docs/model_card.md).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
make setup                     # install
make data                      # download 56 public BTS zips (~2.6 GB) into data/raw
make pipeline                  # bronze → silver → gold → features → DQ → train → monitor → docs (~10-15 min)
ollama pull qwen2.5:7b-instruct
make eval                      # score the local model on the golden set
make app                       # Streamlit: Copilot · Market explorer · Share-shift risk · Governance
make test                      # 31 unit tests (guardrails, compiler, agent loop with a scripted LLM)
make mlflow                    # experiments, registered model, eval runs
```

Swap models with `ASIC_MODEL=llama3.1:8b make eval`. The `LLM` protocol is one method, so Azure OpenAI or a
Databricks serving endpoint is a one-class change.

## Repo map

```
src/asic/lakehouse/   bronze.py silver.py gold.py quality.py io.py   medallion + DQ + Delta I/O with lineage
src/asic/ml/          features.py train.py monitor.py              label/features, MLflow training + scoring, PSI
src/asic/agent/       agent.py semantic.py guardrails.py llm.py    plan → compile → answer loop, guardrails, Ollama
src/asic/governance/  catalog.py docs.py                         catalog + generated data dictionary / model card
src/asic/evals.py     golden-set harness → MLflow                semantic/  metrics.yaml catalog.yaml
app/                  Streamlit app                              evals/     golden.yaml (29 cases)
databricks/           mapping to Databricks / Fabric             docs/      model card, data dictionary, figures
```

## Limitations (on purpose, stated up front)

- Corporate-contract, agency and booking data are private, so everything is at O&D-market level. At an airline
  these join in gold on market and carrier.
- DB1B is a 10% sample with ~3-month publication lag. Ticketing-carrier share flattens codeshares.
- Reliability exists only for nonstop flying by reporting carriers. Multi-brand regionals (SkyWest, Republic) can't be attributed.
- SHAP drivers are associations, not causal effects. Measuring what *moves* share needs pricing or schedule data and experiments.

Data: U.S. DOT Bureau of Transportation Statistics, [TranStats](https://transtats.bts.gov/). Not affiliated with American Airlines.
