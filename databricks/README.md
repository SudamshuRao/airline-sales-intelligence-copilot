# Running this on Databricks / Microsoft Fabric

The project runs locally on open formats so anyone can reproduce it for free, but every
component maps one-to-one onto the Databricks + Fabric stack. Delta tables written here
are the same format Databricks reads natively.

| Local component (this repo) | Databricks / Fabric equivalent | Port effort |
|---|---|---|
| `data/lakehouse/<layer>/<table>` Delta tables (delta-rs) | Unity Catalog managed tables `sales_ai.<layer>.<table>` | Point `write_table` at `spark.write.saveAsTable`; SQL is ANSI and runs in Spark SQL with minor edits (`arg_max` -> `max_by`) |
| `asic.lakehouse.bronze` predicate-overwrite per partition | Auto Loader / `COPY INTO` + `replaceWhere` | Same idempotency pattern |
| `asic.pipeline` task list | Databricks Workflows job (one task per step) or DLT pipeline | Each module becomes a notebook/Python wheel task |
| `asic.lakehouse.quality` checks -> `governance.dq_results` | DLT expectations / Lakehouse Monitoring | Checks are SQL predicates; move into `@dlt.expect_or_fail` |
| `semantic/catalog.yaml` -> Delta table descriptions | Unity Catalog table/column comments, tags (`classification=public`) | `COMMENT ON TABLE`/`ALTER TABLE ... SET TAGS` from the same YAML |
| `governance.lineage` | Unity Catalog system lineage (`system.access.table_lineage`) | Automatic on Databricks; keep ours for model -> score lineage |
| MLflow (sqlite) + registered model `share_shift_risk@champion` | MLflow on Databricks + Unity Catalog model registry | Change tracking URI to `databricks`, registry to `databricks-uc` |
| `asic.ml.monitor` PSI + backtests | Lakehouse Monitoring inference profile | Our table is the same shape as a custom metric table |
| `semantic/metrics.yaml` + compiler | Genie Space trusted assets / UC metric views; Power BI Direct Lake semantic model | Metrics are already SQL expressions over gold tables |
| Ollama local LLM | Databricks Model Serving (foundation model APIs) or Azure OpenAI; Agent Bricks for eval | `LLM` protocol has one method: swap `OllamaLLM` for a serving-endpoint client |
| `asic.evals` golden set + MLflow logging | Mosaic AI Agent Evaluation (`mlflow.evaluate(model_type="databricks-agent")`) | Golden YAML converts to an eval dataframe |
| `governance.agent_audit_log` | Inference tables on the serving endpoint | Same columns |
| Streamlit app | Databricks Apps (Streamlit is supported natively) | Deploy `app/` as-is |
| Gold tables in Delta | Fabric OneLake shortcut -> Power BI Direct Lake | Shortcut to the UC tables; no copy |

Not done here (needs a workspace): Unity Catalog grants/row filters, serving endpoints,
and a Databricks Asset Bundle. These are deliberate gaps, not hidden ones.
