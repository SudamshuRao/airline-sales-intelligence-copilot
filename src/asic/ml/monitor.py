"""Model monitoring: feature drift (PSI) and backtested performance by quarter.

* PSI (population stability index) compares each feature's distribution in the
  quarter being scored against the training window.  Rule of thumb:
  < 0.10 stable, 0.10-0.25 moderate shift (watch), > 0.25 significant (investigate / retrain).
* Performance by quarter uses the held-out test predictions so leaders can see
  whether the model is degrading as labels arrive.

Writes governance.model_monitoring (append) and artifacts/monitoring_report.md.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow as pa
from deltalake import write_deltalake
from sklearn.metrics import average_precision_score, roc_auc_score

from asic import config
from asic.ml.features import FEATURES
from asic.ml.train import load


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    e, a = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    if len(e) < 50 or len(a) < 20:
        return float("nan")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa_ = np.histogram(a, edges)[0] / len(a)
    pe, pa_ = np.clip(pe, 1e-4, None), np.clip(pa_, 1e-4, None)
    return float(np.sum((pa_ - pe) * np.log(pa_ / pe)))


def main() -> dict:
    summary = json.loads((config.ARTIFACTS / "training_summary.json").read_text())
    df = load()
    train_q = summary["splits"]["train"] + summary["splits"]["valid"]
    ref = df[df.yq.isin(train_q)]
    cur = df[df.yq == summary["scored_quarter"]]
    rows = []
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for f in [f for f in FEATURES if f != "quarter"]:  # season is constant within a scored quarter
        v = psi(ref[f].astype(float).to_numpy(), cur[f].astype(float).to_numpy())
        status = "n/a" if np.isnan(v) else "stable" if v < 0.10 else "watch" if v < 0.25 else "drift"
        rows.append({"run_at": ts, "model_version": summary["model_version"], "scored_quarter": summary["scored_quarter"],
                     "metric": "psi", "feature": f, "value": None if np.isnan(v) else round(v, 4), "status": status})

    preds = pd.read_csv(config.ARTIFACTS / "test_predictions.csv")
    for yq, g in preds.groupby("yq"):
        if g.share_drop.nunique() == 2:
            for name, val in (("roc_auc", roc_auc_score(g.share_drop, g.p)),
                              ("pr_auc", average_precision_score(g.share_drop, g.p)),
                              ("base_rate", g.share_drop.mean())):
                rows.append({"run_at": ts, "model_version": summary["model_version"], "scored_quarter": yq,
                             "metric": name, "feature": None, "value": round(float(val), 4), "status": "backtest"})
    write_deltalake(config.table_path("governance", "model_monitoring"), pa.Table.from_pylist(rows), mode="append")

    drift = pd.DataFrame([r for r in rows if r["metric"] == "psi"]).sort_values("value", ascending=False)
    perf = pd.DataFrame([r for r in rows if r["status"] == "backtest"])
    md = [f"# Model monitoring - `{summary['scored_quarter']}` vs training window ({train_q[0]}-{train_q[-1]})\n",
          "## Feature drift (PSI)\n", drift[["feature", "value", "status"]].to_markdown(index=False),
          "\n\n## Backtest performance by quarter (held-out)\n",
          perf.pivot(index="scored_quarter", columns="metric", values="value").to_markdown() if len(perf) else "n/a"]
    (config.ARTIFACTS / "monitoring_report.md").write_text("\n".join(md))
    n_drift = int((drift.status == "drift").sum())
    print(f"monitoring: {n_drift} features drifting (PSI>0.25), {int((drift.status == 'watch').sum())} to watch")
    return {"n_drift": n_drift}


if __name__ == "__main__":
    main()
