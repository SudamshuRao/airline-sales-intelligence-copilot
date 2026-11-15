"""Train, evaluate, register and score the share-shift early-warning model.

Validation is strictly *time-based* (train on older quarters, validate on the
next ones, test on the most recent labelled quarters) because the model is
used to look forward; a random split would leak market-level information
across time and overstate performance.

Three candidates are compared on the same splits:
  1. momentum rule  - "flag if AA share already fell >= 2pp YoY" (what an analyst
                      would do with a spreadsheet; the bar to beat)
  2. logistic regression (standardised, median-imputed)
  3. LightGBM (gradient-boosted trees; handles missing reliability features natively)

Everything is tracked in MLflow; the winner is registered as
`share_shift_risk` with alias `champion` and used to score the latest quarter.
"""
from __future__ import annotations

import json
import warnings

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import shap
from mlflow.models import infer_signature
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from asic import config
from asic.lakehouse.io import connect, write_table
from asic.ml.features import FEATURES

warnings.filterwarnings("ignore", category=UserWarning)
MODEL_NAME = "share_shift_risk"
LGB_PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=42, verbose=-1)

FEATURE_LABELS = {
    "aa_share": "AA share level", "aa_share_qoq_chg": "AA share change vs last quarter",
    "aa_share_yoy_chg": "AA share change vs last year", "log_market_pax": "market size",
    "market_pax_yoy_growth": "market growth YoY", "aa_fare_premium": "AA fare premium vs market",
    "aa_fare_premium_yoy_chg": "change in AA fare premium YoY", "hhi": "market concentration (HHI)",
    "n_carriers_5pct": "number of carriers with >=5% share", "n_carriers_yoy_chg": "carriers entering/exiting",
    "lcc_share": "low-cost carrier share", "lcc_share_yoy_chg": "LCC share change YoY",
    "wn_share": "Southwest share", "top_competitor_share": "top competitor share",
    "aa_share_gap_to_top_comp": "AA lead over top competitor",
    "top_comp_share_yoy_chg": "top competitor share change YoY", "aa_rank": "AA rank in market",
    "aa_nonstop_pax_share": "share of AA pax flying nonstop", "log_nonstop_miles": "market distance",
    "is_aa_hub_market": "touches an AA hub", "aa_flights_yoy_growth": "AA nonstop flights YoY (capacity)",
    "aa_on_time_rate": "AA on-time rate", "aa_cancel_rate": "AA cancellation rate",
    "aa_on_time_gap_vs_market": "AA on-time vs competitors", "quarter": "season (quarter)",
}


def load() -> pd.DataFrame:
    return connect(("gold",)).sql("SELECT * FROM gold.share_shift_features").df()


def time_splits(df: pd.DataFrame) -> dict[str, list[str]]:
    labelled = sorted(df.loc[df.share_drop.notna(), "yq"].unique(), key=lambda s: (int(s[:4]), int(s[-1])))
    if len(labelled) < 5:
        raise ValueError(f"need >=5 labelled quarters, have {labelled}")
    return {"train": labelled[:-4], "valid": labelled[-4:-2], "test": labelled[-2:]}


def precision_at_k(y, p, frac=0.10) -> float:
    k = max(1, int(round(len(p) * frac)))
    idx = np.argsort(-p)[:k]
    return float(np.mean(np.asarray(y)[idx]))


def metrics(y, p, prefix: str) -> dict[str, float]:
    return {f"{prefix}_roc_auc": roc_auc_score(y, p), f"{prefix}_pr_auc": average_precision_score(y, p),
            f"{prefix}_brier": brier_score_loss(y, np.clip(p, 0, 1)),
            f"{prefix}_precision_at_10pct": precision_at_k(y, p), f"{prefix}_base_rate": float(np.mean(y))}


def main() -> dict:
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment("share_shift_early_warning")
    df = load()
    sp = time_splits(df)
    lab = df[df.share_drop.notna()].copy()
    tr, va, te = (lab[lab.yq.isin(sp[k])] for k in ("train", "valid", "test"))
    X = lambda d: d[FEATURES].astype(float)
    y = lambda d: d.share_drop.astype(int).values
    results = {}

    # 1) momentum rule baseline
    with mlflow.start_run(run_name="baseline_momentum_rule"):
        mlflow.log_params({"model": "rule: aa_share_yoy_chg <= -2pp", **{f"split_{k}": ",".join(v) for k, v in sp.items()}})
        score = lambda d: (-d.aa_share_yoy_chg.fillna(0)).clip(lower=0).values  # bigger past drop -> higher risk
        m = {**metrics(y(va), score(va), "valid"), **metrics(y(te), score(te), "test")}
        mlflow.log_metrics(m); results["momentum_rule"] = m

    # 2) logistic regression
    with mlflow.start_run(run_name="logistic_regression"):
        lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
        lr.fit(X(tr), y(tr))
        m = {**metrics(y(va), lr.predict_proba(X(va))[:, 1], "valid"),
             **metrics(y(te), lr.predict_proba(X(te))[:, 1], "test")}
        mlflow.log_params({"model": "logreg", "C": 0.5}); mlflow.log_metrics(m); results["logistic_regression"] = m

    # 3) LightGBM: tune n_estimators on valid with early stopping, then refit on train+valid
    with mlflow.start_run(run_name="lightgbm") as run:
        probe = lgb.LGBMClassifier(**LGB_PARAMS)
        probe.fit(X(tr), y(tr), eval_set=[(X(va), y(va))], eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(50, verbose=False)])
        best_iter = int(probe.best_iteration_ or LGB_PARAMS["n_estimators"])
        m_valid = metrics(y(va), probe.predict_proba(X(va))[:, 1], "valid")
        params = {**LGB_PARAMS, "n_estimators": best_iter}
        model = lgb.LGBMClassifier(**params).fit(pd.concat([X(tr), X(va)]), np.concatenate([y(tr), y(va)]))
        p_te = model.predict_proba(X(te))[:, 1]
        m = {**m_valid, **metrics(y(te), p_te, "test")}
        mlflow.log_params({"model": "lightgbm", **params, **{f"split_{k}": ",".join(v) for k, v in sp.items()},
                           "n_features": len(FEATURES), "train_rows": len(tr) + len(va), "test_rows": len(te)})
        mlflow.log_metrics(m); results["lightgbm"] = m

        # explainability on the test set
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X(te))
        sv = sv[1] if isinstance(sv, list) else sv
        imp = (pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False))
        config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
        imp.rename("mean_abs_shap").to_csv(config.ARTIFACTS / "shap_importance.csv")
        mlflow.log_artifact(str(config.ARTIFACTS / "shap_importance.csv"))
        test_pred = te[["market_id", "market_name", "yq", "share_drop", "target_share_chg"]].assign(p=p_te)
        test_pred.to_csv(config.ARTIFACTS / "test_predictions.csv", index=False)
        mlflow.log_artifact(str(config.ARTIFACTS / "test_predictions.csv"))

        sig = infer_signature(X(te), p_te)
        mlflow.lightgbm.log_model(model, name="model", signature=sig, input_example=X(te).head(3),
                                  registered_model_name=MODEL_NAME)
        client = mlflow.MlflowClient()
        ver = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))
        winner = max(results, key=lambda k: results[k]["valid_pr_auc"])
        if winner == "lightgbm":
            client.set_registered_model_alias(MODEL_NAME, "champion", str(ver))
        mlflow.set_tags({"selected_by": "valid_pr_auc", "winner": winner})
        run_id = run.info.run_id

    # score the newest quarter (no label yet) with the champion
    latest = df[df.share_drop.isna()].yq.max()
    cur = df[df.yq == latest].copy()
    cur["risk_probability"] = model.predict_proba(X(cur))[:, 1]
    sv_cur = explainer.shap_values(X(cur)); sv_cur = sv_cur[1] if isinstance(sv_cur, list) else sv_cur
    drivers = []
    for row_sv, row_x in zip(sv_cur, X(cur).values):
        order = np.argsort(-row_sv)[:3]
        drivers.append(json.dumps([{"feature": FEATURES[i], "label": FEATURE_LABELS[FEATURES[i]],
                                    "value": None if np.isnan(row_x[i]) else round(float(row_x[i]), 4),
                                    "shap": round(float(row_sv[i]), 4)} for i in order if row_sv[i] > 0]))
    cur["top_risk_drivers"] = drivers
    # tiers from the test-set score distribution, so "High" means roughly top decile
    hi, med = np.quantile(p_te, 0.90), np.quantile(p_te, 0.70)
    cur["risk_tier"] = np.where(cur.risk_probability >= hi, "High",
                                np.where(cur.risk_probability >= med, "Medium", "Low"))
    cur["model_name"], cur["model_version"], cur["mlflow_run_id"] = MODEL_NAME, ver, run_id
    keep = ["market_id", "market_name", "market_code", "city1_id", "city2_id", "yq", "aa_share", "aa_share_yoy_chg", "top_competitor",
            "top_competitor_share", "aa_passengers", "market_passengers", "risk_probability", "risk_tier",
            "top_risk_drivers", "model_name", "model_version", "mlflow_run_id"]
    write_table(cur[keep].reset_index(drop=True), "gold", "share_risk_scores",
                inputs=["gold.share_shift_features", f"mlflow://{MODEL_NAME}/{ver}"])

    summary = {"splits": sp, "results": results, "winner": winner, "model_version": ver,
               "scored_quarter": latest, "n_scored": len(cur), "tier_thresholds": {"high": hi, "medium": med},
               "top_features": imp.head(10).round(4).to_dict(), "run_id": run_id,
               "rows": {"train": len(tr), "valid": len(va), "test": len(te)}}
    (config.ARTIFACTS / "training_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


if __name__ == "__main__":
    s = main()
    print(json.dumps({k: s[k] for k in ("splits", "winner", "rows", "scored_quarter")}, indent=1))
    for k, v in s["results"].items():
        print(f"{k:22s} valid PR-AUC {v['valid_pr_auc']:.3f} | test ROC-AUC {v['test_roc_auc']:.3f} "
              f"PR-AUC {v['test_pr_auc']:.3f} P@10% {v['test_precision_at_10pct']:.3f} base {v['test_base_rate']:.3f}")
