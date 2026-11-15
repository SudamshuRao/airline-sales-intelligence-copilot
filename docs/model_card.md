# Model card - `share_shift_risk` (v1)

## Intended use
Early warning for **American Airlines' domestic O&D markets**: estimate the probability that AA's
passenger share in a market **next quarter** will be **at least 3 points below the same quarter
one year earlier**. Used by sales teams to prioritise markets and accounts for attention (pricing review,
corporate-account outreach, agency incentives). It ranks markets for human review; it is not used to set fares
or to make automated decisions.

## Data
- Source: DOT DB1B Market (10% ticket sample) and BTS On-Time, public, aggregated; no personal data.
- Unit: market x quarter where AA carried >= 2,000 estimated passengers and the market >= 20,000.
- Splits (time-based): train 2023Q1, 2023Q2, 2023Q3, 2023Q4, 2024Q1; validation 2024Q2, 2024Q3;
  test 2024Q4, 2025Q1. Rows: {'train': 3700, 'valid': 1623, 'test': 1443}.
- Label base rate on test: 22.2%.

## Performance (higher is better except Brier)
| model | valid PR-AUC | test ROC-AUC | test PR-AUC | test precision@top10% | test Brier |
|---|---|---|---|---|---|
| momentum_rule | 0.563 | 0.793 | 0.573 | 0.722 | 0.198 |
| logistic_regression | 0.577 | 0.816 | 0.581 | 0.708 | 0.132 |
| lightgbm | 0.591 | 0.812 | 0.605 | 0.722 | 0.129 |

Selected by validation PR-AUC: **lightgbm**. Final LightGBM refit on train+validation with
the early-stopped number of trees, evaluated once on test.

## Top drivers (mean |SHAP| on test)
- `aa_share_yoy_chg`: 0.7378
- `aa_share`: 0.3606
- `aa_share_qoq_chg`: 0.1962
- `aa_fare_premium_yoy_chg`: 0.0886
- `log_market_pax`: 0.0876
- `lcc_share_yoy_chg`: 0.0634
- `top_comp_share_yoy_chg`: 0.0533
- `aa_on_time_rate`: 0.0464
- `market_pax_yoy_growth`: 0.0415
- `quarter`: 0.0396

## Scoring
Scored quarter **2025Q2** (783 markets). Tiers: High >= 0.569
(top decile of test scores), Medium >= 0.308, else Low. Each score carries its top
three SHAP drivers in plain language.

## Limitations
- DB1B is a 10% sample: small markets are noisy, hence the volume floor; share moves of 1-2 points in thin
  markets can be sampling noise.
- Ticketing-carrier share, not operating carrier; codeshare/partner nuances are flattened.
- Reliability features exist only where carriers fly nonstop and report to BTS; regionals flying for several
  brands (SkyWest, Republic) can't be attributed.
- No schedule, corporate-contract, or pricing-action data: the model sees symptoms (share, fares, capacity
  proxies), not causes. Treat drivers as associations, not causal effects.
- Only 9 labelled quarters; post-pandemic recovery dynamics dominate the history.

## Monitoring & governance
- Feature drift (PSI) and per-quarter backtest metrics written to `governance.model_monitoring`
  (see artifacts/monitoring_report.md).
- Registered in MLflow as `share_shift_risk`, alias `champion`; run `57bf8364c3344e538bf5a07141dff03d`.
- Lineage: `gold.share_shift_features` -> model version -> `gold.share_risk_scores` recorded in `governance.lineage`.
- Retrain when a new DB1B quarter lands or > 3 features show PSI > 0.25.
