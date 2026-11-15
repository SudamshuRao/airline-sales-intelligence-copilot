# Model monitoring - `2025Q2` vs training window (2023Q1-2024Q3)

## Feature drift (PSI)

| feature                  |   value | status   |
|:-------------------------|--------:|:---------|
| market_pax_yoy_growth    |  0.9108 | drift    |
| aa_on_time_rate          |  0.2925 | drift    |
| aa_cancel_rate           |  0.1569 | watch    |
| aa_on_time_gap_vs_market |  0.1289 | watch    |
| lcc_share_yoy_chg        |  0.1053 | watch    |
| aa_nonstop_pax_share     |  0.0968 | stable   |
| aa_flights_yoy_growth    |  0.0912 | stable   |
| aa_fare_premium_yoy_chg  |  0.0882 | stable   |
| aa_share_yoy_chg         |  0.0563 | stable   |
| aa_fare_premium          |  0.0503 | stable   |
| n_carriers_yoy_chg       |  0.0333 | stable   |
| aa_share_qoq_chg         |  0.0255 | stable   |
| aa_share                 |  0.0179 | stable   |
| top_comp_share_yoy_chg   |  0.0137 | stable   |
| aa_rank                  |  0.0124 | stable   |
| lcc_share                |  0.0117 | stable   |
| top_competitor_share     |  0.0107 | stable   |
| aa_share_gap_to_top_comp |  0.0093 | stable   |
| hhi                      |  0.0092 | stable   |
| wn_share                 |  0.0074 | stable   |
| n_carriers_5pct          |  0.0039 | stable   |
| log_market_pax           |  0.0038 | stable   |
| log_nonstop_miles        |  0.0019 | stable   |
| is_aa_hub_market         |  0      | stable   |


## Backtest performance by quarter (held-out)

| scored_quarter   |   base_rate |   pr_auc |   roc_auc |
|:-----------------|------------:|---------:|----------:|
| 2024Q4           |      0.2559 |   0.6373 |    0.8145 |
| 2025Q1           |      0.1832 |   0.5694 |    0.8088 |