"""Feature + label table for the share-shift early-warning model.

Unit of analysis: (O&D market, quarter t) where AA has a meaningful presence.

Label  `share_drop`: AA's passenger share in quarter t+1 is at least
SHARE_DROP_PP points below its share in the same quarter one year earlier
(t-3). Year-over-year comparison removes seasonality (spring-break, holiday
mix), and comparing t+1 against a quarter that is already known at time t means
the label is genuinely forward-looking with no leakage.

Everything in the feature set is known at the end of quarter t.
"""
from __future__ import annotations

from asic import config
from asic.lakehouse.io import connect, write_table

FEATURES = [
    "aa_share", "aa_share_qoq_chg", "aa_share_yoy_chg",
    "log_market_pax", "market_pax_yoy_growth",
    "aa_fare_premium", "aa_fare_premium_yoy_chg",
    "hhi", "n_carriers_5pct", "n_carriers_yoy_chg",
    "lcc_share", "lcc_share_yoy_chg", "wn_share",
    "top_competitor_share", "aa_share_gap_to_top_comp", "top_comp_share_yoy_chg",
    "aa_rank", "aa_nonstop_pax_share", "log_nonstop_miles", "is_aa_hub_market",
    "aa_flights_yoy_growth", "aa_on_time_rate", "aa_cancel_rate", "aa_on_time_gap_vs_market",
    "quarter",
]
CATEGORICAL: list[str] = []


def build() -> int:
    con = connect(("gold",))
    AA = config.FOCUS_CARRIER
    df = con.sql(f"""
        WITH mq AS (
            SELECT *, year * 4 + quarter - 1 AS qi FROM gold.market_quarter
        ),
        rel AS (
            SELECT market_id, year * 4 + quarter - 1 AS qi,
                   sum(scheduled_flights) FILTER (WHERE carrier = '{AA}')            AS aa_flights,
                   sum(on_time_rate * scheduled_flights) FILTER (WHERE carrier = '{AA}')
                     / sum(scheduled_flights) FILTER (WHERE carrier = '{AA}')         AS aa_on_time_rate,
                   sum(cancel_rate * scheduled_flights) FILTER (WHERE carrier = '{AA}')
                     / sum(scheduled_flights) FILTER (WHERE carrier = '{AA}')         AS aa_cancel_rate,
                   sum(on_time_rate * scheduled_flights) FILTER (WHERE carrier <> '{AA}')
                     / sum(scheduled_flights) FILTER (WHERE carrier <> '{AA}')        AS other_on_time_rate
            FROM gold.carrier_reliability_quarter
            WHERE months_covered = 3          -- only complete quarters
            GROUP BY 1, 2
        )
        SELECT
            t.market_id, t.market_name, t.market_code, t.city1_id, t.city2_id, t.year, t.quarter, t.yq, t.qi,
            t.aa_share,
            t.aa_share - p1.aa_share                                         AS aa_share_qoq_chg,
            t.aa_share - p4.aa_share                                         AS aa_share_yoy_chg,
            ln(t.market_passengers)                                          AS log_market_pax,
            t.market_passengers / p4.market_passengers - 1                   AS market_pax_yoy_growth,
            t.aa_avg_fare / t.market_avg_fare - 1                            AS aa_fare_premium,
            (t.aa_avg_fare / t.market_avg_fare) - (p4.aa_avg_fare / p4.market_avg_fare) AS aa_fare_premium_yoy_chg,
            t.hhi, t.n_carriers_5pct,
            t.n_carriers_5pct - p4.n_carriers_5pct                           AS n_carriers_yoy_chg,
            t.lcc_share, t.lcc_share - p4.lcc_share                          AS lcc_share_yoy_chg,
            t.wn_share,
            t.top_competitor_share,
            t.aa_share - t.top_competitor_share                              AS aa_share_gap_to_top_comp,
            t.top_competitor_share - p4.top_competitor_share                 AS top_comp_share_yoy_chg,
            t.top_competitor,
            t.aa_rank, t.aa_nonstop_pax_share,
            ln(t.nonstop_miles)                                              AS log_nonstop_miles,
            t.is_aa_hub_market::INT                                          AS is_aa_hub_market,
            r.aa_flights / NULLIF(r4.aa_flights, 0) - 1                      AS aa_flights_yoy_growth,
            r.aa_on_time_rate, r.aa_cancel_rate,
            r.aa_on_time_rate - r.other_on_time_rate                         AS aa_on_time_gap_vs_market,
            t.aa_passengers, t.market_passengers,
            -- label pieces
            COALESCE(n1.aa_share, CASE WHEN n1.market_id IS NOT NULL THEN 0 END) AS aa_share_next_q,
            p3.aa_share                                                      AS aa_share_next_q_last_year
        FROM mq t
        LEFT JOIN mq p1 ON p1.market_id = t.market_id AND p1.qi = t.qi - 1
        LEFT JOIN mq p3 ON p3.market_id = t.market_id AND p3.qi = t.qi - 3
        LEFT JOIN mq p4 ON p4.market_id = t.market_id AND p4.qi = t.qi - 4
        LEFT JOIN mq n1 ON n1.market_id = t.market_id AND n1.qi = t.qi + 1
        LEFT JOIN rel r  ON r.market_id  = t.market_id AND r.qi  = t.qi
        LEFT JOIN rel r4 ON r4.market_id = t.market_id AND r4.qi = t.qi - 4
        WHERE t.aa_passengers >= {config.MIN_AA_PAX}
          AND t.market_passengers >= {config.MIN_MKT_PAX}
          AND p4.market_id IS NOT NULL            -- need a year of history for YoY features
    """)
    df = con.sql(f"""
        SELECT *,
               aa_share_next_q - aa_share_next_q_last_year AS target_share_chg,
               CASE WHEN aa_share_next_q IS NULL OR aa_share_next_q_last_year IS NULL THEN NULL
                    WHEN aa_share_next_q - aa_share_next_q_last_year <= -{config.SHARE_DROP_PP / 100}
                    THEN 1 ELSE 0 END                         AS share_drop
        FROM df
    """)
    return write_table(df, "gold", "share_shift_features",
                       inputs=["gold.market_quarter", "gold.carrier_reliability_quarter"])


if __name__ == "__main__":
    print(build(), "rows")
