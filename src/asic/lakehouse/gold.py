"""Gold layer: business-level, query-ready tables that the semantic layer, the
ML model, the dashboard and the agent all read from.

Tables
------
gold.market_carrier_quarter   one row per O&D market x ticketing carrier x quarter
gold.market_quarter           one row per O&D market x quarter (structure + AA position)
gold.carrier_reliability_quarter  on-time / cancellation by market x marketing carrier x quarter
"""
from __future__ import annotations

from asic import config
from asic.lakehouse.io import connect, write_table

LCC = ", ".join(f"'{c}'" for c in sorted(config.LCC_CARRIERS))
NET = ", ".join(f"'{c}'" for c in sorted(config.NETWORK_CARRIERS))
HUBS = ", ".join(f"'{c}'" for c in sorted(config.AA_HUB_AIRPORTS))
AA = config.FOCUS_CARRIER
SF = config.DB1B_SAMPLE_FACTOR


def build() -> None:
    con = connect(("silver",))
    con.execute("SET memory_limit='3GB'; SET threads=2")

    # Which city markets contain an AA hub airport?
    con.execute(f"""
        CREATE TEMP TABLE hub_city AS
        SELECT DISTINCT origin_city_id AS city_id FROM silver.db1b_market_clean
        WHERE origin IN ({HUBS})
    """)

    mcq = con.sql(f"""
        WITH agg AS (
            SELECT year, quarter, yq, market_id, city1_id, city2_id, carrier,
                   sum(passengers) * {SF}                               AS est_passengers,
                   sum(revenue)    * {SF}                               AS est_revenue,
                   sum(passengers * nonstop_miles) / sum(passengers)    AS avg_nonstop_miles,
                   sum(CASE WHEN is_nonstop THEN passengers END) / sum(passengers) AS nonstop_pax_share
            FROM silver.db1b_market_clean
            GROUP BY ALL
        )
        SELECT a.*,
               a.est_revenue / a.est_passengers                         AS avg_fare,
               100 * a.est_revenue / (a.est_passengers * a.avg_nonstop_miles) AS yield_cents_per_mile,
               sum(a.est_passengers) OVER w                             AS market_passengers,
               a.est_passengers / sum(a.est_passengers) OVER w          AS pax_share,
               a.est_revenue / sum(a.est_revenue) OVER w                AS revenue_share,
               rank() OVER (PARTITION BY a.year, a.quarter, a.market_id ORDER BY a.est_passengers DESC) AS share_rank,
               CASE WHEN a.carrier IN ({LCC}) THEN 'LCC/ULCC'
                    WHEN a.carrier IN ({NET}) THEN 'Network'
                    ELSE 'Other' END                                    AS carrier_type,
               c1.city_name || ' - ' || c2.city_name                    AS market_name,
               c1.city_code || '-' || c2.city_code                      AS market_code,
               c1.city_name AS city1_name, c2.city_name AS city2_name,
               (a.city1_id IN (SELECT city_id FROM hub_city)
                OR a.city2_id IN (SELECT city_id FROM hub_city))        AS is_aa_hub_market
        FROM agg a
        LEFT JOIN silver.dim_city_market c1 ON c1.city_id = a.city1_id
        LEFT JOIN silver.dim_city_market c2 ON c2.city_id = a.city2_id
        WINDOW w AS (PARTITION BY a.year, a.quarter, a.market_id)
    """)
    write_table(mcq, "gold", "market_carrier_quarter",
                inputs=["silver.db1b_market_clean", "silver.dim_city_market"])

    con = connect(("silver", "gold"))
    mq = con.sql(f"""
        SELECT year, quarter, yq, market_id, any_value(city1_id) AS city1_id, any_value(city2_id) AS city2_id,
               any_value(market_name) AS market_name,
               any_value(market_code) AS market_code,
               any_value(city1_name) AS city1_name, any_value(city2_name) AS city2_name,
               any_value(is_aa_hub_market) AS is_aa_hub_market,
               sum(est_passengers)                                         AS market_passengers,
               sum(est_revenue) / sum(est_passengers)                      AS market_avg_fare,
               count(*) FILTER (WHERE pax_share >= 0.05)                   AS n_carriers_5pct,
               10000 * sum(pax_share * pax_share)                          AS hhi,
               arg_max(carrier, est_passengers)                            AS leader_carrier,
               max(pax_share)                                              AS leader_share,
               coalesce(sum(pax_share) FILTER (WHERE carrier_type = 'LCC/ULCC'), 0) AS lcc_share,
               coalesce(sum(pax_share) FILTER (WHERE carrier = 'WN'), 0)   AS wn_share,
               coalesce(sum(pax_share) FILTER (WHERE carrier = '{AA}'), 0) AS aa_share,
               coalesce(sum(est_passengers) FILTER (WHERE carrier = '{AA}'), 0) AS aa_passengers,
               avg(avg_fare) FILTER (WHERE carrier = '{AA}')               AS aa_avg_fare,
               min(share_rank) FILTER (WHERE carrier = '{AA}')             AS aa_rank,
               avg(nonstop_pax_share) FILTER (WHERE carrier = '{AA}')      AS aa_nonstop_pax_share,
               avg(avg_nonstop_miles)                                      AS nonstop_miles,
               -- strongest non-AA competitor
               arg_max(carrier, est_passengers) FILTER (WHERE carrier <> '{AA}') AS top_competitor,
               max(pax_share) FILTER (WHERE carrier <> '{AA}')             AS top_competitor_share
        FROM gold.market_carrier_quarter
        GROUP BY year, quarter, yq, market_id
    """)
    write_table(mq, "gold", "market_quarter", inputs=["gold.market_carrier_quarter"])

    rel = con.sql("""
        WITH f AS (
            SELECT year, quarter, yq, market_id, carrier,
                   LEAST(origin_city_id, dest_city_id) AS city1_id,
                   GREATEST(origin_city_id, dest_city_id) AS city2_id,
                   count(*)                                   AS scheduled_flights,
                   count(DISTINCT month)                      AS months_covered,
                   avg(is_cancelled::INT)                     AS cancel_rate,
                   avg(is_on_time::INT)                       AS on_time_rate,
                   avg(arr_delay_min) FILTER (WHERE NOT is_cancelled) AS avg_arr_delay_min
            FROM silver.ontime_flights
            GROUP BY ALL
        )
        SELECT f.*,
               c1.city_name || ' - ' || c2.city_name AS market_name,
               c1.city_code || '-' || c2.city_code   AS market_code
        FROM f
        LEFT JOIN silver.dim_city_market c1 ON c1.city_id = f.city1_id
        LEFT JOIN silver.dim_city_market c2 ON c2.city_id = f.city2_id
    """)
    write_table(rel, "gold", "carrier_reliability_quarter", inputs=["silver.ontime_flights", "silver.dim_city_market"])


if __name__ == "__main__":
    build()
