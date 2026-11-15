"""Silver layer: cleaned, conformed, business-keyed records.

DB1B cleaning follows the rules DOT uses for its Domestic Airline Consumer
Airfare Report:
  * drop bulk fares (BulkFare > 0) - tour-operator packages, not retail tickets
  * drop fares < $25 (award tickets, employee travel) and > $3,500 (data errors)
  * drop TkCarrier = '99' (unknown / multiple ticketing carriers)

Markets are defined at *city-market* level (DFW + DAL = Dallas/Fort Worth;
JFK + LGA + EWR = New York) and are *non-directional* (DFW-LGA == LGA-DFW),
which is how airline sales and revenue management talk about O&D markets.
"""
from __future__ import annotations

from asic import config
from asic.lakehouse.io import connect, write_table


def build() -> None:
    con = connect(("bronze",))
    con.execute("SET memory_limit='3GB'; SET threads=2")

    # --- DB1B: cleaned market (O&D) coupons -------------------------------
    db1b = con.sql(f"""
        SELECT
            year, quarter,
            year || 'Q' || quarter                                        AS yq,
            LEAST(origincitymarketid, destcitymarketid)                   AS city1_id,
            GREATEST(origincitymarketid, destcitymarketid)                AS city2_id,
            LEAST(origincitymarketid, destcitymarketid) || '-' ||
              GREATEST(origincitymarketid, destcitymarketid)              AS market_id,
            origin, dest, origincitymarketid AS origin_city_id, destcitymarketid AS dest_city_id,
            tkcarrier                                                     AS carrier,
            opcarrier                                                     AS op_carrier,
            mktcoupons = 1                                                AS is_nonstop,
            passengers,
            mktfare                                                       AS fare,
            mktfare * passengers                                          AS revenue,
            nonstopmiles                                                  AS nonstop_miles
        FROM bronze.db1b_market
        WHERE bulkfare = 0
          AND mktfare BETWEEN {config.MIN_FARE} AND {config.MAX_FARE}
          AND tkcarrier IS NOT NULL AND tkcarrier <> '99'
          AND origincitymarketid <> destcitymarketid
    """)
    write_table(db1b, "silver", "db1b_market_clean", inputs=["bronze.db1b_market"],
                partition_by=["year"])

    # --- On-Time: flight-level performance, keyed by *brand* carrier ---------
    # Wholly-owned regionals (Envoy MQ, PSA OH -> AA, etc.) roll up to their brand.
    regional_map = " ".join(f"WHEN '{k}' THEN '{v}'" for k, v in config.REGIONAL_TO_MAINLINE.items())
    ontime = con.sql(f"""
        SELECT
            year, quarter, month, flightdate AS flight_date,
            year || 'Q' || quarter                                        AS yq,
            CASE reporting_airline {regional_map} ELSE reporting_airline END AS carrier,
            reporting_airline                                             AS op_carrier,
            origin, dest,
            LEAST(origincitymarketid, destcitymarketid) || '-' ||
              GREATEST(origincitymarketid, destcitymarketid)              AS market_id,
            origincitymarketid AS origin_city_id, destcitymarketid AS dest_city_id,
            origincityname AS origin_city_name, destcityname AS dest_city_name,
            COALESCE(cancelled, 0) = 1                                    AS is_cancelled,
            COALESCE(diverted, 0) = 1                                     AS is_diverted,
            CASE WHEN COALESCE(cancelled,0)=0 AND COALESCE(diverted,0)=0
                 THEN arrdel15 = 0 END                                    AS is_on_time,
            arrdelay                                                      AS arr_delay_min
        FROM bronze.ontime
        WHERE origincitymarketid <> destcitymarketid
    """)
    write_table(ontime, "silver", "ontime_flights", inputs=["bronze.ontime"], partition_by=["year"])

    # --- Conformed dimension: city markets ---------------------------------
    con2 = connect(("silver",))
    metro = " ".join(f"WHEN {k} THEN '{v}'" for k, v in config.METRO_CODES.items())
    dim = con2.sql(f"""
        WITH names AS (
            SELECT origin_city_id AS city_id, origin_city_name AS city_name, count(*) n
            FROM silver.ontime_flights GROUP BY 1, 2
        ), best_name AS (
            SELECT city_id, arg_max(city_name, n) AS city_name FROM names GROUP BY 1
        ), airports AS (
            SELECT origin_city_id AS city_id, origin AS airport, sum(passengers) pax
            FROM silver.db1b_market_clean GROUP BY 1, 2
        ), ap AS (
            SELECT city_id,
                   string_agg(airport, '/' ORDER BY pax DESC) AS airports,
                   arg_max(airport, pax)                    AS primary_airport
            FROM airports WHERE pax >= 50 GROUP BY 1
        )
        SELECT ap.city_id,
               COALESCE(b.city_name, ap.primary_airport)  AS city_name,
               CASE ap.city_id {metro} ELSE ap.primary_airport END AS city_code,
               ap.primary_airport, ap.airports
        FROM ap LEFT JOIN best_name b USING (city_id)
    """)
    write_table(dim, "silver", "dim_city_market",
                inputs=["silver.ontime_flights", "silver.db1b_market_clean"])

    # airport -> city market, so "LGA" or "DAL" resolve to the right market
    ap = con2.sql("""
        SELECT origin AS airport, arg_max(origin_city_id, passengers) AS city_id, sum(passengers) AS sample_pax
        FROM silver.db1b_market_clean GROUP BY 1
    """)
    write_table(ap, "silver", "dim_airport", inputs=["silver.db1b_market_clean"])


if __name__ == "__main__":
    build()
