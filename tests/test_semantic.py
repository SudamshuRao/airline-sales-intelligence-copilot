"""Compiler tests against a tiny in-memory gold layer (no lakehouse needed)."""
import duckdb
import pytest

from asic.agent.semantic import Filter, QuerySpec, SpecError, compile_spec


@pytest.fixture()
def con():
    c = duckdb.connect()
    c.execute("CREATE SCHEMA silver; CREATE SCHEMA gold")
    c.execute("""CREATE TABLE silver.dim_city_market AS SELECT * FROM (VALUES
        (1, 'Dallas/Fort Worth, TX', 'DFW', 'DFW', 'DFW/DAL'),
        (2, 'New York, NY', 'NYC', 'EWR', 'EWR/LGA/JFK'),
        (3, 'Charlotte, NC', 'CLT', 'CLT', 'CLT')) t(city_id, city_name, city_code, primary_airport, airports)""")
    c.execute("""CREATE TABLE silver.dim_airport AS SELECT * FROM (VALUES
        ('DFW',1,1),('DAL',1,1),('LGA',2,1),('JFK',2,1),('EWR',2,1),('CLT',3,1)) t(airport, city_id, sample_pax)""")
    # market 1-2: AA 60, DL 40 ; market 2-3: AA 30, WN 70 ; one quarter
    c.execute("""CREATE TABLE gold.market_carrier_quarter AS SELECT * FROM (VALUES
        ('2025Q2', 2025, 2, '1-2', 1, 2, 'AA', 'Network', 'Dallas - NY', 'DFW-NYC', true, 60.0, 6000.0, 1000.0),
        ('2025Q2', 2025, 2, '1-2', 1, 2, 'DL', 'Network', 'Dallas - NY', 'DFW-NYC', true, 40.0, 3000.0, 1000.0),
        ('2025Q2', 2025, 2, '2-3', 2, 3, 'AA', 'Network', 'NY - Charlotte', 'NYC-CLT', true, 30.0, 4500.0, 500.0),
        ('2025Q2', 2025, 2, '2-3', 2, 3, 'WN', 'LCC/ULCC', 'NY - Charlotte', 'NYC-CLT', false, 70.0, 7000.0, 500.0)
    ) t(yq, year, quarter, market_id, city1_id, city2_id, carrier, carrier_type, market_name, market_code,
        is_aa_hub_market, est_passengers, est_revenue, avg_nonstop_miles)""")
    return c


def run(con, spec):
    return con.sql(compile_spec(spec, con)).df()


def test_share_for_single_market_pair(con):
    df = run(con, QuerySpec(dataset="sales", metrics=["market_share", "avg_fare"],
                            filters=[Filter(field="city", value=["DAL"]), Filter(field="city", value=["LGA"]),
                                     Filter(field="carrier", value=["AA"])]))
    assert df.market_share.iloc[0] == pytest.approx(0.6)
    assert df.avg_fare.iloc[0] == pytest.approx(100.0)


def test_share_across_markets_uses_all_carriers_in_denominator(con):
    # AA across both NYC markets: (60+30)/(100+100)
    df = run(con, QuerySpec(dataset="sales", metrics=["market_share"],
                            filters=[Filter(field="city", value=["New York"]), Filter(field="carrier", value=["AA"])]))
    assert df.market_share.iloc[0] == pytest.approx(0.45)


def test_share_grouped_by_carrier_sums_to_one(con):
    df = run(con, QuerySpec(dataset="sales", metrics=["market_share"], dimensions=["carrier"],
                            filters=[Filter(field="city", value=["NYC"])]))
    assert df.market_share.sum() == pytest.approx(1.0)


def test_share_requires_carrier(con):
    with pytest.raises(SpecError, match="carrier"):
        compile_spec(QuerySpec(dataset="sales", metrics=["market_share"]), con)


def test_unknown_metric_message_lists_valid_options(con):
    with pytest.raises(SpecError, match="Valid"):
        compile_spec(QuerySpec(dataset="sales", metrics=["load_factor"]), con)


def test_unresolvable_city(con):
    with pytest.raises(SpecError, match="resolve"):
        compile_spec(QuerySpec(dataset="sales", metrics=["passengers"], filters=[Filter(field="city", value=["Atlantis"])]), con)


def test_bad_quarter_format(con):
    with pytest.raises(SpecError):
        compile_spec(QuerySpec(dataset="sales", metrics=["passengers"], filters=[Filter(field="quarter", value=["Q3 2024"])]), con)


def test_values_are_quoted_not_injected(con):
    with pytest.raises(SpecError):
        compile_spec(QuerySpec(dataset="sales", metrics=["passengers"],
                               filters=[Filter(field="quarter", value=["2025Q2'; DROP TABLE x; --"])]), con)


def test_share_by_carrier_type(con):
    df = run(con, QuerySpec(dataset="sales", metrics=["market_share"], dimensions=["carrier_type"],
                            filters=[Filter(field="city", value=["NYC"])]))
    got = dict(zip(df.carrier_type, df.market_share))
    assert got["LCC/ULCC"] == pytest.approx(0.35) and got["Network"] == pytest.approx(0.65)


def test_share_with_carrier_type_filter_keeps_full_denominator(con):
    df = run(con, QuerySpec(dataset="sales", metrics=["market_share"],
                            filters=[Filter(field="city", value=["CLT"]), Filter(field="carrier_type", value=["LCC/ULCC"])]))
    assert df.market_share.iloc[0] == pytest.approx(0.70)
