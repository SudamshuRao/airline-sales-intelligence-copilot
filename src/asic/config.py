"""Central configuration: paths, carrier groupings, thresholds.

Everything that a reviewer might want to change lives here, so the pipeline
code stays free of magic numbers.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("ASIC_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
RAW = DATA / "raw"
LAKE = DATA / "lakehouse"          # Delta tables live here: lakehouse/<layer>/<table>
ARTIFACTS = ROOT / "artifacts"     # model cards, eval reports, plots
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlruns.db').as_posix()}")

# --- Source files (BTS TranStats PREZIP) -----------------------------------
BTS_BASE = "https://transtats.bts.gov/PREZIP/"
DB1B_PATTERN = "Origin_and_Destination_Survey_DB1BMarket_{y}_{q}.zip"
ONTIME_PATTERN = "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip"
QUARTERS = [(y, q) for y in range(2022, 2026) for q in range(1, 5) if (y, q) <= (2025, 2)]

# --- Business definitions ---------------------------------------------------
FOCUS_CARRIER = "AA"
# DB1B is a 10% ticket sample -> multiply sampled passengers by 10 for estimates.
DB1B_SAMPLE_FACTOR = 10
# Standard DB1B fare cleaning (as used in DOT's Domestic Airline Fares Consumer Report):
# drop bulk fares, zero/very low fares (frequent-flyer awards, employee travel) and
# implausibly high fares.
MIN_FARE = 25.0
MAX_FARE = 3_500.0
# Ultra-low-cost and low-cost carriers, used for the "LCC pressure" feature.
LCC_CARRIERS = {"WN", "NK", "F9", "G4", "SY", "B6", "MX", "XP"}
NETWORK_CARRIERS = {"AA", "DL", "UA", "AS"}
# The BTS On-Time PREZIP extract identifies the *operating* carrier only.
# Wholly-owned regional subsidiaries fly exclusively for one mainline brand, so we
# roll them up; capacity-purchase regionals that fly for several brands (SkyWest OO,
# Republic YX) can't be attributed and stay as their own code.
REGIONAL_TO_MAINLINE = {"MQ": "AA", "OH": "AA", "9E": "DL", "QX": "AS"}
# Short codes for multi-airport city markets (IATA metro-style); single-airport
# cities use their airport code.
METRO_CODES = {31703: "NYC", 30852: "WAS", 30977: "CHI", 32457: "SFO", 32467: "MIA",
               30194: "DFW", 31453: "HOU", 32575: "LAX", 30721: "BOS", 30466: "PHX"}
# AA hubs (city-market level: DFW city market includes DAL, ORD includes MDW, etc.)
AA_HUB_AIRPORTS = {"DFW", "CLT", "ORD", "PHL", "PHX", "MIA", "DCA", "LAX", "JFK", "LGA"}

# --- Market universe for modelling ------------------------------------------
# A market enters the modelling universe in a quarter when AA carries at least
# this many *estimated* passengers and the whole market is at least MIN_MKT_PAX.
# Why these numbers: DB1B is a 10% sample, so a 20,000-pax market has ~2,000
# sampled passengers -> standard error of a 40% share ~1.1pp, and of a YoY
# *difference* of two shares ~1.55pp. A 3pp threshold is ~2 standard errors,
# so the label is mostly real movement rather than sampling noise.
MIN_AA_PAX = 2_000
MIN_MKT_PAX = 20_000
# Label: AA share falls by at least this many percentage points vs the same
# quarter one year earlier (year-over-year removes seasonality).
SHARE_DROP_PP = 3.0


def table_path(layer: str, name: str) -> str:
    return str(LAKE / layer / name)
