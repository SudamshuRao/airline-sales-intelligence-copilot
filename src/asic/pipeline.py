"""End-to-end pipeline runner (the local stand-in for a Databricks Workflow job).

    python -m asic.pipeline            # bronze -> silver -> gold -> DQ -> features -> train -> monitor -> docs
    python -m asic.pipeline --from gold

Each task is idempotent, so the job can be re-run from any step.
"""
from __future__ import annotations

import argparse
import time

from asic.governance import docs
from asic.lakehouse import bronze, gold, quality, silver
from asic.ml import features, monitor, train

TASKS = [
    ("bronze", bronze.run),
    ("silver", silver.build),
    ("gold", gold.build),
    ("features", features.build),
    ("quality", quality.run),
    ("train", train.main),
    ("monitor", monitor.main),
    ("docs", docs.build),
]


def main(start: str = "bronze") -> None:
    names = [n for n, _ in TASKS]
    for name, fn in TASKS[names.index(start):]:
        t0 = time.perf_counter()
        print(f"\n=== {name} ===")
        fn()
        print(f"=== {name} done in {time.perf_counter() - t0:.1f}s ===")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="bronze", choices=[n for n, _ in TASKS])
    main(ap.parse_args().start)
