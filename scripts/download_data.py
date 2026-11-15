"""Download the public BTS source files used by the pipeline into data/raw/.

DB1B Market (quarterly, ~80-110 MB each) and Reporting Carrier On-Time (monthly,
~25-35 MB each) for 2022Q1-2025Q2. Re-running skips files already present.
Source index: https://transtats.bts.gov/PREZIP/
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asic import config  # noqa: E402


def fetch(name: str, dest: Path) -> None:
    out = dest / name
    if out.exists() and out.stat().st_size > 0:
        print(f"have  {name}")
        return
    dest.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    print(f"get   {name}", flush=True)
    with urllib.request.urlopen(config.BTS_BASE + name, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(out)


def main() -> None:
    for y, q in config.QUARTERS:
        fetch(config.DB1B_PATTERN.format(y=y, q=q), config.RAW / "db1b")
        for m in range(3 * q - 2, 3 * q + 1):
            fetch(config.ONTIME_PATTERN.format(y=y, m=m), config.RAW / "ontime")


if __name__ == "__main__":
    main()
