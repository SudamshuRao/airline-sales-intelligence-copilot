"""Data catalog: business descriptions, owners and column docs for every governed table.

`semantic/catalog.yaml` is the single source of truth. It is used to
  * stamp table descriptions into Delta metadata on write,
  * give the agent business context (what a table/column *means*),
  * generate the data dictionary in docs/.
"""
from __future__ import annotations

from functools import lru_cache

import yaml

from asic import config


@lru_cache(maxsize=1)
def load() -> dict:
    p = config.ROOT / "semantic" / "catalog.yaml"
    if not p.exists():
        return {"tables": {}}
    return yaml.safe_load(p.read_text()) or {"tables": {}}


def table_meta(fqn: str) -> dict:
    return load().get("tables", {}).get(fqn, {})
