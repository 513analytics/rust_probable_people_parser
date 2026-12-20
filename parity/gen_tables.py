"""Snapshot probablepeople's `ratios` and `gender_names` tables as sorted JSON (work package P1).

    uv run python gen_tables.py

P3 generates the Rust data tables from these files. Values are written with Python's float repr, which
round-trips exactly. Keys are sorted by Unicode code point (Python's default string order).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from probablepeople.gender import gender_names
from probablepeople.ratios import ratios

OUT = Path(__file__).resolve().parent / "goldens" / "tables"


def write(name: str, table: dict) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8", newline="\n") as f:
        f.write("{\n")
        items = sorted(table.items())
        for i, (k, v) in enumerate(items):
            assert isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool), (k, v)
            f.write(f"{json.dumps(k, ensure_ascii=True)}: {json.dumps(v, allow_nan=False)}")
            f.write(",\n" if i + 1 < len(items) else "\n")
        f.write("}\n")
    return {
        "entries": len(table),
        "value_types": dict(Counter(type(v).__name__ for v in table.values())),
        "int_values": dict(Counter(v for v in table.values() if isinstance(v, int))),
        "min": min(table.values()),
        "max": max(table.values()),
        "non_ascii_keys": sum(1 for k in table if not k.isascii()),
        "lowercase_keys": sum(1 for k in table if k != k.upper()),
    }


def main() -> None:
    print("ratios", json.dumps(write("ratios.json", ratios)))
    print("gender", json.dumps(write("gender.json", gender_names)))


if __name__ == "__main__":
    main()
