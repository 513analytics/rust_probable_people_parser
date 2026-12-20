"""Generate the compact binary tables embedded in the crate (work package P3).

    uv run python gen_rust_tables.py

Inputs:  goldens/tables/ratios.json, goldens/tables/gender.json (from gen_tables.py), and the Unicode
         predicates of the reference Python (3.13, Unicode 15.1) for the tokenizer and feature code.
Outputs: ../src/data/ratios.bin, ../src/data/gender.bin, ../src/data/unicode.bin (deterministic).

String table layout (little endian), see src/data/mod.rs:
    u32 count, u32 n_floats,
    u32 key_offsets[count + 1]   (offsets into the key bytes)
    u16 value_codes[count]       (0 = int 0, 1 = int 1, n >= 2 = floats[n - 2])
    f64 floats[n_floats]         (distinct values, bit-exact)
    key bytes (UTF-8, sorted by bytes = by code point)

Unicode table layout: five sections, each `u32 n` then n pairs of `u32 first, u32 last` (inclusive):
    word (str.isalnum() or "_"), space (str.isspace()), alpha (str.isalpha()), digit (str.isdigit()),
    nonprintable (not str.isprintable(); the ASCII space is printable).
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = HERE / "goldens" / "tables"
OUT = HERE.parent / "src" / "data"


def string_table(name: str) -> bytes:
    data = json.loads((TABLES / f"{name}.json").read_text(encoding="utf-8"))
    keys = sorted(data, key=lambda k: k.encode("utf-8"))
    floats: dict[int, int] = {}  # bit pattern -> index
    float_list: list[float] = []
    codes = []
    for k in keys:
        v = data[k]
        if isinstance(v, int) and v in (0, 1):
            codes.append(v)
            continue
        assert isinstance(v, (int, float)), (k, v)
        f = float(v)
        bits = struct.unpack("<Q", struct.pack("<d", f))[0]
        if bits not in floats:
            floats[bits] = len(float_list)
            float_list.append(f)
        codes.append(2 + floats[bits])
    assert len(float_list) + 2 < 65536
    out = bytearray(struct.pack("<II", len(keys), len(float_list)))
    off = 0
    offsets = [0]
    key_bytes = bytearray()
    for k in keys:
        b = k.encode("utf-8")
        key_bytes += b
        off += len(b)
        offsets.append(off)
    out += struct.pack(f"<{len(offsets)}I", *offsets)
    out += struct.pack(f"<{len(codes)}H", *codes)
    out += struct.pack(f"<{len(float_list)}d", *float_list)
    out += key_bytes
    return bytes(out)


def ranges(pred) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = None
    for cp in range(0x110000):
        # Lone surrogates are not Rust chars; leave them out.
        ok = not (0xD800 <= cp <= 0xDFFF) and pred(chr(cp))
        if ok and start is None:
            start = cp
        elif not ok and start is not None:
            out.append((start, cp - 1))
            start = None
    if start is not None:
        out.append((start, 0x10FFFF))
    return out


def unicode_table() -> bytes:
    preds = [
        lambda c: c.isalnum() or c == "_",
        lambda c: c.isspace(),
        lambda c: c.isalpha(),
        lambda c: c.isdigit(),
        lambda c: not c.isprintable(),
    ]
    out = bytearray()
    for p in preds:
        rs = ranges(p)
        out += struct.pack("<I", len(rs))
        for a, b in rs:
            out += struct.pack("<II", a, b)
    return bytes(out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("ratios", "gender"):
        blob = string_table(name)
        (OUT / f"{name}.bin").write_bytes(blob)
        print(name, len(blob), "bytes")
    blob = unicode_table()
    (OUT / "unicode.bin").write_bytes(blob)
    print("unicode", len(blob), "bytes", f"(Python {sys.version.split()[0]})")


if __name__ == "__main__":
    main()
