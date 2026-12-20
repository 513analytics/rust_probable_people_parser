"""Seeded random inputs (punctuation- and Unicode-heavy) run through the reference package.

    uv run python gen_fuzz_goldens.py        # -> goldens/fuzz.jsonl.gz

Same record format as goldens.jsonl.gz, without `features_raw`, `probability` and `tag_trace`. It exercises the
Unicode classes (`\\w`, `\\s`, isalpha, isdigit, isprintable), quote/bracket handling and error messages.
"""

from __future__ import annotations

import random

import gen_goldens as g

WORDS = ["John", "Smith", "SMITH", "Jane", "and", "&", "LLC", "Inc.", "c/o", "C/O", "aka", "dba", "Acme", "Corp,", "Jr.",
         "Mc", "O'Brien", "de la", "Local", "#12", "of", "for", "on behalf of", "Dr.", "Mrs.", "III", "xvi", "Bob", "Mary-Ann"]
UNI = ["é", "Ünal", "ß", "ı", "İ", "ſ", "ﬁ", "Σίσυφος", "ΑΣ", "Привет", "世界", "李", "ا", "٣", "²", "①", "\u0301", "\u200b",
       "\u00a0", "\u2028", "\u3000", "😀", "\x1f", "\x7f", "\t", "\u0085", "ǅ", "ʼn", "Ⅻ", "٠١٢", "_", "—", "«", "»", "…"]
PUNCT = list("\"'()[]{}.,;:!?/\\#&@-+*%$=<>|~^`") + ["''", "\"\"", "((", "))", ".,", ",."]
SEPS = [" ", " ", " ", "  ", ", ", ",", "-", "", "/", "(", ")"]


def piece(r: random.Random) -> str:
    x = r.random()
    if x < 0.4:
        return r.choice(WORDS)
    if x < 0.65:
        return r.choice(UNI)
    if x < 0.85:
        return r.choice(PUNCT)
    return "".join(r.choice("abcdefghijklmnopqrstuvwxyzABCDEFG0123456789") for _ in range(r.randint(1, 8)))


def main() -> None:
    r = random.Random(20261221)
    seen: dict[str, None] = {}
    while len(seen) < 1500:
        s = "".join(piece(r) + r.choice(SEPS) for _ in range(r.randint(1, 12)))
        seen[s] = None
    out = []
    for s in seen:
        feat = g.feature_record(s, "fuzz")
        for m in g.MODELS:
            rec = {"input": s, "source": "fuzz", "model": m, "tokens": feat["tokens"], "features_crf": feat["features_crf"]}
            mr = g.model_record(s, m)
            for k in ("input", "model", "tag_trace", "probability"):
                mr.pop(k)
            rec.update(mr)
            out.append(rec)
    n = g.write_gz(g.GOLDENS / "fuzz.jsonl.gz", (g.dumps(x) for x in out))
    print(n, "records")


if __name__ == "__main__":
    main()
