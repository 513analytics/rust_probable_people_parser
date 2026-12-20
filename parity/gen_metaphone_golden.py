"""Generate goldens/metaphone.jsonl.gz: input -> [primary, secondary] from PyPI doublemetaphone 1.2.

Used as a black box only. Run: uv run python gen_metaphone_golden.py
See goldens/METAPHONE_README.md for how probablepeople derives the input.
"""
import gzip
import itertools
import json
import random
import re
import string
import xml.etree.ElementTree as ET
from pathlib import Path

from doublemetaphone import doublemetaphone
from probablepeople import tokenize

HERE = Path(__file__).parent
ROOT = HERE.parent
OUT = HERE / "goldens"


def token_abbrev(token: str) -> str:
    # Verbatim behaviour of probablepeople 0.5.6 tokenFeatures.
    if token in ("&"):
        return token
    clean = re.sub(r"(^[\W]*)|([^.\w]*$)", "", token.lower())
    return re.sub(r"\W", "", clean)


def xml_texts(path):
    for el in ET.parse(path).getroot().iter():
        if el.text and el.text.strip():
            yield el.text
        if el.tail and el.tail.strip():
            yield el.tail


def main():
    inputs: dict[str, str] = {}  # input -> source tag (first source wins)

    def add(s, src):
        inputs.setdefault(s, src)

    xmls = sorted((ROOT / "training").rglob("*.xml")) + [HERE / "corpora/upstream/test_data_labeled.xml"]
    for x in xmls:
        for text in xml_texts(x):
            for tok in tokenize(text):
                add(token_abbrev(tok), "corpus_token")
    n_corpus = len(inputs)

    # Word lists: probablepeople lower-cases, so lower is primary; add upper and Capitalized too.
    for f in ("words", "propernames"):
        for w in Path("/usr/share/dict", f).read_text(encoding="utf-8", errors="replace").split():
            add(token_abbrev(w), "wordlist")
            add(w, "wordlist_raw")
            add(w.upper(), "wordlist_upper")
    for w in Path("/usr/share/dict/propernames").read_text().split():
        add(w.capitalize(), "wordlist_cap")

    lower = string.ascii_lowercase
    for n in (1, 2, 3):
        for t in itertools.product(lower, repeat=n):
            add("".join(t), "all_letters")
    for n in (1, 2):
        for t in itertools.product(string.ascii_uppercase, repeat=n):
            add("".join(t), "all_letters_upper")

    names = ("smith jones schmidt thomas wright knight gnome psalm wrack xavier "
             "czech cesar caesar michael character chianti bellocchio joseph jose "
             "gheorghe ghost laugh tough cough bough women vanderbilt macdonald "
             "mcdonald zhang zheng filipowicz wojciechowski szczepanski hugh "
             "arnow arnoff breaux rogier tagliaro agnes vaughan sugar sugarman "
             "edge edgar bacchus accident success schenker schermerhorn sholz").split()
    for w in names:
        for v in (w, w.upper(), w.capitalize()):
            add(v, "names")

    rng = random.Random(20261220)
    # stress: random letter strings (bias to digraph-heavy letters) and mixed content
    alpha = "abcdcdefghgcsztjkwxy" + "aeiouy" * 2 + "chsgkqpbmnrl"
    for _ in range(60000):
        add("".join(rng.choice(alpha) for _ in range(rng.randint(1, 14))), "random_letters")
    for _ in range(5000):
        add("".join(rng.choice(alpha + "0123456789_") for _ in range(rng.randint(1, 12))), "random_digits")
    for _ in range(3000):  # beyond the 4/32 length caps
        add("".join(rng.choice(alpha) for _ in range(rng.randint(15, 80))), "random_long")
    # exhaustive 4-letter strings over the letters the rules care about, plus 5-letter ones ending/starting in them
    for t in itertools.product("abcdghijklmnorstuwxyz", repeat=4):
        add("".join(t), "all_4_letters")
    rule = "aeioucghjkqswxzbdfmnprtvyl"
    for _ in range(150000):
        add("".join(rng.choice(rule) for _ in range(rng.randint(5, 9))), "random_rule_heavy")
    # inputs with spaces (probablepeople never passes them, but the rules look for "VAN ", "SAN ", " C")
    for w in ("van der", "von", "van ", "san jose", "san ", "mac caffrey", "mac gregor", "mc c", " smith", "smith ",
              " ", "  ", "a b", "j ", "jose ", "josé", "jose a", "schmidt ", "gier", "mangier", "gier ", "bacher", "macher"):
        for v in (w, w.upper()):
            add(v, "spaces")
    for d in ("123", "a1b", "1a", "42nd", "x2", "9", "0", "a_b", "_", "__a", "o'brien", "o-neil", "&", "a.b", "st.", "#", "@"):
        add(d, "punct_digits")
    add("", "empty")
    nonascii = ("çan ñandú José josé Çelik Ñu straße Straße STRASSE ßß Zoë Müller MÜLLER Åsa Øre Łukasz łódź "
                "Šimon Žižek Čech Ďurica Ťažký Ľudovít Ňuňu Ŕ Őz Űr Ðorđe Þór Æther Œuvre ÿ ǅ "
                "Ελλάδα Αθήνα Σίσυφος Ж Москва Привет 日本 中文 한국 العربية עברית ไทย "
                "😀 👍🏽 a😀b é è ê ë ï î ô û ù à â ä ö ü ç ñ É Ç Ñ ÇÇ çç ñn nñ cç çc sç çs "
                "ɔ ʃ ʒ ᴀ ǆ ﬁ ﬀ İ ı ı̇ K ẞ ǰ").split()
    for w in nonascii:
        add(w, "nonascii")
        add(w.lower(), "nonascii")
        add(w.upper(), "nonascii")
        for pre in ("a", "s", "c", "z", "g", "t", "k"):
            add(pre + w, "nonascii_mix")
            add(w + pre, "nonascii_mix")
            add(pre + w + pre, "nonascii_mix")
    add("\u00e7" + "".join(["a"]), "nonascii")
    add("a\u0300", "nonascii")  # combining
    add("e\u0301", "nonascii")

    OUT.mkdir(exist_ok=True)
    counts: dict[str, int] = {}
    with gzip.GzipFile(OUT / "metaphone.jsonl.gz", "wb", mtime=0) as gz:
        for s, src in sorted(inputs.items()):
            p, q = doublemetaphone(s)
            assert isinstance(p, str) and isinstance(q, str), (s, p, q)
            gz.write((json.dumps({"i": s, "o": [p, q]}, ensure_ascii=True) + "\n").encode())
            counts[src] = counts.get(src, 0) + 1
    print(len(inputs), "entries; corpus tokens", n_corpus)
    print(counts)


if __name__ == "__main__":
    main()
