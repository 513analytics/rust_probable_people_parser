"""Build the committed parity corpora under parity/corpora/ (work package P1).

Network is needed only for the unlabeled CSV sample: the files are fetched pinned to the upstream
v0.5.6 commit and cached in parity/.cache/ (git-ignored). Only the sample is committed.

    uv run python build_corpora.py

Every corpus file is UTF-8 text with one JSON string literal per line (so empty strings, whitespace and
control characters survive). Lines starting with '#' are comments.
"""

from __future__ import annotations

import csv
import io
import json
import math
import random
import urllib.request
from pathlib import Path

from lxml import etree
from parserator.data_prep_utils import TrainingData

HERE = Path(__file__).resolve().parent
CORPORA = HERE / "corpora"
CACHE = HERE / ".cache"
TRAINING = HERE.parent / "training" / "name_data" / "labeled"
UPSTREAM_XML = CORPORA / "upstream" / "test_data_labeled.xml"

COMMIT = "6dbb3aa7599fba56696b673182fa3223e924a25d"  # upstream tag v0.5.6
RAW = f"https://raw.githubusercontent.com/datamade/probablepeople/{COMMIT}/name_data/unlabeled/"
SEED = 20261220
SAMPLE_TOTAL = 2000
MAX_LEN = 200

# Unlabeled CSVs that are one name per line. Four upstream files have no newlines (names run together)
# and are skipped: Current_Employee_Names__Salaries__and_Position_Titles.csv,
# incorrectly_parsed_medical_device_corps.csv, medical_device_corps.csv, professors.csv.
CSV_FILES = [
    "athletes.csv",
    "chi_gov_employees.csv",
    "chicago_businesses.csv",
    "ga_campaign_finance_names.csv",
    "tricky_chi_gov_names.csv",
    "unlabeled_athletes.csv",
    "unlabeled_chi_gov_employees.csv",
    "unlabeled_chicago_businesses.csv",
    "unlabeled_ga_campaign_finance_names.csv",
    "unlabeled_incorrectly_parsed_medical_device_corps.csv",
    "unlabeled_professors.csv",
    "unlabeled_tricky_chi_gov_names.csv",
    "unlabeled_va_corporate.csv",
    "va_corporate.csv",
    "va_llc.csv",
]

# Literal inputs from upstream tests/test_tokenizing.py and tests/test_tagging.py at v0.5.6.
UPSTREAM_TEST_INPUTS = [
    "belcher,bob", "bob foo-bar", "foo bar", "foo  bar", "foo bar ", " foo bar",
    "bob b.", "bob b., jr", "bob b. jr", "robert 'bob' belcher", 'robert "bob" belcher',
    "mr & mrs", "same c/o me", "same o/c me", "robert (bob) belcher", "robert(bob) belcher",
    "robert (bob)belcher", "Bob Belcher",
]  # fmt: skip


def write_corpus(name: str, header: list[str], strings: list[str]) -> None:
    path = CORPORA / name
    with path.open("w", encoding="utf-8") as f:
        for h in header:
            f.write(f"# {h}\n")
        for s in strings:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"{name}: {len(strings)} strings")


def raw_strings(xml_path: Path) -> list[str]:
    """Raw strings exactly as parserator's reader yields them (text of each <Name>), deduplicated in order."""
    root = etree.parse(str(xml_path)).getroot()
    seen: dict[str, None] = {}
    for raw_text, _ in TrainingData(root):
        seen.setdefault(raw_text, None)
    return list(seen)


def fetch(name: str) -> str:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / name
    if not path.exists():
        with urllib.request.urlopen(RAW + name, timeout=120) as r:  # noqa: S310 (pinned https URL)
            path.write_bytes(r.read())
    return path.read_text(encoding="utf-8", errors="replace")


def csv_names(name: str) -> list[str]:
    out = []
    for row in csv.reader(io.StringIO(fetch(name), newline="")):
        if len(row) == 1 and 0 < len(row[0]) <= MAX_LEN:
            out.append(row[0])
    return out


def sample_unlabeled(exclude: set[str]) -> tuple[list[str], dict[str, int]]:
    rng = random.Random(SEED)
    pools: dict[str, list[str]] = {}
    taken = set(exclude)
    for name in CSV_FILES:  # fixed order: a name counted in an earlier file is not repeated in a later one
        pool = []
        for s in dict.fromkeys(csv_names(name)):
            if s not in taken:
                taken.add(s)
                pool.append(s)
        pools[name] = sorted(pool)
    # Even quota per file; a small file gives its unused quota to the larger ones.
    remaining = SAMPLE_TOTAL
    quota: dict[str, int] = {}
    todo = sorted(pools, key=lambda n: len(pools[n]))
    for i, n in enumerate(todo):
        share = math.ceil(remaining / (len(todo) - i))
        quota[n] = min(share, len(pools[n]))
        remaining -= quota[n]
    sample: list[str] = []
    for n in CSV_FILES:
        sample.extend(rng.sample(pools[n], quota[n]))
    return sample, quota


def main() -> None:
    CORPORA.mkdir(exist_ok=True)
    src = "https://github.com/datamade/probablepeople tag v0.5.6 (" + COMMIT + "), MIT"
    write_corpus(
        "upstream_tests.txt",
        [
            f"Literal inputs of tests/test_tokenizing.py and tests/test_tagging.py. Source: {src}.",
        ],
        UPSTREAM_TEST_INPUTS,
    )
    test_raw = raw_strings(UPSTREAM_XML)
    write_corpus(
        "upstream_test_data.txt",
        [f"Raw strings rebuilt from tests/test_data_labeled.xml with parserator.TrainingData. Source: {src}."],
        test_raw,
    )
    person = raw_strings(TRAINING / "person_labeled.xml")
    write_corpus(
        "train_person.txt",
        [f"Raw strings rebuilt from name_data/labeled/person_labeled.xml with parserator.TrainingData. Source: {src}."],
        person,
    )
    company = raw_strings(TRAINING / "company_labeled.xml")
    write_corpus(
        "train_company.txt",
        [f"Raw strings rebuilt from name_data/labeled/company_labeled.xml with parserator.TrainingData. Source: {src}."],
        company,
    )
    exclude = set(UPSTREAM_TEST_INPUTS) | set(test_raw) | set(person) | set(company)
    sample, quota = sample_unlabeled(exclude)
    write_corpus(
        "unlabeled_sample.txt",
        [
            f"Fixed-seed sample (random.Random({SEED})) of name_data/unlabeled/*.csv. Source: {src}.",
            f"Pinned fetch: {RAW}<file>. One-name-per-line files only, len<={MAX_LEN}, deduplicated across files and against",
            "the labeled corpora, at most " + str(SAMPLE_TOTAL) + " strings, quota per file below.",
            "quota: " + ", ".join(f"{k}={v}" for k, v in quota.items()),
        ],
        sample,
    )


if __name__ == "__main__":
    main()
