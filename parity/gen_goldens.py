"""Generate the parity goldens from the pinned reference environment (work package P1).

    uv run python gen_goldens.py                 # committed corpora -> parity/goldens/*.jsonl.gz
    PARITY_PRIVATE=/path/names.txt uv run python gen_goldens.py   # also parity/private/goldens.jsonl

The double-metaphone goldens are produced by a separate script (P2) and are not written here.
See parity/README.md for the schema.
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from collections import Counter
from pathlib import Path

import probablepeople as pp
import pycrfsuite

HERE = Path(__file__).resolve().parent
CORPORA = HERE / "corpora"
GOLDENS = HERE / "goldens"
PRIVATE_OUT = HERE / "private" / "goldens.jsonl"

CORPUS_FILES = [  # (file, source label); order fixes the order of the goldens
    ("upstream_tests.txt", "upstream_tests"),
    ("upstream_test_data.txt", "upstream_test_data"),
    ("train_person.txt", "train_person"),
    ("train_company.txt", "train_company"),
    ("edge_cases.txt", "edge_cases"),
    ("unlabeled_sample.txt", "unlabeled_sample"),
]
MODELS = ("generic", "person", "company")

INTERRUPTING = (
    "CorporationNameOrganization",
    "CorporationNameBranchType",
    "CorporationNameBranchIdentifier",
    "ProxiedCorporationNameOrganization",
    "OtherCorporationNameOrganization",
    "OtherCorporationNameBranchType",
    "OtherCorporationNameBranchIdentifier",
)


def dumps(obj) -> str:
    # Python's float repr round-trips exactly; NaN and infinity would not be valid JSON.
    return json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def load_corpus(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line:
            continue
        out.append(json.loads(line))
    return out


def generated_inputs() -> list[tuple[str, str]]:
    """Inputs that are cheaper to build than to write down."""
    return [
        ("JOHN SMITH " * 300, "generated"),
        (" ".join(["Acme"] * 200) + " LLC", "generated"),
        ("A" * 5000, "generated"),
        ("Smith, " * 500 + "John", "generated"),
        ("John and " * 100 + "Jane Smith", "generated"),
        ("x" * 100_000, "generated"),
    ]


def collect_inputs() -> list[tuple[str, str]]:
    seen: dict[str, list[str]] = {}
    for fname, label in CORPUS_FILES:
        for s in load_corpus(CORPORA / fname):
            seen.setdefault(s, [])
            if label not in seen[s]:
                seen[s].append(label)
    for s, label in generated_inputs():
        seen.setdefault(s, []).append(label)
    return [(s, "|".join(v)) for s, v in seen.items()]


def csv_features(features) -> list[list[list]]:
    """What CRFsuite sees: per token, [name, weight] pairs sorted by name (see README)."""
    items = pycrfsuite.ItemSequence(features).items()
    return [[[name, weight] for name, weight in sorted(item.items())] for item in items]


def tag_trace(raw_string: str, type_arg):
    """Re-implementation of upstream tag() that records which branch each token took.

    Returns (tagged_name, name_type, trace, error). It is asserted against the real tag() by the caller.
    """
    tagged: dict[str, list[str]] = {}
    prev_label = None
    and_label = aka_label = proxy_label = False
    trace = []
    parsed = pp.parse(raw_string, type_arg)
    for token, label in parsed:
        parsed_label = label
        action = None
        if label == "And":
            and_label = True
        elif label == "AKA":
            aka_label = True
        elif label == "ProxyFor":
            proxy_label = True
        elif and_label and label in tagged:
            label = "Second" + label
        elif aka_label and label in tagged:
            label = "Other" + label
        elif proxy_label and label in tagged:
            label = "Proxied" + label

        if label not in tagged:
            tagged[label] = [token]
            action = "new"
        elif label == prev_label or prev_label in INTERRUPTING:
            tagged[label].append(token)
            action = "append_same_label" if label == prev_label else "append_after_interrupting"
        elif label in INTERRUPTING:
            tagged[label].append(token)
            action = "append_interrupting"
        else:
            trace.append({"token": token, "parsed": parsed_label, "label": label, "action": "error"})
            return None, None, trace, label
        trace.append({"token": token, "parsed": parsed_label, "label": label, "action": action})
        prev_label = label

    tagged_name = {k: " ".join(v).strip(" ,;") for k, v in tagged.items()}
    if "CorporationName" in tagged_name or "ShortForm" in tagged_name:
        name_type = "Corporation"
    elif and_label:
        name_type = "Household"
    else:
        name_type = "Person"
    return tagged_name, name_type, trace, None


def model_record(s: str, model: str) -> dict:
    # For the generic model the public default is type=None; we call it that way and assert it equals "generic".
    type_arg = None if model == "generic" else model
    parsed = pp.parse(s, type_arg)
    if model == "generic":
        assert parsed == pp.parse(s, "generic")
    labels = [lab for _, lab in parsed]
    tagger = pp.TAGGERS[model]
    probability = None
    if parsed:
        tokens = pp.tokenize(s)
        seq = pp.tokens2features(tokens)
        tags = tagger.tag(seq)
        assert list(tags) == labels
        probability = tagger.probability(tags)
    rec = {
        "input": s,
        "model": model,
        "type_arg": type_arg,
        "labels": labels,
        "probability": probability,
    }
    try:
        tagged, name_type = pp.tag(s, type_arg)
        t_tagged, t_type, trace, err = tag_trace(s, type_arg)
        assert err is None and t_tagged == tagged and t_type == name_type, (s, model)
        rec["tag"] = {"ok": True, "components": [[k, v] for k, v in tagged.items()], "name_type": name_type}
        rec["tag_trace"] = trace
    except pp.RepeatedLabelError as e:
        _, _, trace, err = tag_trace(s, type_arg)
        assert err is not None and f"UNCERTAIN LABEL:  {err}\n" in e.message
        rec["tag"] = {
            "ok": False,
            "error": {
                "type": "RepeatedLabelError",
                "original_string": e.original_string,
                "parsed_string": [[t, lab] for t, lab in e.parsed_string],
                "repeated_label": err,
                "message": e.message,
            },
        }
        rec["tag_trace"] = trace
    return rec


def feature_record(s: str, source: str) -> dict:
    tokens = pp.tokenize(s)
    raw = pp.tokens2features(tokens) if tokens else []
    return {
        "input": s,
        "source": source,
        "tokens": tokens,
        "features_raw": raw,
        "features_crf": csv_features(raw) if raw else [],
    }


def dispatch_probes() -> dict:
    out: dict = {"tag_empty": list(pp.tag("")), "type_none_equals_generic": True}
    for s in ("John Smith", "Acme Inc", "John and Jane Smith", "Mr. & Mrs. John Smith", "Smith, John"):
        assert pp.parse(s) == pp.parse(s, "generic") == pp.parse(s, None)
        assert pp.tag(s) == pp.tag(s, "generic")
    bad = {}
    for t in ("Person", "corporation", "", "address", "unknown"):
        try:
            pp.tag("John Smith", t)
            bad[repr(t)] = "no error"
        except Exception as e:  # noqa: BLE001 (recording upstream behaviour)
            bad[repr(t)] = f"{type(e).__name__}({e})"
    out["invalid_type"] = bad
    try:
        pp.tag("")
        pp.parse("   ", "person")
        out["parse_whitespace"] = pp.parse("   ", "person")
    except Exception as e:  # noqa: BLE001
        out["parse_whitespace"] = repr(e)
    out["tokenize_bytes"] = pp.tokenize(b"John Smith")
    return out


def write_gz(path: Path, lines) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    # mtime=0 and no filename keep the gzip bytes reproducible
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:
        for line in lines:
            gz.write(line.encode() + b"\n")
            n += 1
    return n


def main() -> None:
    inputs = collect_inputs()
    GOLDENS.mkdir(exist_ok=True)

    # One record per (input, model). The three records of an input are adjacent; the features are the same in
    # all three (tokens2features does not depend on the model) and are repeated so each record is self-contained.
    models = []
    for s, src in inputs:
        feat = feature_record(s, src)
        for m in MODELS:
            r = {"input": s, "source": src, "model": m, "tokens": feat["tokens"], "features_raw": feat["features_raw"], "features_crf": feat["features_crf"]}
            mr = model_record(s, m)
            mr.pop("input")
            mr.pop("model")
            r.update(mr)
            models.append(r)
    n_models = write_gz(GOLDENS / "goldens.jsonl.gz", (dumps(r) for r in models))
    n_feat = len(inputs)

    (GOLDENS / "dispatch.json").write_text(json.dumps(dispatch_probes(), indent=2, sort_keys=True) + "\n")

    versions = {d: __import__("importlib.metadata").metadata.version(d) for d in ("probablepeople", "python-crfsuite", "doublemetaphone", "parserator")}
    stats = Counter()
    per_corpus: dict[str, Counter] = {}
    for r in models:
        for src in r["source"].split("|"):
            c = per_corpus.setdefault(src, Counter())
            c[r["model"]] += 1
            if not r["tag"]["ok"]:
                c["tag_error:" + r["model"]] += 1
        stats[r["model"]] += 1
        if not r["tag"]["ok"]:
            stats["tag_error:" + r["model"]] += 1
    print(json.dumps({"versions": versions, "features_records": n_feat, "model_records": n_models, "per_model": stats, "per_corpus": per_corpus}, indent=1, sort_keys=True))

    private = os.environ.get("PARITY_PRIVATE")
    if private:
        names = [l for l in Path(private).read_text(encoding="utf-8").splitlines() if l.strip()]
        PRIVATE_OUT.parent.mkdir(parents=True, exist_ok=True)
        with PRIVATE_OUT.open("w", encoding="utf-8") as f:
            for s in dict.fromkeys(names):
                rec = feature_record(s, "private")
                rec["models"] = {m: model_record(s, m) for m in MODELS}
                f.write(dumps(rec) + "\n")
        print(f"private: {len(set(names))} inputs -> {PRIVATE_OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
