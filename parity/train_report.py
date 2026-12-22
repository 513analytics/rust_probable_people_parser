"""Compare the Rust trainer (crfs) with pycrfsuite and write the tables of TRAINING.md.

    uv run python train_report.py [--work DIR] [--jobs N]

Needs a Rust toolchain (`cargo` on PATH, or set CARGO). Takes about an hour and a half on a 16-core machine. Models and
traces are kept in DIR (default: parity/private/train, git-ignored); a model that is already there is not
trained again, so delete DIR to start over. Only the part of TRAINING.md between the markers is replaced.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import itertools
import json
import os
import random
import re
import statistics
import struct
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import probablepeople as pp
import pycrfsuite
from lxml import etree
from parserator.data_prep_utils import TrainingData

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LABELED = ROOT / "training" / "name_data" / "labeled"
CARGO = os.environ.get("CARGO", "cargo")

FILES = {
    "generic": ["person_labeled.xml", "company_labeled.xml"],
    "person": ["person_labeled.xml"],
    "company": ["company_labeled.xml"],
}
PARAMS = {"c1": 0.1, "c2": 0.01, "feature.minfreq": 0}
SEEDS = (1, 2, 3, 4, 5)
FOLDS = 5
LIST_CAP = 200
LONG = 2000
MARKS = ("<!-- generated: start -->", "<!-- generated: end -->")


# --- data -------------------------------------------------------------------------------------------


def read_rows(path: Path) -> list[tuple[tuple, str]]:
    """(parserator's row key, the row's XML) for every row, in file order."""
    root = etree.parse(str(path)).getroot()
    data = TrainingData(root)
    return [(key, etree.tostring(el, encoding="unicode", with_tail=False)) for key, el in zip(data, root)]


def training_rows(model: str) -> list[tuple[tuple, str]]:
    """The rows the Rust trainer uses: exact duplicates dropped, first-seen order."""
    seen: dict = {}
    for name in FILES[model]:
        for key, xml in read_rows(LABELED / name):
            seen.setdefault(key, xml)
    return list(seen.items())


def split(key: tuple) -> tuple[tuple, tuple]:
    tokens, labels = zip(*key[1])
    return tokens, labels


def write_xml(path: Path, rows) -> None:
    path.write_text("<NameCollection>\n" + "\n".join(xml for _, xml in rows) + "\n</NameCollection>\n")


# --- training ---------------------------------------------------------------------------------------


def train_crfsuite(job) -> None:
    out, rows, params = job
    out = Path(out)
    if out.with_suffix(".json").exists():
        return
    trainer = pycrfsuite.Trainer(verbose=False, params=params)
    for key in rows:
        tokens, labels = split(key)
        trainer.append(pp.tokens2features(tokens), labels)
    start = time.time()
    trainer.train(str(out))
    seconds = time.time() - start
    log = trainer.logparser
    out.with_suffix(".json").write_text(json.dumps({
        "seconds": seconds,
        "features": int(log.featgen_num_features),
        "loss": [it["loss"] for it in log.iterations],
    }))


def train_rust(job) -> None:
    binary, out, xml, limit = job
    out = Path(out)
    trace = out.with_suffix(".trace")
    if out.exists() and trace.exists() and "Summary" in trace.read_text():
        return
    env = dict(os.environ, TRACE_XML=",".join(map(str, xml)), TRACE_OUT=str(out))
    if limit:
        env["TRACE_MAX"] = str(limit)
    start = time.time()
    with trace.open("w") as f:
        subprocess.run([binary, "--ignored", "--nocapture"], env=env, stdout=f, check=True)
        f.write(f"seconds {time.time() - start:.1f}\n")


def rust_trace(path: Path) -> dict:
    text = path.read_text()
    number = lambda pattern: re.search(pattern, text)
    seconds = number(r"seconds ([\d.]+)")
    # "Iteration k" is printed before step k, when k-1 steps have been taken.
    losses = [float(x) for x in re.findall(r"^Iteration \d+: loss = ([\d.]+)", text, re.M)][2:]
    losses.append(float(number(r"Final loss: ([\d.]+)")[1]))
    return {
        "features": int(number(r"Number of features: (\d+)")[1]),
        "attributes": int(number(r"Number of attributes: (\d+)")[1]),
        "used": int(number(r"examples_used: (\d+)")[1]),
        "loss": losses,
        "seconds": float(seconds[1]) if seconds else None,
    }


def build() -> tuple[str, str]:
    """The release CLI and the trace test binary."""
    out = []
    for target, args in (("probablepeople", ["build", "--features", "cli,train"]),
                         ("train_trace", ["test", "--all-features", "--test", "train_trace", "--no-run"])):
        run = subprocess.run([CARGO, *args, "--release", "--message-format=json"], cwd=ROOT, check=True,
                             capture_output=True, text=True)
        exe = [m["executable"] for line in run.stdout.splitlines()
               if (m := json.loads(line)).get("reason") == "compiler-artifact" and m.get("executable")
               and m["target"]["name"] == target]
        out.append(exe[-1])
    return out[0], out[1]


# --- reading models and tagging -----------------------------------------------------------------------


def weights(path: Path) -> dict:
    """{(kind, source name, label): weight} read from a CRFsuite model file, at full precision."""
    b = path.read_bytes()
    u32 = lambda at: struct.unpack_from("<I", b, at)[0]

    def names(start: int) -> list[str]:
        size, offset = u32(start + 16), u32(start + 20)
        out = []
        for i in range(size):
            record = start + u32(start + offset + 4 * i)
            length = u32(record + 4)
            out.append(b[record + 8 : record + 8 + length - 1].decode())
        return out

    labels, attrs = names(u32(32)), names(u32(36))
    features = u32(28)
    out = {}
    for i in range(u32(features + 8)):
        kind, source, target, weight = struct.unpack_from("<IIId", b, features + 12 + 20 * i)
        out[(kind, (attrs if kind == 0 else labels)[source], labels[target])] = weight
    return out


def predict(path: Path, sequences: list) -> list[list[str]]:
    tagger = pycrfsuite.Tagger()
    tagger.open(str(path))
    return [list(tagger.tag(features)) for features in sequences]


def probabilities(path: Path, sequences: list, labellings: list) -> list[float]:
    tagger = pycrfsuite.Tagger()
    tagger.open(str(path))
    out = []
    for features, labels in zip(sequences, labellings):
        tagger.set(features)
        out.append(tagger.probability(labels))
    return out


def differ(a: list, b: list) -> tuple[list[int], int]:
    """(indices of the strings that differ, number of tokens that differ)."""
    strings = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    return strings, sum(p != q for i in strings for p, q in zip(a[i], b[i]))


def rust_engine_check(cli: str, model: Path, inputs: list[str], expected: list) -> tuple[int, int]:
    """Tag with the Rust library through the CLI and compare with pycrfsuite on the same model file."""
    picked = [i for i, s in enumerate(inputs) if "\n" not in s and not s.endswith("\r")]
    run = subprocess.run([cli, "parse", "--jsonl", "--model", str(model)], check=True, capture_output=True,
                         input="".join(inputs[i] + "\n" for i in picked).encode())
    lines = run.stdout.decode().rstrip("\n").split("\n")
    assert len(lines) == len(picked)
    same = sum([t["label"] for t in json.loads(line)["tokens"]] == expected[i] for i, line in zip(picked, lines))
    return same, len(picked)


# --- report -----------------------------------------------------------------------------------------


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.2f}% ({part:,}/{whole:,})"


def different(part: int, whole: int) -> str:
    return f"{part:,}/{whole:,} ({100 * part / whole:.2f}%)"


def code(s: str) -> str:
    s = json.dumps(s if len(s) <= 80 else s[:77] + "...", ensure_ascii=False)
    return "`" + s.replace("`", "'").replace("|", "\\|") + "`"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=HERE / "private" / "train")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    args = ap.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    cli, trace_bin = build()

    rows = {m: training_rows(m) for m in FILES}
    keys = {m: [k for k, _ in rows[m]] for m in FILES}
    read = {m: sum(len(read_rows(LABELED / f)) for f in FILES[m]) for m in FILES}

    # Full-data trainings first, a few at a time, so that their times mean something.
    xml = {m: [LABELED / f for f in FILES[m]] for m in FILES}
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(train_rust, [(trace_bin, work / f"{m}.rs.crf", xml[m], None) for m in FILES]))
    for m in FILES:
        train_crfsuite((work / f"{m}.py.crf", keys[m], PARAMS))

    # Folds: rows with the same tokens always share a fold.
    folds = {}
    for m in FILES:
        unique = list(dict.fromkeys(split(k)[0] for k in keys[m]))
        random.Random(0).shuffle(unique)
        folds[m] = {tokens: i % FOLDS for i, tokens in enumerate(unique)}

    crfsuite_jobs, rust_jobs = [], []
    for m in FILES:
        rust_jobs.append((trace_bin, work / f"{m}.rslong.crf", xml[m], LONG))
        crfsuite_jobs.append((work / f"{m}.converged.crf", keys[m], PARAMS | {"delta": 0, "max_iterations": 3000}))
        for seed in SEEDS:
            shuffled = list(keys[m])
            random.Random(seed).shuffle(shuffled)
            crfsuite_jobs.append((work / f"{m}.shuffle{seed}.crf", shuffled, PARAMS))
        for f in range(FOLDS):
            train = [r for r in rows[m] if folds[m][split(r[0])[0]] != f]
            path = work / f"{m}.fold{f}.xml"
            write_xml(path, train)
            rust_jobs.append((trace_bin, work / f"{m}.fold{f}.rs.crf", [path], None))
            crfsuite_jobs.append((work / f"{m}.fold{f}.py.crf", [k for k, _ in train], PARAMS))
    with ThreadPoolExecutor(args.jobs) as rust_pool, ProcessPoolExecutor(3) as py_pool:
        rust_done = rust_pool.map(train_rust, rust_jobs)
        list(py_pool.map(train_crfsuite, crfsuite_jobs))
        list(rust_done)

    report = make_report(work, cli, rows, keys, read, folds)
    path = HERE / "TRAINING.md"
    text = path.read_text() if path.exists() else f"# Training\n\n{MARKS[0]}\n{MARKS[1]}\n"
    head, rest = text.split(MARKS[0])
    path.write_text(head + MARKS[0] + "\n\n" + report + "\n" + MARKS[1] + rest.split(MARKS[1])[1])
    print(report)


def make_report(work, cli, rows, keys, read, folds) -> str:
    records = collections.defaultdict(list)
    with gzip.open(HERE / "goldens" / "goldens.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["features_raw"]:
                records[r["model"]].append((r["input"], r["tokens"], r["features_raw"], r["labels"]))
    total_inputs = {m: len(records[m]) for m in FILES}

    out = []
    s1, listing, s2_features, s2_loss, s2_stop, s3, cross, cross_list = [], [], [], [], [], [], [], []
    for m in FILES:
        inputs = [r[0] for r in records[m]]
        tokens = [r[1] for r in records[m]]
        features = [r[2] for r in records[m]]
        n, nt = len(inputs), sum(map(len, tokens))
        rs_path, py_path = work / f"{m}.rs.crf", work / f"{m}.py.crf"
        rs, py = predict(rs_path, features), predict(py_path, features)
        shipped = [r[3] for r in records[m]]
        trace = rust_trace(rs_path.with_suffix(".trace"))
        log = json.loads(py_path.with_suffix(".json").read_text())
        assert trace["used"] == len(keys[m]), "the two trainers did not get the same rows"

        strings, toks = differ(rs, py)
        engine_same, engine_total = rust_engine_check(cli, rs_path, inputs, rs)
        wr, wp = weights(rs_path), weights(py_path)
        diffs = [abs(wr.get(k, 0.0) - wp.get(k, 0.0)) for k in wr.keys() | wp.keys()]
        s1.append([m, f"{len(keys[m]):,}/{read[m]:,}", pct(n - len(strings), n), pct(nt - toks, nt),
                   different(len(differ(rs, shipped)[0]), n), different(len(differ(py, shipped)[0]), n),
                   f"{len(wr):,} / {len(wp):,} / {len(wr.keys() & wp.keys()):,}",
                   f"{max(diffs):.3f} / {statistics.median(diffs):.4f}",
                   f"{trace['seconds']:.0f} s / {log['seconds']:.0f} s", f"{engine_same:,}/{engine_total:,}"])

        p_py = probabilities(py_path, features, py)
        p_py_of_rs = probabilities(py_path, [features[i] for i in strings], [rs[i] for i in strings])
        for i, other in zip(strings, p_py_of_rs):
            changes = ", ".join(f"{code(t)} {a} / {b}" for t, a, b in zip(tokens[i], rs[i], py[i]) if a != b)
            listing.append([m, code(inputs[i]), changes, f"{p_py[i]:.3f}", f"{other:.3f}"])

        # Why they differ.
        s2_features.append([m, f"{trace['features']:,} / {log['features']:,}", f"{trace['attributes']:,}"])
        rs_loss, py_loss = trace["loss"], log["loss"]
        for step in (1, 10, 50, 100, 200, 500):
            s2_loss.append([m, step, f"{rs_loss[step - 1]:.3f}", f"{py_loss[step - 1]:.3f}"])
        long_trace = rust_trace(work / f"{m}.rslong.trace")
        conv_log = json.loads((work / f"{m}.converged.json").read_text())
        rs_long, conv = predict(work / f"{m}.rslong.crf", features), predict(work / f"{m}.converged.crf", features)
        s2_loss.append([m, "stop", f"{rs_loss[-1]:.3f} ({len(rs_loss):,} steps)",
                        f"{py_loss[-1]:.3f} ({len(py_loss):,} steps)"])
        s2_stop.append([m, f"{long_trace['loss'][-1]:.3f} ({len(long_trace['loss']):,})",
                        f"{conv_log['loss'][-1]:.3f} ({len(conv_log['loss']):,})",
                        different(len(strings), n), different(len(differ(py, conv)[0]), n),
                        different(len(differ(rs, conv)[0]), n), different(len(differ(rs_long, conv)[0]), n)])

        # Shuffled orders.
        shuffled = [predict(work / f"{m}.shuffle{s}.crf", features) for s in SEEDS]
        pairs = [differ(a, b) for a, b in itertools.combinations(shuffled, 2)]
        vs_rust = [differ(rs, x) for x in shuffled]
        vs_first = [differ(py, x) for x in shuffled]
        spread = lambda v, i, whole: (
            f"{min(c[i] for c in v):,} to {max(c[i] for c in v):,}, mean {statistics.mean(c[i] for c in v):.1f}"
            f" of {whole:,}")
        pairs = [(len(s), t) for s, t in pairs]
        vs_rust = [(len(s), t) for s, t in vs_rust]
        vs_first = [(len(s), t) for s, t in vs_first]
        s3.append([m, "shuffled vs shuffled (10 pairs)", spread(pairs, 0, n), spread(pairs, 1, nt)])
        s3.append([m, "shuffled vs same order (5)", spread(vs_first, 0, n), spread(vs_first, 1, nt)])
        s3.append([m, "shuffled vs Rust (5)", spread(vs_rust, 0, n), spread(vs_rust, 1, nt)])

        # Cross-model: are the disagreements the same strings, and are they near-ties?
        unstable = {i for i in range(n) if len({tuple(x[i]) for x in shuffled}) > 1}
        unstable_list = sorted(unstable)
        winning = [probabilities(work / f"{m}.shuffle{s}.crf", [features[i] for i in unstable_list],
                                 [x[i] for i in unstable_list]) for s, x in zip(SEEDS, shuffled)]
        lowest = [min(p[j] for p in winning) for j in range(len(unstable_list))]

        def describe(values):
            if not values:
                return ["-", "-", "-"]
            below = lambda limit: different(sum(v < limit for v in values), len(values))
            return [f"{statistics.median(values):.3f}", below(0.6), below(0.9)]

        cross.append([m, "all golden strings (pycrfsuite, same order)", f"{n:,}", *describe(p_py)])
        cross.append([m, "Rust differs from pycrfsuite (pycrfsuite's winner)", len(strings),
                      *describe([p_py[i] for i in strings])])
        cross.append([m, "any 2 of the 5 shuffled runs differ (lowest winner of the 5)", len(unstable),
                      *describe(lowest)])
        both = len(unstable & set(strings))
        cross_list.append([m, different(both, len(strings)) if strings else "-",
                           different(len(unstable), n)])

    out.append("## 1. Same rows, same order\n")
    out.append("Golden strings with at least one token, tagged by each model. \"Rows\" is used/read. Weight counts are"
               " Rust / pycrfsuite / in both; a weight missing from one model counts as 0 in the difference. The last"
               " column compares the Rust library with pycrfsuite's tagger on the Rust-trained model (strings without"
               " a newline).\n")
    out.append(table(["model", "rows", "strings identical", "tokens identical", "Rust vs shipped: strings differ",
                      "pycrfsuite vs shipped: strings differ", "weights", "abs. difference max / median",
                      "training time Rust / CRFsuite", "same labels, Rust engine"], s1))
    out.append(f"\nDisagreeing strings, Rust vs pycrfsuite: {len(listing):,} in total"
               f"{f', first {LIST_CAP} listed' if len(listing) > LIST_CAP else ', all listed'}. A string that two"
               " models get differently appears once for each. P columns are pycrfsuite's probability of its own"
               " labelling and of the Rust labelling.\n")
    out.append(table(["model", "string", "token: Rust / pycrfsuite", "P(own)", "P(Rust's)"], listing[:LIST_CAP]))
    out.append("\n## 2. Why they differ\n")
    out.append("Features generated (before zero weights are pruned), Rust / CRFsuite:\n")
    out.append(table(["model", "features", "attributes in the dictionary (Rust)"], s2_features))
    out.append("\nObjective after the same number of optimizer steps:\n")
    out.append(table(["model", "steps", "Rust (crfs)", "CRFsuite"], s2_loss))
    out.append("\nWhere each run ends up. \"Long\" Rust is limited to 2,000 steps; \"long\" CRFsuite has its"
               " `delta` test switched off (`delta=0`, at most 3,000 steps). Numbers in brackets are steps taken. The"
               " last four columns are golden strings labelled differently.\n")
    out.append(table(["model", "Rust long: objective", "CRFsuite long: objective", "Rust vs CRFsuite (both default)",
                      "CRFsuite default vs long", "Rust default vs CRFsuite long", "Rust long vs CRFsuite long"], s2_stop))
    out.append("\n## 3. How much models vary anyway\n")
    out.append("pycrfsuite on the same rows in 5 shuffled orders.\n")
    out.append(table(["model", "comparison", "strings differing", "tokens differing"], s3))
    out.append(accuracy(work, rows, keys, folds))
    out.append("\n## 5. Cross-model check\n")
    out.append("Probability CRFsuite gives the labelling that wins. A low value means another labelling is close.\n")
    out.append(table(["model", "strings", "count", "median P", "P < 0.6", "P < 0.9"], cross))
    out.append("\nOverlap: how many of the Rust-vs-pycrfsuite disagreements are among the strings on which the shuffled"
               " runs disagree, next to the share of all golden strings that are.\n")
    out.append(table(["model", "Rust disagreements also unstable under shuffling", "all strings unstable"], cross_list))
    return "\n".join(out)


def accuracy(work, rows, keys, folds) -> str:
    test = [k for k, _ in read_rows(HERE / "corpora" / "upstream" / "test_data_labeled.xml")]

    def score(path, test_rows):
        sequences = [pp.tokens2features(split(k)[0]) for k in test_rows]
        gold = [list(split(k)[1]) for k in test_rows]
        got = predict(path, sequences)
        return (sum(a == b for g, p in zip(gold, got) for a, b in zip(g, p)), sum(map(len, gold)),
                sum(g == p for g, p in zip(gold, got)), len(gold))

    held, cv = [], []
    for m in FILES:
        seen = {split(k)[0] for k in keys[m]}
        kept = [k for k in test if split(k)[0] not in seen]
        for name, path in (("shipped", ROOT / "models" / f"{m}_learned_settings.crfsuite"),
                           ("pycrfsuite", work / f"{m}.py.crf"), ("Rust", work / f"{m}.rs.crf")):
            t, nt, s, n = score(path, kept)
            held.append([m, name, f"{len(test) - len(kept)} of {len(test)}", pct(t, nt), pct(s, n)])
        for name, suffix in (("pycrfsuite", "py"), ("Rust", "rs")):
            totals = [0, 0, 0, 0]
            for f in range(FOLDS):
                part = [k for k in keys[m] if folds[m][split(k)[0]] == f]
                totals = [a + b for a, b in zip(totals, score(work / f"{m}.fold{f}.{suffix}.crf", part))]
            t, nt, s, n = totals
            cv.append([m, name, pct(t, nt), pct(s, n)])

    return "\n".join([
        "\n## 4. Accuracy on labelled data\n",
        f"Upstream's `test_data_labeled.xml`: only {len(test)} rows. Rows whose token sequence is in a model's training"
        " data are removed (\"dropped\"). Differences of one or two strings here mean nothing.\n",
        table(["model", "trained by", "dropped", "token accuracy", "whole-string accuracy"], held),
        f"\n{FOLDS}-fold cross-validation over the training rows (fixed split, `random.Random(0)`; rows with the same"
        " tokens share a fold), pooled over the folds. The shipped models cannot be scored this way: they were"
        " trained on all rows.\n",
        table(["model", "trainer", "token accuracy", "whole-string accuracy"], cv),
    ])


if __name__ == "__main__":
    main()
