"""Rebuild the three models with upstream's exact setup.py commands and compare with models/ (work package P1).

    uv run python retrain_check.py [--seeds 0 1 2]

For every PYTHONHASHSEED given, the three `parserator train ...` commands from upstream's setup.py are run
in a scratch directory (the installed probablepeople package is copied there, so nothing in the venv is
touched). Prints the sha256 of each result next to the shipped model's, whether two runs with the same seed
agree, and how often the retrained labels differ from the shipped model's on the committed corpora.
The shipped models in models/ are never replaced.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pycrfsuite

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "models"
LABELED = ROOT / "training" / "name_data" / "labeled"

# Exact commands of upstream setup.py (TrainModel.run), v0.5.6.
COMMANDS = {
    "generic": ["name_data/labeled/person_labeled.xml,name_data/labeled/company_labeled.xml", "--modelfile=generic"],
    "person": ["name_data/labeled/person_labeled.xml", "--modelfile=person"],
    "company": ["name_data/labeled/company_labeled.xml", "--modelfile=company"],
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_all(seed: str) -> dict[str, Path]:
    import probablepeople

    work = Path(tempfile.mkdtemp(prefix="pp_retrain_"))
    pkg = work / "probablepeople"
    shutil.copytree(Path(probablepeople.__file__).parent, pkg, ignore=shutil.ignore_patterns("*.crfsuite", "__pycache__"))
    (work / "name_data" / "labeled").mkdir(parents=True)
    for f in ("person_labeled.xml", "company_labeled.xml"):
        shutil.copy(LABELED / f, work / "name_data" / "labeled" / f)
    env = dict(os.environ, PYTHONPATH=f".{os.pathsep}{os.environ.get('PYTHONPATH', '')}", PYTHONHASHSEED=seed)
    parserator = Path(sys.executable).parent / "parserator"
    out = {}
    for name, (data, modelfile) in COMMANDS.items():
        subprocess.run([str(parserator), "train", data, "probablepeople", modelfile], cwd=work, env=env, check=True, capture_output=True)
        out[name] = pkg / f"{name}_learned_settings.crfsuite"
    return out


def label_disagreement(retrained: dict[str, Path]) -> dict[str, tuple[int, int, int, int]]:
    import probablepeople as pp

    rows = []
    with gzip.open(HERE / "goldens" / "goldens.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows.append((r["model"], r["features_raw"], r["labels"]))
    taggers = {}
    for name, path in retrained.items():
        t = pycrfsuite.Tagger()
        t.open(str(path))
        taggers[name] = t
    res = {}
    for name in retrained:
        seqs = [(feat, labels) for m, feat, labels in rows if m == name and feat]
        diff_seq = sum(1 for feat, labels in seqs if list(taggers[name].tag(feat)) != labels)
        tokens = sum(len(labels) for _, labels in seqs)
        diff_tok = sum(
            sum(a != b for a, b in zip(taggers[name].tag(feat), labels)) for feat, labels in seqs
        )
        res[name] = (len(seqs), diff_seq, tokens, diff_tok)
    assert pp  # imported so the env is the pinned one
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", default=["0", "1"])
    args = ap.parse_args()
    print("shipped:")
    for name in COMMANDS:
        print(f"  {name:8s} {sha(MODELS / f'{name}_learned_settings.crfsuite')}")
    first = None
    for seed in args.seeds:
        a = train_all(seed)
        print(f"PYTHONHASHSEED={seed}")
        for name, p in a.items():
            same = sha(p) == sha(MODELS / f"{name}_learned_settings.crfsuite")
            print(f"  {name:8s} {sha(p)}  size={p.stat().st_size}  matches_shipped={same}")
        if first is None:
            first = a
            for name, (n, ds, nt, dt) in label_disagreement(a).items():
                print(f"  vs shipped on goldens [{name}]: {ds}/{n} sequences differ, {dt}/{nt} tokens differ")
    # same seed twice => is training itself deterministic?
    b = train_all(args.seeds[0])
    print(f"repeat of seed {args.seeds[0]}: " + ", ".join(f"{n}={'identical' if sha(b[n]) == sha(first[n]) else 'DIFFERENT'}" for n in b))


if __name__ == "__main__":
    main()
