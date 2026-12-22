# parity/

A `uv` project (Python 3.13) that pins the reference versions (probablepeople 0.5.6, python-crfsuite 0.9.12,
doublemetaphone 1.2, parserator 0.6.9) and generates the golden files the Rust port is compared against. Not part of
the published crate.

## Regenerate

```sh
cd parity
uv sync
uv run python build_corpora.py   # only if the corpora change; needs network for the pinned CSV fetch
uv run python gen_goldens.py     # corpora/*.txt -> goldens/goldens.jsonl.gz + goldens/dispatch.json
uv run python gen_tables.py      # goldens/tables/ratios.json, gender.json
uv run python gen_rust_tables.py # ../src/data/{ratios,gender,unicode}.bin (compact tables embedded in the crate)
uv run python gen_fuzz_goldens.py # goldens/fuzz.jsonl.gz: 1,500 seeded random Unicode/punctuation inputs x 3 models
uv run python train_report.py    # Rust trainer vs pycrfsuite -> the tables in TRAINING.md; about an hour and a half
uv run python retrain_check.py   # rebuilds the 3 models with upstream's commands; ~2 min per seed
```

Output is deterministic (the gzip header has no timestamp): regenerating on the pinned environment gives
byte-identical files. `goldens/metaphone*.jsonl` come from a separate script (work package P2), not from here.

## Corpora (`corpora/`)

One JSON string literal per line (so empty strings, whitespace and control characters survive); lines starting with
`#` are comments, and the sources are recorded in each file's header. All inputs are public.

| File | Strings | Source |
|---|---:|---|
| `upstream_tests.txt` | 18 | literal inputs of upstream `tests/test_tokenizing.py` and `test_tagging.py`, tag v0.5.6 |
| `upstream_test_data.txt` | 77 | raw strings of upstream `tests/test_data_labeled.xml` (parserator `TrainingData`, so tokens are joined exactly as the trainer does) |
| `train_person.txt` | 2,114 | same, from `name_data/labeled/person_labeled.xml` (deduplicated) |
| `train_company.txt` | 766 | same, from `company_labeled.xml` (deduplicated) |
| `unlabeled_sample.txt` | 2,000 | fixed-seed sample (`random.Random(20261220)`) of upstream `name_data/unlabeled/*.csv`, fetched pinned to commit `6dbb3aa7599fba56696b673182fa3223e924a25d`; one-name-per-line files only (four upstream CSVs have no newlines and are skipped), at most 200 characters, deduplicated across files and against the labeled corpora, even per-file quota (in the file header) |
| `edge_cases.txt` | 494 | hand-written for this crate |
| generated in `gen_goldens.py` | 6 | very long inputs (up to 100,000 characters) |
| `upstream/` | | the unmodified upstream XML (see its README) |

All six sources are deduplicated into 5,466 distinct inputs; a record's `source` joins the corpora an input came from
with `|`.

**Private hook:** `PARITY_PRIVATE=/path/to/names.txt uv run python gen_goldens.py` reads one raw name per line (plain
UTF-8, not JSON) and writes `parity/private/goldens.jsonl` (git-ignored), one record per input with the same
fields and the three models nested under `models`. Never commit it.

## `goldens/goldens.jsonl.gz`

16,398 records = 5,466 inputs x 3 models, three adjacent records per input (generic, person, company). The features
do not depend on the model, so they are repeated in each of the three records and each record stands alone.

| Field | Meaning |
|---|---|
| `input`, `source`, `model` | the raw string, its corpora, and `generic` / `person` / `company` |
| `type_arg` | what was passed as `type=`: `null` for generic (the public default), `"person"`, `"company"` |
| `tokens` | `probablepeople.tokenize(input)` |
| `features_raw` | `tokens2features(tokens)`, nested dicts with their Python types kept: `bool`, `int`, `float`, `str`. `[]` if there are no tokens |
| `features_crf` | the attributes CRFsuite sees (rules below) |
| `labels` | the labels of `parse(input, type=type_arg)` |
| `probability` | the tagger's probability of that label sequence (`tagger.probability(tags)`), `null` when there are no tokens |
| `tag` | `{"ok": true, "components": [[label, value], ...], "name_type": "Person"/"Household"/"Corporation"}` (components in dict order, as returned) or `{"ok": false, "error": {type, original_string, parsed_string, repeated_label, message}}` for `RepeatedLabelError` |
| `tag_trace` | per token, which branch `tag()` took: `{token, parsed, label, action}`, where `parsed` is the model label and `label` the label after the `Second`/`Other`/`Proxied` prefix. `action` is `new`, `append_same_label`, `append_after_interrupting`, `append_interrupting` or `error` (the last token of a trace for a failing input). The trace comes from a re-implementation of `tag()` that the generator asserts equal to the real one on every record |

`goldens/dispatch.json` records what `type=` does with unknown values and with empty input.

### Flattening rules (`features_raw` to `features_crf`)

`features_crf` is `pycrfsuite.ItemSequence(features_raw).items()`: per token, one flat map, written as a list of
`[name, weight]` pairs sorted by name (Python string order, by code point). The rules, as observed:

1. A nested dict adds its key and `:` as a prefix to every name inside it: `previous:` and `next:` (the neighbour's
   own features are copied in, including the `rawstring.start` / `rawstring.end` flags added to it), so
   `next:metaphone1:JN` means the next token's `metaphone1` feature.
2. A `str` value becomes the name `key:value` with weight `1.0` (`nopunc:john`, `digits:no_digits`,
   `metaphone1:JN`, `prefix_2:jo`). The value is part of the name, with no escaping, and may contain `:`, any
   Unicode and the empty string (`metaphone2:` for a token with an empty code).
3. `True` and `False` become the name `key` with weight `1.0` and `0.0`. `False` is not dropped: a zero-weight
   attribute is still present (and a model that knows the attribute multiplies by zero).
4. `int` and `float` values become the name `key` with the value as a weight (`length` is `4.0`, `first.name` is
   `0.9968875730661202`). `int` and `float` give the same weights; ints from `ratios` / `vowelRatio` appear in
   `features_raw` as ints and in `features_crf` as `0.0` / `1.0`.
5. The n-gram and prefix features (`prefix_3:joh`, `john`, `joh`) are `key: True` dicts entries named by the
   n-gram itself, so they are the plain names `joh`, `ohn`, `john` with weight `1.0`.
6. Attributes the model has never seen are ignored by CRFsuite and by `crfs`; they are still listed here.

7. Quirk: a feature dict can have a key collision. `tokenFeatures` stores each 4-gram as a key with value `True`;
   `tokens2features` then stores the neighbour dicts under `next` and `previous`. A token containing the 4-gram
   `next` (for example `context`, `nextel`) has `features["next"] = True` and, unless it is the last token, the
   assignment of the neighbour dict replaces that `True`. For the last token the `True` stays, so it has a plain
   attribute `next` with weight `1.0`. P3 must keep Python's dict-overwrite order to match.

Floats are written with Python's `float.__repr__` (shortest round-trip form) in the JSON, so reading them back with
any correct parser gives the same f64. Lone surrogates cannot occur (corpora are UTF-8) and non-ASCII text is
written as `\uXXXX` escapes (with surrogate pairs for characters above U+FFFF).

## `goldens/tables/`

`ratios.json` (154,292 entries) and `gender.json` (5,163 entries): the `ratios` and `gender_names` dicts as one JSON
object, one `"key": value` per line, keys sorted. Values are written with Python's float repr.

| Table | Keys | Value types |
|---|---|---|
| `ratios` | upper-case ASCII, all of them | `int` 151,750 (149,129 are `0`, 2,621 are `1`) and `float` 2,542 (in between); range 0 to 1 |
| `gender` | lower-case ASCII | all `float`, 0.0 to 1.0 |

Types matter when P3 ports `tokenFeatures`: `first.name = ratios.get(token.upper(), 0)` is an `int` for 98% of names
and the value goes to CRFsuite as a weight either way, but `features_raw` keeps the Python type;
`gender_ratio = gender_names.get(token, False)` is `False` (a bool, weight `0.0`) when the name is missing, a float
otherwise. `in.names` is a separate boolean (`token.upper() in ratios`).

## `tests/parity.rs`

End to end: tokens, features (bit-exact weights), labels and `tag()` / error for every record of `goldens.jsonl.gz` and
`fuzz.jsonl.gz`, plus `dispatch.json`. `PARITY.md` at the repository root lists the quirks.

## `tests/crf_parity.rs`

For every record: build `crfs` attributes from `features_crf`, tag with the matching embedded reference model, compare
the labels with `labels`. It prints each mismatch with its Python probability and fails if there is any. `crfs` does
not expose a sequence probability, so the probability is not compared. The goldens are not in the published
crate, so this test only runs from a checkout.
