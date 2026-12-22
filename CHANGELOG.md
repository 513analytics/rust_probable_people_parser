# Changelog

All notable changes to this crate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## 0.2.0

### Added

- `Parser`: load your own CRFsuite model from bytes or a file and use it like `parse` and `tag`. Damaged, truncated and
  unknown-label models are rejected with a `ModelError`.
- Feature `train`: the `train` module reads parserator's labeled XML and trains a model with `crfs`; see
  `parity/TRAINING.md` in the repository for how its models compare with CRFsuite's.
- CLI: `train` command, `--model`, `--version` (`-V`), `--help` on standard output, `--opt=value` and `--`.

The library API of 0.1.0 and the embedded models are unchanged.

### Changed (CLI output)

- A single `parse` prints a JSON object (`{"input":...,"tokens":[...]}`) instead of `token<TAB>label` lines.
- A single `tag` includes `"input"`, and `"name_type"` now comes before `"components"`, also with `--jsonl`.
- The `RepeatedLabelError` object now has `type`, `message`, `repeated_label` and `tokens` (objects with `token` and
  `label`); `original_string` and `parsed_string` are gone.
- `--help`, and a run with no arguments, exit 0 and print to standard output; they exited 2 and printed to standard error.
  `<command> --help` prints that command's options and exit statuses.
- Giving an option twice is an error; before, the last one won.
- Messages on standard error start with `probablepeople: `. A usage error prints the message and a line pointing to
  `--help`, not the whole usage text.
- An unknown option starting with a single `-` is an error; use `--` for text that starts with `-`.
- With `--jsonl`, a line that is not UTF-8 is decoded lossily instead of ending the run, and a closed output pipe ends
  quietly with status 0.

## 0.1.0

First release: a pure-Rust port of probablepeople 0.5.6.

### Added

- `tokenize`, `parse` and `tag` with the three official models (`ModelType::{Generic, Person, Company}`), the `Label`
  and `NameType` enums, and `RepeatedLabelError` with upstream's message.
- Output identical to probablepeople 0.5.6 on all goldens (tokens, CRF features with bit-exact weights, labels, `tag()`
  results and errors); the quirks that were ported are listed in `PARITY.md`.
- Embedded name tables (`ratios`, `gender`) and Python-compatible Unicode classes as compact binary blobs, plus a
  double-metaphone implementation (Apache-2.0, adapted from rphonetic).
- Optional `serde` feature and `cli` feature (the `probablepeople` binary: `parse`, `tag`, `--type`, `--jsonl`).
- Parity environment under `parity/` (goldens, generators, retrain check) and a randomized no-panic test.

Training is planned for a later release.
