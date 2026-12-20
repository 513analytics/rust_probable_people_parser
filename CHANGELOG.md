# Changelog

All notable changes to this crate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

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
