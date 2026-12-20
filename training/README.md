# training/

Labeled training data from upstream, used to re-train the models (feature `train`) and as a parity corpus. This
directory is **not** part of the published crate (see `include` in `Cargo.toml`).

Source: https://github.com/datamade/probablepeople, tag `v0.5.6`, commit `6dbb3aa7599fba56696b673182fa3223e924a25d`
(2024-10-29). License: MIT, Copyright (c) 2014 The Atlanta Journal Constitution (see `LICENSE` and
`THIRD_PARTY_LICENSES.md` at the repository root). Unmodified copies:

| File | Upstream path |
|---|---|
| `name_data/labeled/person_labeled.xml` | `name_data/labeled/person_labeled.xml` |
| `name_data/labeled/company_labeled.xml` | `name_data/labeled/company_labeled.xml` |

SHA-256 values are in `MODELS.md`. The large `name_data/unlabeled/*.csv` files are not copied; work package P1 samples
them for the parity goldens.
