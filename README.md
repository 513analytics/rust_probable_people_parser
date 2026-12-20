# probablepeople (Rust)

A Rust port of [probablepeople](https://github.com/datamade/probablepeople) by [DataMade](https://datamade.us).

probablepeople parses a romanized person or company name into labeled parts (given name, surname, corporation name,
legal type, ...) with a conditional random field (CRF). This crate is a pure-Rust implementation, with no Python and no
C at build time or at run time, and its output matches upstream **0.5.6**. The three official models (generic, person
and company) are embedded in the crate.

## Install

```sh
cargo add probablepeople
```

The minimum supported Rust version is 1.88. Optional features: `serde` (derive `Serialize` / `Deserialize` on the
outputs) and `cli` (the `probablepeople` command-line tool).

## Usage

### Tokenize and parse

```rust
use probablepeople::{parse, tokenize, Label, ModelType};

assert_eq!(tokenize("Mr. John Smith"), ["Mr.", "John", "Smith"]);

// One label per token. `ModelType::Generic` is probablepeople's default model.
let parsed = parse("Mr. John Smith", ModelType::Generic);
assert_eq!(parsed[0], ("Mr.".to_string(), Label::PrefixMarital));
assert_eq!(parsed[1], ("John".to_string(), Label::GivenName));
assert_eq!(parsed[2], ("Smith".to_string(), Label::Surname));
```

### Tag, with each model

`tag` groups the tokens by label and says what kind of name it is. The components keep the order in which each label
first appeared (like Python's dict).

```rust
use probablepeople::{tag, ModelType, NameType};

// Generic model: people and companies.
let t = tag("Acme Widgets LLC", ModelType::Generic).unwrap();
assert_eq!(t.name_type, NameType::Corporation);
assert_eq!(t.get("CorporationName"), Some("Acme Widgets"));
assert_eq!(t.get("CorporationLegalType"), Some("LLC"));

// Person model: when you know the input is a person.
let t = tag("Smith, John Q Jr.", ModelType::Person).unwrap();
assert_eq!(t.get("Surname"), Some("Smith"));
assert_eq!(t.get("SuffixGenerational"), Some("Jr."));

// Company model: when you know the input is an organization.
let t = tag("Carpenters Local 12", ModelType::Company).unwrap();
assert_eq!(t.name_type, NameType::Corporation);
assert_eq!(t.get("CorporationNameBranchType"), Some("Local"));

// Two people joined by "and" or "&" make a household; repeated labels get a "Second" prefix.
let t = tag("John and Jane Smith", ModelType::Generic).unwrap();
assert_eq!(t.name_type, NameType::Household);
assert_eq!(t.get("GivenName"), Some("John"));
assert_eq!(t.get("SecondGivenName"), Some("Jane"));
```

`Second...` follows an `And`, `Other...` follows an `AKA` ("also known as") and `Proxied...` follows a `ProxyFor`.

### Errors

When the same label shows up in two separate places of a name, the parts cannot be put in one dictionary, and `tag`
returns a `RepeatedLabelError`, as upstream raises one. It carries the original string, the generic model's parse and the
repeated label, and its `Display` is the message Python prints.

```rust
use probablepeople::{tag, ModelType};

let err = tag("Van Der Berg, Hans", ModelType::Generic).unwrap_err();
assert_eq!(err.repeated_label, "GivenName");
assert_eq!(err.parsed_string[0], ("Van".to_string(), "GivenName".to_string()));
assert!(err.to_string().contains("UNCERTAIN LABEL:  GivenName"));
```

An empty name is not an error: `tag("", ..)` is a `Person` with no components, as in Python.

### Threads

The models load once, lazily, on first use, and are shared read-only: call `parse` and `tag` from any number of threads.
No input makes the library panic.

### Command line

```sh
cargo install probablepeople --features cli

probablepeople parse "Mr. John Smith"                  # token<TAB>label lines
probablepeople tag   "Acme Widgets LLC" --type company # JSON, components in order
printf 'John Smith\nAcme Inc.\n' | probablepeople tag --jsonl   # one name per line in, one JSON object per line out
```

`--type` is `generic` (default), `person` or `company`. With `--jsonl`, both `parse` and `tag` read one name per line
from standard input and write one JSON object per line; a name that makes `tag` fail gives an `"error"` object instead of
`"components"`. A failing single `tag` prints the error JSON on standard output, the message on standard error, and exits
with status 1.

## Labels

The label set is the union of the three models (`Label`; `as_str()` gives the exact string). The labels and what they
mean follow the [upstream documentation](https://probablepeople.readthedocs.io/en/latest/).

| Label | Meaning |
|---|---|
| `PrefixMarital` | marital prefix (`Mr.`, `Mrs.`, `Ms.`) |
| `PrefixOther` | other prefix (`Dr.`, `Prof.`, `Rev.`) |
| `GivenName` | given (first) name |
| `FirstInitial` | first name as an initial |
| `MiddleName` | middle name |
| `MiddleInitial` | middle name as an initial |
| `Surname` | surname |
| `LastInitial` | surname as an initial |
| `SuffixGenerational` | generational suffix (`Jr.`, `Sr.`, `III`) |
| `SuffixOther` | other suffix (`MD`, `PhD`, `Esq.`) |
| `Nickname` | nickname, usually in quotes or brackets |
| `And` | conjunction joining two people (`and`, `&`) |
| `CorporationName` | name of a corporation or other organization |
| `CorporationNameOrganization` | organization word (`Union`, `Association`, `Foundation`) |
| `CorporationNameAndCompany` | "and Company" part (`& Co.`, `& Sons`) |
| `CorporationNameBranchType` | branch type (`Local`, `Chapter`, `Division`) |
| `CorporationNameBranchIdentifier` | branch identifier (the `#` and number in `Local # 12`) |
| `CorporationCommitteeType` | committee type (`Political Action Committee`, `Fund`) |
| `CorporationLegalType` | legal type (`Inc.`, `LLC`, `Corp.`) |
| `ShortForm` | short form or acronym used as the name |
| `ProxyFor` | "on behalf of" part |
| `AKA` | "also known as" marker (`dba`, `aka`) |
| `CareOf` | "care of" part (`c/o ...`) |

The person model uses 12 of these labels, the company model 11 and the generic model all 23.

## Parity with upstream

The goal is the same output as probablepeople **0.5.6** (python-crfsuite 0.9.12, doublemetaphone 1.2) on every input:
the same tokens, the same CRF features (names and bit-exact weights), the same labels, and the same `tag()` results,
including `RepeatedLabelError` and its message.

This is tested, not assumed. `parity/` holds a pinned Python environment that generates golden files from the reference
package: 5,466 inputs (upstream's tests, its labeled training data, a sample of its unlabeled data, hand-written edge
cases and very long inputs) plus 1,500 seeded random punctuation- and Unicode-heavy strings, each run through all three
models, and about 900,000 double-metaphone entries. `cargo test` compares every record. On the repository's goldens the
crate matches on 100% of them. The quirks that were ported on purpose (for example, how `tag()` and the feature
dictionaries behave in odd cases) are listed in [`PARITY.md`](PARITY.md). The goldens and the Python environment are not in
the published crate, so the parity tests run from a repository checkout.

The models are the unmodified model files from the probablepeople 0.5.6 wheel; see [`MODELS.md`](MODELS.md).

## Training

Retraining the models is planned for a later release. This version ships the official models.

## Authorship

The Rust code in this crate was written by Claude (Anthropic), Claude Opus 5.5 and Claude Sonnet 5.5, working in Claude
Code, directed and reviewed by 513 Analytics LLC.

## Credits

- [probablepeople](https://github.com/datamade/probablepeople) and
  [parserator](https://github.com/datamade/parserator), by [DataMade](https://datamade.us) (MIT). The algorithm, features,
  models, label set, name data and documentation of labels all come from there; the labeled training data is upstream's
  [`name_data/`](https://github.com/datamade/probablepeople/tree/main/name_data).
- [CRFsuite](https://github.com/chokkan/crfsuite) by Naoaki Okazaki (BSD-3-Clause), and
  [`crfs`](https://github.com/messense/crfs-rs) by messense (MIT), the pure-Rust port of CRFsuite this crate uses to
  evaluate the models.
- [python-crfsuite](https://github.com/scrapinghub/python-crfsuite) (MIT), which trained the reference models.
- The double-metaphone algorithm by Lawrence Philips ("The Double Metaphone Search Algorithm", *C/C++ Users Journal*,
  June 2000). The Rust implementation, `src/metaphone.rs`, is adapted from
  [rphonetic](https://github.com/Dalvany/rphonetic) (Apache-2.0), a port of Apache Commons Codec, and corrected against
  the reference output.
- Name-frequency data derived from US Census Bureau name files (public domain), via upstream's `ratios` table; upstream's
  `gender` table is shipped under upstream's MIT license (its origin is not documented upstream).

Full notices are in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md), and where every model and table comes from is
in [`MODELS.md`](MODELS.md).

## Not affiliated

This crate is an independent port. It is **not affiliated with or endorsed by DataMade**.

## License

`MIT AND Apache-2.0`. Copyright (c) 2026 513 Analytics LLC. Portions Copyright (c) 2014 The Atlanta Journal Constitution
(probablepeople, DataMade). Everything is MIT except `src/metaphone.rs`, which is adapted from
[rphonetic](https://github.com/Dalvany/rphonetic) (Apache-2.0, a port of Apache Commons Codec) and stays under Apache-2.0.
See [`LICENSE`](LICENSE), [`NOTICE`](NOTICE) and [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
