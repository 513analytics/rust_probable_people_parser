# probablepeople (Rust)

A Rust port of [probablepeople](https://github.com/datamade/probablepeople) by [DataMade](https://datamade.us).

probablepeople parses a romanized person or company name into labeled parts (given name, surname, corporation name,
legal type, ...) with a conditional random field (CRF). This crate is a pure-Rust implementation, with no Python and no
C at build time or at run time, and its output matches upstream **0.5.6**. The three official models (generic, person
and company) are embedded in the crate.

## Install

```sh
cargo add probablepeople@0.2
```

The minimum supported Rust version is 1.88. All features are off by default:

| Feature | Adds |
|---|---|
| `serde` | `Serialize` / `Deserialize` on the outputs |
| `train` | the `train` module: read labeled XML and train a model |
| `cli` | the `probablepeople` command-line tool (implies `serde`); with `train` too, its `train` command |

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

## Command line

```sh
cargo install probablepeople@0.2 --features cli,train   # leave out `train` if you do not need it
```

```text
probablepeople parse [OPTIONS] [TEXT]
probablepeople tag   [OPTIONS] [TEXT]
probablepeople train [OPTIONS] -o MODEL XML...
probablepeople --help | --version
```

| Option | Meaning |
|---|---|
| `--jsonl` | read one name per line from standard input (not with `TEXT`) |
| `-t`, `--type T` | `generic` (default), `person` or `company` (not with `--model`) |
| `--model PATH` | use your own model file |
| `--` | end of options, so that `TEXT` may start with `-` |
| `-o`, `--output PATH` | `train`: where to write the model (required) |
| `--c1 F`, `--c2 F`, `--min-freq F`, `--max-iterations N` | `train`: see [Training](#training) |

Options may come before or after `TEXT`, and `--opt=value` works like `--opt value`. Giving an option twice is an error.
With no arguments the program prints its help, and `probablepeople <COMMAND> --help` lists a command's options and exit
statuses.

Every input gives one JSON object on one line, the same for a single `TEXT` and with `--jsonl`:

```text
$ probablepeople parse "Jane Smith"
{"input":"Jane Smith","tokens":[{"token":"Jane","label":"GivenName"},{"token":"Smith","label":"Surname"}]}

$ probablepeople tag "Jane Smith"
{"input":"Jane Smith","name_type":"Person","components":{"GivenName":"Jane","Surname":"Smith"}}

$ probablepeople tag "Van Der Berg, Hans"
{"input":"Van Der Berg, Hans","error":{"type":"RepeatedLabelError","message":"...","repeated_label":"GivenName","tokens":[{"token":"Van","label":"GivenName"}, ...]}}
```

`train` prints `{"model":"PATH","examples_read":N,"duplicates_dropped":N,"examples_used":N}`.

Exit status: `0` success; `1` a single `tag` hit a `RepeatedLabelError` (the JSON is still printed, the message also goes
to standard error) or training failed; `2` a usage error, an unreadable model or an I/O error. With `--jsonl`, a
`RepeatedLabelError` is reported on its own line and the status stays `0`. A line that is not UTF-8 is decoded lossily,
and an empty line is an empty input.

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

## Your own models

A `Parser` tags with a CRFsuite model file that you load, such as one trained by this crate. It has the same `parse` and
`tag` as the free functions. One difference: in a `RepeatedLabelError`, `parsed_string` is that model's own parse, while
the free `tag` always reports the generic model's, as Python does.

```rust
use probablepeople::Parser;

// Any CRFsuite model using this crate's labels. Damaged files give an error, not a panic.
let parser = Parser::from_bytes(include_bytes!("models/person_learned_settings.crfsuite"))?;
assert_eq!(parser.tag("Jane Smith")?.get("Surname"), Some("Smith"));
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Training

With the `train` feature the crate trains models from parserator's labeled XML, one element per name and one child per
token, named after its label:

```xml
<NameCollection>
  <Name><GivenName>Jane</GivenName> <Surname>Smith</Surname></Name>
</NameCollection>
```

```sh
probablepeople train -o person.crfsuite training/name_data/labeled/person_labeled.xml
probablepeople tag "Jane Smith" --model person.crfsuite
```

From a library (`cargo add probablepeople@0.2 --features train`):

```rust,ignore
use probablepeople::{train, Parser};

let examples = train::read_xml("person_labeled.xml")?;
let summary = train::train(&examples, &train::Options::default(), "person.crfsuite")?;
let parser = Parser::from_path("person.crfsuite")?;
```

The defaults are parserator's (`c1 = 0.1`, `c2 = 0.01`, `min_freq = 0`). Exact duplicate rows are dropped, keeping the
first, so the same files give the same model bytes.

Know this before you train:

- The trainer is `crfs`, not CRFsuite. Its models are close to CRFsuite's on the same data but not identical, and the
  official models cannot be reproduced. The embedded models are unchanged.
- It has no `delta` stopping test, so it runs to `max_iterations`, by default 1,000.
- It is much slower than CRFsuite: about 21 minutes for the upstream generic set and 1.5 minutes for the company
  set, against under a minute.

Measurements, including accuracy, are in
[`parity/TRAINING.md`](https://github.com/513analytics/rust_probable_people_parser/blob/main/parity/TRAINING.md).

## Authorship

The Rust code in this crate was written by Claude (Anthropic): Claude Opus 5.5, Claude Sonnet 5.5 and Claude Sonnet 5.6, working in Claude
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
