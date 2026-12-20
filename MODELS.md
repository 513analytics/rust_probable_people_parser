# Models and provenance

This file records where every embedded model and data source comes from, with evidence. It is the working record for
the licensing gate; keep it current.

## Reference models

The three CRF models in `models/` are the unmodified model files from the **probablepeople 0.5.6** wheel on PyPI.

| File | Bytes | SHA-256 |
|---|---:|---|
| `models/generic_learned_settings.crfsuite` | 544,260 | `277a1e0c6dfa44e04ad6b8b19694c73b7ad3b31da787a2bc44d06aa67e55141c` |
| `models/person_learned_settings.crfsuite` | 238,776 | `63c655fc4167f574f53361b6c0dd3d917e4aab32d26cbe7f09ce3b32fa3ca18d` |
| `models/company_learned_settings.crfsuite` | 251,272 | `90f5aa0bf3a42c580fcfc431cb7bd373dc7beeec74f07c953f2b64aa7bb9e836` |

Labels in each model (from the Rust unit tests): generic has 23, person has 12 (`And`, `FirstInitial`, `GivenName`,
`LastInitial`, `MiddleInitial`, `MiddleName`, `Nickname`, `PrefixMarital`, `PrefixOther`, `SuffixGenerational`,
`SuffixOther`, `Surname`), company has 11 (`AKA`, `CareOf`, `CorporationCommitteeType`, `CorporationLegalType`,
`CorporationName`, `CorporationNameAndCompany`, `CorporationNameBranchIdentifier`, `CorporationNameBranchType`,
`CorporationNameOrganization`, `ProxyFor`, `ShortForm`).

Versions the reference files and goldens come from (pinned in `parity/pyproject.toml`):

| Package | Version |
|---|---|
| probablepeople | 0.5.6 |
| python-crfsuite | 0.9.12 |
| doublemetaphone | 1.2 |
| parserator | 0.6.9 (latest on PyPI on 2026-12-20; the version that built the 0.5.6 wheel is **not recorded** upstream) |
| probableparsing | 0.0.1 (upstream dependency, supplies `RepeatedLabelError`) |

Upstream release: GitHub tag `v0.5.6` = commit `6dbb3aa7599fba56696b673182fa3223e924a25d` (2024-10-29, "bump up
version num") in https://github.com/datamade/probablepeople. `main` at the time of research (`f1ef5dd`) differs from
this tag only by two GitHub issue templates. The wheel's `__init__.py`, `ratios.py` and `gender.py` are byte-identical
to the tag's files (checked with `cmp`).

### How upstream trains them

The models are not committed upstream; they are trained at wheel build time by `setup.py` (class `TrainModel`), from
the repository root:

```sh
parserator train name_data/labeled/person_labeled.xml,name_data/labeled/company_labeled.xml probablepeople --modelfile=generic
parserator train name_data/labeled/person_labeled.xml  probablepeople --modelfile=person
parserator train name_data/labeled/company_labeled.xml probablepeople --modelfile=company
```

parserator's defaults apply: L1 `c1=0.1`, L2 `c2=0.01`, `feature.minfreq=0`.

### Re-training check (P1, 2026-12-20)

`parity/retrain_check.py` runs the three commands above with parserator 0.6.9 and python-crfsuite 0.9.12 on the
pinned `training/` XML, in a scratch directory, and compares the sha256 values. **They do not match the shipped
models, and cannot be made to match by re-running.**

| Model | shipped sha256 (prefix) | retrained, `PYTHONHASHSEED=0` | retrained, `PYTHONHASHSEED=1` |
|---|---|---|---|
| generic | `277a1e0c...` (544,260 B) | `662a46c5...` (546,344 B) | `e64da851...` (547,480 B) |
| person | `63c655fc...` (238,776 B) | `3159b754...` (238,632 B) | `53e9e1b2...` (239,996 B) |
| company | `90f5aa0b...` (251,272 B) | `95af665c...` (251,704 B) | `24e4bcee...` (251,396 B) |

Why: parserator's `training_data()` (`parserator/main.py`) collects the labeled examples into a Python **`set`** of
`(raw_text, ((token, label), ...))` tuples. String hashing is randomized per process, so the order in which examples
reach the L-BFGS / OWL-QN trainer differs on every run, and so do the learned weights. With a fixed
`PYTHONHASHSEED` the training is deterministic (repeating seed 0 gave three identical files), so the
non-determinism is the set order alone, not pycrfsuite. The hash seed used for the 0.5.6 wheel was not recorded, and
the parserator version that built it is not recorded either, so the shipped bytes cannot be rebuilt. Retrained
models are not byte-identical to each other either, nor to the shipped ones.

Size of the difference, measured with the seed-0 models on all 5,466 golden inputs: labels differ from the shipped
model on 8 sequences (14 of 15,892 tokens) for generic, 14 (23 tokens) for person and 2 (2 tokens) for company. So a
retrained model is not label-identical to the reference, and the shipped models stay the reference models
(`models/` is unchanged). This also bears on the P5 rule "ship `crfs`-trained models only if their labels match the
reference on 100% of the goldens": a retrained model, whatever the engine, will differ from the shipped one, because
the training order is not fixed. P5 should train in a fixed, documented order and compare against the reference
labels with that in mind.

## Provenance findings (P0 research, 2026-12-20)

Method: cloned `datamade/probablepeople` (tag `v0.5.6`) and `dedupeio/dedupe-variable-name`, read `git log` and
`git show` for the files in question, and read upstream issues with `gh`.

### `probablepeople/ratios.py` (2.8 MB, `ratios` dict)

- **Source: US Census Bureau name files.** It is the probability that a token is a given name rather than a surname:
  `prop_given / (prop_given + prop_sur)`, `1` for names only in the first-name files, `0` for names only in the surname
  file. Evidence: commit `5dc62af` (Forest Gregg, 2015-03-13, "use ratios in probablepeople") added `ratios.py` and
  changed `census_names/name_ratio.py`, the generator script, which reads three files in the same directory:
  `dist.female.first` and `dist.male.first` (columns name, percent, cumulative percent, rank; this is the format of the Census
  1990 first-name lists, year not verified) and `app_c.csv` (columns `name,rank,count,prop100k,...,pctwhite,pctblack,pctapi,pctaian,pct2prace,pcthispanic`;
  the Census 2000 surname list, "Appendix C"). Upstream issue #2 ("Surnames and Firstnames") links
  `http://www.census.gov/topics/population/genealogy/data/2000_surnames.html`. The raw files were added in commits
  `6022c9e` (Nov 2014, Cathy Deng, "add raw data - top male & female first names from census"; `513fa97`, "process & add census names", followed) and removed
  from the repo in `7b0112c` (2024-10-25, "remove census info"). The generated table was last touched in `63a9b77`
  ("Code cleanup", 2024-10-25).
- **License of the underlying data:** works of the US federal government are not eligible for copyright
  (17 U.S.C. section 105); the Census files are public domain, and the Census Bureau asks only for citation. The
  derived `ratios.py` ships inside upstream's MIT package. We regenerate our own table from it (see P3), so it carries
  both notices: MIT (upstream's selection and arithmetic) and a "source: US Census Bureau" credit, which will go in
  `THIRD_PARTY_LICENSES.md` when the data lands.
- Caveat: I did not re-download the Census files and recompute the table. The statement is based on the script and
  the history above.

### `probablepeople/gender.py` (100 KB, `gender_names` dict, 5,163 entries)

- **Source: not documented anywhere I could find.** The values are per-name female fractions (`abbey` 1.0, `abdul` 0.0,
  `aaron` 0.008264462809917357 = 1/121, `jamie` 0.6986...). No generator script, README note, comment or issue in
  `datamade/probablepeople` says where the counts came from.
- History: `gender.py` was first added to this repo in commit `1828e97` (Forest Gregg, 2015-11-23, "use gender and fix
  tagging"). It is the same file as `namevariable/gender.py` in `dedupeio/dedupe-variable-name`, which got it earlier in
  commit `3b2a5dd` (Forest Gregg, 2015-08-10, "gender and jr, close #2", at the time `dedupe/variables/gender.py` in the
  `dedupe` repo). `gh search code` for the first value finds only these two repos. The `3b2a5dd` message says "close #2"; the matching
  issue in `dedupe-variable-name` (#2, "Likelihood that both names are same gender") only links
  datamade/dedupe-api#115 and names no data source.
- **License:** the file ships inside upstream's MIT package, and its author is the MIT licensor, but the underlying
  data's license is **unknown** (plausibly US Census or SSA name counts, but this is a guess and the numbers were not
  matched against them). **Open question for the V2 licensing gate**; options: (a) rely on upstream's MIT grant and note
  the unknown origin, (b) ask DataMade (Forest Gregg) where it came from, (c) rebuild the table from SSA baby-names
  data (public domain) and accept that features, and so labels, may differ from the reference model. Option (c) breaks
  exact parity because the reference models were trained with these values as features, so it is not recommended.

### Labeled training data (`name_data/labeled/*.xml`) and `tests/test_data_labeled.xml`

- **Source: DataMade's own hand labeling, plus community contributions, committed to the MIT-licensed repo.** The upstream
  README describes the labeled XML as the training set that contributors extend. Files and history: `person_labeled.xml`
  and `company_labeled.xml` (commit `0e9166f`, 2014-12-08, Cathy Deng, is the first commit under `name_data/labeled`, and
  `0ce06d0` 2015-03-18 added company labeling), with later additions by Forest Gregg, Cathy Deng, Andrew Ziem (2017-2019:
  "Add 89 labeled cases from the CMS Physician data set", "Label 53 churches"), Linh Nguyen, Richard West, Derek Eder and
  Xavier Medrano (2024). 2,898 `<Name>` rows in person, 1,383 in company, 77 in `tests/test_data_labeled.xml`.
- The names were drawn from public data sets the team collected, as shown by the `name_data/unlabeled/` file names and
  commit messages: US Census top first names and surnames, Chicago government employee salaries (`chi_gov_employees`),
  Georgia campaign finance names (`ga_campaign_finance_names`), Chicago business licenses, Virginia corporate
  filings (`va_corporate`, `va_llc`), CMS medical device companies and athlete / professor lists. Rows are also
  hand-edited and synthetic ("synthetic names created from campaign finance data", commit `83935b1`).
- **License:** the whole repo, including these files, is covered by upstream's `LICENSE` (MIT, "Copyright (c) 2014 The
  Atlanta Journal Constitution"). The names of the people and companies come from public records; the training XML is a
  list of name strings with labels, so it is distributed under MIT. Names of real people appear in it, as in upstream.
  We keep the XML under `training/`, outside the published crate (`include` in `Cargo.toml`).
- Pinned copy: `training/name_data/labeled/` and `parity/corpora/upstream/test_data_labeled.xml` are from tag `v0.5.6`
  (`6dbb3aa7599fba56696b673182fa3223e924a25d`). SHA-256: `company_labeled.xml`
  `e6b0b07845706f3309b4bcced7b6749474ce5fe318c59d6f28ca1f0c17e66db0`, `person_labeled.xml`
  `fe30c1cb763700de2d4ac09c1068caa3188d4aec95309f27b4d0bc1e65557266`, `test_data_labeled.xml`
  `ceaf52e56c718216efec0d1a30417f9c9874f95e1e3bdc8625d5b7dc0c633b68`.

### Double metaphone

- **What upstream calls:** `from doublemetaphone import doublemetaphone` (PyPI `doublemetaphone` 1.2,
  https://github.com/dedupeio/doublemetaphone, `setup.py` author Forest Gregg). `probablepeople.tokenFeatures` computes
  `metaphone = doublemetaphone(token_abbrev)` and uses the returned `(primary, secondary)` pair as CRF attributes, so
  the Rust code must reproduce that function's output exactly.
- **License: Artistic-2.0.** The repo's `LICENSE` is "The Artistic License 2.0 ... Copyright (c) 2000-2006, The Perl
  Foundation". Its README says: "Python wrapper for Stephen Lacy's C++ Implementation of Double Metaphone
  (https://github.com/slacy/double-metaphone). The Artistic license for this project has been selected in good faith
  based on the license for the underlying C++ library (corresponding issue slacy/double-metaphone#1)." That issue
  records that the C++ code (`double_metaphone.cc` / `.h` in the PyPI package) traces back to the Perl module
  `Text::DoubleMetaphone`, whose terms are "the same as Perl itself" (GPL-1+ or Artistic). The algorithm is Lawrence
  Philips, "The Double Metaphone Search Algorithm", *C/C++ Users Journal* 18(6), June 2000.
- **Rule for this repo:** never copy or translate that C++ (or the Perl). The C++ output is only used as a golden.
  Observation useful for P2: the C++ caps the code length (`max_length = 32` constant in the source), starts by
  upper-casing the input and ignores non-letters, as described in the code's own comments. Parity must be measured
  against this build, not against other implementations.

#### Shortlist: existing Rust crates (as researched in P0; the P2 result is in the next section)

Searched crates.io for "double metaphone", "doublemetaphone", "double_metaphone", "metaphone" on 2026-12-20. Licenses
are from the crates.io metadata and the packaged `LICENSE`/`Cargo.toml`.

| Crate | Version | License | Rust MSRV | Implements | Notes |
|---|---|---|---|---|---|
| `rphonetic` | 4.0.4 | Apache-2.0 | 1.80 | `DoubleMetaphone` as a port of **Apache Commons Codec** (its file carries the ASF header; README: "Rust port of phonetic Apache commons-codec algorithms") | ~1.9M downloads, maintained (updated 2026-12-15), repo `Dalvany/rphonetic`. The Apache Java `DoubleMetaphone` may differ from the C++ original in edge cases and by default limits codes to 4 chars (`max_length` is configurable here); unverified, the golden decides. Most likely to need a thin wrapper plus a golden check. Brings `serde` as a dependency; check for `default-features`. Apache-2.0 requires reproducing the notice. |
| `verbora-phonetics` | 0.2.0 | MIT | 1.85 | `DoubleMetaphone` implemented from **Philips's 2000 article** (the doc comments cite the CUJ article and its worked examples) | New (2026-08), ~450 downloads, brings `regex` and `verbora-core` / `verbora-tokenizers`. Claims to follow Philips; unproven against the C++ build. |
| `ttaw` | 0.3.1 | MIT | none | `metaphone::` module is a **port of the JavaScript `words/double-metaphone`** (README) | ~330k downloads, but it is an NLP toolbox that pulls `pest` and `reqwest` as required dependencies, which is heavy; could be vendored only if its license allows (MIT does). The JS library is MIT. |
| `tantivy-analysis-contrib` | 0.13.2 | MIT OR Apache-2.0 | 1.80 | Wraps `rphonetic` | Not a separate implementation. |
| `phonetics` | 0.1.0 | MIT | none | Single **Metaphone** only (not double) | Not usable. |
| `metaphone` | 0.1.1 | (not checked) | - | Single Metaphone only (2018) | Not usable. |
| `metaphone3` | 0.2.0 | (not checked) | - | **Metaphone 3** (a different, commercial-lineage algorithm) | Not the same function. |
| `goldenphonetic-core` | 0.1.2 | MIT | none | Soundex / metaphone / nysiis "byte-identical to jellyfish" | Single metaphone, not double. |

Not on the list: `scirs2-text` (Apache-2.0) and `strykelang` mention phonetics but I did not check them. Pure
mentions of a PyPI/JS/Java package do not make an implementation permissively licensed for our purposes: each
candidate's own license matters, and a port of a GPL/Artistic original would be the real risk; `rphonetic` (ASF) and
`ttaw` (MIT JS source) are ports of permissive originals. `verbora-phonetics` states Philips's article as its
source.

#### P2 result: what was used (2026-12-20)

- **How probablepeople calls it:** `token_abbrev` is `token` for the lone token `&`, else
  `re.sub(r"\W", "", re.sub(r"(^[\W]*)|([^.\w]*$)", "", token.lower()))`: lower-cased, with Unicode non-word
  characters removed (letters of any script, digits and `_` stay). `doublemetaphone(token_abbrev)` returns two `str`
  values; `metaphone1` is the primary and `metaphone2` the secondary (equal to the primary when there is no
  alternate, `''` for input with no encodable letter).
- **Golden:** `parity/gen_metaphone_golden.py` -> `parity/goldens/metaphone.jsonl.gz` (909,291 entries): corpus
  tokens from `training/` and the upstream test XML, `/usr/share/dict/words` and `propernames` (lower, upper and
  raw), all 1-3 letter strings, all 4-letter strings over 20 rule letters, random rule-heavy, long, digit, space and
  non-ASCII strings.
- **Crates tried against it:** `rphonetic` 4.0.4 (Apache-2.0) 99.56% with max length 32 (differences: a trailing
  space in the alternate for a final `J`, non-ASCII handling, `WITZ`, `GIER`); `verbora-phonetics` 0.2.0 (MIT) 36.9%
  (digits/leading vowels differ, 4 char cap, no alternate when equal).
- **Chosen:** our own `src/metaphone.rs`, adapted from `rphonetic` (Apache-2.0, kept notice) and fixed to match the
  golden 100%. See `THIRD_PARTY_LICENSES.md`. No Artistic-2.0 code was read or used.
- **Reference quirks found (black-box):** it works on UTF-8 bytes, so every byte >= 0x80 is an unknown character that
  still takes a position; bytes 0xC7 and 0xD1 act as Latin-1 `Ç` and `Ñ`; it never trims; a final `J` adds no
  alternate letter; the `W` rules are independent `if`s; `GIER` needs a word end after it.

## Re-creating this file's facts

```sh
git clone https://github.com/datamade/probablepeople && cd probablepeople && git checkout v0.5.6
git log --format='%h %ad %an %s' --date=short -- probablepeople/ratios.py probablepeople/gender.py name_data/labeled
git show 5dc62af:census_names/name_ratio.py
```
