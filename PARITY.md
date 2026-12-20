# Parity with probablepeople 0.5.6

This crate reproduces probablepeople **0.5.6** (python-crfsuite 0.9.12, doublemetaphone 1.2, probableparsing as
pinned in `parity/pyproject.toml`). `tests/parity.rs` checks, for every golden record and every model (generic, person,
company): the tokens, the CRF features (attribute names and bit-exact weights), the labels, the `tag()` result
(components in order, name type) or the `RepeatedLabelError` (`original_string`, `parsed_string`, `repeated_label` and the
message text), and the `dispatch.json` probes. Corpora: 5,466 inputs (`parity/goldens/goldens.jsonl.gz`) and 1,500 seeded
random punctuation- and Unicode-heavy inputs (`fuzz.jsonl.gz`). The double-metaphone code has its own golden
(`metaphone.jsonl.gz`, 909,291 entries). All of them match 100%.

## Quirks ported on purpose

- **`RepeatedLabelError.parsed_string` is always the generic model's parse**, even for `type=person` or `company`
  (upstream calls `parse(raw_string)` without the type). The labels in the error can therefore differ from the ones that
  caused it.
- **`tag("")` is `({}, "Person")`**, and `parse` of an empty or all-whitespace string is `[]`.
- **4-gram `next` collision.** `tokenFeatures` stores each 4-gram as a dict key with value `True`; `tokens2features` then
  stores the neighbour under `features["next"]`. A token containing the 4-gram `next` (`context`, `nextel`) loses that
  attribute unless it is the last token, where a plain attribute `next` (weight 1.0) stays. The copies seen as `next:` and
  `previous:` by neighbours keep it (`next:next`, `previous:next`).
- **Shared neighbour dicts.** `rawstring.start` is added only to the copy of the first token that the second token sees as
  `previous:`, and `rawstring.end` only to the copy of the last token that the second-to-last token sees as `next:`;
  `seen.comma` latches on once a previous token ends with a comma and is included in the copies.
- **`token in ("&")` is a substring test**, not a tuple test. For a token it means `token == "&"` (the empty string cannot
  occur), so `&` skips the cleaning and keeps its punctuation as `nopunc`.
- **Double metaphone of `&`, `/`, `#` and digit tokens is `('', '')`** (as the reference C++ package returns), and the
  code is capped and byte-oriented like the reference (see `THIRD_PARTY_LICENSES.md`).
- **`first.name` is an `int` or a `float` and `gender_ratio` is `False` or a float** in Python; both reach CRFsuite as
  weights. A missing name gives weight 0.0 (the attribute is still present), an `int` 0 or 1 gives 0.0 or 1.0.
  `more.vowels` is `False`/0/1 in the same way.
- **Boolean features are present with weight 0.0 when false**, as pycrfsuite flattens `False`.
- **Label relabelling.** After an `And`, a repeated label becomes `Second<Label>`; after an `AKA`, `Other<Label>`; after a
  `ProxyFor`, `Proxied<Label>` (checked in that order, and only if the label was already seen). `And`, `AKA` and `ProxyFor`
  themselves are never prefixed, and `And` repeated in two separate places is an error like any other label.
- **Interrupting labels.** A repeated label is appended to (instead of raising) when it equals the previous label, when the
  previous label is one of the seven "interrupting" organization labels, or when the label itself is one.
- **`name_type`** is `Corporation` if `CorporationName` or `ShortForm` is a component (the unprefixed labels only), else
  `Household` if an `And` was seen, else `Person`. Values are the tokens joined with a space, stripped of `" ,;"`.
- **Python regex semantics.** The tokenizer is a hand-written port of the `re.findall` pattern with Python's greedy
  backtracking, `\b` and Unicode `\w` / `\s` (character classes taken from Python 3.13, Unicode 15.1). `token_clean`
  strips leading non-word characters (including `.`) and trailing characters that are neither word characters nor `.`.
- **Repr of the message.** `PARSED TOKENS` is Python's `repr` of a list of string tuples, including its quote choice and
  escapes (`\x..`, `\u....`, `\U........` for non-printable characters).

## Differences that cannot be reproduced

- Python raises `KeyError` for an unknown `type` string. `ModelType` is an enum, so an unknown type cannot be written;
  `Option<ModelType>`-style `None` is `ModelType::Generic` (the default).
- Python accepts `bytes` in `tokenize`; Rust takes `&str`.
- The reference runs on Python 3.13 (Unicode 15.1); `to_lowercase` / `to_uppercase` come from Rust's standard library
  (Unicode 16 on Rust 1.88+), so characters added to Unicode after 15.1 may case-map differently. The goldens do not
  exercise any such character.
- The probability of a label sequence is not exposed (`crfs` does not provide it).
