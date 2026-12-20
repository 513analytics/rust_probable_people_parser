//! Port of `tokens2features` / `tokenFeatures`, producing the flat attributes CRFsuite sees.
//!
//! The Python code builds nested dicts and pycrfsuite flattens them (see `parity/README.md`): a `str`
//! value becomes the attribute `key:value` with weight 1, a bool becomes `key` with weight 1 or 0, a
//! number becomes `key` with the number as its weight, and a nested dict adds `key:` in front of each of
//! its names. This module builds the flat form directly and reproduces the dict-sharing and key-overwrite
//! behaviour of the original, including the `next` 4-gram collision.

use crate::data::{GENDER_TABLE, RATIOS_TABLE, is_alpha, is_digit, is_word};
use crate::metaphone::double_metaphone;

/// One flat CRF attribute: name and weight.
pub(crate) type Attr = (String, f64);

const VOWELS_Y: [char; 6] = ['a', 'e', 'i', 'o', 'u', 'y'];
const PREPOSITIONS: [&str; 4] = ["for", "to", "of", "on"];

fn flag(name: &str, on: bool) -> Attr {
    (name.to_owned(), if on { 1.0 } else { 0.0 })
}

fn text(key: &str, value: &str) -> Attr {
    (format!("{key}:{value}"), 1.0)
}

fn digits(token: &[char]) -> &'static str {
    if !token.is_empty() && token.iter().all(|&c| is_digit(c)) {
        "all_digits"
    } else if token.iter().any(char::is_ascii_digit) {
        "some_digits"
    } else {
        "no_digits"
    }
}

/// `int(n_vowels // float(n_chars))`, or `False` for tokens of one character or fewer: 1 only when every
/// character is a vowel, else 0 (the attribute's weight is 0.0 in all other cases).
fn more_vowels(token: &[char]) -> f64 {
    if token.len() > 1 && token.iter().all(|c| VOWELS_Y.contains(c)) {
        1.0
    } else {
        0.0
    }
}

/// Python's `re.match(r'(["(\']\w+)|(\w+[")\'])', token)`.
fn bracketed_loose(token: &[char]) -> bool {
    let word_run = |from: usize| {
        token
            .get(from..)
            .map_or(0, |r| r.iter().take_while(|&&c| is_word(c)).count())
    };
    if token
        .first()
        .is_some_and(|&c| matches!(c, '"' | '(' | '\''))
        && word_run(1) >= 1
    {
        return true;
    }
    let run = word_run(0);
    run >= 1
        && token
            .get(run)
            .is_some_and(|&c| matches!(c, '"' | ')' | '\''))
}

/// Python's `re.match(r'["(\']\w+[")\']', token)`.
fn bracketed_full(token: &[char]) -> bool {
    if !token
        .first()
        .is_some_and(|&c| matches!(c, '"' | '(' | '\''))
    {
        return false;
    }
    let run = token
        .get(1..)
        .map_or(0, |r| r.iter().take_while(|&&c| is_word(c)).count());
    run >= 1
        && token
            .get(1 + run)
            .is_some_and(|&c| matches!(c, '"' | ')' | '\''))
}

/// `re.sub(r"(^[\W]*)|([^.\w]*$)", "", token.lower())`.
fn clean(token: &str) -> Vec<char> {
    let lower: Vec<char> = token.to_lowercase().chars().collect();
    let start = lower.iter().take_while(|&&c| !is_word(c)).count();
    let mut end = lower.len();
    while end > start && lower.get(end - 1).is_some_and(|&c| !is_word(c) && c != '.') {
        end -= 1;
    }
    lower.get(start..end).unwrap_or_default().to_vec()
}

/// Own features of one token (`tokenFeatures`), flat, before neighbours are added. Whether the token's
/// own `comma` feature is set is returned alongside.
pub(crate) fn token_features(token: &str) -> (Vec<Attr>, bool) {
    let (clean_chars, abbrev): (Vec<char>, Vec<char>) = if token == "&" || token.is_empty() {
        let t: Vec<char> = token.chars().collect();
        (t.clone(), t)
    } else {
        let c = clean(token);
        let a = c.iter().copied().filter(|&ch| is_word(ch)).collect();
        (c, a)
    };
    let abbrev_str: String = abbrev.iter().collect();
    let token_chars: Vec<char> = token.chars().collect();
    let (m1, m2) = double_metaphone(&abbrev_str);
    let upper = abbrev_str.to_uppercase();
    let ratio = RATIOS_TABLE.get(&upper);
    let comma = token.ends_with(',');
    let n = abbrev.len();

    let mut f: Vec<Attr> = Vec::with_capacity(32 + 2 * n);
    f.push(text("nopunc", &abbrev_str));
    f.push(flag("abbrev", clean_chars.last() == Some(&'.')));
    f.push(flag("comma", comma));
    f.push(flag("hyphenated", clean_chars.contains(&'-')));
    f.push(flag("contracted", clean_chars.contains(&'\'')));
    f.push(flag(
        "bracketed",
        bracketed_loose(&token_chars) && !bracketed_full(&token_chars),
    ));
    f.push(flag("fullbracketed", bracketed_full(&token_chars)));
    f.push(("length".to_owned(), n as f64));
    f.push(flag(
        "initial",
        n == 1 && abbrev.iter().all(|&c| is_alpha(c)),
    ));
    f.push(flag(
        "has.vowels",
        abbrev.iter().skip(1).any(|c| VOWELS_Y.contains(c)),
    ));
    f.push(flag(
        "just.letters",
        n > 0 && abbrev.iter().all(|&c| is_alpha(c)),
    ));
    f.push(flag(
        "roman",
        abbrev.iter().all(|c| matches!(c, 'x' | 'v' | 'i')),
    ));
    f.push(flag(
        "endswith.vowel",
        abbrev.last().is_some_and(|c| VOWELS_Y.contains(c)),
    ));
    f.push(text("digits", digits(&abbrev)));
    f.push(text("metaphone1", &m1));
    f.push(text("metaphone2", &m2));
    f.push(("more.vowels".to_owned(), more_vowels(&abbrev)));
    f.push(flag("in.names", ratio.is_some()));
    f.push(flag(
        "prepositions",
        PREPOSITIONS.contains(&abbrev_str.as_str()),
    ));
    f.push(("first.name".to_owned(), ratio.unwrap_or(0.0)));
    f.push((
        "gender_ratio".to_owned(),
        GENDER_TABLE.get(&abbrev_str).unwrap_or(0.0),
    ));
    f.push(flag(
        "possessive",
        clean_chars.len() >= 2 && clean_chars.ends_with(&['\'', 's']),
    ));

    for i in 1..n {
        let prefix: String = abbrev.iter().take(i).collect();
        let suffix: String = abbrev.iter().skip(n - i).collect();
        f.push(text(&format!("prefix_{i}"), &prefix));
        f.push(text(&format!("suffix_{i}"), &suffix));
        if i > 4 {
            break;
        }
    }
    for size in [3usize, 4] {
        for window in abbrev.windows(size) {
            f.push((window.iter().collect(), 1.0));
        }
    }
    (f, comma)
}

/// What `tokens2features` produces, flattened as pycrfsuite does: per token the attributes, sorted by name
/// (code point order) with duplicate names merged.
pub(crate) fn features_crf(tokens: &[String]) -> Vec<Vec<Attr>> {
    let n = tokens.len();
    let own: Vec<(Vec<Attr>, bool)> = tokens.iter().map(|t| token_features(t)).collect();

    // seen.comma: set from the token after the first one whose previous token has `comma`.
    let mut seen_comma = vec![false; n];
    let mut seen = false;
    for k in 1..n {
        if !seen && own.get(k - 1).is_some_and(|o| o.1) {
            seen = true;
        }
        if let Some(s) = seen_comma.get_mut(k) {
            *s = seen;
        }
    }

    // The neighbour copy of token k as seen by another token: own features plus `seen.comma`.
    let copy = |k: usize, extra: Option<&str>| -> Vec<Attr> {
        let mut v = own.get(k).map(|o| o.0.clone()).unwrap_or_default();
        if seen_comma.get(k).copied().unwrap_or(false) {
            v.push(("seen.comma".to_owned(), 1.0));
        }
        if let Some(e) = extra {
            v.push((e.to_owned(), 1.0));
        }
        v
    };

    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let mut v: Vec<Attr> = own.get(k).map(|o| o.0.clone()).unwrap_or_default();
        if seen_comma.get(k).copied().unwrap_or(false) {
            v.push(("seen.comma".to_owned(), 1.0));
        }
        if n == 1 {
            v.push(("singleton".to_owned(), 1.0));
        } else {
            if k == 0 {
                v.push(("rawstring.start".to_owned(), 1.0));
            }
            if k == n - 1 {
                v.push(("rawstring.end".to_owned(), 1.0));
            } else {
                // `features["next"] = <neighbour dict>` replaces the 4-gram attribute "next" (a plain
                // `True`) unless this is the last token.
                v.retain(|(name, _)| name != "next");
            }
        }
        if k + 1 < n {
            let extra = (k + 2 == n).then_some("rawstring.end");
            v.extend(
                copy(k + 1, extra)
                    .into_iter()
                    .map(|(name, w)| (format!("next:{name}"), w)),
            );
        }
        if k >= 1 {
            let extra = (k == 1).then_some("rawstring.start");
            v.extend(
                copy(k - 1, extra)
                    .into_iter()
                    .map(|(name, w)| (format!("previous:{name}"), w)),
            );
        }
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v.dedup_by(|a, b| a.0 == b.0);
        out.push(v);
    }
    out
}
