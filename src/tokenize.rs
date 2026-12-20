//! Port of `probablepeople.tokenize`: Python's `re.findall` with the pattern
//!
//! ```text
//! \bc/o\b  |  [("']*\b[^\s\/,;#&()]+\b[.,;:'")]*  |  [#&@/]
//! ```
//!
//! (flags `re.I | re.VERBOSE | re.UNICODE`), written out by hand so that backtracking and Unicode
//! classes follow Python's `re` exactly.

use crate::data::{is_space, is_word};

fn boundary(chars: &[char], i: usize) -> bool {
    let before = i > 0 && chars.get(i - 1).is_some_and(|&c| is_word(c));
    let after = chars.get(i).is_some_and(|&c| is_word(c));
    before != after
}

fn is_prefix(c: char) -> bool {
    matches!(c, '(' | '"' | '\'')
}

fn is_middle(c: char) -> bool {
    !is_space(c) && !matches!(c, '/' | ',' | ';' | '#' | '&' | '(' | ')')
}

fn is_trailing(c: char) -> bool {
    matches!(c, '.' | ',' | ';' | ':' | '\'' | '"' | ')')
}

/// Alternative 1: `\bc/o\b`, case-insensitive.
fn match_care_of(chars: &[char], p: usize) -> Option<usize> {
    let c0 = chars.get(p)?;
    let c1 = chars.get(p + 1)?;
    let c2 = chars.get(p + 2)?;
    if boundary(chars, p)
        && c0.eq_ignore_ascii_case(&'c')
        && *c1 == '/'
        && c2.eq_ignore_ascii_case(&'o')
        && boundary(chars, p + 3)
    {
        Some(p + 3)
    } else {
        None
    }
}

/// How many prefix characters (`("'`) start at `p`.
fn prefix_run(chars: &[char], p: usize) -> usize {
    chars
        .get(p..)
        .map_or(0, |rest| rest.iter().take_while(|&&c| is_prefix(c)).count())
}

/// Alternative 2: `[("']*\b[^\s\/,;#&()]+\b[.,;:'")]*`, with Python's greedy backtracking order.
fn match_word(chars: &[char], p: usize, prefix: usize) -> Option<usize> {
    for k in (0..=prefix).rev() {
        let q = p + k;
        if !boundary(chars, q) {
            continue;
        }
        let run = chars
            .get(q..)
            .map_or(0, |rest| rest.iter().take_while(|&&c| is_middle(c)).count());
        for len in (1..=run).rev() {
            let e = q + len;
            if boundary(chars, e) {
                let trailing = chars.get(e..).map_or(0, |rest| {
                    rest.iter().take_while(|&&c| is_trailing(c)).count()
                });
                return Some(e + trailing);
            }
        }
    }
    None
}

/// Split a raw name into tokens, as `probablepeople.tokenize` does.
pub(crate) fn tokenize(raw: &str) -> Vec<String> {
    let chars: Vec<char> = raw.chars().collect();
    let mut tokens = Vec::new();
    let mut p = 0usize;
    while p < chars.len() {
        let prefix = prefix_run(&chars, p);
        let end = match_care_of(&chars, p)
            .or_else(|| match_word(&chars, p, prefix))
            .or_else(|| match chars.get(p) {
                Some('#' | '&' | '@' | '/') => Some(p + 1),
                _ => None,
            });
        match end {
            Some(e) if e > p => {
                if let Some(slice) = chars.get(p..e) {
                    tokens.push(slice.iter().collect());
                }
                p = e;
            }
            // No alternative matches here. If the alternative-2 attempt failed on a run of prefix
            // characters, every start inside the run fails too (their attempts are subsets), so skip
            // to its end; this keeps long runs of quotes linear.
            _ => p += prefix.max(1),
        }
    }
    tokens
}
