//! Compares our double metaphone with the golden generated from PyPI `doublemetaphone` 1.2
//! (`parity/gen_metaphone_golden.py`). Every entry must match exactly.

use std::io::{BufRead, BufReader};

use probablepeople::__internal::double_metaphone;

fn golden() -> Vec<(String, String, String)> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/parity/goldens/metaphone.jsonl.gz"
    );
    let file =
        std::fs::File::open(path).expect("golden missing: run parity/gen_metaphone_golden.py");
    let reader = BufReader::new(flate2::read::GzDecoder::new(file));
    reader
        .lines()
        .map(|line| {
            let v: serde_json::Value = serde_json::from_str(&line.expect("read")).expect("json");
            let s = |x: &serde_json::Value| x.as_str().expect("str").to_owned();
            (s(&v["i"]), s(&v["o"][0]), s(&v["o"][1]))
        })
        .collect()
}

#[test]
fn matches_golden_100_percent() {
    let rows = golden();
    assert!(rows.len() > 200_000, "golden too small: {}", rows.len());
    let mut bad = Vec::new();
    for (input, p, q) in &rows {
        let (a, b) = double_metaphone(input);
        if (&a, &b) != (p, q) {
            bad.push(format!("{input:?}: want ({p:?},{q:?}) got ({a:?},{b:?})"));
        }
    }
    assert!(
        bad.is_empty(),
        "{}/{} mismatches, first 20:\n{}",
        bad.len(),
        rows.len(),
        bad.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn never_panics_on_odd_input() {
    // Deterministic xorshift over a mix of ASCII, Latin-1, CJK and emoji code points.
    let alphabet: Vec<char> = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-'.&çÇñÑßÅé日本😀\u{0}\u{300}"
        .chars()
        .collect();
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    for _ in 0..200_000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let len = (x % 40) as usize;
        let mut y = x;
        let s: String = (0..len)
            .map(|_| {
                y = y
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                alphabet[(y >> 33) as usize % alphabet.len()]
            })
            .collect();
        let _ = double_metaphone(&s);
    }
}
