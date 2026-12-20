//! Deterministic randomized test: no input may panic, whatever it contains or however long it is.

use probablepeople::{ModelType, parse, tag, tokenize};

/// xorshift64*: a tiny seeded generator, so the test needs no dependency and is reproducible.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn ch(&mut self) -> char {
        const SPECIAL: &[char] = &[
            '"',
            '\'',
            '(',
            ')',
            ',',
            ';',
            '.',
            ':',
            '/',
            '#',
            '&',
            '@',
            '-',
            ' ',
            '\t',
            '\n',
            '\0',
            '\u{200b}',
            '\u{a0}',
            '\u{2028}',
            '\u{301}',
            'ß',
            'İ',
            'Σ',
            '\u{10ffff}',
            '\u{fffd}',
        ];
        match self.below(4) {
            0 => SPECIAL[self.below(SPECIAL.len() as u64) as usize],
            1 => char::from(b'a' + self.below(26) as u8),
            2 => char::from_u32(self.below(0x80) as u32).unwrap_or('a'),
            _ => char::from_u32(self.below(0x11_0000) as u32).unwrap_or('\u{fffd}'),
        }
    }

    fn string(&mut self, len: usize) -> String {
        (0..len).map(|_| self.ch()).collect()
    }
}

fn exercise(input: &str) {
    let _ = tokenize(input);
    for model in [ModelType::Generic, ModelType::Person, ModelType::Company] {
        let parsed = parse(input, model);
        match tag(input, model) {
            Ok(t) => assert!(t.components.len() <= parsed.len().max(1)),
            Err(e) => {
                let _ = e.to_string();
            }
        }
    }
}

#[test]
fn random_unicode_never_panics() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for _ in 0..3000 {
        let len = rng.below(60) as usize;
        exercise(&rng.string(len));
    }
}

#[test]
fn long_inputs_never_panic() {
    let mut rng = Rng(42);
    exercise(&rng.string(20_000));
    exercise(&"\"".repeat(50_000));
    exercise(&"(".repeat(50_000));
    exercise(&"a-".repeat(30_000));
    exercise(&"x".repeat(100_000));
    exercise(&"John and ".repeat(2_000));
    exercise(&"\u{301}".repeat(10_000));
}

#[test]
fn edge_inputs() {
    for s in [
        "",
        " ",
        "\0",
        "&",
        "/",
        "c/o",
        "\"",
        "'s",
        "..",
        "-",
        "\u{10ffff}",
    ] {
        exercise(s);
    }
}
