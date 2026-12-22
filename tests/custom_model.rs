//! `Parser`: custom models give the same results as the embedded ones, and bad bytes give errors.

use std::error::Error;

use probablepeople::{ModelError, ModelType, Parser, parse, tag};

type TestResult = Result<(), Box<dyn Error>>;

const MODELS: [(ModelType, &[u8]); 3] = [
    (
        ModelType::Generic,
        include_bytes!("../models/generic_learned_settings.crfsuite"),
    ),
    (
        ModelType::Person,
        include_bytes!("../models/person_learned_settings.crfsuite"),
    ),
    (
        ModelType::Company,
        include_bytes!("../models/company_learned_settings.crfsuite"),
    ),
];

const NAMES: [&str; 6] = [
    "",
    "Jane Smith",
    "Mr. and Mrs. John Q Smith Jr.",
    "Acme Widgets LLC",
    "Van Der Berg, Hans",
    "context nextel & co",
];

fn send_sync<T: Send + Sync>() {}

#[test]
fn matches_the_embedded_models() -> TestResult {
    send_sync::<Parser>();
    for (model, bytes) in MODELS {
        let parser = Parser::from_bytes(bytes)?;
        for name in NAMES {
            assert_eq!(parser.parse(name), parse(name, model), "{model:?} {name:?}");
            match (parser.tag(name), tag(name, model)) {
                (Ok(a), Ok(b)) => assert_eq!(a, b),
                (Err(a), Err(b)) => {
                    // The custom parser reports its own parse; the free function the generic one.
                    assert_eq!(a.repeated_label, b.repeated_label);
                    let own: Vec<(String, String)> = parser
                        .parse(name)
                        .into_iter()
                        .map(|(t, l)| (t, l.to_string()))
                        .collect();
                    assert_eq!(a.parsed_string, own);
                }
                (a, b) => return Err(format!("{model:?} {name:?}: {a:?} != {b:?}").into()),
            }
        }
    }
    Ok(())
}

/// Load damaged bytes; if they are accepted, using them must not panic.
fn exercise(bytes: Vec<u8>) -> bool {
    match Parser::from_bytes(bytes) {
        Ok(p) => {
            for name in NAMES {
                let _ = p.tag(name);
            }
            true
        }
        Err(_) => false,
    }
}

#[test]
fn bad_bytes_are_errors() {
    let bytes = MODELS[1].1;
    assert!(matches!(
        Parser::from_bytes(Vec::new()),
        Err(ModelError::Invalid(_))
    ));
    // Pseudo-random bytes, with and without a plausible header.
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut random = |n: usize| -> Vec<u8> {
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 24) as u8
            })
            .collect()
    };
    for len in [1, 48, 49, 100, 3000, 100_000] {
        assert!(!exercise(random(len)));
        let mut with_header = bytes[..48].to_vec();
        with_header.extend(random(len));
        assert!(!exercise(with_header));
    }
    // Truncated: at every offset in the header, then spread over the file. With the size field patched
    // too, so that the later checks are reached.
    for cut in (0..64).chain((64..bytes.len()).step_by(997)) {
        let mut t = bytes[..cut].to_vec();
        assert!(!exercise(t.clone()), "truncated at {cut}");
        if cut >= 8 {
            t[4..8].copy_from_slice(&u32::try_from(cut).unwrap_or(0).to_le_bytes());
            assert!(!exercise(t), "truncated at {cut}, size patched");
        }
    }
}

#[test]
fn flipped_bytes_do_not_panic() {
    let bytes = MODELS[1].1;
    let mut rejected = 0;
    let offsets = (0..96).chain((96..bytes.len()).step_by(499));
    for at in offsets {
        for flip in [0xff_u8, 0x01, 0x80] {
            let mut b = bytes.to_vec();
            b[at] ^= flip;
            rejected += usize::from(!exercise(b));
        }
    }
    assert!(rejected > 0);
}

#[test]
fn unknown_label() {
    // Rename a label in place (same length) in the label table.
    let mut bytes = MODELS[1].1.to_vec();
    let off_labels = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]) as usize;
    let at = bytes[off_labels..]
        .windows(8)
        .position(|w| w == b"Surname\0")
        .map(|i| i + off_labels);
    assert!(at.is_some());
    if let Some(at) = at {
        bytes[at] = b'X';
        assert!(matches!(
            Parser::from_bytes(bytes),
            Err(ModelError::UnknownLabel(l)) if l == "Xurname"
        ));
    }
}
