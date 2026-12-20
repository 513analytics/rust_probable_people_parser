//! Full parity with probablepeople 0.5.6: every golden record (5,466 inputs x 3 models) must match on
//! tokens, CRF features (names and bit-exact weights), labels, and `tag()` results and errors, plus the
//! dispatch probes. The goldens come from `parity/gen_goldens.py` and are not in the published crate.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use flate2::read::GzDecoder;
use probablepeople::{ModelType, parse, tag, tokenize};
use serde_json::Value;

type TestResult = Result<(), Box<dyn Error>>;

#[derive(Default)]
struct Tally {
    records: usize,
    tokens: usize,
    features: usize,
    labels: usize,
    tag: usize,
    failures: Vec<String>,
}

fn s<'a>(v: &'a Value, k: &str) -> Result<&'a str, Box<dyn Error>> {
    v.get(k)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("field {k:?} missing or not a string").into())
}

fn arr<'a>(v: &'a Value, k: &str) -> Result<&'a Vec<Value>, Box<dyn Error>> {
    v.get(k)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("field {k:?} missing or not an array").into())
}

fn strings(v: &[Value]) -> Result<Vec<String>, Box<dyn Error>> {
    v.iter()
        .map(|x| {
            x.as_str()
                .map(str::to_owned)
                .ok_or_else(|| "not a string".into())
        })
        .collect()
}

fn pairs(v: &[Value]) -> Result<Vec<(String, String)>, Box<dyn Error>> {
    v.iter()
        .map(|p| {
            let a = p.get(0).and_then(Value::as_str).ok_or("pair[0]")?;
            let b = p.get(1).and_then(Value::as_str).ok_or("pair[1]")?;
            Ok((a.to_owned(), b.to_owned()))
        })
        .collect()
}

fn model_type(name: &str) -> Result<ModelType, Box<dyn Error>> {
    match name {
        "generic" => Ok(ModelType::Generic),
        "person" => Ok(ModelType::Person),
        "company" => Ok(ModelType::Company),
        other => Err(format!("unknown model {other}").into()),
    }
}

fn features_match(rec: &Value, tokens: &[String]) -> Result<Option<String>, Box<dyn Error>> {
    let want = arr(rec, "features_crf")?;
    let got = probablepeople::__internal::features_crf(tokens);
    if want.len() != got.len() {
        return Ok(Some(format!("token count {} != {}", got.len(), want.len())));
    }
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        let w = w.as_array().ok_or("token features not an array")?;
        if w.len() != g.len() {
            let wn: Vec<&str> = w.iter().filter_map(|p| p.get(0)?.as_str()).collect();
            let gn: Vec<&str> = g.iter().map(|(n, _)| n.as_str()).collect();
            let missing: Vec<_> = wn.iter().filter(|n| !gn.contains(n)).collect();
            let extra: Vec<_> = gn.iter().filter(|n| !wn.contains(n)).collect();
            return Ok(Some(format!(
                "token {i}: {} attrs != {} (missing {missing:?}, extra {extra:?})",
                g.len(),
                w.len()
            )));
        }
        for (wp, (gn, gw)) in w.iter().zip(g) {
            let wn = wp.get(0).and_then(Value::as_str).ok_or("name")?;
            let ww = wp.get(1).and_then(Value::as_f64).ok_or("weight")?;
            if wn != gn || ww.to_bits() != gw.to_bits() {
                return Ok(Some(format!(
                    "token {i}: {gn:?}={gw} but python has {wn:?}={ww}"
                )));
            }
        }
    }
    Ok(None)
}

fn tag_matches(
    rec: &Value,
    input: &str,
    model: ModelType,
) -> Result<Option<String>, Box<dyn Error>> {
    let want = rec.get("tag").ok_or("tag")?;
    let ok = want.get("ok").and_then(Value::as_bool).ok_or("ok")?;
    match (ok, tag(input, model)) {
        (true, Ok(t)) => {
            let comps = pairs(arr(want, "components")?)?;
            let name_type = s(want, "name_type")?;
            if t.components != comps || t.name_type.as_str() != name_type {
                return Ok(Some(format!(
                    "tag: got {:?} {}, python {comps:?} {name_type}",
                    t.components, t.name_type
                )));
            }
        }
        (false, Err(e)) => {
            let err = want.get("error").ok_or("error")?;
            let parsed = pairs(arr(err, "parsed_string")?)?;
            if e.original_string != s(err, "original_string")?
                || e.parsed_string != parsed
                || e.repeated_label != s(err, "repeated_label")?
            {
                return Ok(Some(format!("error fields differ: {e:?}")));
            }
            if e.to_string() != s(err, "message")? {
                return Ok(Some(format!(
                    "error message differs:\n--- got\n{e}\n--- python\n{}",
                    s(err, "message")?
                )));
            }
        }
        (true, Err(e)) => return Ok(Some(format!("tag errored, python did not: {e:?}"))),
        (false, Ok(t)) => return Ok(Some(format!("tag succeeded, python errored: {t:?}"))),
    }
    Ok(None)
}

/// Compare every record of a golden file; `want_inputs` is the number of distinct inputs expected.
fn check_goldens(file_name: &str, want_inputs: usize) -> TestResult {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("parity/goldens")
        .join(file_name);
    let file = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let reader = BufReader::new(GzDecoder::new(file));
    let mut tallies: BTreeMap<String, Tally> = BTreeMap::new();
    let mut by_input: BTreeMap<String, ()> = BTreeMap::new();

    for line in reader.lines() {
        let rec: Value = serde_json::from_str(&line?)?;
        let input = s(&rec, "input")?;
        let name = s(&rec, "model")?;
        let model = model_type(name)?;
        let t = tallies.entry(name.to_owned()).or_default();
        t.records += 1;
        by_input.insert(input.to_owned(), ());
        let mut fail = |what: &str, detail: String| {
            if t.failures.len() < 20 {
                let shown: String = input.chars().take(100).collect();
                t.failures
                    .push(format!("{what} [{name}] {shown:?}: {detail}"));
            }
        };

        let want_tokens = strings(arr(&rec, "tokens")?)?;
        let tokens = tokenize(input);
        let tokens_ok = tokens == want_tokens;
        if !tokens_ok {
            fail("TOKENS", format!("got {tokens:?} want {want_tokens:?}"));
        }
        // Features and labels are computed from the golden tokens, so a tokenizer slip does not hide them.
        let features_ok = match features_match(&rec, &want_tokens)? {
            None => true,
            Some(d) => {
                fail("FEATURES", d);
                false
            }
        };
        let want_labels = strings(arr(&rec, "labels")?)?;
        let got_labels: Vec<String> = parse(input, model)
            .into_iter()
            .map(|(_, l)| l.as_str().to_owned())
            .collect();
        let labels_ok = got_labels == want_labels;
        if !labels_ok {
            fail("LABELS", format!("got {got_labels:?} want {want_labels:?}"));
        }
        let tag_ok = match tag_matches(&rec, input, model)? {
            None => true,
            Some(d) => {
                fail("TAG", d);
                false
            }
        };
        let t = tallies.entry(name.to_owned()).or_default();
        t.tokens += usize::from(tokens_ok);
        t.features += usize::from(features_ok);
        t.labels += usize::from(labels_ok);
        t.tag += usize::from(tag_ok);
    }

    let mut bad = 0;
    for (model, t) in &tallies {
        println!(
            "{model}: tokens {}/{n}, features {}/{n}, labels {}/{n}, tag {}/{n}",
            t.tokens,
            t.features,
            t.labels,
            t.tag,
            n = t.records
        );
        for f in &t.failures {
            println!("  FAIL {f}");
        }
        bad += t.records * 4 - (t.tokens + t.features + t.labels + t.tag);
    }
    println!("{file_name}: {} distinct inputs", by_input.len());
    assert_eq!(
        by_input.len(),
        want_inputs,
        "unexpected number of golden inputs"
    );
    assert_eq!(tallies.len(), 3, "expected goldens for all three models");
    assert_eq!(bad, 0, "{bad} parity failures (listed above)");
    Ok(())
}

/// Corpora: upstream tests, labeled training data, unlabeled sample, edge cases, very long inputs.
#[test]
fn matches_python_on_all_goldens() -> TestResult {
    check_goldens("goldens.jsonl.gz", 5466)
}

/// Seeded random punctuation- and Unicode-heavy inputs (`parity/gen_fuzz_goldens.py`).
#[test]
fn matches_python_on_fuzz_goldens() -> TestResult {
    check_goldens("fuzz.jsonl.gz", 1500)
}

#[test]
fn dispatch_probes() -> TestResult {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("parity/goldens/dispatch.json");
    let probes: Value = serde_json::from_reader(File::open(&path)?)?;

    // Python: tag("") == ({}, "Person") and parse of whitespace is [].
    let empty = tag("", ModelType::Generic)?;
    assert!(empty.components.is_empty());
    assert_eq!(
        empty.name_type.as_str(),
        probes["tag_empty"][1].as_str().ok_or("tag_empty")?
    );
    assert!(
        probes["tag_empty"][0]
            .as_object()
            .is_some_and(|o| o.is_empty())
    );
    assert!(parse("  \t\n", ModelType::Person).is_empty());
    assert!(
        probes["parse_whitespace"]
            .as_array()
            .is_some_and(Vec::is_empty)
    );

    // type=None is the generic model.
    assert_eq!(probes["type_none_equals_generic"], Value::Bool(true));
    assert_eq!(ModelType::default(), ModelType::Generic);
    for n in ["John Smith", "Acme Inc.", "Smith, John and Jane"] {
        assert_eq!(parse(n, ModelType::default()), parse(n, ModelType::Generic));
    }

    // tokenize accepts bytes in Python; a Rust &str is already decoded.
    let want = strings(
        probes["tokenize_bytes"]
            .as_array()
            .ok_or("tokenize_bytes")?,
    )?;
    assert_eq!(tokenize("John Smith"), want);

    // Invalid `type` strings raise KeyError in Python; the enum makes them unrepresentable.
    assert_eq!(probes["invalid_type"].as_object().map(|o| o.len()), Some(5));
    Ok(())
}
