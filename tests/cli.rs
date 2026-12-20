#![cfg(feature = "cli")]
//! Smoke test of the `probablepeople` binary.

use std::io::Write;
use std::process::{Command, Stdio};

fn run(args: &[&str], stdin: &str) -> (String, i32) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_probablepeople"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(stdin.as_bytes())
        .expect("write");
    let out = child.wait_with_output().expect("wait");
    (
        String::from_utf8(out.stdout).expect("utf8"),
        out.status.code().unwrap_or(-1),
    )
}

#[test]
fn parse_and_tag() {
    let (out, code) = run(&["parse", "John Smith"], "");
    assert_eq!(
        (out.as_str(), code),
        ("John\tGivenName\nSmith\tSurname\n", 0)
    );
    let (out, code) = run(&["tag", "Acme Inc.", "--type", "company"], "");
    assert_eq!(code, 0);
    assert!(out.contains("\"CorporationLegalType\":\"Inc.\""), "{out}");
}

#[test]
fn jsonl_and_errors() {
    let (out, code) = run(&["tag", "--jsonl"], "John Smith\nVan Der Berg, Hans\n");
    assert_eq!(code, 0);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 2);
    assert!(lines[0].contains("\"name_type\":\"Person\""));
    assert!(lines[1].contains("\"RepeatedLabelError\""));
    assert_eq!(run(&["tag", "Van Der Berg, Hans"], "").1, 1);
    assert_eq!(run(&["bogus"], "").1, 2);
    assert_eq!(run(&["parse", "x", "--type", "nope"], "").1, 2);
}
