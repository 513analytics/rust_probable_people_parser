#![cfg(feature = "cli")]
//! Tests of the `probablepeople` binary.

use std::error::Error;
use std::io::{Read, Write};
use std::process::{Command, Stdio};

type TestResult = Result<(), Box<dyn Error>>;

struct Run {
    out: String,
    err: String,
    code: i32,
}

fn command() -> Command {
    Command::new(env!("CARGO_BIN_EXE_probablepeople"))
}

fn run_bytes(args: &[&str], stdin: &[u8]) -> Result<Run, Box<dyn Error>> {
    let mut child = command()
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    // The binary may exit without reading, so a failed write is not an error here.
    if let Some(mut pipe) = child.stdin.take() {
        let _ = pipe.write_all(stdin);
    }
    let out = child.wait_with_output()?;
    Ok(Run {
        out: String::from_utf8(out.stdout)?,
        err: String::from_utf8(out.stderr)?,
        code: out.status.code().ok_or("killed")?,
    })
}

fn run(args: &[&str]) -> Result<Run, Box<dyn Error>> {
    run_bytes(args, b"")
}

/// Exit status 2 with a message on standard error and nothing on standard output.
fn assert_rejected(args: &[&str]) -> TestResult {
    let r = run(args)?;
    assert_eq!((r.code, r.out.as_str()), (2, ""), "{args:?}");
    assert!(!r.err.is_empty(), "{args:?}");
    Ok(())
}

const JOHN_PARSE: &str = "{\"input\":\"John Smith\",\"tokens\":[{\"token\":\"John\",\"label\":\"GivenName\"},{\"token\":\"Smith\",\"label\":\"Surname\"}]}\n";
const JOHN_TAG: &str = "{\"input\":\"John Smith\",\"name_type\":\"Person\",\"components\":{\"GivenName\":\"John\",\"Surname\":\"Smith\"}}\n";
const BAD_NAME: &str = "Van Der Berg, Hans";

#[test]
fn single_input_shapes() -> TestResult {
    let r = run(&["parse", "John Smith"])?;
    assert_eq!((r.out.as_str(), r.code), (JOHN_PARSE, 0));
    let r = run(&["tag", "John Smith"])?;
    assert_eq!((r.out.as_str(), r.code), (JOHN_TAG, 0));
    let r = run(&["parse", ""])?;
    assert_eq!(r.out, "{\"input\":\"\",\"tokens\":[]}\n");
    Ok(())
}

#[test]
fn repeated_label_error() -> TestResult {
    let r = run(&["tag", BAD_NAME])?;
    assert_eq!(r.code, 1);
    let start = format!(
        "{{\"input\":\"{BAD_NAME}\",\"error\":{{\"type\":\"RepeatedLabelError\",\"message\":\""
    );
    assert!(r.out.starts_with(&start), "{}", r.out);
    let message = r.out.find("\"message\"").ok_or("message")?;
    let label = r.out.find("\"repeated_label\"").ok_or("repeated_label")?;
    let tokens = r.out.find("\"tokens\":[{\"token\":").ok_or("tokens")?;
    assert!(message < label && label < tokens, "{}", r.out);
    let v: serde_json::Value = serde_json::from_str(&r.out)?;
    let message = v["error"]["message"].as_str().ok_or("message")?;
    assert_eq!(
        r.err.trim_end(),
        format!("probablepeople: {}", message.trim_end())
    );

    let r = run_bytes(
        &["tag", "--jsonl"],
        format!("{BAD_NAME}\nJohn Smith\n").as_bytes(),
    )?;
    assert_eq!(r.code, 0);
    let lines: Vec<&str> = r.out.lines().collect();
    assert_eq!(lines.len(), 2);
    assert!(lines[0].contains("\"RepeatedLabelError\""));
    assert_eq!(format!("{}\n", lines[1]), JOHN_TAG);
    Ok(())
}

#[test]
fn model_types_and_option_forms() -> TestResult {
    let expected = run(&["tag", "--type", "company", "Acme Inc."])?.out;
    assert!(
        expected.contains("\"CorporationLegalType\":\"Inc.\""),
        "{expected}"
    );
    for args in [
        &["tag", "Acme Inc.", "--type", "company"][..],
        &["tag", "--type=company", "Acme Inc."],
        &["tag", "-t", "company", "--", "Acme Inc."],
    ] {
        assert_eq!(run(args)?.out, expected, "{args:?}");
    }
    let r = run(&["parse", "--", "--jsonl"])?;
    assert_eq!(r.code, 0);
    assert!(r.out.starts_with("{\"input\":\"--jsonl\""), "{}", r.out);
    Ok(())
}

#[test]
fn jsonl_input_handling() -> TestResult {
    let r = run_bytes(
        &["parse", "--jsonl"],
        b"John Smith\r\n\nJos\xff\r\r\nJohn Smith",
    )?;
    assert_eq!(r.code, 0);
    let lines: Vec<&str> = r.out.lines().collect();
    assert_eq!(lines.len(), 4, "{}", r.out);
    assert_eq!(format!("{}\n", lines[0]), JOHN_PARSE);
    assert_eq!(lines[1], "{\"input\":\"\",\"tokens\":[]}");
    let v: serde_json::Value = serde_json::from_str(lines[2])?;
    // Lossy decoding, and only one trailing carriage return is stripped.
    assert_eq!(v["input"], "Jos\u{fffd}\r");
    assert_eq!(format!("{}\n", lines[3]), JOHN_PARSE);
    let r = run_bytes(&["tag", "--jsonl"], b"")?;
    assert_eq!((r.out.as_str(), r.code), ("", 0));
    Ok(())
}

#[test]
fn closed_output_pipe_is_quiet() -> TestResult {
    let mut child = command()
        .args(["parse", "--jsonl"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    drop(child.stdout.take());
    if let Some(mut pipe) = child.stdin.take() {
        let _ = pipe.write_all("John Smith\n".repeat(1000).as_bytes());
    }
    let status = child.wait()?;
    let mut err = String::new();
    child
        .stderr
        .take()
        .ok_or("stderr")?
        .read_to_string(&mut err)?;
    assert_eq!((status.code(), err.as_str()), (Some(0), ""));
    Ok(())
}

#[test]
fn help_and_version() -> TestResult {
    let top = run(&[])?;
    assert_eq!((top.code, top.err.as_str()), (0, ""));
    assert!(top.out.contains("probablepeople --help"), "{}", top.out);
    for args in [&["--help"][..], &["-h"]] {
        assert_eq!(run(args)?.out, top.out, "{args:?}");
    }
    for (args, own, other) in [
        (&["parse", "--help"][..], "--jsonl", "--max-iterations"),
        (&["tag", "x", "-h"], "--type", "--max-iterations"),
        (&["train", "--help"], "--max-iterations", "--jsonl"),
    ] {
        let r = run(args)?;
        assert_eq!((r.code, r.err.as_str()), (0, ""), "{args:?}");
        assert!(r.out.starts_with("USAGE:"), "{args:?}");
        assert!(
            r.out.contains(own) && !r.out.contains(other),
            "{args:?} {}",
            r.out
        );
        assert!(r.out.contains("EXIT STATUS:"), "{args:?}");
    }
    for flag in ["--version", "-V"] {
        let r = run(&[flag])?;
        assert_eq!(
            r.out,
            format!("probablepeople {}\n", env!("CARGO_PKG_VERSION"))
        );
        assert_eq!(r.code, 0);
    }
    Ok(())
}

#[test]
fn usage_errors() -> TestResult {
    for args in [
        &["bogus"][..],
        &["parse"],
        &["parse", "a", "b"],
        &["parse", "--jsonl", "x"],
        &["parse", "--jsonl=yes"],
        &["parse", "--jsonl", "--jsonl"],
        &["parse", "x", "--type", "nope"],
        &["parse", "x", "--type"],
        &["parse", "x", "-t", "person", "--type=person"],
        &["parse", "x", "--model", "a", "--model", "b"],
        &["parse", "x", "--nope"],
        &["parse", "-x"],
        &["tag", "x", "--c1", "1"],
        &["tag", "x", "--type", "person", "--model", "m"],
    ] {
        assert_rejected(args)?;
    }
    let r = run(&["parse", "x", "--nope"])?;
    assert_eq!(
        r.err,
        "probablepeople: unknown option --nope\nTry `probablepeople --help`.\n"
    );
    Ok(())
}

#[test]
fn unreadable_or_bad_model() -> TestResult {
    assert_rejected(&["tag", "x", "--model", "no/such/model"])?;
    assert_rejected(&["parse", "--jsonl", "--model=Cargo.toml"])
}

#[test]
fn custom_model() -> TestResult {
    let model = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/models/person_learned_settings.crfsuite"
    );
    let r = run(&["parse", "John Smith", "--model", model])?;
    assert_eq!((r.out.as_str(), r.code), (JOHN_PARSE, 0));
    let r = run_bytes(&["tag", "--jsonl", "--model", model], b"John Smith\n")?;
    assert_eq!((r.out.as_str(), r.code), (JOHN_TAG, 0));
    Ok(())
}

#[cfg(not(feature = "train"))]
#[test]
fn train_needs_the_feature() -> TestResult {
    let r = run(&["train", "-o", "m", "x.xml"])?;
    assert_eq!((r.code, r.out.as_str()), (2, ""));
    assert!(r.err.contains("`train` feature"), "{}", r.err);
    assert_rejected(&["train", "--bogus"])
}

#[cfg(feature = "train")]
mod train {
    use super::*;

    const XML: &str = "<NameCollection>\
        <Name><GivenName>John</GivenName> <Surname>Smith</Surname></Name>\
        <Name><GivenName>Jane</GivenName> <Surname>Doe</Surname></Name>\
        <Name><GivenName>John</GivenName> <Surname>Smith</Surname></Name>\
        </NameCollection>";

    #[test]
    fn train_then_tag() -> TestResult {
        let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("cli_train");
        std::fs::create_dir_all(&dir)?;
        let xml = dir.join("data.xml");
        std::fs::write(&xml, XML)?;
        let (xml, model) = (xml.display().to_string(), dir.join("m.crfsuite"));
        let model_arg = model.display().to_string();
        let r = run(&[
            "train",
            &xml,
            "--output",
            &model_arg,
            "--c1=0.1",
            "--c2",
            "0.01",
            "--min-freq",
            "0",
            "--max-iterations=50",
        ])?;
        assert_eq!(r.code, 0, "{}", r.err);
        assert_eq!(
            r.out,
            format!(
                "{{\"model\":{},\"examples_read\":3,\"duplicates_dropped\":1,\"examples_used\":2}}\n",
                serde_json::to_string(&model_arg)?
            )
        );
        let r = run(&["tag", "John Smith", "--model", &model_arg])?;
        assert_eq!((r.out.as_str(), r.code), (JOHN_TAG, 0));

        // A failed run leaves the model as it was.
        let before = std::fs::read(&model)?;
        let bad = dir.join("bad.xml");
        std::fs::write(&bad, "<NameCollection><Name>")?;
        let bad = bad.display().to_string();
        let r = run(&["train", "-o", &model_arg, &bad])?;
        assert_eq!((r.code, r.out.as_str()), (1, ""));
        assert!(r.err.contains("bad.xml"), "{}", r.err);
        assert_eq!(std::fs::read(&model)?, before);

        assert_rejected(&["train", "-o", &model_arg, "no/such.xml"])?;
        assert_rejected(&["train", "-o", "no/such/dir/m", &xml])?;
        assert_rejected(&["train", "-o", &model_arg])?;
        assert_rejected(&["train", "-o", &model_arg, "--output", &model_arg, &xml])?;
        assert_rejected(&["train", &xml])?;
        assert_rejected(&["train", "-o", &model_arg, &xml, "--c1", "-1"])?;
        assert_rejected(&["train", "-o", &model_arg, &xml, "--c2", "x"])?;
        assert_rejected(&["train", "-o", &model_arg, &xml, "--max-iterations", "0"])?;
        assert_rejected(&["train", "-o", &model_arg, &xml, "--jsonl"])?;
        assert_eq!(std::fs::read(&model)?, before);
        Ok(())
    }
}
