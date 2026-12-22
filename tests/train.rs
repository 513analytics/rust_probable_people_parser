//! The `train` module on a small subset of the upstream training data.

#![cfg(feature = "train")]

use std::error::Error;
use std::path::PathBuf;

use probablepeople::train::{Options, TrainError, parse_xml, read_xml, train};
use probablepeople::{Label, Parser};

type TestResult = Result<(), Box<dyn Error>>;

fn dir(name: &str) -> Result<PathBuf, Box<dyn Error>> {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// The first `rows` names of an upstream file.
fn subset(file: &str, rows: usize) -> Result<String, Box<dyn Error>> {
    let path = format!(
        "{}/training/name_data/labeled/{file}",
        env!("CARGO_MANIFEST_DIR")
    );
    let xml = std::fs::read_to_string(path)?;
    let body: Vec<&str> = xml.split_inclusive("</Name>").take(rows).collect();
    Ok(format!("{}\n</NameCollection>", body.concat()))
}

#[test]
fn upstream_files_are_read() -> TestResult {
    for (file, rows) in [("person_labeled.xml", 2898), ("company_labeled.xml", 1383)] {
        let path = format!(
            "{}/training/name_data/labeled/{file}",
            env!("CARGO_MANIFEST_DIR")
        );
        assert_eq!(read_xml(path)?.len(), rows);
    }
    Ok(())
}

#[test]
fn examples_give_their_text_tokens_and_labels() -> TestResult {
    let xml = "<C><Name> <GivenName>Jane</GivenName>, <Surname>Doe</Surname></Name></C>";
    let examples = parse_xml(xml)?;
    assert_eq!(examples[0].text(), "Jane, Doe");
    assert_eq!(examples[0].tokens(), ["Jane", "Doe"]);
    assert_eq!(examples[0].labels(), [Label::GivenName, Label::Surname]);
    Ok(())
}

#[test]
fn trains_deterministically_and_loads() -> TestResult {
    let dir = dir("train_lib")?;
    let mut examples = parse_xml(&subset("person_labeled.xml", 40)?)?;
    examples.extend(parse_xml(&subset("company_labeled.xml", 20)?)?);
    let copy = examples[0].clone();
    examples.push(copy);
    let options = Options {
        max_iterations: Some(30),
        ..Options::default()
    };
    let (a, b) = (dir.join("a.crfsuite"), dir.join("b.crfsuite"));
    let summary = train(&examples, &options, &a)?;
    assert_eq!(summary.examples_read, 61);
    assert_eq!(summary.duplicates_dropped + summary.examples_used, 61);
    assert!(summary.duplicates_dropped >= 1);
    assert_eq!(train(&examples, &options, &b)?, summary);
    assert_eq!(std::fs::read(&a)?, std::fs::read(&b)?);

    let parser = Parser::from_path(&a)?;
    assert_eq!(parser.parse("Jane Smith").len(), 2);
    let leftovers = std::fs::read_dir(&dir)?.count();
    assert_eq!(leftovers, 2, "no temporary files remain");
    Ok(())
}

#[test]
fn errors_leave_the_output_alone() -> TestResult {
    let dir = dir("train_errors")?;
    let out = dir.join("keep.crfsuite");
    std::fs::write(&out, "old")?;
    let examples = parse_xml(&subset("person_labeled.xml", 5)?)?;
    assert!(matches!(
        train(&[], &Options::default(), &out),
        Err(TrainError::Data(_))
    ));
    for options in [
        Options {
            c1: -1.0,
            ..Options::default()
        },
        Options {
            c2: f64::NAN,
            ..Options::default()
        },
        Options {
            min_freq: f64::INFINITY,
            ..Options::default()
        },
        Options {
            max_iterations: Some(0),
            ..Options::default()
        },
    ] {
        assert!(matches!(
            train(&examples, &options, &out),
            Err(TrainError::Options(_))
        ));
    }
    assert!(matches!(
        train(&examples, &Options::default(), dir.join("no/such/model")),
        Err(TrainError::Io { .. })
    ));
    assert!(matches!(
        train(&examples, &Options::default(), &dir),
        Err(TrainError::Io { .. })
    ));
    assert_eq!(std::fs::read_to_string(&out)?, "old");
    Ok(())
}

#[test]
fn bad_xml_names_the_row() -> TestResult {
    let row = "<Name><GivenName>A</GivenName></Name>";
    for (xml, expected) in [
        (format!("<C>{row}"), "malformed XML"),
        (format!("<C>{row}<Name></Name></C>"), "row 2"),
        (
            format!("<C>{row}<Name><GivenName/></Name></C>"),
            "empty token",
        ),
        (
            format!("<C>{row}<Name><Bogus>x</Bogus></Name></C>"),
            "Bogus",
        ),
        (
            "<C>\n<Name><Surname><b>x</b></Surname></Name></C>".to_owned(),
            "row 1 (line 2)",
        ),
    ] {
        let message = parse_xml(&xml)
            .err()
            .ok_or("expected an error")?
            .to_string();
        assert!(message.contains(expected), "{message}");
    }
    let path = dir("train_xml")?.join("broken.xml");
    std::fs::write(&path, "<C>")?;
    let message = read_xml(&path).err().ok_or("error")?.to_string();
    assert!(message.contains("broken.xml"), "{message}");
    Ok(())
}
