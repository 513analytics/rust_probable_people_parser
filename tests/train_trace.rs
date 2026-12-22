//! Not a test of behaviour: trains a model and prints the optimizer's progress, for `parity/train_report.py`.
//!
//! ```sh
//! TRACE_XML=a.xml,b.xml TRACE_OUT=model cargo test --release --all-features --test train_trace -- --ignored --nocapture
//! ```
//!
//! `TRACE_MAX` sets the iteration limit.

#![cfg(feature = "train")]

use std::error::Error;

use probablepeople::train::{Options, read_xml};

#[test]
#[ignore = "needs TRACE_XML and TRACE_OUT; used by parity/train_report.py"]
fn trace() -> Result<(), Box<dyn Error>> {
    let mut examples = Vec::new();
    for path in std::env::var("TRACE_XML")?.split(',') {
        examples.extend(read_xml(path)?);
    }
    let out = std::env::var("TRACE_OUT")?;
    let options = Options {
        max_iterations: std::env::var("TRACE_MAX").ok().and_then(|v| v.parse().ok()),
        ..Options::default()
    };
    let summary = probablepeople::__internal::train_verbose(&examples, &options, out.as_ref())?;
    println!("{summary:?}");
    Ok(())
}
