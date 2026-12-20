//! `probablepeople`: command-line front end of the probablepeople crate.
//!
//! ```text
//! probablepeople parse "Mr. John Smith" [--type generic|person|company]
//! probablepeople tag   "Acme Widgets LLC" [--type ...]
//! probablepeople parse|tag --jsonl [--type ...]    # one name per line on stdin, one JSON object per line out
//! ```

use std::io::{self, BufRead, Write};
use std::process::ExitCode;

use probablepeople::{ModelType, RepeatedLabelError, Tagged, parse, tag};

const USAGE: &str = "\
usage: probablepeople <parse|tag> [--type generic|person|company] [--jsonl] [NAME]

  parse   label each token (tab-separated lines; a JSON object with --jsonl)
  tag     group tokens by label (a JSON object)
  --jsonl read one name per line from standard input and write one JSON object per line
";

fn json_str(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| String::from("\"\""))
}

fn parse_json(input: &str, model: ModelType) -> String {
    let pairs: Vec<String> = parse(input, model)
        .iter()
        .map(|(t, l)| {
            format!(
                "{{\"token\":{},\"label\":{}}}",
                json_str(t),
                json_str(l.as_str())
            )
        })
        .collect();
    format!(
        "{{\"input\":{},\"tokens\":[{}]}}",
        json_str(input),
        pairs.join(",")
    )
}

fn components_json(t: &Tagged) -> String {
    let fields: Vec<String> = t
        .components
        .iter()
        .map(|(k, v)| format!("{}:{}", json_str(k), json_str(v)))
        .collect();
    format!(
        "{{\"components\":{{{}}},\"name_type\":{}}}",
        fields.join(","),
        json_str(t.name_type.as_str())
    )
}

fn error_json(e: &RepeatedLabelError) -> String {
    let parsed: Vec<String> = e
        .parsed_string
        .iter()
        .map(|(t, l)| format!("[{},{}]", json_str(t), json_str(l)))
        .collect();
    format!(
        "{{\"error\":{{\"type\":\"RepeatedLabelError\",\"original_string\":{},\"parsed_string\":[{}],\"repeated_label\":{}}}}}",
        json_str(&e.original_string),
        parsed.join(","),
        json_str(&e.repeated_label)
    )
}

fn tag_json(input: &str, model: ModelType) -> String {
    let body = match tag(input, model) {
        Ok(t) => components_json(&t),
        Err(e) => error_json(&e),
    };
    // Splice the input in front of the body's opening brace.
    format!(
        "{{\"input\":{},{}",
        json_str(input),
        body.get(1..).unwrap_or("}")
    )
}

struct Args {
    command: String,
    model: ModelType,
    jsonl: bool,
    name: Option<String>,
}

fn parse_args() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let command = it.next().ok_or("missing command")?;
    let (mut model, mut jsonl, mut name) = (ModelType::Generic, false, None);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--jsonl" => jsonl = true,
            "--type" | "-t" => {
                model = match it.next().as_deref() {
                    Some("generic") => ModelType::Generic,
                    Some("person") => ModelType::Person,
                    Some("company") => ModelType::Company,
                    other => return Err(format!("bad --type value: {other:?}")),
                }
            }
            "-h" | "--help" => return Err(String::new()),
            _ if name.is_none() && (!a.starts_with("--") || a == "--") => name = Some(a),
            _ => return Err(format!("unexpected argument: {a}")),
        }
    }
    Ok(Args {
        command,
        model,
        jsonl,
        name,
    })
}

fn run(args: &Args) -> Result<ExitCode, String> {
    if args.command != "parse" && args.command != "tag" {
        return Err(format!("unknown command: {}", args.command));
    }
    let out = io::stdout();
    let mut out = out.lock();
    let io_err = |e: io::Error| e.to_string();
    if args.jsonl {
        if args.name.is_some() {
            return Err("--jsonl reads names from standard input".into());
        }
        for line in io::stdin().lock().lines() {
            let line = line.map_err(io_err)?;
            let s = if args.command == "parse" {
                parse_json(&line, args.model)
            } else {
                tag_json(&line, args.model)
            };
            writeln!(out, "{s}").map_err(io_err)?;
        }
        return Ok(ExitCode::SUCCESS);
    }
    let name = args.name.as_deref().ok_or("missing NAME")?;
    if args.command == "parse" {
        for (token, label) in parse(name, args.model) {
            writeln!(out, "{token}\t{label}").map_err(io_err)?;
        }
        return Ok(ExitCode::SUCCESS);
    }
    match tag(name, args.model) {
        Ok(t) => {
            writeln!(out, "{}", components_json(&t)).map_err(io_err)?;
            Ok(ExitCode::SUCCESS)
        }
        Err(e) => {
            writeln!(out, "{}", error_json(&e)).map_err(io_err)?;
            eprintln!("{e}");
            Ok(ExitCode::from(1))
        }
    }
}

fn main() -> ExitCode {
    match parse_args().and_then(|a| run(&a)) {
        Ok(code) => code,
        Err(msg) => {
            if !msg.is_empty() {
                eprintln!("error: {msg}");
            }
            eprint!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
