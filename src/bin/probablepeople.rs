//! Command-line interface of the `probablepeople` crate (feature `cli`).

use std::ffi::OsString;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use probablepeople::{Label, ModelType, Parser, RepeatedLabelError, Tagged, parse, tag};

const NAME: &str = "probablepeople";

const USAGE: &str = "\
probablepeople: tag the parts of a name (a Rust port of probablepeople 0.5.6)

USAGE:
    probablepeople parse [OPTIONS] [TEXT]    label every token
    probablepeople tag   [OPTIONS] [TEXT]    group tokens into components
    probablepeople train [OPTIONS] -o MODEL XML...
    probablepeople --help | --version

Every input gives one JSON object on stdout. `probablepeople <COMMAND> --help` lists
the options of a command.
";

const PARSE_USAGE: &str = "\
USAGE:
    probablepeople parse [OPTIONS] [TEXT]
    probablepeople tag   [OPTIONS] [TEXT]

OPTIONS:
    --jsonl          read one input per line from stdin and write one JSON object per
                     line; not allowed together with TEXT
    -t, --type T     embedded model: generic (default), person or company
    --model PATH     use a custom model file; not allowed together with --type
    --               end of options, so TEXT may start with \"-\"
    -h, --help       print this help

EXIT STATUS:
    0  success
    1  `tag` of a single TEXT found a repeated label (the JSON still goes to stdout);
       with --jsonl this is reported on its line and the status stays 0
    2  usage error, unreadable model or I/O error
";

const TRAIN_USAGE: &str = "\
USAGE:
    probablepeople train [OPTIONS] -o MODEL XML...

Train a model from parserator XML files. Needs the `train` feature.

OPTIONS:
    -o, --output PATH       where to write the model (required)
    --c1 F                  L1 regularization (default 0.1)
    --c2 F                  L2 regularization (default 0.01)
    --min-freq F            drop features seen less often than this (default 0)
    --max-iterations N      stop after N iterations (default 1000)
    --                      end of options
    -h, --help              print this help

EXIT STATUS:
    0  success
    1  training failed (bad training data or trainer error)
    2  usage error or I/O error
";

/// How a run ends other than in success.
enum Failure {
    /// Bad arguments: message and a hint on standard error, status 2.
    Usage(String),
    /// Unreadable model, I/O error: message on standard error, status 2.
    Fatal(String),
    /// Training failed: message on standard error, status 1.
    #[cfg_attr(not(feature = "train"), allow(dead_code))]
    Training(String),
    /// Standard output was closed: end quietly, status 0.
    PipeClosed,
}

fn output_error(e: io::Error) -> Failure {
    if e.kind() == io::ErrorKind::BrokenPipe {
        Failure::PipeClosed
    } else {
        Failure::Fatal(format!("writing stdout: {e}"))
    }
}

fn emit(out: &mut impl Write, line: &str) -> Result<(), Failure> {
    writeln!(out, "{line}")
        .and_then(|()| out.flush())
        .map_err(output_error)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Command {
    Parse,
    Tag,
    Train,
}

/// The options of one command.
#[derive(Default)]
struct Args {
    help: bool,
    jsonl: bool,
    model_type: Option<ModelType>,
    model: Option<PathBuf>,
    output: Option<PathBuf>,
    c1: Option<f64>,
    c2: Option<f64>,
    min_freq: Option<f64>,
    max_iterations: Option<usize>,
    positional: Vec<OsString>,
}

fn number<T: std::str::FromStr>(name: &str, value: &OsString) -> Result<T, Failure> {
    value.to_str().and_then(|v| v.parse().ok()).ok_or_else(|| {
        Failure::Usage(format!(
            "{name}: {:?} is not a valid number",
            value.to_string_lossy()
        ))
    })
}

fn parse_args(command: Command, mut rest: impl Iterator<Item = OsString>) -> Result<Args, Failure> {
    let usage = Failure::Usage;
    let mut args = Args::default();
    let mut given: Vec<String> = Vec::new();
    while let Some(arg) = rest.next() {
        let text = arg.to_string_lossy().into_owned();
        if text == "--" {
            args.positional.extend(rest.by_ref());
            continue;
        }
        if text == "-h" || text == "--help" {
            args.help = true;
            continue;
        }
        if text.len() < 2 || !text.starts_with('-') {
            args.positional.push(arg);
            continue;
        }
        let (name, inline) = match arg.to_str().and_then(|a| a.split_once('=')) {
            Some((n, v)) if n.starts_with("--") => (n.to_owned(), Some(OsString::from(v))),
            _ => (text, None),
        };
        let name = match name.as_str() {
            "-o" => "--output".to_owned(),
            "-t" => "--type".to_owned(),
            _ => name,
        };
        let known = match name.as_str() {
            "--jsonl" | "--type" | "--model" => command != Command::Train,
            "--output" | "--c1" | "--c2" | "--min-freq" | "--max-iterations" => {
                command == Command::Train
            }
            _ => false,
        };
        if !known {
            return Err(usage(format!("unknown option {name}")));
        }
        let value = if name == "--jsonl" {
            if inline.is_some() {
                return Err(usage(format!("{name} takes no value")));
            }
            OsString::new()
        } else {
            inline
                .or_else(|| rest.next())
                .ok_or_else(|| usage(format!("{name} needs a value")))?
        };
        if given.contains(&name) {
            return Err(usage(format!("{name} is given twice")));
        }
        match name.as_str() {
            "--jsonl" => args.jsonl = true,
            "--type" => {
                args.model_type = Some(match value.to_str() {
                    Some("generic") => ModelType::Generic,
                    Some("person") => ModelType::Person,
                    Some("company") => ModelType::Company,
                    _ => {
                        return Err(usage(format!(
                            "--type: {:?} is not generic, person or company",
                            value.to_string_lossy()
                        )));
                    }
                });
            }
            "--model" => args.model = Some(value.into()),
            "--output" => args.output = Some(value.into()),
            "--c1" => args.c1 = Some(number(&name, &value)?),
            "--c2" => args.c2 = Some(number(&name, &value)?),
            "--min-freq" => args.min_freq = Some(number(&name, &value)?),
            _ => args.max_iterations = Some(number(&name, &value)?),
        }
        given.push(name);
    }
    Ok(args)
}

fn json_str(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| String::from("\"\""))
}

fn tokens_json<'a>(pairs: impl Iterator<Item = (&'a str, &'a str)>) -> String {
    let pairs: Vec<String> = pairs
        .map(|(t, l)| format!("{{\"token\":{},\"label\":{}}}", json_str(t), json_str(l)))
        .collect();
    format!("[{}]", pairs.join(","))
}

fn parse_json(input: &str, parsed: &[(String, Label)]) -> String {
    let tokens = tokens_json(parsed.iter().map(|(t, l)| (t.as_str(), l.as_str())));
    format!("{{\"input\":{},\"tokens\":{tokens}}}", json_str(input))
}

fn tag_json(input: &str, tagged: &Result<Tagged, RepeatedLabelError>) -> String {
    let input = json_str(input);
    match tagged {
        Ok(t) => {
            let fields: Vec<String> = t
                .components
                .iter()
                .map(|(k, v)| format!("{}:{}", json_str(k), json_str(v)))
                .collect();
            format!(
                "{{\"input\":{input},\"name_type\":{},\"components\":{{{}}}}}",
                json_str(t.name_type.as_str()),
                fields.join(",")
            )
        }
        Err(e) => {
            let tokens = tokens_json(
                e.parsed_string
                    .iter()
                    .map(|(t, l)| (t.as_str(), l.as_str())),
            );
            format!(
                "{{\"input\":{input},\"error\":{{\"type\":\"RepeatedLabelError\",\"message\":{},\"repeated_label\":{},\"tokens\":{tokens}}}}}",
                json_str(&e.to_string()),
                json_str(&e.repeated_label)
            )
        }
    }
}

/// The embedded model chosen with `--type`, or the one given with `--model`.
enum Engine {
    Embedded(ModelType),
    Custom(Parser),
}

impl Engine {
    /// The output line for one input, and the `tag` error if there was one.
    fn run(&self, command: Command, input: &str) -> (String, Option<RepeatedLabelError>) {
        if command == Command::Parse {
            let parsed = match self {
                Engine::Embedded(m) => parse(input, *m),
                Engine::Custom(p) => p.parse(input),
            };
            return (parse_json(input, &parsed), None);
        }
        let tagged = match self {
            Engine::Embedded(m) => tag(input, *m),
            Engine::Custom(p) => p.tag(input),
        };
        (tag_json(input, &tagged), tagged.err())
    }
}

fn label_command(command: Command, args: Args) -> Result<ExitCode, Failure> {
    let usage = |m: &str| Failure::Usage(m.to_owned());
    if args.model.is_some() && args.model_type.is_some() {
        return Err(usage("--type cannot be used with --model"));
    }
    let text = match (args.jsonl, args.positional.as_slice()) {
        (true, []) => None,
        (false, [text]) => Some(text.to_string_lossy()),
        (true, _) => return Err(usage("--jsonl does not take TEXT")),
        (false, []) => return Err(usage("give TEXT or --jsonl")),
        (false, _) => {
            return Err(usage("more than one TEXT (quote a name that has spaces)"));
        }
    };
    let engine = match args.model {
        Some(path) => Engine::Custom(
            Parser::from_path(&path)
                .map_err(|e| Failure::Fatal(format!("{}: {e}", path.display())))?,
        ),
        None => Engine::Embedded(args.model_type.unwrap_or_default()),
    };
    let mut out = io::stdout().lock();
    if let Some(text) = text {
        let (line, error) = engine.run(command, &text);
        emit(&mut out, &line)?;
        return Ok(match error {
            Some(e) => {
                complain(&e.to_string());
                ExitCode::from(1)
            }
            None => ExitCode::SUCCESS,
        });
    }
    let mut stdin = io::stdin().lock();
    let mut bytes = Vec::new();
    loop {
        bytes.clear();
        let n = stdin
            .read_until(b'\n', &mut bytes)
            .map_err(|e| Failure::Fatal(format!("reading stdin: {e}")))?;
        if n == 0 {
            return Ok(ExitCode::SUCCESS);
        }
        let line = bytes.strip_suffix(b"\n").unwrap_or(&bytes);
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let (json, _) = engine.run(command, &String::from_utf8_lossy(line));
        emit(&mut out, &json)?;
    }
}

#[cfg(feature = "train")]
fn train_command(args: Args) -> Result<ExitCode, Failure> {
    use probablepeople::train::{Options, TrainError, read_xml, train};

    let usage = |m: &str| Failure::Usage(m.to_owned());
    let output = args
        .output
        .ok_or_else(|| usage("-o/--output is required"))?;
    if args.positional.is_empty() {
        return Err(usage("give at least one XML file"));
    }
    let failure = |e: TrainError| match e {
        TrainError::Io { .. } => Failure::Fatal(e.to_string()),
        TrainError::Options(_) => Failure::Usage(e.to_string()),
        _ => Failure::Training(e.to_string()),
    };
    let defaults = Options::default();
    let options = Options {
        c1: args.c1.unwrap_or(defaults.c1),
        c2: args.c2.unwrap_or(defaults.c2),
        min_freq: args.min_freq.unwrap_or(defaults.min_freq),
        max_iterations: args.max_iterations.or(defaults.max_iterations),
    };
    let mut examples = Vec::new();
    for path in &args.positional {
        examples.extend(read_xml(path).map_err(failure)?);
    }
    let summary = train(&examples, &options, &output).map_err(failure)?;
    let line = format!(
        "{{\"model\":{},\"examples_read\":{},\"duplicates_dropped\":{},\"examples_used\":{}}}",
        json_str(&output.to_string_lossy()),
        summary.examples_read,
        summary.duplicates_dropped,
        summary.examples_used
    );
    emit(&mut io::stdout().lock(), &line)?;
    Ok(ExitCode::SUCCESS)
}

#[cfg(not(feature = "train"))]
fn train_command(_: Args) -> Result<ExitCode, Failure> {
    Err(Failure::Fatal(
        "`train` is not in this build: enable the `train` feature, for example \
         `cargo install probablepeople --features cli,train`"
            .to_owned(),
    ))
}

fn say(text: &str) -> Result<ExitCode, Failure> {
    let mut out = io::stdout().lock();
    out.write_all(text.as_bytes())
        .and_then(|()| out.flush())
        .map_err(output_error)?;
    Ok(ExitCode::SUCCESS)
}

fn run() -> Result<ExitCode, Failure> {
    let mut argv = std::env::args_os().skip(1);
    let Some(first) = argv.next() else {
        return say(USAGE);
    };
    let command = match first.to_str() {
        Some("parse") => Command::Parse,
        Some("tag") => Command::Tag,
        Some("train") => Command::Train,
        Some("-h" | "--help") => return say(USAGE),
        Some("-V" | "--version") => {
            return say(&format!("{NAME} {}\n", env!("CARGO_PKG_VERSION")));
        }
        _ => {
            return Err(Failure::Usage(format!(
                "unknown command {:?}",
                first.to_string_lossy()
            )));
        }
    };
    let parsed = parse_args(command, argv);
    if let Ok(args) = &parsed
        && args.help
    {
        return say(if command == Command::Train {
            TRAIN_USAGE
        } else {
            PARSE_USAGE
        });
    }
    // Without the feature, say so whatever else was passed (help aside).
    if command == Command::Train && cfg!(not(feature = "train")) {
        return train_command(Args::default());
    }
    let args = parsed?;
    if command == Command::Train {
        train_command(args)
    } else {
        label_command(command, args)
    }
}

/// Write a message to standard error, ignoring a failure to do so.
fn complain(message: &str) {
    let _ = writeln!(io::stderr(), "{NAME}: {message}");
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(Failure::PipeClosed) => ExitCode::SUCCESS,
        Err(Failure::Usage(m)) => {
            complain(&format!("{m}\nTry `{NAME} --help`."));
            ExitCode::from(2)
        }
        Err(Failure::Fatal(m)) => {
            complain(&m);
            ExitCode::from(2)
        }
        Err(Failure::Training(m)) => {
            complain(&m);
            ExitCode::from(1)
        }
    }
}
