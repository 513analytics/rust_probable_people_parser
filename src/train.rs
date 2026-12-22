//! Train a model from labeled names (feature `train`).
//!
//! The XML format is parserator's: one element per name, one child element per token, the child's tag
//! being its label:
//!
//! ```xml
//! <NameCollection>
//!   <Name><GivenName>Jane</GivenName> <Surname>Smith</Surname></Name>
//! </NameCollection>
//! ```
//!
//! Features come from the same code that tagging uses. Exact duplicate rows are dropped, keeping the
//! first, so the same examples in the same order always give the same model file.
//!
//! Training runs `crfs`, which is not CRFsuite: with the same data and options the models are close but
//! not the same, and it is much slower. `crfs` 0.4.1 has no `period` / `delta` stopping test, and its
//! gradient test alone does not stop in practical time, so training without
//! [`Options::max_iterations`] stops after [`DEFAULT_MAX_ITERATIONS`]. See `parity/TRAINING.md` in the
//! repository for measurements.
//!
//! ```no_run
//! use probablepeople::{Parser, train};
//!
//! let examples = train::read_xml("person_labeled.xml")?;
//! let summary = train::train(&examples, &train::Options::default(), "person.crfsuite")?;
//! println!("{} examples used", summary.examples_used);
//! let parser = Parser::from_path("person.crfsuite")?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};

use crfs::Attribute;
use crfs::train::Trainer;

use crate::features::features_crf;
use crate::{Label, Parser};

/// The iteration limit used when [`Options::max_iterations`] is `None`.
///
/// CRFsuite, which stops on the objective's rate of change, takes 839 to 1,091 iterations on the three
/// upstream training sets.
pub const DEFAULT_MAX_ITERATIONS: usize = 1000;

/// One labeled string: its tokens and their labels.
///
/// The tokens are the text of the XML elements, as parserator takes them; they are not run through the
/// tokenizer again.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Example {
    /// Part of what makes two rows duplicates.
    text: String,
    tokens: Vec<String>,
    labels: Vec<Label>,
}

impl Example {
    /// The string as written in the XML, with the text between the tokens.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The tokens.
    #[must_use]
    pub fn tokens(&self) -> &[String] {
        &self.tokens
    }

    /// The label of each token.
    #[must_use]
    pub fn labels(&self) -> &[Label] {
        &self.labels
    }
}

/// Training options. The default is parserator's: `c1 = 0.1`, `c2 = 0.01`, `min_freq = 0.0` and no
/// iteration limit of its own (see [`DEFAULT_MAX_ITERATIONS`]).
///
/// ```
/// let options = probablepeople::train::Options::default();
/// assert_eq!((options.c1, options.c2, options.min_freq), (0.1, 0.01, 0.0));
/// assert_eq!(options.max_iterations, None);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// L1 regularization coefficient.
    pub c1: f64,
    /// L2 regularization coefficient.
    pub c2: f64,
    /// Features seen less often than this are left out.
    pub min_freq: f64,
    /// The most optimizer iterations to run; `None` means [`DEFAULT_MAX_ITERATIONS`]. Training stops
    /// sooner if the gradient gets small enough.
    pub max_iterations: Option<usize>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            c1: 0.1,
            c2: 0.01,
            min_freq: 0.0,
            max_iterations: None,
        }
    }
}

/// What [`train`] used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Summary {
    /// Examples passed in.
    pub examples_read: usize,
    /// Exact duplicates that were left out.
    pub duplicates_dropped: usize,
    /// Examples trained on.
    pub examples_used: usize,
}

/// Why reading training data or training failed.
#[derive(Debug)]
#[non_exhaustive]
pub enum TrainError {
    /// A file could not be read or written.
    Io {
        /// The file.
        path: PathBuf,
        /// The error of the operating system.
        source: std::io::Error,
    },
    /// The training data is not usable; the text says which file or row is at fault.
    Data(String),
    /// A value in [`Options`] is not allowed.
    Options(String),
    /// The trainer failed or gave a model that cannot be loaded.
    Trainer(String),
}

impl std::fmt::Display for TrainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TrainError::Io { path, source } => write!(f, "{}: {source}", path.display()),
            TrainError::Data(why) => write!(f, "bad training data: {why}"),
            TrainError::Options(why) => write!(f, "bad training options: {why}"),
            TrainError::Trainer(why) => write!(f, "training failed: {why}"),
        }
    }
}

impl std::error::Error for TrainError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            TrainError::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Read the examples of a labeled XML file (UTF-8).
///
/// # Errors
///
/// [`TrainError::Io`] if the file cannot be read, [`TrainError::Data`] as for [`parse_xml`], naming
/// the file.
///
/// ```
/// assert!(probablepeople::train::read_xml("no/such/file.xml").is_err());
/// ```
pub fn read_xml(path: impl AsRef<Path>) -> Result<Vec<Example>, TrainError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|source| TrainError::Io {
        path: path.to_owned(),
        source,
    })?;
    let at = |why: &str| TrainError::Data(format!("{}: {why}", path.display()));
    let xml = String::from_utf8(bytes).map_err(|_| at("not UTF-8"))?;
    parse_examples(&xml).map_err(|why| at(&why))
}

/// Read the examples of labeled XML text.
///
/// # Errors
///
/// [`TrainError::Data`] for malformed XML, a row without tokens, an empty token or an unknown label.
/// The message gives the row number (from 1) and line.
///
/// ```
/// use probablepeople::train::parse_xml;
///
/// let xml = "<NameCollection><Name><GivenName>Jane</GivenName></Name></NameCollection>";
/// assert_eq!(parse_xml(xml)?.len(), 1);
/// assert!(parse_xml("<NameCollection><Name><Nope>x</Nope></Name></NameCollection>").is_err());
/// # Ok::<(), probablepeople::train::TrainError>(())
/// ```
pub fn parse_xml(xml: &str) -> Result<Vec<Example>, TrainError> {
    parse_examples(xml).map_err(TrainError::Data)
}

fn parse_examples(xml: &str) -> Result<Vec<Example>, String> {
    let doc = roxmltree::Document::parse(xml).map_err(|e| format!("malformed XML: {e}"))?;
    let mut out = Vec::new();
    let rows = doc.root_element().children().filter(|n| n.is_element());
    for (i, row) in rows.enumerate() {
        let at = || {
            let line = doc.text_pos_at(row.range().start).row;
            format!("row {} (line {line})", i + 1)
        };
        let mut text = String::new();
        let mut tokens = Vec::new();
        let mut labels = Vec::new();
        // As parserator does, ignore the row's own leading text and keep what follows each token.
        for child in row.children() {
            if child.is_element() {
                if child.children().any(|c| c.is_element()) {
                    return Err(format!("{}: nested elements in a token", at()));
                }
                let token: String = child.children().filter_map(text_of).collect();
                if token.is_empty() {
                    return Err(format!("{}: empty token", at()));
                }
                let name = child.tag_name().name();
                let label = Label::from_str(name)
                    .map_err(|_| format!("{}: unknown label {name:?}", at()))?;
                text.push_str(&token);
                tokens.push(token);
                labels.push(label);
            } else if let Some(between) = text_of(child)
                && !tokens.is_empty()
            {
                text.push_str(between);
            }
        }
        if tokens.is_empty() {
            return Err(format!("{}: no tokens", at()));
        }
        out.push(Example {
            text,
            tokens,
            labels,
        });
    }
    Ok(out)
}

fn text_of<'a>(node: roxmltree::Node<'a, '_>) -> Option<&'a str> {
    node.is_text().then(|| node.text()).flatten()
}

fn validate(options: &Options) -> Result<(), TrainError> {
    for (name, value) in [
        ("c1", options.c1),
        ("c2", options.c2),
        ("min_freq", options.min_freq),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(TrainError::Options(format!(
                "{name} must be a finite number, 0 or more, not {value}"
            )));
        }
    }
    if options.max_iterations == Some(0) {
        return Err(TrainError::Options(
            "max_iterations must be at least 1".to_owned(),
        ));
    }
    Ok(())
}

/// Removes the temporary model unless it was renamed into place.
struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Train a model and write it to `out`.
///
/// Exact duplicate examples are dropped, keeping first-seen order. The model is written next to `out`
/// and renamed into place only after it has been trained and checked, so a failure leaves an existing
/// `out` untouched.
///
/// # Errors
///
/// [`TrainError::Options`] for a negative or non-finite value, [`TrainError::Data`] for an empty set,
/// [`TrainError::Io`] if `out` cannot be written, and [`TrainError::Trainer`] if training fails.
///
/// ```
/// use probablepeople::train::{Options, TrainError, train};
///
/// let result = train(&[], &Options::default(), "model.crfsuite");
/// assert!(matches!(result, Err(TrainError::Data(_))));
/// ```
pub fn train(
    examples: &[Example],
    options: &Options,
    out: impl AsRef<Path>,
) -> Result<Summary, TrainError> {
    run(examples, options, out.as_ref(), false)
}

pub(crate) fn run(
    examples: &[Example],
    options: &Options,
    out: &Path,
    verbose: bool,
) -> Result<Summary, TrainError> {
    validate(options)?;
    if examples.is_empty() {
        return Err(TrainError::Data("there are no examples".to_owned()));
    }
    let io = |source: std::io::Error| TrainError::Io {
        path: out.to_owned(),
        source,
    };
    let file_name = out
        .file_name()
        .ok_or_else(|| io(std::io::Error::other("not a file path")))?;
    if out.is_dir() {
        return Err(io(std::io::Error::other("is a directory")));
    }
    // Make the temporary file now, so an unwritable place fails before the long part.
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let mut name = std::ffi::OsString::from(".");
    name.push(file_name);
    name.push(format!(
        ".{}-{}.tmp",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let tmp = TempFile(out.with_file_name(name));
    std::fs::File::create(&tmp.0).map_err(io)?;

    let failed = |e: std::io::Error| TrainError::Trainer(e.to_string());
    let mut trainer = Trainer::lbfgs();
    trainer.verbose(verbose);
    trainer
        .set_feature_minfreq(options.min_freq)
        .map_err(failed)?;
    let params = trainer.params_mut();
    params.set_c1(options.c1).map_err(failed)?;
    params.set_c2(options.c2).map_err(failed)?;
    let limit = options.max_iterations.unwrap_or(DEFAULT_MAX_ITERATIONS);
    // The optimizer counts a first pass that does not move, so ask for one more.
    params
        .set_max_iterations(limit.saturating_add(1))
        .map_err(failed)?;

    let mut seen = HashSet::with_capacity(examples.len());
    for example in examples {
        if !seen.insert(example) {
            continue;
        }
        let items: Vec<Vec<Attribute>> = features_crf(&example.tokens)
            .into_iter()
            .map(|attrs| {
                attrs
                    .into_iter()
                    .map(|(name, weight)| Attribute::new(name, weight))
                    .collect()
            })
            .collect();
        let labels: Vec<&str> = example.labels.iter().map(|l| l.as_str()).collect();
        trainer.append(&items, &labels).map_err(failed)?;
    }

    trainer.train(&tmp.0).map_err(failed)?;
    Parser::from_path(&tmp.0)
        .map_err(|e| TrainError::Trainer(format!("the trained model is unusable: {e}")))?;
    std::fs::rename(&tmp.0, out).map_err(io)?;

    Ok(Summary {
        examples_read: examples.len(),
        duplicates_dropped: examples.len() - seen.len(),
        examples_used: seen.len(),
    })
}
