//! A pure-Rust port of [probablepeople](https://github.com/datamade/probablepeople) by
//! [DataMade](https://datamade.us).
//!
//! probablepeople tags the parts of a person or company name (given name, surname, corporation name,
//! legal type, ...) with a conditional random field. This crate follows probablepeople **0.5.6** and
//! gives the same tokens, labels and `tag()` results, including its errors; see `PARITY.md` in the
//! repository. It is not affiliated with or endorsed by DataMade.
//!
//! Three models are embedded, selected with [`ModelType`]: `Generic` (people and companies),
//! `Person` and `Company`. They load lazily on first use and are shared by all threads. A [`Parser`]
//! loads a model of your own, and the `train` module (feature `train`) makes one.
//!
//! ```
//! use probablepeople::{parse, tag, tokenize, Label, ModelType, NameType};
//!
//! assert_eq!(tokenize("Mr. John Smith"), ["Mr.", "John", "Smith"]);
//!
//! let parsed = parse("John Smith", ModelType::Generic);
//! assert_eq!(parsed[0], ("John".to_string(), Label::GivenName));
//!
//! let tagged = tag("Acme Widgets LLC", ModelType::Generic).unwrap();
//! assert_eq!(tagged.name_type, NameType::Corporation);
//! assert_eq!(tagged.get("CorporationLegalType"), Some("LLC"));
//! ```
//!
//! # Features
//!
//! * `serde`: `Serialize` / `Deserialize` for the outputs ([`Tagged`], [`NameType`], [`Label`],
//!   [`RepeatedLabelError`]).
//! * `cli`: builds the `probablepeople` command-line tool (implies `serde`).
//! * `train`: the `train` module, and with `cli` the `probablepeople train` command.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

mod check;
mod data;
mod error;
mod features;
mod label;
mod metaphone;
mod models;
mod parser;
mod tokenize;
#[cfg(feature = "train")]
pub mod train;

pub use error::RepeatedLabelError;
pub use label::{Label, ParseLabelError};
pub use parser::{ModelError, Parser};

/// Which embedded model to use. Python's `type=None` / `'generic'`, `'person'` and `'company'`.
///
/// Python raises `KeyError` for any other `type` string; an enum makes that impossible here.
///
/// ```
/// use probablepeople::{parse, ModelType};
///
/// let person = parse("John Smith", ModelType::Person);
/// assert_eq!(person.len(), 2);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ModelType {
    /// The `generic` model, trained on person and company names together (the default).
    #[default]
    Generic,
    /// The `person` model.
    Person,
    /// The `company` model.
    Company,
}

/// What kind of name [`tag`] decided it was.
///
/// `Corporation` if a `CorporationName` or `ShortForm` was found, else `Household` if an `And` label
/// was seen, else `Person`.
///
/// ```
/// use probablepeople::NameType;
///
/// assert_eq!(NameType::Household.as_str(), "Household");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NameType {
    /// A single person (also what an empty name gives).
    Person,
    /// A corporation or other organization.
    Corporation,
    /// More than one person joined by `and` / `&`.
    Household,
}

impl NameType {
    /// The string the Python package returns.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            NameType::Person => "Person",
            NameType::Corporation => "Corporation",
            NameType::Household => "Household",
        }
    }
}

/// Formats as [`NameType::as_str`].
///
/// ```
/// use probablepeople::NameType;
///
/// assert_eq!(NameType::Corporation.to_string(), "Corporation");
/// ```
impl std::fmt::Display for NameType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The result of [`tag`]: the name's components in the order their labels first appeared (the order
/// of Python's dict), and the kind of name.
///
/// A component label is a [`Label`] string, or one with a `Second`, `Other` or `Proxied` prefix when
/// the label repeats after an `And`, `AKA` or `ProxyFor`.
///
/// ```
/// use probablepeople::{tag, ModelType, NameType};
///
/// let t = tag("John and Jane Smith", ModelType::Generic).unwrap();
/// assert_eq!(t.name_type, NameType::Household);
/// assert_eq!(t.get("GivenName"), Some("John"));
/// assert_eq!(t.get("SecondGivenName"), Some("Jane"));
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Tagged {
    /// `(label, value)` pairs; values are the tokens joined with a space and stripped of `" ,;"`.
    pub components: Vec<(String, String)>,
    /// The kind of name.
    pub name_type: NameType,
}

impl Tagged {
    /// The value of a component label, if present.
    ///
    /// ```
    /// use probablepeople::{tag, ModelType};
    ///
    /// let t = tag("John Smith", ModelType::Person).unwrap();
    /// assert_eq!(t.get("Surname"), Some("Smith"));
    /// assert_eq!(t.get("Nickname"), None);
    /// ```
    #[must_use]
    pub fn get(&self, label: &str) -> Option<&str> {
        self.components
            .iter()
            .find(|(l, _)| l == label)
            .map(|(_, v)| v.as_str())
    }
}

/// Split a raw name into tokens (`probablepeople.tokenize`).
///
/// ```
/// use probablepeople::tokenize;
///
/// assert_eq!(tokenize("c/o Smith, John & Jane"), ["c/o", "Smith,", "John", "&", "Jane"]);
/// assert!(tokenize("   ").is_empty());
/// ```
#[must_use]
pub fn tokenize(name: &str) -> Vec<String> {
    tokenize::tokenize(name)
}

/// Label each token of a name with the chosen model (`probablepeople.parse`).
///
/// An empty or all-whitespace name gives an empty list.
///
/// ```
/// use probablepeople::{parse, Label, ModelType};
///
/// let parsed = parse("Acme Widgets LLC", ModelType::Company);
/// assert_eq!(parsed.last(), Some(&("LLC".to_string(), Label::CorporationLegalType)));
/// ```
#[must_use]
pub fn parse(name: &str, model: ModelType) -> Vec<(String, Label)> {
    let tokens = tokenize::tokenize(name);
    if tokens.is_empty() {
        return Vec::new();
    }
    let labels = models::label_tokens(&tokens, model);
    if labels.len() != tokens.len() {
        return Vec::new();
    }
    tokens.into_iter().zip(labels).collect()
}

/// Parse a name and group the tokens by label (`probablepeople.tag`).
///
/// # Errors
///
/// Returns [`RepeatedLabelError`] when a label appears in two separate places of the name (and is not
/// one of the "interrupting" organization labels), exactly where Python raises it.
///
/// ```
/// use probablepeople::{tag, ModelType};
///
/// let t = tag("Smith, John", ModelType::Person).unwrap();
/// assert_eq!(t.get("Surname"), Some("Smith"));
///
/// // The empty name is a Person with no components, as in Python.
/// let empty = tag("", ModelType::Generic).unwrap();
/// assert!(empty.components.is_empty());
/// ```
pub fn tag(name: &str, model: ModelType) -> Result<Tagged, RepeatedLabelError> {
    // As upstream does, the error reports the generic model's parse whatever `model` is.
    tag_parsed(name, parse(name, model), || {
        as_strings(parse(name, ModelType::Generic))
    })
}

/// The grouping of `tag()`. `error_parse` gives the `parsed_string` of a [`RepeatedLabelError`].
pub(crate) fn tag_parsed(
    name: &str,
    parsed: Vec<(String, Label)>,
    error_parse: impl FnOnce() -> Vec<(String, String)>,
) -> Result<Tagged, RepeatedLabelError> {
    const INTERRUPTING: [&str; 7] = [
        "CorporationNameOrganization",
        "CorporationNameBranchType",
        "CorporationNameBranchIdentifier",
        "ProxiedCorporationNameOrganization",
        "OtherCorporationNameOrganization",
        "OtherCorporationNameBranchType",
        "OtherCorporationNameBranchIdentifier",
    ];

    let mut tagged: Vec<(String, Vec<String>)> = Vec::new();
    let mut prev_label: Option<String> = None;
    let (mut and_label, mut proxy_label, mut aka_label) = (false, false, false);

    for (token, parsed_label) in parsed {
        let mut label = parsed_label.as_str().to_owned();
        let seen = |tagged: &[(String, Vec<String>)], l: &str| tagged.iter().any(|(k, _)| k == l);
        match parsed_label {
            Label::And => and_label = true,
            Label::AKA => aka_label = true,
            Label::ProxyFor => proxy_label = true,
            _ if and_label && seen(&tagged, &label) => label = format!("Second{label}"),
            _ if aka_label && seen(&tagged, &label) => label = format!("Other{label}"),
            _ if proxy_label && seen(&tagged, &label) => label = format!("Proxied{label}"),
            _ => {}
        }

        if let Some((_, tokens)) = tagged.iter_mut().find(|(k, _)| *k == label) {
            let after_interrupting = prev_label
                .as_deref()
                .is_some_and(|p| INTERRUPTING.contains(&p));
            if prev_label.as_deref() == Some(label.as_str())
                || after_interrupting
                || INTERRUPTING.contains(&label.as_str())
            {
                tokens.push(token);
            } else {
                return Err(RepeatedLabelError {
                    original_string: name.to_owned(),
                    parsed_string: error_parse(),
                    repeated_label: label,
                });
            }
        } else {
            tagged.push((label.clone(), vec![token]));
        }
        prev_label = Some(label);
    }

    let components: Vec<(String, String)> = tagged
        .into_iter()
        .map(|(label, tokens)| {
            let joined = tokens.join(" ");
            (label, joined.trim_matches([' ', ',', ';']).to_owned())
        })
        .collect();
    let has = |l: &str| components.iter().any(|(k, _)| k == l);
    let name_type = if has("CorporationName") || has("ShortForm") {
        NameType::Corporation
    } else if and_label {
        NameType::Household
    } else {
        NameType::Person
    };
    Ok(Tagged {
        components,
        name_type,
    })
}

/// A parse as strings, the form of `RepeatedLabelError.parsed_string`.
pub(crate) fn as_strings(parsed: Vec<(String, Label)>) -> Vec<(String, String)> {
    parsed
        .into_iter()
        .map(|(t, l)| (t, l.as_str().to_owned()))
        .collect()
}

/// Internals exposed for the parity tests. Not part of the public API; may change without notice.
#[doc(hidden)]
pub mod __internal {
    /// [`train`](crate::train::train) with the optimizer's progress printed to standard output.
    ///
    /// # Errors
    ///
    /// As [`train`](crate::train::train).
    #[cfg(feature = "train")]
    pub fn train_verbose(
        examples: &[crate::train::Example],
        options: &crate::train::Options,
        out: &std::path::Path,
    ) -> Result<crate::train::Summary, crate::train::TrainError> {
        crate::train::run(examples, options, out, true)
    }

    /// `(primary, secondary)` double metaphone code.
    #[must_use]
    pub fn double_metaphone(s: &str) -> (String, String) {
        crate::metaphone::double_metaphone(s)
    }

    /// The flat CRF attributes (name, weight) per token, sorted by name.
    #[must_use]
    pub fn features_crf(tokens: &[String]) -> Vec<Vec<(String, f64)>> {
        crate::features::features_crf(tokens)
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
