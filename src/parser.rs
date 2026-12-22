//! [`Parser`]: tagging with a model loaded at run time, and the checks that make loading safe.

use std::path::Path;
use std::str::FromStr;

use crfs::Model;

use crate::{Label, RepeatedLabelError, Tagged, check, models, tokenize};

/// Why a model could not be loaded.
#[derive(Debug)]
#[non_exhaustive]
pub enum ModelError {
    /// The model file could not be read.
    Io(std::io::Error),
    /// The bytes are not a CRFsuite model, or the model is truncated or corrupt.
    Invalid(String),
    /// The model uses a label that is not a [`Label`].
    UnknownLabel(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::Io(e) => write!(f, "cannot read model: {e}"),
            ModelError::Invalid(why) => write!(f, "invalid model: {why}"),
            ModelError::UnknownLabel(l) => write!(f, "model has an unknown label: {l:?}"),
        }
    }
}

impl std::error::Error for ModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ModelError::Io(e) => Some(e),
            ModelError::Invalid(_) | ModelError::UnknownLabel(_) => None,
        }
    }
}

impl From<std::io::Error> for ModelError {
    fn from(e: std::io::Error) -> Self {
        ModelError::Io(e)
    }
}

/// Tags names with a model of your own, for example one made by the `train` module (feature `train`).
///
/// The free functions [`parse`](crate::parse) and [`tag`](crate::tag) use the embedded models; a `Parser`
/// uses the one it was loaded with, and is otherwise the same. It is `Send` and `Sync`.
///
/// One difference: in a [`RepeatedLabelError`] from [`Parser::tag`], `parsed_string` is this parser's own
/// parse. The free [`tag`](crate::tag) always reports the generic model's parse there, as Python does.
///
/// ```no_run
/// use probablepeople::Parser;
///
/// let parser = Parser::from_path("my_model.crfsuite")?;
/// let tagged = parser.tag("Jane Smith")?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone)]
pub struct Parser {
    bytes: Vec<u8>,
}

impl std::fmt::Debug for Parser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Parser")
            .field("model_bytes", &self.bytes.len())
            .finish()
    }
}

impl Parser {
    /// Load a model from the bytes of a CRFsuite model file.
    ///
    /// The whole structure of the file is checked first, so bad bytes give an error instead of a panic
    /// later.
    ///
    /// # Errors
    ///
    /// [`ModelError::Invalid`] for bytes that are not an intact model, [`ModelError::UnknownLabel`] for a
    /// model with a label this crate does not have.
    ///
    /// ```
    /// use probablepeople::{ModelError, Parser};
    ///
    /// assert!(matches!(Parser::from_bytes(Vec::new()), Err(ModelError::Invalid(_))));
    /// ```
    pub fn from_bytes(model: impl Into<Vec<u8>>) -> Result<Parser, ModelError> {
        let bytes = model.into();
        check::check(&bytes).map_err(ModelError::Invalid)?;
        let invalid = |e: std::io::Error| ModelError::Invalid(e.to_string());
        let m = Model::new(&bytes).map_err(invalid)?;
        for id in 0..m.num_labels() {
            let label = m
                .to_label(id)
                .ok_or_else(|| ModelError::Invalid(format!("label {id} has no name")))?;
            if Label::from_str(label).is_err() {
                return Err(ModelError::UnknownLabel(label.to_owned()));
            }
        }
        m.tagger().map_err(invalid)?;
        Ok(Parser { bytes })
    }

    /// Load a model from a file.
    ///
    /// # Errors
    ///
    /// [`ModelError::Io`] if the file cannot be read, otherwise as [`Parser::from_bytes`].
    ///
    /// ```
    /// use probablepeople::{ModelError, Parser};
    ///
    /// assert!(matches!(Parser::from_path("no/such/model"), Err(ModelError::Io(_))));
    /// ```
    pub fn from_path(path: impl AsRef<Path>) -> Result<Parser, ModelError> {
        Parser::from_bytes(std::fs::read(path)?)
    }

    /// Label each token of a name, like [`parse`](crate::parse).
    ///
    /// ```no_run
    /// # let parser = probablepeople::Parser::from_path("my_model.crfsuite")?;
    /// for (token, label) in parser.parse("Jane Smith") {
    ///     println!("{token} {label}");
    /// }
    /// # Ok::<(), probablepeople::ModelError>(())
    /// ```
    #[must_use]
    pub fn parse(&self, s: &str) -> Vec<(String, Label)> {
        let tokens = tokenize::tokenize(s);
        if tokens.is_empty() {
            return Vec::new();
        }
        // Both constructors only parse a few headers; the bytes were checked when the parser was made.
        let labels = Model::new(&self.bytes)
            .ok()
            .and_then(|m| m.tagger().ok().map(|t| models::label_with(&t, &tokens)))
            .unwrap_or_default();
        if labels.len() != tokens.len() {
            return Vec::new();
        }
        tokens.into_iter().zip(labels).collect()
    }

    /// Parse a name and group the tokens by label, like [`tag`](crate::tag).
    ///
    /// # Errors
    ///
    /// Returns [`RepeatedLabelError`] when a label appears in two separate places of the name.
    /// `parsed_string` is this parser's parse.
    ///
    /// ```no_run
    /// # let parser = probablepeople::Parser::from_path("my_model.crfsuite")?;
    /// let tagged = parser.tag("Jane Smith")?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn tag(&self, s: &str) -> Result<Tagged, RepeatedLabelError> {
        crate::tag_parsed(s, self.parse(s), || crate::as_strings(self.parse(s)))
    }
}
