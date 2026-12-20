use std::fmt;

use crate::data::is_printable;

/// Python's `repr()` of a `str`.
fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            _ if c == quote || c == '\\' => {
                out.push('\\');
                out.push(c);
            }
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ if is_printable(c) => out.push(c),
            _ => {
                let cp = c as u32;
                if cp <= 0xff {
                    out.push_str(&format!("\\x{cp:02x}"));
                } else if cp <= 0xffff {
                    out.push_str(&format!("\\u{cp:04x}"));
                } else {
                    out.push_str(&format!("\\U{cp:08x}"));
                }
            }
        }
    }
    out.push(quote);
    out
}

/// The error [`tag`](crate::tag) returns when the same label appears in two separate places of the
/// name, so the parts cannot be put in one dictionary. It is probablepeople's `RepeatedLabelError`.
///
/// `Display` is the message Python prints. Note that, as in the Python package, `parsed_string` is
/// always the parse of the **generic** model, even when `tag` was called with another [`ModelType`].
///
/// [`ModelType`]: crate::ModelType
///
/// ```
/// use probablepeople::{tag, ModelType};
///
/// let err = tag("Van Der Berg, Hans", ModelType::Generic).unwrap_err();
/// assert_eq!(err.original_string, "Van Der Berg, Hans");
/// assert_eq!(err.repeated_label, "GivenName");
/// assert!(err.to_string().contains("UNCERTAIN LABEL:  GivenName"));
///
/// // `parsed_string` always comes from the generic model, even for `ModelType::Person`.
/// let err = tag("same o/c me", ModelType::Person).unwrap_err();
/// assert_eq!(err.parsed_string[0], ("same".to_string(), "CorporationName".to_string()));
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RepeatedLabelError {
    /// The string passed to `tag`.
    pub original_string: String,
    /// `(token, label)` pairs of the generic model's parse of the string.
    pub parsed_string: Vec<(String, String)>,
    /// The label that was repeated (including a `Second`, `Other` or `Proxied` prefix).
    pub repeated_label: String,
}

impl fmt::Display for RepeatedLabelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let parsed = self
            .parsed_string
            .iter()
            .map(|(t, l)| format!("({}, {})", py_repr(t), py_repr(l)))
            .collect::<Vec<_>>()
            .join(", ");
        write!(
            f,
            "\nERROR: Unable to tag this string because more than one area of the string has the same label\n\
             \n\
             ORIGINAL STRING:  {}\n\
             PARSED TOKENS:    [{}]\n\
             UNCERTAIN LABEL:  {}\n\
             \n\
             When this error is raised, it's likely that either (1) the string is not a valid person/corporation name or (2) some tokens were labeled incorrectly\n\
             \n\
             To report an error in labeling a valid name, open an issue at https://github.com/datamade/probablepeople/issues/new - it'll help us continue to improve probablepeople!\n\
             \n\
             For more information, see the documentation at https://probablepeople.readthedocs.io/",
            self.original_string, parsed, self.repeated_label
        )
    }
}

impl std::error::Error for RepeatedLabelError {}
