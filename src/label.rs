use std::fmt;
use std::str::FromStr;

macro_rules! labels {
    ($( $(#[$doc:meta])* $variant:ident ),+ $(,)?) => {
        /// A label a probablepeople model assigns to a token: the union of the labels of the
        /// `generic`, `person` and `company` models.
        ///
        /// [`Label::as_str`] (and `Display`) give the exact string the Python package uses, and
        /// [`FromStr`] reads it back.
        ///
        /// ```
        /// use probablepeople::Label;
        ///
        /// assert_eq!(Label::GivenName.as_str(), "GivenName");
        /// assert_eq!("Surname".parse::<Label>(), Ok(Label::Surname));
        /// assert!("Nonsense".parse::<Label>().is_err());
        /// ```
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        #[non_exhaustive]
        pub enum Label {
            $( $(#[$doc])* $variant, )+
        }

        impl Label {
            /// Every label, in the order of the variants.
            ///
            /// ```
            /// use probablepeople::Label;
            ///
            /// assert_eq!(Label::ALL.len(), 23);
            /// assert!(Label::ALL.contains(&Label::CareOf));
            /// ```
            pub const ALL: &'static [Label] = &[ $( Label::$variant, )+ ];

            /// The exact label string used by the Python package.
            ///
            /// ```
            /// use probablepeople::Label;
            ///
            /// assert_eq!(Label::CorporationLegalType.as_str(), "CorporationLegalType");
            /// ```
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $( Label::$variant => stringify!($variant), )+
                }
            }
        }

        impl FromStr for Label {
            type Err = ParseLabelError;

            fn from_str(s: &str) -> Result<Self, Self::Err> {
                match s {
                    $( stringify!($variant) => Ok(Label::$variant), )+
                    _ => Err(ParseLabelError { input: s.to_owned() }),
                }
            }
        }
    };
}

labels! {
    /// Marital prefix, such as `Mr.`, `Mrs.`, `Ms.`.
    PrefixMarital,
    /// Other prefix, such as `Dr.`, `Prof.`, `Rev.`.
    PrefixOther,
    /// Given (first) name.
    GivenName,
    /// First name given as an initial.
    FirstInitial,
    /// Middle name.
    MiddleName,
    /// Middle name given as an initial.
    MiddleInitial,
    /// Surname.
    Surname,
    /// Surname given as an initial.
    LastInitial,
    /// Generational suffix, such as `Jr.`, `Sr.`, `III`.
    SuffixGenerational,
    /// Other suffix, such as `MD`, `PhD`, `Esq.`.
    SuffixOther,
    /// Nickname, usually in quotes or brackets.
    Nickname,
    /// A conjunction joining two people (`and`, `&`): the name is a household.
    And,
    /// The name of a corporation or other organization.
    CorporationName,
    /// An organization word such as `Union`, `Association`, `Foundation`.
    CorporationNameOrganization,
    /// An "and Company" part, such as `& Co.` or `& Sons`.
    CorporationNameAndCompany,
    /// A branch type, such as `Local`, `Chapter`, `Division`.
    CorporationNameBranchType,
    /// A branch identifier, such as the `#` and number in `Local # 12`.
    CorporationNameBranchIdentifier,
    /// A committee type, such as `Political Action Committee` or `Fund`.
    CorporationCommitteeType,
    /// A legal type, such as `Inc.`, `LLC`, `Corp.`.
    CorporationLegalType,
    /// A short form or acronym used on its own as the name.
    ShortForm,
    /// A "on behalf of" part naming the organization a name stands in for.
    ProxyFor,
    /// An "also known as" marker such as `dba` or `aka`.
    AKA,
    /// A "care of" part (`c/o ...`).
    CareOf,
}

impl fmt::Display for Label {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The error returned when a string is not one of the labels.
///
/// ```
/// use probablepeople::Label;
///
/// let err = "Nope".parse::<Label>().unwrap_err();
/// assert_eq!(err.to_string(), "unknown probablepeople label: \"Nope\"");
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseLabelError {
    input: String,
}

impl fmt::Display for ParseLabelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown probablepeople label: {:?}", self.input)
    }
}

impl std::error::Error for ParseLabelError {}
