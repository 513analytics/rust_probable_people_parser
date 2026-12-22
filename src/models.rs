//! The three embedded models, loaded lazily once and shared by all threads.
//!
//! `crfs::Model` and `crfs::Tagger` are immutable after construction: `Tagger::tag` takes `&self`, so
//! a single `static` tagger per model is shared without locking.

use std::str::FromStr;
use std::sync::LazyLock;

use crfs::{Attribute, Model, Tagger};

use crate::{ModelType, features::features_crf, label::Label};

static GENERIC_BYTES: &[u8] = include_bytes!("../models/generic_learned_settings.crfsuite");
static PERSON_BYTES: &[u8] = include_bytes!("../models/person_learned_settings.crfsuite");
static COMPANY_BYTES: &[u8] = include_bytes!("../models/company_learned_settings.crfsuite");

static GENERIC_MODEL: LazyLock<Option<Model<'static>>> =
    LazyLock::new(|| Model::new(GENERIC_BYTES).ok());
static PERSON_MODEL: LazyLock<Option<Model<'static>>> =
    LazyLock::new(|| Model::new(PERSON_BYTES).ok());
static COMPANY_MODEL: LazyLock<Option<Model<'static>>> =
    LazyLock::new(|| Model::new(COMPANY_BYTES).ok());

static GENERIC_TAGGER: LazyLock<Option<Tagger<'static>>> =
    LazyLock::new(|| GENERIC_MODEL.as_ref().and_then(|m| m.tagger().ok()));
static PERSON_TAGGER: LazyLock<Option<Tagger<'static>>> =
    LazyLock::new(|| PERSON_MODEL.as_ref().and_then(|m| m.tagger().ok()));
static COMPANY_TAGGER: LazyLock<Option<Tagger<'static>>> =
    LazyLock::new(|| COMPANY_MODEL.as_ref().and_then(|m| m.tagger().ok()));

fn tagger(model: ModelType) -> Option<&'static Tagger<'static>> {
    match model {
        ModelType::Generic => GENERIC_TAGGER.as_ref(),
        ModelType::Person => PERSON_TAGGER.as_ref(),
        ModelType::Company => COMPANY_TAGGER.as_ref(),
    }
}

/// Labels for `tokens` (non-empty), one per token. Empty if the model cannot be used, which would be a
/// packaging bug (the tests load all three).
pub(crate) fn label_tokens(tokens: &[String], model: ModelType) -> Vec<Label> {
    tagger(model).map_or_else(Vec::new, |t| label_with(t, tokens))
}

/// Labels for `tokens` (non-empty) from any tagger; empty if it cannot label them.
pub(crate) fn label_with(tagger: &Tagger<'_>, tokens: &[String]) -> Vec<Label> {
    let items: Vec<Vec<Attribute>> = features_crf(tokens)
        .into_iter()
        .map(|attrs| {
            attrs
                .into_iter()
                .map(|(name, weight)| Attribute::new(name, weight))
                .collect()
        })
        .collect();
    let Ok(labels) = tagger.tag(&items) else {
        return Vec::new();
    };
    labels
        .into_iter()
        .map(Label::from_str)
        .collect::<Result<Vec<_>, _>>()
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_models_load_and_labels_are_known() {
        for (model, n) in [
            (&GENERIC_MODEL, 23),
            (&PERSON_MODEL, 12),
            (&COMPANY_MODEL, 11),
        ] {
            let Some(m) = model.as_ref() else {
                panic!("model failed to load");
            };
            assert_eq!(m.num_labels(), n);
            for id in 0..m.num_labels() {
                let l = m.to_label(id).unwrap_or_default();
                assert!(l.parse::<Label>().is_ok(), "unknown label {l}");
            }
        }
    }
}
