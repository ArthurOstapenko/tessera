//! A model's module names, for prefixed and Kohya adapter stems.

use crate::Failure;
use std::collections::{BTreeSet, HashMap};

/// The Kohya prefix of a denoiser module name.
const KOHYA: &str = "lora_unet_";

/// Module stems of one model, by dotted and Kohya name.
#[derive(Debug, Default)]
pub struct Modules {
    dotted: BTreeSet<String>,
    /// `None` marks a Kohya name that two modules share.
    kohya: HashMap<String, Option<String>>,
    /// Modules that only a merge can adapt.
    merge_only: BTreeSet<String>,
}

impl Modules {
    /// Builds the table from dotted module and bias names.
    pub fn new(names: impl IntoIterator<Item = String>) -> Self {
        let mut out = Self::default();
        for name in names {
            if !name.ends_with(".bias") {
                let flat = name.replace('.', "_");
                let slot = out.kohya.entry(flat).or_insert_with(|| Some(name.clone()));
                if slot.as_deref() != Some(name.as_str()) {
                    *slot = None;
                }
            }
            out.dotted.insert(name);
        }
        out
    }

    /// Marks `names` as modules that only a merge can adapt.
    pub fn merge_only(mut self, names: impl IntoIterator<Item = String>) -> Self {
        self.merge_only.extend(names);
        self
    }

    /// Whether only a merge can adapt module `stem`.
    pub fn needs_merge(&self, stem: &str) -> bool {
        self.merge_only.contains(stem)
    }

    /// The module `stem` names. Other stems stay as they are.
    pub fn find(&self, stem: &str) -> Result<String, Failure> {
        if self.dotted.contains(stem) {
            return Ok(stem.to_owned());
        }
        if let Some(head) = stem.strip_suffix(".bias") {
            return Ok(format!("{}.bias", self.find(head)?));
        }
        if let Some(rest) = stem.strip_prefix("model.")
            && self.dotted.contains(rest)
        {
            return Ok(rest.to_owned());
        }
        let Some(flat) = stem.strip_prefix(KOHYA) else {
            return Ok(stem.to_owned());
        };
        match self.kohya.get(flat) {
            Some(Some(name)) => Ok(name.clone()),
            Some(None) => Err(format!("Kohya key `{stem}` names several modules").into()),
            None => Err(format!("Kohya key `{stem}` names no module of this model").into()),
        }
    }
}
