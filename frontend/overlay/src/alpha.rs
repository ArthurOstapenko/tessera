//! LoRA alpha from PEFT and diffusers metadata.

use crate::{Failure, Source};
use fancy_regex::Regex;
use serde::Deserialize;
use serde::de::{Deserializer, MapAccess, Visitor};
use std::fmt;
use std::path::Path;

/// The PEFT config beside the weights of a folder adapter.
pub(crate) const ADAPTER_CONFIG: &str = "adapter_config.json";

/// PEFT fields, bare or with the diffusers `transformer.` prefix.
#[derive(Deserialize)]
struct Fields {
    #[serde(rename = "transformer.lora_alpha")]
    prefixed_alpha: Option<f32>,
    lora_alpha: Option<f32>,
    /// The alpha of PEFT LoKr and LoHa configs.
    #[serde(rename = "transformer.alpha")]
    prefixed_plain: Option<f32>,
    alpha: Option<f32>,
    #[serde(rename = "transformer.use_rslora")]
    prefixed_rslora: Option<bool>,
    use_rslora: Option<bool>,
    #[serde(rename = "transformer.alpha_pattern")]
    prefixed_pattern: Option<Patterns>,
    alpha_pattern: Option<Patterns>,
}

/// `alpha_pattern` entries in file order.
struct Patterns(Vec<(String, f32)>);

impl<'de> Deserialize<'de> for Patterns {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        input.deserialize_map(Ordered)
    }
}

struct Ordered;

impl<'de> Visitor<'de> for Ordered {
    type Value = Patterns;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a map from module patterns to alpha values")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Patterns, M::Error> {
        let mut entries = Vec::new();
        while let Some(entry) = map.next_entry::<String, f32>()? {
            entries.push(entry);
        }
        Ok(Patterns(entries))
    }
}

/// Alpha rules for one overlay file.
pub(crate) struct MetaAlpha {
    default: Option<f32>,
    patterns: Vec<(Regex, f32)>,
    pub(crate) rslora: bool,
}

impl MetaAlpha {
    /// `config` allows `adapter_config.json` beside `path`.
    pub(crate) fn read(src: &Source, path: &Path, config: bool) -> Result<Self, Failure> {
        let mut out = Self {
            default: None,
            patterns: Vec::new(),
            rslora: false,
        };
        if let Some(raw) = src.meta("lora_adapter_metadata") {
            out.apply(raw)
                .map_err(|e| format!("{}: lora_adapter_metadata: {e}", path.display()))?;
        }
        if out.default.is_none()
            && let Some(raw) = src.meta("ss_network_alpha")
        {
            let alpha = raw.parse::<f32>();
            let at = path.display();
            out.default = Some(alpha.map_err(|e| format!("{at}: ss_network_alpha `{raw}`: {e}"))?);
        }
        if out.default.is_none() && config {
            let file = path.with_file_name(ADAPTER_CONFIG);
            let raw = match std::fs::read_to_string(&file) {
                Ok(raw) => raw,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(out),
                Err(e) => return Err(format!("{}: {e}", file.display()).into()),
            };
            out.apply(&raw)
                .map_err(|e| format!("{}: {e}", file.display()))?;
        }
        Ok(out)
    }

    fn apply(&mut self, raw: &str) -> Result<(), Failure> {
        let fields: Fields = serde_json::from_str(raw)?;
        let lora = fields.prefixed_alpha.or(fields.lora_alpha);
        self.default = lora.or(fields.prefixed_plain).or(fields.alpha);
        if let Some(rslora) = fields.prefixed_rslora.or(fields.use_rslora) {
            self.rslora = rslora;
        }
        if let Some(Patterns(entries)) = fields.prefixed_pattern.or(fields.alpha_pattern) {
            for (key, alpha) in entries {
                // PEFT `get_pattern_key`: the whole name or a dotted suffix.
                let rule = Regex::new(&format!(r"^(?:.*\.)?(?:{key})$"))
                    .map_err(|e| format!("alpha_pattern `{key}`: {e}"))?;
                self.patterns.push((rule, alpha));
            }
        }
        Ok(())
    }

    /// The first matching pattern, else the default.
    pub(crate) fn alpha_for(&self, stem: &str) -> Result<Option<f32>, Failure> {
        for (rule, alpha) in &self.patterns {
            if rule.is_match(stem)? {
                return Ok(Some(*alpha));
            }
        }
        Ok(self.default)
    }
}
