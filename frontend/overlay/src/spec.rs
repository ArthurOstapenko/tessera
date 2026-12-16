//! Composable overlay specifications matching `--kv-store` syntax.

use crate::Failure;
use crate::merge::Side;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// A scale for the adapter modules that `glob` matches.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Block {
    pub glob: String,
    pub scale: f32,
}

/// Whether `name` is an `ema` or `checkpoint-N` trainer folder.
pub(crate) fn trainer_folder(name: &str) -> bool {
    let step = name.strip_prefix("checkpoint-");
    name == "ema" || step.is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// Trainer folders in `dir`: `ema`, then checkpoints by step.
fn trainer_folders(dir: &Path) -> Result<Vec<String>, Failure> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if entry.file_type()?.is_dir() && trainer_folder(&name) {
            found.push(name);
        }
    }
    let step = |n: &String| {
        n.strip_prefix("checkpoint-")
            .map(|s| s.parse::<u128>().ok())
    };
    found.sort_by_key(|n| (step(n), n.clone()));
    Ok(found)
}

/// Overlay operation kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Auto,
    Lora,
    Spectral,
    Diff,
    Replace,
}

impl Mode {
    /// Parses `auto`, `lora`, `spectral`, `diff` or `replace`.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "lora" => Ok(Self::Lora),
            "spectral" => Ok(Self::Spectral),
            "diff" => Ok(Self::Diff),
            "replace" => Ok(Self::Replace),
            _ => Err(format!(
                "mode={s}: expected auto, lora, spectral, diff or replace"
            )),
        }
    }

    /// Canonical keyword name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Lora => "lora",
            Self::Spectral => "spectral",
            Self::Diff => "diff",
            Self::Replace => "replace",
        }
    }
}

/// Where an overlay applies: load-time merge or graph rewrite.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Apply {
    #[default]
    Auto,
    Merge,
    Graph,
}

impl Apply {
    /// Parses `auto`, `merge` or `graph`.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "merge" => Ok(Self::Merge),
            "graph" => Ok(Self::Graph),
            _ => Err(format!("apply={s}: expected auto, merge or graph")),
        }
    }

    /// Canonical keyword name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Merge => "merge",
            Self::Graph => "graph",
        }
    }
}

/// Parses `left` or `right` for spectral overlays.
fn parse_side(s: &str) -> Result<Side, String> {
    match s {
        "left" => Ok(Side::Left),
        "right" => Ok(Side::Right),
        _ => Err(format!("side={s}: expected left or right")),
    }
}

/// One overlay source and its explicit options.
#[derive(Clone, Debug, PartialEq)]
pub struct OverlaySpec {
    pub path: PathBuf,
    pub mode: Mode,
    pub tensor: Option<String>,
    pub scale: f32,
    pub side: Option<Side>,
    pub apply: Apply,
    /// Reads `adapter_config.json` beside the weights file.
    pub adapter_config: bool,
    /// Module scales that replace `scale`, first match wins.
    pub blocks: Vec<Block>,
}

/// Backward-compatible alias for LoRA specs.
pub type LoraSpec = OverlaySpec;

impl OverlaySpec {
    /// Builds a default spec for `path` at `scale`.
    pub fn new(path: impl Into<PathBuf>, scale: f32) -> Self {
        Self {
            path: path.into(),
            mode: Mode::Auto,
            tensor: None,
            scale,
            side: None,
            apply: Apply::Auto,
            adapter_config: true,
            blocks: Vec::new(),
        }
    }

    /// Parses `path=<p>[,mode=..][,tensor=..][,scale=..][,side=..][,apply=..]` or `<p>[:<s>]`.
    pub fn parse(spec: &str) -> Result<Self, String> {
        parse_entry(spec, Mode::Auto, "--overlay")
    }

    /// Parses `--lora` syntax, defaulting to `mode=lora`.
    pub fn parse_lora(spec: &str) -> Result<Self, String> {
        parse_entry(spec, Mode::Lora, "--lora")
    }

    /// Canonical one-line summary for boot logs.
    pub fn describe(&self) -> String {
        let mut out = format!("path={}", self.path.display());
        if self.mode != Mode::Auto {
            out.push_str(&format!(",mode={}", self.mode.as_str()));
        }
        if let Some(tensor) = &self.tensor {
            out.push_str(&format!(",tensor={tensor}"));
        }
        if (self.scale - 1.0).abs() > f32::EPSILON {
            out.push_str(&format!(",scale={}", self.scale));
        }
        if let Some(side) = self.side {
            let s = match side {
                Side::Left => "left",
                Side::Right => "right",
            };
            out.push_str(&format!(",side={s}"));
        }
        if self.apply != Apply::Auto {
            out.push_str(&format!(",apply={}", self.apply.as_str()));
        }
        out
    }

    /// Resolves a file or directory to one overlay file.
    pub fn resolve(&self) -> Result<PathBuf, Failure> {
        if self.path.is_file() {
            return Ok(self.path.clone());
        }
        if !self.path.is_dir() {
            return Err(format!("overlay path not found: {}", self.path.display()).into());
        }
        for standard in [
            "adapter_model.safetensors",
            "pytorch_lora_weights.safetensors",
            "adapter_model.bin",
        ] {
            let p = self.path.join(standard);
            if p.is_file() {
                return Ok(p);
            }
        }
        let mut found: Vec<PathBuf> = std::fs::read_dir(&self.path)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| matches!(e, "safetensors" | "pt" | "pth" | "bin"))
            })
            .collect();
        found.sort();
        match found.as_slice() {
            [one] => Ok(one.clone()),
            [] => {
                let at = self.path.display();
                let folders = trainer_folders(&self.path)?;
                if folders.is_empty() {
                    return Err(format!("no overlay file in {at}").into());
                }
                let list = folders.join(", ");
                Err(format!("no overlay file in {at}: pass one of its folders {list}").into())
            }
            many => {
                let names: Vec<String> = many
                    .iter()
                    .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
                    .collect();
                Err(format!(
                    "multiple overlay files in {}: pass one directly ({})",
                    self.path.display(),
                    names.join(", ")
                )
                .into())
            }
        }
    }
}

/// Ordered list of overlays parsed from repeatable flags.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OverlayConfig {
    pub overlays: Vec<OverlaySpec>,
    pub disabled: bool,
}

impl OverlayConfig {
    /// Parses repeatable `--overlay` values, `;`-separated lists, or `off`/`none`.
    pub fn parse_all(raw: &[String]) -> Result<Self, String> {
        Self::parse_as(raw, Mode::Auto, "--overlay")
    }

    /// Parses repeatable `--lora` values as `mode=lora` overlays.
    pub fn parse_loras(raw: &[String]) -> Result<Self, String> {
        Self::parse_as(raw, Mode::Lora, "--lora")
    }

    fn parse_as(raw: &[String], default_mode: Mode, flag: &str) -> Result<Self, String> {
        let mut overlays = Vec::new();
        let mut disabled = false;
        for item in raw {
            let trimmed = item.trim();
            if trimmed.is_empty() {
                continue;
            }
            if matches!(trimmed, "none" | "off") {
                disabled = true;
                continue;
            }
            for entry in trimmed.split(';') {
                let entry = entry.trim();
                if entry.is_empty() {
                    continue;
                }
                if matches!(entry, "none" | "off") {
                    disabled = true;
                    continue;
                }
                overlays.push(parse_entry(entry, default_mode, flag)?);
            }
        }
        if disabled && !overlays.is_empty() {
            return Err(format!(
                "{flag} none/off cannot combine with other overlays"
            ));
        }
        Ok(Self { overlays, disabled })
    }

    /// Canonical one-line summary for boot logs.
    pub fn describe(&self) -> String {
        if self.disabled || self.overlays.is_empty() {
            return "off".into();
        }
        let parts: Vec<String> = self.overlays.iter().map(OverlaySpec::describe).collect();
        parts.join("; ")
    }
}

fn parse_scale(entry: &str, flag: &str, raw: &str) -> Result<f32, String> {
    let scale: f32 = raw
        .parse()
        .map_err(|_| format!("{flag} {entry}: invalid scale {raw}"))?;
    if !scale.is_finite() {
        return Err(format!("{flag} {entry}: non-finite scale {raw}"));
    }
    Ok(scale)
}

fn parse_bare(raw: &str, default_mode: Mode, flag: &str) -> Result<OverlaySpec, String> {
    if Path::new(raw).exists() {
        return Ok(OverlaySpec {
            mode: default_mode,
            ..OverlaySpec::new(raw, 1.0)
        });
    }
    if let Some((left, right)) = raw.rsplit_once(':')
        && !left.is_empty()
        && let Ok(scale) = right.parse::<f32>()
    {
        if !scale.is_finite() {
            return Err(format!("{flag} {raw}: non-finite scale {right}"));
        }
        return Ok(OverlaySpec {
            mode: default_mode,
            ..OverlaySpec::new(left, scale)
        });
    }
    Ok(OverlaySpec {
        mode: default_mode,
        ..OverlaySpec::new(raw, 1.0)
    })
}

fn parse_entry(entry: &str, default_mode: Mode, flag: &str) -> Result<OverlaySpec, String> {
    let entry = entry.trim();
    if entry.is_empty() {
        return Err(format!("empty {flag} spec"));
    }
    if !entry.contains('=') {
        return parse_bare(entry, default_mode, flag);
    }
    let mut path: Option<PathBuf> = None;
    let mut mode = default_mode;
    let mut mode_set = false;
    let mut tensor: Option<String> = None;
    let mut scale = 1.0f32;
    let mut scale_set = false;
    let mut side: Option<Side> = None;
    let mut apply = Apply::Auto;

    for (idx, part) in entry.split(',').enumerate() {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((k, v)) = part.split_once('=') {
            let (k, v) = (k.trim(), v.trim());
            match k {
                "path" if !v.is_empty() => path = Some(PathBuf::from(v)),
                "path" => return Err(format!("{flag} {entry}: empty path")),
                "mode" => {
                    mode = Mode::parse(v)?;
                    mode_set = true;
                }
                "tensor" if !v.is_empty() => tensor = Some(v.to_string()),
                "tensor" => return Err(format!("{flag} {entry}: empty tensor pattern")),
                "scale" => {
                    scale = parse_scale(entry, flag, v)?;
                    scale_set = true;
                }
                "side" => side = Some(parse_side(v)?),
                "apply" => apply = Apply::parse(v)?,
                other => return Err(format!("{flag} {entry}: unknown option {other}")),
            }
        } else if idx == 0 && path.is_none() {
            let bare = parse_bare(part, default_mode, flag)?;
            path = Some(bare.path);
            if !scale_set {
                scale = bare.scale;
            }
        } else {
            return Err(format!("{flag} {entry}: bad option {part}"));
        }
    }
    let Some(path) = path else {
        return Err(format!("{flag} {entry}: path=<file> is required"));
    };
    if side.is_some() && !matches!(mode, Mode::Auto | Mode::Spectral) {
        return Err(format!(
            "{flag} {entry}: side= requires mode=spectral (got mode={})",
            mode.as_str()
        ));
    }
    if mode_set && mode == Mode::Replace && scale_set && (scale - 1.0).abs() > f32::EPSILON {
        return Err(format!(
            "{flag} {entry}: mode=replace does not take scale={scale}"
        ));
    }
    Ok(OverlaySpec {
        mode,
        tensor,
        side,
        apply,
        ..OverlaySpec::new(path, scale)
    })
}

/// Glob match where `*` matches any run of characters.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let (p, t) = (pattern.as_bytes(), text.as_bytes());
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star, mut match_ti) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && p[pi] == b'*' {
            star = Some(pi);
            pi += 1;
            match_ti = ti;
        } else if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if let Some(sp) = star {
            pi = sp + 1;
            match_ti += 1;
            ti = match_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}
