//! How an exlr8 file's names become HF names.

use super::experts;
use super::format::{ROWS, coded, dense_stored, record};
use super::overlay::View;
use crate::file::{Error, File};
use crate::offer::{Offer, Slice, Stored};
use std::collections::HashMap;
use std::path::Path;
use tessera_engine::trellis;

/// `name` past `stem`, where `stem` is a whole first part.
pub(crate) fn past<'a>(name: &'a str, stem: &str) -> Option<&'a str> {
    let end = name.strip_prefix(stem)?;
    (end.is_empty() || end.starts_with('.')).then_some(end)
}

/// The text before a layer index in `f`'s names.
pub(crate) fn layer_prefix(f: &File) -> Option<String> {
    if let Some(prefix) = f.meta("tensor_prefix") {
        return Some(prefix.into());
    }
    // Else the most common `layers.` stem before a number.
    let slices = f.slices();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for s in &slices {
        for (at, stem) in s.name.match_indices("layers.") {
            let end = at + stem.len();
            if s.name[end..].starts_with(|c: char| c.is_ascii_digit()) {
                *counts.entry(&s.name[..end]).or_default() += 1;
                break;
            }
        }
    }
    let most = counts.into_iter().max_by_key(|&(stem, n)| (n, stem));
    most.map(|(stem, _)| stem.into())
}

/// One file, and how its names become HF names.
pub(crate) struct Shard {
    pub(crate) file: String,
    pub(crate) prefix: String,
    /// Stems that take other HF names.
    pub(crate) renames: Vec<(String, String)>,
    /// Widths of matrices stored at several, by stem.
    pub(crate) picked: Vec<(String, u32)>,
    /// Whether every tensor is whole, under its own name.
    pub(crate) plain: bool,
}

impl Shard {
    pub(crate) fn new(file: String, prefix: String) -> Self {
        Self {
            file,
            prefix,
            renames: Vec::new(),
            picked: Vec::new(),
            plain: false,
        }
    }

    pub(crate) fn name(&self, local: &str) -> String {
        for (stem, hf) in &self.renames {
            if let Some(end) = past(local, stem) {
                return format!("{hf}{end}");
            }
        }
        format!("{}{local}", self.prefix)
    }

    /// A stem's matrix, or `None` for an unpicked width.
    pub(crate) fn matrix<'a>(&self, stem: &'a str) -> Option<&'a str> {
        let Some((matrix, width)) = stem.rsplit_once(".k") else {
            return Some(stem);
        };
        let Ok(k) = width.parse::<u32>() else {
            return Some(stem);
        };
        self.picked
            .iter()
            .any(|(m, w)| m == matrix && *w == k)
            .then_some(matrix)
    }
}

/// Names in the `dense/` layout.
pub(crate) struct Dense {
    /// Before a layer's index, from the files' `tensor_prefix`.
    pub(crate) prefix: String,
    /// Whether per-layer dense shards store full HF names (already prefixed).
    pub(crate) dense_full_names: bool,
    /// Prefix added to unrenamed tensors in `VOCAB`.
    pub(crate) vocab_prefix: String,
    /// Vocabulary file stems and their HF names.
    pub(crate) vocab: Vec<(String, String)>,
    /// Single dense file when layers are not split per file.
    pub(crate) single: Option<String>,
    /// Files that hold whole HF names.
    pub(crate) extras: Vec<String>,
    /// Whether the extras hold plain tensors only.
    pub(crate) plain: bool,
    /// The manifest's width for each `(layer, matrix)` stored at several.
    pub(crate) widths: HashMap<(usize, String), u32>,
    /// The manifest's expert widths, by layer and projection.
    pub(crate) experts: experts::Widths,
}

/// Layer `layer`'s stored name for `local`, at its picked width.
fn stored_width(widths: &HashMap<(usize, String), u32>, layer: usize, local: &str) -> String {
    let Some((matrix, part)) = local.rsplit_once('.') else {
        return local.into();
    };
    if part == "bias" {
        return local.into();
    }
    match widths.get(&(layer, matrix.to_string())) {
        Some(k) => format!("{matrix}.k{k}.{part}"),
        None => local.into(),
    }
}

/// Lists `(stem, file)` for `.safetensors` files directly in `dir/subdir`.
fn dir_stems(dir: &Path, subdir: &str) -> Vec<String> {
    let path = if subdir.is_empty() {
        dir.to_path_buf()
    } else {
        dir.join(subdir.trim_end_matches('/'))
    };
    let Ok(listed) = std::fs::read_dir(path) else {
        return Vec::new();
    };
    listed
        .flatten()
        .filter_map(|e| {
            e.file_name()
                .to_string_lossy()
                .strip_suffix(".safetensors")
                .map(str::to_string)
        })
        .collect()
}

/// Scans `subdir` for `exlr8-extra-*.safetensors` and `exlr8-mtp.safetensors`.
pub(crate) fn scan_extras(dir: &Path, subdir: &str) -> Vec<String> {
    let mut extras: Vec<String> = dir_stems(dir, subdir)
        .into_iter()
        .filter(|s| s.starts_with("exlr8-extra-") || s == "exlr8-mtp")
        .map(|s| format!("{subdir}{s}"))
        .collect();
    extras.sort();
    extras
}

/// Appends unique extra shard stems in sorted order.
pub(crate) fn merge_extras(dst: &mut Vec<String>, added: &[String]) {
    for extra in added {
        if !dst.contains(extra) {
            dst.push(extra.clone());
        }
    }
    dst.sort();
}

/// Expert layer indices present under `dir/experts`.
pub(crate) fn expert_layers(dir: &Path) -> Vec<usize> {
    let mut layers = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir.join("experts")) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(n) = name
                .strip_prefix("exlr8-layer-")
                .and_then(|s| s.strip_suffix(".index.safetensors"))
                .and_then(|s| s.parse::<usize>().ok())
            {
                layers.push(n);
            }
        }
    }
    layers
}

impl Dense {
    /// Empty dense metadata for multi-group manifests.
    pub(crate) fn empty(prefix: &str) -> Self {
        Self {
            prefix: prefix.into(),
            dense_full_names: false,
            vocab_prefix: String::new(),
            vocab: Vec::new(),
            single: None,
            extras: Vec::new(),
            plain: false,
            widths: HashMap::new(),
            experts: experts::Widths::default(),
        }
    }

    /// Prefixes `local` when per-layer dense shards store full HF names.
    pub(crate) fn layer_key(&self, layer: usize, local: &str) -> String {
        let head = format!("{}{layer}.", self.prefix);
        if self.dense_full_names && !local.starts_with(&head) {
            format!("{head}{local}")
        } else {
            local.into()
        }
    }

    /// Layer `layer`'s stored name for `local`, at its picked width.
    pub(crate) fn stored(&self, layer: usize, local: &str) -> String {
        self.layer_key(layer, &stored_width(&self.widths, layer, local))
    }
}

/// Group prefixes for `qwen3_vl`, `qwen4`, and `qwen4_moe` releases.
const QWEN3_VL: &[(&str, &str)] = &[
    ("text", "model.language_model.layers."),
    ("vision", "model.visual.blocks."),
];

/// Group prefixes for text-only `qwen4` releases.
const QWEN4_TEXT: &[(&str, &str)] = &[("text", "model.layers.")];

/// Group prefixes for `embedding_gemma2` releases.
const EG2: &[(&str, &str)] = &[
    ("text", "language_model.layers."),
    ("vision", "vision_tower.encoder.layers."),
    ("audio", "audio_tower.layers."),
];

/// Group prefixes for `qwen3_asr` releases.
const QWEN3_ASR: &[(&str, &str)] = &[
    ("text", "thinker.model.layers."),
    ("audio", "thinker.audio_tower.layers."),
];

/// Group prefixes for `nemotron_parse` releases.
const NEMOTRON_PARSE: &[(&str, &str)] = &[
    ("text", "decoder.layers."),
    ("vision", "encoder.model_encoder.radio_model.model.blocks."),
];

/// Whether `group` holds text backbone layers.
fn is_text(group: &str) -> bool {
    matches!(group, "text" | "gdn" | "attn")
}

/// Group prefixes for `fish_omni` releases.
const FISH_OMNI: &[(&str, &str)] = &[
    ("gdn", "model.language_model.layers."),
    ("attn", "model.language_model.layers."),
    ("mtp_shared", "audio_decoder_mtp_shared.layers."),
    ("mtp", "audio_decoder_mtp.layers."),
];

/// Multi-group dense layout: vocab, global, and per-group layer files.
pub(crate) struct Groups {
    dir: String,
    groups: &'static [(&'static str, &'static str)],
    vocab_prefix: String,
    vocab: Vec<(String, String)>,
    pub(crate) extras: Vec<String>,
    /// Local layer indices discovered per group, sorted.
    layers: HashMap<&'static str, Vec<usize>>,
    /// Manifest width for each text `(layer, matrix)`.
    pub(crate) widths: HashMap<(usize, String), u32>,
    /// Manifest expert widths, by layer and projection.
    pub(crate) experts: experts::Widths,
}

impl Groups {
    /// Default root layout when opening lazily before reading files.
    pub(crate) fn fallback() -> Self {
        Self {
            dir: String::new(),
            groups: EG2,
            vocab_prefix: "language_model.".into(),
            vocab: Vec::new(),
            extras: Vec::new(),
            layers: HashMap::new(),
            widths: HashMap::new(),
            experts: experts::Widths::default(),
        }
    }

    /// Reads a multi-group layout from its vocab shard metadata.
    pub(crate) fn read(f: &File, dir: &str) -> Result<Option<Self>, Error> {
        let profile = f.meta("model_profile").unwrap_or("");
        let (groups, default_prefix, default_renames): (_, &str, &[(&str, &str)]) = match profile {
            "qwen3_vl" | "qwen4" | "qwen4_moe" | "qwen4_exp" => {
                (QWEN3_VL, "model.language_model.", &[("lm_head", "lm_head")])
            }
            "fish_omni" => (
                FISH_OMNI,
                "model.language_model.",
                &[("lm_head", "lm_head")],
            ),
            "qwen4_text" | "qwen4_moe_text" | "qwen4_exp_text" => {
                (QWEN4_TEXT, "model.", &[("lm_head", "lm_head")])
            }
            "embedding_gemma2" => (EG2, "language_model.", &[]),
            "qwen3_asr" => (
                QWEN3_ASR,
                "thinker.model.",
                &[("lm_head", "thinker.lm_head")],
            ),
            "nemotron_parse" => (NEMOTRON_PARSE, "decoder.", &[]),
            "" if dir.is_empty() => (EG2, "language_model.", &[]),
            _ => return Ok(None),
        };
        let hf = f.meta("hf_names");
        let slices = f.slices();
        let has_short = slices.iter().any(|s| {
            !s.name.starts_with("model.")
                && !s.name.starts_with("lm_head.")
                && !s.name.starts_with("__pad")
        });
        let full = slices.iter().any(|s| s.name.starts_with("model."))
            || (!has_short && slices.iter().any(|s| s.name == "lm_head.weight"));
        let (vocab, vocab_prefix) = match hf {
            Some(json) => {
                let map = serde_json::from_str::<HashMap<String, String>>(json)
                    .map_err(|e| Error::DType(format!("exlr8-vocab hf_names: {e}")))?;
                (map.into_iter().collect(), String::new())
            }
            None if full => (Vec::new(), String::new()),
            None => (
                default_renames
                    .iter()
                    .map(|(a, b)| ((*a).into(), (*b).into()))
                    .collect(),
                default_prefix.into(),
            ),
        };
        Ok(Some(Self {
            dir: dir.into(),
            groups,
            vocab_prefix,
            vocab,
            extras: Vec::new(),
            layers: HashMap::new(),
            widths: HashMap::new(),
            experts: experts::Widths::default(),
        }))
    }

    /// Scans local shards for extras and per-group layer indices.
    pub(crate) fn scan_dir(&mut self, root: &Path) {
        for stem in dir_stems(root, &self.dir) {
            if stem.starts_with("exlr8-extra-") || stem == "exlr8-mtp" {
                self.extras.push(format!("{}{stem}", self.dir));
            } else if let Some((grp, n)) = stem
                .strip_prefix("exlr8-dense-")
                .and_then(|r| r.rsplit_once('-'))
                && let Ok(idx) = n.parse()
                && let Some(&(g, _)) = self.groups.iter().find(|&&(g, _)| g == grp)
            {
                self.layers.entry(g).or_default().push(idx);
            }
        }
        self.extras.sort();
        self.layers.values_mut().for_each(|v| v.sort_unstable());
    }

    /// Stem of the vocabulary shard file.
    pub(crate) fn vocab_file(&self) -> String {
        format!("{}exlr8-vocab", self.dir)
    }

    /// Prefix of the text tower's layers.
    pub(crate) fn text_prefix(&self) -> Option<&'static str> {
        self.groups
            .iter()
            .find_map(|&(g, p)| is_text(g).then_some(p))
    }

    /// Whether a text backbone layer shard exists.
    pub(crate) fn has_text(&self, layer: usize, has: impl Fn(&str) -> bool) -> bool {
        self.groups
            .iter()
            .any(|&(g, _)| is_text(g) && has(&format!("{}exlr8-dense-{g}-{layer:03}", self.dir)))
    }

    /// Rejects manifest tensor overrides targeting single-group dense shards.
    pub(crate) fn check_overrides<'a>(
        &self,
        names: impl IntoIterator<Item = &'a str>,
        source: &str,
    ) -> Result<(), Error> {
        let in_dense = self.dir == "dense/";
        let unsupported = names.into_iter().any(|n| {
            n.starts_with("dense.")
                || (!in_dense && (n.starts_with("vocab.") || n.starts_with("extra.")))
        });
        if unsupported {
            return Err(Error::Format(format!(
                "{source}: manifest overrides targeting dense/ shards are unsupported for multi-group layouts"
            )));
        }
        Ok(())
    }

    /// File holding `name`, and its stored name inside it.
    pub(crate) fn place(
        &self,
        name: &str,
        has_tensor: impl Fn(&str, &str) -> bool,
    ) -> (String, String) {
        let mut fallback = None;
        for &(group, prefix) in self.groups {
            if let Some(rest) = name.strip_prefix(prefix)
                && let Some((layer, local)) = rest.split_once('.')
                && let Ok(layer) = layer.parse::<usize>()
            {
                let file = format!("{}exlr8-dense-{group}-{layer:03}", self.dir);
                let stored = match group {
                    "text" | "gdn" | "attn" => stored_width(&self.widths, layer, local),
                    _ => local.into(),
                };
                if has_tensor(&file, &stored) {
                    return (file, stored);
                }
                fallback.get_or_insert((file, stored));
            }
        }
        if let Some(pair) = fallback {
            return pair;
        }
        for (stem, hf) in &self.vocab {
            if let Some(end) = past(name, hf) {
                return (self.vocab_file(), format!("{stem}{end}"));
            }
        }
        let vocab = self.vocab_file();
        if let Some(local) = name.strip_prefix(&self.vocab_prefix)
            && has_tensor(&vocab, local)
        {
            return (vocab, local.into());
        }
        for extra in &self.extras {
            if has_tensor(extra, name) {
                return (extra.clone(), name.into());
            }
        }
        (format!("{}exlr8-dense-global-000", self.dir), name.into())
    }

    /// Every shard in this layout, probed by `exists`.
    pub(crate) fn shards(&self, exists: impl Fn(&str) -> bool) -> Vec<Shard> {
        let mut out = vec![Shard {
            renames: self.vocab.clone(),
            ..Shard::new(self.vocab_file(), self.vocab_prefix.clone())
        }];
        for idx in 0.. {
            let file = format!("{}exlr8-dense-global-{idx:03}", self.dir);
            if !exists(&file) {
                break;
            }
            out.push(Shard::new(file, String::new()));
        }
        for extra in &self.extras {
            out.push(Shard::new(extra.clone(), String::new()));
        }
        for &(group, prefix) in self.groups {
            let push = |layer: usize| {
                let mut shard = Shard::new(
                    format!("{}exlr8-dense-{group}-{layer:03}", self.dir),
                    format!("{prefix}{layer}."),
                );
                if is_text(group) {
                    shard.picked.extend(
                        self.widths
                            .iter()
                            .filter(|&(&(at, _), _)| at == layer)
                            .map(|((_, m), &k)| (m.clone(), k)),
                    );
                }
                out.push(shard);
            };
            match self.layers.get(group) {
                Some(found) => found.iter().copied().for_each(push),
                None => (0..)
                    .take_while(|l| exists(&format!("{}exlr8-dense-{group}-{l:03}", self.dir)))
                    .for_each(push),
            }
        }
        out
    }
}

/// A shard's slices, keeping each matrix in its compact form.
pub(crate) fn offered(f: &File, shard: &Shard) -> Vec<Slice> {
    let raw = f.slices();
    let mut out = Vec::new();
    for s in &raw {
        let Some(stem) = s.name.strip_suffix(".record") else {
            continue;
        };
        let Some(matrix) = shard.matrix(stem) else {
            continue;
        };
        let name = |part: &str| shard.name(&format!("{matrix}.{part}"));
        let plain = View::plain(f);
        let r = record(plain, stem);
        let rows = r.as_ref().is_ok_and(|r| r.format == ROWS);
        let side = |s: &str| f.shape(&format!("{stem}.{s}")).filter(|_| !rows);
        let (Some(suh), Some(svh)) = (side("suh"), side("svh")) else {
            // Other formats decode to the HF weight.
            if let Ok(r) = r {
                out.push(Slice {
                    name: name("weight"),
                    shape: vec![r.out, r.inp],
                    stored: dense_stored(&r),
                });
            }
            continue;
        };
        let (inp, outp) = (suh[0], svh[0]);
        let Ok((tensor, book)) = coded(plain, &format!("{stem}.trellis")) else {
            continue;
        };
        let Some(entries) = f.shape(&tensor) else {
            continue;
        };
        let k = (entries[0] * entries[1] * 8 / (inp * outp)) as u32;
        let Some(form) = trellis::form_for(k, book) else {
            continue;
        };
        // Keep the matrix packed, its rotations beside the codes.
        let whole = trellis::turned_for(k, book).map_or(Stored::F32, Stored::Form);
        let parts = [
            ("weight", vec![outp, inp], whole),
            ("codes", vec![outp, inp], Stored::Form(form)),
            ("suh", vec![inp], Stored::F16),
            ("svh", vec![outp], Stored::F16),
        ];
        for (part, shape, stored) in parts {
            out.push(Slice {
                name: name(part),
                shape,
                stored,
            });
        }
    }
    // Each matrix's stored parts, then codebook-named codes.
    let parts = [
        "record", "checksum", "trellis", "rows", "suh", "svh", "fp8", "scale", "q4", "s4", "q2",
        "s2", "e8m0", "bf16", "fp32",
    ];
    let part = |n: &str| {
        n.rsplit_once('.').is_some_and(|(stem, end)| {
            parts.contains(&end) && f.shape(&format!("{stem}.record")).is_some()
        }) || n.contains(".trellis.")
            || n.contains(".rows.")
            || n.starts_with("__pad")
    };
    for s in raw {
        let kept = shard.plain && !s.name.starts_with("__pad");
        if kept || !part(&s.name) {
            out.push(Slice {
                name: shard.name(&s.name),
                ..s
            });
        }
    }
    out
}
