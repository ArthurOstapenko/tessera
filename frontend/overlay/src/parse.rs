//! Overlay tensor keys, grouped into one entry per module.

use crate::alpha::MetaAlpha;
use crate::names::Modules;
use crate::{EntryKind, Failure, Mode, OverlayEntry, OverlaySpec, Source};
use std::collections::{BTreeMap, HashMap};

enum Part<'a> {
    Down(Option<&'a str>),
    Up(Option<&'a str>),
    Alpha,
    Diff,
    SpectralQ,
    SpectralS,
    Replace,
}

#[derive(Default)]
struct RawEntry {
    adapter: Option<String>,
    down: Option<String>,
    up: Option<String>,
    alpha: Option<String>,
    diff: Option<String>,
    spec_q: Option<String>,
    spec_s: Option<String>,
    replace: Option<String>,
}

impl RawEntry {
    /// Each stem accepts one adapter and one tensor per part.
    fn insert(&mut self, part: Part<'_>, name: &str) -> Result<(), Failure> {
        if let Part::Down(adapter) | Part::Up(adapter) = part {
            if let Some(first) = self.down.as_ref().or(self.up.as_ref()) {
                if adapter != self.adapter.as_deref() {
                    return Err(format!("different LoRA adapters in `{first}` and `{name}`").into());
                }
            } else {
                self.adapter = adapter.map(str::to_owned);
            }
        }
        let slot = match part {
            Part::Down(_) => &mut self.down,
            Part::Up(_) => &mut self.up,
            Part::Alpha => &mut self.alpha,
            Part::Diff => &mut self.diff,
            Part::SpectralQ => &mut self.spec_q,
            Part::SpectralS => &mut self.spec_s,
            Part::Replace => &mut self.replace,
        };
        if let Some(first) = slot {
            return Err(format!("duplicate overlay tensors `{first}` and `{name}`").into());
        }
        *slot = Some(name.to_owned());
        Ok(())
    }
}

fn strip_prefix(mut name: &str) -> &str {
    let prefixes = [
        "base_model.model.",
        "transformer.",
        "diffusion_model.",
        "conditional_transformer.",
    ];
    while let Some(rest) = prefixes.iter().find_map(|p| name.strip_prefix(p)) {
        name = rest;
    }
    name
}

/// Parses PEFT adapter-named keys like `<stem>.lora_A.<adapter>.weight`.
fn peft_adapter_key(name: &str) -> Option<(&str, Part<'_>)> {
    let head = name.strip_suffix(".weight")?;
    let (prefix, adapter) = head.rsplit_once('.')?;
    if adapter.is_empty() {
        return None;
    }
    if let Some(stem) = prefix.strip_suffix(".lora_A") {
        return Some((stem, Part::Down(Some(adapter))));
    }
    if let Some(stem) = prefix.strip_suffix(".lora_B") {
        return Some((stem, Part::Up(Some(adapter))));
    }
    None
}

fn parse_suffix(name: &str, mode: Mode) -> Result<(&str, Part<'_>), Failure> {
    let unsupported = [
        ".dora_scale",
        ".lokr_",
        ".hada_",
        ".lora_B.bias",
        ".lora_up.bias",
        ".diff_b",
    ];
    for bad in unsupported {
        if name.contains(bad) {
            return Err(format!("unsupported overlay tensor `{name}`").into());
        }
    }
    let pairs = [
        (".lora_A.weight", Part::Down(None)),
        (".lora_B.weight", Part::Up(None)),
        (".lora_down.weight", Part::Down(None)),
        (".lora_up.weight", Part::Up(None)),
        (".lora.down.weight", Part::Down(None)),
        (".lora.up.weight", Part::Up(None)),
        (".alpha", Part::Alpha),
        (".diff", Part::Diff),
        (".Q", Part::SpectralQ),
        (".s", Part::SpectralS),
    ];
    for (suffix, part) in pairs {
        if let Some(stem) = name.strip_suffix(suffix) {
            return Ok((stem, part));
        }
    }
    if let Some(found) = peft_adapter_key(name) {
        return Ok(found);
    }
    if name == "Q" {
        return Ok(("", Part::SpectralQ));
    }
    if name == "s" {
        return Ok(("", Part::SpectralS));
    }
    if name.contains(".lora") {
        return Err(format!("unrecognized LoRA tensor key `{name}`").into());
    }
    if mode == Mode::Diff {
        return Ok((name.strip_suffix(".weight").unwrap_or(name), Part::Diff));
    }
    if let Some(stem) = name.strip_suffix(".weight") {
        return Ok((stem, Part::Replace));
    }
    if name.ends_with(".bias") || mode == Mode::Replace {
        return Ok((name, Part::Replace));
    }
    Err(format!("unrecognized overlay tensor key `{name}`").into())
}

fn scalar_tensor(src: &Source, name: &str) -> Result<f32, Failure> {
    if let Ok(v) = src.floats(name) {
        if v.len() == 1 {
            return Ok(v[0]);
        }
        return Err(format!("scalar tensor `{name}` has {} elements", v.len()).into());
    }
    let v = src.i64s(name)?;
    if v.len() == 1 {
        return Ok(v[0] as f32);
    }
    Err(format!("scalar tensor `{name}` has {} elements", v.len()).into())
}

fn check_mode(mode: Mode, kind: &EntryKind, stem: &str, scale: f32) -> Result<(), Failure> {
    let ok = matches!(
        (mode, kind),
        (Mode::Auto, _)
            | (
                Mode::Lora,
                EntryKind::LowRank { .. } | EntryKind::Diff { .. }
            )
            | (Mode::Spectral, EntryKind::Spectral { .. })
            | (Mode::Diff, EntryKind::Diff { .. })
            | (Mode::Replace, EntryKind::Replace { .. })
    );
    if !ok {
        return Err(format!("entry `{stem}` does not match mode={}", mode.as_str()).into());
    }
    if matches!(kind, EntryKind::Replace { .. }) && (scale - 1.0).abs() > f32::EPSILON {
        return Err(format!("replace `{stem}` does not take scale={scale}").into());
    }
    Ok(())
}

/// Parses `src` into entries, named through `modules` when given.
pub(crate) fn parse_entries(
    src: &Source,
    meta: &MetaAlpha,
    spec: &OverlaySpec,
    modules: Option<&Modules>,
) -> Result<Vec<OverlayEntry>, Failure> {
    let mut raw: HashMap<String, RawEntry> = HashMap::new();
    for slice in src.slices() {
        let (stem, part) = parse_suffix(strip_prefix(&slice.name), spec.mode)?;
        let stem = stem.strip_suffix(".weight").unwrap_or(stem);
        raw.entry(stem.to_string())
            .or_default()
            .insert(part, &slice.name)?;
    }
    let mut named = BTreeMap::new();
    for stem in raw.keys() {
        let module = match modules {
            Some(table) => table.find(stem)?,
            None => stem.clone(),
        };
        if let Some(other) = named.insert(module.clone(), stem.as_str()) {
            return Err(format!("`{other}` and `{stem}` both name `{module}`").into());
        }
    }
    let mut out = Vec::new();
    let (mut has_replace, mut has_other) = (false, false);
    for (module, stem) in named {
        let e = &raw[stem];
        let kinds = usize::from(e.spec_q.is_some())
            + usize::from(e.diff.is_some())
            + usize::from(e.down.is_some() || e.up.is_some())
            + usize::from(e.replace.is_some());
        if kinds > 1 {
            return Err(format!("ambiguous overlay tensors for `{stem}`").into());
        }
        let kind = if let Some(q_name) = &e.spec_q {
            let q_shape = src.shape(q_name).unwrap_or_default();
            if q_shape.len() != 2 || q_shape[0] == 0 || q_shape[1] == 0 {
                return Err(format!("invalid spectral Q shape for `{stem}`: {q_shape:?}").into());
            }
            let s_val = if let Some(s_name) = &e.spec_s {
                scalar_tensor(src, s_name)?
            } else {
                let s_key = if q_name == "Q" {
                    "s".to_string()
                } else {
                    format!("{}.s", q_name.strip_suffix(".Q").unwrap_or(q_name))
                };
                src.scalar(&s_key)
                    .ok_or_else(|| format!("spectral `{q_name}` missing scalar `{s_key}`"))?
                    as f32
            };
            if !s_val.is_finite() {
                return Err(format!("non-finite spectral scale for `{stem}`: {s_val}").into());
            }
            has_other = true;
            EntryKind::Spectral {
                q: q_name.clone(),
                dim: q_shape[0],
                rank: q_shape[1],
                alpha: spec.scale * (s_val - 1.0),
            }
        } else if let Some(diff_name) = &e.diff {
            let shape = src.shape(diff_name).ok_or("missing diff shape")?.to_vec();
            has_other = true;
            EntryKind::Diff {
                name: diff_name.clone(),
                shape,
                scale: spec.scale,
            }
        } else if e.down.is_some() || e.up.is_some() {
            let (Some(a), Some(b)) = (&e.down, &e.up) else {
                return Err(format!("unpaired LoRA tensors for `{stem}`").into());
            };
            let a_sh = src.shape(a).unwrap_or_default();
            let b_sh = src.shape(b).unwrap_or_default();
            if a_sh.len() != 2 || b_sh.len() != 2 || a_sh[0] == 0 || a_sh[0] != b_sh[1] {
                return Err(
                    format!("invalid LoRA shapes for `{stem}`: A={a_sh:?}, B={b_sh:?}").into(),
                );
            }
            let rank = a_sh[0];
            let alpha = match e.alpha.as_deref() {
                // Kohya and LyCORIS read a zero alpha as the rank.
                Some(name) => match scalar_tensor(src, name)? {
                    0.0 => rank as f32,
                    alpha => alpha,
                },
                None => meta.alpha_for(stem)?.unwrap_or(rank as f32),
            };
            let denom = if meta.rslora {
                (rank as f32).sqrt()
            } else {
                rank as f32
            };
            let scale = spec.scale * alpha / denom;
            if !scale.is_finite() {
                return Err(format!("non-finite LoRA scale for `{stem}`").into());
            }
            has_other = true;
            EntryKind::LowRank {
                a: a.clone(),
                b: b.clone(),
                rank,
                in_dim: a_sh[1],
                out_dim: b_sh[0],
                scale,
            }
        } else if let Some(rep) = &e.replace {
            let shape = src.shape(rep).ok_or("missing replace shape")?.to_vec();
            has_replace = true;
            EntryKind::Replace {
                name: rep.clone(),
                shape,
            }
        } else {
            continue;
        };
        check_mode(spec.mode, &kind, &module, spec.scale)?;
        out.push(OverlayEntry { stem: module, kind });
    }
    if spec.mode == Mode::Auto && has_replace && has_other {
        return Err("mixed replace and adapter tensors: set mode= explicitly".into());
    }
    Ok(out)
}
