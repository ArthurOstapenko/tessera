//! Overlay tensor keys, grouped into one entry per module.

use crate::alpha::MetaAlpha;
use crate::delta::{Adapter, Axis, Delta, Half};
use crate::names::Modules;
use crate::spec::{Block, glob_match};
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
    /// A LoKr, LoHa, DoRA or bias tensor, by role.
    Named(&'static str),
}

/// Key suffixes of LoKr, LoHa, DoRA and bias tensors.
const NAMED: [(&str, &str); 20] = [
    (".lokr_w1", "lokr_w1"),
    (".lokr_w1_a", "lokr_w1_a"),
    (".lokr_w1_b", "lokr_w1_b"),
    (".lokr_w2", "lokr_w2"),
    (".lokr_w2_a", "lokr_w2_a"),
    (".lokr_w2_b", "lokr_w2_b"),
    (".lokr_t2", "lokr_t2"),
    (".hada_w1_a", "hada_w1_a"),
    (".hada_w1_b", "hada_w1_b"),
    (".hada_w2_a", "hada_w2_a"),
    (".hada_w2_b", "hada_w2_b"),
    (".hada_t1", "hada_t1"),
    (".hada_t2", "hada_t2"),
    (".dora_scale", "magnitude"),
    (".lora_magnitude_vector", "magnitude"),
    (".lora_magnitude_vector.weight", "magnitude"),
    (".diff_b", "diff_b"),
    (".lora_B.bias", "up_bias"),
    (".lora_up.bias", "up_bias"),
    (".lora.up.bias", "up_bias"),
];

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
    named: BTreeMap<&'static str, String>,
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
            Part::Named(role) => match self.named.insert(role, name.to_owned()) {
                Some(first) => {
                    return Err(format!("duplicate overlay tensors `{first}` and `{name}`").into());
                }
                None => return Ok(()),
            },
        };
        if let Some(first) = slot {
            return Err(format!("duplicate overlay tensors `{first}` and `{name}`").into());
        }
        *slot = Some(name.to_owned());
        Ok(())
    }

    fn get(&self, role: &str) -> Option<&str> {
        self.named.get(role).map(String::as_str)
    }

    /// Whether any tensor role starts with `family`.
    fn has(&self, family: &str) -> bool {
        self.named.keys().any(|role| role.starts_with(family))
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
    for (suffix, role) in NAMED {
        if let Some(stem) = name.strip_suffix(suffix) {
            return Ok((stem, Part::Named(role)));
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
                EntryKind::LowRank { .. } | EntryKind::Diff { .. } | EntryKind::Adapter(_)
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

/// Each module's scale: the first matching block's, else `scale`.
fn block_scales(blocks: &[Block], stems: &[&str], scale: f32) -> Result<Vec<f32>, Failure> {
    let mut out = vec![scale; stems.len()];
    let mut taken = vec![false; stems.len()];
    for block in blocks {
        let (mut matched, mut claimed) = (false, false);
        for (at, stem) in stems.iter().enumerate() {
            if glob_match(&block.glob, stem) {
                matched = true;
                if !taken[at] {
                    (out[at], taken[at], claimed) = (block.scale, true, true);
                }
            }
        }
        let glob = &block.glob;
        if !matched {
            return Err(format!("block `{glob}` fits none of this LoRA's modules").into());
        }
        if !claimed {
            return Err(format!("block `{glob}` matches only modules of earlier blocks").into());
        }
    }
    Ok(out)
}

/// Alpha from the tensor, the file metadata, else the rank.
fn alpha_of(
    src: &Source,
    meta: &MetaAlpha,
    e: &RawEntry,
    stem: &str,
    rank: usize,
) -> Result<f32, Failure> {
    match e.alpha.as_deref() {
        // Kohya and LyCORIS read a zero alpha as the rank.
        Some(name) => Ok(match scalar_tensor(src, name)? {
            0.0 => rank as f32,
            alpha => alpha,
        }),
        None => Ok(meta.alpha_for(stem)?.unwrap_or(rank as f32)),
    }
}

fn shape_of<'a>(src: &'a Source, name: &str) -> Result<&'a [usize], Failure> {
    src.shape(name)
        .ok_or_else(|| format!("missing shape of `{name}`").into())
}

/// A matrix's two dimensions.
fn matrix(src: &Source, name: &str) -> Result<[usize; 2], Failure> {
    match *shape_of(src, name)? {
        [rows, cols] if rows > 0 && cols > 0 => Ok([rows, cols]),
        ref other => Err(format!("`{name}` has shape {other:?}, not a matrix").into()),
    }
}

/// A LoKr side: a whole matrix or a factor pair.
fn kron_half(src: &Source, e: &RawEntry, side: &str) -> Result<(Half, [usize; 2]), Failure> {
    let whole = e.get(&format!("lokr_{side}"));
    let a = e.get(&format!("lokr_{side}_a"));
    let b = e.get(&format!("lokr_{side}_b"));
    match (whole, a, b) {
        (Some(w), None, None) => Ok((Half::Whole(w.into()), matrix(src, w)?)),
        (None, Some(a), Some(b)) => {
            let ([rows, rank], [inner, cols]) = (matrix(src, a)?, matrix(src, b)?);
            if rank != inner {
                return Err(format!("LoKr factors `{a}` and `{b}` do not chain").into());
            }
            Ok((Half::Pair(a.into(), b.into(), rank), [rows, cols]))
        }
        _ => Err(format!("LoKr `{side}` needs `lokr_{side}` alone or both its factors").into()),
    }
}

/// A delta, its shape, and the rank alpha divides.
type Rebuilt = (Delta, [usize; 2], Option<usize>);

/// LoKr `kron(w1, w2)`. Two whole sides have no rank.
fn kron(src: &Source, e: &RawEntry, stem: &str) -> Result<Rebuilt, Failure> {
    if e.get("lokr_t2").is_some() {
        return Err(format!("LoKr `{stem}`: Tucker factors apply to convolutions only").into());
    }
    let (w1, [a, b]) = kron_half(src, e, "w1")?;
    let (w2, [c, d]) = kron_half(src, e, "w2")?;
    let rank = match (w1.rank(), w2.rank()) {
        (Some(r1), Some(r2)) if r1 != r2 => {
            return Err(format!("LoKr `{stem}` factors have ranks {r1} and {r2}").into());
        }
        (Some(r), _) | (None, Some(r)) => Some(r),
        // Two whole sides take scale 1, as LyCORIS does.
        (None, None) => None,
    };
    let (Some(rows), Some(cols)) = (a.checked_mul(c), b.checked_mul(d)) else {
        return Err(format!("LoKr `{stem}` sides [{a}, {b}] and [{c}, {d}] are too large").into());
    };
    Ok((
        Delta::Kron {
            w1,
            w2,
            d1: [a, b],
            d2: [c, d],
        },
        [rows, cols],
        rank,
    ))
}

/// LoHa `(w1_a w1_b) * (w2_a w2_b)`, element by element.
fn hadamard(src: &Source, e: &RawEntry, stem: &str) -> Result<Rebuilt, Failure> {
    if e.get("hada_t1").is_some() || e.get("hada_t2").is_some() {
        return Err(format!("LoHa `{stem}`: Tucker factors apply to convolutions only").into());
    }
    let mut names = Vec::with_capacity(4);
    for role in ["hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b"] {
        let name = e.get(role);
        names.push(name.ok_or_else(|| format!("LoHa `{stem}` is missing `{role}`"))?);
    }
    let shapes = [
        matrix(src, names[0])?,
        matrix(src, names[1])?,
        matrix(src, names[2])?,
        matrix(src, names[3])?,
    ];
    let [[out, r1], [k1, cols], [out2, r2], [k2, cols2]] = shapes;
    if r1 != k1 || r2 != k2 || out != out2 || cols != cols2 {
        return Err(format!("invalid LoHa shapes for `{stem}`: {shapes:?}").into());
    }
    let pair = |i: usize| [names[i].to_owned(), names[i + 1].to_owned()];
    let delta = Delta::Hadamard {
        w1: pair(0),
        w2: pair(2),
        ranks: [r1, r2],
    };
    Ok((delta, [out, cols], Some(r1)))
}

/// Which side a DoRA magnitude scales, from its shape.
fn magnitude_axis(src: &Source, name: &str, [out, cols]: [usize; 2]) -> Result<Axis, Failure> {
    match *shape_of(src, name)? {
        [n] | [n, 1] if n == out => Ok(Axis::Rows),
        [1, n] if n == cols => Ok(Axis::Cols),
        ref other => {
            let msg = format!("DoRA `{name}` shape {other:?} fits neither side of [{out}, {cols}]");
            Err(msg.into())
        }
    }
}

/// The bias delta of `module`, when one exists.
fn bias_entry(
    src: &Source,
    e: &RawEntry,
    module: &str,
    lora_scale: Option<f32>,
    scale: f32,
) -> Result<Option<OverlayEntry>, Failure> {
    let (name, scale) = match (e.get("diff_b"), e.get("up_bias"), lora_scale) {
        (None, None, _) => return Ok(None),
        (Some(name), None, _) => (name, scale),
        (None, Some(name), Some(lora)) => (name, lora),
        (None, Some(name), None) => {
            return Err(format!("LoRA bias `{name}` needs a plain LoRA pair").into());
        }
        (Some(a), Some(b), _) => {
            return Err(format!("two bias deltas `{a}` and `{b}`").into());
        }
    };
    let shape = shape_of(src, name)?.to_vec();
    if shape.len() != 1 {
        return Err(format!("bias delta `{name}` has shape {shape:?}").into());
    }
    let stem = format!("{module}.bias");
    let kind = EntryKind::Diff {
        name: name.into(),
        shape,
        scale,
    };
    Ok(Some(OverlayEntry { stem, kind }))
}

/// A plain LoRA pair, as a kind and its scale.
fn low_rank(
    src: &Source,
    meta: &MetaAlpha,
    e: &RawEntry,
    stem: &str,
    scale: f32,
) -> Result<(EntryKind, f32), Failure> {
    let (Some(a), Some(b)) = (&e.down, &e.up) else {
        return Err(format!("unpaired LoRA tensors for `{stem}`").into());
    };
    let a_sh = src.shape(a).unwrap_or_default();
    let b_sh = src.shape(b).unwrap_or_default();
    if a_sh.len() != 2 || b_sh.len() != 2 || a_sh[0] == 0 || a_sh[0] != b_sh[1] {
        return Err(format!("invalid LoRA shapes for `{stem}`: A={a_sh:?}, B={b_sh:?}").into());
    }
    let rank = a_sh[0];
    let alpha = alpha_of(src, meta, e, stem, rank)?;
    let denom = if meta.rslora {
        (rank as f32).sqrt()
    } else {
        rank as f32
    };
    let scale = scale * alpha / denom;
    let kind = EntryKind::LowRank {
        a: a.clone(),
        b: b.clone(),
        rank,
        in_dim: a_sh[1],
        out_dim: b_sh[0],
        scale,
    };
    Ok((kind, scale))
}

/// LoKr or LoHa with its alpha, then any DoRA magnitude.
fn lycoris(
    src: &Source,
    meta: &MetaAlpha,
    e: &RawEntry,
    stem: &str,
    scale: f32,
) -> Result<EntryKind, Failure> {
    let (delta, dims, rank) = if e.has("lokr_") {
        kron(src, e, stem)?
    } else {
        hadamard(src, e, stem)?
    };
    let scale = match rank {
        None => scale,
        Some(rank) => scale * alpha_of(src, meta, e, stem, rank)? / rank as f32,
    };
    Ok(EntryKind::Adapter(Adapter {
        delta,
        dora: None,
        dims,
        scale,
    }))
}

/// Attaches a DoRA magnitude to the factors of `kind`.
fn with_magnitude(src: &Source, kind: EntryKind, name: &str) -> Result<EntryKind, Failure> {
    let mut adapter = match kind {
        EntryKind::LowRank {
            a,
            b,
            rank,
            in_dim,
            out_dim,
            scale,
        } => Adapter {
            delta: Delta::LowRank { a, b, rank },
            dora: None,
            dims: [out_dim, in_dim],
            scale,
        },
        EntryKind::Adapter(adapter) => adapter,
        _ => return Err(format!("DoRA `{name}` needs LoRA, LoKr or LoHa factors").into()),
    };
    let axis = magnitude_axis(src, name, adapter.dims)?;
    adapter.dora = Some((name.into(), axis));
    Ok(EntryKind::Adapter(adapter))
}

/// The weight entry of one stem, before checks.
fn weight_kind(
    src: &Source,
    meta: &MetaAlpha,
    (stem, e): (&str, &RawEntry),
    scale: f32,
) -> Result<(Option<EntryKind>, Option<f32>), Failure> {
    let kinds = usize::from(e.spec_q.is_some())
        + usize::from(e.diff.is_some())
        + usize::from(e.down.is_some() || e.up.is_some())
        + usize::from(e.replace.is_some())
        + usize::from(e.has("lokr_"))
        + usize::from(e.has("hada_"));
    if kinds > 1 {
        return Err(format!("ambiguous overlay tensors for `{stem}`").into());
    }
    if let Some(q_name) = &e.spec_q {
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
        let kind = EntryKind::Spectral {
            q: q_name.clone(),
            dim: q_shape[0],
            rank: q_shape[1],
            alpha: scale * (s_val - 1.0),
        };
        return Ok((Some(kind), None));
    }
    if let Some(diff_name) = &e.diff {
        let shape = src.shape(diff_name).ok_or("missing diff shape")?.to_vec();
        let kind = EntryKind::Diff {
            name: diff_name.clone(),
            shape,
            scale,
        };
        return Ok((Some(kind), None));
    }
    if e.down.is_some() || e.up.is_some() {
        let (kind, lora) = low_rank(src, meta, e, stem, scale)?;
        return Ok((Some(kind), Some(lora)));
    }
    if e.has("lokr_") || e.has("hada_") {
        return Ok((Some(lycoris(src, meta, e, stem, scale)?), None));
    }
    if let Some(rep) = &e.replace {
        let shape = src.shape(rep).ok_or("missing replace shape")?.to_vec();
        let kind = EntryKind::Replace {
            name: rep.clone(),
            shape,
        };
        return Ok((Some(kind), None));
    }
    Ok((None, None))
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
    let stems: Vec<&str> = named.keys().map(String::as_str).collect();
    let scales = block_scales(&spec.blocks, &stems, spec.scale)?;
    let mut out = Vec::new();
    let (mut has_replace, mut has_other) = (false, false);
    for ((module, stem), scale) in named.iter().zip(scales) {
        let e = &raw[*stem];
        let (kind, lora) = weight_kind(src, meta, (stem, e), scale)?;
        let kind = match (kind, e.get("magnitude")) {
            (Some(kind), Some(name)) => Some(with_magnitude(src, kind, name)?),
            (None, Some(name)) => {
                return Err(format!("DoRA `{name}` needs LoRA, LoKr or LoHa factors").into());
            }
            (kind, None) => kind,
        };
        let dora = matches!(&kind, Some(EntryKind::Adapter(a)) if a.dora.is_some());
        if dora && e.get("up_bias").is_some() {
            return Err(format!("`{stem}`: DoRA with a LoRA bias has no reference").into());
        }
        let mut found: Vec<OverlayEntry> = kind
            .map(|kind| OverlayEntry {
                stem: module.clone(),
                kind,
            })
            .into_iter()
            .collect();
        found.extend(bias_entry(src, e, module, lora.filter(|_| !dora), scale)?);
        for entry in found {
            if entry.kind.scale().is_some_and(|s| !s.is_finite()) {
                return Err(format!("non-finite LoRA scale for `{}`", entry.stem).into());
            }
            check_mode(spec.mode, &entry.kind, &entry.stem, spec.scale)?;
            match entry.kind {
                EntryKind::Replace { .. } => has_replace = true,
                _ => has_other = true,
            }
            out.push(entry);
        }
    }
    if spec.mode == Mode::Auto && has_replace && has_other {
        return Err("mixed replace and adapter tensors: set mode= explicitly".into());
    }
    Ok(out)
}
