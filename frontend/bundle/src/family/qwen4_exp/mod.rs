//! Qwen4 (`qwen4` / `qwen4_exp`) directory loading, rules and PLE config.

#[cfg(test)]
mod qwen4_exp_test;

use crate::Weights;
use crate::arch::{Arch, Ask, Built, Spot, arch, parse_keys, push_routed_mlp, streamed};
use crate::names::Rule;
use crate::parts::{Cut, Part, from_opened};
use serde::Deserialize;
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_checkpoint::{Error as CpError, Offer, Shards, Slice, Stored};
use tessera_engine::Filed;
use tessera_engine::qwen4_exp::{Config, DenseMlp, Moe, RotatedMoe, program, stepper};
use tessera_engine::qwen35::Mixing;
use tessera_engine::{PleConfig, PleRowFormat, PleShard, PleTable};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Read<T> = std::result::Result<T, CpError>;

const LM: &str = "model.language_model";
const PLAIN: &str = "model";

/// Picks `model.language_model` for multimodal checkpoints, else `model`.
pub(crate) fn prefix_of(slices: &[Slice]) -> &'static str {
    if slices
        .iter()
        .any(|s| s.name.starts_with("model.language_model."))
    {
        LM
    } else {
        PLAIN
    }
}

fn build(ask: &Ask, is_step: bool) -> Result<Built> {
    let mut cfg = parse_config(ask.json, ask.sizes)?;
    cfg.multimodal = is_step && crate::family::qwen35::vision(ask)?.is_some();
    let offer = SplitQkvOffer::wrap(crate::offer(ask.dir, ask.manifest)?, &cfg);
    let prefix = prefix_of(&offer.slices());
    let make = |c: &Config, rotated: bool| rules_with(c, rotated, prefix);
    let traces = if cfg.is_dense() {
        [
            program::<DenseMlp>,
            stepper::<DenseMlp>,
            program::<DenseMlp>,
            stepper::<DenseMlp>,
        ]
    } else {
        [
            program::<Moe>,
            stepper::<Moe>,
            program::<RotatedMoe>,
            stepper::<RotatedMoe>,
        ]
    };
    streamed(offer, ask, is_step, cfg, |c| &mut c.stack, make, traces)
}

fn step(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, true)
}

fn forward(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, false)
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let mut cfg = parse_config(cut.json, cut.sized(256))?;
    cfg.multimodal =
        crate::family::qwen35::has_vision(&cut.dir, cut.json, cut.manifest, cut.overrides)?;
    let layers = cfg.stack.layers;
    let keys = (cfg.linear.key_heads * cfg.linear.key_dim) as usize;
    let values = (cfg.linear.value_heads * cfg.linear.value_dim) as usize;
    let probe = crate::offer(&cut.dir, cut.manifest)?;
    let prefix = prefix_of(&probe.slices());
    let make = move |c: &Config, rotated: bool| rules_with(c, rotated, prefix);
    let open = move |dir: &Path, manifest: Option<&str>| {
        Ok(SplitQkvOffer::wrap_sizes(
            crate::offer(dir, manifest)?,
            keys,
            values,
        ))
    };
    let steppers: [fn(&Config) -> _; 2] = if cfg.is_dense() {
        [stepper::<DenseMlp>, stepper::<DenseMlp>]
    } else {
        [stepper::<Moe>, stepper::<RotatedMoe>]
    };
    from_opened(cut, cfg, layers, make, steppers, open)
}

arch!(
    "qwen4_exp",
    [
        Spot::Type("qwen4_exp"),
        Spot::Type("qwen4_exp_text"),
        Spot::Type("qwen4"),
        Spot::Type("qwen4_text"),
        Spot::Type("qwen4_moe"),
        Spot::Type("qwen4_moe_text"),
        Spot::Class("Qwen4ExpForConditionalGeneration"),
        Spot::Class("Qwen4ExpForCausalLM"),
        Spot::Class("Qwen4ForConditionalGeneration"),
        Spot::Class("Qwen4ForCausalLM"),
        Spot::Class("Qwen4MoeForConditionalGeneration"),
        Spot::Class("Qwen4MoeForCausalLM"),
    ],
    step: step,
    forward: forward,
    part: part,
    ple: ple,
    vision: crate::family::qwen35::vision,
);

/// Maps Qwen4 weight paths to multimodal HF stems.
pub fn rules(c: &Config, rotated: bool) -> Vec<Rule> {
    rules_with(c, rotated, LM)
}

/// Maps Qwen4 weight paths under prefix `lm`.
pub fn rules_with(c: &Config, rotated: bool, lm: &str) -> Vec<Rule> {
    let mut rules = Vec::new();
    rules.push(("embed".into(), format!("{lm}.embed_tokens")));
    rules.push(("head".into(), "lm_head".into()));
    for (f, s) in [
        ("norm", "hc_norm"),
        ("down", "input_mix_weight_down"),
        ("up", "input_mix_weight_up"),
    ] {
        rules.push((
            format!("final_hc.{f}"),
            format!("{lm}.hyper_connection_mixer.{s}"),
        ));
    }
    for (i, kind) in c.layers.iter().enumerate() {
        let at = format!("{lm}.layers.{i}");
        if c.ple_slot(i).is_some() {
            for (f, s) in [
                ("key_proj", "key_proj"),
                ("value_proj", "value_proj"),
                ("conv", "conv1d"),
                ("norm_key", "norm_key"),
                ("norm_query", "norm_query"),
                ("norm_conv", "norm_conv"),
            ] {
                rules.push((format!("layers.{i}.ple.{f}"), format!("{at}.ple.{s}")));
            }
        }
        for (hc_f, hc_s) in [
            ("attn_hc", "attn_hyper_connection"),
            ("mlp_hc", "mlp_hyper_connection"),
        ] {
            for (f, s) in [
                ("norm", "hc_norm"),
                ("down", "input_mix_weight_down"),
                ("up", "input_mix_weight_up"),
                ("inject", "block_inject_weight"),
            ] {
                rules.push((format!("layers.{i}.{hc_f}.{f}"), format!("{at}.{hc_s}.{s}")));
            }
        }
        match kind {
            Mixing::Linear => {
                for (f, s) in [
                    ("q", "in_proj_q"),
                    ("k", "in_proj_k"),
                    ("v", "in_proj_v"),
                    ("z", "in_proj_z"),
                    ("b", "in_proj_b"),
                    ("a", "in_proj_a"),
                    ("conv_q", "conv1d_q"),
                    ("conv_k", "conv1d_k"),
                    ("conv_v", "conv1d_v"),
                    ("dt_bias", "dt_bias"),
                    ("a_log", "A_log"),
                    ("norm", "norm"),
                    ("out", "out_proj"),
                ] {
                    rules.push((
                        format!("layers.{i}.linear.{f}"),
                        format!("{at}.linear_attn.{s}"),
                    ));
                }
            }
            Mixing::Full => {
                for (f, s) in [
                    ("q", "q_proj"),
                    ("k", "k_proj"),
                    ("v", "v_proj"),
                    ("q_norm", "q_norm"),
                    ("k_norm", "k_norm"),
                    ("o", "o_proj"),
                ] {
                    rules.push((
                        format!("layers.{i}.attn.{f}"),
                        format!("{at}.self_attn.{s}"),
                    ));
                }
                if c.qsa.is_some() {
                    for (f, s) in [
                        ("qk", "index_qk_proj"),
                        ("q_norm", "q_layernorm"),
                        ("k_norm", "k_layernorm"),
                    ] {
                        rules.push((
                            format!("layers.{i}.attn.indexer.{f}"),
                            format!("{at}.self_attn.indexer.{s}"),
                        ));
                    }
                }
            }
        }
        if c.is_dense() {
            for (f, s) in [
                ("gate", "gate_proj"),
                ("up", "up_proj"),
                ("down", "down_proj"),
            ] {
                rules.push((format!("layers.{i}.mlp.{f}"), format!("{at}.mlp.{s}")));
            }
        } else {
            let mp = format!("layers.{i}.moe");
            rules.push((format!("{mp}.router"), format!("{at}.mlp.gate")));
            rules.push((
                format!("{mp}.shared.scale"),
                format!("{at}.mlp.shared_expert_gate"),
            ));
            push_routed_mlp(
                &mut rules,
                (&format!("{mp}.shared"), &format!("{at}.mlp.shared_expert")),
                (&mp, "", &format!("{at}.mlp.experts")),
                rotated,
            );
        }
    }
    rules
}

pub(crate) fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    parse_keys(json, |keys| Config::read(keys, seqs, context))
}

struct QkvPart {
    src: String,
    off: usize,
    len: usize,
    total: usize,
    row_elems: usize,
    stored: Stored,
}

impl QkvPart {
    fn range(&self, name: &str, (start, count): (usize, usize)) -> Read<(usize, usize)> {
        let ok = start.checked_add(count).is_some_and(|end| end <= self.len);
        if !ok {
            return Err(CpError::Format(format!(
                "{name} rows {start}..+{count} exceed {}",
                self.len
            )));
        }
        Ok((self.off + start, count))
    }
}

/// Splits fused `in_proj_qkv` and `conv1d` into Q, K, V.
pub(crate) struct SplitQkvOffer {
    inner: Box<dyn Offer>,
    slices: Vec<Slice>,
    parts: HashMap<String, QkvPart>,
}

impl SplitQkvOffer {
    pub(crate) fn wrap(inner: Box<dyn Offer>, c: &Config) -> Box<dyn Offer> {
        let keys = (c.linear.key_heads * c.linear.key_dim) as usize;
        let values = (c.linear.value_heads * c.linear.value_dim) as usize;
        Self::wrap_sizes(inner, keys, values)
    }

    pub(crate) fn wrap_sizes(inner: Box<dyn Offer>, keys: usize, values: usize) -> Box<dyn Offer> {
        let total = keys * 2 + values;
        let mut slices = Vec::new();
        let mut parts = HashMap::new();
        for s in inner.slices() {
            let split_kind = if s.name.ends_with(".linear_attn.in_proj_qkv.weight") {
                Some((
                    ".in_proj_qkv.weight",
                    [
                        ".in_proj_q.weight",
                        ".in_proj_k.weight",
                        ".in_proj_v.weight",
                    ],
                ))
            } else if s.name.ends_with(".linear_attn.conv1d.weight") {
                Some((
                    ".conv1d.weight",
                    [".conv1d_q.weight", ".conv1d_k.weight", ".conv1d_v.weight"],
                ))
            } else {
                None
            };
            if let Some((suffix, outs)) = split_kind
                && s.shape.first().copied() == Some(total)
            {
                let stem = &s.name[..s.name.len() - suffix.len()];
                let row_elems: usize = s.shape[1..].iter().product();
                let ranges = [(0, keys), (keys, keys), (keys * 2, values)];
                for (out_suf, (off, len)) in outs.into_iter().zip(ranges) {
                    let mut shape = s.shape.clone();
                    shape[0] = len;
                    let vname = format!("{stem}{out_suf}");
                    parts.insert(
                        vname.clone(),
                        QkvPart {
                            src: s.name.clone(),
                            off,
                            len,
                            total,
                            row_elems,
                            stored: s.stored,
                        },
                    );
                    slices.push(Slice {
                        name: vname,
                        shape,
                        stored: s.stored,
                    });
                }
            } else {
                slices.push(s);
            }
        }
        Box::new(Self {
            inner,
            slices,
            parts,
        })
    }

    fn slice_packed(&self, part: &QkvPart, first: usize, count: usize) -> Read<Vec<u8>> {
        match self.inner.packed_rows(&part.src, (first, count)) {
            Ok(rows) => return Ok(rows),
            Err(CpError::DType(_)) => {}
            Err(e) => return Err(e),
        }
        let raw = self.inner.packed(&part.src)?;
        let Stored::Form(form) = part.stored else {
            return Err(CpError::DType(format!("{} has non-form storage", part.src)));
        };
        let total_elems = part
            .total
            .checked_mul(part.row_elems)
            .ok_or_else(|| CpError::Format(format!("{} element count overflow", part.src)))?;
        let need = form.bytes(total_elems);
        if raw.len() < need {
            return Err(CpError::Format(format!(
                "{} has {} bytes, need {need}",
                part.src,
                raw.len()
            )));
        }
        form.share(&raw, [1, part.total, part.row_elems], [first, count])
            .ok_or_else(|| {
                CpError::Format(format!(
                    "{} rows {first}..+{count} cut {} blocks",
                    part.src,
                    form.name()
                ))
            })
    }
}

impl Offer for SplitQkvOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        if let Some(p) = self.parts.get(name) {
            let all = self.inner.floats(&p.src)?;
            let start = p.off.checked_mul(p.row_elems);
            let end = p
                .off
                .checked_add(p.len)
                .and_then(|r| r.checked_mul(p.row_elems));
            let (Some(start), Some(end)) = (start, end) else {
                return Err(CpError::Format(format!("{name} float slice overflow")));
            };
            if end > all.len() {
                return Err(CpError::Format(format!(
                    "{name} float slice {start}..{end} exceeds {}",
                    all.len()
                )));
            }
            return Ok(all[start..end].to_vec());
        }
        self.inner.floats(name)
    }

    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        if let Some(p) = self.parts.get(name) {
            return self.slice_packed(p, p.off, p.len);
        }
        self.inner.packed(name)
    }

    fn i64s(&self, name: &str) -> Read<Vec<i64>> {
        self.inner.i64s(name)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        if self.parts.contains_key(name) {
            return None;
        }
        self.inner.filed(name)
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if let Some(p) = self.parts.get(name) {
            let (first, count) = p.range(name, rows)?;
            return self.slice_packed(p, first, count);
        }
        self.inner.packed_rows(name, rows)
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if let Some(p) = self.parts.get(name) {
            let (first, count) = p.range(name, rows)?;
            return self.slice_packed(p, first, count);
        }
        self.inner.packed_share(name, rows)
    }

    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Read<Vec<u8>> {
        if let Some(p) = self.parts.get(name) {
            if axis == 0 {
                let (first, count) = p.range(name, range)?;
                return self.slice_packed(p, first, count);
            }
            return self.slice_packed(p, p.off, p.len);
        }
        self.inner.packed_axis(name, axis, range)
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Read<Vec<u8>> {
        if let Some(p) = self.parts.get(name) {
            return self.slice_packed(p, p.off, p.len);
        }
        self.inner.packed_axes(name, axis0, inner)
    }

    fn origin(&self) -> Option<String> {
        self.inner.origin()
    }

    fn notes(&self) -> Vec<String> {
        self.inner.notes()
    }
}

#[derive(Deserialize)]
struct PleMeta {
    dim: usize,
}

fn splitmix64(mut v: u64) -> u64 {
    v = v.wrapping_add(0x9E37_79B9_7F4A_7C15);
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

fn ple_multipliers(layer_idx: usize, seed: u64, ngram_size: usize, vocab_size: u64) -> Vec<i64> {
    let half = ((i64::MAX as u64 / vocab_size.max(1)) / 2).max(1);
    let base = seed.wrapping_add(10_007u64.wrapping_mul(layer_idx as u64));
    let mut out = Vec::with_capacity(ngram_size);
    for idx in 0..ngram_size {
        let val = base.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul((idx + 1) as u64));
        out.push((2 * (splitmix64(val) % half) + 1) as i64);
    }
    out
}

fn mod_pow(base: u64, mut exp: u64, modulus: u64) -> u64 {
    let (mut acc, mut b, m) = (1u128, u128::from(base % modulus), u128::from(modulus));
    while exp > 0 {
        if exp & 1 == 1 {
            acc = (acc * b) % m;
        }
        (b, exp) = ((b * b) % m, exp >> 1);
    }
    acc as u64
}

fn is_prime(n: u64) -> bool {
    const WITNESSES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    if n < 2 {
        return false;
    }
    for p in WITNESSES {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    let (mut d, mut s) = (n - 1, 0u32);
    while d.is_multiple_of(2) {
        (d, s) = (d >> 1, s + 1);
    }
    'next: for a in WITNESSES {
        let mut x = mod_pow(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = ((u128::from(x) * u128::from(x)) % u128::from(n)) as u64;
            if x == n - 1 {
                continue 'next;
            }
        }
        return false;
    }
    true
}

fn nth_prime_after(start: u64, n: usize) -> u64 {
    let mut cand = start.saturating_add(1);
    let mut found = 0usize;
    loop {
        if is_prime(cand) {
            found += 1;
            if found == n {
                return cand;
            }
        }
        cand = cand.checked_add(1).expect("prime search overflow");
    }
}

fn ple_vocab_sizes(layer_idx: usize, heads: usize, base: u64) -> Vec<i64> {
    let mut out = Vec::with_capacity(heads);
    if heads == 0 {
        return out;
    }
    let mut prime = nth_prime_after(base.saturating_sub(1), layer_idx * heads + 1);
    out.push(prime as i64);
    for _ in 1..heads {
        prime = nth_prime_after(prime, 1);
        out.push(prime as i64);
    }
    out
}

fn prefix_sums(sizes: &[i64]) -> Vec<i64> {
    let mut out = Vec::with_capacity(sizes.len());
    let mut total = 0i64;
    for &size in sizes {
        out.push(total);
        total += size;
    }
    out
}

fn missing_tensor(err: &(dyn Error + Send + Sync + 'static)) -> bool {
    match err.downcast_ref::<CpError>() {
        Some(CpError::Missing(_)) => true,
        Some(CpError::Io(io)) => io.kind() == std::io::ErrorKind::NotFound,
        Some(_) => false,
        None => true,
    }
}

/// Locates one on-disk PLE table from exlr8 or safetensors shards.
fn ple_table(
    dir: &Path,
    shards: &mut Option<Shards>,
    layer: u64,
    ple: &tessera_engine::qwen4_exp::Ple,
    bases: [&str; 2],
) -> Result<(PleShard, PleRowFormat, usize)> {
    let heads = ple.heads as usize;
    let stem = dir.join(format!("ple/exlr8-ple-L{layer:03}"));
    let bin = stem.with_extension("bin");
    if bin.is_file() {
        let meta = stem.with_extension("json");
        let row_dim = match std::fs::read_to_string(&meta) {
            Ok(text) => {
                serde_json::from_str::<PleMeta>(&text)
                    .map_err(|e| format!("{}: {e}", meta.display()))?
                    .dim
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => ple.dim as usize / heads.max(1),
            Err(e) => return Err(format!("{}: {e}", meta.display()).into()),
        };
        return Ok((
            PleShard::from_file(bin, 0, row_dim * 2)?,
            PleRowFormat::Bf16,
            row_dim,
        ));
    }
    let shards = match shards {
        Some(s) => s,
        None => shards.insert(Shards::open(dir)?),
    };
    let mut found = None;
    for base in bases {
        let table = format!("{base}.ngram_embedding.weight");
        if let Some((path, offset, _)) = shards.location(&table) {
            found = Some((base, table, path.to_path_buf(), offset));
            break;
        }
    }
    let Some((base, table, path, offset)) = found else {
        return Err(format!(
            "missing PLE table {} and {}.ngram_embedding.weight",
            bin.display(),
            bases[0],
        )
        .into());
    };
    let Some(&[rows, row_dim]) = shards.shape(&table) else {
        return Err(format!("missing or non-2D {table}").into());
    };
    let dtype = shards.dtype(&table).unwrap_or("");
    let format = match dtype {
        "F32" => PleRowFormat::F32,
        "BF16" => PleRowFormat::Bf16,
        "F8_E4M3" => {
            let scale_name = format!("{base}.ngram_embedding.weight_scale");
            let inv_name = format!("{base}.ngram_embedding.weight_scale_inv");
            let vals = shards
                .floats(&scale_name)
                .or_else(|_| shards.floats(&inv_name))?;
            let &s = vals
                .first()
                .ok_or_else(|| format!("empty scale for {table}"))?;
            PleRowFormat::Fp8(s)
        }
        other => return Err(format!("unsupported PLE dtype {other} for {table}").into()),
    };
    Ok((PleShard::new(path, offset, rows as u64), format, row_dim))
}

/// The config's host PLE tables and hash parameters, if any.
pub(crate) fn ple(ask: &Ask, weights: &Weights) -> Result<Option<PleConfig>> {
    let cfg = parse_config(ask.json, ask.sizes)?;
    let Some(ple) = &cfg.ple else {
        return Ok(None);
    };
    let Weights::Streamed(release) = weights else {
        return Err("PLE hash parameters need the open release".into());
    };
    let heads = ple.heads as usize;
    let mut shards = None;
    let mut tables = Vec::with_capacity(ple.layers.len());
    for (ple_idx, &layer) in ple.layers.iter().enumerate() {
        let tail = format!("layers.{layer}.ple.ple_embedding");
        let lm_base = format!("{LM}.{tail}");
        let plain_base = format!("{PLAIN}.{tail}");
        let bases = [lm_base.as_str(), plain_base.as_str()];
        let (shard, format, row_dim) = ple_table(ask.dir, &mut shards, layer, ple, bases)?;
        if row_dim * heads != ple.dim as usize {
            let dim = ple.dim;
            return Err(
                format!("PLE rows of {row_dim} over {heads} heads do not make {dim}").into(),
            );
        }
        let read_opt = |field: &str, want: usize| -> Result<Option<Vec<i64>>> {
            for base in bases {
                match release.i64s(&format!("{base}.{field}")) {
                    Ok(v) => {
                        if v.len() != want {
                            return Err(
                                format!("{field} has {} values, want {want}", v.len()).into()
                            );
                        }
                        return Ok(Some(v));
                    }
                    Err(e) if missing_tensor(&*e) => continue,
                    Err(e) => return Err(e),
                }
            }
            Ok(None)
        };
        let multipliers = match read_opt("layer_multipliers", ple.dilation as usize)? {
            Some(v) => v,
            None => ple_multipliers(ple_idx, ple.seed, ple.dilation as usize, cfg.stack.vocab),
        };
        let vocab_sizes = match read_opt("ngram_heads_vocab_sizes", heads)? {
            Some(v) => v,
            None => ple_vocab_sizes(ple_idx, heads, ple.ngram_vocab_size_base),
        };
        let offsets = match read_opt("ngram_heads_offsets", heads)? {
            Some(v) => v,
            None => prefix_sums(&vocab_sizes),
        };
        tables.push(PleTable {
            shards: vec![shard],
            format,
            multipliers,
            offsets,
            vocab_sizes,
            token_map: None,
        });
    }
    let row_dim = ple.dim as usize / heads.max(1);
    Ok(Some(PleConfig {
        tables,
        pad_token: cfg.eos_token,
        stop_at_eos: true,
        row_dim,
        cache_rows: PleConfig::DEFAULT_CACHE_ROWS,
    }))
}
