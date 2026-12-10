//! Qwen4 (`qwen4` / `qwen4_exp`) directory loading, rules and PLE config.

#[cfg(test)]
mod qwen4_exp_test;

use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_bundle_core::Weights;
use tessera_bundle_core::arch::{
    Arch, Ask, Built, Spot, mlp_shared_layers, parse_keys, push_routed_mlp, push_rules, streamed,
};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::parts::{Cut, Part, from_opened};
use tessera_checkpoint::{Error as CpError, Offer, OfferOverlay, Shards, Slice, Stored};
use tessera_engine::Filed;
use tessera_engine::qwen4_exp::{
    Config, DenseMlp, KflyMeldConfig, KflyMeldMode, Moe, RotatedMoe, program, stepper,
    stepper_host_embed,
};
use tessera_engine::qwen35::Mixing;
use tessera_engine::{PleConfig, PleRowFormat, PleShard, PleTable};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Read<T> = std::result::Result<T, CpError>;

use tessera_bundle_core::family::read_kfly_sidecar;

const LM: &str = "model.language_model";
const PLAIN: &str = "model";
const EMBED_STEMS: [&str; 2] = ["model.language_model.embed_tokens", "model.embed_tokens"];

pub(crate) fn find_host_embed_sized(
    dir: &Path,
    manifest: Option<&str>,
    user: &[Rule],
    overrides: &tessera_bundle_core::Overrides,
    (tied, vocab, hidden): (bool, u64, u64),
) -> Result<Option<PleConfig>> {
    if tied || overrides.uses_device_embed() {
        return Ok(None);
    }
    let want = [vocab as usize, hidden as usize];
    match tessera_bundle_core::family::host_embed_named(
        dir,
        manifest,
        user,
        &EMBED_STEMS,
        Some(want),
    ) {
        Ok(found) => Ok(found),
        Err(e) if matches!(e.downcast_ref::<CpError>(), Some(CpError::Missing(_))) => Ok(None),
        Err(e) => Err(e),
    }
}

fn find_host_embed(
    dir: &Path,
    manifest: Option<&str>,
    user: &[Rule],
    overrides: &tessera_bundle_core::Overrides,
    cfg: &Config,
) -> Result<Option<PleConfig>> {
    find_host_embed_sized(
        dir,
        manifest,
        user,
        overrides,
        (cfg.tied, cfg.stack.vocab, cfg.stack.hidden),
    )
}

/// Picks `model.language_model` for multimodal checkpoints, else `model`.
pub fn prefix_of(slices: &[Slice]) -> &'static str {
    match slices
        .iter()
        .any(|s| s.name.starts_with("model.language_model."))
    {
        true => LM,
        false => PLAIN,
    }
}

fn rule_maker(slices: &[Slice]) -> impl Fn(&Config, bool) -> Vec<Rule> + use<> {
    let prefix = prefix_of(slices);
    let shared = mlp_shared_layers(slices, prefix);
    move |c, rotated| rules_for(c, rotated, prefix, &shared)
}

/// Default Qwen4 KFly meld layers for sidecars naming none.
pub const KFLY_MELD_TAPS: &str = "3,11,19,27,35,39";

fn read_kfly_meld_sidecar(dir: &Path) -> Result<Option<(KflyMeldConfig, Box<dyn Offer>)>> {
    let Some(sc) = read_kfly_sidecar(dir, KFLY_MELD_TAPS)? else {
        return Ok(None);
    };
    let mode = KflyMeldMode::parse(&sc.mode)
        .ok_or_else(|| format!("unknown kfly-meld mode: {}", sc.mode))?;
    Ok(Some((
        KflyMeldConfig {
            mode,
            tap_layers: sc.tap_layers,
            head_lock: sc.head_lock,
            next_mix: sc.next_mix,
        },
        sc.offer,
    )))
}

fn build(ask: &Ask, is_step: bool) -> Result<Built> {
    let mut cfg = parse_config(ask.json, ask.sizes)?;
    cfg.multimodal = is_step && tessera_bundle_core::family::vision(ask)?.is_some();
    let base_offer = SplitQkvOffer::wrap(
        tessera_bundle_core::offer_for(ask.dir, ask.manifest, ask.overrides)?,
        &cfg,
    );
    let offer: Box<dyn Offer> = if let Some((kcfg, koffer)) = read_kfly_meld_sidecar(ask.dir)? {
        cfg.kfly_meld = Some(kcfg);
        Box::new(OfferOverlay::new(koffer, base_offer))
    } else {
        base_offer
    };
    let make = rule_maker(&offer.slices());
    let hosted =
        is_step && find_host_embed(ask.dir, ask.manifest, ask.user, ask.overrides, &cfg)?.is_some();
    let traces = match (cfg.is_dense(), hosted) {
        (true, false) => [
            program::<DenseMlp>,
            stepper::<DenseMlp>,
            program::<DenseMlp>,
            stepper::<DenseMlp>,
        ],
        (true, true) => [
            program::<DenseMlp>,
            stepper_host_embed::<DenseMlp>,
            program::<DenseMlp>,
            stepper_host_embed::<DenseMlp>,
        ],
        (false, false) => [
            program::<Moe>,
            stepper::<Moe>,
            program::<RotatedMoe>,
            stepper::<RotatedMoe>,
        ],
        (false, true) => [
            program::<Moe>,
            stepper_host_embed::<Moe>,
            program::<RotatedMoe>,
            stepper_host_embed::<RotatedMoe>,
        ],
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
        tessera_bundle_core::family::has_vision(&cut.dir, cut.json, cut.manifest, cut.overrides)?;
    let layers = cfg.stack.layers;
    let keys = (cfg.linear.key_heads * cfg.linear.key_dim) as usize;
    let values = (cfg.linear.value_heads * cfg.linear.value_dim) as usize;
    let make = rule_maker(&tessera_bundle_core::offer(&cut.dir, cut.manifest)?.slices());
    let open = move |d: &Path, m: Option<&str>| {
        Ok(SplitQkvOffer::wrap_sizes(
            tessera_bundle_core::offer(d, m)?,
            keys,
            values,
        ))
    };
    let hosted = find_host_embed(&cut.dir, cut.manifest, &[], cut.overrides, &cfg)?.is_some();
    let steppers: [fn(&Config) -> _; 2] = match (cfg.is_dense(), hosted) {
        (true, false) => [stepper::<DenseMlp>, stepper::<DenseMlp>],
        (true, true) => [
            stepper_host_embed::<DenseMlp>,
            stepper_host_embed::<DenseMlp>,
        ],
        (false, false) => [stepper::<Moe>, stepper::<RotatedMoe>],
        (false, true) => [stepper_host_embed::<Moe>, stepper_host_embed::<RotatedMoe>],
    };
    from_opened(cut, cfg, layers, make, steppers, open)
}

tessera_bundle_core::arch!(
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
    vision: tessera_bundle_core::family::vision,
);

const HC: &str = "norm=hc_norm down=input_mix_weight_down up=input_mix_weight_up";
const HC_INJ: &str =
    "norm=hc_norm down=input_mix_weight_down up=input_mix_weight_up inject=block_inject_weight";
const PLE: &str = "key_proj value_proj conv=conv1d norm_key norm_query norm_conv";
pub(crate) const LIN: &str = "q=in_proj_q k=in_proj_k v=in_proj_v z=in_proj_z b=in_proj_b a=in_proj_a conv_q=conv1d_q conv_k=conv1d_k conv_v=conv1d_v dt_bias a_log=A_log norm out=out_proj";
pub(crate) const FULL: &str = "q=q_proj k=k_proj v=v_proj q_norm k_norm o=o_proj";
const IDX: &str = "qk=index_qk_proj q_norm=q_layernorm k_norm=k_layernorm";
const MLP: &str = "gate=gate_proj up=up_proj down=down_proj";

fn push_block(
    rules: &mut Vec<Rule>,
    (dst, src): (&str, &str),
    (kind, c): (Mixing, &Config),
    (rot, plural): (bool, bool),
) {
    let pre = |d: &str| {
        if dst.is_empty() {
            d.into()
        } else {
            format!("{dst}.{d}")
        }
    };
    let mut add =
        |d: &str, s: &str, spec: &str| push_rules(rules, &pre(d), &format!("{src}.{s}"), spec);
    add("attn_hc", "attn_hyper_connection", HC_INJ);
    add("mlp_hc", "mlp_hyper_connection", HC_INJ);
    match kind {
        Mixing::Linear => add("linear", "linear_attn", LIN),
        Mixing::Full => {
            add("attn", "self_attn", FULL);
            if c.qsa.is_some() {
                add("attn.indexer", "self_attn.indexer", IDX);
            }
        }
    }
    if c.is_dense() {
        return add("mlp", "mlp", MLP);
    }
    let mp = pre("moe");
    let tag = if plural {
        "shared_experts"
    } else {
        "shared_expert"
    };
    rules.push((format!("{mp}.router"), format!("{src}.mlp.gate")));
    rules.push((
        format!("{mp}.shared.scale"),
        format!("{src}.mlp.shared_expert_gate"),
    ));
    let (sh_d, sh_s, ex) = (
        format!("{mp}.shared"),
        format!("{src}.mlp.{tag}"),
        format!("{src}.mlp.experts"),
    );
    push_routed_mlp(rules, (&sh_d, &sh_s), (&mp, "", &ex), rot);
}

/// Maps Qwen4 paths under `lm`, with plural shared layers.
pub(crate) fn rules_for(
    c: &Config,
    rotated: bool,
    lm: &str,
    mlp_shared: &HashSet<usize>,
) -> Vec<Rule> {
    let mut rules = vec![
        ("embed".into(), format!("{lm}.embed_tokens")),
        ("head".into(), "lm_head".into()),
    ];
    push_rules(
        &mut rules,
        "final_hc",
        &format!("{lm}.hyper_connection_mixer"),
        HC,
    );
    for (i, &kind) in c.layers.iter().enumerate() {
        let (dst, src) = (format!("layers.{i}"), format!("{lm}.layers.{i}"));
        if c.ple_slot(i).is_some() {
            push_rules(
                &mut rules,
                &format!("{dst}.ple"),
                &format!("{src}.ple"),
                PLE,
            );
        }
        push_block(
            &mut rules,
            (&dst, &src),
            (kind, c),
            (rotated, mlp_shared.contains(&i)),
        );
    }
    if let Some(kc) = &c.kfly_meld {
        rules.push(("kfly.h128".into(), "kfly.h128".into()));
        if kc.head_lock {
            rules.push(("kfly.head_signs".into(), "kfly.head_signs".into()));
        }
        for ti in 0..kc.tap_layers.len() {
            for field in ["in_signs", "swap_table", "sign_table"] {
                let k = format!("kfly.tap.{ti}.{field}");
                rules.push((k.clone(), k));
            }
        }
    }
    rules
}

/// Maps Qwen4 native MTP weight paths (`mtp.*`).
pub fn mtp_rules(c: &Config, rotated: bool, lm: &str, plural_shared: bool) -> Vec<Rule> {
    let mut rules = vec![("embed".into(), format!("{lm}.embed_tokens"))];
    push_rules(
        &mut rules,
        "",
        "mtp",
        "enorm=pre_fc_norm_embedding hnorm=pre_fc_norm_hidden fc_embedding fc_hidden",
    );
    push_rules(&mut rules, "final_hc", "mtp.hyper_connection_mixer", HC);
    push_block(
        &mut rules,
        ("", "mtp.layers.0"),
        (Mixing::Full, c),
        (rotated, plural_shared),
    );
    rules
}

pub fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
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
        if start.checked_add(count).is_some_and(|e| e <= self.len) {
            return Ok((self.off + start, count));
        }
        let len = self.len;
        Err(CpError::Format(format!(
            "{name} rows {start}..+{count} exceed {len}"
        )))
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
        let k = (c.linear.key_heads * c.linear.key_dim) as usize;
        let v = (c.linear.value_heads * c.linear.value_dim) as usize;
        Self::wrap_sizes(inner, k, v)
    }

    pub(crate) fn wrap_sizes(inner: Box<dyn Offer>, keys: usize, values: usize) -> Box<dyn Offer> {
        let total = keys * 2 + values;
        let (mut slices, mut parts) = (Vec::new(), HashMap::new());
        for s in inner.slices() {
            let base = s
                .name
                .strip_suffix(".linear_attn.in_proj_qkv.weight")
                .map(|p| format!("{p}.linear_attn.in_proj_"))
                .or_else(|| {
                    s.name
                        .strip_suffix(".linear_attn.conv1d.weight")
                        .map(|p| format!("{p}.linear_attn.conv1d_"))
                });
            let Some(pre) = base.filter(|_| s.shape.first() == Some(&total)) else {
                slices.push(s);
                continue;
            };
            let row_elems: usize = s.shape[1..].iter().product();
            for (tag, (off, len)) in
                ["q", "k", "v"]
                    .into_iter()
                    .zip([(0, keys), (keys, keys), (keys * 2, values)])
            {
                let mut shape = s.shape.clone();
                shape[0] = len;
                let name = format!("{pre}{tag}.weight");
                let p = QkvPart {
                    src: s.name.clone(),
                    off,
                    len,
                    total,
                    row_elems,
                    stored: s.stored,
                };
                parts.insert(name.clone(), p);
                slices.push(Slice {
                    name,
                    shape,
                    stored: s.stored,
                });
            }
        }
        Box::new(Self {
            inner,
            slices,
            parts,
        })
    }

    fn slice_packed(&self, p: &QkvPart, first: usize, count: usize) -> Read<Vec<u8>> {
        match self.inner.packed_rows(&p.src, (first, count)) {
            Ok(rows) => return Ok(rows),
            Err(CpError::DType(_)) => {}
            Err(e) => return Err(e),
        }
        let (raw, src) = (self.inner.packed(&p.src)?, p.src.as_str());
        let Stored::Form(form) = p.stored else {
            return Err(CpError::DType(format!("{src} has non-form storage")));
        };
        let elems = p
            .total
            .checked_mul(p.row_elems)
            .ok_or_else(|| CpError::Format(format!("{src} element count overflow")))?;
        let (need, have) = (form.bytes(elems), raw.len());
        if have < need {
            return Err(CpError::Format(format!(
                "{src} has {have} bytes, need {need}"
            )));
        }
        let fname = form.name();
        form.share(&raw, [1, p.total, p.row_elems], [first, count])
            .ok_or_else(|| {
                CpError::Format(format!("{src} rows {first}..+{count} cut {fname} blocks"))
            })
    }
}

impl Offer for SplitQkvOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }
    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.inner.mixed_widths(name)
    }
    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        let Some(p) = self.parts.get(name) else {
            return self.inner.floats(name);
        };
        let all = self.inner.floats(&p.src)?;
        let start = p.off.checked_mul(p.row_elems);
        let end = p
            .off
            .checked_add(p.len)
            .and_then(|r| r.checked_mul(p.row_elems));
        let (Some(start), Some(end)) = (start, end) else {
            return Err(CpError::Format(format!("{name} float slice overflow")));
        };
        let n = all.len();
        if end > n {
            return Err(CpError::Format(format!(
                "{name} float slice {start}..{end} exceeds {n}"
            )));
        }
        Ok(all[start..end].to_vec())
    }
    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<f32>> {
        if self.parts.contains_key(name) {
            return Err(CpError::DType(format!(
                "{name} cannot be read in float rows"
            )));
        }
        self.inner.float_rows(name, rows)
    }
    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        match self.parts.get(name) {
            Some(p) => self.slice_packed(p, p.off, p.len),
            None => self.inner.packed(name),
        }
    }
    fn i64s(&self, name: &str) -> Read<Vec<i64>> {
        self.inner.i64s(name)
    }
    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        (!self.parts.contains_key(name))
            .then(|| self.inner.filed(name))
            .flatten()
    }
    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        match self.parts.get(name) {
            Some(p) => {
                let (first, count) = p.range(name, rows)?;
                self.slice_packed(p, first, count)
            }
            None => self.inner.packed_rows(name, rows),
        }
    }
    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if self.parts.contains_key(name) {
            self.packed_rows(name, rows)
        } else {
            self.inner.packed_share(name, rows)
        }
    }
    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Read<Vec<u8>> {
        match self.parts.get(name) {
            Some(_) if axis == 0 => self.packed_rows(name, range),
            Some(p) => self.slice_packed(p, p.off, p.len),
            None => self.inner.packed_axis(name, axis, range),
        }
    }
    fn packed_axes(
        &self,
        name: &str,
        a0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Read<Vec<u8>> {
        match self.parts.get(name) {
            Some(p) => self.slice_packed(p, p.off, p.len),
            None => self.inner.packed_axes(name, a0, inner),
        }
    }
    fn origin(&self) -> Option<String> {
        self.inner.origin()
    }
    fn notes(&self) -> Vec<String> {
        self.inner.notes()
    }
    fn max_readers(&self) -> usize {
        self.inner.max_readers()
    }
}

#[derive(Deserialize)]
struct PleMeta {
    dim: usize,
    dtype: Option<String>,
    row_bytes: Option<usize>,
    scale: Option<f32>,
}

fn ple_format(meta: &PleMeta) -> Result<(PleRowFormat, usize)> {
    let dim = meta.dim;
    if dim == 0 {
        return Err("PLE dim must be positive".into());
    }
    let check_fixed = |min: usize, label: &str| -> Result<()> {
        if let Some(rb) = meta.row_bytes
            && rb != min
        {
            return Err(format!("PLE {label} row_bytes {rb} != {min}").into());
        }
        Ok(())
    };
    let check_stride = |min: usize, label: &str| -> Result<usize> {
        let stride = meta.row_bytes.unwrap_or(min);
        if stride < min {
            return Err(format!("PLE {label} row_bytes {stride} < {min}").into());
        }
        Ok(stride)
    };
    let fmt = match meta.dtype.as_deref().unwrap_or("bf16") {
        "bf16" => {
            check_fixed(dim * 2, "bf16")?;
            PleRowFormat::Bf16
        }
        "fp8" => {
            check_fixed(dim, "fp8")?;
            let sc = meta
                .scale
                .filter(|s| s.is_finite() && *s > 0.0)
                .ok_or("PLE fp8 requires finite positive scale")?;
            PleRowFormat::Fp8(sc)
        }
        "fp8_row" => PleRowFormat::Fp8RowScale {
            stride: check_stride(dim + 2, "fp8_row")?,
        },
        "nf4_row" => {
            if !dim.is_multiple_of(2) {
                return Err(format!("PLE nf4_row dim {dim} must be even").into());
            }
            PleRowFormat::Nf4RowScale {
                stride: check_stride(dim / 2 + 2, "nf4_row")?,
            }
        }
        other => return Err(format!("unknown PLE dtype {other}").into()),
    };
    Ok((fmt, dim))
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
    (0..ngram_size)
        .map(|i| {
            let val = base.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul((i + 1) as u64));
            (2 * (splitmix64(val) % half) + 1) as i64
        })
        .collect()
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
    const W: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    if n < 2 || W.iter().any(|&p| n != p && n.is_multiple_of(p)) {
        return false;
    }
    if W.contains(&n) {
        return true;
    }
    let s = (n - 1).trailing_zeros();
    let d = (n - 1) >> s;
    'next: for a in W {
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
    (start.saturating_add(1)..)
        .filter(|&c| is_prime(c))
        .nth(n - 1)
        .expect("prime search overflow")
}

fn ple_vocab_sizes(layer_idx: usize, heads: usize, base: u64) -> Vec<i64> {
    let mut prime = base.saturating_sub(1);
    (0..heads)
        .map(|h| {
            prime = nth_prime_after(prime, if h == 0 { layer_idx * heads + 1 } else { 1 });
            prime as i64
        })
        .collect()
}

fn prefix_sums(sizes: &[i64]) -> Vec<i64> {
    sizes
        .iter()
        .scan(0i64, |total, &s| {
            let p = *total;
            *total += s;
            Some(p)
        })
        .collect()
}

fn missing_tensor(err: &(dyn Error + Send + Sync + 'static)) -> bool {
    match err.downcast_ref::<CpError>() {
        Some(CpError::Missing(_)) | None => true,
        Some(CpError::Io(io)) => io.kind() == std::io::ErrorKind::NotFound,
        Some(_) => false,
    }
}

fn split_ngram_parts(json: &str) -> Result<Option<usize>> {
    let v: serde_json::Value = serde_json::from_str(json)?;
    let raw = v
        .pointer("/text_config/split_ngram_parts")
        .or_else(|| v.get("split_ngram_parts"));
    match raw {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(val) => Ok(Some(
            val.as_u64()
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("invalid split_ngram_parts: {val}"))? as usize,
        )),
    }
}

fn read_scale(shards: &Shards, stem: &str) -> Result<Option<f32>> {
    for suffix in ["weight_scale", "weight_scale_inv"] {
        let name = format!("{stem}.{suffix}");
        if shards.shape(&name).is_some() {
            let vals = shards.floats(&name)?;
            let &[s] = vals.as_slice() else {
                return Err(format!("non-scalar FP8 scale {name}").into());
            };
            if !s.is_finite() {
                return Err(format!("non-finite FP8 scale {name}").into());
            }
            return Ok(Some(s));
        }
    }
    Ok(None)
}

fn load_ple_shards(
    shards: &Shards,
    base: &str,
    entries: &[(Option<usize>, String)],
) -> Result<(Vec<PleShard>, PleRowFormat, usize)> {
    let dt0 = shards.dtype(&entries[0].1).unwrap_or("");
    let parent_sc = match dt0 == "F8_E4M3" {
        true => read_scale(shards, &format!("{base}.ngram_embedding"))?,
        false => None,
    };
    let mut format = match dt0 {
        "F32" => PleRowFormat::F32,
        "BF16" => PleRowFormat::Bf16,
        "F8_E4M3" => PleRowFormat::Fp8(parent_sc.unwrap_or(0.0)),
        other => return Err(format!("unsupported PLE dtype {other} for {}", entries[0].1).into()),
    };
    let (mut out, mut row_dim) = (Vec::with_capacity(entries.len()), 0usize);
    for (idx, name) in entries {
        let Some(&[rows, dim]) = shards.shape(name) else {
            return Err(format!("missing or non-2D {name}").into());
        };
        if rows == 0 || dim == 0 {
            return Err(format!("empty PLE shard {name}").into());
        }
        if row_dim != 0 && dim != row_dim {
            return Err(format!("PLE shard {name} width {dim} != {row_dim}").into());
        }
        row_dim = dim;
        if shards.dtype(name).unwrap_or("") != dt0 {
            return Err(format!("PLE shard {name} dtype mismatch ({dt0})").into());
        }
        let (path, offset, _) = shards
            .location(name)
            .ok_or_else(|| format!("missing location for {name}"))?;
        let mut shard = PleShard::new(path.to_path_buf(), offset, rows as u64);
        if dt0 == "F8_E4M3" && parent_sc.is_none() {
            let i = idx.ok_or_else(|| format!("missing FP8 scale for {name}"))?;
            let sc = read_scale(shards, &format!("{base}.ngram_embedding.shard_{i}"))?
                .ok_or_else(|| format!("missing FP8 scale for {name}"))?;
            if i == 0 {
                format = PleRowFormat::Fp8(sc);
            }
            shard = shard.with_fp8_scale(sc);
        }
        out.push(shard);
    }
    Ok((out, format, row_dim))
}

fn find_sharded(
    names: &[String],
    base: &str,
    split_parts: Option<usize>,
) -> Result<Vec<(Option<usize>, String)>> {
    let prefix = format!("{base}.ngram_embedding.shard_");
    let mut found: Vec<(usize, String)> = Vec::new();
    for name in names {
        if let Some(mid) = name
            .strip_prefix(&prefix)
            .and_then(|s| s.strip_suffix(".weight"))
        {
            let ok = mid.bytes().all(|b| b.is_ascii_digit());
            let idx = ok
                .then(|| mid.parse::<usize>().ok())
                .flatten()
                .ok_or_else(|| format!("invalid PLE shard index in {name}"))?;
            found.push((idx, name.clone()));
        }
    }
    found.sort_by_key(|(idx, _)| *idx);
    if let Some((want, (_, name))) = found.iter().enumerate().find(|(w, (i, _))| i != w) {
        return Err(format!("non-contiguous PLE shard {name} (want {want})").into());
    }
    if let Some(w) = split_parts.filter(|&w| !found.is_empty() && found.len() != w) {
        let n = found.len();
        return Err(format!("found {n} PLE shards for {base}, want {w}").into());
    }
    Ok(found.into_iter().map(|(i, n)| (Some(i), n)).collect())
}

/// Locates one on-disk PLE table from exlr8 or safetensors shards.
fn ple_table(
    dir: &Path,
    opened: &mut Option<(Shards, Vec<String>)>,
    layer: u64,
    ple: &tessera_engine::qwen4_exp::Ple,
    bases: [&str; 2],
    split_parts: Option<usize>,
) -> Result<(Vec<PleShard>, PleRowFormat, usize)> {
    let stem = dir.join(format!("ple/exlr8-ple-L{layer:03}"));
    let bin = stem.with_extension("bin");
    if bin.is_file() {
        let meta = stem.with_extension("json");
        let md = meta.display();
        let (format, row_dim) = match std::fs::read_to_string(&meta) {
            Ok(t) => {
                let parsed =
                    serde_json::from_str::<PleMeta>(&t).map_err(|e| format!("{md}: {e}"))?;
                ple_format(&parsed).map_err(|e| format!("{md}: {e}"))?
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (
                PleRowFormat::Bf16,
                ple.dim as usize / (ple.heads as usize).max(1),
            ),
            Err(e) => return Err(format!("{md}: {e}").into()),
        };
        let sh = PleShard::from_file(bin, 0, format.disk_bytes(row_dim))?;
        return Ok((vec![sh], format, row_dim));
    }
    let (shards, names) = match opened {
        Some(pair) => pair,
        None => {
            let s = Shards::open(dir)?;
            let n = s.slices().into_iter().map(|sl| sl.name).collect();
            opened.insert((s, n))
        }
    };
    for base in bases {
        let single = format!("{base}.ngram_embedding.weight");
        if shards.location(&single).is_some() {
            return load_ple_shards(shards, base, &[(None, single)]);
        }
        let list = find_sharded(names, base, split_parts)?;
        if !list.is_empty() {
            return load_ple_shards(shards, base, &list);
        }
    }
    let (bd, b0) = (bin.display(), bases[0]);
    Err(format!("missing PLE table {bd} and {b0}.ngram_embedding").into())
}

/// Host PLE tables and optional host token embeddings.
pub(crate) fn ple(ask: &Ask, weights: &Weights) -> Result<Option<PleConfig>> {
    let cfg = parse_config(ask.json, ask.sizes)?;
    let embed_cfg = find_host_embed(ask.dir, ask.manifest, ask.user, ask.overrides, &cfg)?;
    let Some(ple) = &cfg.ple else {
        return Ok(embed_cfg);
    };
    let Weights::Streamed(release) = weights else {
        return Err("PLE hash parameters need the open release".into());
    };
    let (split_parts, heads, dil) = (
        split_ngram_parts(ask.json)?,
        ple.heads as usize,
        ple.dilation as usize,
    );
    let (mut opened, mut tables) = (
        None,
        Vec::with_capacity(ple.layers.len() + usize::from(embed_cfg.is_some())),
    );
    for (ple_idx, &layer) in ple.layers.iter().enumerate() {
        let tail = format!("layers.{layer}.ple.ple_embedding");
        let (lm_base, plain_base) = (format!("{LM}.{tail}"), format!("{PLAIN}.{tail}"));
        let bases = [lm_base.as_str(), plain_base.as_str()];
        let (shards, format, row_dim) =
            ple_table(ask.dir, &mut opened, layer, ple, bases, split_parts)?;
        if row_dim * heads != ple.dim as usize {
            let dim = ple.dim;
            return Err(
                format!("PLE rows of {row_dim} over {heads} heads do not make {dim}").into(),
            );
        }
        let read_opt = |field: &str, want: usize| -> Result<Option<Vec<i64>>> {
            for base in bases {
                match release.i64s(&format!("{base}.{field}")) {
                    Ok(v) if v.len() == want => return Ok(Some(v)),
                    Ok(v) => {
                        return Err(format!("{field} has {} values, want {want}", v.len()).into());
                    }
                    Err(e) if missing_tensor(&*e) => continue,
                    Err(e) => return Err(e),
                }
            }
            Ok(None)
        };
        let multipliers = read_opt("layer_multipliers", dil)?
            .unwrap_or_else(|| ple_multipliers(ple_idx, ple.seed, dil, cfg.stack.vocab));
        let vocab_sizes = read_opt("ngram_heads_vocab_sizes", heads)?
            .unwrap_or_else(|| ple_vocab_sizes(ple_idx, heads, ple.ngram_vocab_size_base));
        let offsets =
            read_opt("ngram_heads_offsets", heads)?.unwrap_or_else(|| prefix_sums(&vocab_sizes));
        tables.push(PleTable {
            shards,
            format,
            multipliers,
            offsets,
            vocab_sizes,
            token_map: None,
            row_dim: None,
            cache_rows: None,
            trellis: None,
        });
    }
    if let Some(mut emb) = embed_cfg {
        let mut table = emb.tables.remove(0);
        table.row_dim = Some(emb.row_dim);
        table.cache_rows = Some(emb.cache_rows);
        tables.push(table);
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
