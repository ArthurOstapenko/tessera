//! Tencent Hy4-flash (`hy_v4_flash`) directory loading and weight rules.

#[cfg(test)]
mod hy4_test;

use crate::arch::{
    Arch, Ask, Built, Spot, arch, open_streamed, parse_keys, push_routed_mlp, push_rules, streamed,
};
use crate::names::Rule;
use crate::parts::{Cut, Part, from_streamed};
use crate::{DecoderVision, LoadedVision, Weights};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::error::Error;
use tessera_engine::Linear;
use tessera_engine::hy4::{
    Config, KflyMeldConfig, KflyMeldMode, PlainLatent, RotatedLatent, VisionConfig, program,
    stepper, vision_program,
};
use tessera_engine::{PleConfig, PleRowFormat, PleShard, PleTable};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

arch!(
    "hy4",
    [
        Spot::Type("hy_v4_flash"),
        Spot::Class("HYV4FlashForCausalLM"),
        Spot::Class("HYV4FlashForConditionalGeneration"),
    ],
    step: step,
    forward: forward,
    part: part,
    ple: ple,
    vision: vision,
);

const MLP: [(&str, &str); 3] = [
    ("gate", "gate_proj"),
    ("up", "up_proj"),
    ("down", "down_proj"),
];

const VISION_SIDECARS: [&str; 2] = ["dense/vision-bf16.safetensors", "vision-bf16.safetensors"];
const VISION_PATCH: &str = "vit.embeddings.patch_embedding.weight";

fn vision_offer(
    dir: &std::path::Path,
    manifest: Option<&str>,
    overrides: &crate::Overrides,
) -> Result<Option<crate::family::VisionOffer>> {
    crate::family::vision_offer(dir, manifest, overrides, &VISION_SIDECARS, VISION_PATCH)
}

const KFLY_MELD_SIDECARS: [&str; 2] = ["dense/kfly-meld.safetensors", "kfly-meld.safetensors"];

struct KflyOfferOverlay {
    top: Box<dyn tessera_checkpoint::Offer>,
    base: Box<dyn tessera_checkpoint::Offer>,
    top_names: std::collections::HashSet<String>,
}

impl KflyOfferOverlay {
    fn new(
        top: Box<dyn tessera_checkpoint::Offer>,
        base: Box<dyn tessera_checkpoint::Offer>,
    ) -> Self {
        let top_names = top.slices().into_iter().map(|s| s.name).collect();
        Self {
            top,
            base,
            top_names,
        }
    }

    fn pick(&self, name: &str) -> &dyn tessera_checkpoint::Offer {
        if self.top_names.contains(name) {
            self.top.as_ref()
        } else {
            self.base.as_ref()
        }
    }
}

impl tessera_checkpoint::Offer for KflyOfferOverlay {
    fn slices(&self) -> Vec<tessera_checkpoint::Slice> {
        let mut out = self.base.slices();
        out.extend(self.top.slices());
        out
    }
    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.pick(name).mixed_widths(name)
    }
    fn floats(&self, name: &str) -> std::result::Result<Vec<f32>, tessera_checkpoint::Error> {
        self.pick(name).floats(name)
    }
    fn packed(&self, name: &str) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        self.pick(name).packed(name)
    }
    fn i64s(&self, name: &str) -> std::result::Result<Vec<i64>, tessera_checkpoint::Error> {
        self.pick(name).i64s(name)
    }
    fn filed(&self, name: &str) -> Option<std::sync::Arc<dyn tessera_engine::Filed>> {
        self.pick(name).filed(name)
    }
    fn packed_rows(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        self.pick(name).packed_rows(name, rows)
    }
    fn packed_share(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        self.pick(name).packed_share(name, rows)
    }
    fn packed_axis(
        &self,
        name: &str,
        axis: u32,
        range: (usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        self.pick(name).packed_axis(name, axis, range)
    }
    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        self.pick(name).packed_axes(name, axis0, inner)
    }
    fn origin(&self) -> Option<String> {
        self.base.origin()
    }
    fn notes(&self) -> Vec<String> {
        self.base.notes()
    }
}

fn read_kfly_meld_sidecar(
    dir: &std::path::Path,
) -> Result<Option<(KflyMeldConfig, Box<dyn tessera_checkpoint::Offer>)>> {
    use std::io::Read;
    for rel in KFLY_MELD_SIDECARS {
        let p = dir.join(rel);
        if !p.is_file() {
            continue;
        }
        let mut f = std::fs::File::open(&p)?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_buf = vec![0u8; hdr_len];
        f.read_exact(&mut hdr_buf)?;
        let v: serde_json::Value = serde_json::from_slice(&hdr_buf)?;
        let meta = v
            .get("__metadata__")
            .ok_or("kfly-meld missing __metadata__")?;
        let mode_str = meta
            .get("mode")
            .and_then(|x| x.as_str())
            .ok_or("kfly-meld missing mode")?;
        let mode = KflyMeldMode::parse(mode_str)
            .ok_or_else(|| format!("unknown kfly-meld mode: {mode_str}"))?;
        let tap_layers: Vec<u64> = meta
            .get("tap_layers")
            .and_then(|x| x.as_str())
            .unwrap_or("25,29,33,37,41")
            .split(',')
            .filter_map(|s| s.trim().parse::<u64>().ok())
            .collect();
        let offer = tessera_checkpoint::open(&p, None)?;
        return Ok(Some((KflyMeldConfig { mode, tap_layers }, offer)));
    }
    Ok(None)
}

fn build(ask: &Ask, is_step: bool) -> Result<Built> {
    let mut cfg = parse_config(ask.json, ask.sizes)?;
    if is_step && vision_offer(ask.dir, ask.manifest, ask.overrides)?.is_some() {
        cfg.multimodal = true;
    }
    if is_step
        && !ask.taps.is_empty()
        && let Some((kcfg, koffer)) = read_kfly_meld_sidecar(ask.dir)?
    {
        cfg.kfly_meld = Some(kcfg);
        let base_offer = crate::offer(ask.dir, ask.manifest)?;
        let merged: Box<dyn tessera_checkpoint::Offer> =
            Box::new(KflyOfferOverlay::new(koffer, base_offer));
        return streamed(
            merged,
            ask,
            is_step,
            cfg,
            |c| &mut c.stack,
            rules,
            [
                program::<PlainLatent>,
                stepper::<PlainLatent>,
                program::<RotatedLatent>,
                stepper::<RotatedLatent>,
            ],
        );
    }
    open_streamed(
        ask,
        is_step,
        cfg,
        |c| &mut c.stack,
        rules,
        [
            program::<PlainLatent>,
            stepper::<PlainLatent>,
            program::<RotatedLatent>,
            stepper::<RotatedLatent>,
        ],
    )
}

fn step(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, true)
}

fn forward(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, false)
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let mut cfg = parse_config(cut.json, cut.sized(256))?;
    if vision_offer(&cut.dir, cut.manifest, cut.overrides)?.is_some() {
        cfg.multimodal = true;
    }
    let layers = cfg.stack.layers;
    from_streamed(
        cut,
        cfg,
        layers,
        rules,
        [stepper::<PlainLatent>, stepper::<RotatedLatent>],
    )
}

pub(crate) fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    parse_keys(json, |keys| Config::read(keys, seqs, context))
}

/// Maps traced Hy4-flash weights to checkpoint tensor names.
pub fn rules(c: &Config, rotated: bool) -> Vec<Rule> {
    let mut rules = vec![
        ("embed".into(), "model.embed_tokens".into()),
        ("norm".into(), "model.norm".into()),
        ("hc_head.fn_w".into(), "model.hc_head.hc_head_fn".into()),
        ("hc_head.base".into(), "model.hc_head.hc_head_base".into()),
        ("hc_head.scale".into(), "model.hc_head.hc_head_scale".into()),
    ];
    if !c.tied {
        rules.push(("head".into(), "lm_head".into()));
    }
    if let Some(kc) = &c.kfly_meld {
        rules.push(("kfly.h128".into(), "kfly.h128".into()));
        rules.push(("kfly.hid_in_signs".into(), "kfly.hid_in_signs".into()));
        rules.push(("kfly.hid_keep_table".into(), "kfly.hid_keep_table".into()));
        rules.push(("kfly.hid_swap_table".into(), "kfly.hid_swap_table".into()));
        rules.push(("kfly.hid_sign_table".into(), "kfly.hid_sign_table".into()));
        for ti in 0..kc.tap_layers.len() {
            rules.push((
                format!("kfly.kv.{ti}.in_signs"),
                format!("kfly.kv.{ti}.in_signs"),
            ));
            rules.push((
                format!("kfly.kv.{ti}.keep_table"),
                format!("kfly.kv.{ti}.keep_table"),
            ));
            rules.push((
                format!("kfly.kv.{ti}.swap_table"),
                format!("kfly.kv.{ti}.swap_table"),
            ));
            rules.push((
                format!("kfly.kv.{ti}.sign_table"),
                format!("kfly.kv.{ti}.sign_table"),
            ));
        }
    }
    let (mut di, mut si, mut mi) = (0usize, 0usize, 0usize);
    for l in 0..c.stack.layers as usize {
        let at = format!("model.layers.{l}");
        push_rules(
            &mut rules,
            &format!("attn_hc.{l}"),
            &format!("{at}.hc_attn_layer.hc_pre"),
            "fn_w=hc_fn base=hc_base scale=hc_scale",
        );
        push_rules(
            &mut rules,
            &format!("mlp_hc.{l}"),
            &format!("{at}.hc_mlp_layer.hc_pre"),
            "fn_w=hc_fn base=hc_base scale=hc_scale",
        );
        if let Some(slot) = c.engram_slot(l) {
            let (ep, src) = (format!("engram.{slot}"), format!("{at}.engram_layer"));
            push_rules(
                &mut rules,
                &ep,
                &src,
                "head_norms=lookup_per_head_norms.{} val_w=value_proj val_b=value_proj.bias pre_gamma=unified_pre_gamma",
            );
            for hc in 0..c.hc_mult as usize {
                for (f, s) in [
                    ("key_w", "key_projs"),
                    ("norm_key", "norm_key"),
                    ("norm_query", "norm_query"),
                    ("hc_scales", "unified_per_hc_scales"),
                ] {
                    rules.push((format!("{ep}.{f}.{hc}"), format!("{src}.{s}.{hc}")));
                }
                rules.push((
                    format!("{ep}.key_b.{hc}"),
                    format!("{src}.key_projs.{hc}.bias"),
                ));
            }
        }
        let ap = if c.swa_pattern[l] {
            let p = format!("swa.{si}");
            si += 1;
            p
        } else {
            if c.index.is_some() {
                const IDX: &str = "q_proj=query_projection head_w=head_weight_projection tk_proj=token_key_projection tk_norm=token_key_norm kv_proj=key_value_projection kg_proj=key_gate_projection ape=intra_group_ape k_norm=key_norm";
                push_rules(
                    &mut rules,
                    &format!("indexers.{di}"),
                    &format!("{at}.self_attn.compressed_indexer"),
                    IDX,
                );
            }
            let p = format!("dsa.{di}");
            di += 1;
            p
        };
        rules.push((format!("{ap}.input_norm"), format!("{at}.input_layernorm")));
        const ATTN: &str = "q_a=q_a_proj q_norm=q_a_layernorm q_b=q_b_proj kv_a=kv_a_proj_with_mqa kv_norm=kv_a_layernorm kv_b=kv_b_proj linear_gate o=o_proj post_proj_norm sinks=learnable_sink_param";
        push_rules(&mut rules, &ap, &format!("{at}.self_attn"), ATTN);
        if (l as u64) < c.dense_layers {
            let dp = format!("dense.{l}");
            rules.push((
                format!("{dp}.post_attn_norm"),
                format!("{at}.post_attention_layernorm"),
            ));
            rules.push((
                format!("{dp}.post_fc2_norm"),
                format!("{at}.mlp.post_fc2_norm"),
            ));
            for (f, s) in MLP {
                rules.push((format!("{dp}.mlp.{f}"), format!("{at}.mlp.{s}")));
            }
        } else {
            let mp = format!("moe.{mi}");
            mi += 1;
            const MOE_HEAD: &str = "post_attn_norm=post_attention_layernorm router=mlp.gate router_bias=mlp.gate.e_score_correction_bias routed_down=mlp.routed_expert_down_proj routed_up=mlp.routed_expert_up_proj combine_norm=mlp.combine_output_norm";
            push_rules(&mut rules, &mp, &at, MOE_HEAD);
            push_routed_mlp(
                &mut rules,
                (&format!("{mp}.shared"), &format!("{at}.mlp.shared_experts")),
                (&format!("{mp}.routed"), "ex_", &format!("{at}.mlp.experts")),
                rotated,
            );
        }
    }
    rules
}

/// Exact NumPy `SeedSequence` + `PCG64` (XSL-RR) odd hash multipliers.
pub(crate) fn pcg64_odd_multipliers(seed: u64, count: usize, vocab_size: i64) -> Vec<i64> {
    fn hashmix(mut value: u32, hash_const: &mut u32) -> u32 {
        value ^= *hash_const;
        *hash_const = hash_const.wrapping_mul(0x931e_8875);
        value = value.wrapping_mul(*hash_const);
        value ^ (value >> 16)
    }
    fn mix(x: u32, y: u32) -> u32 {
        let r = 0xca01_f9dd_u32
            .wrapping_mul(x)
            .wrapping_sub(0x4973_f715_u32.wrapping_mul(y));
        r ^ (r >> 16)
    }
    let ent = [seed as u32, (seed >> 32) as u32];
    let n_ent = if ent[1] != 0 { 2 } else { 1 };
    let mut pool = [0u32; 4];
    let mut hc = 0x43b0_d7e5_u32;
    for (i, slot) in pool.iter_mut().enumerate() {
        *slot = hashmix(if i < n_ent { ent[i] } else { 0 }, &mut hc);
    }
    for i in 0..4 {
        for j in 0..4 {
            if i != j {
                let mixed = hashmix(pool[i], &mut hc);
                pool[j] = mix(pool[j], mixed);
            }
        }
    }
    let mut words = [0u32; 8];
    let mut hc2 = 0x8b51_f9dd_u32;
    for (i, w) in words.iter_mut().enumerate() {
        let mut v = pool[i % 4] ^ hc2;
        hc2 = hc2.wrapping_mul(0x58f3_8ded);
        v = v.wrapping_mul(hc2);
        *w = v ^ (v >> 16);
    }
    let w64 = |k: usize| u64::from(words[2 * k]) | (u64::from(words[2 * k + 1]) << 32);
    let init_state = (u128::from(w64(0)) << 64) | u128::from(w64(1));
    let init_seq = (u128::from(w64(2)) << 64) | u128::from(w64(3));
    const MULT: u128 = (2_549_297_995_355_413_924_u128 << 64) | 4_865_540_595_714_422_341_u128;
    let inc = (init_seq << 1) | 1;
    let mut state = 0u128.wrapping_mul(MULT).wrapping_add(inc);
    state = state.wrapping_add(init_state);
    state = state.wrapping_mul(MULT).wrapping_add(inc);

    let mut next_u64 = || -> u64 {
        state = state.wrapping_mul(MULT).wrapping_add(inc);
        let x = ((state >> 64) as u64) ^ (state as u64);
        x.rotate_right((state >> 122) as u32)
    };
    let half_bound = (i64::MAX / vocab_size.max(1) / 2).max(1) as u64;
    let rng = half_bound - 1;
    let span = u128::from(rng) + 1;
    let thresh = (0u64.wrapping_sub(rng + 1)) % (rng + 1);
    (0..count)
        .map(|_| {
            let mut m = u128::from(next_u64()) * span;
            if (m as u64) < rng {
                while (m as u64) < thresh {
                    m = u128::from(next_u64()) * span;
                }
            }
            ((m >> 64) as i64) * 2 + 1
        })
        .collect()
}

#[derive(Deserialize)]
struct EngramMeta {
    #[serde(default)]
    engram_layer_ids: Vec<u64>,
    #[serde(default)]
    engram_layer_head_vocab_sizes: BTreeMap<String, Vec<Vec<i64>>>,
    #[serde(default = "default_max_ngram")]
    engram_max_ngram_size: usize,
    #[serde(default = "default_pad_id")]
    engram_pad_id: i32,
    #[serde(default)]
    engram_seed: u64,
}

fn default_max_ngram() -> usize {
    3
}

fn default_pad_id() -> i32 {
    120_002
}

/// Builds the 4-layer on-disk Engram PLE configuration for Hy4-flash.
pub(crate) fn ple(ask: &Ask, weights: &Weights) -> Result<Option<PleConfig>> {
    let cfg = parse_config(ask.json, ask.sizes)?;
    let Some(eng) = &cfg.engram else {
        return Ok(None);
    };
    let root: serde_json::Value = serde_json::from_str(ask.json)?;
    let section = root.get("text_config").unwrap_or(&root);
    let meta: EngramMeta = serde_json::from_value(section.clone())?;
    let Weights::Streamed(release) = weights else {
        return Err("Hy4 Engram lookup tables need the open release".into());
    };
    let row_dim = eng.head_dim as usize;
    let stride = (row_dim + 2).next_multiple_of(128);
    let mut tables = Vec::with_capacity(eng.layers.len());

    for (&layer_idx, &layer_id) in eng.layers.iter().zip(&meta.engram_layer_ids) {
        let key = layer_id.to_string();
        let groups = meta
            .engram_layer_head_vocab_sizes
            .get(&key)
            .ok_or_else(|| format!("missing engram_layer_head_vocab_sizes[{key}]"))?;
        let vocab_sizes: Vec<i64> = groups.iter().flatten().copied().collect();
        if vocab_sizes.len() != eng.heads as usize {
            return Err(format!(
                "engram layer {layer_id}: {} head vocab sizes, want {}",
                vocab_sizes.len(),
                eng.heads
            )
            .into());
        }
        let mut offsets = Vec::with_capacity(vocab_sizes.len());
        let mut total_rows = 0i64;
        for &v in &vocab_sizes {
            offsets.push(total_rows);
            total_rows += v;
        }
        let lut_name = format!("model.layers.{layer_idx}.engram_layer.lookup_table");
        let lut_raw = release.i64s(&lut_name)?;
        let mut max_id = 0i64;
        let token_map: Vec<i32> = lut_raw
            .into_iter()
            .map(|v| {
                max_id = max_id.max(v);
                v as i32
            })
            .collect();
        let compressed_vocab = max_id + 1;
        let multipliers = pcg64_odd_multipliers(
            meta.engram_seed + 10_007 * layer_id,
            meta.engram_max_ngram_size,
            compressed_vocab,
        );
        let path = ask
            .dir
            .join(format!("engram/exlr8-engram-L{layer_idx:03}.bin"));
        let expect_bytes = total_rows as u64 * stride as u64;
        let got_bytes = std::fs::metadata(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len();
        if got_bytes != expect_bytes {
            return Err(format!(
                "{}: size {got_bytes} != expected {expect_bytes}",
                path.display()
            )
            .into());
        }
        tables.push(PleTable {
            shards: vec![PleShard::new(path, 0, total_rows as u64)],
            format: PleRowFormat::Fp8RowScale { stride },
            multipliers,
            offsets,
            vocab_sizes,
            token_map: Some(token_map),
        });
    }

    Ok(Some(PleConfig {
        tables,
        pad_token: meta.engram_pad_id,
        stop_at_eos: false,
        row_dim,
        cache_rows: PleConfig::DEFAULT_CACHE_ROWS,
    }))
}

fn vision_rules(depth: u64) -> Vec<Rule> {
    let mut r = vec![
        ("patch_proj".into(), "vit.embeddings.patch_embedding".into()),
        (
            "patch_bias".into(),
            "vit.embeddings.patch_embedding.bias".into(),
        ),
        (
            "pos_embed".into(),
            "vit.embeddings.position_embedding".into(),
        ),
        ("perceive.norm".into(), "vit.perceive.norm".into()),
        ("perceive.fc1".into(), "vit.perceive.proj.0".into()),
        (
            "perceive.fc1_bias".into(),
            "vit.perceive.proj.0.bias".into(),
        ),
        ("perceive.fc2".into(), "vit.perceive.proj.2".into()),
        (
            "perceive.fc2_bias".into(),
            "vit.perceive.proj.2.bias".into(),
        ),
    ];
    const VIT: &str = "ln1=input_layernorm ln1_bias=input_layernorm.bias q=self_attn.q_proj q_bias=self_attn.q_proj.bias k=self_attn.k_proj k_bias=self_attn.k_proj.bias v=self_attn.v_proj v_bias=self_attn.v_proj.bias o=self_attn.o_proj o_bias=self_attn.o_proj.bias ln2=post_attention_layernorm ln2_bias=post_attention_layernorm.bias fc1=mlp.dense_h_to_4h fc1_bias=mlp.dense_h_to_4h.bias fc2=mlp.dense_4h_to_h fc2_bias=mlp.dense_4h_to_h.bias";
    for l in 0..depth {
        push_rules(
            &mut r,
            &format!("layers.{l}"),
            &format!("vit.layers.{l}"),
            VIT,
        );
    }
    r
}

/// Describes the Hy4-flash vision tower when present in the checkpoint.
pub(crate) fn vision(ask: &Ask) -> Result<Option<DecoderVision>> {
    const MAX_MERGED: u64 = 4_096;
    let Some(vcfg) = parse_keys(ask.json, |k| VisionConfig::read(k, MAX_MERGED))? else {
        return Ok(None);
    };
    let Some((vision_path, _)) = vision_offer(ask.dir, ask.manifest, ask.overrides)? else {
        return Ok(None);
    };
    let root: serde_json::Value = serde_json::from_str(ask.json)?;
    let image_token = root["image_token_id"].as_u64().unwrap_or(120_120) as u32;
    Ok(Some(DecoderVision {
        kind: "hy4",
        dir: ask.dir.to_path_buf(),
        vision_path,
        manifest: ask.manifest.map(str::to_string),
        json: ask.json.to_string(),
        pos_grid: vcfg.pos_grid() as usize,
        min_pixels: 4_096,
        max_pixels: 4_194_304,
        image_token,
        max_merged: MAX_MERGED as usize,
    }))
}

crate::vision!("hy4", load_vision);

/// Loads Hy4-flash vision weights and `image_newline` on worker.
pub(crate) fn load_vision(vis: &DecoderVision) -> Result<LoadedVision> {
    let vcfg = parse_keys(&vis.json, |k| VisionConfig::read(k, vis.max_merged as u64))?
        .ok_or("missing vision_config in config.json")?;
    let graph = vision_program::<Linear>(&vcfg);
    let rules = vision_rules(vcfg.depth);
    let (mut loaded, offer) = crate::family::pull_vision(
        vis,
        &VISION_SIDECARS,
        VISION_PATCH,
        graph,
        vcfg.depth,
        &rules,
    )?;
    loaded.newline = offer.floats("vit.perceive.image_newline").ok();
    Ok(loaded)
}
