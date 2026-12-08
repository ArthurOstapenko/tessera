//! Dual-AR backbone and codebook-MTP tower runner for Fish Audio Drama-3.

use super::sample::{FrameSampling, RasRing, sample_main_ras, sample_residual};
use super::sliced::{ArcOffer, SlicedHeadOffer};
use super::{parse_config, rules_for};
use crate::family::qwen4_exp::{SplitQkvOffer, prefix_of};
use std::error::Error;
use std::f32::consts::FRAC_1_SQRT_2;
use std::path::Path;
use std::sync::Arc;
use tessera_bundle_core::arch::{mlp_shared_layers, push_rules};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::{numbered, pins};
use tessera_checkpoint::{Offer, Stored};
use tessera_engine::drama3::{
    Config, TowerConfig, tower_residual_stepper, tower_shared_stepper, tts_stepper,
    tts_stepper_rotated,
};
use tessera_engine::shared::PlainExperts;
use tessera_engine::storage::Form;
use tessera_engine::{Graph, Recipe, Role, Settings, StepRunner, Tensor, Wants, trim_heap};
use tessera_tokenize::hf::Hf;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const ROW_WIDTH: usize = 11;
const PREFILL_CHUNK: usize = 128;

const TOWER_LAYER_MAP: &str = "\
    enorm=enorm hnorm=hnorm eh_proj=eh_proj \
    attn_norm=transformer_layer.attention_norm \
    wqkv=transformer_layer.attention.wqkv \
    q_norm=transformer_layer.attention.q_norm \
    k_norm=transformer_layer.attention.k_norm \
    wo=transformer_layer.attention.wo \
    ffn_norm=transformer_layer.ffn_norm \
    w1=transformer_layer.feed_forward.w1 \
    w2=transformer_layer.feed_forward.w2 \
    w3=transformer_layer.feed_forward.w3 \
    final_ln=final_layernorm";

/// Static Drama-3 tokenizer and codebook metadata.
#[derive(Clone, Debug)]
pub struct Drama3Meta {
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub semantic_start_id: u32,
    pub semantic_end_id: u32,
    pub num_codebooks: usize,
    pub vocab_size: usize,
}

enum HostRows {
    Packed {
        form: &'static dyn Form,
        bytes: Vec<u8>,
        row_bytes: usize,
        rows: usize,
        cols: usize,
    },
    Floats {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
}

impl HostRows {
    fn load(offer: &dyn Offer, name: &str) -> Result<Self> {
        let slices = offer.slices();
        let Some(s) = slices.iter().find(|s| s.name == name) else {
            return Err(format!("{name}: missing host embedding table").into());
        };
        if s.shape.len() != 2 {
            return Err(format!("{name}: expected 2D table, got {:?}", s.shape).into());
        }
        let (rows, cols) = (s.shape[0], s.shape[1]);
        if let Stored::Form(form) = s.stored
            && cols.is_multiple_of(form.block())
        {
            let row_bytes = form.bytes(cols);
            let bytes = offer.packed(name)?;
            if bytes.len() == rows * row_bytes {
                return Ok(Self::Packed {
                    form,
                    bytes,
                    row_bytes,
                    rows,
                    cols,
                });
            }
        }
        let data = offer.floats(name)?;
        Ok(Self::Floats { data, rows, cols })
    }

    fn unpack_row(&self, row: usize) -> Vec<f32> {
        match self {
            Self::Packed {
                form,
                bytes,
                row_bytes,
                rows,
                ..
            } => {
                let r = row.min(rows.saturating_sub(1));
                form.unpack_all(&bytes[r * row_bytes..(r + 1) * row_bytes])
            }
            Self::Floats { data, rows, cols } => {
                let r = row.min(rows.saturating_sub(1));
                data[r * cols..(r + 1) * cols].to_vec()
            }
        }
    }

    fn cols(&self) -> usize {
        match self {
            Self::Packed { cols, .. } | Self::Floats { cols, .. } => *cols,
        }
    }
}

#[derive(Clone)]
struct SlotState {
    active: bool,
    pos: usize,
    frame_idx: u32,
    sampling: FrameSampling,
    ras: RasRing,
    last_row: [i32; ROW_WIDTH],
    last_hidden: Vec<f32>,
    last_logits: Vec<f32>,
}

impl SlotState {
    fn empty(hidden: usize, head_rows: usize) -> Self {
        Self {
            active: false,
            pos: 0,
            frame_idx: 0,
            sampling: FrameSampling::default(),
            ras: RasRing::default(),
            last_row: [0; ROW_WIDTH],
            last_hidden: vec![0.0; hidden],
            last_logits: vec![0.0; head_rows],
        }
    }
}

pub(crate) fn shared_tower_rules(layers: u64) -> Vec<Rule> {
    let mut rules = Vec::new();
    for i in 0..layers {
        let (dst, src) = (
            format!("layers.{i}"),
            format!("audio_decoder_mtp_shared.layers.{i}"),
        );
        rules.push((format!("{dst}.embed"), format!("{src}.semantic_embedding")));
        push_rules(&mut rules, &dst, &src, TOWER_LAYER_MAP);
    }
    rules
}

pub(crate) fn residual_tower_rules(layer: usize) -> Vec<Rule> {
    let src = format!("audio_decoder_mtp.layers.{layer}");
    let mut rules = vec![
        ("embed".into(), format!("{src}.codebook_embedding")),
        ("head".into(), format!("audio_decoder_mtp.heads.{layer}")),
    ];
    push_rules(&mut rules, "", &src, TOWER_LAYER_MAP);
    rules
}

fn open_step_runner(
    graph: Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[Rule],
    max_model_len: usize,
    settings: &Settings,
) -> Result<StepRunner> {
    let p = pins(&graph, offer, layers, &[rules])?;
    let recipe = Recipe {
        pins: p,
        ..Recipe::default()
    };
    let mut runner = StepRunner::open(graph.clone(), max_model_len, &recipe, settings)?;
    numbered(&graph, offer, &[rules], &|_| None, &mut |at, w| {
        runner.load_one(at, &w)?;
        Ok(())
    })?;
    trim_heap();
    Ok(runner)
}

/// Multi-slot Drama-3 Dual-AR backbone and 13-layer codebook tower runner.
pub struct Drama3Runner {
    cfg: Config,
    meta: Drama3Meta,
    tokenizer: Hf,
    cand_ids: Vec<u32>,
    embed_tokens: HostRows,
    codebook_emb: HostRows,
    backbone: StepRunner,
    shared: StepRunner,
    residuals: Vec<StepRunner>,
    slots: Vec<SlotState>,
    max_context: usize,
}

impl Drama3Runner {
    /// Opens Drama-3 backbone, 4 shared layers, and 9 residual layers.
    pub fn open(
        dir: &Path,
        manifest: Option<&str>,
        max_slots: usize,
        max_model_len: usize,
        settings: &Settings,
    ) -> Result<Self> {
        let json = std::fs::read_to_string(dir.join("config.json"))?;
        let cfg = parse_config(&json, [max_slots as u64, max_model_len as u64])?;
        let tokenizer = Hf::open_dir(dir)?;
        let raw: Arc<dyn Offer> = Arc::from(tessera_bundle_core::offer(dir, manifest)?);
        Self::from_parts(cfg, tokenizer, raw, max_slots, max_model_len, settings)
    }

    pub(crate) fn from_parts(
        cfg: Config,
        tokenizer: Hf,
        raw: Arc<dyn Offer>,
        max_slots: usize,
        max_model_len: usize,
        settings: &Settings,
    ) -> Result<Self> {
        let slices = raw.slices();
        let lm = prefix_of(&slices);
        let mlp_shared = mlp_shared_layers(&slices, lm);
        let rotated = slices.iter().any(|s| s.name.ends_with(".signs_in"));

        let embed_tokens = HostRows::load(&*raw, &format!("{lm}.embed_tokens.weight"))?;
        let codebook_emb = HostRows::load(&*raw, "audio_decoder.codebook_embeddings.weight")?;
        let cand_ids = cfg.special.main_candidates();
        let head_rows = cfg.special.main_head_rows() as usize;

        let keys = (cfg.linear.key_heads * cfg.linear.key_dim) as usize;
        let values = (cfg.linear.value_heads * cfg.linear.value_dim) as usize;
        let split = SplitQkvOffer::wrap_sizes(Box::new(ArcOffer(Arc::clone(&raw))), keys, values);
        let bb_offer = SlicedHeadOffer::wrap(split, "lm_head.weight", &cand_ids, head_rows)?;
        let bb_graph = if rotated {
            tts_stepper_rotated(&cfg)
        } else {
            tts_stepper::<PlainExperts>(&cfg)
        };
        let bb_rules = rules_for(&cfg, rotated, lm, &mlp_shared, true);
        let backbone = open_step_runner(
            bb_graph,
            &*bb_offer,
            cfg.stack.layers,
            &bb_rules,
            max_model_len,
            settings,
        )?;

        let sh_graph = tower_shared_stepper(&cfg.tower, max_slots as u64, max_model_len as u64);
        let sh_rules = shared_tower_rules(cfg.tower.shared_layers);
        let shared = open_step_runner(
            sh_graph,
            &*raw,
            cfg.tower.shared_layers,
            &sh_rules,
            max_model_len,
            settings,
        )?;

        let n_res = cfg.tower.residual_layers as usize;
        let mut residuals = Vec::with_capacity(n_res);
        for r in 0..n_res {
            let head_name = format!("audio_decoder_mtp.heads.{r}.weight");
            let r_offer = SlicedHeadOffer::wrap_prefix(
                Box::new(ArcOffer(Arc::clone(&raw))),
                &head_name,
                cfg.tower.residual_vocab as usize,
            )?;
            let r_graph =
                tower_residual_stepper(&cfg.tower, max_slots as u64, max_model_len as u64);
            let r_rules = residual_tower_rules(r);
            residuals.push(open_step_runner(
                r_graph,
                &*r_offer,
                1,
                &r_rules,
                max_model_len,
                settings,
            )?);
        }

        let meta = Drama3Meta {
            eos_token_id: cfg.special.eos,
            pad_token_id: cfg.special.pad,
            semantic_start_id: cfg.special.semantic_start,
            semantic_end_id: cfg.special.semantic_end,
            num_codebooks: cfg.tower.num_codebooks as usize,
            vocab_size: cfg.stack.vocab as usize,
        };
        let hidden = cfg.stack.hidden as usize;
        let slots = vec![SlotState::empty(hidden, head_rows); max_slots];
        Ok(Self {
            cfg,
            meta,
            tokenizer,
            cand_ids,
            embed_tokens,
            codebook_emb,
            backbone,
            shared,
            residuals,
            slots,
            max_context: max_model_len,
        })
    }

    /// Static model token and codebook metadata.
    pub fn meta(&self) -> &Drama3Meta {
        &self.meta
    }

    /// Hugging Face tokenizer loaded from the model directory.
    pub fn tokenizer(&self) -> &Hf {
        &self.tokenizer
    }

    /// Marks `slot` inactive without clearing other slots.
    pub fn deactivate_slot(&mut self, slot: usize) {
        if let Some(st) = self.slots.get_mut(slot) {
            st.active = false;
        }
    }

    fn backbone_embed_rows(&self, rows: &[&[i32]]) -> Tensor {
        let h = self.embed_tokens.cols();
        let cb_vocab = self.cfg.tower.vocab as usize;
        let mut out = Vec::with_capacity(rows.len() * h);
        for row in rows {
            let main = row[0].max(0) as usize;
            let mut v = self.embed_tokens.unpack_row(main);
            if self.cfg.special.is_semantic(main as u32) {
                let c1 = row[2].clamp(0, cb_vocab as i32 - 1) as usize;
                let cb = self.codebook_emb.unpack_row(cb_vocab + c1);
                for (dst, src) in v.iter_mut().zip(&cb) {
                    *dst = (*dst + *src) * FRAC_1_SQRT_2;
                }
            }
            out.extend_from_slice(&v);
        }
        Tensor::f32(vec![rows.len(), h], out)
    }

    fn unseen_sum_rows(&self, prev_rows: &[&[i32]]) -> Tensor {
        let TowerConfig {
            hidden,
            vocab,
            vq_backbone_codebooks,
            num_codebooks,
            ..
        } = self.cfg.tower;
        let (h, cb_vocab) = (hidden as usize, vocab as usize);
        let first_cb = (1 + vq_backbone_codebooks) as usize;
        let end_cb = num_codebooks as usize;
        let mut out = vec![0.0f32; prev_rows.len() * h];
        for (m, row) in prev_rows.iter().enumerate() {
            let main = row[0];
            if main < 0 || !self.cfg.special.is_semantic(main as u32) {
                continue;
            }
            let dst = &mut out[m * h..(m + 1) * h];
            for cb in first_cb..end_cb {
                let code = row[1 + cb].clamp(0, cb_vocab as i32 - 1) as usize;
                let emb = self.codebook_emb.unpack_row(cb * cb_vocab + code);
                for (a, b) in dst.iter_mut().zip(&emb) {
                    *a += *b;
                }
            }
        }
        Tensor::f32(vec![prev_rows.len(), h], out)
    }

    /// Prefills backbone `0..T` and tower `0..T-1`, caching Frame-0 state.
    pub fn prefill_slot(
        &mut self,
        slot: usize,
        rows_flat: &[i32],
        num_rows: usize,
        sampling: &FrameSampling,
    ) -> Result<()> {
        if slot >= self.slots.len() {
            return Err(format!("slot {slot} out of range {}", self.slots.len()).into());
        }
        if num_rows == 0 || num_rows > self.max_context {
            return Err(format!("invalid prompt rows {num_rows}").into());
        }
        if rows_flat.len() < num_rows * ROW_WIDTH {
            return Err("rows_flat shorter than num_rows * 11".into());
        }
        let cb_max = self.cfg.tower.vocab as i32 - 1;
        let bb_taps = Wants::role(self.backbone.graph(), 0, Role::Taps);
        let paired_total = num_rows - 1;
        let mut start = 0;
        while start < paired_total {
            let end = (start + PREFILL_CHUNK).min(paired_total);
            let len = end - start;
            let in_refs: Vec<&[i32]> = (start..end)
                .map(|r| &rows_flat[r * ROW_WIDTH..(r + 1) * ROW_WIDTH])
                .collect();
            let nxt_refs: Vec<&[i32]> = (start + 1..end + 1)
                .map(|r| &rows_flat[r * ROW_WIDTH..(r + 1) * ROW_WIDTH])
                .collect();
            let ple = self.backbone_embed_rows(&in_refs);
            let pos = Tensor::u32(vec![len], (start as u32..end as u32).collect());
            let sl = Tensor::u32(vec![len], vec![slot as u32; len]);
            let bb_out = self.backbone.run_step(
                0,
                &[ple, pos.clone(), sl.clone()],
                len,
                end - 1,
                1,
                bb_taps,
            )?;
            let unseen = self.unseen_sum_rows(&in_refs);
            let is_sem_vals: Vec<f32> = nxt_refs
                .iter()
                .map(|r| {
                    if r[0] >= 0 && self.cfg.special.is_semantic(r[0] as u32) {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            let is_sem = Tensor::f32(vec![len, 1], is_sem_vals);
            let c0: Vec<u32> = nxt_refs
                .iter()
                .map(|r| r[1].clamp(0, cb_max) as u32)
                .collect();
            let mut h_cur = self.shared.run_step(
                0,
                &[
                    bb_out[0].clone(),
                    Tensor::u32(vec![len], c0),
                    unseen,
                    is_sem.clone(),
                    pos.clone(),
                    sl.clone(),
                ],
                len,
                end - 1,
                1,
                Wants::ALL,
            )?[0]
                .clone();
            let n_res = self.residuals.len();
            for r in 0..n_res {
                let codes: Vec<u32> = nxt_refs
                    .iter()
                    .map(|row| row[1 + r].clamp(0, cb_max) as u32)
                    .collect();
                let wants = if r + 1 == n_res {
                    Wants::NONE
                } else {
                    Wants::role(self.residuals[r].graph(), 0, Role::Taps)
                };
                let res_out = self.residuals[r].run_step(
                    0,
                    &[
                        h_cur,
                        Tensor::u32(vec![len], codes),
                        is_sem.clone(),
                        pos.clone(),
                        sl.clone(),
                    ],
                    len,
                    end - 1,
                    1,
                    wants,
                )?;
                if r + 1 < n_res {
                    h_cur = res_out[0].clone();
                } else {
                    break;
                }
            }
            start = end;
        }

        let last_idx = num_rows - 1;
        let last_slice = &rows_flat[last_idx * ROW_WIDTH..(last_idx + 1) * ROW_WIDTH];
        let ple = self.backbone_embed_rows(&[last_slice]);
        let pos = Tensor::u32(vec![1], vec![last_idx as u32]);
        let sl = Tensor::u32(vec![1], vec![slot as u32]);
        let out = self
            .backbone
            .run_step(0, &[ple, pos, sl], 1, last_idx, 1, Wants::ALL)?;

        let st = &mut self.slots[slot];
        st.active = true;
        st.pos = last_idx;
        st.frame_idx = 0;
        st.sampling = *sampling;
        st.ras.init_from_prompt(rows_flat, num_rows, ROW_WIDTH);
        st.last_row.copy_from_slice(last_slice);
        st.last_hidden = out[0].floats()?.to_vec();
        st.last_logits = out[1].floats()?.to_vec();
        Ok(())
    }

    /// Samples main tokens and runs the tower on active slots.
    pub fn step_tower(&mut self, slots: &[usize]) -> Result<Vec<[i32; ROW_WIDTH]>> {
        let mut results = vec![[0i32; ROW_WIDTH]; slots.len()];
        let mut live: Vec<(usize, usize, i32)> = Vec::with_capacity(slots.len());
        let vocab = self.cfg.tower.vocab;
        for (out_i, &s) in slots.iter().enumerate() {
            let st = &mut self.slots[s];
            if !st.active {
                results[out_i][0] = self.cfg.special.eos as i32;
                continue;
            }
            let (tok, c0, is_sem) = sample_main_ras(
                &st.last_logits,
                &self.cand_ids,
                &mut st.ras,
                &st.sampling,
                st.frame_idx,
                &self.cfg.special,
                vocab,
            );
            results[out_i][0] = tok;
            results[out_i][1] = c0;
            if !is_sem || tok == self.cfg.special.eos as i32 {
                st.active = false;
            } else {
                live.push((out_i, s, c0));
            }
        }
        if live.is_empty() {
            return Ok(results);
        }

        let m = live.len();
        let h = self.cfg.stack.hidden as usize;
        let mut h_flat = Vec::with_capacity(m * h);
        let mut c0_vec = Vec::with_capacity(m);
        let mut pos_vec = Vec::with_capacity(m);
        let mut sl_vec = Vec::with_capacity(m);
        let mut prev_rows = Vec::with_capacity(m);
        for &(_, s, c0) in &live {
            let st = &self.slots[s];
            h_flat.extend_from_slice(&st.last_hidden);
            c0_vec.push(c0 as u32);
            pos_vec.push(st.pos as u32);
            sl_vec.push(s as u32);
            prev_rows.push(&st.last_row[..]);
        }
        let furthest = pos_vec.iter().copied().max().unwrap_or(0) as usize;
        let unseen = self.unseen_sum_rows(&prev_rows);
        let is_sem = Tensor::f32(vec![m, 1], vec![1.0; m]);
        let pos_t = Tensor::u32(vec![m], pos_vec);
        let sl_t = Tensor::u32(vec![m], sl_vec);

        let mut h_cur = self.shared.run_step(
            0,
            &[
                Tensor::f32(vec![m, h], h_flat),
                Tensor::u32(vec![m], c0_vec.clone()),
                unseen,
                is_sem.clone(),
                pos_t.clone(),
                sl_t.clone(),
            ],
            m,
            furthest,
            m,
            Wants::ALL,
        )?[0]
            .clone();

        let res_vocab = self.cfg.tower.residual_vocab as usize;
        let mut prev_codes = c0_vec;
        for r in 0..self.residuals.len() {
            let res_out = self.residuals[r].run_step(
                0,
                &[
                    h_cur,
                    Tensor::u32(vec![m], prev_codes.clone()),
                    is_sem.clone(),
                    pos_t.clone(),
                    sl_t.clone(),
                ],
                m,
                furthest,
                m,
                Wants::ALL,
            )?;
            h_cur = res_out[0].clone();
            let logits = res_out[1].floats()?;
            for (row_i, &(out_i, s, _)) in live.iter().enumerate() {
                let st = &self.slots[s];
                let row = &logits[row_i * res_vocab..(row_i + 1) * res_vocab];
                let code = sample_residual(row, &st.sampling, st.frame_idx, (r + 1) as u32);
                results[out_i][2 + r] = code;
                prev_codes[row_i] = code as u32;
            }
        }

        for &(out_i, s, _) in &live {
            let st = &mut self.slots[s];
            st.last_row = results[out_i];
            st.pos = (st.pos + 1).min(self.max_context - 1);
            st.frame_idx += 1;
        }
        Ok(results)
    }

    /// Advances the 40-layer backbone one batched step on active slots.
    pub fn step_backbone(&mut self, slots: &[usize]) -> Result<()> {
        let live: Vec<usize> = slots
            .iter()
            .copied()
            .filter(|&s| self.slots.get(s).is_some_and(|st| st.active))
            .collect();
        if live.is_empty() {
            return Ok(());
        }
        let m = live.len();
        let row_refs: Vec<&[i32]> = live.iter().map(|&s| &self.slots[s].last_row[..]).collect();
        let ple = self.backbone_embed_rows(&row_refs);
        let pos_vec: Vec<u32> = live.iter().map(|&s| self.slots[s].pos as u32).collect();
        let sl_vec: Vec<u32> = live.iter().map(|&s| s as u32).collect();
        let furthest = pos_vec.iter().copied().max().unwrap_or(0) as usize;
        let out = self.backbone.run_step(
            0,
            &[
                ple,
                Tensor::u32(vec![m], pos_vec),
                Tensor::u32(vec![m], sl_vec),
            ],
            m,
            furthest,
            m,
            Wants::ALL,
        )?;
        let h_all = out[0].floats()?;
        let l_all = out[1].floats()?;
        let (h, l) = (
            self.cfg.stack.hidden as usize,
            self.cfg.special.main_head_rows() as usize,
        );
        for (i, &s) in live.iter().enumerate() {
            let st = &mut self.slots[s];
            st.last_hidden.copy_from_slice(&h_all[i * h..(i + 1) * h]);
            st.last_logits.copy_from_slice(&l_all[i * l..(i + 1) * l]);
        }
        Ok(())
    }

    /// Runs `step_tower` then `step_backbone` on active slots.
    pub fn step_frames(&mut self, slots: &[usize]) -> Result<Vec<[i32; ROW_WIDTH]>> {
        let rows = self.step_tower(slots)?;
        self.step_backbone(slots)?;
        Ok(rows)
    }
}
