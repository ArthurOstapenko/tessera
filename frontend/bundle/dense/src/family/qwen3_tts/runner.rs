//! Multi-slot Qwen3-TTS Talker and Code Predictor Dual-AR runner.

use super::prompt::{HostRows, PromptInputs, TextProjector, VoicePrompt, build_prompt};
use super::sample::{Q3Sampling, Rng, sample_codebook, sample_talker};
use super::{code_predictor_rules, parse_config, talker_rules};
use std::error::Error;
use std::path::Path;
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::repack::{self, Repack};
use tessera_bundle_core::{numbered, pins};
use tessera_checkpoint::Offer;
use tessera_engine::qwen3_tts::{Config, code_predictor_stepper, talker_stepper};
use tessera_engine::{Graph, Recipe, Role, Settings, StepRunner, Tensor, Wants, trim_heap};
use tessera_tokenize::hf::Hf;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const PREFILL_CHUNK: usize = 128;

/// Static metadata for a loaded Qwen3-TTS model.
#[derive(Clone, Debug)]
pub struct Qwen3TtsMeta {
    pub num_code_groups: usize,
    pub talker_vocab: usize,
    pub codec_eos: u32,
    pub hidden: usize,
    pub sample_rate: u32,
}

#[derive(Clone)]
struct SlotState {
    active: bool,
    pos: usize,
    step: usize,
    sampling: Q3Sampling,
    rng: Rng,
    trailing: Vec<f32>,
    trailing_len: usize,
    history: Vec<u32>,
    last_hidden: Vec<f32>,
    last_logits: Vec<f32>,
}

impl SlotState {
    fn empty(hidden: usize, vocab: usize) -> Self {
        Self {
            active: false,
            pos: 0,
            step: 0,
            sampling: Q3Sampling::default(),
            rng: Rng::new(42),
            trailing: Vec::new(),
            trailing_len: 0,
            history: Vec::new(),
            last_hidden: vec![0.0; hidden],
            last_logits: vec![0.0; vocab],
        }
    }
}

fn parse_repack(weight_dtype: Option<&str>) -> Result<Option<Repack>> {
    match weight_dtype.map(str::trim) {
        None | Some("") => Ok(None),
        Some("mxfp8") => Ok(Some(
            Repack::mxfp8_body().ok_or("mxfp8 weight form unavailable")?,
        )),
        Some("int4_g32") => Ok(Some(
            Repack::int4_g32().ok_or("int4_g32 weight form unavailable")?,
        )),
        Some("q4_0") => Ok(Some(Repack::q4_0().ok_or("q4_0 weight form unavailable")?)),
        Some(other) => {
            Err(format!("unsupported weight_dtype `{other}` (use mxfp8, int4_g32, or q4_0)").into())
        }
    }
}

fn open_step_runner(
    graph: Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[Rule],
    repack: Option<Repack>,
    max_model_len: usize,
    settings: &Settings,
) -> Result<StepRunner> {
    let p = match repack {
        Some(target) => repack::pins(&graph, offer, layers, &[rules], |_, _| Some(target))?,
        None => pins(&graph, offer, layers, &[rules])?,
    }
    .default_native();
    let recipe = Recipe {
        pins: p.clone(),
        ..Recipe::default()
    };
    let mut runner = StepRunner::open(graph.clone(), max_model_len, &recipe, settings)?;
    if repack.is_some() {
        repack::stream(&graph, offer, rules, &p, &|_| None, &mut |at, w| {
            runner.load_one(at, &w)?;
            Ok(())
        })?;
    } else {
        numbered(&graph, offer, &[rules], &|_| None, &mut |at, w| {
            runner.load_one(at, &w)?;
            Ok(())
        })?;
    }
    trim_heap();
    Ok(runner)
}

/// Multi-slot Dual-AR runner for `Qwen/Qwen3-TTS-12Hz-1.7B-Base`.
pub struct Qwen3TtsRunner {
    cfg: Config,
    meta: Qwen3TtsMeta,
    tokenizer: Hf,
    role_prefix_ids: Vec<u32>,
    projector: TextProjector,
    codec_emb: HostRows,
    cp_embs: Vec<HostRows>,
    talker: StepRunner,
    code_predictor: StepRunner,
    slots: Vec<SlotState>,
    max_context: usize,
}

impl Qwen3TtsRunner {
    /// Opens Talker, Code Predictor, host embeddings, and tokenizer.
    pub fn open(
        dir: &Path,
        manifest: Option<&str>,
        max_slots: usize,
        max_model_len: usize,
        settings: &Settings,
    ) -> Result<Self> {
        Self::open_with(dir, manifest, None, max_slots, max_model_len, settings)
    }

    /// Opens with optional load-time repacking (`mxfp8` or `int4_g32`).
    pub fn open_with(
        dir: &Path,
        manifest: Option<&str>,
        weight_dtype: Option<&str>,
        max_slots: usize,
        max_model_len: usize,
        settings: &Settings,
    ) -> Result<Self> {
        let json = std::fs::read_to_string(dir.join("config.json"))?;
        let cfg = parse_config(&json, [max_slots as u64, max_model_len as u64])?;
        let tokenizer = Hf::open_dir(dir)?;
        let offer = tessera_bundle_core::offer(dir, manifest)?;
        let repack = parse_repack(weight_dtype)?;
        Self::from_parts_with(
            cfg,
            tokenizer,
            offer.as_ref(),
            repack,
            max_slots,
            max_model_len,
            settings,
        )
    }

    /// Constructs a runner from parsed config, tokenizer, and checkpoint offer.
    pub fn from_parts(
        cfg: Config,
        tokenizer: Hf,
        offer: &dyn Offer,
        max_slots: usize,
        max_model_len: usize,
        settings: &Settings,
    ) -> Result<Self> {
        Self::from_parts_with(
            cfg,
            tokenizer,
            offer,
            None,
            max_slots,
            max_model_len,
            settings,
        )
    }

    fn from_parts_with(
        cfg: Config,
        tokenizer: Hf,
        offer: &dyn Offer,
        repack: Option<Repack>,
        max_slots: usize,
        max_model_len: usize,
        settings: &Settings,
    ) -> Result<Self> {
        let projector = TextProjector::load(offer, &cfg.talker)?;
        let codec_emb = HostRows::load(offer, "talker.model.codec_embedding.weight")?;
        let groups = cfg.code_predictor.groups as usize;
        let mut cp_embs = Vec::with_capacity(groups);
        for g in 0..groups {
            let name = format!("talker.code_predictor.model.codec_embedding.{g}.weight");
            cp_embs.push(HostRows::load(offer, &name)?);
        }

        let t_graph = talker_stepper(&cfg.talker);
        let t_rules = talker_rules(cfg.talker.stack.layers);
        let talker = open_step_runner(
            t_graph,
            offer,
            cfg.talker.stack.layers,
            &t_rules,
            repack,
            max_model_len,
            settings,
        )?;

        let cp_ctx = cfg.code_predictor.max_steps() as usize;
        let cp_graph = code_predictor_stepper(&cfg.code_predictor, max_slots as u64, cp_ctx as u64);
        let cp_rules = code_predictor_rules(&cfg.code_predictor);
        let code_predictor = open_step_runner(
            cp_graph,
            offer,
            cfg.code_predictor.layers,
            &cp_rules,
            repack,
            cp_ctx,
            settings,
        )?;

        let nl = tokenizer.encode("\n")?;
        let sp = cfg.talker.special;
        let mut role_prefix_ids = vec![sp.im_start, sp.assistant];
        role_prefix_ids.extend_from_slice(&nl);

        let hidden = cfg.talker.stack.hidden as usize;
        let vocab = cfg.talker.stack.vocab as usize;
        let meta = Qwen3TtsMeta {
            num_code_groups: cfg.talker.num_code_groups as usize,
            talker_vocab: vocab,
            codec_eos: sp.codec_eos,
            hidden,
            sample_rate: cfg.speaker_sample_rate,
        };
        let slots = vec![SlotState::empty(hidden, vocab); max_slots];
        Ok(Self {
            cfg,
            meta,
            tokenizer,
            role_prefix_ids,
            projector,
            codec_emb,
            cp_embs,
            talker,
            code_predictor,
            slots,
            max_context: max_model_len,
        })
    }

    /// Static model geometry and special token metadata.
    pub fn meta(&self) -> &Qwen3TtsMeta {
        &self.meta
    }

    /// Underlying Hugging Face tokenizer.
    pub fn tokenizer(&self) -> &Hf {
        &self.tokenizer
    }

    /// Builds Talker prefill and trailing embeddings from raw text.
    pub fn build_prompt(
        &self,
        text: &str,
        language: Option<&str>,
        voice: &VoicePrompt<'_>,
    ) -> Result<PromptInputs> {
        let text_ids = self.tokenizer.encode(text)?;
        build_prompt(
            &self.cfg.talker,
            &self.projector,
            &self.codec_emb,
            &self.cp_embs,
            &self.role_prefix_ids,
            &text_ids,
            language,
            voice,
        )
    }

    /// Builds Talker prefill and trailing embeddings from explicit token IDs.
    pub fn build_prompt_ids(
        &self,
        text_ids: &[u32],
        language: Option<&str>,
        voice: &VoicePrompt<'_>,
    ) -> Result<PromptInputs> {
        build_prompt(
            &self.cfg.talker,
            &self.projector,
            &self.codec_emb,
            &self.cp_embs,
            &self.role_prefix_ids,
            text_ids,
            language,
            voice,
        )
    }

    /// Marks `slot` inactive without disturbing other slots.
    pub fn deactivate_slot(&mut self, slot: usize) {
        if let Some(st) = self.slots.get_mut(slot) {
            st.active = false;
        }
    }

    /// Prefills Talker on `slot` and caches Frame-0 hidden and logits.
    pub fn prefill_slot(
        &mut self,
        slot: usize,
        prompt: PromptInputs,
        sampling: Q3Sampling,
    ) -> Result<()> {
        if slot >= self.slots.len() {
            return Err(format!("slot {slot} out of range {}", self.slots.len()).into());
        }
        if prompt.prefill_len == 0 || prompt.prefill_len >= self.max_context {
            return Err(format!("invalid prefill_len {}", prompt.prefill_len).into());
        }
        let h = self.meta.hidden;
        let v = self.meta.talker_vocab;
        let taps_only = Wants::role(self.talker.graph(), 0, Role::Taps);
        let mut last_hidden = vec![0.0f32; h];
        let mut last_logits = vec![0.0f32; v];
        let mut start = 0usize;
        while start < prompt.prefill_len {
            let end = (start + PREFILL_CHUNK).min(prompt.prefill_len);
            let len = end - start;
            let is_last = end == prompt.prefill_len;
            let chunk = prompt.prefill_embeds[start * h..end * h].to_vec();
            let ple = Tensor::f32(vec![len, h], chunk);
            let pos = Tensor::u32(vec![len], (start as u32..end as u32).collect());
            let sl = Tensor::u32(vec![len], vec![slot as u32; len]);
            let wants = if is_last { Wants::ALL } else { taps_only };
            let outs = self
                .talker
                .run_step(0, &[ple, pos, sl], len, end - 1, 1, wants)?;
            if is_last {
                let hs = outs[0].floats()?;
                let ls = outs[1].floats()?;
                last_hidden.copy_from_slice(&hs[(len - 1) * h..len * h]);
                last_logits.copy_from_slice(&ls[(len - 1) * v..len * v]);
            }
            start = end;
        }
        let st = &mut self.slots[slot];
        st.active = true;
        st.pos = prompt.prefill_len;
        st.step = 0;
        st.sampling = sampling;
        st.rng = Rng::new(sampling.seed);
        st.trailing = prompt.trailing_text;
        st.trailing_len = prompt.trailing_len;
        st.history.clear();
        st.last_hidden = last_hidden;
        st.last_logits = last_logits;
        Ok(())
    }

    /// Last Talker logits cached on `slot` (for parity inspection).
    pub fn slot_logits(&self, slot: usize) -> Option<&[f32]> {
        self.slots.get(slot).map(|s| s.last_logits.as_slice())
    }

    /// Runs one batched Code Predictor step for head `head_id`.
    fn run_cp_step(
        &mut self,
        ple: Vec<f32>,
        rows: usize,
        head_id: u32,
        pos: Vec<u32>,
        slots: Vec<u32>,
        segs: usize,
    ) -> Result<Vec<f32>> {
        let h = self.meta.hidden;
        let cp_ctx = self.cfg.code_predictor.max_steps() as usize;
        let outs = self.code_predictor.run_step(
            0,
            &[
                Tensor::f32(vec![rows, h], ple),
                Tensor::u32(vec![rows, 1], vec![head_id; rows]),
                Tensor::u32(vec![rows], pos),
                Tensor::u32(vec![rows], slots),
            ],
            rows,
            cp_ctx - 1,
            segs,
            Wants::ALL,
        )?;
        Ok(outs[0].floats()?.to_vec())
    }

    /// Advances all `active_slots` by one 16-codebook frame in batched steps.
    pub fn step_active(
        &mut self,
        active_slots: &[usize],
    ) -> Result<Vec<(usize, Option<Vec<u32>>)>> {
        let suppress = self.cfg.talker.suppress_range();
        let eos = self.meta.codec_eos;
        let groups = self.cfg.code_predictor.groups as usize;
        let h = self.meta.hidden;
        let v = self.meta.talker_vocab;
        let cp_v = self.cfg.code_predictor.vocab as usize;

        let mut results: Vec<(usize, Option<Vec<u32>>)> = Vec::with_capacity(active_slots.len());
        let mut live: Vec<(usize, u32)> = Vec::with_capacity(active_slots.len());

        for &slot in active_slots {
            let Some(st) = self.slots.get_mut(slot) else {
                continue;
            };
            if !st.active || st.pos >= self.max_context || st.step >= st.sampling.max_new_tokens {
                st.active = false;
                results.push((slot, None));
                continue;
            }
            let c0 = sample_talker(
                &st.last_logits,
                &st.history,
                suppress,
                eos,
                st.step,
                &st.sampling,
                &mut st.rng,
            );
            st.history.push(c0);
            if c0 == eos {
                st.active = false;
                results.push((slot, None));
            } else {
                live.push((slot, c0));
            }
        }

        if live.is_empty() {
            return Ok(results);
        }

        let b = live.len();
        let mut frames: Vec<Vec<u32>> = live
            .iter()
            .map(|&(_, c0)| {
                let mut f = Vec::with_capacity(groups + 1);
                f.push(c0);
                f
            })
            .collect();

        // Code Predictor step 0: 2 rows per slot (`[past_hidden, codec_emb[c0]]`).
        let mut cp_ple = Vec::with_capacity(2 * b * h);
        let mut cp_pos = Vec::with_capacity(2 * b);
        let mut cp_slots = Vec::with_capacity(2 * b);
        let mut c0_embs: Vec<Vec<f32>> = Vec::with_capacity(b);
        for &(slot, c0) in &live {
            let c0_vec = self.codec_emb.unpack_row(c0 as usize);
            cp_ple.extend_from_slice(&self.slots[slot].last_hidden);
            cp_ple.extend_from_slice(&c0_vec);
            cp_pos.push(0);
            cp_pos.push(1);
            cp_slots.push(slot as u32);
            cp_slots.push(slot as u32);
            c0_embs.push(c0_vec);
        }
        let logits0 = self.run_cp_step(cp_ple, 2 * b, 0, cp_pos, cp_slots, b)?;
        for (i, &(slot, _)) in live.iter().enumerate() {
            let row = 2 * i + 1;
            let sl = &logits0[row * cp_v..(row + 1) * cp_v];
            let st = &mut self.slots[slot];
            let c1 = sample_codebook(sl, &st.sampling, &mut st.rng);
            frames[i].push(c1);
        }

        // Code Predictor steps `1..groups`: 1 row per slot.
        for g in 1..groups {
            let mut ple = Vec::with_capacity(b * h);
            let mut slots_u32 = Vec::with_capacity(b);
            for (i, &(slot, _)) in live.iter().enumerate() {
                let prev_code = frames[i][g] as usize;
                ple.extend_from_slice(&self.cp_embs[g - 1].unpack_row(prev_code));
                slots_u32.push(slot as u32);
            }
            let ls = self.run_cp_step(ple, b, g as u32, vec![(g + 1) as u32; b], slots_u32, b)?;
            for (i, &(slot, _)) in live.iter().enumerate() {
                let sl = &ls[i * cp_v..(i + 1) * cp_v];
                let st = &mut self.slots[slot];
                let cg = sample_codebook(sl, &st.sampling, &mut st.rng);
                frames[i].push(cg);
            }
        }

        // Sum all 16 codebook embeddings plus trailing text or pad.
        let mut t_ple = Vec::with_capacity(b * h);
        let mut t_pos = Vec::with_capacity(b);
        let mut t_slots = Vec::with_capacity(b);
        let mut max_pos = 0usize;
        for (i, &(slot, _)) in live.iter().enumerate() {
            let mut sum = c0_embs[i].clone();
            for (g, tbl) in self.cp_embs.iter().enumerate() {
                tbl.add_into(frames[i][1 + g] as usize, &mut sum);
            }
            let st = &self.slots[slot];
            let trail = if st.step < st.trailing_len {
                &st.trailing[st.step * h..(st.step + 1) * h]
            } else {
                &self.projector.tts_pad
            };
            for (d, s) in sum.iter_mut().zip(trail) {
                *d += *s;
            }
            t_ple.extend_from_slice(&sum);
            t_pos.push(st.pos as u32);
            t_slots.push(slot as u32);
            max_pos = max_pos.max(st.pos);
        }

        let t_outs = self.talker.run_step(
            0,
            &[
                Tensor::f32(vec![b, h], t_ple),
                Tensor::u32(vec![b], t_pos),
                Tensor::u32(vec![b], t_slots),
            ],
            b,
            max_pos,
            b,
            Wants::ALL,
        )?;
        let t_hs = t_outs[0].floats()?;
        let t_ls = t_outs[1].floats()?;
        for (i, &(slot, _)) in live.iter().enumerate() {
            let st = &mut self.slots[slot];
            st.last_hidden.copy_from_slice(&t_hs[i * h..(i + 1) * h]);
            st.last_logits.copy_from_slice(&t_ls[i * v..(i + 1) * v]);
            st.pos += 1;
            st.step += 1;
        }
        for ((slot, _), frame) in live.into_iter().zip(frames) {
            results.push((slot, Some(frame)));
        }
        Ok(results)
    }

    /// Runs single-slot generation to completion and returns `[T, 16]` codes.
    pub fn generate(
        &mut self,
        slot: usize,
        prompt: PromptInputs,
        sampling: Q3Sampling,
    ) -> Result<Vec<Vec<u32>>> {
        self.prefill_slot(slot, prompt, sampling)?;
        let mut out = Vec::new();
        loop {
            let step = self.step_active(&[slot])?;
            match step.into_iter().next() {
                Some((_, Some(frame))) => out.push(frame),
                _ => break,
            }
        }
        self.deactivate_slot(slot);
        Ok(out)
    }
}
