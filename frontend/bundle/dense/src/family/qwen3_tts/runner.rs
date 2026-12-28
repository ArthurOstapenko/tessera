//! Multi-slot Qwen3-TTS Talker and Code Predictor Dual-AR runner.

use super::cp_offer::CpShapeOffer;
use super::prompt::{HostRows, PromptInputs, TextProjector, VoicePrompt, build_prompt};
use super::sample::{Q3Sampling, Rng, codebook_sample_row, sample_codebook, sample_talker};
use super::{code_predictor_rules, parse_config, talker_rules};
use std::collections::HashSet;
use std::error::Error;
use std::path::Path;
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::repack::{self, Repack};
use tessera_bundle_core::{numbered, pins};
use tessera_checkpoint::Offer;
use tessera_engine::form::named as load_named;
use tessera_engine::qwen3_tts::{
    CodePredictorConfig, Config, code_predictor_stepper, talker_stepper,
};
use tessera_engine::{
    Graph, PathSeg, Recipe, Role, SampleRow, Settings, StepInput, StepRunner, Tensor, Wants,
    Weight, trim_heap,
};
use tessera_tokenize::hf::Hf;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const PREFILL_CHUNK: usize = 128;
const PROJ_CHUNK: usize = 128;

/// Static metadata for a loaded Qwen3-TTS model.
#[derive(Clone, Debug)]
pub struct Qwen3TtsMeta {
    pub num_code_groups: usize,
    pub talker_vocab: usize,
    pub codec_eos: u32,
    pub hidden: usize,
    pub sample_rate: u32,
    pub speaker_dim: u64,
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
            Repack::body("mxfp8").ok_or("mxfp8 weight form unavailable")?,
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

#[allow(clippy::too_many_arguments)]
fn open_step_runner(
    graph: Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[Rule],
    repack: Option<Repack>,
    max_model_len: usize,
    settings: &Settings,
    skip_load: &HashSet<u32>,
) -> Result<StepRunner> {
    let p = match repack {
        Some(target) => repack::pins(&graph, offer, layers, &[rules], |path, _| {
            match path.first() {
                Some(PathSeg::Field(f)) if f == "cp_embs" || f == "lm_heads" => None,
                _ => Some(target),
            }
        })?,
        None => pins(&graph, offer, layers, &[rules])?,
    }
    .default_native();
    let recipe = Recipe {
        pins: p.clone(),
        ..Recipe::default()
    };
    let mut runner = StepRunner::open(graph.clone(), max_model_len, &recipe, settings)?;
    // Preflight has tensor headers, not the weight payloads.
    if tessera_engine::sizer::counting() {
        return Ok(runner);
    }
    if repack.is_some() {
        repack::stream(&graph, offer, rules, &p, &|_| None, &mut |at, w| {
            if !skip_load.contains(&at) {
                runner.load_one(at, &w)?;
            }
            Ok(())
        })?;
    } else {
        numbered(&graph, offer, &[rules], &|_| None, &mut |at, w| {
            if !skip_load.contains(&at) {
                runner.load_one(at, &w)?;
            }
            Ok(())
        })?;
    }
    trim_heap();
    Ok(runner)
}

fn open_code_predictor(
    cfg: &CodePredictorConfig,
    offer: &dyn Offer,
    cp_embs: &[HostRows],
    repack: Option<Repack>,
    max_slots: usize,
    settings: &Settings,
) -> Result<StepRunner> {
    let cp_ctx = cfg.max_steps() as usize;
    let cp_graph = code_predictor_stepper(cfg, max_slots as u64, cp_ctx as u64);
    let cp_rules = code_predictor_rules(cfg);
    if !cfg.needs_proj() {
        return open_step_runner(
            cp_graph,
            offer,
            cfg.layers,
            &cp_rules,
            repack,
            cp_ctx,
            settings,
            &HashSet::new(),
        );
    }

    let groups = cfg.groups as usize;
    let hidden = cfg.hidden as usize;
    let mut cp_emb_ids: Vec<(usize, u32)> = Vec::with_capacity(groups.saturating_sub(1));
    let mut skip_load = HashSet::new();
    for (at, w) in cp_graph.weights.iter().enumerate() {
        if let Some(rest) = PathSeg::dotted(&w.path).strip_prefix("cp_embs.")
            && let Ok(g) = rest.parse::<usize>()
        {
            cp_emb_ids.push((g, at as u32));
            skip_load.insert(at as u32);
        }
    }

    let shaped = CpShapeOffer::new(offer, groups, hidden);
    let mut runner = open_step_runner(
        cp_graph, &shaped, cfg.layers, &cp_rules, repack, cp_ctx, settings, &skip_load,
    )?;
    if tessera_engine::sizer::counting() {
        return Ok(runner);
    }

    let proj_entry = 1 + groups;
    let vocab = cfg.vocab as usize;
    let th = cfg.talker_hidden as usize;
    let mut projected_tables: Vec<(u32, Weight)> = Vec::with_capacity(cp_emb_ids.len());
    for &(g, at) in &cp_emb_ids {
        let mut projected = Vec::with_capacity(vocab * hidden);
        let mut start = 0usize;
        while start < vocab {
            let end = (start + PROJ_CHUNK).min(vocab);
            let len = end - start;
            let mut chunk = Vec::with_capacity(len * th);
            for r in start..end {
                chunk.extend_from_slice(&cp_embs[g].unpack_row(r));
            }
            let out = runner.run_step(
                proj_entry,
                &[Tensor::f32(vec![len, th], chunk)],
                len,
                0,
                1,
                Wants::ALL,
            )?;
            projected.extend_from_slice(out[0].floats()?);
            start = end;
        }
        let load = cp_embs[g].packed_form().and_then(|f| load_named(f.name()));
        let w = match load {
            Some(form) => Weight::Packed(form, form.pack(&projected)),
            None => Weight::Floats(Tensor::f32(vec![vocab, hidden], projected)),
        };
        projected_tables.push((at, w));
    }

    // Restore Entry 0 so `load_one` binds `cp_embs.*` slots.
    runner.warm_step(0, 1, 1, Wants::ALL)?;
    for (at, w) in projected_tables {
        runner.load_one(at, &w)?;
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
    cp_pos_stage: Option<(usize, u64)>,
    cp_slots_stage: Option<(Vec<u32>, u64)>,
    use_device_sampler: bool,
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
        let empty = HashSet::new();
        let talker = open_step_runner(
            t_graph,
            offer,
            cfg.talker.stack.layers,
            &t_rules,
            repack,
            max_model_len,
            settings,
            &empty,
        )?;

        let code_predictor = open_code_predictor(
            &cfg.code_predictor,
            offer,
            &cp_embs,
            repack,
            max_slots,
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
            speaker_dim: cfg.speaker_enc_dim,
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
            cp_pos_stage: None,
            cp_slots_stage: None,
            use_device_sampler: true,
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

    /// Caches device `pos` and `slots` buffers for Code Predictor.
    fn cp_meta_stages(
        &mut self,
        b: usize,
        groups: usize,
        slots_u32: &[u32],
    ) -> Result<Option<(u64, u64)>> {
        if groups <= 1 {
            return Ok(Some((0, 0)));
        }
        if self.cp_pos_stage.is_none_or(|(nb, _)| nb != b) {
            let mut pos_flat = Vec::with_capacity((groups - 1) * b);
            for g in 1..groups {
                pos_flat.extend(std::iter::repeat_n((g + 1) as u32, b));
            }
            self.cp_pos_stage = self
                .code_predictor
                .upload_stage_u32(3, &pos_flat)?
                .map(|ptr| (b, ptr));
        }
        if self
            .cp_slots_stage
            .as_ref()
            .is_none_or(|(prev, _)| prev.as_slice() != slots_u32)
        {
            self.cp_slots_stage = self
                .code_predictor
                .upload_stage_u32(2, slots_u32)?
                .map(|ptr| (slots_u32.to_vec(), ptr));
        }
        Ok(match (self.cp_pos_stage, &self.cp_slots_stage) {
            (Some((_, pos_ptr)), Some((_, sl_ptr))) => Some((pos_ptr, *sl_ptr)),
            _ => None,
        })
    }

    /// Runs Code Predictor steps `0..groups`, chaining on device.
    fn run_code_predictor(
        &mut self,
        live: &[(usize, u32)],
        c0_embs: &[Vec<f32>],
        frames: &mut [Vec<u32>],
    ) -> Result<()> {
        let b = live.len();
        let h = self.meta.hidden;
        let groups = self.cfg.code_predictor.groups as usize;
        let cp_v = self.cfg.code_predictor.vocab as usize;
        let cp_ctx = self.cfg.code_predictor.max_steps() as usize;

        let mut cp_ple = Vec::with_capacity(2 * b * h);
        let mut cp_out_ids = Vec::with_capacity(2 * b);
        let mut cp_pos = Vec::with_capacity(2 * b);
        let mut cp_slots = Vec::with_capacity(2 * b);
        let mut slots_u32 = Vec::with_capacity(b);
        for (i, &(slot, _)) in live.iter().enumerate() {
            cp_ple.extend_from_slice(&self.slots[slot].last_hidden);
            cp_ple.extend_from_slice(&c0_embs[i]);
            cp_out_ids.push((2 * i + 1) as u32);
            cp_pos.push(0);
            cp_pos.push(1);
            cp_slots.push(slot as u32);
            cp_slots.push(slot as u32);
            slots_u32.push(slot as u32);
        }
        let last_odd = (2 * b - 1) as u32;
        cp_out_ids.resize(2 * b, last_odd);

        let meta_ptrs = if self.use_device_sampler {
            self.cp_meta_stages(b, groups, &slots_u32)?
        } else {
            None
        };
        let codes_stage = if meta_ptrs.is_some() {
            self.code_predictor.hold_stage(1, groups * b * 4)?
        } else {
            None
        };
        let can_async = meta_ptrs.is_some() && codes_stage.is_some();

        let cp_ple_t = Tensor::f32(vec![2 * b, h], cp_ple);
        let cp_out_ids_t = Tensor::u32(vec![2 * b], cp_out_ids);
        let cp_pos_t = Tensor::u32(vec![2 * b], cp_pos);
        let cp_slots_t = Tensor::u32(vec![2 * b], cp_slots);

        let (out0, filled0) = self.code_predictor.launch_step(
            1,
            &[
                StepInput::Host(&cp_ple_t),
                StepInput::Host(&cp_out_ids_t),
                StepInput::Host(&cp_pos_t),
                StepInput::Host(&cp_slots_t),
            ],
            2 * b,
            cp_ctx - 1,
            b,
            Wants::ALL,
            !can_async,
        )?;

        let mut async_codes: Option<(u64, u64)> = None;
        let mut prev_codes = vec![0u32; b];
        if let Some((codes_ptr, codes_epoch)) = codes_stage
            && can_async
        {
            let saved: Vec<Rng> = live.iter().map(|&(s, _)| self.slots[s].rng).collect();
            let p0: Vec<SampleRow> = live
                .iter()
                .map(|&(s, _)| {
                    let st = &mut self.slots[s];
                    codebook_sample_row(&st.sampling, &mut st.rng)
                })
                .collect();
            if self
                .code_predictor
                .sample_rows_into(out0[0], cp_v, &p0, codes_ptr, (0, groups))?
            {
                async_codes = Some((codes_ptr, codes_epoch));
            } else {
                self.use_device_sampler = false;
                for (&(s, _), rng) in live.iter().zip(saved) {
                    self.slots[s].rng = rng;
                }
            }
        }
        if async_codes.is_none() {
            let logits0 = self.code_predictor.read_rows(out0[0], b, filled0)?;
            let ls = logits0.floats()?;
            for (i, &(slot, _)) in live.iter().enumerate() {
                let st = &mut self.slots[slot];
                let c1 = sample_codebook(&ls[i * cp_v..(i + 1) * cp_v], &st.sampling, &mut st.rng);
                frames[i].push(c1);
                prev_codes[i] = c1;
            }
        }

        if let (Some((codes_ptr, codes_epoch)), Some((pos_base, sl_ptr))) = (async_codes, meta_ptrs)
        {
            for g in 1..groups {
                let code_in = StepInput::DeviceU32 {
                    addr: codes_ptr + ((g - 1) * b * 4) as u64,
                };
                let pos_in = StepInput::DeviceU32 {
                    addr: pos_base + ((g - 1) * b * 4) as u64,
                };
                let sl_in = StepInput::DeviceU32 { addr: sl_ptr };
                let (out_g, _) = self.code_predictor.launch_step(
                    1 + g,
                    &[code_in, pos_in, sl_in],
                    b,
                    cp_ctx - 1,
                    b,
                    Wants::ALL,
                    false,
                )?;
                let pg: Vec<SampleRow> = live
                    .iter()
                    .map(|&(s, _)| {
                        let st = &mut self.slots[s];
                        codebook_sample_row(&st.sampling, &mut st.rng)
                    })
                    .collect();
                if !self.code_predictor.sample_rows_into(
                    out_g[0],
                    cp_v,
                    &pg,
                    codes_ptr + (g * b * 4) as u64,
                    (g, groups),
                )? {
                    return Err("device sampler unavailable mid-code-predictor".into());
                }
            }
            let all = self
                .code_predictor
                .read_stage_u32(1, codes_epoch, groups * b)?;
            for g in 0..groups {
                for (i, frame) in frames.iter_mut().enumerate().take(b) {
                    frame.push(all[g * b + i].min(cp_v as u32 - 1));
                }
            }
        } else {
            let sl_t = Tensor::u32(vec![b], slots_u32);
            for g in 1..groups {
                let code_t = Tensor::u32(vec![b], prev_codes.clone());
                let pos_t = Tensor::u32(vec![b], vec![(g + 1) as u32; b]);
                let (out_g, filled_g) = self.code_predictor.launch_step(
                    1 + g,
                    &[
                        StepInput::Host(&code_t),
                        StepInput::Host(&pos_t),
                        StepInput::Host(&sl_t),
                    ],
                    b,
                    cp_ctx - 1,
                    b,
                    Wants::ALL,
                    true,
                )?;
                let logits_g = self.code_predictor.read_rows(out_g[0], b, filled_g)?;
                let ls = logits_g.floats()?;
                for (i, &(slot, _)) in live.iter().enumerate() {
                    let st = &mut self.slots[slot];
                    let cg =
                        sample_codebook(&ls[i * cp_v..(i + 1) * cp_v], &st.sampling, &mut st.rng);
                    frames[i].push(cg);
                    prev_codes[i] = cg;
                }
            }
        }
        Ok(())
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
        let c0_embs: Vec<Vec<f32>> = live
            .iter()
            .map(|&(_, c0)| self.codec_emb.unpack_row(c0 as usize))
            .collect();

        self.run_code_predictor(&live, &c0_embs, &mut frames)?;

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
