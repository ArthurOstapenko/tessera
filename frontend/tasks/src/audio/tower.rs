//! Audio encoder worker thread for speech-to-text and diarization models.

use crate::Error;
use crate::api::{Diarization, DiarizeRequest, Params, SpeakerSegment, WordTimestamp};
use crate::audio::{PackedAudio, log_mel, longest_chunk, pack_audio};
use crate::vision::tower::{MakeInputs, ModelJob, expand_prompt, spawn_model_worker};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, mpsc};
use tessera_bundle::{DecoderAudio, LoadedAudio, LoadedVision};
use tessera_engine::keys::{Keys, Offered};
use tessera_engine::nemotron_transcribe::align::{
    AlignedWord, ctc_forced_align, diarization_segments, extract_speaker_turns, match_speakers,
    refine_word_timestamps, resample_probs,
};
use tessera_engine::nemotron_transcribe::cache::SpeakerCache;
use tessera_engine::nemotron_transcribe::dsp::{
    HOP_LEN, SAMPLE_RATE, chunk_windows, default_hann_bf16, default_mel_fb_bf16, nemo_log_mel,
    normalize_per_feature, pack_pre_encode, project_packed,
};
use tessera_engine::nemotron_transcribe::{AudioConfig, speaker_table, subpixel_inputs};
use tessera_engine::progress::Progress;
use tessera_engine::{Model, Recipe, Settings, Tensor, VisualPrompt};
use tessera_tokenize::hf::Hf;

struct NemotronJob {
    asr_mel: Vec<f32>,
    diar_all: Vec<f32>,
    valid_mel: usize,
    padded_mel: usize,
    need_ctc: bool,
    reply: mpsc::Sender<Result<NemotronOut, String>>,
}

struct NemotronPrep {
    cfg: AudioConfig,
    window: Vec<f32>,
    fb: Vec<f32>,
    diar_pre: Vec<f32>,
}

struct NemotronOut {
    embeds: Vec<f32>,
    hidden: usize,
    frames: usize,
    valid_mel: usize,
    speaker_logits: Vec<f32>,
    ctc_logits: Option<Vec<f32>>,
}

struct NemotronState {
    asr: Model,
    diar: Model,
    proj: Model,
    ctc: Model,
    cfg: AudioConfig,
    silence: Vec<f32>,
    table: Vec<f32>,
}

fn open_stage(stage: LoadedVision, settings: &Settings) -> Result<Model, String> {
    let recipe = Recipe {
        pins: stage.pins,
        ..Recipe::default()
    };
    Model::open_loaded(
        stage.graph,
        &recipe,
        settings,
        &stage.weights,
        &Progress::default(),
    )
    .map_err(|e| e.to_string())
}

fn run_flat(model: &mut Model, inputs: &[Tensor]) -> Result<Vec<f32>, String> {
    let out = model.run(inputs).map_err(|e| e.to_string())?;
    let mut all = Vec::new();
    for t in &out {
        all.extend_from_slice(t.floats().map_err(|e| e.to_string())?);
    }
    Ok(all)
}

fn packed_pos_bounds(frames: usize) -> (Tensor, Tensor) {
    let pos: Vec<u32> = (0..frames as u32).collect();
    let mut bounds = Vec::with_capacity(frames * 2);
    for _ in 0..frames {
        bounds.push(0);
        bounds.push(frames as u32);
    }
    (
        Tensor::u32(vec![frames], pos),
        Tensor::u32(vec![frames, 2], bounds),
    )
}

impl NemotronState {
    fn open(aud: &DecoderAudio, settings: &Settings) -> Result<(Self, NemotronPrep), String> {
        let off = [Offered::parse("config.json", &aud.json).map_err(|e| e.to_string())?];
        let mut keys = Keys::new(&off);
        let cfg = AudioConfig::read(&mut keys, aud.max_frames as u64);
        keys.finish().map_err(|e| e.to_string())?;
        let LoadedAudio { stages, tensors } =
            tessera_bundle::load_audio(aud).map_err(|e| e.to_string())?;
        let mut it = stages.into_iter();
        let (asr, diar, proj, ctc) = (
            open_stage(it.next().ok_or("missing asr stage")?, settings)?,
            open_stage(it.next().ok_or("missing diar stage")?, settings)?,
            open_stage(it.next().ok_or("missing proj stage")?, settings)?,
            open_stage(it.next().ok_or("missing ctc stage")?, settings)?,
        );
        let find = |k: &str| tensors.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        let window = find("window").unwrap_or_else(default_hann_bf16);
        let fb = find("fb").unwrap_or_else(default_mel_fb_bf16);
        let raw_pre = find("diar_pre_proj").ok_or("missing diar pre_encode proj")?;
        let diar_h = cfg.diar.encoder.hidden as usize;
        let sub_in = (cfg.asr.subsampling * cfg.asr.mel_bins) as usize;
        let diar_pre = pack_pre_encode(&raw_pre, diar_h, sub_in);
        let silence = find("silence_embeds").unwrap_or_else(|| vec![0.0; diar_h]);
        let table = speaker_table(cfg.proj.num_speakers as usize, cfg.proj.hidden as usize);
        let prep = NemotronPrep {
            cfg: cfg.clone(),
            window,
            fb,
            diar_pre,
        };
        let state = Self {
            asr,
            diar,
            proj,
            ctc,
            cfg,
            silence,
            table,
        };
        Ok((state, prep))
    }

    fn encode(
        &mut self,
        asr_mel: &[f32],
        diar_all: &[f32],
        valid_mel: usize,
        padded_mel: usize,
        need_ctc: bool,
    ) -> Result<NemotronOut, String> {
        let sub = self.cfg.asr.subsampling as usize;
        let n_mels = self.cfg.asr.mel_bins as usize;
        let num_frames = padded_mel / sub;
        let cache_cfg = &self.cfg.diar.cache;
        let (clen, left, right) = (
            cache_cfg.chunk_length as usize,
            cache_cfg.chunk_left as usize,
            cache_cfg.chunk_right as usize,
        );

        // 1. Chunked ASR encoder on per-feature normalized log-mel.
        let asr_h = self.cfg.asr.hidden as usize;
        let sub_in = sub * n_mels;
        let windows = chunk_windows(num_frames, clen, left, right);
        let single_win =
            windows.len() == 1 && windows[0].out_start == 0 && windows[0].out_end == num_frames;
        let asr_hidden = if single_win {
            let (pos, bounds) = packed_pos_bounds(num_frames);
            run_flat(
                &mut self.asr,
                &[
                    Tensor::f32(vec![num_frames, sub_in], asr_mel.to_vec()),
                    pos,
                    bounds,
                ],
            )?
        } else {
            let mut hidden = vec![0.0f32; num_frames * asr_h];
            for w in &windows {
                let len = w.ctx_end - w.ctx_start;
                let (pos, bounds) = packed_pos_bounds(len);
                let slice = asr_mel[w.ctx_start * sub_in..w.ctx_end * sub_in].to_vec();
                let out = run_flat(
                    &mut self.asr,
                    &[Tensor::f32(vec![len, sub_in], slice), pos, bounds],
                )?;
                let dst = (w.ctx_start + w.out_start) * asr_h;
                let take = (w.out_end - w.out_start) * asr_h;
                hidden[dst..dst + take]
                    .copy_from_slice(&out[w.out_start * asr_h..w.out_start * asr_h + take]);
            }
            hidden
        };

        // 2. Chunked Sortformer diarizer with speaker cache on mel.
        let diar_h = self.cfg.diar.encoder.hidden as usize;
        let ns = self.cfg.diar.num_speakers as usize;
        let mut cache = SpeakerCache::new(cache_cfg, diar_h, ns, sub);
        let mut spk_logits = Vec::with_capacity(padded_mel * ns);
        let mut start = 0usize;
        while start < num_frames {
            let end = (start + clen).min(num_frames);
            let n_chunk = end - start;
            let ctx_s = start.saturating_sub(left);
            let lookback = start - ctx_s;
            let ctx_e = (end + right).min(num_frames);
            let cached = cache.get_embeds();
            let cached_len = cache.cached_len();
            let step_len = cached_len + (ctx_e - ctx_s);
            let mut step_e = Vec::with_capacity(step_len * diar_h);
            step_e.extend_from_slice(&cached);
            step_e.extend_from_slice(&diar_all[ctx_s * diar_h..ctx_e * diar_h]);
            let (pos, bounds) = packed_pos_bounds(step_len);
            let (cids, cmask) = subpixel_inputs(step_len);
            let logits = run_flat(
                &mut self.diar,
                &[
                    Tensor::f32(vec![step_len, diar_h], step_e.clone()),
                    pos,
                    bounds,
                    Tensor::u32(vec![step_len, 3], cids),
                    Tensor::f32(vec![step_len, 3, 1], cmask),
                ],
            )?;
            let mut mask = vec![true; step_len];
            for j in 0..(ctx_e - ctx_s) {
                mask[cached_len + j] = (ctx_s + j) * sub < valid_mel;
            }
            cache.update(&step_e, &logits, &self.silence, n_chunk, &mask, lookback);
            let l0 = (cached_len + lookback) * sub * ns;
            let l1 = l0 + n_chunk * sub * ns;
            spk_logits.extend_from_slice(&logits[l0..l1]);
            start = end;
        }

        // 3. Speaker-fusion projector into LLM embedding space.
        let thr = self.cfg.proj.threshold;
        let inv_sub = 1.0 / sub as f32;
        let mut activity = vec![0.0f32; num_frames * ns];
        for f in 0..num_frames {
            for s in 0..ns {
                let mut sum = 0.0f32;
                for k in 0..sub {
                    let lg = spk_logits[(f * sub + k) * ns + s];
                    sum += 1.0 / (1.0 + (-lg).exp());
                }
                activity[f * ns + s] = if sum * inv_sub > thr { 1.0 } else { 0.0 };
            }
        }
        let llm_h = self.cfg.proj.out_dim as usize;
        let max_p = self.cfg.proj.max_frames as usize;
        let mut embeds = if num_frames <= max_p {
            run_flat(
                &mut self.proj,
                &[
                    Tensor::f32(vec![num_frames, asr_h], asr_hidden.clone()),
                    Tensor::f32(vec![num_frames, ns], activity),
                    Tensor::f32(vec![ns, asr_h], self.table.clone()),
                ],
            )?
        } else {
            let mut all = Vec::with_capacity(num_frames * llm_h);
            let mut at = 0usize;
            while at < num_frames {
                let take = max_p.min(num_frames - at);
                let out = run_flat(
                    &mut self.proj,
                    &[
                        Tensor::f32(
                            vec![take, asr_h],
                            asr_hidden[at * asr_h..(at + take) * asr_h].to_vec(),
                        ),
                        Tensor::f32(vec![take, ns], activity[at * ns..(at + take) * ns].to_vec()),
                        Tensor::f32(vec![ns, asr_h], self.table.clone()),
                    ],
                )?;
                all.extend_from_slice(&out);
                at += take;
            }
            all
        };
        let valid_enc = valid_mel.div_ceil(sub);
        embeds.truncate(valid_enc * llm_h);

        // 4. Optional chunked CTC word-timestamp head on raw ASR states.
        let ctc_logits = if need_ctc {
            let up = self.cfg.ctc.upsample as usize;
            let vocab = self.cfg.ctc.vocab as usize;
            if single_win {
                let up_len = num_frames * up;
                let (pos, bounds) = packed_pos_bounds(up_len);
                Some(run_flat(
                    &mut self.ctc,
                    &[
                        Tensor::f32(vec![num_frames, asr_h], asr_hidden),
                        pos,
                        bounds,
                    ],
                )?)
            } else {
                let mut all = vec![0.0f32; num_frames * up * vocab];
                for w in &windows {
                    let len = w.ctx_end - w.ctx_start;
                    let up_len = len * up;
                    let (pos, bounds) = packed_pos_bounds(up_len);
                    let out = run_flat(
                        &mut self.ctc,
                        &[
                            Tensor::f32(
                                vec![len, asr_h],
                                asr_hidden[w.ctx_start * asr_h..w.ctx_end * asr_h].to_vec(),
                            ),
                            pos,
                            bounds,
                        ],
                    )?;
                    let dst = (w.ctx_start + w.out_start) * up * vocab;
                    let take = (w.out_end - w.out_start) * up * vocab;
                    all[dst..dst + take].copy_from_slice(
                        &out[w.out_start * up * vocab..w.out_start * up * vocab + take],
                    );
                }
                Some(all)
            }
        } else {
            None
        };

        Ok(NemotronOut {
            embeds,
            hidden: llm_h,
            frames: valid_enc,
            valid_mel,
            speaker_logits: spk_logits,
            ctc_logits,
        })
    }
}

enum Backend {
    Qwen3Asr {
        jobs: Mutex<mpsc::Sender<ModelJob<PackedAudio>>>,
        d_model: usize,
        n_window: usize,
        n_window_infer: usize,
        max_frames: usize,
    },
    Nemotron {
        jobs: Mutex<mpsc::Sender<NemotronJob>>,
        prep: Box<NemotronPrep>,
        align_tok: Option<Box<Hf>>,
    },
}

/// Running audio encoder for speech-to-text and diarization prompts.
pub struct AudioTower {
    backend: Backend,
    audio_token: u32,
}

impl AudioTower {
    /// Loads the audio encoder on a dedicated worker thread.
    pub fn open(aud: DecoderAudio, settings: Settings) -> Result<Self, Error> {
        if aud.kind == "nemotron_transcribe" {
            return Self::open_nemotron(aud, settings);
        }
        let audio_token = aud.audio_token;
        let (d_model, n_window, n_window_infer, max_frames) = (
            aud.d_model,
            aud.n_window,
            aud.n_window_infer,
            aud.max_frames,
        );
        let longest = move || longest_chunk(n_window, n_window_infer, d_model, max_frames);
        let largest = tessera_engine::sizer::counting().then(|| Box::new(longest) as MakeInputs);
        let (jobs, ()) = spawn_model_worker(
            "tessera-audio",
            settings,
            move || {
                let l = tessera_bundle::load_audio(&aud).map_err(|e| e.to_string())?;
                let s = l
                    .stages
                    .into_iter()
                    .next()
                    .ok_or_else(|| "missing audio encoder stage".to_string())?;
                Ok((s.graph, s.weights, s.pins, ()))
            },
            PackedAudio::into_tensors,
            largest,
        )?;
        Ok(Self {
            backend: Backend::Qwen3Asr {
                jobs,
                d_model,
                n_window,
                n_window_infer,
                max_frames,
            },
            audio_token,
        })
    }

    fn open_nemotron(aud: DecoderAudio, settings: Settings) -> Result<Self, Error> {
        let audio_token = aud.audio_token;
        let tok_path = aud.dir.join("alignment_tokenizer").join("tokenizer.json");
        let align_tok = tok_path
            .is_file()
            .then(|| Hf::open(&tok_path).map(Box::new))
            .transpose()?;
        let (tx, rx) = mpsc::channel::<NemotronJob>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<NemotronPrep, String>>();
        let open = crate::worker::scoped(move || NemotronState::open(&aud, &settings));
        std::thread::Builder::new()
            .name("tessera-audio-nemotron".into())
            .spawn(move || {
                let mut state = match open() {
                    Ok((s, prep)) => {
                        let _ = ready_tx.send(Ok(prep));
                        s
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                while let Ok(job) = rx.recv() {
                    let res = state.encode(
                        &job.asr_mel,
                        &job.diar_all,
                        job.valid_mel,
                        job.padded_mel,
                        job.need_ctc,
                    );
                    let _ = job.reply.send(res);
                }
            })?;
        let prep = ready_rx
            .recv()
            .map_err(|_| "nemotron audio worker exited before loading")?
            .map_err(Error::from)?;
        Ok(Self {
            backend: Backend::Nemotron {
                jobs: Mutex::new(tx),
                prep: Box::new(prep),
                align_tok,
            },
            audio_token,
        })
    }

    /// Model identifier advertised on `/v1/models`.
    pub fn model_name(&self) -> &'static str {
        match self.backend {
            Backend::Qwen3Asr { .. } => "qwen3_asr",
            Backend::Nemotron { .. } => "nemotron_transcribe",
        }
    }

    /// Diarizer identifier advertised on `/v1/models`, when supported.
    pub fn diarizer_model(&self) -> Option<&'static str> {
        match self.backend {
            Backend::Qwen3Asr { .. } => None,
            Backend::Nemotron { .. } => Some("nemotron_transcribe"),
        }
    }

    fn run_nemotron(&self, pcm_16k: &[f32], need_ctc: bool) -> Result<NemotronOut, Error> {
        let Backend::Nemotron { jobs, prep, .. } = &self.backend else {
            return Err("model does not support Nemotron audio encoding".into());
        };
        // Prep CPU features outside worker to overlap GPU stages.
        let sub = prep.cfg.asr.subsampling as usize;
        let n_mels = prep.cfg.asr.mel_bins as usize;
        let (mel, valid_mel, padded_mel) =
            nemo_log_mel(pcm_16k, &prep.window, &prep.fb, n_mels, sub);
        if valid_mel == 0 {
            return Err("audio clip is too short".into());
        }
        let num_frames = padded_mel / sub;
        let asr_mel = normalize_per_feature(&mel, valid_mel, padded_mel, n_mels);
        let diar_h = prep.cfg.diar.encoder.hidden as usize;
        let diar_all = project_packed(&mel, &prep.diar_pre, num_frames, diar_h, sub * n_mels);
        let (reply, rx) = mpsc::channel();
        jobs.lock()
            .map_err(|_| "audio worker poisoned")?
            .send(NemotronJob {
                asr_mel,
                diar_all,
                valid_mel,
                padded_mel,
                need_ctc,
                reply,
            })
            .map_err(|_| "audio worker stopped")?;
        rx.recv()
            .map_err(|_| "audio worker dropped reply")?
            .map_err(Error::from)
    }

    fn expand_safe(
        &self,
        prompt: Vec<u32>,
        frames: usize,
        embeds: Vec<f32>,
        hidden: usize,
    ) -> Result<(Vec<u32>, VisualPrompt), Error> {
        let spans = vec![(frames as u32, 0u32, 1u32, frames as u32, 0u32)];
        let (mut expanded, visual) =
            expand_prompt(prompt, self.audio_token, spans, embeds, hidden)?;
        // Replace out-of-vocab audio ids before embedding lookup.
        for tok in &mut expanded {
            if *tok == self.audio_token {
                *tok = 0;
            }
        }
        Ok((expanded, visual))
    }

    /// Encodes 16 kHz mono PCM and expands placeholder tokens.
    pub fn encode(
        &self,
        prompt: Vec<u32>,
        pcm_16k: &[f32],
    ) -> Result<(Vec<u32>, VisualPrompt), Error> {
        match &self.backend {
            Backend::Qwen3Asr {
                jobs,
                d_model,
                n_window,
                n_window_infer,
                max_frames,
            } => {
                let (mel, mel_frames) = log_mel(pcm_16k);
                if mel_frames == 0 {
                    return Err("audio clip is too short".into());
                }
                let packed = pack_audio(
                    &mel,
                    mel_frames,
                    *n_window,
                    *n_window_infer,
                    *d_model,
                    *max_frames,
                );
                if packed.real_frames > *max_frames {
                    return Err(format!(
                        "audio needs {} frames (max {})",
                        packed.real_frames, max_frames
                    )
                    .into());
                }
                let (real_frames, frames) = (packed.real_frames, packed.frames);
                let (tx, rx) = mpsc::channel();
                jobs.lock()
                    .map_err(|_| "audio worker poisoned")?
                    .send((packed, tx))
                    .map_err(|_| "audio worker stopped")?;
                let mut floats = rx
                    .recv()
                    .map_err(|_| "audio worker dropped reply")?
                    .map_err(Error::from)?;
                let hidden = floats.len() / frames.max(1);
                floats.truncate(real_frames * hidden);
                let spans = vec![(real_frames as u32, 0u32, 1u32, real_frames as u32, 0u32)];
                expand_prompt(prompt, self.audio_token, spans, floats, hidden)
            }
            Backend::Nemotron { .. } => {
                let out = self.run_nemotron(pcm_16k, false)?;
                self.expand_safe(prompt, out.frames, out.embeds, out.hidden)
            }
        }
    }

    /// Runs speaker diarization, attributed transcription, and CTC word alignment.
    pub fn diarize_with(
        &self,
        tokenizer: &Hf,
        req: &DiarizeRequest,
        run_llm: impl FnOnce(Vec<u32>, VisualPrompt, Params) -> Result<Vec<u32>, Error>,
    ) -> Result<Diarization, Error> {
        let Backend::Nemotron {
            prep, align_tok, ..
        } = &self.backend
        else {
            return Err("the model does not diarize audio".into());
        };
        let cfg = &prep.cfg;
        let mut out = self.run_nemotron(&req.pcm_16k, req.timestamps || align_tok.is_some())?;
        let n_spk = req
            .max_speakers
            .unwrap_or(4)
            .clamp(1, cfg.diar.num_speakers as usize);
        let tags: Vec<String> = (0..n_spk).map(|i| format!("<spk:{i}>")).collect();
        let mut instr = match req.prompt.as_deref() {
            Some(p) if !p.is_empty() => p.to_string(),
            _ => format!(
                "Transcribe this audio with punctuation and capitalization. Include all spoken \
                 words and verbal fillers. Write numbers in their standard written form. Put \
                 speaker tags {} on the transcription.",
                tags.join(" ")
            ),
        };
        if let Some(lang) = req.language.as_deref() {
            instr = format!("Language: {lang}. {instr}");
        }
        let prompt_str = format!(
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{instr} <|audio|><|im_end|>\n\
             <|im_start|>assistant\n<think></think>"
        );
        let prompt_ids = tokenizer.encode(&prompt_str)?;
        let (expanded, visual) = self.expand_safe(
            prompt_ids,
            out.frames,
            std::mem::take(&mut out.embeds),
            out.hidden,
        )?;
        let params = Params {
            // Bounded by the engine context limit.
            max_tokens: u32::MAX as usize,
            sampling: tessera_engine::Sampling {
                temperature: req.temperature,
                ..tessera_engine::Sampling::default()
            },
            ..Params::default()
        };
        let gen_ids = run_llm(expanded, visual, params)?;
        let raw = tokenizer.decode_raw(&gen_ids);
        let cleaned = strip_control(&raw);

        let ns = cfg.diar.num_speakers as usize;
        let thr = cfg.proj.threshold;
        let hop_sec = HOP_LEN as f64 / SAMPLE_RATE as f64;
        let audio_dur = out.valid_mel as f64 * hop_sec;
        let diar = diarization_segments(
            &out.speaker_logits,
            out.valid_mel,
            ns,
            thr,
            hop_sec,
            audio_dur,
        );
        let turns = extract_speaker_turns(&cleaned);

        if let (Some(atok), Some(ctc_logits)) = (align_tok.as_deref(), out.ctc_logits.as_deref()) {
            let aligned = align_turns(atok, &turns, ctc_logits, &out, cfg, &diar, audio_dur);
            if !aligned.is_empty() {
                return Ok(build_diarization(
                    aligned,
                    req.duration,
                    req.language.clone(),
                    req.timestamps,
                ));
            }
        }
        // Fallback: return Sortformer speaker segments paired with text turns.
        let mut speakers = BTreeSet::new();
        let mut segments = Vec::with_capacity(diar.len());
        for d in &diar {
            let label = format!("SPEAKER_{:02}", d.speaker);
            speakers.insert(label.clone());
            segments.push(SpeakerSegment {
                speaker: label,
                start: d.start,
                end: d.end,
                text: None,
                words: None,
            });
        }
        let plain = turns
            .iter()
            .map(|(_, t)| t.as_str())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        Ok(Diarization {
            text: (!plain.is_empty()).then_some(plain),
            language: req.language.clone(),
            duration: req.duration,
            speakers: speakers.into_iter().collect(),
            segments,
        })
    }
}

fn strip_control(raw: &str) -> String {
    let mut s = raw.split("<|im_end|>").next().unwrap_or(raw);
    if let Some((_, after)) = s.rsplit_once("</think>") {
        s = after;
    }
    s.trim().to_string()
}

fn align_turns(
    atok: &Hf,
    turns: &[(Option<usize>, String)],
    ctc_logits: &[f32],
    out: &NemotronOut,
    cfg: &AudioConfig,
    diar: &[tessera_engine::nemotron_transcribe::align::DiarSpan],
    audio_dur: f64,
) -> Vec<AlignedWord> {
    let up = cfg.ctc.upsample as usize;
    let vocab = cfg.ctc.vocab as usize;
    let blank_id = cfg.ctc.blank_id as u32;
    let sub = cfg.asr.subsampling as usize;
    let ns = cfg.diar.num_speakers as usize;
    let n_ctc = out.frames * up;
    if n_ctc == 0 || ctc_logits.len() < n_ctc * vocab {
        return Vec::new();
    }
    let frame_dur = audio_dur / n_ctc as f64;
    let mut by_tag: BTreeMap<Option<usize>, Vec<(String, Vec<u32>)>> = BTreeMap::new();
    for (tag, text) in turns {
        let key = if turns.len() == 1 && tag.is_none() {
            Some(0)
        } else {
            *tag
        };
        for word in text.replace('—', " ").split_whitespace() {
            let Ok(ids) = atok.encode(&format!(" {word}")) else {
                continue;
            };
            if ids.is_empty() || ids.iter().any(|&id| id >= blank_id) {
                continue;
            }
            by_tag.entry(key).or_default().push((word.to_string(), ids));
        }
    }
    if by_tag.is_empty() {
        return Vec::new();
    }
    // Raw CTC logits match log-softmax for argmax and Viterbi.
    let scores = &ctc_logits[..n_ctc * vocab];
    let inv_sub = 1.0 / sub as f32;
    let mut enc_probs = vec![0.0f32; out.frames * ns];
    for f in 0..out.frames {
        for s in 0..ns {
            let mut sum = 0.0f32;
            for k in 0..sub {
                let lg = out.speaker_logits[(f * sub + k) * ns + s];
                sum += 1.0 / (1.0 + (-lg).exp());
            }
            enc_probs[f * ns + s] = sum * inv_sub;
        }
    }
    let spk_probs = resample_probs(&enc_probs, out.frames, n_ctc, ns);
    let tags: Vec<Option<usize>> = by_tag.keys().copied().collect();
    let streams: Vec<Vec<u32>> = tags
        .iter()
        .map(|k| {
            by_tag[k]
                .iter()
                .flat_map(|(_, ids)| ids.iter().copied())
                .collect()
        })
        .collect();
    let matched = match_speakers(
        scores,
        [n_ctc, vocab, ns],
        &streams,
        &spk_probs,
        cfg.proj.threshold,
        blank_id,
    );
    let mut all_words = Vec::new();
    for (ti, tag) in tags.iter().enumerate() {
        let Some(spk) = matched[ti] else {
            continue;
        };
        let p_col: Vec<f32> = (0..n_ctc).map(|f| spk_probs[f * ns + spk]).collect();
        let Some(spans) = ctc_forced_align(scores, n_ctc, vocab, &streams[ti], &p_col, blank_id)
        else {
            continue;
        };
        let mut cursor = 0usize;
        let mut words = Vec::new();
        for (w, ids) in &by_tag[tag] {
            let first = spans[cursor].0;
            let last = spans[cursor + ids.len() - 1].1;
            cursor += ids.len();
            let start = first as f64 * frame_dur;
            let end = (last as f64 * frame_dur).min(start + 1.0);
            words.push(AlignedWord {
                text: w.clone(),
                start,
                end,
                tag: *tag,
            });
        }
        let segs: Vec<(f64, f64)> = diar
            .iter()
            .filter(|d| d.speaker == spk)
            .map(|d| (d.start, d.end))
            .collect();
        refine_word_timestamps(&mut words, &segs, frame_dur, 12 * up);
        all_words.extend(words);
    }
    all_words.sort_by(|a, b| {
        a.start
            .total_cmp(&b.start)
            .then_with(|| a.end.total_cmp(&b.end))
    });
    all_words
}

fn build_diarization(
    words: Vec<AlignedWord>,
    duration: f64,
    language: Option<String>,
    include_words: bool,
) -> Diarization {
    let mut speakers = BTreeSet::new();
    let mut segments: Vec<SpeakerSegment> = Vec::new();
    let full_text = words
        .iter()
        .map(|w| w.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    for w in words {
        let label = match w.tag {
            Some(s) => format!("SPEAKER_{s:02}"),
            None => "SPEAKER_00".into(),
        };
        speakers.insert(label.clone());
        let wt = WordTimestamp {
            word: w.text.clone(),
            start: w.start,
            end: w.end,
            speaker: Some(label.clone()),
        };
        let same = segments.last().is_some_and(|s| s.speaker == label);
        if same {
            let last = segments.last_mut().expect("checked");
            last.end = last.end.max(w.end);
            if let Some(t) = &mut last.text {
                t.push(' ');
                t.push_str(&w.text);
            }
            if let Some(ws) = &mut last.words {
                ws.push(wt);
            }
        } else {
            segments.push(SpeakerSegment {
                speaker: label,
                start: w.start,
                end: w.end,
                text: Some(w.text),
                words: include_words.then(|| vec![wt]),
            });
        }
    }
    Diarization {
        text: Some(full_text),
        language,
        duration,
        speakers: speakers.into_iter().collect(),
        segments,
    }
}
