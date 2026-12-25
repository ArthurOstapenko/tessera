//! Multi-slot Qwen3-TTS speech scheduler, codec, and speaker encoder runtime.

mod clauses;

use clauses::{Clauses, Stream, Voice, compatible};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::thread::JoinHandle;
use tessera_bundle::family::qwen3_tts_codec::{Qwen3TtsCodec, Qwen3TtsSpeaker};
use tessera_bundle::qwen3_tts::{Q3Sampling, Qwen3TtsRunner, VoicePrompt};
use tessera_engine::Settings;
use tessera_engine::qwen3_tts_codec::CodecConfig;
use tessera_tasks::Error;
use tessera_tasks::api::{
    Finish, Speech, SpeechChunk, SpeechClauses, SpeechInfo, SpeechParams, SpeechSink, SpeechStep,
    TextSpeechReq, Tokens,
};

pub(crate) const DEFAULT_TEMPERATURE: f32 = 0.9;
pub(crate) const DEFAULT_TOP_P: f32 = 1.0;
pub(crate) const DEFAULT_TOP_K: usize = 50;
pub(crate) const DEFAULT_REP_PENALTY: f32 = 1.05;
pub(crate) const DEFAULT_MAX_FRAMES: usize = 2048;
const DEFAULT_LIVE_MAX_FRAMES: usize = 600;

const SEED_INIT: u64 = 0x517c_c1b7_2722_0a95;
const STRIDES: [usize; 3] = [1, 2, 4];
/// Max waiting requests admitted per active tick.
const ACTIVE_ADMIT_BURST: usize = 8;

/// Builds a Qwen3-TTS `TextSpeechReq` from JSON fields and resolved references.
pub(crate) fn parse_text_req(
    body: &serde_json::Map<String, serde_json::Value>,
    (input, tokens): (&str, &dyn Tokens),
    context: usize,
    params: SpeechParams,
    refs: &[crate::prompt::ReferenceItem],
    speaker_embed: Option<Vec<f32>>,
) -> Result<TextSpeechReq, (&'static str, String)> {
    use serde_json::Value;
    if context > 0 && params.max_frames >= context {
        return Err((
            "max_new_tokens",
            format!(
                "`max_new_tokens` ({}) must be below max_model_len ({context})",
                params.max_frames
            ),
        ));
    }
    // Each input token takes a prefill or trail row.
    let ids = tokens.encode(input).map_err(|e| ("input", e.to_string()))?;
    let rows = ids.len();
    if context > 0 && rows >= context {
        let why = format!("`input` ({rows} tokens) must be below max_model_len ({context})");
        return Err(("input", why));
    }
    let language = match body.get("language") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        _ => return Err(("language", "`language` must be a string".into())),
    };
    let flag = |key: &'static str| match body.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        _ => Err((key, format!("`{key}` must be a boolean"))),
    };
    let non_streaming_mode = flag("non_streaming_mode")?;
    let xvec_only = flag("x_vector_only_mode")?;
    let (ref_text, ref_codes) = match refs.first() {
        Some(r) if !xvec_only && !r.text.trim().is_empty() && !r.codes.is_empty() => (
            Some(r.text.clone()),
            Some(r.codes.iter().map(|&c| c.max(0) as u32).collect()),
        ),
        _ => (None, None),
    };
    Ok(TextSpeechReq {
        text: input.to_string(),
        language,
        speaker_embed,
        ref_text,
        ref_codes,
        non_streaming_mode,
        params,
    })
}

/// Per-slot generated codebook frames (`None` on EOS).
pub(crate) type SlotFrames = Vec<(usize, Option<Vec<u32>>)>;

/// Dual-AR text-to-codec model backing Qwen3-TTS synthesis.
pub(crate) trait Q3Model {
    fn prefill(&mut self, slot: usize, req: &TextSpeechReq, seed: u64) -> Result<(), String>;
    fn step_active(&mut self, slots: &[usize]) -> Result<SlotFrames, String>;
    fn deactivate(&mut self, slot: usize);
}

/// 24 kHz streaming audio codec and optional speaker encoder.
pub(crate) trait Q3Audio {
    fn reset_slot(&mut self, slot: usize) -> Result<(), String>;
    fn decode_frames(
        &mut self,
        slots: &[usize],
        codes: &[i32],
        stride: usize,
    ) -> Result<Vec<i16>, String>;
    fn can_overlap(&self) -> bool {
        false
    }
    fn start_decode_async(
        &mut self,
        _slots: &[usize],
        _codes: &[i32],
        _stride: usize,
    ) -> Result<(), String> {
        Err("async codec overlap unsupported".into())
    }
    fn collect_decode_async(&mut self) -> Result<Vec<i16>, String> {
        Err("async codec overlap unsupported".into())
    }
    fn encode_audio(&mut self, pcm_24k: &[f32]) -> Result<Vec<i32>, String>;
    fn extract_speaker(&mut self, pcm_24k: &[f32]) -> Result<Option<Vec<f32>>, String>;
}

struct LiveModel(Qwen3TtsRunner);

fn to_sampling(p: &SpeechParams, seed: u64) -> Q3Sampling {
    let greedy = p.temperature <= 1e-5;
    Q3Sampling {
        do_sample: !greedy,
        temperature: p.temperature,
        top_k: p.top_k,
        top_p: p.top_p,
        repetition_penalty: p.repetition_penalty,
        subtalker_dosample: !greedy,
        subtalker_temperature: p.temperature,
        subtalker_top_k: if p.top_k > 0 { p.top_k } else { 50 },
        subtalker_top_p: p.top_p,
        min_new_tokens: 2,
        max_new_tokens: p.max_frames,
        seed,
    }
}

impl Q3Model for LiveModel {
    fn prefill(&mut self, slot: usize, req: &TextSpeechReq, seed: u64) -> Result<(), String> {
        let ref_ids = match (&req.ref_text, &req.ref_codes) {
            (Some(rt), Some(_)) if !rt.is_empty() => Some(
                self.0
                    .tokenizer()
                    .encode(rt)
                    .map_err(|e| format!("encode reference text: {e}"))?,
            ),
            _ => None,
        };
        let voice = VoicePrompt {
            speaker_embed: req.speaker_embed.as_deref(),
            ref_text_ids: ref_ids.as_deref(),
            ref_codes: if ref_ids.is_some() {
                req.ref_codes.as_deref()
            } else {
                None
            },
            non_streaming_mode: req.non_streaming_mode,
        };
        let prompt = self
            .0
            .build_prompt(&req.text, req.language.as_deref(), &voice)
            .map_err(|e| e.to_string())?;
        self.0
            .prefill_slot(slot, prompt, to_sampling(&req.params, seed))
            .map_err(|e| e.to_string())
    }

    fn step_active(&mut self, slots: &[usize]) -> Result<SlotFrames, String> {
        self.0.step_active(slots).map_err(|e| e.to_string())
    }

    fn deactivate(&mut self, slot: usize) {
        self.0.deactivate_slot(slot);
    }
}

struct LiveAudio {
    codec: Qwen3TtsCodec,
    speaker: Option<Qwen3TtsSpeaker>,
}

impl Q3Audio for LiveAudio {
    fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        self.codec.reset_slot(slot).map_err(|e| e.to_string())
    }

    fn extract_speaker(&mut self, pcm_24k: &[f32]) -> Result<Option<Vec<f32>>, String> {
        match &mut self.speaker {
            Some(spk) => spk
                .extract_audio(pcm_24k)
                .map(Some)
                .map_err(|e| e.to_string()),
            None => Ok(None),
        }
    }

    fn decode_frames(
        &mut self,
        slots: &[usize],
        codes: &[i32],
        stride: usize,
    ) -> Result<Vec<i16>, String> {
        self.codec
            .decode_frames(slots, codes, stride)
            .map_err(|e| e.to_string())
    }

    fn encode_audio(&mut self, pcm_24k: &[f32]) -> Result<Vec<i32>, String> {
        self.codec.encode_audio(pcm_24k).map_err(|e| e.to_string())
    }

    fn can_overlap(&self) -> bool {
        self.codec.supports_overlap()
    }

    fn start_decode_async(
        &mut self,
        slots: &[usize],
        codes: &[i32],
        stride: usize,
    ) -> Result<(), String> {
        self.codec
            .launch_decode_frames(slots, codes, stride)
            .map_err(|e| e.to_string())
    }

    fn collect_decode_async(&mut self) -> Result<Vec<i16>, String> {
        self.codec.finish_decode_frames().map_err(|e| e.to_string())
    }
}

enum Cmd {
    Synth(TextSpeechReq, SpeechSink),
    Encode(Vec<f32>, mpsc::SyncSender<Result<Vec<i32>, String>>),
    Speaker(Vec<f32>, mpsc::SyncSender<Result<Option<Vec<f32>>, String>>),
    Open {
        voice: Voice,
        params: SpeechParams,
        reply: mpsc::SyncSender<Result<u64, String>>,
    },
    Say {
        stream: u64,
        text: String,
        sink: SpeechSink,
    },
    Close(u64),
    Shutdown,
}

type StepHook = Arc<OnceLock<Box<dyn Fn() + Send + Sync>>>;

struct ActiveSlot {
    params: SpeechParams,
    sink: SpeechSink,
    done: usize,
    stride_at: usize,
    align_rem: usize,
    buf: Vec<i32>,
}

struct InFlightDecode {
    batch: Vec<usize>,
    stride: usize,
    saved_codes: Vec<Vec<i32>>,
}

fn step_seed(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

struct Worker<M, A> {
    model: M,
    audio: A,
    info: SpeechInfo,
    strides: Vec<usize>,
    slots: Vec<Option<ActiveSlot>>,
    streams: Vec<Option<Stream>>,
    pending: VecDeque<(TextSpeechReq, SpeechSink)>,
    before_step: StepHook,
    seed: u64,
    next_stream: u64,
    tick: usize,
    cohort_phase: Option<usize>,
    in_flight: Option<InFlightDecode>,
    stopping: bool,
}

impl<M: Q3Model, A: Q3Audio> Worker<M, A> {
    fn yield_asr(&self) {
        if let Some(wait) = self.before_step.get() {
            wait();
        }
    }

    fn run(mut self, rx: mpsc::Receiver<Cmd>) {
        loop {
            if self.active_slots().is_empty() && self.pending.is_empty() && !self.has_queued() {
                self.finish_in_flight();
                self.cohort_phase = None;
                match rx.recv() {
                    Ok(cmd) => self.handle_cmd(cmd),
                    Err(_) => break,
                }
            }
            while let Ok(cmd) = rx.try_recv() {
                self.handle_cmd(cmd);
            }
            if self.stopping {
                break;
            }
            if self.active_slots().is_empty() && self.pending.is_empty() && !self.has_queued() {
                continue;
            }
            self.yield_asr();
            self.admit();
            let active = self.active_slots();
            if !active.is_empty() {
                self.tick(&active);
            } else {
                self.finish_in_flight();
                self.cohort_phase = None;
            }
        }
        self.finish_in_flight();
        for s in 0..self.slots.len() {
            if let Some(mut st) = self.slots[s].take() {
                self.model.deactivate(s);
                let _ = (st.sink)(SpeechStep::Error {
                    status: 503,
                    message: "speech engine stopped".into(),
                });
            }
            self.abort_stream(s, Some((503, "speech engine stopped")));
        }
    }

    fn handle_cmd(&mut self, cmd: Cmd) {
        match cmd {
            Cmd::Synth(req, sink) => self.pending.push_back((req, sink)),
            Cmd::Encode(pcm, reply) => {
                self.yield_asr();
                self.finish_in_flight();
                let _ = reply.send(self.audio.encode_audio(&pcm));
            }
            Cmd::Speaker(pcm, reply) => {
                self.yield_asr();
                let _ = reply.send(self.audio.extract_speaker(&pcm));
            }
            Cmd::Open {
                voice,
                params,
                reply,
            } => {
                let _ = reply.send(self.open_stream(voice, params));
            }
            Cmd::Say { stream, text, sink } => self.queue_clause(stream, text, sink),
            Cmd::Close(stream) => self.close_stream(stream),
            Cmd::Shutdown => self.stopping = true,
        }
    }

    fn active_slots(&self) -> Vec<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.is_some().then_some(i))
            .collect()
    }

    fn admit(&mut self) {
        if self.pending.is_empty() && !self.has_queued() {
            return;
        }
        let had_active = self.slots.iter().any(Option::is_some);
        let budget = if had_active {
            ACTIVE_ADMIT_BURST
        } else {
            self.slots.len()
        };
        let mut admitted = 0usize;
        for s in 0..self.slots.len() {
            if admitted >= budget {
                break;
            }
            if self.slots[s].is_some() {
                continue;
            }
            let Some((req, mut sink, streamed)) = self.next_job(s) else {
                continue;
            };
            if req.params.max_frames == 0 {
                let _ = sink(SpeechStep::Done {
                    finish: Finish::Length,
                    frames: 0,
                });
                continue;
            }
            self.finish_in_flight();
            let seed = req.params.seed.unwrap_or_else(|| step_seed(&mut self.seed));
            let res = self
                .audio
                .reset_slot(s)
                .and_then(|()| self.model.prefill(s, &req, seed));
            if let Err(message) = res {
                let _ = sink(SpeechStep::Error {
                    status: 500,
                    message: message.clone(),
                });
                if streamed {
                    self.abort_stream(s, Some((500, &message)));
                }
            } else {
                self.slots[s] = Some(ActiveSlot {
                    params: req.params,
                    sink,
                    done: 0,
                    stride_at: 0,
                    align_rem: 0,
                    buf: Vec::new(),
                });
                admitted += 1;
            }
        }
    }

    fn slot_want(strides: &[usize], st: &ActiveSlot) -> usize {
        if st.align_rem > 0 {
            if st.align_rem >= 2 { 2 } else { 1 }
        } else {
            strides[st.stride_at.min(strides.len() - 1)]
        }
    }

    fn advance_slot_stride(&mut self, s: usize, emitted: usize) {
        let steady_idx = self.strides.len().saturating_sub(1);
        let steady = self.strides[steady_idx];
        let Some(st) = self.slots[s].as_mut() else {
            return;
        };
        if st.align_rem > 0 {
            st.align_rem = st.align_rem.saturating_sub(emitted);
        } else if st.stride_at < steady_idx {
            st.stride_at += 1;
            if st.stride_at == steady_idx && st.params.emit_pcm && steady > 1 {
                let phase = *self.cohort_phase.get_or_insert(self.tick % steady);
                st.align_rem = (phase + steady - (self.tick % steady)) % steady;
            }
        }
    }

    fn tick(&mut self, active: &[usize]) {
        self.tick += 1;
        let stepped = self.model.step_active(active);
        // Finish prior overlapped decode before handling new frames.
        self.finish_in_flight();
        let stepped = match stepped {
            Ok(v) => v,
            Err(message) => {
                for &s in active {
                    self.abort_slot(s, &message);
                }
                return;
            }
        };
        let cb = self.info.codebooks;
        let mut by_stride: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut hit_limit = Vec::new();

        for (s, frame) in stepped {
            if self.slots[s].is_none() {
                continue;
            }
            let Some(codes) = frame else {
                self.flush_and_finish(s, Finish::Stop);
                continue;
            };
            if codes.len() != cb {
                self.abort_slot(
                    s,
                    &format!("model emitted {} codebooks, expected {cb}", codes.len()),
                );
                continue;
            }
            let want = {
                let Some(st) = self.slots[s].as_mut() else {
                    continue;
                };
                st.buf.extend(codes.into_iter().map(|c| c as i32));
                st.done += 1;
                Self::slot_want(&self.strides, st)
            };
            let buffered = self.slots[s].as_ref().map_or(0, |st| st.buf.len() / cb);
            if buffered >= want {
                if self.slots[s].as_ref().is_some_and(|st| st.params.emit_pcm) {
                    let b = match want {
                        1 => 0,
                        2 => 1,
                        _ => 2,
                    };
                    by_stride[b].push(s);
                } else if !self.emit_codes_only(s, want) {
                    continue;
                }
            }
            if self.slots[s]
                .as_ref()
                .is_some_and(|st| st.done >= st.params.max_frames)
            {
                hit_limit.push(s);
            }
        }

        // Overlap heaviest multi-frame bucket, keeping stride-1 TTFA synchronous.
        let has_next_tick = self
            .slots
            .iter()
            .enumerate()
            .any(|(i, st)| st.is_some() && !hit_limit.contains(&i));
        let overlap_idx = if self.audio.can_overlap()
            && self.pending.is_empty()
            && !self.has_queued()
            && has_next_tick
        {
            [2usize, 1].into_iter().find(|&idx| {
                !by_stride[idx].is_empty() && by_stride[idx].iter().all(|s| !hit_limit.contains(s))
            })
        } else {
            None
        };

        for (idx, &stride) in STRIDES.iter().enumerate() {
            if by_stride[idx].is_empty() || overlap_idx == Some(idx) {
                continue;
            }
            self.decode_group(&by_stride[idx], stride);
        }
        for s in hit_limit {
            if self.slots[s].is_some() {
                self.flush_and_finish(s, Finish::Length);
            }
        }
        if let Some(idx) = overlap_idx {
            let batch: Vec<usize> = by_stride[idx]
                .iter()
                .copied()
                .filter(|&s| self.slots[s].is_some())
                .collect();
            if !batch.is_empty() {
                self.launch_overlap_group(&batch, STRIDES[idx]);
            }
        }
    }

    fn emit_codes_only(&mut self, s: usize, stride: usize) -> bool {
        let cb = self.info.codebooks;
        let take = stride * cb;
        let codes = {
            let Some(st) = self.slots[s].as_mut() else {
                return false;
            };
            if st.params.emit_codes {
                st.buf.drain(..take).collect()
            } else {
                st.buf.drain(..take);
                Vec::new()
            }
        };
        self.advance_slot_stride(s, stride);
        let Some(st) = self.slots[s].as_mut() else {
            return false;
        };
        let keep = (st.sink)(SpeechStep::Chunk(SpeechChunk {
            frames: stride,
            pcm: Vec::new(),
            codes,
        }));
        if !keep {
            self.slots[s] = None;
            self.model.deactivate(s);
            self.abort_stream(s, None);
        }
        keep
    }

    fn take_group_codes(&mut self, batch: &[usize], stride: usize) -> (Vec<i32>, Vec<Vec<i32>>) {
        let take = stride * self.info.codebooks;
        let mut flat = Vec::with_capacity(batch.len() * take);
        let mut saved = Vec::with_capacity(batch.len());
        for &s in batch {
            if let Some(st) = self.slots[s].as_mut() {
                flat.extend_from_slice(&st.buf[..take]);
                let codes = if st.params.emit_codes {
                    st.buf.drain(..take).collect()
                } else {
                    st.buf.drain(..take);
                    Vec::new()
                };
                saved.push(codes);
            } else {
                saved.push(Vec::new());
            }
            self.advance_slot_stride(s, stride);
        }
        (flat, saved)
    }

    fn deliver_pcm_group(
        &mut self,
        batch: &[usize],
        stride: usize,
        saved_codes: Vec<Vec<i32>>,
        samples: Result<Vec<i16>, String>,
    ) {
        let samples = match samples {
            Ok(p) => p,
            Err(message) => {
                for &s in batch {
                    self.abort_slot(s, &message);
                }
                return;
            }
        };
        let per = stride * self.info.frame_samples;
        if samples.len() != batch.len() * per {
            let msg = format!(
                "codec returned {} samples, want {}",
                samples.len(),
                batch.len() * per
            );
            for &s in batch {
                self.abort_slot(s, &msg);
            }
            return;
        }
        for ((i, &s), codes) in batch.iter().enumerate().zip(saved_codes) {
            if self.slots[s].is_none() {
                continue;
            }
            let slice = &samples[i * per..(i + 1) * per];
            self.record_pcm(s, slice);
            let pcm: Vec<u8> = slice.iter().flat_map(|v| v.to_le_bytes()).collect();
            let Some(st) = self.slots[s].as_mut() else {
                continue;
            };
            let keep = (st.sink)(SpeechStep::Chunk(SpeechChunk {
                frames: stride,
                pcm,
                codes,
            }));
            if !keep {
                self.slots[s] = None;
                self.model.deactivate(s);
                self.abort_stream(s, None);
            }
        }
    }

    fn decode_group(&mut self, batch: &[usize], stride: usize) {
        let (flat, saved) = self.take_group_codes(batch, stride);
        let samples = self.audio.decode_frames(batch, &flat, stride);
        self.deliver_pcm_group(batch, stride, saved, samples);
    }

    fn launch_overlap_group(&mut self, batch: &[usize], stride: usize) {
        let (flat, saved) = self.take_group_codes(batch, stride);
        if let Err(message) = self.audio.start_decode_async(batch, &flat, stride) {
            for &s in batch {
                self.abort_slot(s, &message);
            }
            return;
        }
        self.in_flight = Some(InFlightDecode {
            batch: batch.to_vec(),
            stride,
            saved_codes: saved,
        });
    }

    fn finish_in_flight(&mut self) {
        let Some(job) = self.in_flight.take() else {
            return;
        };
        let samples = self.audio.collect_decode_async();
        self.deliver_pcm_group(&job.batch, job.stride, job.saved_codes, samples);
    }

    fn flush_and_finish(&mut self, s: usize, finish: Finish) {
        self.finish_in_flight();
        let Some(mut st) = self.slots[s].take() else {
            return;
        };
        let cb = self.info.codebooks;
        let rem_frames = st.buf.len() / cb;
        let mut keep = true;
        if rem_frames > 0 {
            let mut pcm = Vec::new();
            if st.params.emit_pcm {
                let mut at = 0usize;
                while at < rem_frames {
                    let left = rem_frames - at;
                    let stride = [4, 2, 1].into_iter().find(|&k| k <= left).unwrap_or(1);
                    let sl = &st.buf[at * cb..(at + stride) * cb];
                    match self.audio.decode_frames(&[s], sl, stride) {
                        Ok(wav) => {
                            self.record_pcm(s, &wav);
                            pcm.extend(wav.iter().flat_map(|x| x.to_le_bytes()));
                        }
                        Err(message) => {
                            let _ = (st.sink)(SpeechStep::Error {
                                status: 500,
                                message: message.clone(),
                            });
                            self.model.deactivate(s);
                            self.abort_stream(s, Some((500, &message)));
                            return;
                        }
                    }
                    at += stride;
                }
            }
            let codes = if st.params.emit_codes {
                std::mem::take(&mut st.buf)
            } else {
                Vec::new()
            };
            keep = (st.sink)(SpeechStep::Chunk(SpeechChunk {
                frames: rem_frames,
                pcm,
                codes,
            }));
        }
        self.model.deactivate(s);
        if keep {
            let _ = (st.sink)(SpeechStep::Done {
                finish,
                frames: st.done,
            });
            self.lock_voice(s);
        } else {
            self.abort_stream(s, None);
        }
    }

    fn abort_slot(&mut self, s: usize, message: &str) {
        if let Some(mut st) = self.slots[s].take() {
            let _ = (st.sink)(SpeechStep::Error {
                status: 500,
                message: message.to_string(),
            });
        }
        self.model.deactivate(s);
        self.abort_stream(s, Some((500, message)));
    }
}

/// Multi-slot speech backend driving Qwen3-TTS on a worker thread.
pub(crate) struct Qwen3TtsScheduler {
    info: SpeechInfo,
    before_step: StepHook,
    tokens: Arc<dyn Tokens>,
    voices: PathBuf,
    inner: Mutex<Option<(mpsc::Sender<Cmd>, JoinHandle<()>)>>,
}

impl Qwen3TtsScheduler {
    /// Spawns the dedicated Qwen3-TTS engine thread.
    pub(crate) fn spawn<M, A, F>(
        max_slots: usize,
        strides: Vec<usize>,
        tokens: Arc<dyn Tokens>,
        voices: PathBuf,
        init: F,
    ) -> Result<Self, String>
    where
        M: Q3Model,
        A: Q3Audio,
        F: FnOnce() -> Result<(M, A, SpeechInfo), String> + Send + 'static,
    {
        let (tx, rx) = mpsc::channel();
        let before_step: StepHook = Arc::new(OnceLock::new());
        let hook = before_step.clone();
        let (info, handle) = crate::runtime::spawn_worker(
            "qwen3-tts-engine",
            max_slots,
            init,
            move |model, audio, info| {
                let worker = Worker {
                    model,
                    audio,
                    info,
                    strides,
                    slots: (0..max_slots).map(|_| None).collect(),
                    streams: (0..max_slots).map(|_| None).collect(),
                    pending: VecDeque::new(),
                    before_step: hook,
                    seed: SEED_INIT,
                    next_stream: 0,
                    tick: 0,
                    cohort_phase: None,
                    in_flight: None,
                    stopping: false,
                };
                worker.run(rx);
            },
        )?;
        Ok(Self {
            info,
            before_step,
            tokens,
            voices,
            inner: Mutex::new(Some((tx, handle))),
        })
    }

    fn sender(&self) -> Result<mpsc::Sender<Cmd>, Error> {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some((tx, _)) = g.as_ref() else {
            return Err("speech engine stopped".into());
        };
        Ok(tx.clone())
    }

    fn send(&self, cmd: Cmd) -> Result<(), Error> {
        self.sender()?
            .send(cmd)
            .map_err(|_| "speech engine stopped".into())
    }
    fn rpc<R>(
        &self,
        make: impl FnOnce(mpsc::SyncSender<Result<R, String>>) -> Cmd,
    ) -> Result<R, Error> {
        let (reply, rx) = mpsc::sync_channel(1);
        self.send(make(reply))?;
        match rx.recv() {
            Ok(Ok(val)) => Ok(val),
            Ok(Err(msg)) => Err(msg.into()),
            Err(_) => Err("speech engine stopped".into()),
        }
    }
}

impl Drop for Qwen3TtsScheduler {
    fn drop(&mut self) {
        if let Some((tx, handle)) = self.inner.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = tx.send(Cmd::Shutdown);
            drop(tx);
            let _ = handle.join();
        }
    }
}

impl Speech for Qwen3TtsScheduler {
    fn before_step(&self, wait: Box<dyn Fn() + Send + Sync>) -> Result<(), String> {
        self.before_step
            .set(wait)
            .map_err(|_| "speech step hook already installed".into())
    }

    fn info(&self) -> SpeechInfo {
        self.info
    }

    fn default_params(&self) -> SpeechParams {
        let cap = if self.info.max_prompt_rows > 1 {
            DEFAULT_LIVE_MAX_FRAMES.min(self.info.max_prompt_rows - 1)
        } else {
            DEFAULT_LIVE_MAX_FRAMES
        };
        SpeechParams {
            max_frames: cap,
            temperature: DEFAULT_TEMPERATURE,
            top_p: DEFAULT_TOP_P,
            top_k: DEFAULT_TOP_K,
            repetition_penalty: DEFAULT_REP_PENALTY,
            seed: None,
            emit_pcm: true,
            emit_codes: false,
        }
    }

    fn tokens(&self) -> Option<Arc<dyn Tokens>> {
        Some(self.tokens.clone())
    }

    fn has_voice(&self, name: &str) -> bool {
        matches!(
            crate::voices::load_voice(&self.voices, name),
            Ok(Some(rec)) if compatible(&rec, self.info)
        )
    }

    fn open_clauses(
        &self,
        voice: Option<&str>,
        params: SpeechParams,
    ) -> Result<Box<dyn SpeechClauses>, Error> {
        Clauses::open(self.sender()?, &self.voices, self.info, voice, params)
    }

    fn synthesize_text(&self, req: TextSpeechReq, sink: SpeechSink) -> Result<(), Error> {
        self.send(Cmd::Synth(req, sink))
    }

    fn extract_speaker(&self, pcm_24k: &[f32]) -> Result<Option<Vec<f32>>, Error> {
        self.rpc(|reply| Cmd::Speaker(pcm_24k.to_vec(), reply))
    }

    fn encode_audio(&self, pcm_24k: &[f32]) -> Result<Vec<i32>, Error> {
        self.rpc(|reply| Cmd::Encode(pcm_24k.to_vec(), reply))
    }

    fn synthesize(
        &self,
        _rows: Vec<i32>,
        _num_rows: usize,
        _params: SpeechParams,
        _sink: SpeechSink,
    ) -> Result<(), Error> {
        Err("qwen3-tts requires text synthesis".into())
    }
}

/// Opens Qwen3-TTS Talker, Code Predictor, 12Hz codec, and speaker encoder.
#[allow(clippy::too_many_arguments)]
pub(crate) fn open(
    dir: &Path,
    manifest: Option<&str>,
    codec_path: Option<&Path>,
    strides: Vec<usize>,
    max_stride: usize,
    max_slots: usize,
    max_model_len: usize,
    tokens: Arc<dyn Tokens>,
    voices: PathBuf,
    settings: &Settings,
) -> Result<Arc<dyn Speech>, String> {
    let cpath = match codec_path {
        Some(p) if p.is_dir() => p.join("model.safetensors"),
        Some(p) => p.to_path_buf(),
        None => dir.join("speech_tokenizer").join("model.safetensors"),
    };
    if !cpath.is_file() {
        return Err(format!(
            "qwen3-tts speech tokenizer not found: {}",
            cpath.display()
        ));
    }
    let model_dir = dir.to_path_buf();
    let manifest = manifest.map(str::to_string);
    let settings = settings.clone();
    let sched = Qwen3TtsScheduler::spawn(max_slots, strides, tokens, voices, move || {
        let runner = Qwen3TtsRunner::open(
            &model_dir,
            manifest.as_deref(),
            max_slots,
            max_model_len,
            &settings,
        )
        .map_err(|e| e.to_string())?;
        let codec = Qwen3TtsCodec::open_config(
            &cpath,
            CodecConfig::release(),
            max_slots,
            max_stride,
            &settings,
        )
        .map_err(|e| e.to_string())?;
        let speaker = Qwen3TtsSpeaker::open(&model_dir, manifest.as_deref(), &settings).ok();
        let meta = runner.meta();
        let codec_cb = codec.num_codebooks();
        if meta.num_code_groups != codec_cb {
            return Err(format!(
                "codebook count mismatch: model expects {}, codec has {codec_cb}",
                meta.num_code_groups
            ));
        }
        let info = SpeechInfo {
            sample_rate: codec.sample_rate(),
            codebooks: meta.num_code_groups,
            frame_samples: codec.frame_samples(),
            eos_token: meta.codec_eos,
            semantic_start: 0,
            max_prompt_rows: max_model_len,
            model: "qwen3-tts",
        };
        Ok((LiveModel(runner), LiveAudio { codec, speaker }, info))
    })?;
    Ok(Arc::new(sched))
}
