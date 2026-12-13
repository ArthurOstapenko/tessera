//! Audio encoder worker thread for speech-to-text and diarization models.

use crate::Error;
use crate::api::{Diarization, DiarizeRequest, Params};
use crate::vision::tower::expand_prompt;
use std::path::Path;
use std::sync::{Mutex, mpsc};
use tessera_bundle::{DecoderAudio, LoadedAudio, LoadedVision};
use tessera_engine::codec::audio::{
    AudioCodec, Encode, Frames, Host, HostTensors, Job, Plan, Profile, Session, Source, Stages,
    Tower,
};
use tessera_engine::progress::Progress;
use tessera_engine::{Dtype, Model, Recipe, Settings, Tensor, VisualPrompt};
use tessera_tokenize::hf::Hf;

/// The opened encoder stages, in loader order.
struct Opened(Vec<Model>);

impl Stages for Opened {
    fn run(&mut self, stage: usize, inputs: &[Tensor]) -> Result<Vec<f32>, Error> {
        let model = self.0.get_mut(stage).ok_or("unknown audio stage")?;
        let out = model.run(inputs).map_err(|e| e.to_string())?;
        let mut all = Vec::new();
        for t in &out {
            all.extend_from_slice(t.floats().map_err(|e| e.to_string())?);
        }
        Ok(all)
    }
}

fn open_stage(
    stage: LoadedVision,
    settings: &Settings,
    f32_operands: bool,
) -> Result<Model, String> {
    let mut recipe = Recipe {
        pins: stage.pins,
        ..Recipe::default()
    };
    if f32_operands && recipe.pins.is_native() {
        recipe.dtype.push(Dtype::new(":operand", "f32")?);
        recipe.settle();
    }
    let progress = Progress::default();
    Model::open_loaded(stage.graph, &recipe, settings, &stage.weights, &progress)
        .map_err(|e| e.to_string())
}

fn open_stages(
    aud: &DecoderAudio,
    settings: &Settings,
    plan: Plan,
) -> Result<(Opened, HostTensors), String> {
    let LoadedAudio { stages, tensors } =
        tessera_bundle::load_audio(aud).map_err(|e| e.to_string())?;
    let mut loaded = stages.into_iter();
    let mut models = Vec::with_capacity(plan.stages.len());
    for name in plan.stages {
        let stage = loaded
            .next()
            .ok_or_else(|| format!("missing {name} stage"))?;
        models.push(open_stage(stage, settings, plan.f32_operands)?);
    }
    if let Some((stage, make)) = plan.largest {
        let model = models.get_mut(stage).ok_or("unknown audio stage")?;
        model.plan_for(&make()).map_err(|e| e.to_string())?;
    }
    Ok((Opened(models), tensors))
}

/// The bundle and settings while a codec opens.
struct Opening {
    aud: DecoderAudio,
    settings: Settings,
    jobs: Option<Mutex<mpsc::Sender<Job>>>,
}

impl Host for Opening {
    fn tokenizer(&self, path: &Path) -> Result<Option<Encode>, Error> {
        let tok_path = self.aud.dir.join(path);
        if !tok_path.is_file() {
            return Ok(None);
        }
        let tok = Hf::open(&tok_path)?;
        Ok(Some(Box::new(move |text| tok.encode(text))))
    }

    fn start(&mut self, mut plan: Plan) -> Result<HostTensors, Error> {
        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<HostTensors, String>>();
        let thread = plan.thread;
        if !tessera_engine::sizer::counting() {
            plan.largest = None;
        }
        let (aud, settings) = (self.aud.clone(), self.settings.clone());
        // Sizing counts the tower: load in the caller's scopes.
        let open = crate::worker::scoped(move || open_stages(&aud, &settings, plan));
        std::thread::Builder::new()
            .name(thread.into())
            .spawn(move || {
                let mut stages = match open() {
                    Ok((stages, tensors)) => {
                        let _ = ready_tx.send(Ok(tensors));
                        stages
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                while let Ok(job) = rx.recv() {
                    job(&mut stages);
                }
            })?;
        let tensors = ready_rx
            .recv()
            .map_err(|_| format!("{thread} worker exited before loading"))?
            .map_err(Error::from)?;
        self.jobs = Some(Mutex::new(tx));
        Ok(tensors)
    }
}

/// Running audio encoder for speech-to-text and diarization prompts.
pub struct AudioTower {
    codec: &'static dyn AudioCodec,
    session: Box<dyn Session>,
    jobs: Mutex<mpsc::Sender<Job>>,
    profile: Profile,
    audio_token: u32,
}

impl Tower for AudioTower {
    fn submit(&self, job: Job) -> Result<(), Error> {
        self.jobs
            .lock()
            .map_err(|_| "audio worker poisoned")?
            .send(job)
            .map_err(|_| "audio worker stopped")?;
        Ok(())
    }
}

// Codecs call these. Dead code checks need a caller here.
const _: () = {
    let _ = (Opening::tokenizer, Opening::start, Opened::run);
    let _ = AudioTower::submit;
};

impl AudioTower {
    /// Loads the audio encoder on a dedicated worker thread.
    pub fn open(aud: DecoderAudio, settings: Settings) -> Result<Self, Error> {
        let codec = tessera_engine::codec::audio::find(aud.kind)
            .ok_or_else(|| format!("unknown audio kind `{}`", aud.kind))?;
        let audio_token = aud.audio_token;
        let (d_model, n_window, n_window_infer, max_frames) = (
            aud.d_model,
            aud.n_window,
            aud.n_window_infer,
            aud.max_frames,
        );
        let json = aud.json.clone();
        let source = Source {
            json: &json,
            d_model,
            n_window,
            n_window_infer,
            max_frames,
        };
        let mut host = Opening {
            aud,
            settings,
            jobs: None,
        };
        let session = codec.open(&source, &mut host)?;
        let jobs = host.jobs.ok_or("the audio codec did not start a worker")?;
        Ok(Self {
            codec,
            session,
            jobs,
            profile: codec.profile(),
            audio_token,
        })
    }

    /// The codec that the bundle's audio kind selects.
    pub fn codec(&self) -> &'static dyn AudioCodec {
        self.codec
    }

    /// Diarizer identifier advertised on `/v1/models`, when supported.
    pub fn diarizer_model(&self) -> Option<&'static str> {
        self.profile.diarizer
    }

    fn expand(&self, prompt: Vec<u32>, audio: Frames) -> Result<(Vec<u32>, VisualPrompt), Error> {
        let Frames {
            embeds,
            hidden,
            frames,
        } = audio;
        let spans = vec![(frames as u32, 0u32, 1u32, frames as u32, 0u32)];
        let (mut expanded, visual) =
            expand_prompt(prompt, self.audio_token, spans, embeds, hidden)?;
        // Replace out-of-vocab audio ids before embedding lookup.
        if let Some(fill) = self.profile.placeholder {
            for tok in &mut expanded {
                if *tok == self.audio_token {
                    *tok = fill;
                }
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
        let audio = self.session.encode(self, pcm_16k)?;
        self.expand(prompt, audio)
    }

    /// Runs the codec's diarization with `run_llm` as text decoder.
    pub fn diarize_with(
        &self,
        tokenizer: &Hf,
        req: &DiarizeRequest,
        run_llm: impl Fn(Vec<u32>, VisualPrompt, Params) -> Result<Vec<u32>, Error>,
    ) -> Result<Diarization, Error> {
        let decode = |prompt: &str, audio: Frames| {
            let prompt_ids = tokenizer.encode(prompt)?;
            let (expanded, visual) = self.expand(prompt_ids, audio)?;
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
            Ok(tokenizer.decode_raw(&gen_ids))
        };
        self.session.diarize(self, req, &decode)
    }
}
