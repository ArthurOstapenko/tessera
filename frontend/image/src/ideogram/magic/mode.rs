//! Magic Prompt startup policy, from flags to an open backend.

use super::{
    BRIEF_TOKENS, HostedMagicPrompt, IMAGE_TOKENS, LocalContext, LocalMagicPrompt, MagicEngine,
    PRESETS, Preset, RAW_TOKENS, RemoteMagicPrompt, Rewriter, SystemPrompts, chat_text,
};
use crate::ideogram::pipeline::IdeogramOptions;
use minijinja::syntax::SyntaxConfig;
use minijinja::value::Serde;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;
use tessera_bundle::Overrides;
use tessera_bundle::family::qwen3_vl::CHAT_MIN_PIXELS;
use tessera_engine::Settings;
use tessera_engine::form::{Load, named};
use tessera_engine::progress::Progress;
use tessera_tasks::Error;
use tessera_tokenize::hf::Hf;

/// The adapter folder inside the weights repository.
pub(crate) const LORA_SUBFOLDER: &str = "magic_prompt_lora";
const LORA_MAGIC_PROMPT: &str = "qwen3-vl-lora";
const SERVER_MODEL_NAME: &str = "magic-prompt-llm";
const PROCESSOR: &str = "processor_config.json";
/// Files a LoRA server client reads from the adapter folder.
const SERVER_FILES: [&str; 3] = ["system_prompts.json", "generation_config.json", PROCESSOR];
/// Files the local engine reads. The weights come last.
pub(crate) const LORA_FILES: [&str; 9] = [
    "adapter_config.json",
    "chat_template.jinja",
    "generation_config.json",
    PROCESSOR,
    "system_prompts.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "lm_head.safetensors",
    "adapter_model.safetensors",
];

/// Magic Prompt startup policy.
#[derive(Clone, Default, PartialEq, Eq)]
pub enum MagicMode {
    Off,
    Local,
    #[default]
    Auto,
    Remote {
        url: String,
        model: String,
        api_key: Option<String>,
    },
    /// A hosted preset, called through OpenRouter.
    Hosted {
        preset: &'static Preset,
        api_key: String,
        strip_bboxes: bool,
    },
}

/// Names the mode and hides any API key.
impl std::fmt::Debug for MagicMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let hidden = |key: Option<&String>| key.map(|_| "<set>");
        match self {
            Self::Off => f.write_str("Off"),
            Self::Local => f.write_str("Local"),
            Self::Auto => f.write_str("Auto"),
            Self::Remote {
                url,
                model,
                api_key,
            } => (f.debug_struct("Remote"))
                .field("url", url)
                .field("model", model)
                .field("api_key", &hidden(api_key.as_ref()))
                .finish(),
            Self::Hosted {
                preset,
                api_key,
                strip_bboxes,
            } => (f.debug_struct("Hosted"))
                .field("preset", &preset.name)
                .field("api_key", &hidden(Some(api_key)))
                .field("strip_bboxes", strip_bboxes)
                .finish(),
        }
    }
}

/// A flag's value by name. Switches give an empty value.
pub type Given<'a> = dyn Fn(&str) -> Option<&'a str> + 'a;

/// A secret from a flag, else from an environment variable.
pub type Secret<'a> = dyn Fn(&str, &str) -> Option<String> + 'a;

impl MagicMode {
    /// Whether this mode runs the local engine when it can.
    pub(crate) fn local(&self) -> bool {
        matches!(self, Self::Local | Self::Auto)
    }

    /// The local mode a lowercase `--magic-prompt` value names.
    fn word(mode: Option<&str>) -> Option<Self> {
        match mode {
            None | Some("auto") => Some(Self::Auto),
            Some("off" | "false" | "0") => Some(Self::Off),
            Some("local" | "on" | "true" | "1" | LORA_MAGIC_PROMPT) => Some(Self::Local),
            Some(_) => None,
        }
    }

    /// Whether `--magic-prompt` `mode` loads the local adapter weights.
    pub fn needs_adapter(mode: Option<&str>, remote: bool) -> bool {
        let mode = mode.map(str::to_ascii_lowercase);
        !remote && Self::word(mode.as_deref()).is_some_and(|m| m.local())
    }

    /// The mode the `--magic-prompt` flags pick.
    pub fn from_flags<'a>(given: &Given<'a>, secret: &Secret<'_>) -> Result<Self, String> {
        let names: Vec<&str> = PRESETS.iter().map(|p| p.name).collect();
        let mode = given("--magic-prompt").map(str::to_ascii_lowercase);
        let url = given("--magic-prompt-url");
        let preset = mode.as_deref().and_then(Preset::named);
        for flag in ["--magic-prompt-model", "--magic-prompt-url-key"] {
            if given(flag).is_some() && url.is_none() {
                return Err(format!("{flag} needs --magic-prompt-url"));
            }
        }
        for flag in ["--no-strip-bboxes", "--magic-prompt-key"] {
            if given(flag).is_some() && preset.is_none() {
                let hosted = names.join(" or ");
                return Err(format!("{flag} needs --magic-prompt {hosted}"));
            }
        }
        let keep_bboxes = given("--no-strip-bboxes").is_some();
        if let Some(preset) = preset {
            if url.is_some() {
                return Err(format!(
                    "--magic-prompt-url needs --magic-prompt {LORA_MAGIC_PROMPT}"
                ));
            }
            let Some(api_key) = secret("--magic-prompt-key", "MAGIC_PROMPT_API_KEY") else {
                return Err(format!(
                    "magic prompt is enabled but no API key was found. Set MAGIC_PROMPT_API_KEY, \
                     pass --magic-prompt-key, pick --magic-prompt {LORA_MAGIC_PROMPT} (runs \
                     locally, no key), or disable expansion with --magic-prompt off"
                ));
            };
            let strip_bboxes = !keep_bboxes;
            return Ok(Self::Hosted {
                preset,
                api_key,
                strip_bboxes,
            });
        }
        let Some(picked) = Self::word(mode.as_deref()) else {
            return Err(format!(
                "unsupported --magic-prompt `{}` (use off, auto, local, {}, or --magic-prompt-url)",
                mode.unwrap_or_default(),
                names.join(", ")
            ));
        };
        match url {
            Some(_) if picked == Self::Off => {
                Err("--magic-prompt-url conflicts with --magic-prompt off".into())
            }
            Some(url) if !web_address(url) => Err(format!(
                "--magic-prompt-url `{url}` is not an http:// or https:// address"
            )),
            Some(url) => Ok(Self::Remote {
                url: url.to_string(),
                model: (given("--magic-prompt-model").unwrap_or(SERVER_MODEL_NAME)).to_string(),
                api_key: secret("--magic-prompt-url-key", "MAGIC_PROMPT_URL_KEY"),
            }),
            None => Ok(picked),
        }
    }
}

/// Whether `url` is an `http` or `https` address.
fn web_address(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    let rest = lower.strip_prefix("http://");
    let rest = rest.or_else(|| lower.strip_prefix("https://"));
    rest.is_some_and(|host| !host.is_empty())
}

/// Whether `dir` holds every adapter file the local engine reads.
pub(crate) fn has_adapter(dir: &Path) -> bool {
    let lora = dir.join(LORA_SUBFOLDER);
    LORA_FILES.iter().all(|name| lora.join(name).is_file())
}

/// Fetches and checks the adapter files that `opts` reads.
pub(crate) fn ready_adapter(
    dir: &Path,
    opts: &IdeogramOptions,
    settings: &Settings,
    progress: &Progress,
) -> Result<(), Error> {
    let mode = &opts.magic_mode;
    fetch_adapter(dir, mode, settings, progress)?;
    let lora = dir.join(LORA_SUBFOLDER);
    match mode {
        _ if mode.local() && has_adapter(dir) => {
            check_processor(&lora)?;
            check_template(&lora)?;
            if !opts.magic_grammar {
                let why = match cfg!(feature = "guided") {
                    true => "--no-magic-prompt-grammar was given",
                    false => "this build lacks the `guided` feature",
                };
                progress.note(&format!(
                    "magic prompt captions are not grammar-constrained: {why}"
                ));
            }
            Ok(())
        }
        MagicMode::Local => {
            Err(format!("missing Magic Prompt adapter under {}", dir.display()).into())
        }
        MagicMode::Remote { .. } if lora.join(PROCESSOR).is_file() => check_processor(&lora),
        _ => Ok(()),
    }
}

/// The text of `path`. Errors name the file.
fn read(path: &Path) -> Result<String, Error> {
    Ok(std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?)
}

/// Fails unless the processor matches the hard-coded vision steps.
fn check_processor(lora: &Path) -> Result<(), Error> {
    let path = lora.join(PROCESSOR);
    let config: Value =
        serde_json::from_str(&read(&path)?).map_err(|e| format!("{}: {e}", path.display()))?;
    // Qwen2-VL reads the `size` edges as pixel counts.
    let want = [
        ("/size/shortest_edge", json!(CHAT_MIN_PIXELS)),
        ("/size/longest_edge", json!(16_777_216)),
        ("/patch_size", json!(16)),
        ("/merge_size", json!(2)),
        ("/temporal_patch_size", json!(2)),
        ("/image_mean", json!([0.5, 0.5, 0.5])),
        ("/image_std", json!([0.5, 0.5, 0.5])),
        ("/resample", json!(3)),
    ];
    for (at, want) in want {
        let got = config["image_processor"].pointer(at);
        // An absent `resample` means BICUBIC, which is 3.
        let got = got.or((at == "/resample").then_some(&want));
        if got != Some(&want) {
            let (path, key) = (path.display(), at.replace('/', "."));
            let got = got.map_or("absent".into(), Value::to_string);
            let why = format!("{path}: image_processor{key} is {got}, tessera uses {want}");
            return Err(why.into());
        }
    }
    Ok(())
}

/// Fails unless the chat template renders as `chat_text` writes.
fn check_template(lora: &Path) -> Result<(), Error> {
    let path = lora.join("chat_template.jinja");
    let source = read(&path)?;
    let mut env = minijinja::Environment::new();
    // Hugging Face renders chat templates with these settings.
    let syntax = SyntaxConfig::builder()
        .trim_blocks(true)
        .lstrip_blocks(true)
        .build()?;
    env.set_syntax(syntax);
    let image = json!({"type": "image"});
    let user = json!([image, image, {"type": "text", "text": "U"}]);
    let messages = json!([{"role": "system", "content": "S"}, {"role": "user", "content": user}]);
    let context = json!({"messages": messages, "add_generation_prompt": true});
    let got = (env.render_str(&source, Serde(&context)))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let want = chat_text("S", "U", 2);
    if got != want {
        let path = path.display();
        return Err(format!("{path} renders {got:?}, tessera writes {want:?}").into());
    }
    Ok(())
}

/// Fetches the adapter files `mode` reads into hub snapshot `dir`.
fn fetch_adapter(
    dir: &Path,
    mode: &MagicMode,
    settings: &Settings,
    progress: &Progress,
) -> Result<(), Error> {
    let names: &[&str] = match mode {
        MagicMode::Local | MagicMode::Auto => &LORA_FILES,
        MagicMode::Remote { .. } => &SERVER_FILES,
        MagicMode::Off | MagicMode::Hosted { .. } => &[],
    };
    let cache = settings.recipes.as_deref();
    let Some((repo, commit)) = cache.and_then(|c| tessera_recipe::snapshot_spec(c, dir)) else {
        return Ok(());
    };
    for name in names {
        let file = format!("{LORA_SUBFOLDER}/{name}");
        let path = dir.join(&file);
        if path.is_file() {
            continue;
        }
        let token = settings.hf_token.as_deref();
        let Err(e) = tessera_recipe::fetch_as(&repo, &commit, &file, &path, token, progress) else {
            continue;
        };
        let why = format!("{repo} has no {file}: {e}");
        match mode {
            MagicMode::Auto => progress.note(&format!("magic prompt off: {why}")),
            _ => return Err(why.into()),
        }
        return Ok(());
    }
    Ok(())
}

/// Opens the backend `opts.magic_mode` picks, or `None`.
pub(crate) fn open_engine(
    dir: &Path,
    opts: &IdeogramOptions,
    overrides: &Overrides,
    settings: &Settings,
    progress: &Progress,
    context: Option<Arc<LocalContext>>,
) -> Result<Option<MagicEngine>, Error> {
    let lora_dir = dir.join(LORA_SUBFOLDER);
    match &opts.magic_mode {
        MagicMode::Off => Ok(None),
        MagicMode::Hosted {
            preset,
            api_key,
            strip_bboxes,
        } => Ok(Some(MagicEngine::Hosted(HostedMagicPrompt::new(
            preset,
            api_key.clone(),
            *strip_bboxes,
        )))),
        MagicMode::Remote {
            url,
            model,
            api_key,
        } => Ok(Some(MagicEngine::Remote(RemoteMagicPrompt::open(
            url.clone(),
            model.clone(),
            api_key.clone(),
            &lora_dir,
        )?))),
        MagicMode::Local | MagicMode::Auto => {
            if !has_adapter(dir) {
                if opts.magic_mode == MagicMode::Auto {
                    let dir = dir.display();
                    progress.note(&format!(
                        "magic prompt off: no {LORA_SUBFOLDER} under {dir}"
                    ));
                    return Ok(None);
                }
                return Err(
                    format!("missing {LORA_SUBFOLDER} adapter under {}", dir.display()).into(),
                );
            }
            let local = LocalMagicPrompt::open(
                [&dir.join("text_encoder"), &lora_dir],
                opts,
                &overrides.under("text_encoder"),
                settings,
                progress,
                context.ok_or("local Magic Prompt needs a context plan")?,
            )?;
            let (body, head) = (&opts.magic_dtype, &opts.magic_head_dtype);
            progress.note(&format!("magic prompt: {body} body, {head} head"));
            Ok(Some(MagicEngine::Local(local)))
        }
    }
}

/// The local plan, or `None` once Auto turns it off.
pub(crate) fn plan_local(
    dir: &Path,
    budget: (u64, bool, &[u64], u64),
    opts: &IdeogramOptions,
    overrides: &Overrides,
    progress: &Progress,
) -> Result<Option<(u64, LocalContext)>, Error> {
    match planned_bytes(dir, budget, opts, &overrides.under("text_encoder")) {
        Ok(plan) => Ok(Some(plan)),
        Err(e) if opts.magic_mode == MagicMode::Auto => {
            progress.note(&format!("magic prompt off: {e}"));
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// The rewriter's tokenizer and system prompts, with the model's positions.
pub(crate) fn rewriter(dir: &Path, overrides: &Overrides) -> Result<Rewriter, Error> {
    let config = dir.join("text_encoder").join("config.json");
    let cfg: Value = serde_json::from_str(&overrides.merged("config.json", &config)?)?;
    let max = cfg["text_config"]["max_position_embeddings"].as_u64();
    let adapter = dir.join(LORA_SUBFOLDER);
    Ok(Rewriter {
        tokenizer: Hf::open_dir(&adapter)?,
        prompts: SystemPrompts::load(&adapter)?,
        limit: max.ok_or("text encoder config has no max_position_embeddings")? as usize,
    })
}

/// Initial local allocation and bounds for lazy KV growth.
pub(crate) fn planned_bytes(
    dir: &Path,
    (memory, integrated, stages, headroom): (u64, bool, &[u64], u64),
    opts: &IdeogramOptions,
    overrides: &Overrides,
) -> Result<(u64, LocalContext), Error> {
    let text_dir = dir.join("text_encoder");
    let cfg: Value =
        serde_json::from_str(&overrides.merged("config.json", &text_dir.join("config.json"))?)?;
    let (t, v) = (&cfg["text_config"], &cfg["vision_config"]);
    let n = |c: &Value, key: &str| -> Result<usize, Error> {
        let got = c.get(key).and_then(Value::as_u64);
        Ok(got.ok_or_else(|| format!("text encoder config has no {key}"))? as usize)
    };
    let form = |dtype: &str| -> Result<&dyn Load, Error> {
        Ok(named(dtype).ok_or_else(|| format!("unknown magic prompt dtype {dtype}"))?)
    };
    let (h, layers, vocab) = (
        n(t, "hidden_size")?,
        n(t, "num_hidden_layers")?,
        n(t, "vocab_size")?,
    );
    let (q, kv) = (n(t, "num_attention_heads")?, n(t, "num_key_value_heads")?);
    let (q, kv) = (q * n(t, "head_dim")?, kv * n(t, "head_dim")?);
    let body = layers * (2 * h * (q + kv) + 3 * h * n(t, "intermediate_size")?);
    let (vh, depth) = (n(v, "hidden_size")?, n(v, "depth")?);
    let merged = vh * n(v, "spatial_merge_size")?.pow(2);
    let mergers = 1 + v["deepstack_visual_indexes"].as_array().map_or(0, Vec::len);
    let blocks = depth * (4 * vh * vh + 2 * vh * n(v, "intermediate_size")?);
    let hidden = n(v, "out_hidden_size")?;
    let vision = blocks + mergers * merged * (merged + hidden);
    let mut rewriter = rewriter(dir, overrides)?;
    let mut system = 0;
    for text in rewriter.prompts.all() {
        let ids = rewriter.tokenizer.encode_special(&chat_text(text, "", 0))?;
        system = system.max(ids.len());
    }
    let (slots, spare) = match opts.magic_prefix_cache {
        true => (1, system),
        false => (opts.magic_slots, 0),
    };
    let row = form("bf16")?.bytes(layers * 2 * kv) as u64;
    let row_bytes = row
        .checked_mul(slots as u64)
        .ok_or("Magic Prompt KV size overflow")?;
    let weights = form(&opts.magic_dtype)?.bytes(body)
        + form(&opts.magic_head_dtype)?.bytes(vocab * h)
        + form("bf16")?.bytes(vocab * h + vision);
    let fixed = weights as u64 + spare as u64 * row;
    let max = rewriter.limit;
    let base = (system + BRIEF_TOKENS.max(RAW_TOKENS))
        .next_multiple_of(IMAGE_TOKENS)
        .min(max);
    let initial_bytes = fixed.saturating_add(row_bytes.saturating_mul(base as u64));
    // Match the pipeline's resident and offload decisions.
    let budget = match integrated {
        true => memory / 2,
        false => memory.saturating_sub(headroom),
    };
    let all = stages.iter().sum::<u64>();
    let largest = stages.iter().max().copied().unwrap_or(0);
    let resident = match integrated && all.saturating_add(initial_bytes) > budget {
        false => all,
        true if largest.saturating_add(initial_bytes) <= budget => largest,
        true => 0,
    };
    let available = budget.saturating_sub(resident).saturating_sub(fixed);
    let rows = available
        .checked_div(row_bytes)
        .ok_or("empty Magic Prompt KV layout")?;
    rewriter.limit = max.min(rows as usize);
    let initial = base.min(rewriter.limit);
    let context = LocalContext {
        rewriter,
        initial,
        spare,
        row_bytes,
        visual_width: (mergers * hidden) as u64,
    };
    // The shortest text-to-image request must fit both calls.
    context.rewriter.check("", "1:1", &[])?;
    Ok((fixed + initial as u64 * row_bytes, context))
}
