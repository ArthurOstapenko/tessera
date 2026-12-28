//! One GGUF file: graph, weights, tokenizer and template.

use serde_json::{Map, Value, json};
use std::path::Path;
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::{Bundle, ChatConfig, Overrides, rope};
use tessera_checkpoint::{Error as Read, Gguf, Meta, Offer, Slice};
use tessera_engine::decoder::{Config, Scales};
use tessera_engine::rope_scale::{Base, Params, Scaled, scale};
use tessera_engine::{Stack, Steps};
use tessera_tokenize::hf::Hf;

type Failure = Box<dyn std::error::Error + Send + Sync>;

/// Architectures whose q and k rows llama.cpp interleaves per head.
const INTERLEAVED: [&str; 3] = ["llama", "granite", "granitemoe"];

/// The file's scaled rotation. llama3 factors sit in `rope_freqs`.
fn rope_scale(gguf: &Gguf, arch: &str, theta: f32, dim: u64) -> Result<Option<Scaled>, Failure> {
    let base = Base {
        theta: f64::from(theta),
        dim,
        max_positions: None,
    };
    if gguf.has("rope_freqs.weight") {
        let factors = gguf.floats("rope_freqs.weight")?;
        let plain = base.inv_freq();
        if factors.len() != plain.len() {
            return Err(format!("rope_freqs.weight needs {} factors", plain.len()).into());
        }
        let inv_freq = plain.iter().zip(&factors).map(|(f, d)| f / f64::from(*d));
        return Ok(Some(Scaled {
            inv_freq: inv_freq.collect(),
            attention: 1.0,
        }));
    }
    match gguf.str(&format!("{arch}.rope.scaling.type")) {
        None | Some("none") => Ok(None),
        Some("linear") => {
            let factor = gguf
                .f32(&format!("{arch}.rope.scaling.factor"))
                .ok_or_else(|| format!("missing {arch}.rope.scaling.factor"))?;
            let p = Params {
                rope_type: Some("linear".into()),
                factor: Some(f64::from(factor)),
                ..Params::default()
            };
            Ok(Some(scale(&p, &base)?))
        }
        Some(kind) => Err(format!("{arch}.rope.scaling.type {kind} is not supported").into()),
    }
}

/// GGUF file with q and k rows read in halves.
struct Halves {
    gguf: Gguf,
    /// Query heads, then key heads.
    heads: [usize; 2],
}

impl Halves {
    /// Rows and heads of `name`, when llama.cpp interleaved its rows.
    fn layout(&self, name: &str) -> Result<Option<(usize, usize)>, Read> {
        let heads = match name.rsplit_once(".attn_").map(|(_, tail)| tail) {
            Some("q.weight" | "q.bias") => self.heads[0],
            Some("k.weight" | "k.bias") => self.heads[1],
            _ => return Ok(None),
        };
        let dims = self.gguf.dims(name)?;
        let rows = match dims {
            [rows] => *rows,
            [_, outer @ ..] => outer.iter().product(),
            [] => 0,
        } as usize;
        if rows == 0 || !rows.is_multiple_of(2 * heads) {
            return Err(Read::Format(format!(
                "{name}: {rows} rows for {heads} heads"
            )));
        }
        Ok(Some((rows, heads)))
    }

    /// `data` of `name` with its rows put back in halves.
    fn whole<T: Copy>(&self, name: &str, data: Vec<T>) -> Result<Vec<T>, Read> {
        match self.layout(name)? {
            Some((rows, heads)) => Ok(unweave(&data, rows, heads)),
            None => Ok(data),
        }
    }
}

impl Offer for Halves {
    fn slices(&self) -> Vec<Slice> {
        self.gguf.slices()
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, Read> {
        self.whole(name, self.gguf.floats(name)?)
    }

    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<f32>, Read> {
        match self.layout(name)? {
            Some((n, _)) => cut(name, &self.floats(name)?, n, rows),
            None => self.gguf.float_rows(name, rows),
        }
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, Read> {
        self.whole(name, self.gguf.packed(name)?)
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Read> {
        match self.layout(name)? {
            Some((n, _)) => cut(name, &self.packed(name)?, n, rows),
            None => self.gguf.packed_rows(name, rows),
        }
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Read> {
        match self.layout(name)? {
            Some(_) => self.packed_rows(name, rows),
            None => self.gguf.packed_share(name, rows),
        }
    }

    tessera_checkpoint::forward_offer!(self.gguf, name => name; origin, max_readers);
}

/// Rows `at` from `data` that holds `rows` rows.
fn cut<T: Copy>(name: &str, data: &[T], rows: usize, at: (usize, usize)) -> Result<Vec<T>, Read> {
    let width = data.len() / rows;
    let span = at.0 * width..(at.0 + at.1) * width;
    let part = data
        .get(span)
        .ok_or_else(|| Read::Format(format!("{name}: rows {}..{} of {rows}", at.0, at.0 + at.1)))?;
    Ok(part.to_vec())
}

/// Moves each head's interleaved row pairs back to two halves.
pub(crate) fn unweave<T: Copy>(data: &[T], rows: usize, heads: usize) -> Vec<T> {
    let width = data.len() / rows;
    let half = rows / heads / 2;
    let mut out = Vec::with_capacity(data.len());
    for head in 0..heads {
        for side in 0..2 {
            for j in 0..half {
                let row = head * 2 * half + 2 * j + side;
                out.extend_from_slice(&data[row * width..(row + 1) * width]);
            }
        }
    }
    out
}

/// The stack's sizes, under the file's own architecture prefix.
pub(crate) fn config(gguf: &Gguf, arch: &str, slots: u64, context: u64) -> Result<Config, Failure> {
    let integer = |key: &str| {
        gguf.u64(&format!("{arch}.{key}"))
            .filter(|n| *n > 0)
            .ok_or_else(|| format!("missing or invalid {arch}.{key}"))
    };
    let float = |key: &str| {
        gguf.f32(&format!("{arch}.{key}"))
            .filter(|n| n.is_finite() && *n > 0.)
            .ok_or_else(|| format!("missing or invalid {arch}.{key}"))
    };
    let hidden = integer("embedding_length")?;
    let heads = integer("attention.head_count")?;
    let vocab = match gguf.u64(&format!("{arch}.vocab_size")) {
        Some(n) => n,
        None => gguf.elements("token_embd.weight")? as u64 / hidden,
    };
    let head_dim = head_dim(integer("attention.key_length").ok(), hidden, heads);
    let rope_theta = float("rope.freq_base")?;
    // Granite's multipliers, under llama.cpp's key names.
    let scale = |key: &str| float(key).ok();
    let config = Config {
        stack: Stack {
            vocab,
            hidden,
            layers: integer("block_count")?,
            heads,
            head_dim,
            ffn: integer("feed_forward_length")?,
            max_seqs: slots,
            max_context: context,
            steps: Steps::Plain,
            taps: Vec::new(),
        },
        kv_heads: integer("attention.head_count_kv")?,
        rope_theta,
        rope_scale: rope_scale(gguf, arch, rope_theta, head_dim)?,
        eps: float("attention.layer_norm_rms_epsilon")?,
        experts: 0,
        top_k: 0,
        scales: Scales {
            embed: scale("embedding_scale").unwrap_or(1.0),
            attention: scale("attention.scale"),
            residual: scale("residual_scale").unwrap_or(1.0),
            logits: 1.0 / scale("logit_scale").unwrap_or(1.0),
        },
        tied: true,
    };
    if vocab == 0
        || slots == 0
        || context == 0
        || !config.stack.heads.is_multiple_of(config.kv_heads)
    {
        return Err(format!("invalid {arch} dimensions").into());
    }
    Ok(config)
}

pub(crate) fn tokenizer(gguf: &Gguf) -> Result<Hf, Failure> {
    let tokens = gguf
        .strs("tokenizer.ggml.tokens")
        .ok_or("missing tokenizer tokens")?;
    let types = match gguf.meta("tokenizer.ggml.token_type") {
        Some(_) => gguf
            .u32s("tokenizer.ggml.token_type")
            .ok_or("invalid token types")?,
        None => vec![1; tokens.len()],
    };
    if tokens.len() != types.len() {
        return Err("token type count differs from token count".into());
    }
    let mut vocab = Map::new();
    let mut added = Vec::new();
    // Every token enters the vocab and keeps its id.
    for (id, (token, ty)) in tokens.iter().zip(types).enumerate() {
        vocab.insert((*token).into(), json!(id));
        if matches!(ty, 3 | 4) {
            added.push(json!({
                "id": id, "content": token, "special": ty == 3,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false,
            }));
        }
    }
    let raw = gguf
        .strs("tokenizer.ggml.merges")
        .ok_or("missing tokenizer merges")?;
    let merges = raw
        .iter()
        .map(|s| {
            let (a, b) = s.split_once(' ').ok_or("invalid tokenizer merge")?;
            Ok::<_, Failure>(json!([a, b]))
        })
        .collect::<Result<Vec<Value>, _>>()?;
    let (normalizer, pre, ignore_merges) = splits(gguf.str("tokenizer.ggml.pre"));
    let byte = byte_level(false);
    let post = match bos_id(gguf)? {
        Some(id) => {
            let bos = *tokens.get(id).ok_or("bos_token_id past the vocab")?;
            let mut specials = Map::new();
            specials.insert(bos.into(), json!({"id": bos, "ids": [id], "tokens": [bos]}));
            let piece = |t: u32| json!({"SpecialToken": {"id": bos, "type_id": t}});
            let seq = |s: &str, t: u32| json!({"Sequence": {"id": s, "type_id": t}});
            json!({"type": "Sequence", "processors": [byte, {"type": "TemplateProcessing",
                "single": [piece(0), seq("A", 0)],
                "pair": [piece(0), seq("A", 0), piece(1), seq("B", 1)],
                "special_tokens": specials}]})
        }
        None => byte.clone(),
    };
    let data = json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added, "normalizer": normalizer, "pre_tokenizer": pre,
        "post_processor": post, "decoder": byte,
        "model": {"type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false,
            "byte_fallback": false, "ignore_merges": ignore_merges, "vocab": vocab, "merges": merges}
    });
    Hf::from_json(&serde_json::to_vec(&data)?)
}

/// The BOS id, when the file sets `add_bos_token`.
fn bos_id(gguf: &Gguf) -> Result<Option<usize>, Failure> {
    match gguf.meta("tokenizer.ggml.add_bos_token") {
        None | Some(Meta::Bool(false)) => Ok(None),
        Some(Meta::Bool(true)) => {
            let id = gguf.u64("tokenizer.ggml.bos_token_id");
            Ok(Some(usize::try_from(id.ok_or("missing bos_token_id")?)?))
        }
        Some(_) => Err("invalid add_bos_token".into()),
    }
}

/// Llama 3's split pattern, from its `tokenizer.json`.
const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Qwen2's split pattern, from its `tokenizer.json`.
const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn byte_level(regex: bool) -> Value {
    json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": regex})
}

/// Normalizer, pre-tokenizer and `ignore_merges` for `tokenizer.ggml.pre`.
fn splits(pre: Option<&str>) -> (Value, Value, bool) {
    let split = |pattern: &str| json!({"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": false});
    let seq = |first: Value, regex| json!({"type": "Sequence", "pretokenizers": [first, byte_level(regex)]});
    match pre {
        Some("llama-bpe") => (Value::Null, seq(split(LLAMA3), false), true),
        Some("smollm" | "refact") => {
            let digits = json!({"type": "Digits", "individual_digits": true});
            (Value::Null, seq(digits, true), false)
        }
        // Qwen2, and any value not listed above.
        _ => (json!({"type": "NFC"}), seq(split(QWEN2), false), false),
    }
}

/// True if the file starts with the GGUF magic.
fn reads(path: &Path) -> bool {
    let mut magic = [0u8; 4];
    let file = std::fs::File::open(path);
    file.is_ok_and(|mut f| {
        std::io::Read::read_exact(&mut f, &mut magic).is_ok() && &magic == b"GGUF"
    })
}

tessera_bundle_core::arch::register! {
    [tessera_bundle_core::arch::FILE_OPENERS]: Detect<tessera_bundle_core::arch::FileOpener>,
    "gguf" => tessera_bundle_core::arch::FileOpener { reads, load }
}

fn load(
    path: &Path,
    [slots, context]: [u64; 2],
    user: &[Rule],
    steps: Steps,
    overrides: &Overrides,
    taps: &[u64],
) -> Result<Bundle, Failure> {
    if !taps.is_empty() {
        return Err("gguf checkpoints do not support step taps yet".into());
    }
    let gguf = Gguf::open(path)?;
    let arch = gguf
        .str("general.architecture")
        .ok_or("a GGUF file names its architecture")?;
    let mut config = config(&gguf, arch, slots, context)?;
    config.stack.steps = steps;
    // An output table unlike the embedding is the head's own.
    config.tied =
        !gguf.has("output.weight") || gguf.same_bytes("output.weight", "token_embd.weight")?;
    let spec = tessera_bundle_core::arch::find(arch)
        .ok_or_else(|| tessera_bundle_core::arch::unknown(arch))?;
    let graph = (crate::family::decoder::family(arch)?.step)(&config);
    let layers = config.stack.layers;
    let template = match overrides.chat_template() {
        Some(source) => Some(source),
        None => match gguf.str("tokenizer.chat_template") {
            Some(source) => {
                verify_reference(arch, source, spec.templates(), overrides.trusts_template())?;
                Some(source)
            }
            None => None,
        },
    };
    let chat = template.map(|s| ChatConfig {
        dir: path.parent().unwrap_or(path).to_owned(),
        text: chat_text(&gguf, s),
    });
    let mut stop = Vec::new();
    for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
        if let Some(id) = gguf.u64(key) {
            let id = u32::try_from(id)?;
            if !stop.contains(&id) {
                stop.push(id);
            }
        }
    }
    let tokenizer = tokenizer(&gguf)?;
    let offer: Box<dyn Offer> = match INTERLEAVED.contains(&arch) {
        true => {
            let heads = [config.stack.heads, config.kv_heads].map(|n| n as usize);
            Box::new(Halves { gguf, heads })
        }
        false => Box::new(gguf),
    };
    let scaled = config.rope_scale.as_ref();
    let offer = rope::with_tables(offer, scaled, config.stack.max_context);
    let mut rules = rope::rules(scaled.is_some());
    rules.extend_from_slice(user);
    let (graph, weights, pins) = tessera_bundle_core::streamed(graph, offer, layers, rules)?;
    Ok(Bundle {
        graph,
        weights,
        pins: Some(pins),
        tokenizer,
        chat,
        stop,
        config: None,
        ple: None,
        vision: None,
        audio: None,
    })
}

/// Chat config for `template`, with the file's BOS and EOS.
pub(crate) fn chat_text(gguf: &Gguf, template: &str) -> String {
    let tokens = gguf.strs("tokenizer.ggml.tokens").unwrap_or_default();
    let named = |key: &str| {
        let id = usize::try_from(gguf.u64(key)?).ok()?;
        tokens.get(id).copied()
    };
    json!({
        "chat_template": template,
        "bos_token": named("tokenizer.ggml.bos_token_id"),
        "eos_token": named("tokenizer.ggml.eos_token_id"),
    })
    .to_string()
}

/// A head's width, where a file leaves it out.
fn head_dim(given: Option<u64>, hidden: u64, heads: u64) -> u64 {
    given.unwrap_or(hidden / heads)
}

/// Trimmed lines of `text`, normalized across line endings.
fn norm_lines(text: &str) -> Vec<&str> {
    text.trim()
        .lines()
        .map(|line| line.trim_end_matches([' ', '\t', '\r']))
        .collect()
}

/// First differing line between `source` and `reference`, 1-based.
fn first_diff(source: &str, reference: &str) -> (usize, String) {
    let got = norm_lines(source);
    let want = norm_lines(reference);
    let at = got
        .iter()
        .zip(&want)
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| got.len().min(want.len()));
    let line = got.get(at).copied().unwrap_or("<eof>");
    let mut preview: String = line.chars().take(80).collect();
    if line.chars().count() > 80 {
        preview.push_str("...");
    }
    (at + 1, preview)
}

/// Checks `source` against `arch`'s shipped reference chat templates.
fn verify_reference(arch: &str, source: &str, refs: &[&str], trust: bool) -> Result<(), String> {
    if trust {
        return Ok(());
    }
    if refs.is_empty() {
        return Err(format!(
            "gguf: no reference chat template for {arch}; pass --trust-chat-template"
        ));
    }
    let got = norm_lines(source);
    if refs.iter().any(|r| got == norm_lines(r)) {
        return Ok(());
    }
    let (line, preview) = refs
        .iter()
        .map(|r| first_diff(source, r))
        .max_by_key(|(line, _)| *line)
        .unwrap_or((1, String::new()));
    Err(format!(
        "gguf: chat template for {arch} differs from reference at line {line} ({preview:?}); pass --trust-chat-template or set a chat_template override"
    ))
}
