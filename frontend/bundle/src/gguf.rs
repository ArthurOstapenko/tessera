//! One GGUF file: graph, weights, tokenizer and template.

use crate::names::Rule;
use crate::{Bundle, ChatConfig, Overrides};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use tessera_checkpoint::Gguf;
use tessera_engine::decoder::{Config, Scales};
use tessera_engine::form::{F32_FORM, Load, named};
use tessera_engine::{Graph, PathSeg, Pins, Stack, Steps};
use tessera_tokenize::hf::Hf;

type Failure = Box<dyn std::error::Error + Send + Sync>;

/// The stack's sizes, under the file's own architecture prefix.
fn config(gguf: &Gguf, arch: &str, slots: u64, context: u64) -> Result<Config, Failure> {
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
    let config = Config {
        stack: Stack {
            vocab,
            hidden,
            layers: integer("block_count")?,
            heads,
            head_dim: head_dim(integer("attention.key_length").ok(), hidden, heads),
            ffn: integer("feed_forward_length")?,
            max_seqs: slots,
            max_context: context,
            steps: Steps::Plain,
            taps: Vec::new(),
        },
        kv_heads: integer("attention.head_count_kv")?,
        rope_theta: float("rope.freq_base")?,
        eps: float("attention.layer_norm_rms_epsilon")?,
        experts: 0,
        top_k: 0,
        scales: Scales::default(),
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

pub(crate) fn pins(graph: &Graph, forms: &[&'static dyn Load], layers: u64) -> Pins {
    let mut counts = BTreeMap::new();
    for f in forms {
        *counts.entry(f.name()).or_insert(0) += 1;
    }
    let base = counts
        .into_iter()
        .max_by_key(|(_, n)| *n)
        .and_then(|(name, _)| named(name))
        .unwrap_or(F32_FORM);
    let mut pins = Pins::all(base);
    let mut fields: BTreeMap<String, Vec<(u64, &'static dyn Load)>> = BTreeMap::new();
    for (w, &f) in graph.weights.iter().zip(forms) {
        if let [PathSeg::Field(root), PathSeg::Index(i), rest @ ..] = w.path.as_slice()
            && root == "layers"
        {
            let field = PathSeg::dotted(rest);
            fields.entry(field).or_default().push((*i as u64, f));
        }
    }
    for (field, mut values) in fields {
        values.sort_by_key(|(i, _)| *i);
        let f = values[0].1;
        let uniform = values.len() as u64 == layers
            && values
                .iter()
                .enumerate()
                .all(|(at, (i, other))| *i == at as u64 && other.name() == f.name());
        if uniform && f.name() != base.name() {
            pins = pins.pin(&format!("layers.*.{field}"), f);
        }
    }
    for (w, &f) in graph.weights.iter().zip(forms) {
        if pins.form(&w.path).name() != f.name() {
            pins = pins.pin(&PathSeg::dotted(&w.path), f);
        }
    }
    for (w, &f) in graph.weights.iter().zip(forms) {
        debug_assert_eq!(pins.form(&w.path), f);
    }
    pins
}

fn tokenizer(gguf: &Gguf) -> Result<Hf, Failure> {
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
    for (id, (token, ty)) in tokens.iter().zip(types).enumerate() {
        match ty {
            1 => {
                vocab.insert((*token).into(), json!(id));
            }
            3 | 4 => added.push(json!({
                "id": id, "content": token, "special": ty == 3,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false,
            })),
            _ => {}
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
    let byte = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
    let pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let data = json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added, "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": false}, byte.clone()
        ]},
        "post_processor": byte.clone(), "decoder": byte,
        "model": {"type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false,
            "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": merges}
    });
    Hf::from_json(&serde_json::to_vec(&data)?)
}

pub(crate) fn load(
    path: &Path,
    slots: u64,
    context: u64,
    user: &[Rule],
    steps: Steps,
    overrides: &Overrides,
) -> Result<Bundle, Failure> {
    let gguf = Gguf::open(path)?;
    let arch = gguf
        .str("general.architecture")
        .ok_or("a GGUF file names its architecture")?;
    let mut config = config(&gguf, arch, slots, context)?;
    config.stack.steps = steps;
    // An output table unlike the embedding is the head's own.
    config.tied =
        !gguf.has("output.weight") || gguf.same_bytes("output.weight", "token_embd.weight")?;
    let spec = crate::arch::find(arch).ok_or_else(|| crate::arch::unknown(arch))?;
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
        text: json!({ "chat_template": s }).to_string(),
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
    let (graph, weights, pins) = crate::streamed(graph, Box::new(gguf), layers, user.to_vec())?;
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
