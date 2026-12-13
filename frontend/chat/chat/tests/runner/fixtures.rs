//! Validates `fixtures/hf/` provenance, hashes, and pre-rendered HF parity.

use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use tessera_chat::{Chat, ChatSettings, Message, RenderOptions, ResponseParser, Template};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Provenance {
    repo: String,
    revision: String,
    license: String,
    files: BTreeMap<String, String>,
    #[serde(default)]
    transformers_version: Option<String>,
    #[serde(default)]
    rendered: BTreeMap<String, RenderedEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RenderedEntry {
    input: String,
    sha256: String,
    #[serde(default)]
    options: RenderedOpts,
    #[serde(default)]
    clock: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RenderedOpts {
    enable_thinking: Option<bool>,
    reasoning_effort: Option<String>,
    clear_thinking: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConvoFile {
    #[serde(default)]
    tools: Vec<Value>,
    messages: Vec<Message>,
}

/// Checks every directory under `fixtures/hf/`.
pub fn check_hf(ws_root: &Path) {
    let hf_dir = ws_root.join("fixtures/hf");
    let mut dirs = Vec::new();
    for item in std::fs::read_dir(&hf_dir).unwrap_or_else(|e| panic!("{}: {e}", hf_dir.display())) {
        let path = item.expect("a directory entry").path();
        if path.is_dir() {
            dirs.push(path);
        }
    }
    dirs.sort();
    assert!(!dirs.is_empty(), "{}: empty fixtures dir", hf_dir.display());
    let mut failed = Vec::new();
    for dir in dirs {
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        if let Err(e) = check_model(ws_root, &dir) {
            failed.push(format!("fixtures/hf/{name}: {e}"));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

fn check_model(ws_root: &Path, dir: &Path) -> Result<(), String> {
    let prov_text = std::fs::read_to_string(dir.join("provenance.json"))
        .map_err(|e| format!("provenance.json: {e}"))?;
    let prov: Provenance =
        serde_json::from_str(&prov_text).map_err(|e| format!("provenance.json: {e}"))?;
    if !prov.repo.contains('/') {
        return Err(format!("invalid repo {:?}", prov.repo));
    }
    if prov.revision.len() != 40
        || !prov
            .revision
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(format!(
            "revision must be 40-char hex, got {:?}",
            prov.revision
        ));
    }
    if prov.license.trim().is_empty() {
        return Err("empty license".into());
    }
    if prov.files.is_empty() {
        return Err("files map is empty".into());
    }
    check_hashes(dir, &prov.files)?;
    check_unlisted(dir, &prov)?;
    if !prov.rendered.is_empty() && prov.transformers_version.is_none() {
        return Err("rendered entries require transformers_version".into());
    }
    for (rel, entry) in &prov.rendered {
        let raw = std::fs::read(dir.join(rel)).map_err(|e| format!("{rel}: {e}"))?;
        let got_hash = sha256_hex(&raw);
        if got_hash != entry.sha256 {
            return Err(format!("{rel}: sha256 {got_hash}, want {}", entry.sha256));
        }
        let want = String::from_utf8(raw).map_err(|e| format!("{rel}: {e}"))?;
        let got = render_fixture(ws_root, dir, entry)?;
        if got != want {
            return Err(format!(
                "{rel}: render mismatch:\n  got:  {got:?}\n  want: {want:?}"
            ));
        }
    }
    Ok(())
}

fn render_fixture(ws_root: &Path, dir: &Path, entry: &RenderedEntry) -> Result<String, String> {
    let tok_text = std::fs::read_to_string(dir.join("tokenizer_config.json"))
        .map_err(|e| format!("tokenizer_config.json: {e}"))?;
    let chat = match &entry.clock {
        Some(ts) => {
            let cfg = ChatSettings::read(dir, &tok_text).map_err(|e| e.to_string())?;
            let src = cfg.source.ok_or("missing chat template")?;
            let fixed: jiff::Zoned = ts.parse().map_err(|e| format!("clock: {e}"))?;
            let tmpl = Template::with_clock(src, Arc::new(move || fixed.clone()))
                .map_err(|e| e.to_string())?
                .with_tokens(cfg.bos_token, cfg.eos_token);
            let own = ResponseParser::from_config(&tok_text).map_err(|e| e.to_string())?;
            Chat::with_parser(Some(tmpl), own).map_err(|e| e.to_string())?
        }
        None => Chat::from_config(dir, &tok_text).map_err(|e| e.to_string())?,
    };
    let tmpl = chat.template.as_ref().ok_or("missing template")?;
    let convo_text = std::fs::read_to_string(ws_root.join(&entry.input))
        .map_err(|e| format!("{}: {e}", entry.input))?;
    let convo: ConvoFile =
        serde_json::from_str(&convo_text).map_err(|e| format!("{}: {e}", entry.input))?;
    let opts = RenderOptions {
        think: entry.options.enable_thinking,
        clear_thinking: entry.options.clear_thinking,
        reasoning_effort: entry.options.reasoning_effort.as_deref(),
        tools: &convo.tools,
    };
    tmpl.render_options(&convo.messages, &opts)
        .map_err(|e| format!("render: {e}"))
}

fn check_hashes(dir: &Path, files: &BTreeMap<String, String>) -> Result<(), String> {
    for (rel, want) in files {
        let raw = std::fs::read(dir.join(rel)).map_err(|e| format!("{rel}: {e}"))?;
        let got = sha256_hex(&raw);
        if &got != want {
            return Err(format!("{rel}: sha256 {got}, want {want}"));
        }
    }
    Ok(())
}

fn check_unlisted(dir: &Path, prov: &Provenance) -> Result<(), String> {
    for item in std::fs::read_dir(dir).map_err(|e| e.to_string())? {
        let name = item
            .map_err(|e| e.to_string())?
            .file_name()
            .to_string_lossy()
            .into_owned();
        if name == "provenance.json" || name == "rendered" {
            continue;
        }
        if !prov.files.contains_key(&name) {
            return Err(format!("unlisted file {name}"));
        }
    }
    let rend = dir.join("rendered");
    if rend.is_dir() {
        for item in std::fs::read_dir(&rend).map_err(|e| e.to_string())? {
            let name = item
                .map_err(|e| e.to_string())?
                .file_name()
                .to_string_lossy()
                .into_owned();
            let key = format!("rendered/{name}");
            if !prov.rendered.contains_key(&key) {
                return Err(format!("unlisted rendered file {key}"));
            }
        }
    }
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}
