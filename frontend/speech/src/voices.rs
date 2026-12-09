//! Persistent JSON store for uploaded Drama-3 reference voices.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// One encoded voice stored under `<voices_dir>/<name>.json`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub(crate) struct VoiceRecord {
    pub name: String,
    pub text: String,
    pub codes: Vec<i32>,
    pub frames: usize,
    pub sample_rate: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_embed: Option<Vec<f32>>,
}

/// Default voice store directory, overridable by `TESSERA_VOICES_DIR`.
pub(crate) fn default_dir() -> PathBuf {
    tessera_frontend_settings::voices_dir()
}

/// Checks voice name length, reserved names, and allowed characters.
pub(crate) fn validate_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > 128 {
        return Err("voice name must be 1..=128 characters".into());
    }
    if name == "default" || name == "." || name == ".." || name.starts_with('.') {
        return Err(format!("invalid voice name {name:?}"));
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err(format!(
            "voice name must contain only [A-Za-z0-9._-], got {name:?}"
        ));
    }
    Ok(())
}

fn voice_path(dir: &Path, name: &str) -> Result<PathBuf, String> {
    validate_name(name)?;
    Ok(dir.join(format!("{name}.json")))
}

/// Atomically writes a voice record to disk.
pub(crate) fn save_voice(dir: &Path, record: &VoiceRecord) -> Result<(), String> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = voice_path(dir, &record.name)?;
    std::fs::create_dir_all(dir).map_err(|e| format!("create voices dir: {e}"))?;
    let bytes = serde_json::to_vec(record).map_err(|e| format!("serialize voice: {e}"))?;
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(".{}.{}.{seq}.tmp", record.name, std::process::id()));
    std::fs::write(&tmp, &bytes).map_err(|e| format!("write voice temp: {e}"))?;
    std::fs::rename(&tmp, &path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("commit voice file: {e}")
    })
}

/// Reads one stored voice record, returning `None` if absent.
pub(crate) fn load_voice(dir: &Path, name: &str) -> Result<Option<VoiceRecord>, String> {
    let path = voice_path(dir, name)?;
    match std::fs::read(&path) {
        Ok(bytes) => {
            let rec = serde_json::from_slice(&bytes)
                .map_err(|e| format!("corrupt voice {name:?}: {e}"))?;
            Ok(Some(rec))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("read voice {name:?}: {e}")),
    }
}

/// Lists all stored voices sorted by name.
pub(crate) fn list_voices(dir: &Path) -> Result<Vec<VoiceRecord>, String> {
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("list voices dir: {e}")),
    };
    let mut out = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("read voices entry: {e}"))?;
        let path = entry.path();
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if fname.starts_with('.') || !fname.ends_with(".json") {
            continue;
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let rec: VoiceRecord =
            serde_json::from_slice(&bytes).map_err(|e| format!("parse {}: {e}", path.display()))?;
        out.push(rec);
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

/// Deletes a voice file, returning whether it existed.
pub(crate) fn delete_voice(dir: &Path, name: &str) -> Result<bool, String> {
    let path = voice_path(dir, name)?;
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(format!("delete voice {name:?}: {e}")),
    }
}
