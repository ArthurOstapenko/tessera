//! Immutable steering profiles and exact request identities.

mod glp;

use crate::SteerNamespace;
use serde::de::{IntoDeserializer, MapAccess, Visitor, value::MapAccessDeserializer};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Project,
    Add,
    Rotate,
}

impl Mode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "project" => Ok(Self::Project),
            "add" => Ok(Self::Add),
            "rotate" => Ok(Self::Rotate),
            _ => Err(format!("invalid steering mode: {raw}")),
        }
    }

    pub fn code(self) -> f32 {
        match self {
            Self::Project => 0.0,
            Self::Add => 1.0,
            Self::Rotate => 2.0,
        }
    }

    fn range(self) -> std::ops::RangeInclusive<f64> {
        match self {
            Self::Project => 0.0..=4.0,
            Self::Add | Self::Rotate => -4.0..=4.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    Shared = 1,
    Full = 2,
}

#[derive(Debug)]
pub struct Profile {
    pub name: String,
    pub scope: Scope,
    pub mode: Mode,
    pub hidden_size: usize,
    pub layer_count: usize,
    pub layers: Vec<u32>,
    pub alphas: Vec<f32>,
    pub directions: Vec<f32>,
    pub manifest_sha256: [u8; 32],
    schedule: [u8; 32],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SteerSelection {
    pub slot: u32,
    pub scale_bits: u32,
    pub namespace: SteerNamespace,
}

#[derive(Debug, Clone, Default)]
pub struct SteeringPlan {
    profiles: Option<Arc<[Profile]>>,
    forced: Option<SteerSelection>,
}

#[derive(Clone, Copy)]
struct Model<'a> {
    hidden: usize,
    layers: usize,
    revision: Option<&'a str>,
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(2 * bytes.len());
    for b in bytes {
        write!(out, "{b:02x}").expect("write to string");
    }
    out
}

impl SteeringPlan {
    pub fn load(
        paths: &str,
        force: Option<f64>,
        hidden: usize,
        layers: usize,
        revision: Option<&str>,
    ) -> Result<Self, String> {
        Self::load_with_mode(paths, force, None, hidden, layers, revision)
    }

    pub fn load_with_mode(
        paths: &str,
        force: Option<f64>,
        mode: Option<Mode>,
        hidden: usize,
        layers: usize,
        revision: Option<&str>,
    ) -> Result<Self, String> {
        if paths.is_empty() && force.is_none() && mode.is_none() {
            return Ok(Self::default());
        }
        if paths.is_empty() {
            return Err("--steering-profile is required".into());
        }
        if force.is_some() && paths.contains(',') {
            return Err("--steering-force requires exactly one profile".into());
        }
        let model = Model {
            hidden,
            layers,
            revision,
        };
        let mut profiles = Vec::new();
        let mut names = HashSet::new();
        for path in paths.split(',').map(str::trim) {
            if path.is_empty() {
                return Err("empty steering profile path".into());
            }
            let mut profile = load_profile(Path::new(path), model)
                .map_err(|e| format!("steering profile {path}: {e}"))?;
            if let Some(m) = mode
                && m != profile.mode
            {
                profile.mode = m;
                let mut h = Sha256::new();
                h.update(profile.schedule);
                h.update([m as u8]);
                profile.schedule = h.finalize().into();
            }
            if !names.insert(profile.name.clone()) {
                return Err(format!("duplicate steering profile {}", profile.name));
            }
            u32::try_from(profiles.len()).map_err(|_| "steering slot overflow")?;
            profiles.push(profile);
        }
        let forced = if let Some(scale) = force {
            let range = profiles[0].mode.range();
            if !range.contains(&scale) || scale as f32 == 0.0 {
                return Err(format!(
                    "--steering-force requires a nonzero FP32 scale in {range:?}"
                ));
            }
            Some(profiles[0].select(0, scale as f32))
        } else {
            None
        };
        Ok(Self {
            profiles: Some(profiles.into()),
            forced,
        })
    }

    pub fn enabled(&self) -> bool {
        self.profiles.is_some()
    }

    pub fn profiles(&self) -> &[Profile] {
        self.profiles.as_deref().unwrap_or_default()
    }

    pub fn resolve(
        &self,
        name: Option<&str>,
        scale: Option<f64>,
    ) -> Result<SteerSelection, (String, &'static str)> {
        const PROFILE: &str = "steering_profile";
        const SCALE: &str = "steering_scale";
        let requested = if let Some(name) = name {
            let (slot, profile) = self
                .profiles()
                .iter()
                .enumerate()
                .find(|(_, p)| p.name == name)
                .ok_or_else(|| (format!("unknown {PROFILE}: {name}"), PROFILE))?;
            let scale = scale.unwrap_or(1.0);
            let range = profile.mode.range();
            if !range.contains(&scale) {
                return Err((format!("{SCALE} must be finite in {range:?}"), SCALE));
            }
            profile.select(slot as u32, scale as f32)
        } else if let Some(scale) = scale {
            if scale != 0.0 {
                return Err((format!("nonzero {SCALE} requires {PROFILE}"), SCALE));
            }
            SteerSelection::default()
        } else {
            return Ok(self.forced.unwrap_or_default());
        };
        if self.forced.is_some_and(|forced| forced != requested) {
            let field = if scale.is_some() { SCALE } else { PROFILE };
            return Err(("request conflicts with --steering-force".into(), field));
        }
        Ok(requested)
    }

    pub fn health(&self) -> Value {
        let profiles: Vec<_> = self
            .profiles()
            .iter()
            .map(|p| {
                json!({
                    "name": p.name,
                    "manifest_sha256": hex(&p.manifest_sha256),
                    "scope": p.scope,
                    "mode": p.mode,
                    "layers_count": p.layers.len(),
                    "hidden_size": p.hidden_size,
                    "layer_count": p.layer_count,
                })
            })
            .collect();
        json!({
            "enabled": self.enabled(),
            "forced": self.forced.is_some(),
            "forced_scale": self.forced.map(|s| f32::from_bits(s.scale_bits)),
            "profiles": profiles,
        })
    }
}

impl Profile {
    fn select(&self, slot: u32, scale: f32) -> SteerSelection {
        if scale == 0.0 {
            return SteerSelection::default();
        }
        let mut bytes = [0; 70];
        bytes[0] = 1;
        bytes[1..33].copy_from_slice(&self.manifest_sha256);
        bytes[33] = self.scope as u8;
        bytes[34..66].copy_from_slice(&self.schedule);
        bytes[66..].copy_from_slice(&scale.to_le_bytes());
        SteerSelection {
            slot,
            scale_bits: scale.to_bits(),
            namespace: SteerNamespace(bytes),
        }
    }
}

const MANIFEST: usize = 1 << 20;
const PAYLOAD: usize = 64 << 20;
// Each manifest byte can require six JSON bytes.
const HEADER: usize = 6 * MANIFEST + MANIFEST;

// Struct deserialization otherwise accepts positional arrays.
fn object<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<T, D::Error> {
    struct Fields<T>(std::marker::PhantomData<T>);

    impl<'de, T: Deserialize<'de>> Visitor<'de> for Fields<T> {
        type Value = T;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an object")
        }

        fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
            T::deserialize(MapAccessDeserializer::new(map))
        }
    }

    d.deserialize_map(Fields(std::marker::PhantomData))
}

fn keyword<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<T, D::Error> {
    T::deserialize(String::deserialize(d)?.into_deserializer())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Identity {
    name: String,
    revision: String,
    tokenizer_revision: String,
    weight_set: String,
    chat_template_sha256: String,
    hidden_size: u32,
    layer_count: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Directions {
    file: String,
    dtype: String,
    byte_count: usize,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Datasets {
    train: String,
    validation: String,
    #[serde(rename = "final")]
    final_set: String,
}

fn optional_hash<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    String::deserialize(d).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Provenance {
    extraction_tool: String,
    extraction_commit: String,
    #[serde(deserialize_with = "object")]
    dataset_manifests: Datasets,
    #[serde(default, deserialize_with = "optional_hash")]
    fit_sha256: Option<String>,
    #[serde(default, deserialize_with = "optional_hash")]
    capture_manifest_sha256: Option<String>,
    family: Option<String>,
    direction_layer: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema_version: u32,
    profile_name: String,
    #[serde(deserialize_with = "object")]
    model: Identity,
    #[serde(deserialize_with = "keyword")]
    scope: Scope,
    #[serde(default, deserialize_with = "keyword")]
    mode: Mode,
    layers: Vec<u32>,
    alphas: Vec<f64>,
    #[serde(deserialize_with = "object")]
    directions: Directions,
    #[serde(deserialize_with = "object")]
    provenance: Provenance,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tensor {
    dtype: String,
    shape: [usize; 2],
    #[serde(rename = "data_offsets")]
    span: [usize; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    format: String,
    #[serde(alias = "gr8_manifest", rename = "tessera_manifest")]
    manifest: String,
    manifest_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    #[serde(rename = "__metadata__", deserialize_with = "object")]
    metadata: Metadata,
    #[serde(deserialize_with = "object")]
    directions: Tensor,
}

fn bounded(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.len() > limit as u64 {
        return Err(format!("expected a regular file of at most {limit} bytes"));
    }
    let mut data = Vec::with_capacity(meta.len() as usize);
    file.take(meta.len() + 1)
        .read_to_end(&mut data)
        .map_err(|e| e.to_string())?;
    if data.len() as u64 != meta.len() {
        return Err("file length changed while reading".into());
    }
    Ok(data)
}

fn load_profile(path: &Path, model: Model<'_>) -> Result<Profile, String> {
    if path.is_dir() {
        let raw = bounded(&path.join("manifest.json"), MANIFEST)?;
        let payload = bounded(&path.join("directions.f32"), PAYLOAD)?;
        return manifest(&raw, &payload, model, None);
    }
    let data = bounded(path, HEADER + PAYLOAD + 8)?;
    if data.starts_with(b"GGUF") {
        return glp::load(&data, model);
    }
    let (len, rest) = data
        .split_first_chunk::<8>()
        .ok_or("truncated safetensors")?;
    let size = u64::from_le_bytes(*len);
    if size > HEADER as u64 || rest.first() != Some(&b'{') {
        return Err("invalid safetensors header".into());
    }
    let (raw, payload) = rest
        .split_at_checked(size as usize)
        .ok_or("short safetensors header")?;
    let header: Header = serde_json::from_slice(raw).map_err(|e| format!("safetensors: {e}"))?;
    let meta = header.metadata;
    if !matches!(
        meta.format.as_str(),
        "gr8-steering-profile-v1" | "tessera-steering-profile-v1"
    ) {
        return Err("unsupported steering format".into());
    }
    let bytes = meta.manifest.as_bytes();
    if hex(&Sha256::digest(bytes)) != meta.manifest_sha256 {
        return Err("manifest_sha256 mismatch".into());
    }
    manifest(bytes, payload, model, Some(header.directions))
}

fn manifest(
    raw: &[u8],
    payload: &[u8],
    model: Model<'_>,
    tensor: Option<Tensor>,
) -> Result<Profile, String> {
    if raw.len() > MANIFEST {
        return Err("steering manifest exceeds 1 MiB".into());
    }
    let mut reader = serde_json::Deserializer::from_slice(raw);
    let m: Manifest = object(&mut reader).map_err(|e| format!("manifest: {e}"))?;
    reader.end().map_err(|e| format!("manifest: {e}"))?;
    let id = m.model;
    let p = m.provenance;
    let sets = p.dataset_manifests;
    if m.schema_version != 1 {
        return Err("unsupported steering schema_version".into());
    }
    if id.hidden_size as usize != model.hidden
        || id.layer_count as usize != model.layers
        || model.revision.is_some_and(|r| r != id.revision)
    {
        return Err("model hidden_size, layer_count or revision mismatch".into());
    }
    let hashes = [
        &id.weight_set,
        &id.chat_template_sha256,
        &sets.train,
        &sets.validation,
        &sets.final_set,
    ];
    if hashes
        .into_iter()
        .chain(p.fit_sha256.as_ref())
        .chain(p.capture_manifest_sha256.as_ref())
        .any(|h| {
            h.len() != 64
                || !h
                    .bytes()
                    .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
        })
        || [
            &id.name,
            &id.revision,
            &id.tokenizer_revision,
            &p.extraction_tool,
            &p.extraction_commit,
        ]
        .iter()
        .any(|s| s.is_empty())
        || !matches!(
            p.family.as_deref(),
            None | Some("per-layer" | "global-band")
        )
        || p.direction_layer.is_some_and(|l| l >= id.layer_count)
    {
        return Err("invalid steering model or provenance".into());
    }
    let d = m.directions;
    if d.file != "directions.f32"
        || d.dtype != "float32-le"
        || d.byte_count != payload.len()
        || tensor.is_some_and(|t| {
            t.dtype != "F32"
                || t.shape != [m.layers.len(), model.hidden]
                || t.span != [0, payload.len()]
        })
    {
        return Err("invalid steering directions shape, span or dtype".into());
    }
    Schedule {
        name: m.profile_name,
        scope: m.scope,
        mode: m.mode,
        layers: m.layers,
        alphas: m.alphas,
    }
    .validate(model, raw, payload, &d.sha256)
}

struct Schedule {
    name: String,
    scope: Scope,
    mode: Mode,
    layers: Vec<u32>,
    alphas: Vec<f64>,
}

impl Schedule {
    fn validate(
        self,
        model: Model<'_>,
        raw: &[u8],
        payload: &[u8],
        digest: &str,
    ) -> Result<Profile, String> {
        if self.name.len() > 128
            || !self.name.starts_with(|c: char| c.is_ascii_alphanumeric())
            || !self
                .name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        {
            return Err("invalid steering profile_name".into());
        }
        if model.hidden == 0
            || self.layers.is_empty()
            || self.layers.len() != self.alphas.len()
            || self.layers.windows(2).any(|w| w[1] <= w[0])
            || self.layers.iter().any(|&l| l as usize >= model.layers)
            || self.alphas.iter().any(|a| !self.mode.range().contains(a))
        {
            return Err("invalid steering layers or alphas".into());
        }
        if payload.len() > PAYLOAD
            || self
                .layers
                .len()
                .checked_mul(model.hidden)
                .and_then(|n| n.checked_mul(4))
                != Some(payload.len())
        {
            return Err("steering directions byte_count mismatch".into());
        }
        if hex(&Sha256::digest(payload)) != digest {
            return Err("steering directions sha256 mismatch".into());
        }
        let directions: Vec<_> = payload
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        for row in directions.chunks_exact(model.hidden) {
            let norm = row
                .iter()
                .map(|&x| f64::from(x).powi(2))
                .sum::<f64>()
                .sqrt();
            if !(0.999..=1.001).contains(&norm) {
                return Err("non-finite or non-unit steering direction".into());
            }
        }
        let mut schedule = Sha256::new();
        schedule.update([self.scope as u8]);
        let mut alphas = Vec::with_capacity(self.alphas.len());
        for (layer, alpha) in self.layers.iter().zip(self.alphas) {
            schedule.update(layer.to_le_bytes());
            schedule.update((alpha as f32).to_le_bytes());
            alphas.push(alpha as f32);
        }
        Ok(Profile {
            name: self.name,
            scope: self.scope,
            mode: self.mode,
            hidden_size: model.hidden,
            layer_count: model.layers,
            layers: self.layers,
            alphas,
            directions,
            manifest_sha256: Sha256::digest(raw).into(),
            schedule: schedule.finalize().into(),
        })
    }
}
