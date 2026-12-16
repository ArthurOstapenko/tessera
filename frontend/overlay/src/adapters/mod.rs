//! Request-scoped adapter selections and versioned resident sets.

use crate::alpha::ADAPTER_CONFIG;
use crate::spec::trainer_folder;
use crate::{Block, Failure, Mode, Modules, OverlayFile, OverlaySpec};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

fn digest_hex(hash: Sha256) -> String {
    use std::fmt::Write;
    let mut result = String::with_capacity(64);
    for byte in hash.finalize() {
        write!(result, "{byte:02x}").expect("writing to a string");
    }
    result
}

fn hash_file(path: &Path, hash: &mut Sha256) -> std::io::Result<()> {
    use std::io::Read;
    let mut file = fs::File::open(path)?;
    let mut block = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut block)?;
        if n == 0 {
            return Ok(());
        }
        hash.update(&block[..n]);
    }
}

mod dynamic;
mod packed;
pub use dynamic::Dynamic;
pub use packed::Archive;
#[cfg(test)]
mod adapters_test;

/// How to apply the selected adapters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Policy {
    #[default]
    Auto,
    Dynamic,
    Merged,
    Cached,
}

fn unit() -> f32 {
    1.
}

/// Replicate allows -1..=3, fal 0..=4. Huge scales give noise.
const MAX_SCALE: f32 = 8.;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Choice {
    pub name: String,
    #[serde(default = "unit")]
    pub scale: f32,
    /// Optional content digest to pin across replicas.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// Module scales that replace `scale`, first match wins.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocks: Vec<Block>,
}

impl Choice {
    /// Whether the scale or any block scale is nonzero.
    pub fn active(&self) -> bool {
        self.scale != 0. || self.blocks.iter().any(|b| b.scale != 0.)
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Receipt {
    pub loras: Vec<Choice>,
    pub mode: Policy,
    pub cache_hit: bool,
    pub factor_hit: bool,
    pub disk_hit: bool,
    pub reused_graph: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub factor_dtype: Option<&'static str>,
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    List,
    Load {
        loras: Vec<Choice>,
        #[serde(default)]
        lora_mode: Policy,
    },
    Unload {
        name: String,
    },
    Clear,
}

/// A named selection frozen at admission.
#[derive(Clone, Debug)]
pub struct Selection {
    pub choices: Vec<Choice>,
    pub specs: Vec<OverlaySpec>,
    pub policy: Policy,
    /// Why dynamic LoRA cannot run this selection, if so.
    pub needs_merge: Option<String>,
    sources: Vec<Source>,
}

impl Selection {
    pub fn check(&self) -> Result<(), Failure> {
        for source in &self.sources {
            if source != &Source::read(&source.path, source.with_config)? {
                return Err("adapter changed during request; retry".into());
            }
        }
        Ok(())
    }

    pub fn storage_key(&self, startup: &[OverlaySpec]) -> Result<String, Failure> {
        let mut key = self.key();
        for spec in startup {
            let path = spec.resolve()?;
            let src = Source::read(&path.canonicalize()?, spec.adapter_config)?;
            key.push_str(&format!("{spec:?}:{src:?}"));
        }
        Ok(key)
    }

    pub fn key(&self) -> String {
        let mut hash = Sha256::new();
        for c in &self.choices {
            hash.update((c.name.len() as u64).to_le_bytes());
            hash.update(c.name.as_bytes());
            hash.update(c.scale.to_le_bytes());
            hash.update(c.revision.as_ref().expect("resolved adapter").as_bytes());
            hash.update((c.blocks.len() as u64).to_le_bytes());
            for block in &c.blocks {
                hash.update((block.glob.len() as u64).to_le_bytes());
                hash.update(block.glob.as_bytes());
                hash.update(block.scale.to_le_bytes());
            }
        }
        digest_hex(hash)
    }

    /// The mode, given the server's `auto` and `whole` modes.
    pub fn mode(&self, auto: Policy, whole: Policy) -> Policy {
        match self.policy {
            Policy::Auto if auto == Policy::Dynamic && self.needs_merge.is_some() => whole,
            Policy::Auto => auto,
            policy => policy,
        }
    }

    pub fn receipt(&self, mode: Policy, cache_hit: bool) -> Receipt {
        Receipt {
            loras: self.choices.clone(),
            mode,
            cache_hit,
            factor_hit: false,
            disk_hit: false,
            reused_graph: false,
            factor_dtype: None,
        }
    }
}

/// Content identity: writes change `modified`, replacing changes the inode.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Stamp {
    len: u64,
    modified: std::time::SystemTime,
    #[cfg(unix)]
    identity: (u64, u64),
}

impl Stamp {
    fn read(path: &Path) -> std::io::Result<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        let m = path.symlink_metadata()?;
        if !m.is_file() {
            return Err(std::io::Error::other("expected a regular adapter file"));
        }
        Ok(Self {
            len: m.len(),
            modified: m.modified()?,
            #[cfg(unix)]
            identity: (m.dev(), m.ino()),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Source {
    path: PathBuf,
    weights: Stamp,
    with_config: bool,
    config: Option<Stamp>,
}

impl Source {
    fn read(path: &Path, with_config: bool) -> Result<Self, Failure> {
        let weights = Stamp::read(path)?;
        let mut config = None;
        if with_config {
            match Stamp::read(&path.with_file_name(ADAPTER_CONFIG)) {
                Ok(m) => config = Some(m),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        }
        Ok(Self {
            path: path.into(),
            weights,
            with_config,
            config,
        })
    }

    fn digest(&self) -> Result<String, Failure> {
        let mut hash = Sha256::new();
        hash.update(self.weights.len.to_le_bytes());
        hash_file(&self.path, &mut hash)?;
        if let Some(meta) = &self.config {
            hash.update(meta.len.to_le_bytes());
            hash_file(&self.path.with_file_name(ADAPTER_CONFIG), &mut hash)?;
        }
        if self != &Self::read(&self.path, self.with_config)? {
            return Err("adapter changed during fingerprinting".into());
        }
        Ok(digest_hex(hash))
    }
}

/// A directory, not a link to one.
fn real_dir(path: &Path) -> bool {
    path.symlink_metadata().is_ok_and(|m| m.is_dir())
}

/// Server-owned files. Request names never contain paths.
#[derive(Clone, Debug)]
pub struct Catalog {
    root: PathBuf,
    known: Arc<Mutex<BTreeMap<String, (Source, String)>>>,
    /// The model's module names, for adapter stems.
    modules: Option<Arc<Modules>>,
}

impl Catalog {
    pub fn open(root: &Path) -> Result<Self, Failure> {
        let root = root.canonicalize()?;
        fs::read_dir(&root)?;
        Ok(Self {
            root,
            known: Default::default(),
            modules: None,
        })
    }

    /// Reads adapter stems as names of `modules`.
    pub fn named(self, modules: Arc<Modules>) -> Self {
        Self {
            modules: Some(modules),
            ..self
        }
    }

    /// A top name, then `ema`, `checkpoint-N` or `checkpoint-N/ema`.
    fn path(&self, name: &str) -> Result<PathBuf, Failure> {
        let (top, folders) = match name.split_once('/') {
            Some((top, rest)) => (top, rest.split('/').collect()),
            None => (name, Vec::new()),
        };
        let nested = match folders.as_slice() {
            [] => true,
            [one] => trainer_folder(one),
            [step, "ema"] => *step != "ema" && trainer_folder(step),
            _ => false,
        };
        if top.is_empty()
            || top.starts_with('.')
            || !top
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
            || !nested
        {
            return Err("expected an adapter name, alone or with /ema, \
                /checkpoint-N or /checkpoint-N/ema"
                .into());
        }
        let mut dir = self.root.join(top);
        let mut paths = Vec::new();
        if folders.is_empty() {
            paths.push(self.root.join(format!("{top}.safetensors")));
        }
        let mut real = real_dir(&dir);
        for folder in folders {
            dir.push(folder);
            real = real && real_dir(&dir);
        }
        if real {
            paths.push(dir.join("adapter_model.safetensors"));
            paths.push(dir.join("pytorch_lora_weights.safetensors"));
        }
        paths.retain(|p| p.symlink_metadata().is_ok_and(|m| m.is_file()));
        if paths.len() != 1 {
            return Err(format!("unknown or ambiguous adapter '{name}'").into());
        }
        Ok(paths.remove(0))
    }

    /// Trainer folders below the top folder `top`, as names.
    fn nested(&self, top: &str) -> Result<Vec<String>, Failure> {
        let mut out = Vec::new();
        for entry in fs::read_dir(self.root.join(top))? {
            let item = entry?;
            let Ok(folder) = item.file_name().into_string() else {
                continue;
            };
            if !item.file_type()?.is_dir() || !trainer_folder(&folder) {
                continue;
            }
            out.push(format!("{top}/{folder}"));
            if folder != "ema" {
                out.push(format!("{top}/{folder}/ema"));
            }
        }
        Ok(out)
    }

    pub fn names(&self) -> Result<Vec<String>, Failure> {
        let mut names = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let item = entry?;
            let Ok(file) = item.file_name().into_string() else {
                continue;
            };
            let mut found = Vec::new();
            if item.file_type()?.is_dir() {
                found.extend(self.nested(&file)?);
                found.push(file);
            } else if let Some(stem) = file.strip_suffix(".safetensors") {
                found.push(stem.to_owned());
            }
            for name in found {
                if self.path(&name).is_ok() {
                    names.push(name);
                }
            }
        }
        names.sort();
        names.dedup();
        Ok(names)
    }

    fn revision(&self, name: &str, source: &Source) -> Result<String, Failure> {
        let known = || {
            self.known
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        };
        if let Some((saved, hash)) = known().get(name)
            && saved == source
        {
            return Ok(hash.clone());
        }
        let hash = source.digest()?;
        known().insert(name.to_string(), (source.clone(), hash.clone()));
        Ok(hash)
    }

    pub fn select(&self, list: &[Choice], policy: Policy) -> Result<Selection, Failure> {
        let mut names = HashSet::new();
        let mut choices = Vec::new();
        let mut specs = Vec::new();
        let mut sources = Vec::new();
        let mut needs_merge = None;
        for c in list {
            if !names.insert(&c.name) {
                return Err("LoRA names must be unique".into());
            }
            let name = &c.name;
            let scales = std::iter::once(c.scale).chain(c.blocks.iter().map(|b| b.scale));
            for scale in scales {
                if scale.is_nan() || scale.abs() > MAX_SCALE {
                    let msg = format!(
                        "LoRA '{name}' scale {scale} is outside -{MAX_SCALE}..={MAX_SCALE}"
                    );
                    return Err(msg.into());
                }
            }
            if c.blocks.iter().any(|b| b.glob.is_empty()) {
                return Err(format!("LoRA '{name}' has a block with an empty glob").into());
            }
            let path = self.path(name)?;
            // The root config belongs to no flat file.
            let with_config = path.parent() != Some(self.root.as_path());
            let source = Source::read(&path, with_config)?;
            let revision = self.revision(name, &source)?;
            if c.revision.as_ref().is_some_and(|r| *r != revision) {
                return Err(format!("revision mismatch for '{name}'").into());
            }
            let mut spec = OverlaySpec::new(path, c.scale);
            spec.mode = Mode::Lora;
            spec.adapter_config = with_config;
            spec.blocks.clone_from(&c.blocks);
            let file = OverlayFile::named(&spec, self.modules.as_deref())
                .map_err(|e| format!("LoRA '{name}': {e}"))?;
            if !c.active() {
                continue;
            }
            if let Some(kind) = file.needs_merge() {
                let why = format!("LoRA '{name}' holds {kind}");
                if policy == Policy::Dynamic {
                    let hint = "lora_mode dynamic runs plain LoRA only: use merged or cached";
                    return Err(format!("{why}, and {hint}").into());
                }
                needs_merge.get_or_insert(why);
            }
            choices.push(Choice {
                revision: Some(revision),
                ..c.clone()
            });
            specs.push(spec);
            sources.push(source);
        }
        Ok(Selection {
            choices,
            specs,
            policy,
            needs_merge,
            sources,
        })
    }
}

struct Entry<T> {
    receipt: Receipt,
    size: u64,
    priority: f64,
    value: T,
}

/// Resident variants, ranked by avoided setup time per byte.
pub struct Pool<T> {
    entries: VecDeque<Entry<T>>,
    floor: f64,
    pub limit: u64,
}

impl<T> Pool<T> {
    pub fn new(limit: u64) -> Self {
        Self {
            entries: VecDeque::new(),
            floor: 0.,
            limit,
        }
    }

    pub fn held(&self) -> u64 {
        self.entries
            .iter()
            .fold(0u64, |sum, e| sum.saturating_add(e.size))
    }

    pub fn list(&self) -> impl Iterator<Item = (&Receipt, u64, &T)> {
        self.entries.iter().map(|e| (&e.receipt, e.size, &e.value))
    }

    pub fn take(&mut self, matches: impl Fn(&Receipt, &T) -> bool) -> Option<T> {
        self.remove(matches).map(|(_, value)| value)
    }

    pub fn remove(&mut self, matches: impl Fn(&Receipt, &T) -> bool) -> Option<(Receipt, T)> {
        let at = self
            .entries
            .iter()
            .rposition(|e| matches(&e.receipt, &e.value))?;
        self.entries.remove(at).map(|e| (e.receipt, e.value))
    }

    pub fn trim(&mut self, room: u64) {
        while self.held() > room.min(self.limit) {
            let at = self
                .entries
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.priority.total_cmp(&b.1.priority))
                .expect("over budget")
                .0;
            self.floor = self.entries.remove(at).expect("victim").priority;
        }
    }

    /// GreedyDual-Size with frequency and aging.
    pub fn keep(
        &mut self,
        receipt: Receipt,
        size: u64,
        saved: std::time::Duration,
        value: T,
    ) -> bool {
        if size > self.limit || self.limit == 0 {
            return false;
        }
        self.trim(self.limit - size);
        let priority = self.floor + saved.as_secs_f64() / size.max(1) as f64;
        self.entries.push_back(Entry {
            receipt,
            size,
            priority,
            value,
        });
        true
    }

    pub fn evict(&mut self, name: Option<&str>) {
        self.entries
            .retain(|e| name.is_some_and(|n| !e.receipt.loras.iter().any(|c| c.name == n)));
    }

    /// New revisions supersede every mix with an outdated file.
    pub fn refresh(&mut self, choices: &[Choice]) {
        self.entries.retain(|e| {
            !e.receipt.loras.iter().any(|old| {
                choices
                    .iter()
                    .any(|new| old.name == new.name && old.revision != new.revision)
            })
        });
    }
}

/// Sampler defaults for requests that render with a LoRA.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Defaults {
    pub steps: Option<usize>,
    pub guidance: Option<f32>,
    pub snapback: Option<bool>,
}

impl Defaults {
    /// Ideogram's values for LoRAs from its training recipe.
    pub const RECOMMENDED: Self = Self {
        steps: Some(48),
        guidance: Some(3.),
        snapback: Some(false),
    };

    /// Whether `loras` or the `startup` overlays change the DiT.
    pub fn renders(loras: &[Choice], startup: &[OverlaySpec]) -> bool {
        loras.iter().any(Choice::active) || startup.iter().any(|s| s.scale != 0.)
    }

    /// Parses `off`, or items applied in order.
    pub fn parse(text: &str) -> Result<Option<Self>, String> {
        if text == "off" {
            return Ok(None);
        }
        let mut out = Self::default();
        for item in text.split(',').map(str::trim) {
            let bad = |why: &str| format!("--image-lora-defaults `{item}`: {why}");
            match item.split_once('=') {
                None if item == "recommended" => out = Self::RECOMMENDED,
                Some(("steps", n)) => match n.parse::<usize>() {
                    Ok(n) if n > 0 => out.steps = Some(n),
                    _ => return Err(bad("expected a positive step count")),
                },
                Some(("guidance", g)) => match g.parse::<f32>() {
                    Ok(g) if g.is_finite() && g >= 0. => out.guidance = Some(g),
                    _ => return Err(bad("expected a finite guidance of 0 or more")),
                },
                Some(("snapback", "on")) => out.snapback = Some(true),
                Some(("snapback", "off")) => out.snapback = Some(false),
                _ => {
                    let want = "expected recommended, steps=N, guidance=G or snapback=on|off";
                    return Err(bad(want));
                }
            }
        }
        Ok(Some(out))
    }
}

/// Optional local catalog and byte budgets for loaded variants.
#[derive(Clone, Debug, Default)]
pub struct Options {
    pub directory: Option<PathBuf>,
    pub resident: Option<u64>,
    pub bf16: bool,
    pub disk: Option<PathBuf>,
    pub disk_bytes: u64,
    /// Sampler defaults for requests that render with a LoRA.
    pub defaults: Option<Defaults>,
}

impl Options {
    pub fn configure<'a>(&mut self, given: impl Fn(&str) -> Option<&'a str>) -> Result<(), String> {
        let mib = |key| {
            given(key)
                .map(|s| {
                    s.parse::<u64>()
                        .ok()
                        .and_then(|n| n.checked_mul(1 << 20))
                        .ok_or_else(|| format!("{key} needs a MiB count"))
                })
                .transpose()
        };
        self.directory = given("--image-lora-dir").map(PathBuf::from);
        self.bf16 = match given("--image-lora-dtype") {
            Some("bf16") => true,
            Some("f32") | None => false,
            Some(_) => return Err("--image-lora-dtype needs bf16 or f32".into()),
        };
        self.resident = mib("--image-lora-cache-mib")?;
        self.disk = given("--image-lora-disk").map(PathBuf::from);
        let defaults = given("--image-lora-defaults").map(Defaults::parse);
        self.defaults = defaults.transpose()?.flatten();
        self.disk_bytes = mib("--image-lora-disk-mib")?.unwrap_or(0);
        if self.disk.is_some() != (self.disk_bytes > 0) {
            return Err("use --image-lora-disk with a positive --image-lora-disk-mib".into());
        }
        if self.directory.is_none()
            && (self.disk.is_some()
                || self.resident.is_some()
                || given("--image-lora-dtype").is_some())
        {
            return Err("LoRA caching needs --image-lora-dir".into());
        }
        Ok(())
    }
}
