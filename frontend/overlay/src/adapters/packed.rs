//! Optional local snapshots of already packed model weights.

use super::{Stamp, digest_hex};
use crate::Failure;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use tessera_engine::form::Load;
use tessera_engine::{Graph, Model, PathSeg, Pins, Weight};

const EXT: &str = "tessera-weights-v1";

/// Bump when merges, alpha rules, key maps or encoders change.
const OVERLAY_VERSION: u32 = 2;

/// One writer per directory holds this file's lock.
fn lock(root: &Path) -> std::io::Result<File> {
    let path = root.join(".tessera-weights.lock");
    File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
}

/// Model file identities and the effective layout select one snapshot.
pub struct Archive {
    pub(super) path: PathBuf,
    slots: Vec<(&'static dyn Load, usize)>,
    bytes: u64,
    limit: u64,
}

impl Archive {
    pub fn new(
        root: &Path,
        limit: u64,
        model: &Path,
        key: &str,
        graph: &Graph,
        pins: &Pins,
    ) -> Result<Self, Failure> {
        Self::versioned(OVERLAY_VERSION, root, limit, model, key, graph, pins)
    }

    /// `new` at overlay semantics `version`.
    pub(super) fn versioned(
        version: u32,
        root: &Path,
        limit: u64,
        model: &Path,
        key: &str,
        graph: &Graph,
        pins: &Pins,
    ) -> Result<Self, Failure> {
        let mut hash = Sha256::new();
        hash.update(version.to_le_bytes());
        hash.update(key.as_bytes());
        let mut files = Vec::new();
        for entry in fs::read_dir(model)? {
            let path = entry?.path();
            if path.is_file() {
                files.push(path.canonicalize()?);
            }
        }
        files.sort();
        for path in files {
            let stamp = Stamp::read(&path)?;
            hash.update(format!("{path:?}:{stamp:?}").as_bytes());
        }
        let mut slots = Vec::new();
        let mut bytes = 0u64;
        for w in &graph.weights {
            let dims = &w.ty.shape.0;
            let elements = dims
                .iter()
                .try_fold(1usize, |n, d| {
                    n.checked_mul(usize::try_from(d.value(&graph.dims, &|_| None)?).ok()?)
                })
                .ok_or("invalid adapter weight dimensions")?;
            let form = pins.form(&w.path);
            let name = PathSeg::dotted(&w.path);
            let len = form.bytes(elements);
            hash.update(format!("{name}/{dims:?}/{}/{len};", form.name()).as_bytes());
            slots.push((form, len));
            bytes = bytes
                .checked_add(36 + len as u64)
                .ok_or("snapshot size overflow")?;
        }
        let path = root.join(format!("{}.{EXT}", digest_hex(hash)));
        Ok(Self {
            path,
            slots,
            bytes,
            limit,
        })
    }

    /// Fails unless this process can write snapshots under `root`.
    pub fn probe(root: &Path) -> Result<(), Failure> {
        fs::create_dir_all(root)?;
        fs::read_dir(root)?;
        lock(root)?;
        let probe = root.join(format!(".tessera-weights.probe-{}", std::process::id()));
        File::create(&probe)?.write_all(b"probe")?;
        fs::remove_file(probe)?;
        Ok(())
    }

    /// Reject damage before the candidate can become active.
    pub fn restore(&self, model: &mut Model) -> Result<bool, Failure> {
        if self.bytes > self.limit {
            return Ok(false);
        }
        let mut file = match File::open(&self.path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e.into()),
        };
        if file.metadata()?.len() != self.bytes {
            return Ok(false);
        }
        let mut seen = vec![false; self.slots.len()];
        for _ in &self.slots {
            let mut id = [0; 4];
            let mut checksum = [0; 32];
            file.read_exact(&mut id)?;
            file.read_exact(&mut checksum)?;
            let index = u32::from_le_bytes(id);
            let at = index as usize;
            if at >= seen.len() || seen[at] {
                return Ok(false);
            }
            seen[at] = true;
            let (form, len) = self.slots[at];
            let mut buf = vec![0; len];
            file.read_exact(&mut buf)?;
            if checksum != digest(&id, &buf) {
                return Ok(false);
            }
            model.load_one(index, &Weight::Packed(form, buf))?;
        }
        let _ = file.set_modified(std::time::SystemTime::now());
        Ok(true)
    }

    pub fn writer(&self) -> Result<Option<Writer<'_>>, Failure> {
        if self.bytes > self.limit {
            return Ok(None);
        }
        let root = self.path.parent().ok_or("missing snapshot directory")?;
        fs::create_dir_all(root)?;
        let lock = lock(root)?;
        if lock.try_lock().is_err() {
            return Ok(None);
        }
        let mut older = Vec::new();
        let mut keep = 0u64;
        for entry in fs::read_dir(root)? {
            let item = entry?;
            let path = item.path();
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if path.extension().is_none_or(|e| e != EXT)
                || stem.len() != 64
                || !stem.bytes().all(|b| b.is_ascii_hexdigit())
                || !item.file_type()?.is_file()
            {
                continue;
            }
            let meta = item.metadata()?;
            keep = keep.saturating_add(meta.len());
            older.push((meta.modified()?, path, meta.len()));
        }
        older.sort();
        for (_, path, n) in older {
            if keep <= self.limit - self.bytes {
                break;
            }
            fs::remove_file(path)?;
            keep -= n;
        }
        let temp = root.join(".tessera-weights.pending");
        if temp.is_file() {
            fs::remove_file(&temp)?;
        }
        let file = File::create_new(&temp)?;
        Ok(Some(Writer {
            archive: self,
            temp,
            file,
            _lock: lock,
            seen: vec![false; self.slots.len()],
        }))
    }
}

fn digest(id: &[u8], data: &[u8]) -> [u8; 32] {
    let mut sha = Sha256::new();
    sha.update(id);
    sha.update(data);
    sha.finalize().into()
}

/// One writer per directory, incomplete snapshots stay private.
pub struct Writer<'a> {
    archive: &'a Archive,
    temp: PathBuf,
    file: File,
    _lock: File,
    seen: Vec<bool>,
}

impl Writer<'_> {
    pub fn push(&mut self, index: u32, weight: &Weight) -> Result<(), Failure> {
        let at = index as usize;
        let (form, len) = self.archive.slots[at];
        let (kind, bytes) = match weight {
            Weight::Floats(t) => ("f32", t.bytes()),
            Weight::Packed(f, b) => (f.name(), b.as_slice()),
            Weight::Filed(..) => return Err("materialize filed weights before caching".into()),
        };
        if kind != form.name() || len != bytes.len() || self.seen[at] {
            return Err(format!("weight {index} does not match the snapshot layout").into());
        }
        self.seen[at] = true;
        let id = index.to_le_bytes();
        self.file.write_all(&id)?;
        self.file.write_all(&digest(&id, bytes))?;
        self.file.write_all(bytes)?;
        Ok(())
    }

    pub fn finish(mut self) -> Result<(), Failure> {
        if self.seen.contains(&false) {
            return Err("incomplete adapter snapshot".into());
        }
        self.file.flush()?;
        fs::rename(&self.temp, &self.archive.path)?;
        Ok(())
    }
}

impl Drop for Writer<'_> {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.temp);
    }
}
