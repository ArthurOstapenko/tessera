use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

#[expect(
    clippy::disallowed_methods,
    reason = "remapped nextest archives resolve scratch at runtime"
)]
fn scratch_dir() -> PathBuf {
    if let Some(root) = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(3) {
        let dir = root.join("target").join("scratch");
        if root.is_dir() && std::fs::create_dir_all(&dir).is_ok() {
            return dir;
        }
    }
    if let Some(target) = std::env::var_os("CARGO_TARGET_DIR") {
        let dir = PathBuf::from(target).join("scratch");
        if std::fs::create_dir_all(&dir).is_ok() {
            return dir;
        }
    }
    let dir = std::env::temp_dir()
        .join("tessera")
        .join("target")
        .join("scratch");
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    dir
}

/// A file tests may write, under the workspace's target directory.
pub fn scratch(file: &str) -> PathBuf {
    scratch_dir().join(file)
}

/// A new scratch file ending in `name`, holding `bytes`.
pub fn stage(name: &str, bytes: &[u8]) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let path = scratch(&format!("{}-{id}-{name}", std::process::id()));
    std::fs::write(&path, bytes).expect("a scratch file");
    path
}

/// A fresh scratch directory for `tag`, removed on drop.
pub struct Scratch(PathBuf);

impl Scratch {
    pub fn new(tag: &str) -> Self {
        let dir = scratch(&format!("{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        Self(dir)
    }
}

impl std::ops::Deref for Scratch {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Writes one unit vector per layer in safetensors.
pub fn steer_fixture(
    path: &Path,
    name: &str,
    scope: &str,
    mode: &str,
    hidden: usize,
    layers: usize,
) {
    use crate::tools::sha256_hex;
    use serde_json::json;

    let mut data = vec![0; layers * hidden * 4];
    for row in data.chunks_exact_mut(hidden * 4) {
        row[..4].copy_from_slice(&1f32.to_le_bytes());
    }
    let hash = sha256_hex(&data);
    let raw = json!({
        "schema_version": 1, "profile_name": name, "scope": scope, "mode": mode,
        "layers": (0..layers).collect::<Vec<_>>(), "alphas": vec![1.0; layers],
        "model": {"name":"tiny", "revision":"r1", "tokenizer_revision":"t1",
                  "hidden_size":hidden, "layer_count":layers, "weight_set":hash, "chat_template_sha256":hash},
        "directions":{"file":"directions.f32", "dtype":"float32-le", "byte_count":data.len(), "sha256":hash},
        "provenance":{"extraction_tool":"test", "extraction_commit":"abc",
            "dataset_manifests":{"train":hash,"validation":hash,"final":hash}}
    }).to_string();
    let mut header = json!({
        "__metadata__":{"format":"tessera-steering-profile-v1","tessera_manifest":raw,
            "manifest_sha256":sha256_hex(raw.as_bytes())},
        "directions":{"data_offsets":[0,data.len()], "dtype":"F32","shape":[layers,hidden]}
    })
    .to_string()
    .into_bytes();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.append(&mut header);
    file.append(&mut data);
    std::fs::write(path, file).expect("write steering fixture");
}

/// Writes `extra`, then `g` weights, as zero F32 safetensors.
pub fn zero_weights(
    path: &Path,
    g: &tessera_graph::Graph,
    extra: &[(&str, Vec<usize>)],
    name: impl Fn(&str) -> String,
) {
    use serde_json::{Map, Value, json};
    let (mut header, mut off) = (Map::new(), 0usize);
    let mut add = |name: String, shape: Vec<usize>| {
        let len = shape.iter().product::<usize>() * 4;
        let meta = json!({"dtype": "F32", "shape": shape, "data_offsets": [off, off + len]});
        header.insert(name, meta);
        off += len;
    };
    for (n, shape) in extra {
        add((*n).into(), shape.clone());
    }
    for w in &g.weights {
        let dim = |e: &tessera_graph::DimExpr| e.value(&g.dims, &|_| None).unwrap() as usize;
        let shape = w.ty.shape.0.iter().map(dim).collect();
        add(name(&tessera_graph::PathSeg::dotted(&w.path)), shape);
    }
    let meta = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut out = [(meta.len() as u64).to_le_bytes().as_slice(), &meta].concat();
    out.resize(out.len() + off, 0);
    std::fs::write(path, out).expect("write zero weights");
}
