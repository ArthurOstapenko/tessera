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
