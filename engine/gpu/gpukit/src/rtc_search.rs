//! A folder counts only with the compiler and its builtins.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tessera_engine_settings::Settings;

static CONFIG: Mutex<Option<Settings>> = Mutex::new(None);

/// Sets the toolkit variables the search reads.
pub fn configure(settings: &Settings) {
    *CONFIG.lock().unwrap_or_else(|e| e.into_inner()) = Some(settings.clone());
}

/// Target folder names under a toolkit root on this CPU.
#[cfg(target_arch = "aarch64")]
const ARCHES: &[&str] = &["sbsa-linux", "aarch64-linux"];
#[cfg(target_arch = "x86_64")]
const ARCHES: &[&str] = &["x86_64-linux"];
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
const ARCHES: &[&str] = &[];

/// One place a toolkit root can be.
pub(crate) enum Root {
    Fixed(&'static str),
    /// Folders `<parent>/<prefix><version>`, newest first.
    Versions {
        parent: &'static str,
        prefix: &'static str,
    },
}

pub(crate) struct Search {
    /// Names the toolkit in messages.
    pub(crate) noun: &'static str,
    /// Variables that name a root, tried first.
    pub(crate) homes: &'static [&'static str],
    pub(crate) roots: &'static [Root],
    /// Library folders, first found wins. `{arch}` is a target.
    pub(crate) subdirs: &'static [&'static str],
    /// Compiler file name before its major version.
    pub(crate) library: &'static str,
    /// Builtins file name before its version.
    pub(crate) builtins: &'static str,
}

/// A compiler library with builtins of the same major version.
pub(crate) struct Pair {
    pub(crate) library: String,
    pub(crate) builtins: String,
}

pub(crate) fn expand(subdirs: &[&str], arches: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for sub in subdirs {
        if !sub.contains("{arch}") {
            out.push(sub.to_string());
            continue;
        }
        for arch in arches {
            out.push(sub.replace("{arch}", arch));
        }
    }
    out
}

pub(crate) fn version_key(name: &str) -> Vec<u32> {
    name.split('.').map_while(|p| p.parse().ok()).collect()
}

/// Lists `<parent>/<prefix><version>`, newest first.
pub(crate) fn versions(parent: &Path, prefix: &str) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(parent) else {
        return Vec::new();
    };
    let mut found: Vec<(Vec<u32>, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix(prefix) else {
            continue;
        };
        let key = version_key(rest);
        if !key.is_empty() {
            found.push((key, entry.path()));
        }
    }
    found.sort_by(|a, b| b.0.cmp(&a.0));
    found.into_iter().map(|(_, path)| path).collect()
}

/// File names in `dir`.
fn names(dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect()
}

impl Search {
    fn roots(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let config = CONFIG.lock().unwrap_or_else(|e| e.into_inner());
        let set = config.iter().flat_map(|s| &s.toolkit_homes);
        for home in self.homes {
            out.extend(
                set.clone()
                    .filter(|(n, _)| n == home)
                    .map(|(_, p)| p.clone()),
            );
        }
        for root in self.roots {
            match root {
                Root::Fixed(dir) => out.push(PathBuf::from(dir)),
                Root::Versions { parent, prefix } => {
                    out.extend(versions(Path::new(parent), prefix))
                }
            }
        }
        out
    }

    /// The first of `subdirs` that exists in `root`.
    fn folder(&self, root: &Path) -> Option<PathBuf> {
        let subdirs = expand(self.subdirs, ARCHES);
        subdirs.iter().map(|s| root.join(s)).find(|d| d.is_dir())
    }

    /// The newest library in `dir` with same-major builtins.
    pub(crate) fn pair(&self, dir: &Path) -> Option<Pair> {
        let files = names(dir);
        let mut best: Option<(Vec<u32>, Pair)> = None;
        for file in &files {
            let Some(rest) = file.strip_prefix(self.builtins) else {
                continue;
            };
            let key = version_key(rest);
            let Some(major) = key.first() else {
                continue;
            };
            let library = format!("{}{major}", self.library);
            if !files.contains(&library) || best.as_ref().is_some_and(|b| b.0 >= key) {
                continue;
            }
            let pair = Pair {
                library: dir.join(library).display().to_string(),
                builtins: dir.join(file).display().to_string(),
            };
            best = Some((key, pair));
        }
        best.map(|b| b.1)
    }

    /// Roots that exist, and what `each` finds in their folders.
    fn walk<T>(&self, each: impl Fn(&Path) -> Option<T>) -> (Vec<PathBuf>, Vec<T>) {
        let (mut checked, mut found) = (Vec::new(), Vec::new());
        for root in self.roots() {
            if !root.is_dir() || checked.contains(&root) {
                continue;
            }
            found.extend(self.folder(&root).and_then(|dir| each(&dir)));
            checked.push(root);
        }
        (checked, found)
    }

    /// Roots that exist, and the pairs found in them.
    pub(crate) fn find(&self) -> (Vec<PathBuf>, Vec<Pair>) {
        self.walk(|dir| self.pair(dir))
    }

    /// Roots that exist, and the newest `<stem><version>` file in each.
    #[cfg(feature = "rocm")]
    pub(crate) fn newest(&self, stem: &str) -> (Vec<PathBuf>, Vec<String>) {
        self.walk(|dir| {
            let mut best: Option<(Vec<u32>, String)> = None;
            for file in names(dir) {
                let Some(rest) = file.strip_prefix(stem) else {
                    continue;
                };
                let key = version_key(rest);
                if !key.is_empty() && best.as_ref().is_none_or(|b| key > b.0) {
                    best = Some((key, dir.join(&file).display().to_string()));
                }
            }
            best.map(|b| b.1)
        })
    }

    /// Words the failure: what was tried, and the fix.
    pub(crate) fn failure(&self, libs: &[&str], roots: &[PathBuf], cause: Option<&str>) -> String {
        let mut msg = format!("tried {} on the library path; ", libs.join(", "));
        if roots.is_empty() {
            msg += &format!("{} folder missing", self.noun);
        } else {
            let list: Vec<String> = roots.iter().map(|d| d.display().to_string()).collect();
            msg += &format!("checked {}", list.join(", "));
        }
        if let Some(cause) = cause {
            msg += &format!("; last error: {cause}");
        }
        let var = self.homes.first().copied().unwrap_or("LD_LIBRARY_PATH");
        msg + &format!("; set {var} or LD_LIBRARY_PATH to the {}", self.noun)
    }
}
