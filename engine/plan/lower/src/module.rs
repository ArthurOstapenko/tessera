//! Kernel bases and their backend files, keyed by path.

use crate::Backend;
use crate::rule::gather;
use std::path::Path;

/// The backend-neutral definition of one kernel module.
#[derive(Clone, Copy, Debug)]
pub struct Base {
    pub krate: &'static str,
    /// The Rust file that holds the definition.
    pub file: &'static str,
}

/// One backend's source file for a base.
#[derive(Clone, Copy, Debug)]
pub struct Module {
    pub krate: &'static str,
    /// The source file name in the crate's `src`.
    pub file: &'static str,
    pub text: &'static str,
}

gather! {
    #[gather]
    pub static BASES: scattered_collect::ScatteredSlice<Base>;
}

gather! {
    #[gather]
    pub static MODULES: scattered_collect::ScatteredSlice<Module>;
}

/// The backend and family a one-backend crate name gives.
fn split(krate: &str) -> (Option<Backend>, &str) {
    let name = krate.strip_prefix("tessera-").unwrap_or(krate);
    if let Some((head, family)) = name.split_once('-')
        && let Some(backend) = Backend::named(head)
        && family
            .split_once('-')
            .and_then(|(h, _)| Backend::named(h))
            .is_none()
    {
        return (Some(backend), family);
    }
    (None, name)
}

/// The family and file stem, such as `kernels/attn_res`.
fn key(krate: &str, file: &str) -> String {
    let name = file.rsplit('/').next().unwrap_or(file);
    let stem = name.split('.').next().unwrap_or(name);
    format!("{}/{stem}", split(krate).1)
}

impl Base {
    pub fn key(&self) -> String {
        key(self.krate, self.file)
    }
}

impl Module {
    /// The key of the base this file implements.
    pub fn key(&self) -> String {
        key(self.krate, self.file)
    }

    /// The backend the crate name gives.
    pub fn backend(&self) -> Option<Backend> {
        split(self.krate).0
    }
}

/// The file that implements `key` on `backend`.
pub fn module(key: &str, backend: Backend) -> Option<&'static Module> {
    MODULES
        .iter()
        .find(|m| m.backend() == Some(backend) && m.key() == key)
}

/// Each way the linked bases and modules disagree.
pub fn faults() -> Vec<String> {
    let mut out = Vec::new();
    let mut bases = Vec::new();
    for b in BASES.iter() {
        let key = b.key();
        if bases.contains(&key) {
            out.push(format!("{key} has two bases"));
        }
        bases.push(key);
    }
    let mut seen = Vec::new();
    for m in MODULES.iter() {
        let key = m.key();
        let Some(backend) = m.backend() else {
            out.push(format!("{}: {} names no backend", m.krate, m.file));
            continue;
        };
        if !bases.contains(&key) {
            out.push(format!("{}: {} has no base {key}", m.krate, m.file));
        }
        if seen.contains(&(key.clone(), backend)) {
            out.push(format!("{key} has two {} files", backend.name()));
        }
        seen.push((key, backend));
    }
    out
}

/// Kernel files in `rules/<crate>/src` that no linked module names.
pub fn orphans(rules: &Path, crates: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for krate in crates {
        let Ok(dir) = std::fs::read_dir(rules.join(krate).join("src")) else {
            out.push(format!("{krate}: no src directory"));
            continue;
        };
        let package = format!("tessera-{krate}");
        for entry in dir.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let kernel = [".cu", ".cuh", ".metal"].iter().any(|e| name.ends_with(e));
            let named = MODULES.iter().any(|m| m.krate == package && m.file == name);
            if kernel && !named {
                out.push(format!("{krate}/src/{name}"));
            }
        }
    }
    out.sort();
    out
}

/// Registers this file as a kernel base.
#[macro_export]
macro_rules! kernel_base {
    () => {
        const _: () = {
            $crate::rule::scatter! {
                #[scatter($crate::module::BASES)]
                static BASE: $crate::module::Base = $crate::module::Base {
                    krate: env!("CARGO_PKG_NAME"),
                    file: file!(),
                };
            }
        };
    };
}

/// Registers a kernel file beside the caller.
#[macro_export]
macro_rules! kernel_module {
    ($vis:vis $name:ident = $file:literal) => {
        $vis static $name: $crate::module::Module = $crate::module::Module {
            krate: env!("CARGO_PKG_NAME"),
            file: $file,
            text: include_str!($file),
        };
        const _: () = {
            $crate::rule::scatter! {
                #[scatter($crate::module::MODULES)]
                static MODULE: $crate::module::Module = $name;
            }
        };
    };
}
