//! Writes one published crate: files, root module and manifest.

use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use proc_macro2::TokenStream;
use quote::{format_ident, quote};

use crate::Result;
use crate::dist::{Release, pyproject};
use crate::lint;
use crate::manifest::{Owners, manifest};
use crate::meta::Meta;
use crate::plan::{Kind, Member, Out, Role};
use crate::rewrite::{Moves, exports, rewrite};

/// Directories a published crate leaves out.
const SKIP: [&str; 4] = ["tests", "benches", "examples", "target"];

/// The file name of the crates.io page text.
pub(crate) const README: &str = "README.md";

pub(crate) fn emit(
    meta: &Meta,
    out: &Out,
    owners: &Owners,
    rel: &Release,
    base: &Path,
) -> Result<()> {
    let dir = base.join(&out.name);
    let mut mods = Vec::new();
    for m in &out.members {
        let pkg = &meta.packages[m.pkg];
        let files = copy(meta, out, m, pkg.dir(), &dir)?;
        if m.module.is_empty() {
            continue;
        }
        let root = m.to.join(&m.root);
        match m.role {
            Role::Lib => reexport(&dir.join(&root), &files)?,
            Role::Main => lint::root(&dir.join(&root))?,
            Role::Test => {}
        }
        let test = m.role == Role::Test;
        mods.push((
            m.module.clone(),
            root.strip_prefix("src")?.to_path_buf(),
            test,
        ));
    }
    if out.kind == Kind::Bin {
        let pkg = &meta.packages[out.members[0].pkg];
        let bin = pkg
            .targets
            .iter()
            .find(|t| t.kind.iter().any(|k| k == "bin"))
            .ok_or("no binary")?;
        let from = dir.join(bin.src_path.strip_prefix(pkg.dir())?);
        if from != dir.join("src/main.rs") {
            fs::rename(from, dir.join("src/main.rs"))?;
        }
    }
    if out.kind == Kind::Lint {
        lint::write(meta, &dir, &mod_items(&mods, lint::LIBS)?)?;
    } else if !mods.is_empty() {
        write_root(out, &mods, &dir.join("src/lib.rs"))?;
    }
    if out.kind == Kind::Bin {
        pyproject(out, rel, &dir)?;
    }
    readme(out, rel, &dir)?;
    let doc = manifest(meta, out, owners, rel)?;
    fs::write(dir.join("Cargo.toml"), toml::to_string(&doc)?)?;
    Ok(())
}

/// The crates.io page text: name, description and a project link.
fn readme(out: &Out, rel: &Release, dir: &Path) -> Result<()> {
    let repo = rel
        .repository
        .as_deref()
        .ok_or("the workspace Cargo.toml needs a repository")?;
    let text = format!(
        "# {}\n\n{}\n\nPart of the [Tessera]({repo}) project.\n",
        out.name, out.description
    );
    fs::write(dir.join(README), text)?;
    Ok(())
}

/// Copies one member, rewriting its Rust files. Returns those files.
fn copy(meta: &Meta, out: &Out, m: &Member, from: &Path, dir: &Path) -> Result<Vec<PathBuf>> {
    let module = match out.kind {
        Kind::Lint => format!("{}::{}", lint::LIBS, m.module),
        _ => m.module.clone(),
    };
    // Other targets may reach any file of the package.
    let skip: &[&str] = match m.role {
        Role::Lib => &SKIP,
        _ => &SKIP[3..],
    };
    let mut rust = Vec::new();
    let mut todo = vec![from.to_path_buf()];
    while let Some(d) = todo.pop() {
        for e in fs::read_dir(&d)? {
            let path = e?.path();
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            let top = d == from;
            if path.is_dir() {
                if !(top && skip.contains(&name)) {
                    todo.push(path);
                }
                continue;
            }
            if top && name == "Cargo.toml" {
                continue;
            }
            let to = dir.join(&m.to).join(path.strip_prefix(from)?);
            fs::create_dir_all(to.parent().ok_or("no parent")?)?;
            if path.extension().is_some_and(|x| x == "rs") {
                let text = fs::read_to_string(&path)?;
                let include = |old: &str| moved(meta, out, m, &path, &to, old, dir);
                let rel = m.to.to_string_lossy();
                let moves = Moves {
                    module: &module,
                    names: &out.names,
                    dir: &rel,
                    include: &include,
                };
                let new = rewrite(&text, &moves).map_err(|e| format!("{}: {e}", path.display()))?;
                fs::write(&to, new)?;
                rust.push(to);
            } else {
                fs::copy(&path, &to)?;
            }
        }
    }
    Ok(rust)
}

/// A new `include!` path for a file outside the crate.
fn moved(
    meta: &Meta,
    out: &Out,
    m: &Member,
    file: &Path,
    to: &Path,
    old: &str,
    dir: &Path,
) -> Option<String> {
    let target = clean(&file.parent()?.join(old));
    let inside = |p: usize| target.starts_with(meta.packages[p].dir());
    // Lint members do not keep their workspace layout.
    let stays = match out.kind {
        Kind::Lint => inside(m.pkg),
        _ => out.members.iter().any(|o| inside(o.pkg)),
    };
    if stays {
        return None;
    }
    let copy = dir
        .join("src/included")
        .join(target.strip_prefix(&meta.workspace_root).ok()?);
    fs::create_dir_all(copy.parent()?).ok()?;
    if target.extension().is_some_and(|x| x == "rs") {
        let none = |_: &str| None;
        let moves = Moves {
            module: "",
            names: &out.names,
            dir: "",
            include: &none,
        };
        let text = rewrite(&fs::read_to_string(&target).ok()?, &moves).ok()?;
        fs::write(&copy, text).ok()?;
    } else {
        fs::copy(&target, &copy).ok()?;
    }
    Some(relative(to.parent()?, &copy))
}

fn clean(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::ParentDir => drop(out.pop()),
            Component::CurDir => {}
            c => out.push(c),
        }
    }
    out
}

fn relative(from: &Path, to: &Path) -> String {
    let common = from
        .components()
        .zip(to.components())
        .take_while(|(a, b)| a == b)
        .count();
    let ups = from.components().count() - common;
    let rest: PathBuf = to.components().skip(common).collect();
    let mut out = PathBuf::new();
    for _ in 0..ups {
        out.push("..");
    }
    out.join(rest).to_string_lossy().into_owned()
}

/// Exported macros stay reachable through their crate's module.
fn reexport(lib: &Path, files: &[PathBuf]) -> Result<()> {
    let mut names = Vec::new();
    for f in files {
        names.extend(exports(&fs::read_to_string(f)?)?);
    }
    if names.is_empty() {
        return Ok(());
    }
    let idents = names.iter().map(|n| format_ident!("{n}"));
    let item = quote! {
        #[doc(hidden)]
        pub use crate::{#(#idents),*};
    };
    let mut text = fs::read_to_string(lib)?;
    text.push('\n');
    text.push_str(&item.to_string());
    text.push('\n');
    fs::write(lib, text)?;
    Ok(())
}

/// A member's module name, root under `src`, and test-only flag.
type Mod = (String, PathBuf, bool);

/// One `pub mod` per member, with paths under `src/<under>`.
fn mod_items(mods: &[Mod], under: &str) -> Result<Vec<TokenStream>> {
    let mut items = Vec::new();
    for (name, path, test) in mods {
        let ident = format_ident!("{name}");
        let path = path.strip_prefix(under)?.to_string_lossy().into_owned();
        let cfg = test.then(|| quote! { #[cfg(test)] });
        items.push(quote! {
            #cfg
            #[doc(hidden)]
            #[path = #path]
            pub mod #ident;
        });
    }
    Ok(items)
}

fn write_root(out: &Out, mods: &[Mod], at: &Path) -> Result<()> {
    let doc = &out.description;
    let items = mod_items(mods, "")?;
    let crate_name = format_ident!("{}", out.name.replace('-', "_"));
    let glob = out.glob.as_ref().map(|g| {
        let g = format_ident!("{g}");
        quote! { #[doc(inline)] pub use #g::*; }
    });
    let root = quote! {
        #![doc = #doc]
        #![allow(clippy::module_inception)]
        extern crate self as #crate_name;
        #glob
        #(#items)*
    };
    fs::write(at, root.to_string())?;
    let status = Command::new("rustfmt")
        .args(["--edition", "2024"])
        .arg(at)
        .status()?;
    if !status.success() {
        return Err(format!("rustfmt failed on {}", at.display()).into());
    }
    Ok(())
}
