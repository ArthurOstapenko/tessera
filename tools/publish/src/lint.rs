//! Every crate in one binary, where `dead_code` flags unused `pub`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use quote::{format_ident, quote};

use crate::Result;
use crate::emit::{Mod, mod_items, slash, sync_file};
use crate::meta::Meta;
use crate::plan::{Kind, Member, Out, Role, lib_name, module, single};
use crate::shard;

pub(crate) const NAME: &str = "tessera-lint";
/// The module that holds the members.
pub(crate) const LIBS: &str = "merged";

/// The macro crates, and the binary that holds the rest.
pub(crate) fn plan(meta: &Meta) -> Result<Vec<Out>> {
    let mut names = BTreeMap::new();
    let mut members = Vec::new();
    for (p, pkg) in meta.packages.iter().enumerate() {
        if pkg.is_macro() {
            continue;
        }
        for t in &pkg.targets {
            let (role, kind) = match t.kind[0].as_str() {
                "lib" | "cdylib" | "rlib" | "staticlib" => (Role::Lib, ""),
                "bin" | "example" => (Role::Main, t.kind[0].as_str()),
                "test" => (Role::Test, "test"),
                _ => continue,
            };
            let pkg_mod = module(pkg);
            let name = if role == Role::Lib {
                names.insert(lib_name(pkg), format!("crate::{LIBS}::{pkg_mod}"));
                pkg_mod.clone()
            } else {
                format!("{pkg_mod}_{kind}_{}", t.name.replace('-', "_"))
            };
            members.push(Member {
                pkg: p,
                to: PathBuf::from("src").join(LIBS).join(&pkg_mod),
                module: name,
                root: t.src_path.strip_prefix(pkg.dir())?.to_path_buf(),
                role,
            });
        }
    }
    let mut outs = Vec::new();
    for (p, pkg) in meta.packages.iter().enumerate() {
        if pkg.is_macro() {
            outs.push(single(meta, p, Kind::Macro, names.clone()));
        }
    }
    let mut lint_out = Out {
        name: NAME.into(),
        kind: Kind::Lint,
        description: "Every workspace crate, for dead code checks".into(),
        members,
        names,
        glob: None,
        shards: None,
    };
    lint_out.shards = Some(shard::plan(meta, &lint_out)?);
    outs.push(lint_out);
    Ok(outs)
}

/// Whether a lint member owns its package's `src/` tree.
pub(crate) fn owns_src(m: &Member, has_lib: bool) -> bool {
    m.role == Role::Lib || (m.role == Role::Main && !has_lib && m.root == Path::new("src/main.rs"))
}

/// Makes a binary's or example's `main` a `dead_code` root.
pub(crate) fn append_root(text: &mut String) {
    let item = quote! {
        #[allow(dead_code)]
        fn lint_root() {
            let _ = main();
        }
    };
    text.push('\n');
    text.push_str(&item.to_string());
    text.push('\n');
}

/// Maps member directories to package directories in `sources.tsv`.
pub(crate) fn write_sources(
    meta: &Meta,
    out: &Out,
    dir: &Path,
    keep: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    let mut rows = BTreeSet::new();
    for m in &out.members {
        let from = meta.packages[m.pkg]
            .dir()
            .strip_prefix(&meta.workspace_root)?;
        let from = match from.as_os_str().is_empty() {
            true => String::new(),
            false => format!("{}/", slash(from)),
        };
        let isolated = Path::new("src").join(LIBS).join(&m.module);
        for to in [&m.to, &isolated] {
            rows.insert(format!("{}/\t{from}\n", slash(to)));
        }
    }
    let path = dir.join("sources.tsv");
    sync_file(&path, rows.into_iter().collect::<String>().as_bytes())?;
    keep.insert(path);
    Ok(())
}

/// Writes shard roots, `shards.tsv`, and `build.rs`.
pub(crate) fn write(
    meta: &Meta,
    out: &Out,
    dir: &Path,
    mods: &[Mod],
    keep: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    let libs = format_ident!("{LIBS}");
    let plan = out.shards.as_ref().ok_or("lint crate needs a shard plan")?;
    let mut rows = String::new();
    for sh in &plan.shards {
        let mut kept = Vec::new();
        for m in mods {
            if !sh.pkgs.contains(&m.pkg) {
                continue;
            }
            if m.role != Role::Lib && !sh.owners.contains(&m.pkg) {
                continue;
            }
            kept.push(m.clone());
        }
        let items = mod_items(&kept, LIBS)?;
        // Overrides `-D warnings`. tools/scripts/merged-lint.sh decides.
        let root = quote! {
            #![recursion_limit = "256"]
            #![warn(warnings)]
            mod #libs {
                #(#items)*
            }
            fn main() {}
        };
        let path = dir.join(&sh.file);
        sync_file(&path, root.to_string().as_bytes())?;
        keep.insert(path);
        let feat = sh.test_feature.as_deref().unwrap_or("");
        rows.push_str(&format!("{}\t{feat}\n", sh.name));
    }
    let shards_path = dir.join("shards.tsv");
    sync_file(&shards_path, rows.as_bytes())?;
    keep.insert(shards_path);
    // Cargo sets these only for integration tests.
    let set = "cargo::rustc-env=";
    let mut vars = vec![format!("{set}CARGO_TARGET_TMPDIR=.")];
    for pkg in &meta.packages {
        for t in pkg.targets.iter().filter(|t| t.kind[0] == "bin") {
            vars.push(format!("{set}CARGO_BIN_EXE_{0}={0}", t.name));
        }
    }
    let build = quote! {
        fn main() {
            #(println!(#vars);)*
        }
    };
    let build_path = dir.join("build.rs");
    sync_file(&build_path, build.to_string().as_bytes())?;
    keep.insert(build_path);
    Ok(())
}
