//! Package files for the binary on PyPI and npm.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_json::{Value as Json, json};
use toml::{Table, Value};

use crate::Result;
use crate::emit::{sync_copy, sync_file};
use crate::plan::{BIN, BIN_ALIAS, NPM, Out};

/// Names a release puts in every package it writes.
pub(crate) struct Release {
    pub version: String,
    /// The version of [`crate::plan::CLI`]. It pins `version` exactly.
    pub cli: String,
    pub repository: Option<String>,
}

/// npm platform, CPU and C library for each binary build.
pub(crate) const PLATFORMS: [(&str, &str, Option<&str>); 3] = [
    ("linux", "x64", Some("glibc")),
    ("linux", "arm64", Some("glibc")),
    ("darwin", "arm64", None),
];

/// A maturin `pyproject.toml` that ships the binary in a wheel.
pub(crate) fn pyproject(
    out: &Out,
    rel: &Release,
    dir: &Path,
    keep: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    let mut project = Table::new();
    project.insert("name".into(), out.name.clone().into());
    project.insert("description".into(), out.description.clone().into());
    project.insert("license".into(), "MIT".into());
    project.insert("requires-python".into(), ">=3.9".into());
    project.insert("dynamic".into(), Value::Array(vec!["version".into()]));
    if let Some(repo) = &rel.repository {
        let mut urls = Table::new();
        urls.insert("Repository".into(), repo.clone().into());
        project.insert("urls".into(), urls.into());
    }
    let mut build = Table::new();
    build.insert(
        "requires".into(),
        Value::Array(vec!["maturin>=1.9,<2".into()]),
    );
    build.insert("build-backend".into(), "maturin".into());
    let mut maturin = Table::new();
    maturin.insert("bindings".into(), "bin".into());
    let mut tool = Table::new();
    tool.insert("maturin".into(), maturin.into());
    let mut doc = Table::new();
    doc.insert("project".into(), project.into());
    doc.insert("build-system".into(), build.into());
    doc.insert("tool".into(), tool.into());
    let path = dir.join("pyproject.toml");
    sync_file(&path, toml::to_string(&doc)?.as_bytes())?;
    keep.insert(path);
    Ok(())
}

/// npm packages per platform, plus a launcher that picks one.
pub(crate) fn npm(
    out: &Out,
    rel: &Release,
    launcher: &Path,
    base: &Path,
    keep: &mut BTreeSet<PathBuf>,
) -> Result<()> {
    let (name, bin) = (NPM, BIN);
    let mut optional = serde_json::Map::new();
    for (os, cpu, libc) in PLATFORMS {
        let pkg = format!("{name}-{os}-{cpu}");
        let mut doc = common(&pkg, out, rel);
        doc["os"] = json!([os]);
        doc["cpu"] = json!([cpu]);
        doc["files"] = json!([format!("bin/{bin}")]);
        if let Some(libc) = libc {
            doc["libc"] = json!([libc]);
        }
        write_json(&base.join(&pkg), &doc, keep)?;
        optional.insert(pkg, rel.version.clone().into());
    }
    let mut doc = common(name, out, rel);
    let launch = format!("bin/{bin}.js");
    doc["bin"] = json!({ bin: launch, BIN_ALIAS: launch });
    doc["files"] = json!(["bin/"]);
    doc["optionalDependencies"] = optional.into();
    let dir = base.join(name);
    write_json(&dir, &doc, keep)?;
    let js = dir.join("bin").join(format!("{bin}.js"));
    sync_copy(launcher, &js)?;
    keep.insert(js);
    Ok(())
}

fn common(pkg: &str, out: &Out, rel: &Release) -> Json {
    let mut doc = json!({
        "name": pkg,
        "version": rel.version,
        "description": out.description,
        "license": "MIT",
    });
    if let Some(repo) = &rel.repository {
        doc["repository"] = json!({ "type": "git", "url": format!("git+{repo}.git") });
    }
    doc
}

fn write_json(dir: &Path, doc: &Json, keep: &mut BTreeSet<PathBuf>) -> Result<()> {
    let path = dir.join("package.json");
    let text = serde_json::to_string_pretty(doc)? + "\n";
    sync_file(&path, text.as_bytes())?;
    keep.insert(path);
    Ok(())
}
