//! `Cargo.toml` for a published crate, from its members' manifests.

use std::collections::{BTreeMap, BTreeSet};

use toml::{Table, Value};

use crate::Result;
use crate::dist::Release;
use crate::meta::{Dep, Meta};
use crate::plan::{Kind, Out};

/// The published crate that holds each workspace package.
pub(crate) type Owners<'a> = BTreeMap<usize, &'a str>;

/// One dependency, merged over its naming members.
struct Want {
    req: String,
    path: Option<String>,
    package: Option<String>,
    features: BTreeSet<String>,
    default: bool,
    optional: bool,
    /// A pinned git source: the url and the rev.
    git: Option<(String, String)>,
}

pub(crate) fn manifest(meta: &Meta, out: &Out, owners: &Owners, rel: &Release) -> Result<Table> {
    let version = match out.kind {
        Kind::Bin => rel.cli.as_str(),
        _ => rel.version.as_str(),
    };
    let first = &meta.packages[out.members[0].pkg];
    let mut package = Table::new();
    package.insert("name".into(), out.name.clone().into());
    package.insert("version".into(), version.into());
    package.insert("edition".into(), first.edition.clone().into());
    package.insert(
        "license".into(),
        first.license.clone().unwrap_or_default().into(),
    );
    package.insert("description".into(), out.description.clone().into());
    package.insert("readme".into(), crate::emit::README.into());
    if let Some(repo) = &rel.repository {
        package.insert("repository".into(), repo.clone().into());
    }
    let mut doc = Table::new();
    doc.insert("package".into(), package.into());
    let mut target = Table::new();
    if out.kind == Kind::Lint
        && let Some(plan) = &out.shards
    {
        let mut bins = Vec::with_capacity(plan.shards.len());
        for sh in &plan.shards {
            let mut entry = Table::new();
            entry.insert("name".into(), sh.name.clone().into());
            entry.insert("path".into(), sh.file.clone().into());
            bins.push(Value::from(entry));
        }
        doc.insert("bin".into(), Value::Array(bins));
    } else if matches!(out.kind, Kind::Bin | Kind::Lint) {
        let bins = [crate::plan::BIN].map(|name| {
            let mut target = Table::new();
            target.insert("name".into(), name.into());
            target.insert("path".into(), "src/main.rs".into());
            Value::from(target)
        });
        doc.insert("bin".into(), Value::Array(bins.into()));
    } else {
        target.insert("path".into(), "src/lib.rs".into());
        target.insert("proc-macro".into(), (out.kind == Kind::Macro).into());
        doc.insert("lib".into(), target.into());
    }
    let all = dependencies(meta, out, owners, &rel.version)?;
    let optional: BTreeSet<String> = all
        .values()
        .flat_map(|deps| {
            deps.iter()
                .filter(|(_, w)| w.optional)
                .map(|(k, _)| k.clone())
        })
        .collect();
    for (scope, deps) in all {
        let table: Table = deps.into_iter().map(|(k, w)| (k, entry(w))).collect();
        match scope {
            None => doc.insert("dependencies".into(), table.into()),
            Some(cfg) => {
                let targets = doc.entry("target").or_insert_with(|| Table::new().into());
                let mut inner = Table::new();
                inner.insert("dependencies".into(), table.into());
                targets
                    .as_table_mut()
                    .expect("a table")
                    .insert(cfg, inner.into())
            }
        };
    }
    // `dep:` names only dependencies that stay optional.
    let kept = |e: &String| e.strip_prefix("dep:").is_none_or(|d| optional.contains(d));
    let (features, gone) = features(meta, out, owners);
    let mut features: Table = features
        .into_iter()
        .map(|(f, e)| {
            (
                f,
                Value::Array(e.into_iter().filter(kept).map(Value::from).collect()),
            )
        })
        .collect();
    if let Some(plan) = &out.shards {
        for sh in &plan.shards {
            if let Some(feat) = &sh.test_feature {
                features.insert(feat.clone(), Value::Array(Vec::new()));
            }
        }
    }
    doc.insert("features".into(), features.into());
    if !gone.is_empty() {
        // The code keeps its `cfg(feature = ...)` for the left-out features.
        let names: Vec<String> = gone.iter().map(|f| format!("\"{f}\"")).collect();
        let check = format!("cfg(feature, values({}))", names.join(", "));
        let mut cfgs = Table::new();
        cfgs.insert("level".into(), "warn".into());
        cfgs.insert("check-cfg".into(), Value::Array(vec![check.into()]));
        let mut rust = Table::new();
        rust.insert("unexpected_cfgs".into(), cfgs.into());
        let mut lints = Table::new();
        lints.insert("rust".into(), rust.into());
        doc.insert("lints".into(), lints.into());
    }
    Ok(doc)
}

type Scoped = BTreeMap<Option<String>, BTreeMap<String, Want>>;

fn dependencies(meta: &Meta, out: &Out, owners: &Owners, version: &str) -> Result<Scoped> {
    let mut all = Scoped::new();
    for m in &out.members {
        let pkg = &meta.packages[m.pkg];
        // The lint binary builds tests too.
        let dev = |d: &&Dep| out.kind == Kind::Lint && d.kind.as_deref() == Some("dev");
        for d in pkg.normal().chain(pkg.dependencies.iter().filter(dev)) {
            let (key, want) = match meta.packages.iter().position(|q| q.name == d.name) {
                Some(q) if owners.get(&q) == Some(&out.name.as_str()) => continue,
                Some(q) => {
                    let Some(other) = owners.get(&q) else {
                        // A left-out crate behind a feature: the feature goes too.
                        if d.optional {
                            continue;
                        }
                        return Err(
                            format!("{} needs {}, which is in no crate", pkg.name, d.name).into(),
                        );
                    };
                    (other.to_string(), linked(d, other, version))
                }
                None => (d.key().to_string(), external(d)),
            };
            let scope = all.entry(d.target.clone()).or_default();
            match scope.get_mut(&key) {
                Some(have) => join(have, want),
                None => drop(scope.insert(key, want)),
            }
        }
    }
    Ok(all)
}

/// An exact version: a crate needs its own release.
fn linked(d: &Dep, other: &str, version: &str) -> Want {
    let mut w = external(d);
    w.req = format!("={version}");
    w.path = Some(format!("../{other}"));
    w.package = None;
    w
}

fn external(d: &Dep) -> Want {
    Want {
        req: d.req.clone(),
        path: None,
        package: d.rename.as_ref().map(|_| d.name.clone()),
        features: d.features.iter().cloned().collect(),
        default: d.uses_default_features,
        optional: d.optional,
        git: d.source.as_deref().and_then(git_rev),
    }
}

/// The url and rev of a `git+<url>?rev=<rev>` source.
fn git_rev(source: &str) -> Option<(String, String)> {
    let rest = source.strip_prefix("git+")?;
    let (url, rev) = rest
        .split_once("?rev=")
        .expect("a git dependency pins a rev");
    let rev = rev.split('#').next().expect("split yields one piece");
    Some((url.into(), rev.into()))
}

fn join(have: &mut Want, want: Want) {
    if floor(&want.req) > floor(&have.req) {
        have.req = want.req;
    }
    have.features.extend(want.features);
    have.default |= want.default;
    have.optional &= want.optional;
    if have.git.is_none() {
        have.git = want.git;
    }
}

/// The lowest version a requirement takes, as numbers.
fn floor(req: &str) -> Vec<u64> {
    let digits = req.trim_start_matches(|c: char| !c.is_ascii_digit());
    digits.split('.').map(|n| n.parse().unwrap_or(0)).collect()
}

fn entry(w: Want) -> Value {
    let mut t = Table::new();
    t.insert("version".into(), w.req.into());
    if let Some(path) = w.path {
        t.insert("path".into(), path.into());
    }
    if let Some((url, rev)) = w.git {
        t.insert("git".into(), url.into());
        t.insert("rev".into(), rev.into());
    }
    if let Some(package) = w.package {
        t.insert("package".into(), package.into());
    }
    if !w.features.is_empty() {
        t.insert(
            "features".into(),
            Value::Array(w.features.into_iter().map(Value::from).collect()),
        );
    }
    if !w.default {
        t.insert("default-features".into(), false.into());
    }
    if w.optional {
        t.insert("optional".into(), true.into());
    }
    t.into()
}

/// Member features, links made local, and the features left out.
fn features(
    meta: &Meta,
    out: &Out,
    owners: &Owners,
) -> (BTreeMap<String, BTreeSet<String>>, BTreeSet<String>) {
    let mut all: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut gone = BTreeSet::new();
    for m in &out.members {
        let pkg = &meta.packages[m.pkg];
        for (name, entries) in &pkg.features {
            if left_out(meta, owners, m.pkg, name) {
                gone.insert(name.clone());
                continue;
            }
            let set = all.entry(name.clone()).or_default();
            for e in entries {
                if dead(meta, owners, m.pkg, e) {
                    continue;
                }
                let local = feature(meta, m.pkg, e, out, owners);
                set.extend(local.filter(|l| l != name));
            }
        }
    }
    (all, gone)
}

/// Whether all entries of feature `name` are [`dead`].
fn left_out(meta: &Meta, owners: &Owners, p: usize, name: &str) -> bool {
    let entries = &meta.packages[p].features[name];
    !entries.is_empty() && entries.iter().all(|e| dead(meta, owners, p, e))
}

/// Whether `e` enables only left-out crates or features.
fn dead(meta: &Meta, owners: &Owners, p: usize, e: &str) -> bool {
    let pkg = &meta.packages[p];
    let (key, feat) = match e.split_once('/') {
        Some((dep, feat)) => (dep.trim_end_matches('?'), Some(feat)),
        None if pkg.features.contains_key(e) => return left_out(meta, owners, p, e),
        None => (e.strip_prefix("dep:").unwrap_or(e), None),
    };
    let Some(d) = pkg.dependencies.iter().find(|d| d.key() == key) else {
        return false;
    };
    let Some(q) = meta.packages.iter().position(|q| q.name == d.name) else {
        return false;
    };
    !owners.contains_key(&q) || feat.is_some_and(|f| dead(meta, owners, q, f))
}

fn feature(meta: &Meta, p: usize, e: &str, out: &Out, owners: &Owners) -> Option<String> {
    let Some((dep, feat)) = e.split_once('/') else {
        return Some(e.into());
    };
    let key = dep.trim_end_matches('?');
    let pkg = &meta.packages[p];
    let d = pkg.dependencies.iter().find(|d| d.key() == key)?;
    let Some(q) = meta.packages.iter().position(|q| q.name == d.name) else {
        return Some(e.into());
    };
    match owners.get(&q) {
        Some(o) if *o == out.name => Some(feat.into()),
        Some(o) => Some(format!("{o}{}/{feat}", &dep[key.len()..])),
        None => None,
    }
}
