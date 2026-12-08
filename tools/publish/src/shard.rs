//! Splits the merged lint binary into downward-closed shards.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::Path;

use crate::Result;
use crate::emit::is_package;
use crate::meta::Meta;
use crate::plan::{BIN, Out, lib_name};
use crate::tokens::{Cursor, tokens};

/// One compiled binary shard of `tessera-lint`.
pub(crate) struct Shard {
    pub name: String,
    pub file: String,
    pub test_feature: Option<String>,
    pub pkgs: BTreeSet<usize>,
    pub owners: BTreeSet<usize>,
}

/// Complete shard assignment for the merged lint crate.
pub(crate) struct ShardPlan {
    pub shards: Vec<Shard>,
    pub pkg_feature: BTreeMap<usize, String>,
}

struct PkgInfo {
    prod_bytes: u64,
    test_bytes: u64,
    norm_deps: BTreeSet<usize>,
    all_deps: BTreeSet<usize>,
}

/// Plans balanced downward-closed shards from the workspace graph.
pub(crate) fn plan(meta: &Meta, out: &Out) -> Result<ShardPlan> {
    let mut pkgs = BTreeSet::new();
    for m in &out.members {
        pkgs.insert(m.pkg);
    }
    if pkgs.len() <= 1 {
        return Ok(single(pkgs));
    }
    let info = scan_packages(meta, &pkgs)?;
    let closures: BTreeMap<usize, BTreeSet<usize>> =
        pkgs.iter().map(|&p| (p, test_closure(p, &info))).collect();
    let single_cost: BTreeMap<usize, u64> = pkgs
        .iter()
        .map(|&p| (p, shard_cost(&closures[&p], [p], &info)))
        .collect();
    let b_min = single_cost.values().copied().max().unwrap_or(0);
    let total = shard_cost(&pkgs, pkgs.iter().copied(), &info);
    // Allow one eighth above the critical-path lower bound.
    let limit = b_min.saturating_add(b_min / 8);
    if total <= limit || b_min == 0 {
        return Ok(single(pkgs));
    }

    let mut order: Vec<usize> = pkgs.iter().copied().collect();
    order.sort_by(|a, b| single_cost[b].cmp(&single_cost[a]).then_with(|| a.cmp(b)));

    let mut raw: Vec<(BTreeSet<usize>, BTreeSet<usize>)> = Vec::new();
    for p in order {
        let cl = &closures[&p];
        let mut best: Option<(usize, u64, u64)> = None;
        for (idx, (sp, tp)) in raw.iter().enumerate() {
            let cur = shard_cost(sp, tp.iter().copied(), &info);
            let mut nsp = sp.clone();
            nsp.extend(cl.iter().copied());
            let mut ntp = tp.clone();
            ntp.insert(p);
            let nxt = shard_cost(&nsp, ntp.iter().copied(), &info);
            if nxt > limit {
                continue;
            }
            let delta = nxt.saturating_sub(cur);
            let better = match best {
                None => true,
                Some((_, b_delta, b_nxt)) => (delta, nxt) < (b_delta, b_nxt),
            };
            if better {
                best = Some((idx, delta, nxt));
            }
        }
        if let Some((idx, _, _)) = best {
            raw[idx].0.extend(cl.iter().copied());
            raw[idx].1.insert(p);
        } else {
            raw.push((cl.clone(), BTreeSet::from([p])));
        }
    }

    if raw.len() <= 1 {
        return Ok(single(pkgs));
    }

    let mut shards = Vec::with_capacity(raw.len());
    let mut pkg_feature = BTreeMap::new();
    for (idx, (sp, tp)) in raw.into_iter().enumerate() {
        let feat = format!("__lint_t_{idx}");
        for &p in &tp {
            pkg_feature.insert(p, feat.clone());
        }
        shards.push(Shard {
            name: format!("lint-{idx}"),
            file: format!("src/shard_{idx}.rs"),
            test_feature: Some(feat),
            pkgs: sp,
            owners: tp,
        });
    }
    Ok(ShardPlan {
        shards,
        pkg_feature,
    })
}

fn single(pkgs: BTreeSet<usize>) -> ShardPlan {
    ShardPlan {
        shards: vec![Shard {
            name: BIN.into(),
            file: "src/main.rs".into(),
            test_feature: None,
            owners: pkgs.clone(),
            pkgs,
        }],
        pkg_feature: BTreeMap::new(),
    }
}

fn scan_packages(meta: &Meta, pkgs: &BTreeSet<usize>) -> Result<BTreeMap<usize, PkgInfo>> {
    let mut by_name = BTreeMap::new();
    for &p in pkgs {
        by_name.insert(meta.packages[p].name.as_str(), p);
    }
    let mut out = BTreeMap::new();
    for &p in pkgs {
        let pkg = &meta.packages[p];
        let mut norm_cand = BTreeSet::new();
        let mut all_cand = BTreeSet::new();
        let mut names: BTreeMap<String, usize> = BTreeMap::new();
        for d in &pkg.dependencies {
            let Some(&q) = by_name.get(d.name.as_str()) else {
                continue;
            };
            if q == p {
                continue;
            }
            all_cand.insert(q);
            if d.kind.is_none() {
                norm_cand.insert(q);
            }
            names.insert(lib_name(&meta.packages[q]), q);
            names.insert(d.key().replace('-', "_"), q);
        }
        let (prod_bytes, test_bytes, used) = scan_dir(meta, pkg.dir(), &names)?;
        let norm_deps = norm_cand.into_iter().filter(|q| used.contains(q)).collect();
        let all_deps = all_cand.into_iter().filter(|q| used.contains(q)).collect();
        out.insert(
            p,
            PkgInfo {
                prod_bytes,
                test_bytes,
                norm_deps,
                all_deps,
            },
        );
    }
    Ok(out)
}

fn scan_dir(
    meta: &Meta,
    from: &Path,
    names: &BTreeMap<String, usize>,
) -> Result<(u64, u64, BTreeSet<usize>)> {
    let mut prod_bytes = 0u64;
    let mut test_bytes = 0u64;
    let mut used = BTreeSet::new();
    let mut todo = vec![(from.to_path_buf(), false)];
    while let Some((dir, in_test)) = todo.pop() {
        for entry in fs::read_dir(&dir)? {
            let path = entry?.path();
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            let top = dir == from;
            if path.is_dir() {
                if top && (name == "target" || name == "benches") || is_package(meta, &path) {
                    continue;
                }
                let test_dir = in_test || (top && (name == "tests" || name == "examples"));
                todo.push((path, test_dir));
                continue;
            }
            if path.extension().is_none_or(|x| x != "rs") {
                continue;
            }
            let size = fs::metadata(&path)?.len();
            let is_test = in_test || name.ends_with("_test.rs") || name == "tests.rs";
            if is_test {
                test_bytes += size;
            } else {
                prod_bytes += size;
            }
            if names.is_empty() || used.len() == names.len() {
                continue;
            }
            let text = fs::read_to_string(&path)?;
            let mut need_scan = false;
            for (ident, &q) in names {
                if !used.contains(&q) && text.contains(ident.as_str()) {
                    need_scan = true;
                    break;
                }
            }
            if need_scan {
                mark_used(&text, names, &mut used)?;
            }
        }
    }
    Ok((prod_bytes, test_bytes, used))
}

/// Marks crates referenced outside `use <crate> as _;`.
fn mark_used(
    text: &str,
    names: &BTreeMap<String, usize>,
    used: &mut BTreeSet<usize>,
) -> Result<()> {
    let toks = tokens(text).map_err(|e| format!("tokenize failed: {e}"))?;
    let t = Cursor(&toks);
    let mut i = 0;
    while i < toks.len() {
        if t.is(i, "use")
            && let Some(ident) = t.ident(i + 1)
            && names.contains_key(ident)
            && t.is(i + 2, "as")
            && t.is(i + 3, "_")
            && t.punct(i + 4, ';')
        {
            i += 5;
            continue;
        }
        if let Some(ident) = t.ident(i)
            && let Some(&q) = names.get(ident)
        {
            used.insert(q);
        }
        i += 1;
    }
    Ok(())
}

fn test_closure(seed: usize, info: &BTreeMap<usize, PkgInfo>) -> BTreeSet<usize> {
    let mut seen = BTreeSet::from([seed]);
    let mut queue = VecDeque::new();
    if let Some(p) = info.get(&seed) {
        for &d in &p.all_deps {
            if seen.insert(d) {
                queue.push_back(d);
            }
        }
    }
    while let Some(x) = queue.pop_front() {
        if let Some(p) = info.get(&x) {
            for &d in &p.norm_deps {
                if seen.insert(d) {
                    queue.push_back(d);
                }
            }
        }
    }
    seen
}

/// Weights tests at 1.5x to match `#[test]` expansion RSS.
fn shard_cost(
    pkgs: &BTreeSet<usize>,
    owners: impl IntoIterator<Item = usize>,
    info: &BTreeMap<usize, PkgInfo>,
) -> u64 {
    let mut prod = 0u64;
    for &p in pkgs {
        if let Some(pi) = info.get(&p) {
            prod += pi.prod_bytes;
        }
    }
    let mut test = 0u64;
    for p in owners {
        if let Some(pi) = info.get(&p) {
            test += pi.test_bytes;
        }
    }
    prod + (test * 3) / 2
}
