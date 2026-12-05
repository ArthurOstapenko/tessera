//! Pick checks on a mock device, then GPU parity.

mod case;
mod check;

use case::Case;

use std::collections::BTreeMap;
use std::path::Path;
use tessera_gpukit::testing::gpu_required;
use tessera_lower::{Backend, rules};
use tessera_run_device::testing::runs;

/// Cases that share one signature, so one may dominate another.
#[derive(Debug)]
pub struct Group {
    pub signature: String,
    pub cases: Vec<String>,
}

/// Runs each case in `dir`. Each of `ours` must win.
pub fn check_dir(dir: &Path, ours: &[&str]) -> Vec<Group> {
    let runs = runs();
    let cases = load(dir);
    let mut won: Vec<&'static str> = Vec::new();
    // Rules a required GPU must run, and rules it ran.
    let (mut owed, mut ran): (Vec<&str>, Vec<&str>) = (Vec::new(), Vec::new());
    let mut failed = Vec::new();
    for case in &cases {
        let g = case.graph.build();
        let picked = match check::pick(case, &g) {
            Ok(rules) => rules,
            Err(e) => {
                failed.push(format!("{}: pick: {e}", case.name));
                Vec::new()
            }
        };
        won.extend(&picked);
        if needs_gpu(case) {
            owed.extend(&picked);
        }
        match check::parity(case, &g, &runs) {
            Ok(live) if live.ran > 0 => ran.extend(&picked),
            Ok(live) if !live.foreign.is_empty() => {
                println!("{}: other chip {}", case.name, live.foreign.join(" "));
            }
            Ok(_) if needs_gpu(case) => {
                failed.push(format!(
                    "{}: {} parity did not run",
                    case.name,
                    case.backend()
                ));
            }
            Ok(_) => {}
            Err(e) => failed.push(format!("{}: parity: {e}", case.name)),
        }
    }
    let registered = rules();
    for name in ours {
        if !registered.iter().any(|r| r.name == *name) {
            failed.push(format!("{name} is not registered"));
        } else if !won.contains(name) {
            failed.push(format!("{name} does not win a case"));
        } else if owed.contains(name) && !ran.contains(name) {
            failed.push(format!("{name} did not run on the required GPU"));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
    let groups = groups(&cases);
    for group in &groups {
        println!("{}: {}", group.signature, group.cases.join(", "));
    }
    groups
}

/// A pick case whose backend `TESSERA_REQUIRE_GPU` names.
fn needs_gpu(case: &Case) -> bool {
    case.want.picks() && Backend::named(case.backend()).is_some_and(gpu_required)
}

/// Every case in `dir`'s JSON files, in file name order.
fn load(dir: &Path) -> Vec<Case> {
    let listing = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let mut paths = Vec::new();
    for item in listing {
        let path = item.expect("a directory entry").path();
        if path.extension().is_some_and(|x| x == "json") {
            paths.push(path);
        }
    }
    paths.sort();
    assert!(!paths.is_empty(), "{} has no JSON cases", dir.display());
    let mut cases: Vec<Case> = Vec::new();
    for path in paths {
        let text = std::fs::read_to_string(&path).expect("a readable case file");
        let read: Vec<Case> =
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        for pair in read.windows(2) {
            let (a, b) = (&pair[0].name, &pair[1].name);
            assert!(a < b, "{}: case {b} must sort after {a}", path.display());
        }
        for case in read {
            let twin = cases.iter().any(|c| c.name == case.name);
            assert!(!twin, "{}: case {} twice", path.display(), case.name);
            cases.push(case);
        }
    }
    cases
}

/// Cases grouped by want, graph, pins, device, knobs and layout.
fn groups(cases: &[Case]) -> Vec<Group> {
    let mut by_sig: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for case in cases {
        // Sizes and limits decide a decline.
        let sized = !case.want.picks();
        let mut want = format!("{:?} {}", case.want, case.graph.shape(sized));
        if sized {
            want = format!("{want} {:?} {:?}", case.sizes, case.platform);
        }
        let sig = format!(
            "{want} | {:?} {:?} [{}] {} calls {} {}",
            case.pins,
            case.compute,
            case.knobs.join(" "),
            case.layout,
            case.calls.len(),
            case.arch()
        );
        by_sig.entry(sig).or_default().push(case.name.clone());
    }
    let mut out = Vec::new();
    for (signature, names) in by_sig {
        if names.len() > 1 {
            out.push(Group {
                signature,
                cases: names,
            });
        }
    }
    out
}
