use crate::v2::{Bundle, resolve_host};
use crate::{Error, Filter, Host, Recipe, Selection};
use std::path::Path;
use tessera_engine::Compute;

/// `recipe` written as a `model.json`, then read back.
fn reload(recipe: &Recipe) -> Recipe {
    let model = recipe.model_json("v", None).unwrap();
    let bundle = Bundle {
        model,
        overlays: Vec::new(),
        dir: recipe.dir.clone(),
        remote: false,
        source: "reload".into(),
        spec_backend: None,
        spec_count: None,
    };
    resolve_host(&bundle).unwrap()
}

const STACK: &str = r#"
name = "hy4-flash"
about = "Hy4-flash exlr8 stack"
[weights]
hf = "kindlingai/Hy4-flash-exlr8-k2-k3-k4@e423a8517d2ea804d40bece8ec4929e6ff7f73b9"
[lower]
compute = "bf16"
[serve]
task = "generate"
weight_dtype = "mxfp8"
max_model_len = 1048576
kv_dtype = "int4"
mtp = 5
spec_len = 5
[config."config.json"]
base_only = 1
shared = "from_base"
[profile.pro6000]
about = "1x RTX PRO 6000 (96 GB)"
filter = { backend = "cuda", arch = "sm_120*", gpus = 1, min_vram_gib = 80 }
[profile.pro6000.serve]
manifest = "bit350-v3"
slots = 4
max_batch_rows = 1024
kv_cache_tokens = 3145728
[profile.gb10x1]
about = "1x GB10 (128 GB)"
filter = { backend = "cuda", arch = "sm_121*", gpus = 1, min_vram_gib = 110, integrated = true }
[profile.gb10x1.serve]
manifest = "k4"
slots = 5
kv_cache_tokens = 5242880
[profile.gb10x2]
about = "2x GB10 TP=2"
filter = { backend = "cuda", arch = "sm_121*", gpus = 2, min_vram_gib = 110, integrated = true }
[profile.gb10x2.lower]
favor = "custom_tp2"
[profile.gb10x2.serve]
manifest = "k4"
slots = 11
kv_cache_tokens = 11534336
moe = "tp"
sums = "arx"
[profile.batch]
about = "Batched serving without MTP"
unset = ["mtp", "spec-len"]
[profile.batch.serve]
slots = 16
[profile.batch.config."config.json"]
shared = "from_batch"
"#;

fn host(b: &str, a: &str, d: &str, gpus: u32, vram_gib: u64, integrated: bool) -> Host {
    Host {
        backend: b.into(),
        arch: a.into(),
        device: d.into(),
        gpus,
        vram_bytes: vram_gib << 30,
        host_bytes: 256u64 << 30,
        integrated,
    }
}

#[test]
fn applies_profile() {
    let base = Recipe::parse(STACK, Path::new("/r/recipe.toml")).unwrap();
    let batch = base.apply_profile("batch").unwrap();
    assert_eq!(batch.active_profile.as_deref(), Some("batch"));
    assert!(batch.profile.is_empty());
    assert_eq!(batch.about.as_deref(), Some("Batched serving without MTP"));
    assert_eq!(batch.serve["slots"].as_integer(), Some(16));
    assert!(!batch.serve.contains_key("mtp") && !batch.serve.contains_key("spec_len"));
    assert_eq!(batch.overrides()["config.json"]["base_only"], 1);
    assert_eq!(batch.overrides()["config.json"]["shared"], "from_batch");

    let gb2 = base.apply_profile("gb10x2").unwrap();
    let lower = gb2.lower.as_ref().unwrap();
    assert_eq!(lower.compute, Compute::Bf16);
    assert_eq!(lower.favor.as_deref(), Some("custom_tp2"));

    let reparsed = reload(&gb2);
    assert_eq!(reparsed.name, gb2.name);
    assert_eq!(reparsed.weights, gb2.weights);
    assert_eq!(reparsed.flags(), gb2.flags());
    let back = reparsed.lower.as_ref().unwrap();
    assert!(back.compute == Compute::Bf16 && back.favor.as_deref() == Some("custom_tp2"));
}

#[test]
fn matches_filter() {
    let base = Recipe::parse(STACK, Path::new("/r/recipe.toml")).unwrap();
    for (on, want, manifest) in [
        (
            host("cuda", "sm_120a", "RTX PRO 6000", 1, 96, false),
            "pro6000",
            "bit350-v3",
        ),
        (host("cuda", "sm_121", "GB10", 1, 128, true), "gb10x1", "k4"),
        (
            host("cuda", "sm_121a", "GB10", 2, 128, true),
            "gb10x2",
            "k4",
        ),
    ] {
        let r = base.resolve_profile(None, Some(&on)).unwrap();
        assert!(
            r.selection == Selection::Auto && r.mismatches.is_empty(),
            "{want}"
        );
        assert_eq!(r.profile.as_deref(), Some(want));
        assert_eq!(r.recipe.serve["manifest"].as_str(), Some(manifest));
    }
    let mac = host("metal", "apple9", "Apple M4 Max", 1, 64, true);
    let err = base.resolve_profile(None, Some(&mac)).unwrap_err();
    assert!(matches!(err, Error::Profile(_)));
    let msg = err.to_string();
    assert!(
        ["pro6000", "gb10x1", "gb10x2"]
            .iter()
            .all(|p| msg.contains(p)),
        "{msg}"
    );

    // Explicit override succeeds even on mismatched hardware and reports mismatches.
    let forced = base.resolve_profile(Some("pro6000"), Some(&mac)).unwrap();
    assert_eq!(forced.selection, Selection::Explicit);
    assert_eq!(forced.profile.as_deref(), Some("pro6000"));
    assert!(!forced.mismatches.is_empty());
}

#[test]
fn unknown_profile() {
    let base = Recipe::parse(STACK, Path::new("/r/recipe.toml")).unwrap();
    let err = base.apply_profile("missing").unwrap_err();
    let msg = err.to_string();
    let named = ["unknown profile", "pro6000", "gb10x2"];
    assert!(named.iter().all(|p| msg.contains(p)), "{msg}");
}

#[test]
fn filter_bounds() {
    let f = Filter {
        backend: Some("CUDA".into()),
        arch: Some("sm_12*".into()),
        device: Some("*PRO 6000*".into()),
        min_gpus: Some(2),
        max_gpus: Some(4),
        min_vram_gib: Some(90.0),
        max_vram_gib: Some(128.0),
        min_host_gib: Some(128.0),
        integrated: Some(false),
        ..Filter::default()
    };
    let ok = host(
        "cuda",
        "sm_120a",
        "NVIDIA RTX PRO 6000 Blackwell",
        4,
        96,
        false,
    );
    assert!(f.matches(&ok), "{:?}", f.mismatches(&ok));
    let small_vram = host("cuda", "sm_120", "NVIDIA RTX PRO 6000", 2, 48, false);
    let why = f.mismatches(&small_vram);
    assert!(!f.matches(&small_vram));
    assert!(
        why.iter().any(|m| m.starts_with("min_vram_gib:")),
        "{why:?}"
    );
}

#[test]
fn profile_draft_lower() {
    let p = Path::new("/r/r.toml");
    let text = "name=\"m\"\n[weights]\npath=\"w\"\n[draft.lower]\ncompute=\"bf16\"\n\
        [profile.fast.draft.lower]\nfavor=\"flash\"\nshape=[[\"p2p_sum:threads\",256]]\n\
        [profile.bad.draft.lower]\nshape=[[\"spec:suffix_max\",8]]\n";
    let base = Recipe::parse(text, p).unwrap();
    let fast = base.apply_profile("fast").unwrap();
    let reparsed = reload(&fast);
    fn get(r: &Recipe) -> Option<&tessera_engine::Recipe> {
        r.draft.as_ref().and_then(|d| d.lower.as_ref())
    }
    for r in [&fast, &reparsed] {
        let dl = get(r).unwrap();
        assert!(dl.compute == Compute::Bf16 && dl.favor.as_deref() == Some("flash"));
        assert_eq!(dl.shape.get("p2p_sum", "threads"), Some(256));
    }
    assert!(matches!(base.apply_profile("bad"), Err(Error::Draft(_))));
    let empty = Recipe::parse("name=\"m\"\n[weights]\npath=\"w\"\n[draft.lower]\n", p).unwrap();
    let round = reload(&empty);
    assert!(get(&round).is_some());
    let bad = "name=\"d\"\n[weights]\npath=\"w\"\n[draft.lower]\nshape=[[\"spec:suffix_max\",8]]\n";
    let err = Recipe::parse(bad, p).unwrap_err();
    assert!(matches!(err, Error::Draft(_)) && err.to_string().contains("spec:suffix_max"));
}

const TIERS: &str = r#"
name = "q"
default_profile = "small"
[weights]
hf = "o/m@small"
[profile]
full = { filter = { min_host_gib = 56.0 }, weights = { hf = "o/m@full" } }
small = { weights = { hf = "o/m@small" } }
"#;

#[test]
fn tiers_follow_ram() {
    let base = Recipe::parse(TIERS, Path::new("/r/recipe.toml")).unwrap();
    for (gib, tier) in [(56, "full"), (55, "small")] {
        let mut on = host("cuda", "sm_120", "5090", 1, 32, false);
        on.host_bytes = gib << 30;
        let r = base.resolve_profile(None, Some(&on)).unwrap().recipe;
        assert_eq!(r.weights.hf, Some(format!("o/m@{tier}")), "{gib}");
    }
}

#[test]
fn profile_p2p_weights() {
    let btmh = |c: &str| format!("magnet:?xt=urn:btmh:1220{}", c.repeat(64));
    let (m1, m2) = (btmh("a"), btmh("b"));
    let e1 = "magnet:?xt=urn:btih:1111111111111111111111111111111111111111";
    let e2 = "magnet:?xt=urn:btih:2222222222222222222222222222222222222222";
    let hf = "org/m@0123456789abcdef0123456789abcdef01234567";
    let text = format!(
        "name=\"p\"\n[weights]\nhf=\"org/full@c1\"\nmagnet=\"{m1}\"\nrevision=\"v1\"\nextra_magnets={{clip=\"{e1}\"}}\n\
         [profile.dual.weights]\nhf=\"{hf}\"\nmagnet=\"{m2}\"\nrevision=\"v2\"\nextra_magnets={{draft=\"{e2}\"}}\n\
         [profile.local.weights]\npath=\"local/w\"\n[profile.swarm.weights]\nmagnet=\"{m2}\"\n\
         [profile.hub.weights]\nhf=\"{hf}\"\nextra={{clip=\"{hf}\"}}\n"
    );
    let base = Recipe::parse(&text, Path::new("/r/recipe.toml")).unwrap();
    let dual = base.apply_profile("dual").unwrap();
    let w = &dual.weights;
    assert!(
        w.hf.as_deref() == Some(hf) && w.magnet == Some(m2) && w.revision.as_deref() == Some("v2")
    );
    assert!(w.extra_magnets["clip"] == e1 && w.extra_magnets["draft"] == e2);
    let reparsed = reload(&dual);
    assert_eq!(reparsed.weights, dual.weights);
    let [w, swarm, hub] = ["local", "swarm", "hub"].map(|p| base.apply_profile(p).unwrap().weights);
    assert!(w.path == Some("local/w".into()) && w.hf.is_none() && w.magnet.is_none());
    assert_eq!((swarm.hf, swarm.revision), (None, None));
    assert_eq!((hub.magnet, hub.revision), (None, None));
    assert!(!hub.extra_magnets.contains_key("clip"));
}
