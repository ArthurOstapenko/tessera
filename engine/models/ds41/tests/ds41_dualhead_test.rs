//! DS4.1 TP4/TP2 screened LM head lowering and fallback tests.

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Graph, Parts, Role};
use tessera_graph_passes::{MoeShard, own_rows, own_rows_attn, shard_with};
use tessera_lower::form::{BF16_FORM as BF, named};
use tessera_lower::{Cache, Cluster, Device, Knobs, Pins, Plan, Platform, Source, Wants, ZoneKind};
use tessera_models_ds41::ds41::{Config, Moe, stepper};
use tessera_rules as _;

const SK: &str = "cuda_dh_screen";

/// Flash sizes with one layer of each attention kind.
fn config() -> Config {
    let mut c = Config::ds41_flash(16, 2048);
    let small = Config::ds41_small();
    c.stack.layers = small.stack.layers;
    c.compress_ratios = small.compress_ratios;
    c.kv_sources = small.kv_sources;
    c.index_sources = small.index_sources;
    c.index.candidate_source = small.index.candidate_source;
    c
}

fn setup(ranks: usize) -> (Graph, Device) {
    let pins = Pins::all(BF)
        .activations(BF)
        .pin("head", named("int4_g32_bf16").unwrap());
    let fl = stepper::<Moe>(&config());
    let parts = Parts::even(ranks);
    let sh = shard_with(&fl, &parts, &pins.shares(&fl), MoeShard::Tp, 200_000_000)
        .unwrap()
        .graph
        .wired(DType::Fp8);
    let dev = Device::default()
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .pinned(pins)
        .zoned(Cluster::mesh(ranks, ZoneKind::Gpu))
        .ranked((0..ranks as u32).collect());
    (sh, dev)
}

fn plan<'a>(c: &'a mut Cache, g: &Graph, role: Role, rows: u64, dev: &Device) -> &'a Plan {
    let sz = [(Seqs, 16), (Context, 2048), (Rows, rows)];
    c.wanting(g, 0, Wants::role(g, 0, role), &sz, &[], dev)
        .unwrap()
        .0
}

fn has_k(p: &Plan, k: &str) -> bool {
    p.steps.iter().any(|s| s.kernel.name() == k)
}

fn has_screen(p: &Plan, e: &str) -> bool {
    let has_e = p
        .steps
        .iter()
        .any(|s| matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry == e));
    has_k(p, SK) && has_e
}

fn check_wide(c: &mut Cache, sh: &Graph, dev: &Device, tag: &str) {
    for (r, w) in [
        (1, "dh_screen_s1"),
        (3, "dh_screen_s4"),
        (4, "dh_screen_mma"),
        (24, "dh_screen_mma2"),
        (64, "dh_screen_mma4"),
        (96, "dh_screen_mma6"),
    ] {
        assert!(
            has_screen(plan(c, sh, Role::Tokens, r, dev), w),
            "{tag} r={r}"
        );
    }
    for r in [128, 2048] {
        assert!(!has_k(plan(c, sh, Role::Tokens, r, dev), SK), "{tag} r={r}");
    }
}

#[test]
fn tp4_screened_variants() {
    let ((sh, dev), mut cache) = (setup(4), Cache::default());
    let (ow, owa) = (own_rows(&sh).unwrap(), own_rows_attn(&sh).unwrap());
    for (tag, gr) in [("own_rows", &ow), ("own_rows_attn", &owa)] {
        let p = plan(&mut cache, gr, Role::Tokens, 64, &dev);
        assert!(has_screen(p, "dh_screen_mma4"), "{tag}");
    }
    check_wide(&mut cache, &sh, &dev, "tp4");
    let lp = plan(&mut cache, &sh, Role::Logits, 64, &dev);
    assert!(!has_k(lp, "cuda_dh_screen_ab"));
}

#[test]
fn tp4_global_floor() {
    let ((sh, dev), mut kn) = (setup(4), Knobs::default());
    let (owa, mut fast) = (own_rows_attn(&sh).unwrap(), Cluster::mesh(4, ZoneKind::Gpu));
    kn.parse("dualhead:global_floor=1").unwrap();
    for l in &mut fast.links {
        (l.latency, l.rate) = (5e-6, 5e10);
    }
    let mut dev = dev.zoned(fast);
    dev.set_knobs(&kn);
    let mut cache = Cache::default();
    for rk in [0u32, 3u32] {
        let p = plan(&mut cache, &owa, Role::Tokens, 64, &dev.clone().as_rank(rk));
        let ks: Vec<_> = p.steps.iter().map(|s| s.kernel.name()).collect();
        let sd = ks.iter().position(|&k| k == "cuda_dh_seed").unwrap();
        let rs = ks.iter().position(|&k| k == "cuda_dh_rescore").unwrap();
        assert!(has_screen(p, "dh_screen_mma4") && ks[sd..rs].contains(&"all_gather"));
    }
}

#[test]
fn tp2_wide_batch_dualhead() {
    let ((sh, dev), mut cache) = (setup(2), Cache::default());
    check_wide(&mut cache, &sh, &dev, "tp2");
}
