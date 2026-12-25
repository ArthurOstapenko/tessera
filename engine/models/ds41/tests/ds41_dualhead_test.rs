//! DS4.1 TP4 screened LM head lowering and fallback tests.

use tessera_graph::{DType, DimName, Graph, Parts, Role};
use tessera_graph_passes::{MoeShard, own_rows, own_rows_attn, shard_with};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Cache, Cluster, Device, Knobs, Pins, Plan, Platform, Source, Wants, ZoneKind};
use tessera_models_ds41::ds41::{Config, Moe, stepper};
use tessera_rules as _;

fn setup() -> (Graph, Device) {
    let head = named("int4_g32_bf16").unwrap();
    let pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .pin("head", head);
    let fl = stepper::<Moe>(&Config::ds41_flash(16, 2048));
    let parts = Parts::even(4);
    let sh = shard_with(&fl, &parts, &pins.shares(&fl), MoeShard::Tp, 200_000_000)
        .unwrap()
        .graph
        .wired(DType::Fp8);
    let dev = Device::default()
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .pinned(pins)
        .zoned(Cluster::mesh(4, ZoneKind::Gpu))
        .ranked(vec![0, 1, 2, 3]);
    (sh, dev)
}

fn plan<'a>(c: &'a mut Cache, g: &Graph, role: Role, rows: u64, dev: &Device) -> &'a Plan {
    let sz = [
        (DimName::Seqs, 16),
        (DimName::Context, 2048),
        (DimName::Rows, rows),
    ];
    c.wanting(g, 0, Wants::role(g, 0, role), &sz, &[], dev)
        .unwrap()
        .0
}

fn has_k(p: &Plan, k: &str) -> bool {
    p.steps.iter().any(|s| s.kernel.name() == k)
}

fn has_entry(p: &Plan, e: &str) -> bool {
    p.steps
        .iter()
        .any(|s| matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry == e))
}

#[test]
fn tp4_screened_variants() {
    let (sh, dev) = setup();
    let (ow, owa) = (own_rows(&sh).unwrap(), own_rows_attn(&sh).unwrap());
    let mut cache = Cache::default();
    for (tag, gr) in [("sh", &sh), ("own_rows", &ow), ("own_rows_attn", &owa)] {
        let p = plan(&mut cache, gr, Role::Tokens, 64, &dev);
        assert!(has_k(p, "cuda_dh_screen"), "{tag}");
        assert!(has_entry(p, "dh_screen_mma4"), "{tag}");
    }
}

#[test]
fn tp4_screened_fallbacks() {
    let (sh, dev) = setup();
    let mut cache = Cache::default();
    let pf = plan(&mut cache, &sh, Role::Tokens, 2048, &dev);
    assert!(!has_k(pf, "cuda_dh_screen"));
    let log = plan(&mut cache, &sh, Role::Logits, 64, &dev);
    assert!(!has_k(log, "cuda_dh_screen_ab"));
}

#[test]
fn tp4_global_floor() {
    let (sh, dev) = setup();
    let owa = own_rows_attn(&sh).unwrap();
    let mut kn = Knobs::default();
    kn.parse("dualhead:global_floor=1").unwrap();
    let mut fast = Cluster::mesh(4, ZoneKind::Gpu);
    for l in &mut fast.links {
        (l.latency, l.rate) = (5e-6, 5e10);
    }
    let mut dev = dev.zoned(fast);
    dev.set_knobs(&kn);
    let mut cache = Cache::default();
    for rk in [0u32, 3u32] {
        let d = dev.clone().as_rank(rk);
        let p = plan(&mut cache, &owa, Role::Tokens, 64, &d);
        let ks: Vec<_> = p.steps.iter().map(|s| s.kernel.name()).collect();
        let sd = ks.iter().position(|&k| k == "cuda_dh_seed").unwrap();
        let rs = ks.iter().position(|&k| k == "cuda_dh_rescore").unwrap();
        assert!(has_k(p, "cuda_dh_screen") && has_entry(p, "dh_screen_mma4"));
        assert!(ks[sd..rs].contains(&"all_gather"), "rank {rk}");
    }
}
