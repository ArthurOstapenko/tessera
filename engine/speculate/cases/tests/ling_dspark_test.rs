//! Ling DSpark offline GB10 lowering, slot and prefix reuse.

use tessera_engine::ds41::dspark::ling;
use tessera_engine::testing::{host_settings, ling_draft, open_target};
use tessera_engine::{Place, Recipe, bailing, dflash_shard, mla};
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::{DType, Graph, Parts, PathSeg, Placement, Role};
use tessera_graph_passes::{DEFAULT_MIN_GATHER_ELEMS, MoeShard, shard_with};
use tessera_lower::form::{BF16_FORM as BF, named};
use tessera_lower::{Cache, Compute, Device, PEEK, Pins, Platform, Wants};
use tessera_speculate::{Drafter, Speculate};
use tessera_speculate_cases::testing::spec_events;
use tessera_testkit::{Noise, weights};

// Target vocabulary and KDA decay guards.
fn guarded(report: &tessera_lower::Report, ranks: usize) -> bool {
    if report.weight_widens != 0 || !report.declined.is_empty() || report.unused_favor.is_some() {
        return false;
    }
    let [site] = &report.findings[..] else {
        return false;
    };
    let [reject] = &site.rejections[..] else {
        return false;
    };
    match (ranks, site.rule, site.kernel.as_str(), reject.rule) {
        (1, "argmax", "peaks_chunk+argmax", "cuda_route") => {
            site.count == 1 && reject.reason == "width 157184 or k 1 outside wave top_k"
        }
        (2 | 4, "map", "map", "cuda_kda_decay") => {
            site.count == 63
                && site.site.starts_with("Scale(-5.0)")
                && reject.reason.starts_with("estimated slower than map")
        }
        _ => false,
    }
}

fn expert_pins(g: &Graph, draft: bool, ranks: usize) -> Pins {
    let tier = match (draft, ranks) {
        (true, _) => "trellis_k3_pmul1x_f16",
        (false, 4) => "trellis_k4p5_pmul1x_f16",
        _ => "trellis_k2p5_pmul1x_f16",
    };
    let mut pins = Pins::all(BF).activations(BF).kept(BF);
    for (form, names) in [
        (
            "f32",
            &["dt_bias", "a_log", "router_bias", "signs_in", "signs_out"][..],
        ),
        ("f16", &["gate_sv", "up_sv", "down_su"]),
        ("b128_f16", &["gate_su", "up_su", "down_sv"]),
    ] {
        for name in names {
            pins = pins.pin(&format!("*.{name}"), named(form).unwrap());
        }
    }
    for w in &g.weights {
        if w.ty.rank() == 3 {
            pins = pins.pin(&PathSeg::dotted(&w.path), named(tier).unwrap());
        }
    }
    pins
}

fn lower(g: &Graph, draft: bool, ranks: usize) {
    let pins = expert_pins(g, draft, ranks);
    let spark = Platform::preset("cuda", "sm_121").unwrap();
    let mut dev = Device::default().on(spark).with_compute(Compute::Bf16);
    let sh;
    let g = if ranks == 1 {
        g
    } else {
        let parts = Parts::even(ranks);
        let shares = pins.shares(g);
        let mode = MoeShard::Tp;
        let min = DEFAULT_MIN_GATHER_ELEMS;
        let split = if draft {
            dflash_shard::shard_with(g, &parts, &shares, mode, min)
        } else {
            shard_with(g, &parts, &shares, mode, min)
        }
        .unwrap();
        sh = split.graph.wired(DType::Fp8);
        for w in sh.weights.iter().filter(|w| w.ty.rank() == 3) {
            assert_ne!(w.ty.placement, Placement::Replicated, "{:?}", w.path);
        }
        dev = Place::mesh(ranks, vec![], true).device(dev);
        &sh
    };
    let dev = dev.pinned(pins);
    let mut cache = Cache::default();
    let mut sizes = vec![(Seqs, 1), (Rows, 5), (Context, 4096), (Segments, 1)];
    sizes.push(if draft { (Picks, 1) } else { (PEEK, 1) });
    for entry in 0..if draft { g.entries.len() } else { 1 } {
        let wants = Wants::roles(g, entry, &[Role::Tokens, Role::Taps]);
        let vary = &[Context, Segments];
        let report = cache.explain(g, entry, wants, &sizes, vary, &dev).unwrap();
        if !draft {
            let (plan, _) = cache.wanting(g, entry, wants, &sizes, vary, &dev).unwrap();
            let mut commits = std::collections::BTreeMap::new();
            for step in &plan.steps[plan.commit()] {
                *commits.entry(step.kernel.name()).or_insert(0) += 1;
            }
            assert_eq!(commits.get("fast_group_pool"), Some(&9));
            assert_eq!(commits.get("cuda_delta_dec_fast"), Some(&63));
            assert_eq!(commits.get("conv_silu_tri_cuda_bf16"), Some(&63));
        }
        assert!(
            !report.has_fallbacks() || (!draft && guarded(&report, ranks)),
            "tp={ranks}, entry={entry}: {}",
            report.format(10)
        );
    }
}

#[test]
fn ling_lower() {
    let mut c = bailing::Config::ling33_flash(1, 4096);
    c.base.stack.taps = vec![56, 64, 72];
    let mut cfg = ling_draft(&c, 156894, 256, 2048);
    let g_refill = ling::stepper::<mla::RotatedMoe>(&cfg, true);
    assert_eq!(g_refill.entries.len(), 4);
    cfg.wide = Some(7);
    let g = ling::stepper::<mla::RotatedMoe>(&cfg, true);
    let target = bailing::stepper::<bailing::RotatedMoe>(&c);
    for tp in [1, 2, 4] {
        lower(&g_refill, true, tp);
        lower(&g, true, tp);
        lower(&target, false, tp);
    }
}

#[test]
fn ling_speculative_prefix() {
    use tessera_engine::testing::{collect_ids, float_weights, gen_ids, kept_k, req};
    let mut c = bailing::Config::small_csa();
    c.base.stack.max_context = 40;
    c.base.stack.taps = vec![1, 2, 4];
    let mut d = ling_draft(&c, 63, 8, 8);
    d.base.experts = 8;
    let dg = ling::stepper::<mla::Moe>(&d, false);
    let dw = float_weights(&dg, 43);
    let host = host_settings();
    let open_dr = || {
        let mut dr = Drafter::open(dg.clone(), 40, 5, 63, &Recipe::default(), &host).unwrap();
        dr.set_causal(false);
        dr.load(&dw).unwrap();
        dr
    };
    let (mut da, mut dr) = (open_dr(), open_dr());
    assert!(dr.has_conf() && dr.has_ctx_pre());
    assert_eq!(dr.refill_chain(), Some((3, d.block as usize)));
    let (init, rbuf, seed) = ([3, 4], [5, 7, 9, 13, 17], [11]);
    let _ = da
        .run_cached_blocks(&[(0, 0, &init)], Wants::NONE, &[])
        .unwrap();
    let _ = dr
        .run_cached_blocks(&[(0, 0, &init)], Wants::NONE, &[])
        .unwrap();
    let _ = da
        .run_cached_blocks(&[(0, 2, &rbuf)], Wants::NONE, &[])
        .unwrap();
    let w1 = da.cached_wants_for(false, true);
    let two = da
        .run_cached_blocks(&[(0, 2 + d.block as usize, &seed)], w1, &[None])
        .unwrap();
    let w3 = dr.draft_wants_for_entry(3, false, true);
    let fused = dr
        .run_refill_chain(&[(0, 2, &rbuf, &seed)], w3, &[None])
        .unwrap();
    assert_eq!(fused[0].0, two[0].0);
    assert!(
        tessera_testkit::max_abs_diff(fused[0].1.as_ref().unwrap(), two[0].1.as_ref().unwrap())
            < 1e-4
    );
    check_replay(&mut dr);
    let tg = bailing::stepper::<bailing::Moe>(&c);
    let tw = weights(&tg, &mut Noise(29));
    let open = || open_target(&tg, &tw, 40, &host);
    let mut target = open();
    let mut sp = Speculate::new(&mut target, &mut dr).unwrap();
    assert!(sp.reuse());
    let mut run = |prompt: &[u32]| {
        let (events, stats) = spec_events(|emit| sp.generate(req(prompt, 8), emit));
        assert!(stats.steps > 0);
        let ids = collect_ids(&events);
        assert_eq!(ids, gen_ids(&mut open(), req(prompt, 8)));
        (ids, kept_k(&events))
    };
    let p = [3, 7, 11, 13, 2, 8, 17, 5, 6, 9];
    let (first, _) = run(&p);
    assert_eq!(run(&p).0, first);
    let longer = [&p[..], &first, &[31]].concat();
    assert_eq!(run(&longer).1, Some(p.len() + first.len() - 1));
}

// Reuse a slot after unrelated, longer context.
fn check_replay(dr: &mut Drafter) {
    use tessera_run::TapsIn;
    let mut rng = Noise(12);
    let width = dr.tap_width();
    let taps: Vec<_> = (0..25 * width).map(|_| rng.draw()).collect();
    let joint = |dr: &mut Drafter, h: &[f32]| {
        let q = dr
            .run_taps(0, 7, h.len() / width, 0, TapsIn::Host(h), dr.draft_wants())
            .unwrap();
        dr.read_draft(&q).unwrap()
    };
    let short = &taps[..3 * width];
    let cold = joint(dr, short);
    assert_eq!(cold.1.as_ref().unwrap().len(), dr.draft_k());
    assert_ne!(joint(dr, &taps[3 * width..]), cold);
    assert_eq!(joint(dr, short), cold);
    dr.ingest_prefill_taps(0, 7, 3, 0, TapsIn::Host(short))
        .unwrap();
    let q = dr
        .run_cached_query(0, 7, 3, dr.cached_wants_for(false, true))
        .unwrap();
    assert_eq!(dr.read_draft(&q).unwrap(), cold);
}
