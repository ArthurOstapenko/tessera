//! Selection, knob, and CUDA parity tests for fused prefill MoE.

use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::{Graph, Order};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::named;
use tessera_lower::{Compute, Device, Plan, Platform, Settings, Source, Weight};
use tessera_rule_cases::testing::trellis::{
    MoeSpec, entries, fill_f32, gpu_platform, grid, has_def, layer_scope, live_cuda, low, moe_dev,
    moe_graph, pack_cycled, sm120,
};
use tessera_run::open;
use tessera_run::overrides::{Overrides, Pending};
use tessera_testkit::{Noise, Scratch, cosine_f32, max_abs_diff};

type GpuCtx = (Settings, Platform);

fn synth_device(fname: &str, bf16: bool, compute: Compute) -> (Platform, Device) {
    let plat = sm120("NVIDIA RTX 5090", 170, 1792e9);
    (plat.clone(), moe_dev(&plat, compute, fname, bf16))
}

fn gb10_plat() -> Platform {
    gpu_platform(
        ["cuda", "sm_121", "NVIDIA GB10"],
        48,
        273e9,
        [48 << 10, 99 << 10],
        true,
    )
}

fn plat86(base: &Platform) -> Platform {
    let mut p = base.clone();
    p.arch = "sm_86".into();
    if let Some(r) = p.row.as_mut() {
        r.mxfp8_tile = None;
    }
    p
}

fn spec_dims(experts: usize, top_k: usize, hidden: usize, ffn: usize, out_dim: usize) -> MoeSpec {
    MoeSpec {
        experts,
        top_k,
        hidden,
        ffn,
        out_dim,
        ..MoeSpec::default()
    }
}

fn has_rule(p: &Plan, rule: &str) -> bool {
    p.steps.iter().any(|s| s.rule == rule)
}

fn live_gpu() -> Option<GpuCtx> {
    let ctx = live_cuda()?;
    ctx.1.row.as_ref()?.fp16_tile.map(|_| ctx)
}

fn assert_entries(tag: &str, plan: &Plan, wants: &[&str]) {
    let got = entries(plan, |_| true);
    for &want in wants {
        assert!(got.contains(&want), "{tag}: missing {want} in {got:?}");
    }
}

type Route = (Vec<u32>, Vec<f32>);

fn perm_rows<T: Copy>(src: &[T], perm: &[usize], width: usize) -> Vec<T> {
    perm.iter()
        .flat_map(|&r| src[r * width..(r + 1) * width].iter().copied())
        .collect()
}

fn run_case(
    ctx: &GpuCtx,
    spec: MoeSpec,
    fname: &str,
    knobs: &[&str],
    rt: Route,
    x_in: Option<Tensor>,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let dev = moe_dev(&ctx.1, Compute::Bf16, fname, spec.bf16_io);
    run_on(
        ctx,
        spec,
        fname,
        knobs,
        rt,
        x_in,
        seed,
        dev,
        "picked_trellis_moe_prefill",
    )
}

#[allow(clippy::too_many_arguments)]
fn run_on(
    ctx: &GpuCtx,
    spec: MoeSpec,
    fname: &str,
    knobs: &[&str],
    (picks, wts): Route,
    x_in: Option<Tensor>,
    seed: u64,
    mut dev: Device,
    rule: &str,
) -> (Vec<f32>, Vec<f32>) {
    let rows = picks.len() / spec.top_k;
    let mut rng = Noise(seed);
    let g = moe_graph(spec, None);
    let (up_n, gate_n) = fname.split_once('+').unwrap_or((fname, fname));
    let fnames = [up_n, gate_n, up_n];
    let block_su = knobs.iter().any(|k| k.contains("one_slot="));
    for ks in knobs {
        let full = if ks.contains(':') {
            (*ks).into()
        } else {
            format!("picked_trellis_moe_prefill:{ks}")
        };
        dev.knobs.parse(&full).unwrap();
    }
    let plan = low(&g, rows as u64, &dev);
    assert!(
        has_rule(&plan, rule),
        "{fname}: {:?}",
        plan.steps.iter().map(|s| s.rule).collect::<Vec<_>>()
    );
    if knobs.iter().any(|k| k.ends_with("one_slot=1")) {
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let single = |n: &&str| n.starts_with("picked_trellis_prep") && !n.contains("prep2");
        assert!(names.iter().any(single), "{fname}: {names:?}");
    }
    if rule == "picked_trellis_moe_prefill" && spec.signs_in && !spec.bf16_w {
        assert!(!has_rule(&plan, "map"));
    }
    let mut runner = open(plan, &ctx.0).unwrap();
    let mut ref_w = Vec::new();
    let dims = [
        (spec.hidden, spec.ffn),
        (spec.hidden, spec.ffn),
        (spec.ffn, spec.out_dim),
    ];
    for (idx, (in_d, out_d)) in dims.into_iter().enumerate() {
        let f = named(fnames[idx]).unwrap();
        let packed = pack_cycled([spec.experts, in_d, out_d], fnames[idx], 1, &mut rng);
        let su = if block_su && idx < 2 {
            let mut v = Vec::with_capacity(spec.experts * in_d);
            for _ in 0..spec.experts * in_d / 128 {
                let s = -(0.005 + rng.draw().abs() * 0.025);
                v.extend(std::iter::repeat_n(s, 128));
            }
            Tensor::f32(vec![spec.experts, in_d], v)
        } else {
            fill_f32(vec![spec.experts, in_d], 1.0, &mut rng)
        };
        let sv = fill_f32(vec![spec.experts, out_d], 0.25, &mut rng);
        let base = (idx * 3) as u32;
        runner
            .load_weight(base, &Weight::Packed(f, packed.clone()))
            .unwrap();
        runner.load(base + 1, su.view()).unwrap();
        runner.load(base + 2, sv.view()).unwrap();
        let raw = Tensor::f32(vec![spec.experts, out_d, in_d], f.unpack_all(&packed));
        ref_w.extend([raw, su, sv]);
    }
    let mut wi = 9u32;
    for (on, dim) in [(spec.signs_out, spec.out_dim), (spec.signs_in, spec.hidden)] {
        if on {
            let sg = fill_f32(vec![dim], 1.0, &mut rng);
            runner.load(wi, sg.view()).unwrap();
            ref_w.push(sg);
            wi += 1;
        }
    }
    let x_t = x_in.unwrap_or_else(|| fill_f32(vec![rows, spec.hidden], 0.5, &mut rng));
    let p_t = Tensor::u32(vec![rows, spec.top_k], picks);
    let w_t = Tensor::f32(vec![rows, spec.top_k], wts);
    let take = |mut v: Vec<Tensor>| v.remove(0).floats().unwrap().to_vec();
    let got = take(runner.run(&[x_t.view(), p_t.view(), w_t.view()]).unwrap());
    let want = take(run(&g, &ref_w, 0, &[x_t, p_t, w_t]).unwrap());
    (got, want)
}

fn assert_parity(tag: &str, got: &[f32], want: &[f32], min_cos: f32) {
    assert_eq!(got.len(), want.len(), "{tag}: length");
    assert!(got.iter().all(|v| v.is_finite()), "{tag}: non-finite");
    let peak = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if peak == 0.0 {
        assert!(got.iter().all(|&v| v == 0.0), "{tag}: non-zero");
        return;
    }
    let (cos, diff) = (cosine_f32(got, want), max_abs_diff(got, want));
    assert!(
        cos >= min_cos && diff < 0.08 * peak + 1e-3,
        "{tag}: cos={cos:.6} diff={diff:.6}"
    );
}

#[test]
fn pf_select_rules() {
    let (plat, dev) = synth_device("trellis_k3_pmcgx", true, Compute::Bf16);
    let spec = MoeSpec::default();
    let g = moe_graph(spec, None);
    let pfor = |p: &Platform, g: &Graph, f: &str, r: u64, bf: bool, c: Compute| {
        low(g, r, &moe_dev(p, c, f, bf))
    };
    let plan = low(&g, 128, &dev);
    let want = ["pf_prep2", "pf_fc1_k3", "pf_dn2_k3", "ptr_cast_bf16"];
    assert_entries("k3_default", &plan, &want);
    let (mut s_now, mut s_f32, mut s_ax0) = (spec, spec, spec);
    s_now.bf16_w = false;
    (s_f32.bf16_io, s_f32.softcap, s_ax0.mix_axis) = (false, Some(25.0), Some(0));
    assert!(!has_rule(&low(&moe_graph(s_now, None), 128, &dev), "map"));
    let dn_any = |s: &tessera_lower::Step| {
        s.kernel.name() == "picked_trellis_pf_down" && s.kernel.order() == Order::Any
    };
    assert!(plan.steps.iter().any(dn_any));
    let p_ex = pfor(&plat, &g, "trellis_k3_pmcgx", 128, true, Compute::Exact);
    let fused = p_ex
        .steps
        .iter()
        .any(|s| s.rule.starts_with("picked_trellis_"));
    assert!(!fused);
    let g_f32 = moe_graph(s_f32, None);
    let mut d_f32 = moe_dev(&plat, Compute::Exact, "trellis_mix_pmcgx", false);
    let p_f16 = low(&g_f32, 128, &d_f32);
    assert_entries("exact_f16", &p_f16, &["ptr_prep2_f16", "ptr_pre8_pmcgx_k2"]);
    let k3p = "trellis_k3_pmul1x";
    let p_pm = pfor(&plat, &g_f32, k3p, 128, false, Compute::Exact);
    let want = ["ptr_prep2_f16", "ptr_pre8_pmul1x_k2"];
    assert_entries("exact_pmul1x", &p_pm, &want);
    assert!(!p_f16.steps.iter().any(|s| s.kernel.order() == Order::Any));
    let gmr = "picked_trellis:group_min_rows=512";
    d_f32.knobs.parse(gmr).unwrap();
    assert!(!entries(&low(&g_f32, 100, &d_f32), |_| true).contains(&"ptr_prep2_f16"));

    for proj in ["up", "gate", "down"] {
        for bf16_io in [true, false] {
            let gs = moe_graph(MoeSpec { bf16_io, ..spec }, Some(proj));
            let mut rec = moe_dev(&plat, Compute::Bf16, "trellis_k3_pmcgx", bf16_io).recipe();
            rec.scoped.push(layer_scope(Compute::Exact));
            let ps = low(&gs, 128, &Device::default().on(plat.clone()).with(&rec));
            let es = entries(&ps, |_| true);
            let prep = |e: &&str| e.starts_with("ptr_prep2") || e.starts_with("pf_prep2");
            assert!(!es.iter().any(prep));
        }
    }
    let g_ax0 = moe_graph(s_ax0, None);
    for (gr, rows) in [(&g_ax0, 128u64), (&g, 1)] {
        let plan = low(gr, rows, &dev);
        assert!(!has_rule(&plan, "picked_trellis_moe_prefill"));
    }

    let pbf = |p: &Platform, f: &str, r: u64| pfor(p, &g, f, r, true, Compute::Bf16);
    for (f, fc1, dn) in [
        ("trellis_k4_pmcgx", "pf_fc1_k4", "pf_dn2_k4"),
        ("trellis_mix_pmcgx", "pf_fc1_pmcgx", "pf_dn2_pmcgx"),
        ("trellis_k3_mul1", "pf_fc1_k3_mul1", "pf_dn2_k3_mul1"),
    ] {
        assert_entries(f, &pbf(&plat, f, 128), &["pf_prep2", fc1, dn]);
    }
    for (fname, book, bits) in [
        ("trellis_k1p5_pmul1x_f16", 3, Some(3)),
        ("trellis_k4p5_pmul1x_f16", 3, Some(9)),
        ("trellis_mix_pmul1x_f16", 3, None),
        ("trellis_k2p5_pmcgx", 2, Some(5)),
        ("trellis_k3_pmul1x_f16", 3, Some(6)),
        ("trellis_k2p5_pmul1x", 4, Some(5)),
    ] {
        let p = pbf(&plat, fname, 128);
        let pair = if bits == Some(9) {
            ["pf_fc1_k4p5", "pf_dn2_k4p5"]
        } else {
            ["pf_fc1_k2", "pf_dn2_k2"]
        };
        assert_entries(fname, &p, &["pf_prep2_f16", pair[0], pair[1]]);
        for entry in pair {
            assert!(has_def(&p, entry, &format!("#define PF_K2_BOOK {book}")));
            let want = bits.map(|b| format!("#define PF_K2_BITS {b}"));
            let needle = want.as_deref().unwrap_or("#define PF_K2_BITS");
            assert_eq!(has_def(&p, entry, needle), bits.is_some());
        }
    }
    for other in ["trellis_k2p5_pmcgx", "trellis_k2p5_pmul1x_f16"] {
        let p = pbf(&plat, &format!("trellis_k4p5_pmul1x_f16+{other}"), 128);
        assert!(!has_rule(&p, "picked_trellis_moe_prefill"));
    }
    // Whole pmul1x widths stay on MXFP8 tiles.
    for k in [2, 3, 4] {
        let fname = format!("trellis_k{k}_pmul1x");
        let p = pbf(&plat, &fname, 2048);
        let [fc1, dn] = ["fc1", "dn2"].map(|s| format!("pf_{s}_k{k}_pmul1x"));
        assert_entries(&fname, &p, &["pf_prep2", &fc1, &dn]);
        let got = entries(&p, |_| true);
        assert!(
            !got.iter().any(|e| e.ends_with("_f16") || *e == "pf_fc1_k2"),
            "{got:?}"
        );
    }
    let p86_plat = plat86(&plat);
    for (fname, tag) in [
        ("trellis_k2", "k2_mcg"),
        ("trellis_k3", "k3_mcg"),
        ("trellis_k4", "k4_mcg"),
        ("trellis_k2_mul1", "k2_mul1"),
        ("trellis_k3_mul1", "k3_mul1"),
        ("trellis_k4_mul1", "k4_mul1"),
        ("trellis_mix_mul1", "mul1"),
        ("trellis_k3_pmcgx", "k3"),
        ("trellis_k4_pmul1x", "k4_pmul1x"),
    ] {
        let [fc1, dn] = ["fc1", "dn2"].map(|s| format!("pf_{s}_{tag}_f16"));
        let p86 = pbf(&p86_plat, fname, 128);
        assert_entries(fname, &p86, &["pf_prep2_f16", &fc1, &dn, "ptr_cast_bf16"]);
        assert_ne!(
            entries(&p86, |_| true),
            entries(&pbf(&plat, fname, 128), |_| true)
        );
    }
    // Measured on GB10: down + mean beats down with atomic Mix.
    let (gb10, glm) = (
        gb10_plat(),
        moe_graph(spec_dims(256, 8, 6144, 2048, 6144), None),
    );
    for fname in ["trellis_k4_mul1", "trellis_k2_mul1"] {
        let plan = pfor(&gb10, &glm, fname, 8192, true, Compute::Bf16);
        let got = entries(&plan, |_| true);
        assert!(
            has_rule(&plan, "mean") && !got.iter().any(|e| e.ends_with("_mwb")),
            "{got:?}"
        );
    }
}

#[test]
fn pf_knobs_route() {
    let g = moe_graph(MoeSpec::default(), None);
    let mut dev = synth_device("trellis_k3_pmcgx", true, Compute::Bf16).1;
    let mut d_ord = dev.clone();
    let ks_a =
        "dual_ob=0 prep_min_blocks=4 fc1_min_blocks=1 down_min_blocks=1 bm=32 down_swizzle=2";
    for (d, ks) in [(&mut dev, ks_a), (&mut d_ord, "ordered=1 down_swizzle=2")] {
        for k in ks.split_whitespace() {
            d.knobs
                .parse(&format!("picked_trellis_moe_prefill:{k}"))
                .unwrap();
        }
    }
    let chk = |p: &Plan, spec: &str| {
        let es = entries(p, |_| true);
        for kv in spec.split(';') {
            let (e, d) = kv.split_once(':').unwrap();
            let (want, d) = d.strip_prefix('!').map_or((true, d), |s| (false, s));
            assert!(es.contains(&e), "missing {e}");
            let needle = format!("#define {d}");
            let hit = p.steps.iter().any(|s| match s.kernel.source() {
                Source::Fixed { entry, text } if entry == e => text.0.iter().any(|t| {
                    t.lines()
                        .take_while(|l| l.starts_with("#define "))
                        .any(|l| l.contains(&needle))
                }),
                _ => false,
            });
            assert_eq!(hit, want, "{e} {d}");
        }
    };
    let plan = low(&g, 128, &dev);
    assert_entries("knobs_dn1", &plan, &["pf_dn1_k3"]);
    chk(
        &plan,
        "pf_prep2:PF_PREP_BLK 4;pf_prep2:PF_BM 32;pf_fc1_k3:PF_FC1_BLK 1;pf_dn1_k3:PF_DOWN_BLK 1;pf_dn1_k3:PF_DOWN_SWIZZLE 2",
    );
    let p_ord = low(&g, 128, &d_ord);
    assert_entries("ordered_default", &p_ord, &["pf_dn1_k3"]);
    assert!(!has_def(&p_ord, "pf_dn1_k3", "#define PF_DOWN_SWIZZLE 2"));
    let down = p_ord.steps.last().unwrap();
    assert_eq!(down.kernel.name(), "picked_trellis_pf_down");
    assert_eq!(down.kernel.order(), Order::PerConfig);
    let mut sp = MoeSpec::default();
    (sp.experts, sp.top_k) = (32, 4);
    let (_, d_sp) = synth_device("trellis_k1p5_pmul1x_f16", true, Compute::Bf16);
    let p_sp = low(&moe_graph(sp, None), 256, &d_sp);
    chk(
        &p_sp,
        "pf_fc1_k2:PF_BM 32;pf_fc1_k2:PF_FC1_BLK 3;pf_dn2_k2:PF_DOWN_BLK 3",
    );
    // Check unset knobs and prefill evict/dn1_min_blocks routing.
    let (k3, pfx) = ("trellis_k3_pmcgx", "picked_trellis_moe_prefill");
    for plat in [synth_device(k3, true, Compute::Bf16).0, gb10_plat()] {
        let mut d0 = moe_dev(&plat, Compute::Bf16, k3, true);
        d0.knobs.parse("picked_trellis:evict=0").unwrap();
        let p0 = low(&g, 128, &d0);
        assert!(has_rule(&p0, pfx));
        for e in entries(&p0, |_| true) {
            chk(&p0, &format!("{e}:!PF_W_EVICT;{e}:!PF_DN1_BLK"));
        }
    }
    let cases = [
        "trellis_k3_pmcgx|evict=0 dual_ob=0 dn1_min_blocks=4|\
         pf_fc1_k3:PF_W_EVICT 0;pf_dn1_k3:PF_W_EVICT 0;pf_dn1_k3:PF_DN1_BLK 4;\
         pf_prep2:!PF_W_EVICT;pf_dn1_k3:!PF_DOWN_BLK",
        "trellis_k3_pmcgx|evict=1 dual_ob=1 dn1_min_blocks=4|\
         pf_fc1_k3:PF_W_EVICT 1;pf_dn2_k3:PF_W_EVICT 1;\
         pf_prep2:!PF_W_EVICT;pf_dn2_k3:!PF_DN1_BLK",
        "trellis_k3_pmcgx|dual_ob=0 down_min_blocks=1 dn1_min_blocks=4|\
         pf_dn1_k3:PF_DOWN_BLK 1;pf_dn1_k3:PF_DN1_BLK 4",
        "trellis_mix_pmcgx|dual_ob=0 dn1_min_blocks=4|pf_dn1_pmcgx:!PF_DN1_BLK",
    ];
    for row in cases {
        let mut it = row.split('|');
        let (f, ks, spec) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
        let mut d = synth_device(f, true, Compute::Bf16).1;
        for k in ks.split_whitespace() {
            d.knobs.parse(&format!("{pfx}:{k}")).unwrap();
        }
        chk(&low(&g, 128, &d), spec);
    }
}

// Skewed routing: expert 0 exceeds 64 rows, expert 4 empty.
fn skewed(rows: usize) -> (Vec<u32>, Vec<f32>) {
    let picks = (0..rows)
        .flat_map(|r| [0u32, (1 + (r % 3)) as u32, if r % 11 == 0 { 5 } else { 2 }])
        .collect();
    let wts = (0..rows * 3).map(|i| 0.2 + 0.1 * (i % 5) as f32).collect();
    (picks, wts)
}

#[test]
fn pf_cuda_parity() {
    let Some(ctx) = live_gpu() else { return };
    let (rows, spec) = (73usize, spec_dims(6, 3, 256, 256, 384));
    let (picks, wts) = skewed(rows);
    let run = |s, f, k, sd| run_case(&ctx, s, f, k, (picks.clone(), wts.clone()), None, sd);
    let formats = "\
        trellis_k3_pmcgx trellis_k4_pmcgx trellis_mix_pmcgx trellis_k4 trellis_k3_mul1 trellis_mix_mul1 \
        trellis_k1p5_pmul1x_f16 trellis_mix_pmul1x_f16 \
        trellis_k1p5_pmul1x_f16+trellis_k2p5_pmul1x_f16 \
        trellis_k1p5_pmul1x_f16+trellis_k2p5_pmcgx trellis_k4p5_pmul1x_f16 \
        trellis_k2p5_pmcgx trellis_k3_pmul1x_f16 trellis_k3_pmul1x \
        trellis_k4_pmul1x trellis_mix_pmul1x trellis_k2p5_pmul1x";
    for (idx, fname) in formats.split_whitespace().enumerate() {
        let (got, want) = run(spec, fname, &[], 0xA11C_0001 + idx as u64);
        assert_parity(fname, &got, &want, 0.998);
    }
    // Ordered sums match across runs and row permutations.
    let x_ord = fill_f32(vec![rows, spec.hidden], 0.5, &mut Noise(0x0DE7_1234));
    let perm: Vec<usize> = (0..rows).map(|r| (r * 37 + 11) % rows).collect();
    let xr = perm_rows(x_ord.floats().unwrap(), &perm, spec.hidden);
    let xp = Tensor::f32(vec![rows, spec.hidden], xr);
    let rt_p = (
        perm_rows(&picks, &perm, spec.top_k),
        perm_rows(&wts, &perm, spec.top_k),
    );
    for dual in ["dual_ob=1", "dual_ob=0"] {
        let k = ["ordered=1", dual];
        let ord = |rt, x| run_case(&ctx, spec, "trellis_k3_pmcgx", &k, rt, Some(x), 0x0DE7_0001);
        let (a, want) = ord((picks.clone(), wts.clone()), x_ord.clone());
        let (b, _) = ord((picks.clone(), wts.clone()), x_ord.clone());
        let (po, _) = ord(rt_p.clone(), xp.clone());
        assert_parity(dual, &a, &want, 0.998);
        assert_eq!(a, b, "{dual}");
        assert_eq!(po, perm_rows(&a, &perm, spec.out_dim), "{dual} perm");
    }
    let mut cap = spec;
    (cap.softcap, cap.bf16_io, cap.bf16_w) = (Some(8.0), false, false);
    let (got_d, want_d) = run(cap, "trellis_k3_pmcgx", &[], 0xCA95_0002);
    assert_parity("softcap_dual", &got_d, &want_d, 0.998);
    let (got_s, _) = run(cap, "trellis_k3_pmcgx", &["dual_ob=0"], 0xCA95_0002);
    assert_parity("dual_vs_single", &got_d, &got_s, 0.99999);
    let mut clamp = spec;
    clamp.clamp = Some(7.0);
    let dev_k4 = moe_dev(&ctx.1, Compute::Bf16, "trellis_k4_pmcgx", true);
    assert!(has_rule(
        &low(&moe_graph(clamp, None), 128, &dev_k4),
        "picked_trellis_moe_prefill"
    ));
    let (got_cl, want_cl) = run(clamp, "trellis_k4_pmcgx", &[], 0xC1A0_0003);
    assert_parity("clamp_k4_dual", &got_cl, &want_cl, 0.998);
    let (mut sw, k1p5, k2) = (spec, "trellis_k1p5_pmul1x_f16", "trellis_k2_pmul1x_f16");
    sw.out_dim = 640;
    for (t, f, k, sd) in [
        ("bm16", k1p5, &["bm=16"][..], 1),
        ("bm32_sw2", k1p5, &["bm=32", "down_swizzle=2"][..], 2),
        ("bm16_ord", k1p5, &["bm=16", "ordered=1"][..], 3),
        ("mx8_bm32", "trellis_k3_pmcgx", &["bm=32"][..], 4),
        ("fuse1", k1p5, &["bm=32", "fuse_prep=1"][..], 5),
        ("fuse2", k1p5, &["bm=32", "fuse_prep=2"][..], 6),
        ("fuse2_k2", k2, &["bm=32", "fuse_prep=2"][..], 7),
    ] {
        let (got, want) = run(sw, f, k, 0xB116_0000 + sd);
        assert_parity(t, &got, &want, 0.998);
    }
}

#[test]
fn pf_cuda_exact_chain() {
    let Some(ctx) = live_gpu().filter(|c| c.1.row.as_ref().is_some_and(|r| r.mxfp8_tile.is_some()))
    else {
        return;
    };
    let (rows, rt) = (73usize, skewed(73));
    for (fname, softcap) in [
        ("trellis_mix_pmcgx", Some(25.0)),
        ("trellis_k3_mul1", None),
        ("trellis_k3_pmul1x", None),
    ] {
        let mut spec = spec_dims(6, 3, 256, 256, 384);
        (spec.softcap, spec.bf16_io, spec.bf16_w) = (softcap, false, false);
        let go = |d, r| run_on(&ctx, spec, fname, &[], rt.clone(), None, 0xE7AC_0001, d, r);
        let dev = moe_dev(&ctx.1, Compute::Exact, fname, false);
        let cdev = dev.clone().without("picked_trellis_prep2_f16");
        let grp = entries(&low(&moe_graph(spec, None), rows as u64, &cdev), |r| {
            r == "picked_trellis"
        });
        assert_eq!(
            grp.iter().filter(|e| e.starts_with("ptr_pf")).count(),
            3,
            "{grp:?}"
        );
        let ((fused, want), (chain, _)) = (
            go(dev, "picked_trellis_prefill"),
            go(cdev, "picked_trellis"),
        );
        assert_parity(fname, &fused, &want, 0.998);
        assert!(
            fused
                .iter()
                .zip(&chain)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{fname}: mismatch"
        );
    }
}

#[test]
fn pf_cuda_edges() {
    let Some(ctx) = live_gpu() else { return };
    let mut spec = spec_dims(4, 2, 128, 128, 384);
    (spec.signs_in, spec.signs_out, spec.bf16_w) = (false, false, false);
    let rows = 68usize;
    let picks_mix: Vec<u32> = (0..rows)
        .flat_map(|r| [if r % 3 == 0 { 99 } else { 0 }, 99])
        .collect();
    let val = |i: usize| {
        if i.is_multiple_of(7) {
            -0.0
        } else {
            0.25 * ((i % 5) as f32 - 2.0)
        }
    };
    let x_sz = Tensor::f32(
        vec![rows, spec.hidden],
        (0..rows * spec.hidden).map(val).collect(),
    );
    let w = vec![0.5f32; rows * 2];
    for knobs in [
        &[][..],
        &["ordered=1"][..],
        &["ordered=0", "fused_cast=1"][..],
        &["ordered=0", "fused_cast=1", "dual_ob=1"][..],
    ] {
        let cases = [
            (
                "all_off_rank",
                vec![99u32; rows * 2],
                None,
                0x0FF0_0001,
                1.0,
            ),
            (
                "mixed_off_rank_neg_zero",
                picks_mix.clone(),
                Some(x_sz.clone()),
                0x0FF0_0002,
                0.998,
            ),
        ];
        for (tag, p, x, sd, min) in cases {
            let (got, want) =
                run_case(&ctx, spec, "trellis_k3_pmcgx", knobs, (p, w.clone()), x, sd);
            assert_parity(tag, &got, &want, min);
        }
    }
}

#[test]
fn pf_cuda_odd_tails() {
    let Some(ctx) = live_gpu() else { return };
    // Odd MX8 tails: nr = 1, 17, 33, 49.
    let (spec, rows) = (spec_dims(4, 2, 128, 128, 256), 50usize);
    let (k1p5, k3) = ("trellis_k1p5_pmul1x_f16", "trellis_k3_pmcgx");
    let picks = (0..rows)
        .flat_map(|r| [if r < 49 { 3u32 } else { 0 }, if r < 17 { 1 } else { 2 }])
        .collect();
    let wts = (0..rows * 2).map(|i| 0.25 + 0.1 * (i % 4) as f32).collect();
    let rt = (picks, wts);
    for (idx, (tag, f, k)) in [
        ("odd_mx8_k3_dual", k3, &[][..]),
        ("odd_mx8_k3_single", k3, &["dual_ob=0"][..]),
        ("odd_mx8_mix_dual", "trellis_mix_pmcgx", &[][..]),
        ("odd_k1p5_dual", k1p5, &[][..]),
        ("odd_k1p5_single", k1p5, &["dual_ob=0"][..]),
        ("odd_k1p5_ord", k1p5, &["ordered=1"][..]),
        ("odd_mix_f16_dual", "trellis_mix_pmul1x_f16", &[][..]),
    ]
    .into_iter()
    .enumerate()
    {
        let (got, want) = run_case(&ctx, spec, f, k, rt.clone(), None, 0x0DD7_0001 + idx as u64);
        assert_parity(tag, &got, &want, 0.998);
    }
}

#[test]
fn pf_scoped_knobs() {
    let g = moe_graph(spec_dims(8, 4, 256, 256, 256), None);
    let (_, base) = synth_device("trellis_k3_pmcgx", false, Compute::Bf16);
    let pfx = "picked_trellis_moe_prefill:fc1_min_blocks=3,";
    // Plan Rows=64 drives scoping (not total_rows=256).
    for (tail, hit) in [
        ("rows=64..64,chip=sm_120", true),
        ("rows=256..256,chip=sm_120", false),
        ("rows=64..64,chip=sm_121", false),
    ] {
        let mut dev = base.clone();
        dev.knobs.parse(&format!("{pfx}{tail}")).unwrap();
        let ok = has_def(&low(&g, 64, &dev), "pf_fc1_k3", "#define PF_FC1_BLK 3");
        assert_eq!(ok, hit, "{tail}");
    }
}

#[test]
fn pf_one_slot() {
    let (spec, rows) = (MoeSpec::default(), 300usize);
    let (_, base) = synth_device("trellis_k2_mul1", true, Compute::Bf16);
    let g = moe_graph(spec, None);
    let mut on_dev = base.clone().favoring("picked_trellis_prefill");
    let off = low(&g, rows as u64, &on_dev);
    on_dev.knobs.parse("picked_trellis:one_slot=1").unwrap();
    let on = low(&g, rows as u64, &on_dev);
    let has = |p: &Plan, nm: &str| p.steps.iter().any(|s| s.kernel.name() == nm);
    assert!(has(&off, "picked_trellis_prep2") && !has(&off, "picked_trellis_prep"));
    assert!(has(&on, "picked_trellis_prep") && !has(&on, "picked_trellis_prep2"));
    let mk = "picked_trellis_moe_prefill:mx8_f16";
    for (form, fc1, dn2) in [
        (
            "trellis_k4_pmul1x_f16",
            "pf_fc1_k4_pmul1xf",
            "pf_dn2_k4_pmul1xf",
        ),
        (
            "trellis_k1p5_pmul1x_f16",
            "pf_fc1_k1p5_pmul1xf",
            "pf_dn2_k1p5_pmul1xf",
        ),
    ] {
        let (_, mut d2) = synth_device(form, true, Compute::Bf16);
        assert_entries("f16_off", &low(&g, rows as u64, &d2), &["pf_fc1_k2"]);
        d2.knobs.parse(&format!("{mk}=1")).unwrap();
        assert_entries(
            "f16_on",
            &low(&g, rows as u64, &d2),
            &["pf_prep2", fc1, dn2],
        );
    }
    let ok_mx8 = |c: &GpuCtx| c.1.row.as_ref().is_some_and(|r| r.mxfp8_tile.is_some());
    let Some(ctx) = live_gpu().filter(ok_mx8) else {
        return;
    };
    let picks = (0..rows * 4)
        .map(|i| ((i * 3 + i / 4) % spec.experts) as u32)
        .collect();
    let rt = (picks, vec![0.25f32; rows * 4]);
    let rp = "picked_trellis_prefill";
    let rm = "picked_trellis_moe_prefill";
    let f_one = "trellis_k2_mul1 trellis_k4_pmcgx trellis_k3_pmul1x_f16";
    let f_f16 =
        "trellis_k1p5_pmul1x_f16 trellis_k2_pmul1x_f16 trellis_k3_pmul1x_f16 trellis_k4_pmul1x_f16";
    for (rule, knob, seed, min_c, fnames) in [
        (rp, "picked_trellis:one_slot", 0x51A7u64, 0.99f32, f_one),
        (rm, mk, 0x6F16, 0.985, f_f16),
    ] {
        for f in fnames.split_whitespace() {
            let arm = |v: u8| {
                let mut d = moe_dev(&ctx.1, Compute::Bf16, f, true);
                if rule == rp {
                    d = d.favoring(rule);
                }
                let k = format!("{knob}={v}");
                run_on(&ctx, spec, f, &[&k], rt.clone(), None, seed, d, rule)
            };
            let ((st, want), (alt, _)) = (arm(0), arm(1));
            let c = [
                cosine_f32(&st, &want),
                cosine_f32(&alt, &want),
                cosine_f32(&alt, &st),
            ];
            assert!(
                alt.iter().all(|v| v.is_finite()) && c[0].min(c[1]).min(c[2]) >= min_c,
                "{rule} {f}: {c:?}"
            );
        }
    }
}

#[test]
fn pf_fuse_and_swizzle() {
    let mk = |h, f, o| moe_graph(spec_dims(16, 8, h, f, o), None);
    let (gb10, p86, k1p5) = (
        gb10_plat(),
        plat86(&sm120("sm_86", 82, 936e9)),
        "trellis_k1p5_pmul1x_f16",
    );
    let g = mk(512, 512, 512);
    let pk = |p: &Platform, gr: &Graph, f: &str, r: u64, ks: &[&str]| {
        let mut d = moe_dev(p, Compute::Bf16, f, true);
        for k in ks {
            let s = format!("picked_trellis_moe_prefill:{k}");
            d.knobs.parse(&s).unwrap();
        }
        low(gr, r, &d)
    };
    let fc1_shape = |p: &Plan| grid(p, "picked_trellis_pf_fc1");
    // Verify fuse_prep=0/1/2 plan shape, args, and versioned entries.
    for (fp, ent, prep, argc, across) in [
        ("fuse_prep=0", "pf_fc1_k2", true, 20usize, 4usize),
        ("fuse_prep=1", "pf_fc1f1_k2", false, 25, 4),
        ("fuse_prep=2", "pf_fc1f2_k2", false, 25, 2),
    ] {
        let p = pk(&gb10, &g, k1p5, 64, &["bm=32", fp]);
        let got = entries(&p, |_| true);
        let ok = got.contains(&"pf_prep2_f16") == prep
            && got.contains(&ent)
            && fc1_shape(&p) == (argc, across);
        assert!(ok, "{fp}: {got:?}");
        assert_eq!(has_def(&p, ent, "#define PF_FUSE_PREP 1"), !prep);
        assert_eq!(has_def(&p, ent, "#define PF_FC1_DUAL 1"), across == 2);
    }
    // Fast !mx8 entries fuse. Fallback entries refuse to fuse.
    let f2 = ["bm=32", "fuse_prep=2"];
    for (f, ent) in [
        ("trellis_k2_mul1", "pf_fc1f2_k2_mul1_f16"),
        ("trellis_k2", "pf_fc1f2_k2_mcg_f16"),
    ] {
        assert_entries(f, &pk(&p86, &g, f, 64, &f2), &[ent]);
    }
    for (f, ent) in [
        ("trellis_k2_pmcgx", "pf_fc1_pmcgx_f16"),
        ("trellis_mix", "pf_fc1_gen_f16"),
    ] {
        let p = pk(&p86, &g, f, 64, &f2);
        assert_entries(f, &p, &["pf_prep2_f16", ent]);
        assert!(!has_def(&p, ent, "#define PF_FUSE_PREP"), "{f}");
    }
    // Versioned entry keys isolate unfused and fused override files.
    let dir = Scratch::new("moe-pf-abi");
    let ov = Overrides::<()>::new(dir.to_path_buf(), Backend::Cuda);
    let sc = |k| ov.scan(k, false, String::new);
    let keys = ["pf_fc1_k2", "pf_fc1f1_k2", "pf_fc1f2_k2"];
    for &k in &keys {
        for (ext, body) in [("cu", "INVALID;"), ("launch.toml", "threads = 256\n")] {
            let path = dir.join(format!("{k}.{ext}"));
            std::fs::write(&path, body).unwrap();
            assert!(matches!(sc(k), Some(Pending::Compile { .. })));
            assert!(keys.iter().all(|&o| o == k || sc(o).is_none()));
            std::fs::remove_file(&path).unwrap();
        }
    }
    // Check Kimi auto-fuse and down_swizzle auto-bump versus explicit knob.
    let p_auto = pk(&gb10, &mk(7168, 512, 7168), k1p5, 64, &[]);
    assert_entries("auto_kimi", &p_auto, &["pf_fc1f2_k2", "pf_dn2_k2"]);
    assert!(!entries(&p_auto, |_| true).contains(&"pf_prep2_f16"));
    let huge = mk(1024, 3072, 1024);
    let huge_mx8 = moe_graph(spec_dims(64, 8, 1024, 3072, 1024), None);
    let (pm, m1) = ("trellis_k4_pmul1x", "trellis_k4_mul1");
    let sw_is = |p: &Plan, e: &str, n: u8| has_def(p, e, &format!("#define PF_DOWN_SWIZZLE {n}"));
    for (gr, f, e, r, k, n) in [
        (&huge, k1p5, "pf_dn2_k2", 512, "", 7),
        (&huge, k1p5, "pf_dn2_k2", 512, "down_swizzle=1", 1),
        (&huge_mx8, pm, "pf_dn2_k4_pmul1x", 1024, "", 4),
    ] {
        let ks: Vec<&str> = k.split_whitespace().collect();
        assert!(sw_is(&pk(&gb10, gr, f, r, &ks), e, n));
    }
    let tp4 = moe_graph(spec_dims(256, 8, 6144, 512, 6144), None);
    let dn = |p: &Plan| {
        let s = p
            .steps
            .iter()
            .find(|s| s.kernel.name() == "picked_trellis_pf_down")
            .unwrap();
        (s.kernel.launches(s).len(), s.write.form.name().to_string())
    };
    assert_entries(
        "tp4_2304_ord",
        &pk(&gb10, &tp4, m1, 2304, &[]),
        &["pf_dn1_k4_mul1"],
    );
    for (rows, n) in [(4096u64, 4), (8192, 2)] {
        let p = pk(&gb10, &tp4, m1, rows, &[]);
        assert!(sw_is(&p, "pf_dn1_k4_mul1", n), "rows={rows}");
        assert!(!entries(&p, |_| true).contains(&"ptr_cast_bf16"));
        assert_eq!(dn(&p).0, 1);
    }
    let p_f32 = low(&tp4, 2048, &moe_dev(&gb10, Compute::Bf16, m1, false));
    assert!(sw_is(&p_f32, "pf_dn1_k4_mul1", 2));
    assert_eq!(dn(&p_f32), (1, "f32".into()));
    assert!(sw_is(
        &pk(&gb10, &tp4, m1, 4096, &["single_ob_max_k=0"]),
        "pf_dn2_k4_mul1",
        1
    ));
    // L2-fit wide FFN selects single-OB with swizzle 1 on sm_121.
    let wide = moe_graph(spec_dims(64, 8, 6144, 2048, 6144), None);
    let p_l2 = low(&wide, 512, &moe_dev(&gb10, Compute::Bf16, m1, false));
    assert!(sw_is(&p_l2, "pf_dn1_k4_mul1", 1));
    assert_eq!(dn(&p_l2), (1, "f32".into()));
    let p_l2_off = pk(&gb10, &wide, m1, 512, &["ordered=0", "single_ob_max_mb=0"]);
    assert!(sw_is(&p_l2_off, "pf_dn2_k4_mul1", 1));
    let p_spill = low(&wide, 2048, &moe_dev(&gb10, Compute::Bf16, m1, false));
    assert!(sw_is(&p_spill, "pf_dn2_k4_mul1", 4));
    // Both MX8 and non-MX8 lower at 2 rows/expert on sm_121.
    let g128 = moe_graph(spec_dims(128, 8, 512, 512, 512), None);
    let hp = |f, r, ks| has_rule(&pk(&gb10, &g128, f, r, ks), "picked_trellis_moe_prefill");
    for f in [k1p5, pm] {
        assert!(hp(f, 32, &[]) && !hp(f, 24, &[]) && !hp(f, 32, &["min_rows_per_expert=8"]));
    }
    // Low-M decode handoff and low-rpe bm/fuse selection.
    assert!(has_rule(
        &pk(&gb10, &tp4, m1, 24, &[]),
        "picked_trellis_decode"
    ));
    for (tag, rows, ent, def) in [
        ("tp4_64_b16f1", 64, "pf_fc1f1_k4_mul1", "#define PF_BM 16"),
        ("tp4_192_b32f2", 192, "pf_fc1f2_k4_mul1", "#define PF_BM 32"),
        ("tp4_256_b32f2", 256, "pf_fc1f2_k4_mul1", "#define PF_BM 32"),
    ] {
        let p = pk(&gb10, &tp4, m1, rows, &[]);
        assert_entries(tag, &p, &[ent]);
        assert!(has_def(&p, ent, def));
    }
}

#[test]
fn pf_cuda_fcast_sync() {
    let Some(ctx) = live_gpu() else { return };
    // High-CTA fused_cast stress across both single-OB and dual-OB launches.
    let (mut spec, rows) = (spec_dims(128, 8, 256, 256, 512), 96usize);
    spec.signs_in = false;
    spec.signs_out = false;
    let g = moe_graph(spec, None);
    let fname = "trellis_k4_pmul1x";
    let f = named(fname).unwrap();
    let mut rng = Noise(0xFCA5_7001);
    let picks: Vec<u32> = (0..rows * spec.top_k)
        .map(|i| ((i * 17 + i / spec.top_k * 5) % spec.experts) as u32)
        .collect();
    let wts = vec![0.125f32; rows * spec.top_k];
    let x_t = fill_f32(vec![rows, spec.hidden], 0.5, &mut rng);
    let p_t = Tensor::u32(vec![rows, spec.top_k], picks);
    let w_t = Tensor::f32(vec![rows, spec.top_k], wts);
    let dims = [(256, 256), (256, 256), (256, 512)];
    let mut weights = Vec::new();
    let mut ref_w = Vec::new();
    for (in_d, out_d) in dims {
        let packed = pack_cycled([spec.experts, in_d, out_d], fname, 1, &mut rng);
        let su = fill_f32(vec![spec.experts, in_d], 1.0, &mut rng);
        let sv = fill_f32(vec![spec.experts, out_d], 0.25, &mut rng);
        let raw = Tensor::f32(vec![spec.experts, out_d, in_d], f.unpack_all(&packed));
        ref_w.extend([raw, su.clone(), sv.clone()]);
        weights.push((packed, su, sv));
    }
    let take = |mut v: Vec<Tensor>| v.remove(0).floats().unwrap().to_vec();
    let want = take(run(&g, &ref_w, 0, &[x_t.clone(), p_t.clone(), w_t.clone()]).unwrap());
    for bf16_io in [true, false] {
        for dual in [0u8, 1] {
            let mut dev = moe_dev(&ctx.1, Compute::Bf16, fname, bf16_io);
            let ks = format!("ordered=0 fused_cast=1 bm=16 down_swizzle=2 dual_ob={dual}");
            for k in ks.split_whitespace() {
                dev.knobs
                    .parse(&format!("picked_trellis_moe_prefill:{k}"))
                    .unwrap();
            }
            let plan = low(&g, rows as u64, &dev);
            assert!(has_rule(&plan, "picked_trellis_moe_prefill"));
            let mut runner = open(plan, &ctx.0).unwrap();
            for (idx, (packed, su, sv)) in weights.iter().enumerate() {
                let base = (idx * 3) as u32;
                runner
                    .load_weight(base, &Weight::Packed(f, packed.clone()))
                    .unwrap();
                runner.load(base + 1, su.view()).unwrap();
                runner.load(base + 2, sv.view()).unwrap();
            }
            for iter in 0..40 {
                let got = take(runner.run(&[x_t.view(), p_t.view(), w_t.view()]).unwrap());
                let tag = format!("fcast_b{}_d{dual}_it{iter}", u8::from(bf16_io));
                assert_parity(&tag, &got, &want, 0.99);
            }
        }
    }
}
