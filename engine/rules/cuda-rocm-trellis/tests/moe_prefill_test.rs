//! Selection, knob, and CUDA parity tests for fused prefill MoE.

mod common;

use common::{
    MoeSpec, entries, fill_f32, gpu_platform, layer_scope, live_cuda, moe_graph, moe_pins,
    pack_cycled, sm120,
};
use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::Order;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::named;
use tessera_lower::{Compute, Device, Platform, Settings, Source, Weight, lower};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

type GpuCtx = (Settings, Platform);

fn synth_device(fname: &str, bf16: bool, compute: Compute) -> (Platform, Device) {
    let plat = sm120("NVIDIA RTX 5090", 170, 1792e9);
    let dev = pf_device(&plat, fname, bf16, compute);
    (plat, dev)
}

fn pf_device(plat: &Platform, fname: &str, bf16: bool, compute: Compute) -> Device {
    let (up, gate) = fname.split_once('+').unwrap_or((fname, fname));
    let mut pins = moe_pins(up, bf16);
    if gate != up {
        pins = pins.pin("w.gate", named(gate).unwrap());
    }
    Device::default()
        .on(plat.clone())
        .with_compute(compute)
        .pinned(pins)
}

fn live_gpu() -> Option<GpuCtx> {
    let ctx = live_cuda()?;
    ctx.1.row.as_ref()?.fp16_tile?;
    Some(ctx)
}

fn has_def(plan: &tessera_lower::Plan, want_entry: &str, needle: &str) -> bool {
    plan.steps.iter().any(|s| match s.kernel.source() {
        Source::Fixed { entry, text, .. } if entry == want_entry => {
            text.0.iter().any(|t| t.contains(needle))
        }
        _ => false,
    })
}

fn assert_entries(tag: &str, plan: &tessera_lower::Plan, wants: &[&str]) {
    let got = entries(plan, |_| true);
    for &want in wants {
        assert!(got.contains(&want), "{tag}: missing {want} in {got:?}");
    }
}

struct PfCase<'a> {
    spec: MoeSpec,
    fname: &'a str,
    rows: usize,
    knobs: &'a [&'a str],
    picks: Vec<u32>,
    wts: Vec<f32>,
    x_in: Option<Tensor>,
    seed: u64,
}

fn pf_case<'a>(
    spec: MoeSpec,
    fname: &'a str,
    knobs: &'a [&'a str],
    picks: Vec<u32>,
    wts: Vec<f32>,
    x_in: Option<Tensor>,
    seed: u64,
) -> PfCase<'a> {
    PfCase {
        rows: picks.len() / spec.top_k,
        spec,
        fname,
        knobs,
        picks,
        wts,
        x_in,
        seed,
    }
}

fn perm_rows<T: Copy>(src: &[T], perm: &[usize], width: usize) -> Vec<T> {
    perm.iter()
        .flat_map(|&r| src[r * width..(r + 1) * width].iter().copied())
        .collect()
}

fn run_case(ctx: &GpuCtx, c: PfCase<'_>) -> (Vec<f32>, Vec<f32>) {
    let dev = pf_device(&ctx.1, c.fname, c.spec.bf16_io, Compute::Bf16);
    run_on(ctx, c, dev, "picked_trellis_moe_prefill")
}

fn run_on(ctx: &GpuCtx, c: PfCase<'_>, mut dev: Device, rule: &str) -> (Vec<f32>, Vec<f32>) {
    let (spec, fname, rows) = (c.spec, c.fname, c.rows);
    let mut rng = Noise(c.seed);
    let g = moe_graph(spec, None);
    let (up_n, gate_n) = fname.split_once('+').unwrap_or((fname, fname));
    let fnames = [up_n, gate_n, up_n];
    let block_su = c.knobs.iter().any(|k| k.contains("one_slot="));
    for ks in c.knobs {
        let full = if ks.contains(':') {
            (*ks).to_string()
        } else {
            format!("picked_trellis_moe_prefill:{ks}")
        };
        dev.knobs.parse(&full).unwrap();
    }
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
    assert!(
        plan.steps.iter().any(|s| s.rule == rule),
        "{fname}: {:?}",
        plan.steps.iter().map(|s| s.rule).collect::<Vec<_>>()
    );
    if c.knobs.iter().any(|k| k.ends_with("one_slot=1")) {
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let single = |n: &&str| n.starts_with("picked_trellis_prep") && !n.contains("prep2");
        assert!(names.iter().any(single), "{fname}: {names:?}");
    }
    if rule == "picked_trellis_moe_prefill" && spec.signs_in && !spec.bf16_w {
        assert!(!plan.steps.iter().any(|s| s.rule == "map"));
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
        ref_w.extend([
            Tensor::f32(vec![spec.experts, out_d, in_d], f.unpack_all(&packed)),
            su,
            sv,
        ]);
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

    let x_t = c
        .x_in
        .unwrap_or_else(|| fill_f32(vec![rows, spec.hidden], 0.5, &mut rng));
    let p_t = Tensor::u32(vec![rows, spec.top_k], c.picks);
    let w_t = Tensor::f32(vec![rows, spec.top_k], c.wts);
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
    let cos = cosine_f32(got, want);
    let diff = max_abs_diff(got, want);
    assert!(
        cos >= min_cos && diff < 0.08 * peak + 1e-3,
        "{tag}: cos={cos:.6} diff={diff:.6} peak={peak:.6}"
    );
}

#[test]
fn pf_select_rules() {
    let (plat, dev) = synth_device("trellis_k3_pmcgx", true, Compute::Bf16);
    let spec = MoeSpec::default();
    let g = moe_graph(spec, None);
    let plan_for =
        |p: &Platform, g: &tessera_graph::Graph, fname: &str, rows: u64, bf16: bool, c: Compute| {
            lower(g, 0, &[(Rows, rows)], &pf_device(p, fname, bf16, c)).unwrap()
        };
    let plan = lower(&g, 0, &[(Rows, 128)], &dev).unwrap();
    assert_entries(
        "k3_default",
        &plan,
        &["pf_prep2", "pf_fc1_k3", "pf_dn2_k3", "ptr_cast_bf16"],
    );
    let g_now = moe_graph(
        MoeSpec {
            bf16_w: false,
            ..spec
        },
        None,
    );
    assert!(
        !lower(&g_now, 0, &[(Rows, 128)], &dev)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.rule == "map")
    );
    assert!(
        plan.steps
            .iter()
            .any(|s| s.kernel.name() == "picked_trellis_pf_down" && s.kernel.order() == Order::Any)
    );
    let p_ex = plan_for(&plat, &g, "trellis_k3_pmcgx", 128, true, Compute::Exact);
    assert!(
        !p_ex
            .steps
            .iter()
            .any(|s| s.rule.starts_with("picked_trellis_"))
    );
    let g_f32 = moe_graph(
        MoeSpec {
            bf16_io: false,
            softcap: Some(25.0),
            ..spec
        },
        None,
    );
    let mut d_f32 = pf_device(&plat, "trellis_mix_pmcgx", false, Compute::Exact);
    let p_f16 = lower(&g_f32, 0, &[(Rows, 128)], &d_f32).unwrap();
    assert_entries("exact_f16", &p_f16, &["ptr_prep2_f16", "ptr_pre8_pmcgx_k2"]);
    let p_pmul1x = plan_for(
        &plat,
        &g_f32,
        "trellis_k3_pmul1x",
        128,
        false,
        Compute::Exact,
    );
    assert_entries(
        "exact_pmul1x",
        &p_pmul1x,
        &["ptr_prep2_f16", "ptr_pre8_pmul1x_k2"],
    );
    assert!(!p_f16.steps.iter().any(|s| s.kernel.order() == Order::Any));
    d_f32
        .knobs
        .parse("picked_trellis:group_min_rows=512")
        .unwrap();
    assert!(
        !entries(&lower(&g_f32, 0, &[(Rows, 100)], &d_f32).unwrap(), |_| true)
            .contains(&"ptr_prep2_f16")
    );

    for proj in ["up", "gate", "down"] {
        for bf16_io in [true, false] {
            let gs = moe_graph(MoeSpec { bf16_io, ..spec }, Some(proj));
            let mut rec = pf_device(&plat, "trellis_k3_pmcgx", bf16_io, Compute::Bf16).recipe();
            rec.scoped.push(layer_scope(Compute::Exact));
            let ps = lower(
                &gs,
                0,
                &[(Rows, 128)],
                &Device::default().on(plat.clone()).with(&rec),
            )
            .unwrap();
            let fused = entries(&ps, |_| true)
                .iter()
                .any(|e| e.starts_with("ptr_prep2") || e.starts_with("pf_prep2"));
            assert!(!fused, "{proj} Exact, bf16 io {bf16_io}");
        }
    }

    let g_ax0 = moe_graph(
        MoeSpec {
            mix_axis: Some(0),
            ..spec
        },
        None,
    );
    for (gr, rows) in [(&g_ax0, 128u64), (&g, 1)] {
        assert!(
            !lower(gr, 0, &[(Rows, rows)], &dev)
                .unwrap()
                .steps
                .iter()
                .any(|s| s.rule == "picked_trellis_moe_prefill")
        );
    }

    let plan_bf16 =
        |p: &Platform, fname: &str, rows: u64| plan_for(p, &g, fname, rows, true, Compute::Bf16);
    for (fname, fc1, dn) in [
        ("trellis_k4_pmcgx", "pf_fc1_k4", "pf_dn2_k4"),
        ("trellis_mix_pmcgx", "pf_fc1_pmcgx", "pf_dn2_pmcgx"),
        ("trellis_k3_mul1", "pf_fc1_k3_mul1", "pf_dn2_k3_mul1"),
    ] {
        assert_entries(fname, &plan_bf16(&plat, fname, 128), &["pf_prep2", fc1, dn]);
    }
    for (fname, book, bits) in [
        ("trellis_k1p5_pmul1x_f16", 3, Some(3)),
        ("trellis_k4p5_pmul1x_f16", 3, Some(9)),
        ("trellis_mix_pmul1x_f16", 3, None),
        ("trellis_k2p5_pmcgx", 2, Some(5)),
        ("trellis_k3_pmul1x_f16", 3, Some(6)),
        ("trellis_k2p5_pmul1x", 4, Some(5)),
    ] {
        let p = plan_bf16(&plat, fname, 128);
        let pair = if bits == Some(9) {
            ["pf_fc1_k4p5", "pf_dn2_k4p5"]
        } else {
            ["pf_fc1_k2", "pf_dn2_k2"]
        };
        assert_entries(fname, &p, &["pf_prep2_f16", pair[0], pair[1]]);
        for entry in pair {
            assert!(has_def(&p, entry, &format!("#define PF_K2_BOOK {book}")));
            let want = bits.map(|b| format!("#define PF_K2_BITS {b}"));
            assert_eq!(
                has_def(&p, entry, want.as_deref().unwrap_or("#define PF_K2_BITS")),
                bits.is_some()
            );
        }
    }
    for other in ["trellis_k2p5_pmcgx", "trellis_k2p5_pmul1x_f16"] {
        let tag = format!("trellis_k4p5_pmul1x_f16+{other}");
        let p = plan_bf16(&plat, &tag, 128);
        let fused = "picked_trellis_moe_prefill";
        assert!(!p.steps.iter().any(|s| s.rule == fused));
    }
    // Whole pmul1x widths stay on MXFP8 tiles.
    for k in [2, 3, 4] {
        let fname = format!("trellis_k{k}_pmul1x");
        let p = plan_bf16(&plat, &fname, 2048);
        let [fc1, dn] = ["fc1", "dn2"].map(|s| format!("pf_{s}_k{k}_pmul1x"));
        assert_entries(&fname, &p, &["pf_prep2", &fc1, &dn]);
        let got = entries(&p, |_| true);
        assert!(
            !got.iter().any(|e| e.ends_with("_f16") || *e == "pf_fc1_k2"),
            "{got:?}"
        );
    }
    let mut plat86 = plat.clone();
    plat86.arch = "sm_86".into();
    if let Some(row) = plat86.row.as_mut() {
        row.mxfp8_tile = None;
    }
    for (fname, tag) in [
        ("trellis_k2_mul1", "k2_mul1"),
        ("trellis_k3_mul1", "k3_mul1"),
        ("trellis_k4_mul1", "k4_mul1"),
        ("trellis_k3_pmcgx", "k3"),
        ("trellis_k4_pmul1x", "k4_pmul1x"),
    ] {
        let [fc1, dn] = ["fc1", "dn2"].map(|s| format!("pf_{s}_{tag}_f16"));
        let p86 = plan_bf16(&plat86, fname, 128);
        assert_entries(fname, &p86, &["pf_prep2_f16", &fc1, &dn, "ptr_cast_bf16"]);
        assert_ne!(
            entries(&p86, |_| true),
            entries(&plan_bf16(&plat, fname, 128), |_| true)
        );
    }
    // Measured on GB10: down + mean beats down with atomic Mix.
    let gb10 = gpu_platform(
        ["cuda", "sm_121", "NVIDIA GB10"],
        48,
        273e9,
        [48 * 1024, 99 * 1024],
        true,
    );
    let glm = moe_graph(
        MoeSpec {
            experts: 256,
            top_k: 8,
            hidden: 6144,
            ffn: 2048,
            out_dim: 6144,
            ..MoeSpec::default()
        },
        None,
    );
    for fname in ["trellis_k4_mul1", "trellis_k2_mul1"] {
        let plan = plan_for(&gb10, &glm, fname, 8192, true, Compute::Bf16);
        let got = entries(&plan, |_| true);
        assert!(plan.steps.iter().any(|s| s.rule == "mean"), "{got:?}");
        assert!(!got.iter().any(|e| e.ends_with("_mwb")), "{got:?}");
    }
}

#[test]
fn pf_knobs_route() {
    let g = moe_graph(MoeSpec::default(), None);
    let mut dev = synth_device("trellis_k3_pmcgx", true, Compute::Bf16).1;
    let mut d_ord = dev.clone();
    for (d, ks) in [
        (
            &mut dev,
            "dual_ob=0 prep_min_blocks=4 fc1_min_blocks=1 down_min_blocks=1 bm=32 down_swizzle=2",
        ),
        (&mut d_ord, "ordered=1 down_swizzle=2"),
    ] {
        for k in ks.split_whitespace() {
            d.knobs
                .parse(&format!("picked_trellis_moe_prefill:{k}"))
                .unwrap();
        }
    }
    let chk = |p: &tessera_lower::Plan, spec: &str| {
        for kv in spec.split(';') {
            let (e, d) = kv.split_once(':').unwrap();
            assert!(has_def(p, e, &format!("#define {d}")), "{e} {d}");
        }
    };
    let plan = lower(&g, 0, &[(Rows, 128)], &dev).unwrap();
    assert_entries("knobs_dn1", &plan, &["pf_dn1_k3"]);
    chk(
        &plan,
        "pf_prep2:PF_PREP_BLK 4;pf_prep2:PF_BM 32;pf_fc1_k3:PF_FC1_BLK 1;pf_dn1_k3:PF_DOWN_BLK 1;pf_dn1_k3:PF_DOWN_SWIZZLE 2",
    );
    let p_ord = lower(&g, 0, &[(Rows, 128)], &d_ord).unwrap();
    assert_entries("ordered_default", &p_ord, &["pf_dn1_k3"]);
    assert!(!has_def(&p_ord, "pf_dn1_k3", "#define PF_DOWN_SWIZZLE 2"));
    assert!(p_ord.steps.iter().any(
        |s| s.kernel.order() == Order::PerConfig && s.kernel.name() == "picked_trellis_pf_down"
    ));
    let mut sp = MoeSpec::default();
    (sp.experts, sp.top_k) = (32, 4);
    let (_, d_sp) = synth_device("trellis_k1p5_pmul1x_f16", true, Compute::Bf16);
    let p_sp = lower(&moe_graph(sp, None), 0, &[(Rows, 256)], &d_sp).unwrap();
    chk(
        &p_sp,
        "pf_fc1_k2:PF_BM 32;pf_fc1_k2:PF_FC1_BLK 3;pf_dn2_k2:PF_DOWN_BLK 3",
    );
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
    let Some(ctx) = live_gpu() else {
        return;
    };
    let rows = 73usize;
    let spec = MoeSpec {
        experts: 6,
        top_k: 3,
        out_dim: 384,
        ..MoeSpec::default()
    };
    let (picks, wts) = skewed(rows);
    let run = |spec, fname, knobs, seed| {
        let c = pf_case(spec, fname, knobs, picks.clone(), wts.clone(), None, seed);
        run_case(&ctx, c)
    };
    for (idx, fname) in [
        "trellis_k3_pmcgx",
        "trellis_k4_pmcgx",
        "trellis_mix_pmcgx",
        "trellis_k3_mul1",
        "trellis_k1p5_pmul1x_f16",
        "trellis_mix_pmul1x_f16",
        "trellis_k1p5_pmul1x_f16+trellis_k2p5_pmul1x_f16",
        "trellis_k1p5_pmul1x_f16+trellis_k2p5_pmcgx",
        "trellis_k4p5_pmul1x_f16",
        "trellis_k2p5_pmcgx",
        "trellis_k3_pmul1x_f16",
        "trellis_k3_pmul1x",
        "trellis_k4_pmul1x",
        "trellis_mix_pmul1x",
        "trellis_k2p5_pmul1x",
    ]
    .into_iter()
    .enumerate()
    {
        let (got, want) = run(spec, fname, &[], 0xA11C_0001 + idx as u64);
        assert_parity(fname, &got, &want, 0.998);
    }

    // Ordered sums match across runs and row permutations.
    let x_ord = fill_f32(vec![rows, spec.hidden], 0.5, &mut Noise(0x0DE7_1234));
    let perm: Vec<usize> = (0..rows).map(|r| (r * 37 + 11) % rows).collect();
    let x_rows = perm_rows(x_ord.floats().unwrap(), &perm, spec.hidden);
    let xp = Tensor::f32(vec![rows, spec.hidden], x_rows);
    let pp = perm_rows(&picks, &perm, spec.top_k);
    let wp = perm_rows(&wts, &perm, spec.top_k);
    for dual in ["dual_ob=1", "dual_ob=0"] {
        let k = ["ordered=1", dual];
        let ord = |p, w, x| {
            let c = pf_case(spec, "trellis_k3_pmcgx", &k, p, w, Some(x), 0x0DE7_0001);
            run_case(&ctx, c)
        };
        let (a, want) = ord(picks.clone(), wts.clone(), x_ord.clone());
        let (b, _) = ord(picks.clone(), wts.clone(), x_ord.clone());
        let (po, _) = ord(pp.clone(), wp.clone(), xp.clone());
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
    let dev_k4 = pf_device(&ctx.1, "trellis_k4_pmcgx", true, Compute::Bf16);
    assert!(
        lower(&moe_graph(clamp, None), 0, &[(Rows, 128)], &dev_k4)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.rule == "picked_trellis_moe_prefill")
    );
    let (got_cl, want_cl) = run(clamp, "trellis_k4_pmcgx", &[], 0xC1A0_0003);
    assert_parity("clamp_k4_dual", &got_cl, &want_cl, 0.998);
    let (mut sw, k1p5) = (spec, "trellis_k1p5_pmul1x_f16");
    sw.out_dim = 640;
    for (t, f, k, sd) in [
        ("bm16", k1p5, &["bm=16"][..], 1),
        ("bm32_sw2", k1p5, &["bm=32", "down_swizzle=2"][..], 2),
        ("bm16_ord", k1p5, &["bm=16", "ordered=1"][..], 3),
        ("mx8_bm32", "trellis_k3_pmcgx", &["bm=32"][..], 4),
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
    let rows = 73usize;
    let (picks, wts) = skewed(rows);
    for (fname, softcap) in [
        ("trellis_mix_pmcgx", Some(25.0)),
        ("trellis_k3_mul1", None),
        ("trellis_k3_pmul1x", None),
    ] {
        let spec = MoeSpec {
            experts: 6,
            top_k: 3,
            out_dim: 384,
            softcap,
            bf16_io: false,
            bf16_w: false,
            ..MoeSpec::default()
        };
        let lowered = |dev: Device, rule: &str| {
            let c = pf_case(
                spec,
                fname,
                &[],
                picks.clone(),
                wts.clone(),
                None,
                0xE7AC_0001,
            );
            run_on(&ctx, c, dev, rule)
        };
        let dev = pf_device(&ctx.1, fname, false, Compute::Exact);
        let chain_dev = dev.clone().without("picked_trellis_prep2_f16");
        let chain = lower(
            &moe_graph(spec, None),
            0,
            &[(Rows, rows as u64)],
            &chain_dev,
        )
        .unwrap();
        let grouped = entries(&chain, |r| r == "picked_trellis");
        assert_eq!(
            grouped.iter().filter(|e| e.starts_with("ptr_pf")).count(),
            3,
            "{grouped:?}"
        );
        let (fused, want) = lowered(dev, "picked_trellis_prefill");
        let (chain, _) = lowered(chain_dev, "picked_trellis");
        assert_parity(fname, &fused, &want, 0.998);
        let diff = fused
            .iter()
            .zip(&chain)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(diff, 0, "{fname}: {diff} of {} values differ", chain.len());
    }
}

#[test]
fn pf_cuda_edges() {
    let Some(ctx) = live_gpu() else {
        return;
    };
    let spec = MoeSpec {
        experts: 4,
        top_k: 2,
        hidden: 128,
        ffn: 128,
        out_dim: 384,
        signs_in: false,
        signs_out: false,
        bf16_w: false,
        ..MoeSpec::default()
    };
    let rows = 68usize;
    let picks_mix: Vec<u32> = (0..rows)
        .flat_map(|r| [if r % 3 == 0 { 99 } else { 0 }, 99])
        .collect();
    let x_sz = Tensor::f32(
        vec![rows, spec.hidden],
        (0..rows * spec.hidden)
            .map(|i| {
                if i % 7 == 0 {
                    -0.0
                } else {
                    0.25 * ((i % 5) as f32 - 2.0)
                }
            })
            .collect(),
    );
    for knobs in [&[][..], &["ordered=1"][..]] {
        let w = vec![0.5f32; rows * 2];
        for (tag, p, x, seed, min) in [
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
        ] {
            let (got, want) = run_case(
                &ctx,
                pf_case(spec, "trellis_k3_pmcgx", knobs, p, w.clone(), x, seed),
            );
            assert_parity(tag, &got, &want, min);
        }
    }
}

#[test]
fn pf_cuda_odd_tails() {
    let Some(ctx) = live_gpu() else {
        return;
    };
    // Odd MX8 tails: nr = 1, 17, 33, 49.
    let odd_spec = MoeSpec {
        experts: 4,
        top_k: 2,
        hidden: 128,
        ffn: 128,
        ..MoeSpec::default()
    };
    let odd_rows = 50usize;
    let odd_picks: Vec<u32> = (0..odd_rows)
        .flat_map(|r| {
            [
                if r < 49 { 3u32 } else { 0u32 },
                if r < 17 { 1u32 } else { 2u32 },
            ]
        })
        .collect();
    let odd_wts: Vec<f32> = (0..odd_rows * 2)
        .map(|i| 0.25 + 0.1 * (i % 4) as f32)
        .collect();
    for (idx, (tag, fname, knobs)) in [
        ("odd_mx8_k3_dual", "trellis_k3_pmcgx", &[][..]),
        ("odd_mx8_k3_single", "trellis_k3_pmcgx", &["dual_ob=0"][..]),
        ("odd_mx8_mix_dual", "trellis_mix_pmcgx", &[][..]),
        ("odd_k1p5_dual", "trellis_k1p5_pmul1x_f16", &[][..]),
        (
            "odd_k1p5_single",
            "trellis_k1p5_pmul1x_f16",
            &["dual_ob=0"][..],
        ),
        (
            "odd_k1p5_ord",
            "trellis_k1p5_pmul1x_f16",
            &["ordered=1"][..],
        ),
        ("odd_mix_f16_dual", "trellis_mix_pmul1x_f16", &[][..]),
    ]
    .into_iter()
    .enumerate()
    {
        let c = pf_case(
            odd_spec,
            fname,
            knobs,
            odd_picks.clone(),
            odd_wts.clone(),
            None,
            0x0DD7_0001 + idx as u64,
        );
        let (got, want) = run_case(&ctx, c);
        assert_parity(tag, &got, &want, 0.998);
    }
}

#[test]
fn pf_scoped_knobs() {
    let spec = MoeSpec {
        experts: 8,
        top_k: 4,
        hidden: 256,
        ffn: 256,
        ..MoeSpec::default()
    };
    let g = moe_graph(spec, None);
    let (_, base) = synth_device("trellis_k3_pmcgx", false, Compute::Bf16);
    // Plan Rows=64 drives scoping (not total_rows=256).
    for (knob, hit) in [
        (
            "picked_trellis_moe_prefill:fc1_min_blocks=3,rows=64..64,chip=sm_120",
            true,
        ),
        (
            "picked_trellis_moe_prefill:fc1_min_blocks=3,rows=256..256,chip=sm_120",
            false,
        ),
        (
            "picked_trellis_moe_prefill:fc1_min_blocks=3,rows=64..64,chip=sm_121",
            false,
        ),
    ] {
        let mut dev = base.clone();
        dev.knobs.parse(knob).unwrap();
        let plan = lower(&g, 0, &[(Rows, 64)], &dev).unwrap();
        assert_eq!(
            has_def(&plan, "pf_fc1_k3", "#define PF_FC1_BLK 3"),
            hit,
            "{knob}"
        );
    }
}

#[test]
fn pf_one_slot() {
    let spec = MoeSpec::default();
    let (e, rows) = (spec.experts, 300usize);
    let (_, base) = synth_device("trellis_k2_mul1", true, Compute::Bf16);
    let g = moe_graph(spec, None);
    let mut on_dev = base.clone().favoring("picked_trellis_prefill");
    let off = lower(&g, 0, &[(Rows, rows as u64)], &on_dev).unwrap();
    on_dev.knobs.parse("picked_trellis:one_slot=1").unwrap();
    let on = lower(&g, 0, &[(Rows, rows as u64)], &on_dev).unwrap();
    let has = |p: &tessera_lower::Plan, nm: &str| p.steps.iter().any(|s| s.kernel.name() == nm);
    assert!(has(&off, "picked_trellis_prep2") && !has(&off, "picked_trellis_prep"));
    assert!(has(&on, "picked_trellis_prep") && !has(&on, "picked_trellis_prep2"));
    let Some(ctx) = live_gpu().filter(|c| c.1.row.as_ref().is_some_and(|r| r.mxfp8_tile.is_some()))
    else {
        return;
    };
    let picks: Vec<u32> = (0..rows * 4)
        .map(|i| ((i * 3 + i / 4) % e) as u32)
        .collect();
    let wts = vec![0.25f32; rows * 4];
    for fname in [
        "trellis_k2_mul1",
        "trellis_k4_pmcgx",
        "trellis_k3_pmul1x_f16",
    ] {
        let run_arm = |knobs: &[&str]| {
            let dev =
                pf_device(&ctx.1, fname, true, Compute::Bf16).favoring("picked_trellis_prefill");
            let c = pf_case(spec, fname, knobs, picks.clone(), wts.clone(), None, 0x51A7);
            run_on(&ctx, c, dev, "picked_trellis_prefill")
        };
        let (stock, want) = run_arm(&["picked_trellis:one_slot=0"]);
        let (one, _) = run_arm(&["picked_trellis:one_slot=1"]);
        let (c_stock, c_one) = (cosine_f32(&stock, &want), cosine_f32(&one, &want));
        assert!(one.iter().all(|v| v.is_finite()), "{fname}: non-finite");
        assert!(
            c_stock >= 0.99 && c_one >= c_stock - 2e-4,
            "{fname}: one {c_one} stock {c_stock}"
        );
    }
}
