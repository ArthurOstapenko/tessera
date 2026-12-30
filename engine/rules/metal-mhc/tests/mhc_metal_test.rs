//! Lowering and GPU parity tests for fused 4-stream mHC rules.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_kernels as _;
use tessera_metal_mhc as _;

use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{Act, DType, Dim, DimName, EntryKind, Graph, Role, TensorType};
use tessera_interp::{Tensor as InterpTensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Knobs, Limits, Pins, Platform, Settings, Shape, Source, lower};
use tessera_rule_cases::testing::metal::metal;
use tessera_rule_cases::testing::{logits, rounded};
use tessera_run::open;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Linear, Model, Norm, Tensor, Vector, Weights};

const HC: DimName = DimName::named("Hc");
const PROJ: DimName = DimName::named("Proj");
const SCALES: DimName = DimName::named("Scales");

#[derive(Weights)]
struct ChainMhcW {
    #[shape(HC * Hidden, PROJ)]
    w0: Linear,
    #[shape(SCALES)]
    g0: Vector,
    #[shape(PROJ)]
    b0: Vector,
    #[shape(HC * Hidden, PROJ)]
    w1: Linear,
    #[shape(SCALES)]
    g1: Vector,
    #[shape(PROJ)]
    b1: Vector,
    #[shape(Hidden)]
    n1: Norm,
    #[shape(Hidden)]
    nf: Norm,
}

#[derive(Weights)]
struct PreNormW {
    #[shape(Hidden)]
    norm: Norm,
}

fn plan_entries(plan: &tessera_lower::Plan) -> Vec<&'static str> {
    plan.steps
        .iter()
        .filter_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } => Some(entry),
            Source::Made(_) => None,
        })
        .collect()
}

fn proj_bias(hyper: &Tensor, w: &Linear, g: &Vector, b: &Vector) -> Tensor {
    let proj = hyper
        .reshape(vec![Rows.into(), HC * Hidden])
        .rms(1e-6)
        .matmul(w);
    let sc = g.stored().scale(1.0);
    let scales = sc
        .slice(0, 0u64, 1u64)
        .expand(0, 4u64)
        .concat(&sc.slice(0, 1u64, 1u64).expand(0, 4u64))
        .concat(&sc.slice(0, 2u64, 1u64).expand(0, 16u64));
    proj.mul(&scales).add_vector(b)
}

fn sinkhorn_row(x: &Tensor, eps: f32) -> Tensor {
    let last = x.ty().rank() as u32 - 1;
    let pad = x.slice(last, 0u64, 1u64).scale(0.0).shift(eps);
    x.concat(&pad).unit_sum().slice(last, 0u64, HC)
}

fn split_mixes(biased: &Tensor, iters: usize) -> [Tensor; 3] {
    let pre = biased.slice(1, 0u64, HC).act(Act::Sigmoid).shift(1e-6);
    let post = biased.slice(1, HC, HC).act(Act::Sigmoid).scale(2.0);
    let swap = [0u32, 2, 1];
    let mut comb = biased
        .slice(1, HC * 2, HC * HC)
        .reshape(vec![Rows.into(), HC.into(), HC.into()])
        .softmax()
        .shift(1e-6);
    comb = sinkhorn_row(&comb.permute(&swap), 1e-6);
    for _ in 1..iters {
        comb = sinkhorn_row(&comb.permute(&swap), 1e-6);
        comb = sinkhorn_row(&comb.permute(&swap), 1e-6);
    }
    [pre, post, comb]
}

fn apply_post(state: &Tensor, y: &Tensor, post: &Tensor, comb: &Tensor) -> Tensor {
    let mixed = comb.matmul_rows(&state.permute(&[0u32, 2, 1]));
    let scaled_y = y
        .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
        .expand(1, HC)
        .mul(
            &post
                .reshape(vec![Rows.into(), HC.into(), 1u64.into()])
                .expand(2, Hidden),
        );
    mixed.add(&scaled_y)
}

fn chain_mhc_graph(dim: u64, iters: usize) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(HC, 4),
        Dim::fixed(Hidden, dim),
        Dim::fixed(PROJ, 24),
        Dim::fixed(SCALES, 3),
    ]);
    let w: ChainMhcW = tessera_trace::declare(&m);
    let [state0, y0, y1] = m.entry(
        EntryKind::Forward,
        [
            logits(TensorType::new([Rows, HC, Hidden], DType::F32)),
            logits(TensorType::new([Rows, Hidden], DType::F32)),
            logits(TensorType::new([Rows, Hidden], DType::F32)),
        ],
    );
    let biased0 = proj_bias(&state0, &w.w0, &w.g0, &w.b0);
    let [pre0, post0, comb0] = split_mixes(&biased0, iters);
    let mid = apply_post(&state0, &y0, &post0, &comb0);
    let biased1 = proj_bias(&mid, &w.w1, &w.g1, &w.b1);
    let x1 = mid.mix(1, &pre0).rms_norm(&w.n1, 1e-6);
    let [pre1, post1, comb1] = split_mixes(&biased1, iters);
    let state2 = apply_post(&mid, &x1.act(Act::Silu).add(&y1), &post1, &comb1);
    let hidden = state2.mix(1, &pre1).rms_norm(&w.nf, 1e-6);
    m.finish([(Role::Logits, &hidden)])
}

fn pre_norm_graph(dim: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(HC, 4),
        Dim::fixed(Hidden, dim),
        Dim::fixed(PROJ, 24),
    ]);
    let w: PreNormW = tessera_trace::declare(&m);
    let [hyper, biased] = m.entry(
        EntryKind::Forward,
        [
            logits(TensorType::new([Rows, HC, Hidden], DType::F32)),
            logits(TensorType::new([Rows, PROJ], DType::F32)),
        ],
    );
    let pre = biased.slice(1, 0u64, HC).act(Act::Sigmoid).shift(1e-6);
    let out = hyper.mix(1, &pre).rms_norm(&w.norm, 1e-6);
    m.finish([(Role::Logits, &out)])
}

#[test]
fn mhc_chain_fusion_plan() {
    let g = chain_mhc_graph(5120, 20);
    let g17d = Platform {
        backend: "metal".into(),
        arch: "applegpu_g17d".into(),
        units: 80,
        bandwidth: 1228e9,
        ..Platform::assumed(Limits {
            msl_bfloat: true,
            tensor_ops: true,
            ..Limits::assumed()
        })
    };
    let pins_f32w = Pins::all(BF16_FORM).pin("w0", F32_FORM).pin("w1", F32_FORM);
    let dev_f32w = Device::guess(&host()).on(g17d.clone()).pinned(pins_f32w);
    let dev_bfw = Device::guess(&host())
        .on(g17d.clone())
        .pinned(Pins::all(BF16_FORM));
    let dev_f32 = Device::guess(&host()).on(g17d).pinned(Pins::all(F32_FORM));
    for (rows, want_mid, want_launches) in [
        (5u64, "mhcm_prp_split", 2usize),
        (12, "mhcm_prp_split", 2),
        (40, "mhcm_prp_f32sk", 2),
        (96, "mhcm_prp_f32sk", 2),
        (512, "mhcm_prp_f32", 1),
        (3072, "mhcm_prp_f32", 1),
    ] {
        for dev in [&dev_f32w, &dev_f32] {
            let plan = lower(&g, 0, &[(Rows, rows)], dev).unwrap();
            let entries = plan_entries(&plan);
            assert!(
                !entries.contains(&"metal_mhc_sinkhorn"),
                "rows={rows}: {entries:?}"
            );
            assert!(
                entries.contains(&want_mid),
                "rows={rows}: want {want_mid}, got {entries:?}"
            );
            assert!(
                entries.contains(&"mhcm_post_pre"),
                "rows={rows}: want mhcm_post_pre, got {entries:?}"
            );
            let step = plan
                .steps
                .iter()
                .find(|s| {
                    matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry == want_mid)
                })
                .unwrap();
            assert_eq!(
                step.kernel.launches(step).len(),
                want_launches,
                "rows={rows} {want_mid}"
            );
        }
    }
    for (rows, want_mid) in [(40u64, "mhcm_prp_bfsk"), (3072, "mhcm_prp_bf")] {
        let plan = lower(&g, 0, &[(Rows, rows)], &dev_bfw).unwrap();
        let entries = plan_entries(&plan);
        assert!(
            entries.contains(&want_mid),
            "bf16w rows={rows}: want {want_mid}, got {entries:?}"
        );
    }
    let non_nax = Platform::preset("metal", "applegpu_g15s").unwrap();
    let dev_nn = Device::guess(&host())
        .on(non_nax)
        .pinned(Pins::all(BF16_FORM));
    for rows in [5u64, 40, 512] {
        let plan = lower(&g, 0, &[(Rows, rows)], &dev_nn).unwrap();
        let entries = plan_entries(&plan);
        assert!(
            entries.contains(&"mhcm_prp_split"),
            "non-nax rows={rows}: {entries:?}"
        );
        assert!(
            entries.contains(&"mhcm_post_pre"),
            "non-nax rows={rows}: {entries:?}"
        );
    }
    let pn = pre_norm_graph(5120);
    for rows in [5u64, 40, 3072] {
        let plan = lower(&pn, 0, &[(Rows, rows)], &dev_bfw).unwrap();
        assert_eq!(plan_entries(&plan), ["metal_mhc_pre_norm"], "rows={rows}");
    }
}

fn check_chain_case(
    settings: &Settings,
    dev: &Device,
    (dim, rows): (usize, usize),
    (bf16_act, bf16_w): (bool, bool),
    want_mid: &str,
    rng: &mut Noise,
) {
    let g = chain_mhc_graph(dim as u64, 20);
    let plan = lower(&g, 0, &[(Rows, rows as u64)], dev).unwrap();
    let entries = plan_entries(&plan);
    assert!(
        entries.contains(&want_mid) && entries.contains(&"mhcm_post_pre"),
        "dim={dim} rows={rows}: want {want_mid} + mhcm_post_pre, got {entries:?}"
    );
    let w_scale = if dim >= 2048 { 0.02 } else { 0.1 };
    let rnd = |t: InterpTensor, bf: bool| if bf { rounded(BF16_FORM, &t) } else { t };
    let ws = [
        rnd(rng.scaled(&[24, 4 * dim], false, w_scale), bf16_w),
        rnd(rng.scaled(&[3], false, 0.5), bf16_act),
        rnd(rng.scaled(&[24], false, 0.5), bf16_act),
        rnd(rng.scaled(&[24, 4 * dim], false, w_scale), bf16_w),
        rnd(rng.scaled(&[3], false, 0.5), bf16_act),
        rnd(rng.scaled(&[24], false, 0.5), bf16_act),
        rnd(rng.scaled(&[dim], false, 0.5), bf16_act),
        rnd(rng.scaled(&[dim], false, 0.5), bf16_act),
    ];
    let xs = [
        rnd(rng.scaled(&[rows, 4, dim], false, 0.5), bf16_act),
        rnd(rng.scaled(&[rows, dim], false, 0.5), bf16_act),
        rnd(rng.scaled(&[rows, dim], false, 0.5), bf16_act),
    ];
    let cpu = run(&g, &ws, 0, &xs).unwrap();
    let mut runner = open(plan, settings).unwrap();
    for (i, w) in ws.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<_> = xs.iter().map(InterpTensor::view).collect();
    let gpu = runner.run(&views).unwrap();
    let tol = if bf16_act { 5e-2 } else { 5e-3 };
    let off = max_abs_diff(gpu[0].floats().unwrap(), cpu[0].floats().unwrap());
    assert!(
        off < tol,
        "{want_mid} dim={dim} rows={rows} bf16_act={bf16_act} bf16_w={bf16_w}: off={off:e} >= {tol:e}"
    );
}

#[test]
fn mhc_chain_fusion_parity() {
    let Some(settings) = metal() else {
        return;
    };
    let mut rng = Noise(0x51A0_B001);
    let base = Device::guess(&settings);
    let dev_mix = base
        .clone()
        .pinned(Pins::all(BF16_FORM).pin("w0", F32_FORM).pin("w1", F32_FORM));
    let dev_bf = base.clone().pinned(Pins::all(BF16_FORM));
    let dev_f32 = base.clone().pinned(Pins::all(F32_FORM));
    let has_nax = base.platform.limits.tensor_ops && base.platform.limits.msl_bfloat;

    // Non-tile-aligned rows at dim=256 covering all fused prp variants.
    for (dev, shape, fmts, want) in [
        (&dev_f32, (256, 5), (false, false), "mhcm_prp_split"),
        (&dev_mix, (256, 5), (true, false), "mhcm_prp_split"),
    ] {
        check_chain_case(&settings, dev, shape, fmts, want, &mut rng);
    }
    if has_nax {
        for (dev, shape, fmts, want) in [
            (&dev_mix, (256, 19), (true, false), "mhcm_prp_f32sk"),
            (&dev_f32, (256, 19), (false, false), "mhcm_prp_f32sk"),
            (&dev_bf, (256, 19), (true, true), "mhcm_prp_bfsk"),
            (&dev_mix, (256, 517), (true, false), "mhcm_prp_f32"),
            (&dev_bf, (256, 517), (true, true), "mhcm_prp_bf"),
            (&dev_mix, (5120, 5), (true, false), "mhcm_prp_split"),
            (&dev_mix, (5120, 40), (true, false), "mhcm_prp_f32sk"),
        ] {
            check_chain_case(&settings, dev, shape, fmts, want, &mut rng);
        }
    }

    // Standalone vectorized metal_mhc_pre_norm at width 5120.
    let pn = pre_norm_graph(5120);
    for rows in [5usize, 40] {
        let plan = lower(&pn, 0, &[(Rows, rows as u64)], &dev_bf).unwrap();
        assert_eq!(plan_entries(&plan), ["metal_mhc_pre_norm"], "rows={rows}");
        let w = rounded(BF16_FORM, &rng.scaled(&[5120], false, 0.5));
        let xs = [
            rounded(BF16_FORM, &rng.scaled(&[rows, 4, 5120], false, 0.5)),
            rounded(BF16_FORM, &rng.scaled(&[rows, 24], false, 0.5)),
        ];
        let cpu = run(&pn, std::slice::from_ref(&w), 0, &xs).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w.view()).unwrap();
        let gpu = runner.run(&[xs[0].view(), xs[1].view()]).unwrap();
        let off = max_abs_diff(gpu[0].floats().unwrap(), cpu[0].floats().unwrap());
        assert!(off < 2e-2, "pre_norm rows={rows}: off={off:e}");
    }
}

fn with_prp_fast(dev: &Device, mode: u64, split_k: Option<u64>) -> Device {
    let mut k = Knobs::default();
    k.set("metal_mhc_fuse:prp_fast", mode).unwrap();
    if let Some(sk) = split_k {
        k.set("metal_mhc_fuse:split_k", sk).unwrap();
    }
    let mut out = dev.clone();
    out.set_knobs(&k);
    out
}

fn prp_step<'a>(plan: &'a tessera_lower::Plan, entry: &str) -> &'a tessera_lower::Step {
    plan.steps
        .iter()
        .find(|s| matches!(s.kernel.source(), Source::Fixed { entry: e, .. } if e == entry))
        .unwrap_or_else(|| panic!("missing {entry} in {:?}", plan_entries(plan)))
}

fn nax_names(rows: usize) -> (&'static str, &'static str) {
    match rows {
        ..=16 => ("mhcm_prp_n16f", "mhcm_prp_n16b"),
        17..=32 => ("mhcm_prp_n32f", "mhcm_prp_n32b"),
        _ => ("mhcm_prp_n64f", "mhcm_prp_n64b"),
    }
}

#[test]
fn prp_fast_plan() {
    let g = chain_mhc_graph(5120, 20);
    let lim = Limits {
        msl_bfloat: true,
        tensor_ops: true,
        ..Limits::assumed()
    };
    let mut g17d = Platform::assumed(lim);
    g17d.backend = "metal".into();
    g17d.arch = "applegpu_g17d".into();
    g17d.units = 80;
    g17d.bandwidth = 1228e9;
    let pins_f32w = Pins::all(BF16_FORM).pin("w0", F32_FORM).pin("w1", F32_FORM);
    let dev_f32w = Device::guess(&host()).on(g17d.clone()).pinned(pins_f32w);
    let dev_bfw = Device::guess(&host()).on(g17d).pinned(Pins::all(BF16_FORM));

    // Mode 0 matches default lowering across low-M and prefill.
    let dev_m0 = with_prp_fast(&dev_f32w, 0, None);
    for rows in [1u64, 5, 16, 32, 64, 96, 512] {
        let base_p = lower(&g, 0, &[(Rows, rows)], &dev_f32w).unwrap();
        let zero_p = lower(&g, 0, &[(Rows, rows)], &dev_m0).unwrap();
        assert_eq!(plan_entries(&base_p), plan_entries(&zero_p), "rows={rows}");
        let shapes = |p: &tessera_lower::Plan| -> Vec<Vec<Shape>> {
            p.steps
                .iter()
                .map(|s| s.kernel.launches(s).into_iter().map(|l| l.shape).collect())
                .collect()
        };
        assert_eq!(shapes(&base_p), shapes(&zero_p), "rows={rows}");
    }

    // Mode 1: single-launch role-split for M=1..64.
    let dev_m1 = with_prp_fast(&dev_f32w, 1, None);
    for (rows, want_tgs) in [(1u64, 25usize), (5, 29), (16, 40), (32, 80), (64, 160)] {
        let plan = lower(&g, 0, &[(Rows, rows)], &dev_m1).unwrap();
        let step = prp_step(&plan, "mhcm_prp_1l");
        let ls = step.kernel.launches(step);
        assert_eq!(ls.len(), 1, "m1 rows={rows}");
        assert_eq!(ls[0].shape, Shape::grid((want_tgs, 1), 256));
    }

    // Mode 2: 240-TG barrier-free split-K SIMT plus parallel finish.
    let dev_m2 = with_prp_fast(&dev_f32w, 2, None);
    for (rows, want_bx) in [(1u64, 5usize), (16, 5), (24, 4), (32, 3), (64, 2)] {
        let plan = lower(&g, 0, &[(Rows, rows)], &dev_m2).unwrap();
        let step = prp_step(&plan, "mhcm_prp_skf");
        let ls = step.kernel.launches(step);
        assert_eq!(ls.len(), 2, "m2 rows={rows}");
        assert_eq!(ls[0].shape, Shape::grid((40, 6), 128));
        assert_eq!(ls[1].shape, Shape::grid((want_bx, rows as usize), 128));
    }
    let p192 = lower(&chain_mhc_graph(192, 20), 0, &[(Rows, 7)], &dev_m2).unwrap();
    let s192 = prp_step(&p192, "mhcm_prp_skf");
    assert_eq!(
        s192.kernel.launches(s192)[0].shape,
        Shape::grid((3, 6), 128)
    );

    // Mode 3: 160-TG pipelined NAX and non-NAX fallback.
    let dev_m3_f = with_prp_fast(&dev_f32w, 3, None);
    let dev_m3_b = with_prp_fast(&dev_bfw, 3, None);
    for (rows, want_bx) in [(1u64, 5usize), (16, 5), (24, 4), (32, 3), (48, 2), (64, 2)] {
        let (wf, wb) = nax_names(rows as usize);
        for (dev, want) in [(&dev_m3_f, wf), (&dev_m3_b, wb)] {
            let plan = lower(&g, 0, &[(Rows, rows)], dev).unwrap();
            let step = prp_step(&plan, want);
            let ls = step.kernel.launches(step);
            assert_eq!(ls.len(), 2, "m3 {want} rows={rows}");
            assert_eq!(ls[0].shape, Shape::grid((160, 1), 128));
            assert_eq!(ls[1].shape, Shape::grid((want_bx, rows as usize), 128));
        }
    }
    let non_nax = Platform::preset("metal", "applegpu_g15s").unwrap();
    let dev_nn = with_prp_fast(
        &Device::guess(&host())
            .on(non_nax)
            .pinned(Pins::all(BF16_FORM)),
        3,
        None,
    );
    let p_nn = lower(&g, 0, &[(Rows, 24)], &dev_nn).unwrap();
    let _ = prp_step(&p_nn, "mhcm_prp_skf");

    // Prefill rows above 64 remain on baseline across modes 1..=3.
    for dev in [&dev_m1, &dev_m2, &dev_m3_f] {
        for (rows, want) in [(96u64, "mhcm_prp_f32sk"), (512, "mhcm_prp_f32")] {
            let plan = lower(&g, 0, &[(Rows, rows)], dev).unwrap();
            let _ = prp_step(&plan, want);
        }
    }

    // Mode 4: pipelined 4-stream SIMT across M=1..3072+ (no >64 fallback).
    let dev_m4_f = with_prp_fast(&dev_f32w, 4, None);
    let dev_m4_b = with_prp_fast(&dev_bfw, 4, None);
    for (rows, want_ks, want_rt, want_bx) in [
        (1u64, 80usize, 1usize, 3usize),
        (5, 80, 1, 3),
        (6, 80, 1, 3),
        (16, 80, 2, 3),
        (24, 80, 3, 3),
        (32, 80, 4, 3),
        (48, 40, 6, 2),
        (64, 40, 8, 2),
        (96, 27, 12, 1),
        (128, 20, 16, 1),
        (512, 5, 64, 1),
        (3072, 1, 384, 1),
    ] {
        for dev in [&dev_m4_f, &dev_m4_b] {
            let plan = lower(&g, 0, &[(Rows, rows)], dev).unwrap();
            let step = prp_step(&plan, "mhcm_prp_v4");
            let ls = step.kernel.launches(step);
            assert_eq!(ls.len(), 2, "m4 rows={rows}");
            assert_eq!(
                ls[0].shape,
                Shape::grid((want_ks, want_rt), 256),
                "m4 p1 rows={rows}"
            );
            assert_eq!(
                ls[1].shape,
                Shape::grid((want_bx, rows as usize), 256),
                "m4 p2 rows={rows}"
            );
        }
    }
    let p192_m4 = lower(&chain_mhc_graph(192, 20), 0, &[(Rows, 7)], &dev_m4_f).unwrap();
    let s192_m4 = prp_step(&p192_m4, "mhcm_prp_v4");
    assert_eq!(
        s192_m4.kernel.launches(s192_m4)[0].shape,
        Shape::grid((3, 1), 256)
    );
    let dev_nn_m4 = with_prp_fast(
        &Device::guess(&host())
            .on(Platform::preset("metal", "applegpu_g15s").unwrap())
            .pinned(Pins::all(BF16_FORM)),
        4,
        None,
    );
    for rows in [5u64, 64, 128, 512] {
        let p = lower(&g, 0, &[(Rows, rows)], &dev_nn_m4).unwrap();
        let _ = prp_step(&p, "mhcm_prp_v4");
    }
}

#[test]
fn prp_fast_parity() {
    let Some(settings) = metal() else {
        return;
    };
    let mut rng = Noise(0x4D48_C001);
    let base = Device::guess(&settings);
    let dev_mix = base
        .clone()
        .pinned(Pins::all(BF16_FORM).pin("w0", F32_FORM).pin("w1", F32_FORM));
    let dev_bf = base.clone().pinned(Pins::all(BF16_FORM));
    let dev_f32 = base.clone().pinned(Pins::all(F32_FORM));
    let has_nax = base.platform.limits.tensor_ops && base.platform.limits.msl_bfloat;

    for (dim, rows) in [
        (256usize, 1usize),
        (256, 5),
        (256, 19),
        (256, 33),
        (256, 64),
        (192, 7),
    ] {
        for (mode, dev, fmts, want) in [
            (1, &dev_mix, (true, false), "mhcm_prp_1l"),
            (1, &dev_f32, (false, false), "mhcm_prp_1l"),
            (2, &dev_mix, (true, false), "mhcm_prp_skf"),
            (2, &dev_bf, (true, true), "mhcm_prp_skf"),
            (4, &dev_mix, (true, false), "mhcm_prp_v4"),
            (4, &dev_bf, (true, true), "mhcm_prp_v4"),
            (4, &dev_f32, (false, false), "mhcm_prp_v4"),
        ] {
            let d = with_prp_fast(dev, mode, None);
            check_chain_case(&settings, &d, (dim, rows), fmts, want, &mut rng);
        }
        if has_nax {
            let (wf, wb) = nax_names(rows);
            for (dev, fmts, want) in [(&dev_mix, (true, false), wf), (&dev_bf, (true, true), wb)] {
                let d = with_prp_fast(dev, 3, None);
                check_chain_case(&settings, &d, (dim, rows), fmts, want, &mut rng);
            }
        }
    }

    // Multi-trip split_k=1 path check on modes 2, 3, and 4.
    for (mode, rows, want, need_nax) in [
        (2u64, 7usize, "mhcm_prp_skf", false),
        (4, 33, "mhcm_prp_v4", false),
        (3, 33, "mhcm_prp_n64f", true),
    ] {
        if !need_nax || has_nax {
            let d = with_prp_fast(&dev_mix, mode, Some(1));
            check_chain_case(&settings, &d, (256, rows), (true, false), want, &mut rng);
        }
    }

    // Full-width production parity for M=1..64 (modes 1..=4) and M>64.
    let d4_mix = with_prp_fast(&dev_mix, 4, None);
    for rows in [1usize, 7, 16, 32, 64] {
        for (mode, want) in [
            (1u64, "mhcm_prp_1l"),
            (2, "mhcm_prp_skf"),
            (4, "mhcm_prp_v4"),
        ] {
            let d = with_prp_fast(&dev_mix, mode, None);
            check_chain_case(&settings, &d, (5120, rows), (true, false), want, &mut rng);
        }
        if has_nax {
            let (wf, _) = nax_names(rows);
            let d3 = with_prp_fast(&dev_mix, 3, None);
            check_chain_case(&settings, &d3, (5120, rows), (true, false), wf, &mut rng);
        }
    }
    for rows in [5usize, 24, 48, 96, 128, 512] {
        check_chain_case(
            &settings,
            &d4_mix,
            (5120, rows),
            (true, false),
            "mhcm_prp_v4",
            &mut rng,
        );
    }
}
