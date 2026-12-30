//! Parity tests for fused Metal HyperConn and norm-gate kernels.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_kernels as _;
use tessera_metal_mhc as _;

use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName, EntryKind, Graph, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, named};
use tessera_lower::{Compute, Device, Limits, Pins, Platform, Settings, Source, lower};
use tessera_rule_cases::testing::metal::metal;
use tessera_rule_cases::testing::{logits, rounded};
use tessera_run::open;
use tessera_run_device::testing::host;
use tessera_testkit::graphs::{NormGate, norm_gate};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Linear, Model, Norm, Scalar, Vector, Weights};

const HC: DimName = DimName::named("Hc");
const RANK: DimName = DimName::named("Rank");

#[derive(Weights)]
struct UpW {
    #[shape(RANK, HC * Hidden)]
    up: Linear,
}

#[derive(Weights)]
struct DownInjW {
    #[shape(HC * Hidden, RANK)]
    down: Linear,
    #[shape(HC * Hidden, HC)]
    inj: Linear,
}

/// The up-mix over `Rows`, or over `Rows` by `pairs`.
fn up_mix_graph(hidden: u64, k: u64, pairs: Option<u64>) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 1024),
        Dim::fixed(HC, 4),
        Dim::fixed(Hidden, hidden),
        Dim::fixed(RANK, k),
    ]);
    let w: UpW = tessera_trace::declare(&m);
    let mut lead: Vec<DimExpr> = vec![Rows.into()];
    lead.extend(pairs.map(DimExpr::from));
    let shaped = |tail: &[DimExpr]| [&lead[..], tail].concat();
    let d_ty = TensorType::new(shaped(&[RANK.into()]), DType::F32);
    let h_ty = TensorType::new(shaped(&[HC * Hidden]), DType::F32);
    let [down, hn] = m.entry(EntryKind::Forward, [logits(d_ty), logits(h_ty)]);
    let ports = [("down", &down), ("up", w.up.stored()), ("x", &hn)];
    let [mix] = m.tapped("hc_up_mix", &ports, ["mix"], || {
        let gate = down.matmul(&w.up);
        let mix_w = gate.act(Act::Sigmoid);
        let gated = hn.mul(&mix_w);
        let streams = gated.reshape(shaped(&[HC.into(), Hidden.into()]));
        let taps = vec![
            ("gate", gate),
            ("mix_w", mix_w),
            ("gated", gated),
            ("streams", streams.clone()),
        ];
        ([streams.mean(lead.len() as u32)], Vec::new(), taps)
    });
    m.finish([(Role::Logits, &mix)])
}

fn down_inj_graph(hidden: u64, rank: u64, inj_first: bool) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 1024),
        Dim::fixed(HC, 4),
        Dim::fixed(Hidden, hidden),
        Dim::fixed(RANK, rank),
    ]);
    let w: DownInjW = tessera_trace::declare(&m);
    let h_ty = TensorType::new(vec![Rows.into(), HC * Hidden], DType::F32);
    let [hn] = m.entry(EntryKind::Forward, [logits(h_ty)]);
    let inputs = [
        ("x", &hn),
        ("down", w.down.stored()),
        ("inject", w.inj.stored()),
    ];
    let down = || {
        let scaled = hn.matmul(&w.down).scale(0.25);
        (scaled.act(Act::Silu), ("down_scale", scaled))
    };
    let inject = || {
        let scaled = hn.matmul(&w.inj).scale(0.25);
        let inj = scaled.act(Act::Sigmoid).scale(2.0);
        (
            inj.clone(),
            vec![("inject_scale", scaled), ("inject_gain", inj)],
        )
    };
    let body = || {
        let ((inj, mut values), (down, scale)) = if inj_first {
            let inj = inject();
            (inj, down())
        } else {
            let down = down();
            (inject(), down)
        };
        values.push(scale);
        ([down, inj], values)
    };
    let [down, inj] = m.named("hc_down_inject", &inputs, ["down", "inject"], body);
    let pair = if inj_first {
        [(Role::Logits, &down), (Role::Logits, &inj)]
    } else {
        [(Role::Logits, &inj), (Role::Logits, &down)]
    };
    m.finish(pair)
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

fn check_up(
    ctx: (&Settings, &Device, &'static dyn tessera_lower::form::Load),
    (rows, hidden, k, pairs): (usize, usize, usize, Option<u64>),
    want_entries: &[&str],
    tol: f32,
    rng: &mut Noise,
) {
    let (settings, dev, form) = ctx;
    let g = up_mix_graph(hidden as u64, k as u64, pairs);
    let shaped = |w: usize| [vec![rows], vec![2; pairs.iter().len()], vec![w]].concat();
    let plan = lower(&g, 0, &[(Rows, rows as u64)], dev).unwrap();
    assert_eq!(plan_entries(&plan), want_entries, "{rows}x{hidden}x{k}");
    let w_rt = rounded(form, &rng.scaled(&[4 * hidden, k], false, 0.25));
    let (down, hn) = (
        rng.scaled(&shaped(k), false, 0.25),
        rng.scaled(&shaped(4 * hidden), false, 0.25),
    );
    let want = run(
        &g,
        std::slice::from_ref(&w_rt),
        0,
        &[down.clone(), hn.clone()],
    )
    .unwrap();
    let mut runner = open(plan, settings).unwrap();
    runner.load(0, w_rt.view()).unwrap();
    let got = runner.run(&[down.view(), hn.view()]).unwrap().remove(0);
    let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
    assert!(off < tol, "{rows}x{hidden}x{k}: off {off:e}");
}

fn check_di(
    ctx: (&Settings, &Device, &'static dyn tessera_lower::form::Load),
    (rows, hidden, rank, inj_first): (usize, usize, usize, bool),
    want_entry: &str,
    tol: f32,
    rng: &mut Noise,
) {
    let (settings, dev, dn_form) = ctx;
    let g = down_inj_graph(hidden as u64, rank as u64, inj_first);
    let plan = lower(&g, 0, &[(Rows, rows as u64)], dev).unwrap();
    assert_eq!(plan_entries(&plan), [want_entry], "{rows}x{hidden}x{rank}");
    let ws = [
        rounded(dn_form, &rng.scaled(&[rank, 4 * hidden], false, 0.25)),
        rounded(BF16_FORM, &rng.scaled(&[4, 4 * hidden], false, 0.25)),
    ];
    let hn = rng.scaled(&[rows, 4 * hidden], false, 0.25);
    let want = run(&g, &ws, 0, std::slice::from_ref(&hn)).unwrap();
    let mut runner = open(plan, settings).unwrap();
    runner.load(0, ws[0].view()).unwrap();
    runner.load(1, ws[1].view()).unwrap();
    for (i, (g_t, w_t)) in runner
        .run(&[hn.view()])
        .unwrap()
        .iter()
        .zip(&want)
        .enumerate()
    {
        let off = max_abs_diff(g_t.floats().unwrap(), w_t.floats().unwrap());
        assert!(off < tol, "out[{i}] {rows}x{hidden}x{rank}: off {off:e}");
    }
}

#[test]
fn hc_mix_parity() {
    let q8 = named("q8_0").unwrap();
    let g14 = Platform::preset("metal", "applegpu_g14").unwrap_or(Platform {
        backend: "metal".into(),
        arch: "applegpu_g14".into(),
        ..Platform::assumed(Limits::assumed())
    });
    let dev_m2 = Device::guess(&host())
        .on(g14)
        .pinned(Pins::all(q8))
        .with_compute(Compute::Bf16)
        .favoring("metal_hc_up_mix");
    assert_eq!(
        plan_entries(&lower(&up_mix_graph(2048, 256, None), 0, &[(Rows, 64)], &dev_m2).unwrap()),
        ["mhcm_up_q8_m4"]
    );
    let Some(s) = metal() else {
        return;
    };
    let dev = Device::guess(&s)
        .pinned(Pins::all(BF16_FORM))
        .favoring("metal_hc_up_mix");
    let mut rng = Noise(0x1122_3344);
    for &(r, h, k, p, w) in &[
        (1, 2048, 256, None, "mhcm_up_mix_m1"),
        (2, 2048, 256, None, "mhcm_up_mix_m2"),
        (4, 2048, 256, None, "mhcm_up_mix_m4"),
        (3, 130, 64, None, "mhcm_up_mix_gen"),
        (6, 256, 320, None, "mhcm_up_mix_gen"),
        (2, 256, 64, Some(2), "mhcm_up_mix_m4"),
    ] {
        check_up((&s, &dev, BF16_FORM), (r, h, k, p), &[w], 5e-4, &mut rng);
    }
    let dev_q8 = Device::guess(&s)
        .pinned(Pins::all(q8))
        .favoring("metal_hc_up_mix");
    for &(r, h, k, w) in &[
        (1, 2048, 256, "mhcm_up_q8_m1"),
        (16, 2048, 256, "mhcm_up_q8_m4"),
        (17, 130, 64, "mhcm_up_q8_gen"),
        (6, 256, 320, "mhcm_up_q8_gen"),
    ] {
        check_up((&s, &dev_q8, q8), (r, h, k, None), &[w], 5e-4, &mut rng);
    }
    if Device::guess(&s).platform.arch.starts_with("applegpu_g17") {
        let dn = dev_q8.clone().with_compute(Compute::Bf16);
        let db = dev.clone().with_compute(Compute::Bf16);
        let e16 = &["mhcm_deq_q8_bf16", "mhcm_up_nax_16x64"];
        let e64 = &["mhcm_cast_bf16", "mhcm_deq_q8_bf16", "mhcm_up_nax_64x64"];
        for &(r, h, k) in &[(24, 2048, 256), (33, 130, 64), (64, 2048, 256)] {
            check_up((&s, &dn, q8), (r, h, k, None), e16, 2e-2, &mut rng);
        }
        check_up(
            (&s, &db, BF16_FORM),
            (24, 2048, 256, None),
            &["mhcm_up_nax_16x64"],
            2e-2,
            &mut rng,
        );
        for &(r, h, k) in &[
            (128, 2048, 256),
            (256, 2048, 256),
            (512, 2048, 256),
            (640, 2048, 256),
        ] {
            check_up((&s, &dn, q8), (r, h, k, None), e64, 2e-2, &mut rng);
        }
    }
    let mut rng = Noise(0x5566_7788);
    for &(r, h, k, inf, w) in &[
        (1, 2048, 256, true, "mhcm_down_inj_m1"),
        (1, 2048, 256, false, "mhcm_down_inj_m1"),
        (4, 2048, 256, true, "mhcm_down_inj_m4"),
        (3, 128, 32, false, "mhcm_down_inj_gen"),
        (17, 128, 33, true, "mhcm_down_inj_2c4"),
    ] {
        check_di((&s, &dev, BF16_FORM), (r, h, k, inf), w, 5e-4, &mut rng);
    }
    let dev_di = Device::guess(&s).pinned(Pins::all(BF16_FORM).pin("down", q8));
    for &(r, w) in &[
        (1, "mhcm_down_inj_m1"),
        (13, "mhcm_down_inj_gen"),
        (16, "mhcm_down_inj_2c4"),
        (24, "mhcm_down_inj_2c4"),
        (32, "mhcm_down_inj_2c4"),
    ] {
        check_di((&s, &dev_di, q8), (r, 2048, 256, true), w, 1e-3, &mut rng);
    }
}

const PROJ: DimName = DimName::named("Proj");
const SCALES: DimName = DimName::named("Scales");

fn sinkhorn_graph(iters: usize, eps: f32) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(HC, 4)]);
    let ty = TensorType::new([Rows, HC, HC], DType::F32);
    let [x] = m.entry(EntryKind::Forward, [logits(ty)]);
    let swap = [0u32, 2, 1];
    let mut comb = x.softmax().shift(eps);
    comb = comb.permute(&swap).unit_sum();
    for _ in 1..iters {
        comb = comb.permute(&swap).unit_sum();
        comb = comb.permute(&swap).unit_sum();
    }
    m.finish([(Role::Logits, &comb)])
}

fn post_mix_graph(dim: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(HC, 4),
        Dim::fixed(Hidden, dim),
    ]);
    let [hyper, y, post, comb_t] = m.entry(
        EntryKind::Forward,
        [
            logits(TensorType::new([Rows, HC, Hidden], DType::F32)),
            logits(TensorType::new([Rows, Hidden], DType::F32)),
            logits(TensorType::new([Rows, HC], DType::F32)),
            logits(TensorType::new([Rows, HC, HC], DType::F32)),
        ],
    );
    let mixed = comb_t.matmul_rows(&hyper.permute(&[0, 2, 1]));
    let scaled_y = y
        .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
        .expand(1, HC)
        .mul(
            &post
                .reshape(vec![Rows.into(), HC.into(), 1u64.into()])
                .expand(2, Hidden),
        );
    let out = mixed.add(&scaled_y);
    m.finish([(Role::Logits, &out)])
}

fn scale_bias_graph() -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(PROJ, 24),
        Dim::fixed(SCALES, 3),
    ]);
    let [proj, scale, base] = m.entry(
        EntryKind::Forward,
        [
            logits(TensorType::new([Rows, PROJ], DType::F32)),
            logits(TensorType::new([SCALES], DType::F32)),
            logits(TensorType::new([PROJ], DType::F32)),
        ],
    );
    let s0 = scale.slice(0, 0u64, 1u64).expand(0, 4u64);
    let s1 = scale.slice(0, 1u64, 1u64).expand(0, 4u64);
    let s2 = scale.slice(0, 2u64, 1u64).expand(0, 16u64);
    let full_s = s0
        .concat(&s1)
        .concat(&s2)
        .reshape(vec![1u64.into(), PROJ.into()])
        .expand(0, Rows);
    let full_b = base.reshape(vec![1u64.into(), PROJ.into()]).expand(0, Rows);
    let out = proj.mul(&full_s).add(&full_b);
    m.finish([(Role::Logits, &out)])
}

fn run_mhc(g: &Graph, inputs: &[Tensor], rows: usize, bf16: bool, want: &str, tol: f32) {
    let Some(settings) = metal() else {
        return;
    };
    let form = if bf16 { BF16_FORM } else { F32_FORM };
    let dev = Device::guess(&settings).pinned(Pins::all(form));
    let plan = lower(g, 0, &[(Rows, rows as u64)], &dev).expect("lower mhc");
    let entries = plan_entries(&plan);
    assert!(entries.contains(&want), "expected {want}, got {entries:?}");
    let ref_inputs: Vec<Tensor> = if bf16 {
        inputs.iter().map(|t| rounded(BF16_FORM, t)).collect()
    } else {
        inputs.to_vec()
    };
    let cpu = run(g, &[], 0, &ref_inputs)
        .expect("cpu ref")
        .pop()
        .expect("out");
    let mut runner = open(plan, &settings).expect("open metal");
    let views: Vec<_> = ref_inputs.iter().map(Tensor::view).collect();
    let gpu = runner
        .run(&views)
        .expect("run metal mhc")
        .pop()
        .expect("output");
    let diff = max_abs_diff(gpu.floats().unwrap(), cpu.floats().unwrap());
    assert!(
        diff <= tol,
        "{want} bf16={bf16} rows={rows}: max_abs_diff={diff} > {tol}"
    );
}

#[test]
fn mhc_sinkhorn_parity() {
    let mut rng = Noise(0x51A0_0001);
    for &(iters, rows, bf16) in &[
        (4usize, 1usize, false),
        (20, 1, false),
        (20, 1, true),
        (20, 7, true),
        (20, 32, true),
    ] {
        let g = sinkhorn_graph(iters, 1e-6);
        let x = rng.scaled(&[rows, 4, 4], false, 1.5);
        let tol = if bf16 { 5e-3 } else { 1e-5 };
        run_mhc(&g, &[x], rows, bf16, "metal_mhc_sinkhorn", tol);
    }
}

#[test]
fn mhc_post_mix_parity() {
    let mut rng = Noise(0x51A0_0002);
    for &(rows, dim, bf16) in &[(1usize, 64usize, false), (1, 4096, true), (8, 4096, true)] {
        let g = post_mix_graph(dim as u64);
        let inputs = vec![
            rng.scaled(&[rows, 4, dim], false, 0.5),
            rng.scaled(&[rows, dim], false, 0.5),
            rng.scaled(&[rows, 4], false, 0.5),
            rng.scaled(&[rows, 4, 4], false, 0.25),
        ];
        let tol = if bf16 { 2e-2 } else { 1e-5 };
        run_mhc(&g, &inputs, rows, bf16, "metal_mhc_post_mix", tol);
    }
}

#[test]
fn mhc_scale_bias_parity() {
    let mut rng = Noise(0x51A0_0003);
    for &(rows, bf16) in &[(1usize, false), (1, true), (17, true)] {
        let g = scale_bias_graph();
        let inputs = vec![
            rng.scaled(&[rows, 24], false, 0.5),
            rng.scaled(&[3], false, 0.5),
            rng.scaled(&[24], false, 0.5),
        ];
        let tol = if bf16 { 1e-2 } else { 1e-5 };
        run_mhc(&g, &inputs, rows, bf16, "metal_mhc_scale_bias", tol);
    }
}

#[derive(Weights)]
struct MhcParams {
    #[shape(HC * Hidden, PROJ)]
    proj_w: Linear,
    #[shape(SCALES)]
    gains: Vector,
    #[shape(PROJ)]
    bias: Vector,
}

fn full_mhc_graph(dim: u64, iters: usize) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 256),
        Dim::fixed(HC, 4),
        Dim::fixed(Hidden, dim),
        Dim::fixed(PROJ, 24),
        Dim::fixed(SCALES, 3),
    ]);
    let w: MhcParams = tessera_trace::declare(&m);
    let [hyper, y] = m.entry(
        EntryKind::Forward,
        [
            logits(TensorType::new([Rows, HC, Hidden], DType::F32)),
            logits(TensorType::new([Rows, Hidden], DType::F32)),
        ],
    );
    let flat = hyper.reshape(vec![Rows.into(), HC * Hidden]);
    let proj = flat.rms(1e-6).matmul(&w.proj_w);
    let sc = w.gains.stored().scale(1.0);
    let scales = sc
        .slice(0, 0u64, 1u64)
        .expand(0, 4u64)
        .concat(&sc.slice(0, 1u64, 1u64).expand(0, 4u64))
        .concat(&sc.slice(0, 2u64, 1u64).expand(0, 16u64));
    let scaled = proj.mul(&scales).add_vector(&w.bias);
    let pre = scaled.slice(1, 0u64, HC).act(Act::Sigmoid).shift(1e-6);
    let post = scaled.slice(1, HC, HC).act(Act::Sigmoid).scale(2.0);
    let mut comb = scaled
        .slice(1, HC * 2, HC * HC)
        .reshape(vec![Rows.into(), HC.into(), HC.into()])
        .softmax()
        .shift(1e-6);
    let swap = [0u32, 2, 1];
    comb = comb.permute(&swap).unit_sum();
    for _ in 1..iters {
        comb = comb.permute(&swap).unit_sum().permute(&swap).unit_sum();
    }
    let collapsed = hyper.mix(1, &pre);
    let mixed = comb.matmul_rows(&hyper.permute(&swap));
    let scaled_y = y
        .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
        .expand(1, HC)
        .mul(
            &post
                .reshape(vec![Rows.into(), HC.into(), 1u64.into()])
                .expand(2, Hidden),
        );
    let updated = mixed.add(&scaled_y);
    m.finish([(Role::Logits, &collapsed), (Role::Logits, &updated)])
}

/// Lowers `g` and checks all 3 fused mHC steps.
fn assert_full_mhc_plan(
    g: &Graph,
    dev: &Device,
    rows: u64,
    want_proj: &str,
) -> tessera_lower::Plan {
    let plan = lower(g, 0, &[(Rows, rows)], dev).unwrap();
    let entries = plan_entries(&plan);
    assert_eq!(plan.steps.len(), 3, "rows={rows}: extra steps {entries:?}");
    assert_eq!(entries.len(), 3, "rows={rows}: got {entries:?}");
    assert!(
        !entries.contains(&"metal_mhc_sinkhorn"),
        "rows={rows}: standalone sinkhorn remained in {entries:?}"
    );
    for want in [want_proj, "metal_mhc_pre_mix", "metal_mhc_post_mix"] {
        assert!(
            entries.contains(&want),
            "rows={rows}: missing {want} in {entries:?}"
        );
    }
    plan
}

#[test]
fn mhc_full_fusion_plan() {
    let g = full_mhc_graph(64, 4);
    let plat = Platform {
        backend: "metal".into(),
        arch: "apple9".into(),
        ..Platform::assumed(Limits::assumed())
    };
    let dev = Device::guess(&host()).on(plat).pinned(Pins::all(BF16_FORM));
    for (rows, want_proj) in [
        (1u64, "metal_mhc_rms_proj"),
        (5, "metal_mhc_rms_t2x1"),
        (12, "metal_mhc_rms_t4x1"),
        (20, "metal_mhc_rms_wide"),
        (64, "metal_mhc_rms_t4x3"),
        (96, "metal_mhc_rms_t8x2"),
    ] {
        assert_full_mhc_plan(&g, &dev, rows, want_proj);
    }
    let m4 = Platform {
        backend: "metal".into(),
        arch: "applegpu_g17d".into(),
        ..Platform::assumed(Limits {
            msl_bfloat: true,
            tensor_ops: true,
            ..Limits::assumed()
        })
    };
    let dev_bf = Device::guess(&host())
        .on(m4.clone())
        .pinned(Pins::all(BF16_FORM));
    let dev_f32 = Device::guess(&host()).on(m4).pinned(Pins::all(F32_FORM));
    assert_full_mhc_plan(&g, &dev_bf, 128, "metal_mhc_rms_nax");
    assert_full_mhc_plan(&g, &dev_f32, 128, "mhcm_rms_nax_f32w");
}

fn full_mhc_proj_rule(rows: usize, nax_ok: bool, nax_rule: &'static str) -> &'static str {
    if rows >= 64 && nax_ok {
        nax_rule
    } else if rows <= 4 {
        "metal_mhc_rms_proj"
    } else if rows <= 6 {
        "metal_mhc_rms_t2x1"
    } else if rows <= 16 {
        "metal_mhc_rms_t4x1"
    } else if rows <= 32 {
        "metal_mhc_rms_wide"
    } else {
        "metal_mhc_rms_t4x3"
    }
}

fn check_full_mhc_parity(
    g: &Graph,
    dev: &Device,
    settings: &Settings,
    ws: &[Tensor],
    xs: &[Tensor],
    want_proj: &str,
    tag: &str,
) {
    let rows = xs[0].shape[0];
    let plan = assert_full_mhc_plan(g, dev, rows as u64, want_proj);
    let cpu = run(g, ws, 0, xs).unwrap();
    let mut runner = open(plan, settings).unwrap();
    ws.iter()
        .enumerate()
        .for_each(|(i, w)| runner.load(i as u32, w.view()).unwrap());
    let gpu = runner.run(&[xs[0].view(), xs[1].view()]).unwrap();
    for (idx, (got, want)) in gpu.iter().zip(&cpu).enumerate() {
        let off = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
        assert!(off < 5e-3, "{tag}out[{idx}] rows={rows}: off={off:e}");
    }
}

fn run_full_mhc_sweep(
    settings: &Settings,
    form: &'static dyn Load,
    seed: u64,
    base_rows: &[usize],
    nax_rows: &[usize],
    nax_rule: &'static str,
    tag: &str,
) -> (Noise, Graph, [Tensor; 3], Device) {
    let (mut rng, g) = (Noise(seed), full_mhc_graph(64, 4));
    let ws = [
        rounded(form, &rng.scaled(&[24, 256], false, 0.25)),
        rounded(form, &rng.scaled(&[3], false, 0.5)),
        rounded(form, &rng.scaled(&[24], false, 0.5)),
    ];
    let dev = Device::guess(settings).pinned(Pins::all(form));
    let nax_ok = dev.platform.limits.tensor_ops && dev.platform.limits.msl_bfloat;
    let mut cases = base_rows.to_vec();
    if nax_ok {
        cases.extend_from_slice(nax_rows);
    }
    for rows in cases {
        let want_proj = full_mhc_proj_rule(rows, nax_ok, nax_rule);
        let xs = [
            rng.scaled(&[rows, 4, 64], false, 0.5),
            rng.scaled(&[rows, 64], false, 0.5),
        ];
        check_full_mhc_parity(&g, &dev, settings, &ws, &xs, want_proj, tag);
    }
    (rng, g, ws, dev)
}

#[test]
fn mhc_full_fusion_parity() {
    let Some(settings) = metal() else {
        return;
    };
    run_full_mhc_sweep(
        &settings,
        BF16_FORM,
        0x51A0_0004,
        &[1, 4, 20, 64],
        &[128, 133],
        "metal_mhc_rms_nax",
        "",
    );
}

#[test]
fn mhc_f32w_parity() {
    let Some(settings) = metal() else {
        return;
    };
    let (mut rng, g, ws, dev) = run_full_mhc_sweep(
        &settings,
        F32_FORM,
        0x51A0_0005,
        &[1, 20, 64],
        &[128, 133, 256],
        "mhcm_rms_nax_f32w",
        "f32w ",
    );
    if dev.platform.limits.tensor_ops {
        let rows = 133usize;
        let g_wide = full_mhc_graph(5120, 4);
        let ws_wide = [
            rng.scaled(&[24, 20480], false, 0.02),
            rng.scaled(&[3], false, 0.5),
            rng.scaled(&[24], false, 0.5),
        ];
        let xs_wide = [
            rng.scaled(&[rows, 4, 5120], false, 0.5),
            rng.scaled(&[rows, 5120], false, 0.5),
        ];
        check_full_mhc_parity(
            &g_wide,
            &dev,
            &settings,
            &ws_wide,
            &xs_wide,
            "mhcm_rms_nax_f32w",
            "wide f32w ",
        );

        let g_odd = full_mhc_graph(48, 4);
        let ws_odd = [
            rng.scaled(&[24, 192], false, 0.25),
            rng.scaled(&[3], false, 0.5),
            rng.scaled(&[24], false, 0.5),
        ];
        let xs_odd = [
            rng.scaled(&[rows, 4, 48], false, 0.5),
            rng.scaled(&[rows, 48], false, 0.5),
        ];
        check_full_mhc_parity(
            &g_odd,
            &dev,
            &settings,
            &ws_odd,
            &xs_odd,
            "mhcm_rms_nax_f32w",
            "odd64 f32w ",
        );

        let dev_mix = Device::guess(&settings).pinned(Pins::all(BF16_FORM).pin("proj_w", F32_FORM));
        let ws_mix = [
            ws[0].clone(),
            rounded(BF16_FORM, &ws[1]),
            rounded(BF16_FORM, &ws[2]),
        ];
        let xs_mix = [
            rng.scaled(&[128, 4, 64], false, 0.5),
            rng.scaled(&[128, 64], false, 0.5),
        ];
        check_full_mhc_parity(
            &g,
            &dev_mix,
            &settings,
            &ws_mix,
            &xs_mix,
            "mhcm_rms_nax_f32w",
            "mix f32w ",
        );
    }
}

const GRP: DimName = DimName::named("Grp");
const GRP_W: DimName = DimName::named("GrpW");
const HEADS_D: DimName = DimName::named("HeadsD");
const HDIM: DimName = DimName::named("HDim");

#[derive(Weights)]
struct GateNormW {
    #[shape(HEADS_D)]
    d: Vector,
    #[shape(Hidden)]
    norm: Vector,
}

fn norm_gate_graph(width: u64, silu: bool) -> Graph {
    norm_gate(&NormGate {
        heads: 1,
        width,
        act: if silu { Act::Silu } else { Act::Sigmoid },
        eps: 1e-6,
        bf16: false,
        expose_norm: false,
        max_rows: 512,
    })
}

fn gate_norm_graph(groups: u64, width: u64, heads: u64, head_dim: u64, has_d: bool) -> Graph {
    let total = groups * width;
    let m = Model::new(vec![
        Dim::bounded(Rows, 256),
        Dim::fixed(Hidden, total),
        Dim::fixed(GRP, groups),
        Dim::fixed(GRP_W, width),
        Dim::fixed(HEADS_D, heads),
        Dim::fixed(HDIM, head_dim),
    ]);
    let w: GateNormW = tessera_trace::declare(&m);
    let ty_h = TensorType::new([Rows, HEADS_D, HDIM], DType::F32);
    let ty_f = TensorType::new([Rows, Hidden], DType::F32);
    let out = if has_d {
        let [scan, x, gate] = m.entry(
            EntryKind::Forward,
            [logits(ty_h.clone()), logits(ty_h), logits(ty_f)],
        );
        let d_exp =
            w.d.stored()
                .reshape(vec![HEADS_D.into(), 1u64.into()])
                .expand(1, HDIM);
        scan.add(&x.mul(&d_exp))
            .reshape(vec![Rows.into(), Hidden.into()])
            .mul(&gate.act(Act::Silu))
            .reshape(vec![Rows.into(), GRP.into(), GRP_W.into()])
            .rms(1e-5)
            .reshape(vec![Rows.into(), Hidden.into()])
            .mul_vector(&w.norm)
    } else {
        let [scan, gate] = m.entry(EntryKind::Forward, [logits(ty_f.clone()), logits(ty_f)]);
        scan.mul(&gate.act(Act::Silu))
            .reshape(vec![Rows.into(), GRP.into(), GRP_W.into()])
            .rms(1e-5)
            .reshape(vec![Rows.into(), Hidden.into()])
            .mul_vector(&w.norm)
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn gate_norm_parity() {
    let Some(settings) = metal() else {
        return;
    };
    let mut rng = Noise(0x6a7e_9001);
    for &(rows, groups, width, heads, head_dim, has_d, bf16, want_entry) in &[
        (
            1usize,
            8usize,
            512usize,
            64usize,
            64usize,
            true,
            true,
            "mng_post_w1",
        ),
        (4, 8, 512, 64, 64, true, false, "mng_post_w1"),
        (40, 8, 512, 64, 64, true, true, "mng_post_w4"),
        (4, 4, 256, 16, 64, false, true, "mng_post_w1"),
        (80, 4, 384, 24, 64, true, false, "mng_post_w4"),
    ] {
        let total = groups * width;
        let g = gate_norm_graph(
            groups as u64,
            width as u64,
            heads as u64,
            head_dim as u64,
            has_d,
        );
        let form = if bf16 { BF16_FORM } else { F32_FORM };
        let dev = Device::guess(&settings).pinned(Pins::all(form));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(
            plan_entries(&plan),
            [want_entry],
            "{rows}x{groups}x{width} d={has_d}"
        );
        let d_w = rounded(form, &rng.scaled(&[heads], false, 0.5));
        let n_w = rounded(form, &rng.scaled(&[total], false, 0.5));
        let ins = if has_d {
            vec![
                rng.scaled(&[rows, heads, head_dim], false, 0.5),
                rng.scaled(&[rows, heads, head_dim], false, 0.5),
                rng.scaled(&[rows, total], false, 0.5),
            ]
        } else {
            vec![
                rng.scaled(&[rows, total], false, 0.5),
                rng.scaled(&[rows, total], false, 0.5),
            ]
        };
        let want = run(&g, &[d_w.clone(), n_w.clone()], 0, &ins).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        if has_d {
            runner.load(0, d_w.view()).unwrap();
        }
        runner.load(1, n_w.view()).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 5e-4, "{rows}x{groups}x{width} d={has_d}: off {off:e}");
    }
}

#[test]
fn norm_gate_parity() {
    let Some(settings) = metal() else {
        return;
    };
    let mut rng = Noise(0x9a7e_5678);
    for &(rows, width, silu, bf16_w, want_entry) in &[
        (32usize, 128usize, true, false, "mng_w1"),
        (32, 128, false, true, "mng_w1"),
        (300, 128, true, true, "mng_w4"),
        (16, 256, true, false, "mng_w1"),
        (300, 256, false, false, "mng_w4"),
    ] {
        let g = norm_gate_graph(width as u64, silu);
        let form = if bf16_w { BF16_FORM } else { F32_FORM };
        let dev = Device::guess(&settings).pinned(Pins::all(form));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(
            plan_entries(&plan),
            [want_entry],
            "{rows}x{width} silu={silu}"
        );
        let w = rounded(form, &rng.scaled(&[width], false, 0.5));
        let x = rng.scaled(&[rows, 1, width], false, 0.5);
        let z = rng.scaled(&[rows, width], false, 0.5);
        let want = run(&g, std::slice::from_ref(&w), 0, &[x.clone(), z.clone()]).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w.view()).unwrap();
        let got = runner.run(&[x.view(), z.view()]).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 5e-4, "{rows}x{width} silu={silu}: off {off:e}");
    }
}

#[derive(Weights)]
struct PostNormW {
    #[shape(Hidden)]
    w: Norm,
    #[shape()]
    s: Scalar,
}

#[test]
fn norm_post_metal_parity() {
    let Some(settings) = metal() else {
        return;
    };
    let mut rng = Noise(0x9057_1234);
    for &(rows, width, pre, res, sc, bf16, want_name, want_entry) in &[
        (
            300usize,
            512usize,
            false,
            true,
            true,
            true,
            "norm_add_scale_metal",
            "mng_resid_w4",
        ),
        (
            16,
            512,
            false,
            true,
            false,
            false,
            "norm_add_metal",
            "mng_resid_w1",
        ),
        (
            300,
            512,
            true,
            false,
            false,
            true,
            "scale_norm_metal",
            "mng_resid_w4",
        ),
        (
            300,
            2048,
            false,
            true,
            true,
            false,
            "norm_add_scale_metal",
            "mng_resid_w4",
        ),
    ] {
        let m = Model::new(vec![
            Dim::bounded(Rows, 512),
            Dim::fixed(Hidden, width as u64),
        ]);
        let wt: PostNormW = tessera_trace::declare(&m);
        let ty = TensorType::new([Rows, Hidden], DType::F32);
        let [x, r] = m.entry(EntryKind::Forward, [logits(ty.clone()), logits(ty)]);
        let y = if pre {
            x.scale((width as f32).powf(-0.5))
        } else {
            x
        };
        let mut out = y.rms_norm(&wt.w, 1e-6);
        if res {
            out = r.add(&out);
        }
        if sc {
            out = out.mul_scalar(&wt.s);
        }
        let g = m.finish([(Role::Logits, &out)]);
        let form = if bf16 { BF16_FORM } else { F32_FORM };
        let dev = Device::guess(&settings).pinned(Pins::all(form));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(names, [want_name], "{rows}x{width}");
        assert_eq!(plan_entries(&plan), [want_entry], "{rows}x{width}");
        let w = rounded(form, &rng.scaled(&[width], false, 0.5));
        let s = Tensor::f32(vec![], form.roundtrip(&[0.75]));
        let tx = rng.scaled(&[rows, width], false, 0.5);
        let tr = rng.scaled(&[rows, width], false, 0.5);
        let ins = [tx.clone(), tr.clone()];
        let want = run(&g, &[w.clone(), s.clone()], 0, &ins).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w.view()).unwrap();
        if sc {
            runner.load(1, s.view()).unwrap();
        }
        let got = runner.run(&[tx.view(), tr.view()]).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 5e-4, "{rows}x{width} {want_name}: off {off:e}");
    }
}
