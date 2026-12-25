//! Parity and edge-case tests for Metal HyperConn post kernels.

use tessera_kernels as _;
use tessera_metal_kernels as _;

use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName, EntryKind, Graph, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Knobs, Pins, Settings, Shape, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Model, Port, Vector, Weights};

const HC: DimName = DimName::named("Hc");

#[derive(Weights)]
struct GainW {
    #[shape(HC * Hidden)]
    gain: Vector,
}

fn metal_settings() -> Option<Settings> {
    runs()
        .into_iter()
        .find(|s| Device::guess(s).platform.backend == "metal")
}

fn post_graph(max_rows: u64, hc: u64, hidden: u64, gated: bool, with_norm: bool) -> Graph {
    let port = |ty| Port {
        role: Role::Logits,
        ty,
    };
    let m = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(HC, hc),
        Dim::fixed(Hidden, hidden),
    ]);
    let gw = with_norm.then(|| tessera_trace::declare::<GainW>(&m));
    let h_ty = TensorType::new([Rows, HC, Hidden], DType::F32);
    let y_ty = TensorType::new([Rows, Hidden], DType::F32);
    let i_ty = TensorType::new([Rows, HC], DType::F32);
    let g_ty = TensorType::new(vec![DimExpr::from(Rows), DimExpr::Const(1)], DType::F32);
    let (hyper, y_eff, inj) = if gated {
        let [hyper, y, inj, y2, gate] = m.entry(
            EntryKind::Forward,
            [
                port(h_ty),
                port(y_ty.clone()),
                port(i_ty),
                port(y_ty),
                port(g_ty),
            ],
        );
        (
            hyper,
            y.add(&y2.mul(&gate.act(Act::Sigmoid).expand(1, Hidden))),
            inj,
        )
    } else {
        let [hyper, y, inj] = m.entry(EntryKind::Forward, [port(h_ty), port(y_ty), port(i_ty)]);
        (hyper, y, inj)
    };
    let y_ex = y_eff
        .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
        .expand(1, HC);
    let i_ex = inj
        .reshape(vec![Rows.into(), HC.into(), 1u64.into()])
        .expand(2, Hidden);
    let post = hyper.add(&y_ex.mul(&i_ex));
    if let Some(gw) = gw {
        let r = post.rms(1e-6).reshape(vec![Rows.into(), HC * Hidden]);
        let hn = r.add(&r.mul_vector(&gw.gain));
        m.finish([(Role::Logits, &hn), (Role::Logits, &post)])
    } else {
        m.finish([(Role::Logits, &post)])
    }
}

fn rand_f32(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * 0.5).collect())
}

fn make_inputs(rows: usize, hc: usize, hidden: usize, gated: bool, rng: &mut Noise) -> Vec<Tensor> {
    let mut ins = vec![
        rand_f32(vec![rows, hc, hidden], rng),
        rand_f32(vec![rows, hidden], rng),
        rand_f32(vec![rows, hc], rng),
    ];
    if gated {
        ins.push(rand_f32(vec![rows, hidden], rng));
        ins.push(rand_f32(vec![rows, 1], rng));
    }
    ins
}

/// Exact CPU reference with overflow-safe RMSNorm.
fn cpu_ref(dims: [usize; 3], ins: &[Tensor], gain: &[f32], eps: f32) -> (Vec<f32>, Vec<f32>) {
    let [rows, hc, hidden] = dims;
    let (hyper, y, inj) = (
        ins[0].floats().unwrap(),
        ins[1].floats().unwrap(),
        ins[2].floats().unwrap(),
    );
    let gated = (ins.len() == 5).then(|| (ins[3].floats().unwrap(), ins[4].floats().unwrap()));
    let (mut hn, mut post) = (
        vec![0.0f32; rows * hc * hidden],
        vec![0.0f32; rows * hc * hidden],
    );
    for r in 0..rows {
        let g_sig = gated.map_or(0.0f32, |(_, g)| 1.0f32 / (1.0f32 + (-g[r]).exp()));
        let y_row = &y[r * hidden..(r + 1) * hidden];
        let y2_row = gated.map(|(y2, _)| &y2[r * hidden..(r + 1) * hidden]);
        for h in 0..hc {
            let (iv, base) = (inj[r * hc + h], (r * hc + h) * hidden);
            let (mut s2, mut amax, mut bad) = (0.0f64, 0.0f32, false);
            for c in 0..hidden {
                let yv = y2_row.map_or(y_row[c], |y2r| y2r[c].mul_add(g_sig, y_row[c]));
                let o = yv.mul_add(iv, hyper[base + c]);
                post[base + c] = o;
                if o.is_finite() {
                    amax = amax.max(o.abs());
                } else {
                    bad = true;
                }
                s2 += (o as f64) * (o as f64);
            }
            let slice = &post[base..base + hidden];
            let inv = if !bad && s2.is_finite() {
                (1.0 / (s2 / hidden as f64 + eps as f64).sqrt()) as f32
            } else if !bad && amax > 0.0 {
                let ia = 1.0 / amax as f64;
                let sc: f64 = slice.iter().map(|&v| (v as f64 * ia).powi(2)).sum();
                (ia / (sc / hidden as f64 + eps as f64 * ia * ia).sqrt()) as f32
            } else {
                1.0 / (slice.iter().map(|&v| v * v).sum::<f32>() / hidden as f32 + eps).sqrt()
            };
            for (c, &v) in slice.iter().enumerate() {
                let rv = v * inv;
                hn[base + c] = rv.mul_add(gain[h * hidden + c], rv);
            }
        }
    }
    (hn, post)
}

fn check_case(
    settings: &Settings,
    rng: &mut Noise,
    dims: [usize; 3],
    flags: [bool; 3],
    knobs: Option<&Knobs>,
    want_threads: Option<usize>,
) {
    let ([rows, hc, hidden], [gated, with_norm, bf16]) = (dims, flags);
    let g = post_graph(
        rows.max(64) as u64,
        hc as u64,
        hidden as u64,
        gated,
        with_norm,
    );
    let form = if bf16 { BF16_FORM } else { F32_FORM };
    let mut dev = Device::guess(settings).pinned(Pins::all(form));
    if let Some(k) = knobs {
        dev.set_knobs(k);
    }
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
    assert_eq!(plan.steps.len(), 1, "{dims:?} {flags:?}");
    let step = &plan.steps[0];
    let Shape::Grid { threads, .. } = step.kernel.launches(step)[0].shape else {
        panic!("grid");
    };
    if let Some(wt) = want_threads {
        assert_eq!(threads, wt, "{dims:?} {flags:?}");
    }
    let fast = hidden.is_multiple_of(8) && hidden <= threads * 8;
    let want = match (with_norm, fast, hidden.is_multiple_of(4), gated) {
        (false, _, _, true) => "mhcp_post_gated",
        (true, true, _, true) => "mhcp_post_norm_gated",
        (true, true, _, false) => "mhcp_post_norm_plain",
        (true, false, true, true) => "mhcp_post_norm_vec4_gated",
        (true, false, true, false) => "mhcp_post_norm_vec4_plain",
        (true, false, false, true) => "mhcp_post_norm_scalar_gated",
        (true, false, false, false) => "mhcp_post_norm_scalar_plain",
        (false, _, _, false) => unreachable!(),
    };
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("fixed");
    };
    assert_eq!(entry, want, "{dims:?} {flags:?}");
    let ins = make_inputs(rows, hc, hidden, gated, rng);
    let weights = if with_norm {
        let w = rand_f32(vec![hc * hidden], rng);
        vec![Tensor::f32(
            w.shape.clone(),
            form.roundtrip(w.floats().unwrap()),
        )]
    } else {
        vec![]
    };
    let want = run(&g, &weights, 0, &ins).unwrap();
    let mut runner = open(plan, settings).unwrap();
    if let Some(w) = weights.first() {
        runner.load(0, w.view()).unwrap();
    }
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap();
    for (idx, (gt, wt)) in got.iter().zip(&want).enumerate() {
        let off = max_abs_diff(gt.floats().unwrap(), wt.floats().unwrap());
        assert!(off < 5e-4, "out[{idx}] {dims:?} {flags:?}: {off:e}");
    }
}

fn check_edge_case(settings: &Settings, rows: usize, hidden: usize, gated: bool) {
    let hc = 4usize;
    let g = post_graph(rows.max(64) as u64, hc as u64, hidden as u64, gated, true);
    let dev = Device::guess(settings).pinned(Pins::all(F32_FORM));
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
    let mut hyper = vec![0.0f32; rows * hc * hidden];
    for c in 0..hidden {
        hyper[c] = if c % 2 == 0 { 1e25 } else { -1e25 };
        hyper[hidden + c] = ((c % 7) as f32 - 3.0) * 0.5;
        hyper[2 * hidden + c] = 1.0;
        hyper[3 * hidden + c] = 1.0;
    }
    hyper[2 * hidden + 3] = f32::NAN;
    hyper[3 * hidden + 5] = f32::INFINITY;
    if rows > 1 {
        hyper[hc * hidden..hc * hidden + hidden].fill(1e-25);
    }
    let mut ins = vec![
        Tensor::f32(vec![rows, hc, hidden], hyper),
        Tensor::f32(vec![rows, hidden], vec![0.0; rows * hidden]),
        Tensor::f32(vec![rows, hc], vec![1.0; rows * hc]),
    ];
    if gated {
        ins.push(Tensor::f32(vec![rows, hidden], vec![0.0; rows * hidden]));
        ins.push(Tensor::f32(vec![rows, 1], vec![0.0; rows]));
    }
    let gain = vec![0.25f32; hc * hidden];
    let mut runner = open(plan, settings).unwrap();
    runner
        .load(0, Tensor::f32(vec![hc * hidden], gain.clone()).view())
        .unwrap();
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap();
    let (hn, post) = (got[0].floats().unwrap(), got[1].floats().unwrap());
    let (ref_hn, ref_post) = cpu_ref([rows, hc, hidden], &ins, &gain, 1e-6);
    assert!(hn[..hidden].iter().all(|v| v.is_finite()));
    assert!(max_abs_diff(&hn[..2 * hidden], &ref_hn[..2 * hidden]) < 1e-4);
    assert!(hn[2 * hidden..3 * hidden].iter().all(|v| v.is_nan()));
    assert!(hn[3 * hidden + 5].is_nan());
    assert!(
        (0..hidden)
            .filter(|&c| c != 5)
            .all(|c| hn[3 * hidden + c] == 0.0)
    );
    assert!(post[2 * hidden + 3].is_nan() && post[3 * hidden + 5].is_infinite());
    assert_eq!(&post[..2 * hidden], &ref_post[..2 * hidden]);
}

#[test]
fn hc_post_parity() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut rng = Noise(0x5a17_c0de);
    for &(dims, flags, want_threads) in &[
        ([1, 4, 2048], [false, true, true], 256),
        ([1, 4, 2048], [true, true, true], 256),
        ([2, 4, 2048], [false, true, false], 256),
        ([3, 4, 131], [true, true, false], 160),
        ([2, 4, 2048], [true, false, false], 256),
        ([3, 4, 131], [true, false, false], 256),
        ([32, 4, 2048], [true, true, true], 256),
        ([64, 4, 2048], [false, true, true], 256),
        ([64, 4, 2048], [true, true, true], 256),
        ([64, 2, 2048], [true, true, false], 256),
        ([64, 3, 256], [true, true, false], 32),
        ([4, 4, 1024], [true, true, true], 128),
        ([64, 8, 2048], [true, true, true], 256),
        ([64, 20, 256], [true, true, true], 32),
        ([1, 4, 4096], [true, true, true], 512),
        ([32, 4, 4096], [true, true, true], 512),
        ([64, 4, 4096], [true, true, true], 256),
        ([1, 4, 5120], [true, true, true], 512),
        ([64, 4, 5120], [true, true, true], 256),
        ([64, 4, 8192], [true, true, true], 256),
        ([64, 4, 131], [true, true, true], 160),
        ([1, 4, 2052], [true, true, true], 512),
        ([64, 4, 2052], [true, true, true], 256),
    ] {
        check_case(&settings, &mut rng, dims, flags, None, Some(want_threads));
    }
    let mut k1 = Knobs::default();
    k1.set("metal_hc_post_norm:warps", 1).unwrap();
    check_case(
        &settings,
        &mut rng,
        [2, 4, 512],
        [true, true, true],
        Some(&k1),
        Some(32),
    );
    let mut k2 = Knobs::default();
    k2.set("metal_hc_post_norm:warps", 8).unwrap();
    check_case(
        &settings,
        &mut rng,
        [4, 4, 4096],
        [true, true, true],
        Some(&k2),
        Some(256),
    );
    let mut k3 = Knobs::default();
    k3.set("metal_hc_post_norm:wide_max_rows", 0).unwrap();
    check_case(
        &settings,
        &mut rng,
        [1, 4, 4096],
        [true, true, true],
        Some(&k3),
        Some(256),
    );
}

#[test]
fn hc_post_large() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let (mut rng, rows, hc, hidden) = (Noise(0x8192_beef), 8192usize, 4usize, 2048usize);
    let dev = Device::guess(&settings).pinned(Pins::all(BF16_FORM));
    for gated in [false, true] {
        let g = post_graph(rows as u64, hc as u64, hidden as u64, gated, true);
        let ins = make_inputs(rows, hc, hidden, gated, &mut rng);
        let w = rand_f32(vec![hc * hidden], &mut rng);
        let w = Tensor::f32(w.shape.clone(), BF16_FORM.roundtrip(w.floats().unwrap()));
        let mut r_big = open(
            lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap(),
            &settings,
        )
        .unwrap();
        r_big.load(0, w.view()).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let big = r_big.run(&views).unwrap();
        let (ref_hn, ref_post) = cpu_ref([rows, hc, hidden], &ins, w.floats().unwrap(), 1e-6);
        assert!(max_abs_diff(big[0].floats().unwrap(), &ref_hn) < 1e-5);
        assert!(max_abs_diff(big[1].floats().unwrap(), &ref_post) < 1e-6);
        let slice_ins = |n: usize| -> Vec<Tensor> {
            ins.iter()
                .map(|t| {
                    let mut sh = t.shape.clone();
                    sh[0] = n;
                    Tensor::f32(
                        sh.clone(),
                        t.floats().unwrap()[..sh.iter().product::<usize>()].to_vec(),
                    )
                })
                .collect()
        };
        let mut r_one = open(lower(&g, 0, &[(Rows, 1)], &dev).unwrap(), &settings).unwrap();
        r_one.load(0, w.view()).unwrap();
        let ins1 = slice_ins(1);
        let v1: Vec<_> = ins1.iter().map(Tensor::view).collect();
        let one = r_one.run(&v1).unwrap();
        assert_eq!(
            one[0].floats().unwrap(),
            &big[0].floats().unwrap()[..hc * hidden]
        );
        assert_eq!(
            one[1].floats().unwrap(),
            &big[1].floats().unwrap()[..hc * hidden]
        );
        let mut r_mid = open(lower(&g, 0, &[(Rows, 64)], &dev).unwrap(), &settings).unwrap();
        r_mid.load(0, w.view()).unwrap();
        let ins64 = slice_ins(64);
        let v64: Vec<_> = ins64.iter().map(Tensor::view).collect();
        let mid = r_mid.run(&v64).unwrap();
        assert_eq!(
            mid[0].floats().unwrap(),
            &big[0].floats().unwrap()[..64 * hc * hidden]
        );
        assert_eq!(
            mid[1].floats().unwrap(),
            &big[1].floats().unwrap()[..64 * hc * hidden]
        );
    }
}

#[test]
fn hc_post_edges() {
    let Some(settings) = metal_settings() else {
        return;
    };
    for &(rows, hidden, gated) in &[
        (2, 256, true),
        (1, 2048, false),
        (64, 2048, false),
        (64, 2048, true),
        (1, 4096, true),
        (64, 4096, true),
        (1, 5120, true),
        (64, 5120, true),
        (64, 8192, true),
        (64, 131, true),
    ] {
        check_edge_case(&settings, rows, hidden, gated);
    }
}
