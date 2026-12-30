//! Lowering and GPU parity tests for fused 4-stream mHC rules.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_kernels as _;
use tessera_metal_mhc as _;

use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{Act, DType, Dim, DimName, EntryKind, Graph, Role, TensorType};
use tessera_interp::{Tensor as InterpTensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Limits, Pins, Platform, Settings, Source, lower};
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
