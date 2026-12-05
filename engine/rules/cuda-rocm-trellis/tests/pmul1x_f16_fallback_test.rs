//! CUDA selection and parity: `pmul1x`, `pmul1x-f16`, half widths.

mod common;

use common::{PickedCase, cuda_runs, gpu_platform, layer_scope, probe_platform, sm120};
use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, Node, NodeId, Op, PathSeg, Region, Row, Select, Stage,
    TensorType,
};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{Weight, named};
use tessera_lower::{
    Compute, Device, Knobs, Pick, Pins, Plan, Platform, Recipe, Settings, Source, lower,
};
use tessera_mem::trellis::{Codebook, form_for_half, packed};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::graphs::{linear, picked_trellis, turned};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const DIMS: [usize; 4] = [8, 4, 256, 256];
const INP: usize = DIMS[2];
const OUT: usize = DIMS[3];

fn cuda_sm120() -> Platform {
    sm120("cuda sm_120", 188, 1792e9)
}

fn rocm_gfx942() -> Platform {
    let ids = ["rocm", "gfx942", "rocm gfx942"];
    gpu_platform(ids, 304, 5300e9, [64 * 1024, 64 * 1024], false)
}

fn check_cuda_select(
    g: &tessera_graph::Graph,
    fnames: &[&str],
    rows: u64,
    rule: &str,
    prefix: &str,
    need_fp16: bool,
) {
    let cuda = cuda_sm120();
    for fname in fnames {
        let form = named(fname).unwrap();
        let dev = Device::default()
            .on(cuda.clone())
            .with_compute(Compute::Bf16)
            .pinned(Pins::default().pin("w", form));
        let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .rfind(|s| s.rule == rule)
            .unwrap_or_else(|| panic!("{fname} rows={rows} missed {rule}"));
        let Source::Fixed { text, entry } = step.kernel.source() else {
            panic!("{fname}: expected fixed kernel");
        };
        assert!(entry.starts_with(prefix), "{fname}: got {entry}");
        let fp16 = text[Backend::Cuda].contains("#define DTR_FORCE_FP16 1");
        assert_eq!(fp16, need_fp16, "{fname} rows={rows} DTR_FORCE_FP16");
    }
}
fn assert_declined(tag: &str, plan: &Plan, rules: &[&str], prefix: &str) {
    for step in &plan.steps {
        for rule in rules {
            assert_ne!(step.rule, *rule, "{tag} hit {rule}");
        }
        if let Source::Fixed { entry, .. } = step.kernel.source() {
            assert!(!entry.starts_with(prefix), "{tag} hit {entry}");
        }
    }
}

fn check_rocm_fallback(g: &tessera_graph::Graph, fnames: &[&str], rules: &[&str], prefix: &str) {
    let rocm = rocm_gfx942();
    for fname in fnames {
        let form = named(fname).unwrap();
        let dev = Device::default()
            .on(rocm.clone())
            .pinned(Pins::default().pin("w", form));
        let plan = lower(g, 0, &[(Rows, 1)], &dev).unwrap();
        assert_declined(&format!("rocm {fname}"), &plan, rules, prefix);
    }
}

fn check_cuda_exact_declined(g: &tessera_graph::Graph, fnames: &[&str], rows: u64) {
    let cuda = cuda_sm120();
    for fname in fnames {
        let form = named(fname).unwrap();
        let dev = Device::default()
            .on(cuda.clone())
            .with_compute(Compute::Exact)
            .pinned(Pins::default().pin("w", form));
        let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
        let tag = format!("exact {fname} rows={rows}");
        assert_declined(&tag, &plan, &["trellis_mma"], "dtr_");
    }
}

/// `x` times `w` transposed. `dims` is rows, in, out.
fn ref_matmul(x: &[f32], w: &[f32], dims: [usize; 3]) -> Vec<f32> {
    let [m, inp, out] = dims;
    let mut want = vec![0.0f32; m * out];
    for r in 0..m {
        for c in 0..out {
            let mut acc = 0.0f32;
            for i in 0..inp {
                acc += x[r * inp + i] * w[c * inp + i];
            }
            want[r * out + c] = acc;
        }
    }
    want
}

fn make_dense_weight(
    dims: [usize; 2],
    k2: u32,
    book: Codebook,
    next: impl FnMut() -> u8,
) -> (&'static dyn tessera_lower::form::Load, Vec<f32>, Weight) {
    let [inp, out] = dims;
    let form = form_for_half(k2, book).unwrap();
    let load = named(form.name()).unwrap();
    let mut codes = vec![0u8; inp * out * k2 as usize / 16];
    codes.fill_with(next);
    let bytes = packed(inp, out, 1, &codes);
    let w_f32 = form.unpack_all(&bytes);
    (load, w_f32, Weight::Packed(load, bytes))
}

#[test]
fn dense_pmul1x_cuda_select() {
    let g = linear(&[Dim::bounded(Rows, 64)], 256, 256);
    let fnames = [
        "trellis_k1p5_pmul1x_f16",
        "trellis_k2_pmul1x_f16",
        "trellis_k2p5_pmul1x_f16",
        "trellis_k3_pmul1x_f16",
        "trellis_k4_pmul1x_f16",
        "trellis_k1p5_pmcgx",
        "trellis_k2p5_pmcgx",
        "trellis_k1p5_pmul1x",
        "trellis_k2p5_pmul1x",
    ];
    check_cuda_select(&g, &fnames, 4, "trellis_mma", "dtr_k2_gen", false);
    check_cuda_select(&g, &fnames, 32, "trellis_mma", "dtr_pre_pm", true);
    let whole = ["trellis_k3_pmul1x", "trellis_k4_pmul1x"];
    check_cuda_select(&g, &whole, 32, "trellis_mma", "dtr_pre_gen4_k", false);
    check_cuda_exact_declined(&g, &fnames, 4);
    check_cuda_exact_declined(&g, &fnames, 32);
    check_rocm_fallback(&g, &fnames, &["trellis_mma", "trellis_turned"], "rocm_");
}

#[test]
fn picked_pmul1x_cuda_select() {
    let g = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    let fnames = [
        "trellis_k1p5_pmul1x_f16",
        "trellis_k2_pmul1x_f16",
        "trellis_k2p5_pmul1x_f16",
        "trellis_k3_pmul1x_f16",
        "trellis_k4_pmul1x_f16",
        "trellis_mix_pmul1x_f16",
        "trellis_k1p5_pmcgx",
        "trellis_k2p5_pmcgx",
    ];
    check_cuda_select(&g, &fnames, 1, "picked_trellis", "ptr_k2_gen", false);
    check_cuda_select(&g, &fnames, 128, "picked_trellis", "ptr_pf", false);
    check_cuda_select(&g, &fnames, 512, "picked_trellis_prefill", "ptr_pre", true);
    check_rocm_fallback(
        &g,
        &fnames,
        &["picked_trellis", "picked_trellis_prefill"],
        "rocm_",
    );
}

#[test]
fn half_width_codegen_parity() {
    let g = linear(&[Dim::bounded(Rows, 16)], 128, 128);
    let mut draws = Noise(17);
    let x = Tensor::f32(vec![4, 128], (0..4 * 128).map(|_| draws.draw()).collect());
    let native = Settings {
        backend: Pick::Cpu,
        ..host()
    };
    for (k2, book) in [
        (3u32, Codebook::Pmcgx),
        (5, Codebook::Pmcgx),
        (3, Codebook::Pmul1xF16),
        (5, Codebook::Pmul1xF16),
    ] {
        let form = form_for_half(k2, book).unwrap();
        let mut s = 13u32 + k2 * 31;
        let (load, w_f32, weight) = make_dense_weight([128, 128], k2, book, || {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (s >> 16) as u8
        });
        let want = ref_matmul(x.floats().unwrap(), &w_f32, [4, 128, 128]);
        assert!(want.iter().all(|v| v.is_finite()));
        for target in runs().into_iter().chain([native.clone()]) {
            let mut dev = Device::guess(&target)
                .with_compute(Compute::Exact)
                .pinned(Pins::default().pin("w", load));
            // Keep coded weights on host instead of widening.
            if dev.platform.backend == Platform::HOST {
                dev.platform.host_memory = 0;
            }
            let plan = lower(&g, 0, &[(Rows, 4)], &dev).unwrap();
            assert_eq!(plan.weights[0].slot.form.name(), form.name());
            let mut runner = open(plan, &target).unwrap();
            runner.load_weight(0, &weight).unwrap();
            let got = runner
                .run(&[x.view()])
                .unwrap()
                .remove(0)
                .floats()
                .unwrap()
                .to_vec();
            assert_eq!(got.len(), want.len());
            assert!(
                got.iter().all(|v| v.is_finite()),
                "{} {:?}: non-finite",
                form.name(),
                target.backend
            );
            let off = max_abs_diff(&got, &want);
            let cos = cosine_f32(&got, &want);
            let (max_off, min_cos) = if target.gpu() == Some(Backend::Cuda) {
                (2e-2, 0.9999)
            } else {
                (1e-4, 0.999999)
            };
            assert!(
                off < max_off,
                "{} {:?}: off={off:e}",
                form.name(),
                target.backend
            );
            assert!(
                cos > min_cos,
                "{} {:?}: cos={cos}",
                form.name(),
                target.backend
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_dense_check(
    target: &Settings,
    g: &tessera_graph::Graph,
    load: &'static dyn tessera_lower::form::Load,
    weight: &Weight,
    w_f32: &[f32],
    x_data: Vec<f32>,
    m: usize,
    inp: usize,
    out: usize,
    compute: Compute,
    want_mma: bool,
    max_off: f32,
    min_cos: f32,
) {
    let want = ref_matmul(&x_data, w_f32, [m, inp, out]);
    let x = Tensor::f32(vec![m, inp], x_data);
    let dev = Device::guess(target)
        .with_compute(compute)
        .pinned(Pins::default().pin("w", load));
    let plan = lower(g, 0, &[(Rows, m as u64)], &dev).unwrap();
    let hit_mma = plan.steps.iter().any(|s| s.rule == "trellis_mma");
    assert_eq!(hit_mma, want_mma, "{} m={m} mma={hit_mma}", load.name());
    let mut runner = open(plan, target).unwrap();
    runner.load_weight(0, weight).unwrap();
    let got = runner
        .run(&[x.view()])
        .unwrap()
        .remove(0)
        .floats()
        .unwrap()
        .to_vec();
    assert!(
        got.iter().all(|v| v.is_finite()),
        "{} m={m}: inf/nan",
        load.name()
    );
    let off = max_abs_diff(&got, &want);
    let cos = cosine_f32(&got, &want);
    assert!(off < max_off, "{} m={m}: off={off:e}", load.name());
    assert!(cos > min_cos, "{} m={m}: cos={cos}", load.name());
}
#[test]
fn dense_pmul1x_exact_overflow() {
    let Some(target) = cuda_runs() else {
        return;
    };
    let g = linear(&[Dim::bounded(Rows, 64)], 128, 128);
    let mut draws = Noise(0xE1AC_7001);
    for (k2, book) in [(3u32, Codebook::Pmul1xF16), (5, Codebook::Pmcgx)] {
        let next = || draws.word() as u8;
        let (load, w_f32, weight) = make_dense_weight([128, 128], k2, book, next);
        for m in [4usize, 32] {
            let mut x_data: Vec<f32> = (0..m * 128).map(|_| draws.draw()).collect();
            x_data[0] = 65536.0;
            run_dense_check(
                &target,
                &g,
                load,
                &weight,
                &w_f32,
                x_data,
                m,
                128,
                128,
                Compute::Exact,
                false,
                2e-1,
                0.999999,
            );
        }
    }
}

#[test]
fn dense_pmul1x_cuda_parity() {
    let Some(target) = cuda_runs() else {
        return;
    };
    let g = linear(&[Dim::bounded(Rows, 64)], INP as u64, OUT as u64);
    let mut draws = Noise(0x5A17_004B);
    let cases = [
        (3u32, Codebook::Pmul1xF16),
        (4, Codebook::Pmul1xF16),
        (5, Codebook::Pmul1xF16),
        (6, Codebook::Pmul1xF16),
        (8, Codebook::Pmul1xF16),
        (3, Codebook::Pmcgx),
        (5, Codebook::Pmcgx),
        (3, Codebook::Pmul1x),
        (4, Codebook::Pmul1x),
        (5, Codebook::Pmul1x),
        (8, Codebook::Pmul1x),
    ];
    for (k2, book) in cases {
        let next = || draws.word() as u8;
        let (load, w_f32, weight) = make_dense_weight([INP, OUT], k2, book, next);
        for m in [4usize, 32, 37] {
            let x_data: Vec<f32> = (0..m * INP).map(|_| draws.draw() * 0.5).collect();
            // Prefill rows of E4M3 whole widths run on FP8 activations.
            let fp8 = book == Codebook::Pmul1x && k2 % 2 == 0 && m > 4;
            let (max_off, min_cos) = if fp8 { (1.0, 0.998) } else { (5e-2, 0.9999) };
            run_dense_check(
                &target,
                &g,
                load,
                &weight,
                &w_f32,
                x_data,
                m,
                INP,
                OUT,
                Compute::Bf16,
                true,
                max_off,
                min_cos,
            );
        }
    }
}
#[test]
fn picked_pmul1x_cuda_parity() {
    let Some(target) = cuda_runs() else {
        return;
    };
    let mut rng = Noise(0xC0DA_4B01);
    let mix_w = [2u32, 4, 3, 2, 4, 3, 2, 3];
    let cases: [(&str, Option<&[u32]>); 7] = [
        ("trellis_k1p5_pmul1x_f16", None),
        ("trellis_k2_pmul1x_f16", None),
        ("trellis_k2p5_pmul1x_f16", None),
        ("trellis_k4_pmul1x_f16", None),
        ("trellis_k1p5_pmcgx", None),
        ("trellis_k2p5_pmcgx", None),
        ("trellis_mix_pmul1x_f16", Some(&mix_w[..])),
    ];
    for (fname, widths) in cases {
        let case = PickedCase {
            widths,
            ..PickedCase::plain(DIMS, fname)
        };
        let (g, fix) = (case.graph(), case.fixture(&mut rng));
        for (m, want_rule) in [(4usize, "picked_trellis"), (37, "picked_trellis")] {
            let inputs = case.inputs(m, None, &mut rng);
            let wf = fix.want(&g, &inputs);
            let dev = Device::guess(&target)
                .with_compute(Compute::Bf16)
                .pinned(Pins::default().pin("w", fix.form));
            let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
            assert!(
                plan.steps.iter().any(|s| s.rule == want_rule),
                "{fname} m={m} missed {want_rule}"
            );
            let gf = fix.run(plan, &target, &inputs);
            assert!(
                gf.iter().all(|v| v.is_finite()),
                "{fname} m={m}: non-finite"
            );
            let off = max_abs_diff(&gf, &wf);
            let cos = cosine_f32(&gf, &wf);
            assert!(off < 5e-2, "{fname} m={m}: off={off:e}");
            assert!(cos > 0.9999, "{fname} m={m}: cos={cos}");
        }
    }
}

fn check_picked_prefill(bm: u64) {
    let Some(target) = cuda_runs() else {
        return;
    };
    let Some(platform) = probe_platform(&target) else {
        return;
    };
    if platform.row.as_ref().and_then(|r| r.mxfp8_tile).is_none() {
        return;
    }
    let mut rng = Noise(0xC0DA_4B02 + bm);
    let m = 73usize;
    let mix_w = [2u32, 4, 3, 2, 4, 3, 2, 3];
    // FP8 activations: E4M3 whole widths run on MXFP8 tiles.
    let (f16, fp8) = ((5e-2, 0.9999), (0.15, 0.998));
    type Case<'a> = (&'a str, Option<&'a [u32]>, (f32, f32));
    let cases: [Case<'_>; 7] = [
        ("trellis_k1p5_pmul1x_f16", None, f16),
        ("trellis_k4_pmul1x_f16", None, f16),
        ("trellis_k2p5_pmcgx", None, f16),
        ("trellis_mix_pmul1x_f16", Some(&mix_w[..]), f16),
        ("trellis_k1p5_pmul1x", None, f16),
        ("trellis_k4_pmul1x", None, fp8),
        ("trellis_mix_pmul1x", Some(&mix_w[..]), fp8),
    ];
    for (fname, widths, (max_off, min_cos)) in cases {
        let case = PickedCase {
            widths,
            ..PickedCase::plain(DIMS, fname)
        };
        let (g, fix) = (case.graph(), case.fixture(&mut rng));
        let inputs = case.inputs(m, None, &mut rng);
        let wf = fix.want(&g, &inputs);
        let mut shape = Knobs::default();
        shape.set("picked_trellis:pre_bm", bm).unwrap();
        let recipe = Recipe {
            pins: Pins::default().pin("w", fix.form),
            compute: Compute::Bf16,
            shape,
            favor: Some("picked_trellis_prefill".into()),
            require_favored: true,
            ..Recipe::default()
        };
        let dev = Device::default().on(platform.clone()).with(&recipe);
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        let rules: Vec<&str> = plan.steps.iter().map(|s| s.rule).collect();
        assert!(
            rules.contains(&"picked_trellis_prefill"),
            "{fname} bm={bm} m={m} missed picked_trellis_prefill: {rules:?}"
        );
        let gf = fix.run(plan, &target, &inputs);
        assert!(
            gf.iter().all(|v| v.is_finite()),
            "{fname} bm={bm}: non-finite"
        );
        let off = max_abs_diff(&gf, &wf);
        let cos = cosine_f32(&gf, &wf);
        assert!(off < max_off, "{fname} bm={bm} m={m}: off={off:e}");
        assert!(cos > min_cos, "{fname} bm={bm} m={m}: cos={cos}");
    }
}

#[test]
fn picked_pmul1x_pre8_parity() {
    check_picked_prefill(64);
}

#[test]
fn picked_pmul1x_pre16_parity() {
    check_picked_prefill(128);
}

#[test]
fn rotated_scoped_exact_declined() {
    let mut g = turned(&[Dim::bounded(Rows, 64)]);
    let i = g.nodes.iter().position(|n| n.op == Op::Matmul).unwrap() as u32;
    let (a, b) = (NodeId(i), NodeId(i + 1));
    g.regions.push(Region {
        kind: Composite::Layer,
        start: a,
        end: b,
        inputs: g.reads(a, b),
        outputs: vec![a],
    });
    let cuda = cuda_sm120();
    let recipe = Recipe {
        compute: Compute::Bf16,
        scoped: vec![layer_scope(Compute::Exact)],
        pins: Pins::default().pin("w", named("trellis_k2p5_pmul1x_f16").unwrap()),
        favor: Some("trellis_mma".into()),
        ..Recipe::default()
    };
    let dev = Device::default().on(cuda).with(&recipe);
    for m in [4u64, 32] {
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let tag = format!("scoped exact rotated m={m}");
        assert_declined(&tag, &plan, &["trellis_mma"], "dtr_");
    }
}

#[test]
fn picked_pmul1x_exact_declined() {
    let g = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    let cuda = cuda_sm120();
    let dev = Device::default()
        .on(cuda)
        .with_compute(Compute::Exact)
        .pinned(Pins::default().pin("w", named("trellis_k2p5_pmul1x_f16").unwrap()));
    for m in [1u64, 37, 512] {
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let rules = ["picked_trellis", "picked_trellis_prefill"];
        assert_declined(&format!("exact picked m={m}"), &plan, &rules, "ptr_");
    }
}

fn fused_moe_prefill_graph() -> tessera_graph::Graph {
    let mut g = picked_trellis([8, 4, 128, 128], true, true, 0);
    let up_out = g.entries[0].outputs[0].node;
    let ty = g.nodes[up_out.0 as usize].ty.clone();
    let orig_n = g.nodes.len();
    let w_gate = g.weights.len() as u32;
    for i in 0..3 {
        let mut w = g.weights[i].clone();
        w.path.push(PathSeg::Field("gate".into()));
        g.weights.push(w);
    }
    let mut remap = vec![NodeId(0); orig_n];
    for i in 0..orig_n {
        let n = g.nodes[i].clone();
        if matches!(n.op, Op::Input { .. }) {
            remap[i] = NodeId(i as u32);
        } else {
            let op = match n.op {
                Op::Weight(k) => Op::Weight(k + w_gate),
                other => other,
            };
            let args = n.args.iter().map(|a| remap[a.0 as usize]).collect();
            let id = NodeId(g.nodes.len() as u32);
            g.nodes.push(Node {
                op,
                args,
                ty: n.ty,
                numerics: None,
            });
            remap[i] = id;
        }
    }
    let mut emit = |op, args, out_ty| {
        let id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op,
            args,
            ty: out_ty,
            numerics: None,
        });
        id
    };
    let gate_silu = emit(
        Op::Row(Row(vec![Stage::Act(Act::Silu)])),
        vec![remap[orig_n - 1]],
        ty.clone(),
    );
    let gated = emit(
        Op::Row(Row(vec![Stage::Mul])),
        vec![gate_silu, up_out],
        ty.clone(),
    );
    let w_down = g.weights.len() as u32;
    let mut dw = Vec::new();
    for i in 0..3u32 {
        let mut w = g.weights[i as usize].clone();
        w.path.push(PathSeg::Field("down".into()));
        let wty = w.ty.clone();
        g.weights.push(w);
        dw.push(emit(Op::Weight(w_down + i), vec![], wty));
    }
    let (r, tk, d) = (DimExpr::from(Rows), DimExpr::Const(4), DimExpr::Const(128));
    let wt = TensorType::new(
        vec![r.clone(), tk.clone(), d.clone(), d.clone()],
        DType::F32,
    );
    let st = TensorType::new(vec![r, tk, d], DType::F32);
    let wp = emit(Op::Select(Select::Gather), vec![dw[0], NodeId(1)], wt);
    let sup = emit(
        Op::Select(Select::Gather),
        vec![dw[1], NodeId(1)],
        st.clone(),
    );
    let svp = emit(Op::Select(Select::Gather), vec![dw[2], NodeId(1)], st);
    let sc = emit(Op::Row(Row(vec![Stage::Mul])), vec![gated, sup], ty.clone());
    let ht = emit(
        Op::Row(Row(vec![Stage::Hadamard { block: 128 }])),
        vec![sc],
        ty.clone(),
    );
    let mm = emit(Op::Matmul, vec![ht, wp], ty.clone());
    let yh = emit(
        Op::Row(Row(vec![Stage::Hadamard { block: 128 }])),
        vec![mm],
        ty.clone(),
    );
    let down_out = emit(Op::Row(Row(vec![Stage::Mul])), vec![yh, svp], ty);
    g.entries[0].outputs[0].node = down_out;
    g
}

#[test]
fn picked_prepack_abi_separation() {
    let cuda = cuda_sm120();
    let mx8_form = named("trellis_k3_pmcgx").unwrap();
    let f16_form = named("trellis_k2p5_pmul1x_f16").unwrap();
    let single = picked_trellis([8, 4, 128, 128], true, true, 0);
    let entries_of = |g: &tessera_graph::Graph, pins: Pins| -> Vec<String> {
        let recipe = Recipe {
            pins,
            compute: Compute::Bf16,
            favor: Some("picked_trellis_prefill".into()),
            require_favored: true,
            ..Recipe::default()
        };
        let dev = Device::default().on(cuda.clone()).with(&recipe);
        lower(g, 0, &[(Rows, 512)], &dev)
            .unwrap()
            .steps
            .into_iter()
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { entry, .. } => Some(entry.to_string()),
                _ => None,
            })
            .collect()
    };
    let e_mx8 = entries_of(&single, Pins::default().pin("w", mx8_form));
    let e_f16 = entries_of(&single, Pins::default().pin("w", f16_form));
    assert!(e_mx8.iter().any(|e| e == "ptr_prep"), "{e_mx8:?}");
    assert!(e_f16.iter().any(|e| e == "ptr_prep_f16"), "{e_f16:?}");
    assert!(!e_f16.iter().any(|e| e == "ptr_prep"), "{e_f16:?}");

    let fused = fused_moe_prefill_graph();
    let mx8_fused = entries_of(
        &fused,
        Pins::default()
            .pin("w", mx8_form)
            .pin("w.gate", mx8_form)
            .pin("w.down", mx8_form),
    );
    let mix_fused = entries_of(
        &fused,
        Pins::default()
            .pin("w", mx8_form)
            .pin("w.gate", f16_form)
            .pin("w.down", mx8_form),
    );
    assert!(mx8_fused.iter().any(|e| e == "ptr_prep2"), "{mx8_fused:?}");
    assert!(
        mix_fused.iter().any(|e| e == "ptr_prep2_f16"),
        "{mix_fused:?}"
    );
    assert!(!mix_fused.iter().any(|e| e == "ptr_prep2"), "{mix_fused:?}");
    assert!(
        !mix_fused
            .iter()
            .any(|e| e == "ptr_pre8_t" || e == "ptr_pre16_t"),
        "mixed fused chain must not reuse legacy MX8 entry: {mix_fused:?}"
    );
    assert_eq!(
        mix_fused
            .iter()
            .filter(|e| e.ends_with("_k2") || e.ends_with("_f16"))
            .count(),
        4,
        "prep2_f16 + all 3 mixed-format consumers must use FP16 entries: {mix_fused:?}"
    );
}

#[test]
fn dense_prepack_abi_separation() {
    let cuda = cuda_sm120();
    let mx8_form = named("trellis_k3_pmcgx").unwrap();
    let f16_form = named("trellis_k2p5_pmul1x_f16").unwrap();
    let plain = linear(&[Dim::bounded(Rows, 64)], 256, 256);

    // RmsNorm + paired Matmuls triggers fused dense prep (`dtr_prep_fused` vs `dtr_prep_fused_f16`).
    let mut rms_mm = linear(&[Dim::bounded(Rows, 64)], 512, 256);
    let old_mm = rms_mm.nodes.pop().unwrap();
    let [x_id, w_id] = [old_mm.args[0], old_mm.args[1]];
    let x_ty = rms_mm.nodes[x_id.0 as usize].ty.clone();
    let w_ty = rms_mm.nodes[w_id.0 as usize].ty.clone();
    let nw_ty = TensorType::new(vec![x_ty.shape.0[1].clone()], DType::F32);
    let nw_idx = rms_mm.weights.len() as u32;
    rms_mm.weights.push(tessera_graph::Weight {
        path: vec![PathSeg::Field("nw".into())],
        ty: nw_ty.clone(),
    });
    let nw = NodeId(rms_mm.nodes.len() as u32);
    rms_mm.nodes.push(Node {
        op: Op::Weight(nw_idx),
        args: Vec::new(),
        ty: nw_ty,
        numerics: None,
    });
    let w2_idx = rms_mm.weights.len() as u32;
    rms_mm.weights.push(tessera_graph::Weight {
        path: vec![PathSeg::Field("w2".into())],
        ty: w_ty.clone(),
    });
    let w2 = NodeId(rms_mm.nodes.len() as u32);
    rms_mm.nodes.push(Node {
        op: Op::Weight(w2_idx),
        args: Vec::new(),
        ty: w_ty,
        numerics: None,
    });
    let normed = NodeId(rms_mm.nodes.len() as u32);
    rms_mm.nodes.push(Node {
        op: Op::Row(Row(vec![Stage::RmsNorm { eps: 1e-6 }])),
        args: vec![x_id, nw],
        ty: x_ty,
        numerics: None,
    });
    let mm1 = NodeId(rms_mm.nodes.len() as u32);
    rms_mm.nodes.push(Node {
        op: Op::Matmul,
        args: vec![normed, w_id],
        ty: old_mm.ty.clone(),
        numerics: None,
    });
    let mm2 = NodeId(rms_mm.nodes.len() as u32);
    rms_mm.nodes.push(Node {
        op: Op::Matmul,
        args: vec![normed, w2],
        ty: old_mm.ty.clone(),
        numerics: None,
    });
    let sum = NodeId(rms_mm.nodes.len() as u32);
    rms_mm.nodes.push(Node {
        op: Op::Row(Row(vec![Stage::Add])),
        args: vec![mm1, mm2],
        ty: old_mm.ty,
        numerics: None,
    });
    rms_mm.entries[0].outputs[0].node = sum;

    let entries = |g: &tessera_graph::Graph, pins: Pins| -> Vec<(String, bool)> {
        let dev = Device::default()
            .on(cuda.clone())
            .with_compute(Compute::Bf16)
            .pinned(pins);
        lower(g, 0, &[(Rows, 48)], &dev)
            .unwrap()
            .steps
            .into_iter()
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { text, entry } => Some((
                    entry.to_string(),
                    text[Backend::Cuda].contains("#define DTR_FORCE_FP16 1"),
                )),
                _ => None,
            })
            .collect()
    };

    let p_mx8 = entries(&plain, Pins::default().pin("w", mx8_form));
    let p_f16 = entries(&plain, Pins::default().pin("w", f16_form));
    assert!(
        p_mx8.iter().any(|(e, f)| e == "dtr_prep" && !f),
        "{p_mx8:?}"
    );
    assert!(
        p_f16.iter().any(|(e, f)| e == "dtr_prep_f16" && *f),
        "{p_f16:?}"
    );
    assert!(!p_f16.iter().any(|(e, _)| e == "dtr_prep"), "{p_f16:?}");

    let rot_mx8 = named("trellis_k3_pmcgx_rot").unwrap();
    let rot_f16 = named("trellis_k2p5_pmul1x_f16_rot").unwrap();
    let f_mx8 = entries(
        &rms_mm,
        Pins::default().pin("w", rot_mx8).pin("w2", rot_mx8),
    );
    let f_f16 = entries(
        &rms_mm,
        Pins::default().pin("w", rot_f16).pin("w2", rot_f16),
    );
    assert!(
        f_mx8.iter().any(|(e, f)| e == "dtr_prep_fused" && !f),
        "{f_mx8:?}"
    );
    assert!(
        f_f16.iter().any(|(e, f)| e == "dtr_prep_fused_f16" && *f),
        "{f_f16:?}"
    );
    assert!(
        !f_f16.iter().any(|(e, _)| e == "dtr_prep_fused"),
        "{f_f16:?}"
    );
}
