//! Shared test fixtures for `resid_gate_small` and `resid_gate_norm`.

#![allow(dead_code)]

use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{
    Compute, Device, Limits, Pins, Platform, Shape, Source, T, Tree, lower, rules,
};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Act, EntryKind, Model, Norm, Port, Role, Tensor as TrTensor, Vector};

pub(crate) fn draw(shape: Vec<usize>, noise: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| noise.draw()).collect();
    Tensor::f32(shape, data)
}

pub(crate) fn row_port() -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    }
}

pub(crate) fn vec_port() -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new([Hidden], DType::F32),
    }
}

pub(crate) fn model_of(max_rows: u64, width: usize) -> Model {
    Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, width as u64),
    ])
}

pub(crate) fn trace_gate(branch: &TrTensor, resid: &TrTensor, w: &TrTensor) -> TrTensor {
    let b = w.act(Act::Sigmoid);
    let r = b
        .shift(1.0)
        .act(Act::SignedSqrt)
        .mul(&w.act(Act::Softplus).scale(-0.5).act(Act::Exp));
    branch
        .mul_vector(&Vector::of(b))
        .add(&resid.mul_vector(&Vector::of(r)))
}

pub(crate) fn bf16_all_pins() -> Pins {
    Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM)
}

pub(crate) fn bf16_act_pins() -> Pins {
    Pins::all(F32_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM)
}

pub(crate) fn cuda_plat(arch: &str, units: usize) -> Platform {
    let mut lim = Limits::assumed();
    (lim.group_bytes, lim.dynamic_group_bytes) = (48 * 1024, 99 * 1024);
    let mut plat = Platform::assumed(lim);
    (plat.backend, plat.arch, plat.units) = ("cuda".into(), arch.into(), units);
    plat.bandwidth = 273e9;
    plat
}

pub(crate) fn make_inputs(
    n_rows: usize,
    n_vecs: usize,
    rows: usize,
    width: usize,
    seed: u64,
) -> Vec<Tensor> {
    let mut noise = Noise(seed);
    let mut out = Vec::with_capacity(n_rows + n_vecs);
    for _ in 0..n_rows {
        out.push(draw(vec![rows, width], &mut noise));
    }
    for _ in 0..n_vecs {
        out.push(draw(vec![width], &mut noise));
    }
    out
}

pub(crate) fn post_graph(
    max_rows: u64,
    width: usize,
    eps: f32,
    save_x: bool,
    root_post: bool,
) -> Graph {
    let m = model_of(max_rows, width);
    let [a, resid, wp, gate, wn] = m.entry(
        EntryKind::Forward,
        [row_port(), row_port(), vec_port(), vec_port(), vec_port()],
    );
    let post = a.rms_norm(&Norm::of(wp), eps);
    let x = trace_gate(&post, &resid, &gate);
    let h = x.rms_norm(&Norm::of(wn), eps);
    match (save_x, root_post) {
        (true, true) => m.finish([
            (Role::Logits, &h),
            (Role::Logits, &x),
            (Role::Logits, &post),
        ]),
        (true, false) => m.finish([(Role::Logits, &h), (Role::Logits, &x)]),
        (false, _) => m.finish([(Role::Logits, &h)]),
    }
}

pub(crate) fn post_weighted(max_rows: u64, width: usize, save_x: bool) -> Graph {
    let m = model_of(max_rows, width);
    let [a_in, r_in] = m.entry(EntryKind::Forward, [row_port(), row_port()]);
    let (a, r) = (a_in.scale(1.0), r_in.scale(1.0));
    let wp = m.weight(&[PathSeg::Index(0)], TensorType::new([Hidden], DType::F32));
    let gate = m.weight(&[PathSeg::Index(1)], TensorType::new([Hidden], DType::F32));
    let wn = m.weight(&[PathSeg::Index(2)], TensorType::new([Hidden], DType::F32));
    let post = a.rms_norm(&Norm::of(wp), 1e-12);
    let x = trace_gate(&post, &r, &gate);
    let h = x.rms_norm(&Norm::of(wn), 1e-12);
    if save_x {
        m.finish([(Role::Logits, &h), (Role::Logits, &x)])
    } else {
        m.finish([(Role::Logits, &h)])
    }
}

pub(crate) fn add_graph(max_rows: u64, width: usize, save_x: bool) -> Graph {
    let m = model_of(max_rows, width);
    let [a, b, resid, wp, gate, wn] = m.entry(
        EntryKind::Forward,
        [
            row_port(),
            row_port(),
            row_port(),
            vec_port(),
            vec_port(),
            vec_port(),
        ],
    );
    let post = a.add(&b).rms_norm(&Norm::of(wp), 1e-12);
    let x = trace_gate(&post, &resid, &gate);
    let h = x.rms_norm(&Norm::of(wn), 1e-12);
    if save_x {
        m.finish([(Role::Logits, &h), (Role::Logits, &x)])
    } else {
        m.finish([(Role::Logits, &h)])
    }
}

pub(crate) fn moe_graph(
    max_rows: u64,
    width: usize,
    swap_add: bool,
    save_x: bool,
    root_sh: bool,
) -> Graph {
    let m = model_of(max_rows, width);
    let [sh_in, routed, resid, w_sh, w_post, gate, w_next] = m.entry(
        EntryKind::Forward,
        [
            row_port(),
            row_port(),
            row_port(),
            vec_port(),
            vec_port(),
            vec_port(),
            vec_port(),
        ],
    );
    let shared = sh_in.rms_norm(&Norm::of(w_sh), 1e-12);
    let sum = if swap_add {
        shared.add(&routed)
    } else {
        routed.add(&shared)
    };
    let post = sum.rms_norm(&Norm::of(w_post), 1e-12);
    let x = trace_gate(&post, &resid, &gate);
    let h = x.rms_norm(&Norm::of(w_next), 1e-12);
    match (save_x, root_sh) {
        (true, true) => m.finish([
            (Role::Logits, &h),
            (Role::Logits, &x),
            (Role::Logits, &shared),
        ]),
        (true, false) => m.finish([(Role::Logits, &h), (Role::Logits, &x)]),
        (false, _) => m.finish([(Role::Logits, &h)]),
    }
}

pub(crate) fn moe_weighted(max_rows: u64, width: usize, save_x: bool) -> Graph {
    let m = model_of(max_rows, width);
    let [sh_in, rt_in, r_in] = m.entry(EntryKind::Forward, [row_port(), row_port(), row_port()]);
    let (sh, rt, r) = (sh_in.scale(1.0), rt_in.scale(1.0), r_in.scale(1.0));
    let w_sh = m.weight(&[PathSeg::Index(0)], TensorType::new([Hidden], DType::F32));
    let wp = m.weight(&[PathSeg::Index(1)], TensorType::new([Hidden], DType::F32));
    let gate = m.weight(&[PathSeg::Index(2)], TensorType::new([Hidden], DType::F32));
    let wn = m.weight(&[PathSeg::Index(3)], TensorType::new([Hidden], DType::F32));
    let post = rt
        .add(&sh.rms_norm(&Norm::of(w_sh), 1e-12))
        .rms_norm(&Norm::of(wp), 1e-12);
    let x = trace_gate(&post, &r, &gate);
    let h = x.rms_norm(&Norm::of(wn), 1e-12);
    if save_x {
        m.finish([(Role::Logits, &h), (Role::Logits, &x)])
    } else {
        m.finish([(Role::Logits, &h)])
    }
}

pub(crate) fn add_weighted(max_rows: u64, width: usize, save_x: bool) -> Graph {
    let m = model_of(max_rows, width);
    let [a_in, b_in, r_in] = m.entry(EntryKind::Forward, [row_port(), row_port(), row_port()]);
    let (a, b, r) = (a_in.scale(1.0), b_in.scale(1.0), r_in.scale(1.0));
    let wp = m.weight(&[PathSeg::Index(0)], TensorType::new([Hidden], DType::F32));
    let gate = m.weight(&[PathSeg::Index(1)], TensorType::new([Hidden], DType::F32));
    let wn = m.weight(&[PathSeg::Index(2)], TensorType::new([Hidden], DType::F32));
    let post = a.add(&b).rms_norm(&Norm::of(wp), 1e-12);
    let x = trace_gate(&post, &r, &gate);
    let h = x.rms_norm(&Norm::of(wn), 1e-12);
    if save_x {
        m.finish([(Role::Logits, &h), (Role::Logits, &x)])
    } else {
        m.finish([(Role::Logits, &h)])
    }
}

pub(crate) fn check_lowered_grid(
    g: &Graph,
    rows: u64,
    dev: &Device,
    want: (&str, &str),
    threads: usize,
    save_x: bool,
) {
    let plan = lower(g, 0, &[(Rows, rows)], dev).expect("lowers");
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == want.0)
        .unwrap_or_else(|| {
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            panic!("expected {} in {:?}", want.0, names);
        });
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("expected Fixed source");
    };
    assert_eq!(entry, want.1);
    assert_eq!(
        step.kernel.shape(),
        Some(Shape::Grid {
            across: rows as usize,
            down: 1,
            threads,
        })
    );
    let launches = step.kernel.launches(step);
    assert_eq!(launches.len(), 1);
    assert_eq!(launches[0].args.len(), 15);
    assert_eq!(step.also.len(), usize::from(save_x));
}

pub(crate) fn check_declines_prefix(g: &Graph, rows: u64, dev: &Device, prefix: &str) {
    let plan = lower(g, 0, &[(Rows, rows)], dev).expect("fallback lowers");
    for step in &plan.steps {
        if let Source::Fixed { entry, .. } = step.kernel.source() {
            assert!(!entry.starts_with(prefix), "unexpected kernel {entry}");
        }
    }
}

pub(crate) fn check_low_limits(g: &Graph, rows: u64, threads: usize, smem: usize, prefix: &str) {
    let mut low_threads = cuda_plat("sm_75", 16);
    low_threads.limits.group_threads = threads;
    check_declines_prefix(g, rows, &Device::default().on(low_threads), prefix);

    let mut low_smem = cuda_plat("sm_75", 16);
    low_smem.limits.group_bytes = smem;
    check_declines_prefix(g, rows, &Device::default().on(low_smem), prefix);
}

pub(crate) fn check_zero_shape(rule_name: &str, max_rows: u64, row_case: u64) {
    let rule = rules()
        .into_iter()
        .find(|r| r.name == rule_name)
        .unwrap_or_else(|| panic!("{rule_name} registered"));
    for (rows, width) in [(row_case, 0usize), (0, 8192)] {
        let g = post_graph(max_rows, width, 1e-6, true, false);
        let tree = Tree::new(
            &g,
            0,
            &[(Rows, rows)],
            &Pins::all(F32_FORM),
            Device::default().kept,
        )
        .unwrap();
        for idx in 0..tree.len() {
            assert!(rule.propose.at(&tree, T(idx as u32)).is_none());
        }
    }
}

pub(crate) fn check_roots_keys(plat: Platform, max_rows: u64, rows: u64) {
    let dev = Device::default()
        .on(plat.clone())
        .pinned(Pins::all(F32_FORM));
    let g_root_post = post_graph(max_rows, 8192, 1e-6, true, true);
    let p_post = lower(&g_root_post, 0, &[(Rows, rows)], &dev).unwrap();
    assert_eq!(p_post.steps.len(), 2);
    assert!(
        p_post
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_resid_gate_norm_save")
    );

    let g_root_sh = moe_graph(max_rows, 8192, false, true, true);
    let p_sh = lower(&g_root_sh, 0, &[(Rows, rows)], &dev).unwrap();
    assert_eq!(p_sh.steps.len(), 2);
    assert!(
        p_sh.steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_add_post_resid_gate_norm_save")
    );

    let key = |eps: f32, save_x: bool, pins: Pins| -> u64 {
        let g = post_graph(max_rows, 8192, eps, save_x, false);
        let d = Device::default().on(plat.clone()).pinned(pins);
        lower(&g, 0, &[(Rows, rows)], &d).unwrap().steps[0]
            .kernel
            .load_key()
            .unwrap()
    };
    let k0 = key(1e-6, true, Pins::all(F32_FORM));
    assert_ne!(k0, key(1e-12, true, Pins::all(F32_FORM)));
    assert_ne!(k0, key(1e-6, false, Pins::all(F32_FORM)));
    assert_ne!(k0, key(1e-6, true, bf16_all_pins()));
}

pub(crate) fn run_cuda_case(
    g: &Graph,
    rows: usize,
    weights: &[Tensor],
    inputs: &[Tensor],
    pins: Pins,
    compute: Compute,
    check: (&str, f32),
) {
    let (want_entry, tol) = check;
    let want = run(g, weights, 0, inputs).unwrap();
    for settings in runs() {
        let Some(gpu) = settings.gpu() else {
            continue;
        };
        if gpu.name() != "cuda" {
            continue;
        }
        let dev = Device::guess(&settings)
            .with_compute(compute)
            .pinned(pins.clone());
        let plan = lower(g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let has_entry = plan.steps.iter().any(
            |s| matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry == want_entry),
        );
        assert!(has_entry, "expected {want_entry}");
        let mut exe = open(plan, &settings).unwrap();
        for (i, w) in weights.iter().enumerate() {
            exe.load(i as u32, w.view()).unwrap();
        }
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = exe.run(&views).unwrap();
        assert_eq!(got.len(), want.len());
        for (g_out, w_out) in got.iter().zip(&want) {
            let diff = max_abs_diff(g_out.floats().unwrap(), w_out.floats().unwrap());
            assert!(diff < tol, "{want_entry}: diff={diff:.3e} >= {tol:.3e}");
        }
    }
}
