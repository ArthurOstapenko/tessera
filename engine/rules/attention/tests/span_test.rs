//! The per-row causal filter against the interpreter.

use tessera_attention as _;
use tessera_kernels as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{self, Hidden, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{
    Arg, COMMIT, Device, Extent, Keeping, Kernel, KernelRef, Launch, Limits, PEEK, Pins, Platform,
    Shape, Slot, Source, Step, lower,
};
use tessera_run::{Run, open};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

const RULE: &str = "conv_span";

const WIDTH: usize = 6;

/// Ragged conv graph: plain, skip, residual, or self.
fn graph(taps: u64, dilation: u32, dynamic: bool, post: u8) -> Graph {
    graph_with(WIDTH as u64, taps, dilation, dynamic, post, false)
}

fn graph_with(
    width: u64,
    taps: u64,
    dilation: u32,
    dynamic: bool,
    post: u8,
    weight_w: bool,
) -> Graph {
    let dims = vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 512),
        Dim::fixed(Hidden, width),
    ];
    let m = Model::new(dims);
    let port = |role, shape: Vec<DimExpr>, dtype| Port {
        role,
        ty: TensorType::new(shape, dtype),
    };
    let rows: DimExpr = Rows.into();
    let mut w_shape = vec![Hidden.into(), taps.into()];
    if dynamic {
        w_shape.insert(0, rows.clone());
    }
    let (x, w, slots, positions, res) = if weight_w {
        let w = m.weight(
            &[PathSeg::Field("w".into())],
            TensorType::new(w_shape, DType::F32),
        );
        let base = [
            port(Role::Tokens, vec![rows.clone(), Hidden.into()], DType::F32),
            port(Role::Slots, vec![rows.clone()], DType::U32),
            port(Role::Positions, vec![rows.clone()], DType::U32),
        ];
        if post == 2 {
            let res_p = port(Role::Tokens, vec![rows, Hidden.into()], DType::F32);
            let [a, b, c] = base;
            let [x, s, p, r] = m.entry(EntryKind::Step, [a, b, c, res_p]);
            (x, w, s, p, Some(r))
        } else {
            let [x, s, p] = m.entry(EntryKind::Step, base);
            (x, w, s, p, None)
        }
    } else {
        let base = [
            port(Role::Tokens, vec![rows.clone(), Hidden.into()], DType::F32),
            port(Role::Tokens, w_shape, DType::F32),
            port(Role::Slots, vec![rows.clone()], DType::U32),
            port(Role::Positions, vec![rows.clone()], DType::U32),
        ];
        if post == 2 {
            let res_p = port(Role::Tokens, vec![rows, Hidden.into()], DType::F32);
            let [a, b, c, d] = base;
            let [x, w, s, p, r] = m.entry(EntryKind::Step, [a, b, c, d, res_p]);
            (x, w, s, p, Some(r))
        } else {
            let [x, w, s, p] = m.entry(EntryKind::Step, base);
            (x, w, s, p, None)
        }
    };
    let hist = (taps - 1) * dilation as u64;
    let state = TensorType::new(vec![Seqs.into(), hist.into(), Hidden.into()], DType::F32);
    let y = x.conv_rows_dynamic(&w, dilation, &m.kept(state), [&slots, &positions]);
    let out = if post == 0 {
        y
    } else {
        let scaled = x.add(&y).scale(5f32.sqrt().recip());
        match post {
            1 => scaled,
            2 => res.unwrap().add(&scaled),
            _ => y.add(&scaled),
        }
    };
    m.finish([(Role::Logits, &out)])
}

fn noise(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| draws.draw()).collect();
    Tensor::f32(shape, data)
}

/// Feeds for rows of (slot, position).
fn feeds(at: &[(u32, u32)], taps: usize, dynamic: bool, draws: &mut Noise) -> Vec<Tensor> {
    feeds_with(at, WIDTH, taps, dynamic, draws)
}

fn feeds_with(
    at: &[(u32, u32)],
    width: usize,
    taps: usize,
    dynamic: bool,
    draws: &mut Noise,
) -> Vec<Tensor> {
    let n = at.len();
    let w_shape = match dynamic {
        true => vec![n, width, taps],
        false => vec![width, taps],
    };
    vec![
        noise(vec![n, width], draws),
        noise(w_shape, draws),
        Tensor::u32(vec![n], at.iter().map(|r| r.0).collect()),
        Tensor::u32(vec![n], at.iter().map(|r| r.1).collect()),
    ]
}

/// `count` rows of `slot` from `first`.
fn run_of(slot: u32, first: u32, count: u32) -> Vec<(u32, u32)> {
    (first..first + count).map(|p| (slot, p)).collect()
}

/// Launches with mixed slots, fillers and restarts.
fn launches() -> Vec<Vec<(u32, u32)>> {
    let mut mixed = run_of(1, 0, 3);
    for p in 40..75 {
        mixed.push((0, p));
        mixed.push((2, p - 40));
    }
    // Fillers repeat a position. Position 0 starts afresh.
    let mut filled = run_of(0, 75, 20);
    filled.extend([(0, 94), (0, 94), (1, 3), (1, 3)]);
    filled.extend(run_of(0, 95, 12));
    filled.extend(run_of(2, 0, 2));
    filled.extend(run_of(1, 4, 9));
    filled.extend([(2, 0), (2, 0), (2, 1), (3, 0)]);
    vec![
        run_of(0, 0, 40),
        mixed,
        filled,
        [run_of(3, 1, 33), run_of(1, 0, 1), run_of(1, 0, 40)].concat(),
    ]
}

fn sizes(rows: usize) -> [(DimName, u64); 2] {
    [(Seqs, 4), (Rows, rows as u64)]
}

/// Taps, dilation, and whether each row has its own.
const CASES: [(u64, u32, bool); 4] = [(3, 2, true), (4, 1, false), (2, 5, false), (5, 3, true)];

fn run_step(
    runner: &mut Option<Box<dyn Run>>,
    plan: tessera_lower::Plan,
    settings: &tessera_lower::Settings,
    inputs: &[Tensor],
) -> Tensor {
    let r = match runner.as_mut() {
        Some(r) => {
            r.replan(&plan).unwrap();
            r
        }
        None => runner.insert(open(plan, settings).unwrap()),
    };
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    r.run(&views).unwrap().remove(0)
}

#[test]
fn span_matches_interp() {
    let mut draws = Noise(23);
    let settings = host();
    for (taps, dilation, dynamic) in CASES {
        let g = graph(taps, dilation, dynamic, 0);
        let (mut store, mut runner): (Store, Option<Box<dyn Run>>) = (Store::default(), None);
        for at in launches() {
            let inputs = feeds(&at, taps as usize, dynamic, &mut draws);
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let device = Device::guess(&settings).favoring(RULE);
            let plan = lower(&g, 0, &sizes(at.len()), &device).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), RULE);
            let got = run_step(&mut runner, plan, &settings, &inputs);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 1e-5, "taps {taps} by {dilation}: off {off:e}");
        }
    }
}

/// GPU backends span long launches and scan short ones.
#[test]
fn span_backends() {
    let on = |backend: &str, arch: &str, rows| {
        let platform = Platform {
            backend: backend.into(),
            arch: arch.into(),
            name: arch.into(),
            ..Platform::assumed(Limits::assumed())
        };
        let device = Device::guess(&host()).on(platform);
        let plan = lower(&graph(4, 1, false, 0), 0, &sizes(rows), &device).unwrap();
        plan.steps[0].kernel.name()
    };
    assert_eq!(on("metal", "apple9", 64), RULE);
    assert_eq!(on("metal", "apple9", 8), "conv_rows");
    assert_eq!(on("rocm", "gfx1151", 64), RULE);
    assert_eq!(on("rocm", "gfx1151", 8), "conv_rows");
    assert_eq!(on("cuda", "sm_121", 64), RULE);
    assert_eq!(on("cuda", "sm_121", 8), "conv_rows");
}

#[test]
fn fused_sconv_matches() {
    let mut draws = Noise(41);
    let settings = host();
    let rocm = Platform {
        backend: "rocm".into(),
        arch: "gfx1151".into(),
        name: "gfx1151".into(),
        ..Platform::assumed(Limits::assumed())
    };
    for (dynamic, post, rule) in [
        (false, 1, "conv"),
        (true, 1, "conv"),
        (false, 2, "conv"),
        (false, 1, RULE),
        (true, 1, RULE),
        (false, 2, RULE),
    ] {
        let g = graph(4, 1, dynamic, post);
        let rocm_dev = Device::guess(&settings).on(rocm.clone());
        let rows = if rule == RULE { 64 } else { 8 };
        let rocm_plan = lower(&g, 0, &sizes(rows), &rocm_dev).unwrap();
        assert_eq!(rocm_plan.steps.len(), 1, "single fused step on rocm");
        let want_k = if rule == RULE { RULE } else { "conv_rows" };
        assert_eq!(rocm_plan.steps[0].kernel.name(), want_k);
        let tessera_lower::Source::Made(body) = rocm_plan.steps[0].kernel.source() else {
            panic!("expected DSL source");
        };
        let hip = body.text().render(tessera_codegen::Dialect::Cuda);
        assert!(hip.contains("extern \"C\" __global__"));

        let (mut store, mut runner): (Store, Option<Box<dyn Run>>) = (Store::default(), None);
        for at in launches() {
            let mut inputs = feeds(&at, 4, dynamic, &mut draws);
            if post == 2 {
                inputs.push(noise(vec![at.len(), WIDTH], &mut draws));
            }
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let device = Device::guess(&settings).favoring(rule);
            let plan = lower(&g, 0, &sizes(at.len()), &device).unwrap();
            assert_eq!(plan.steps.len(), 1, "fused step for {rule} post={post}");
            let got = run_step(&mut runner, plan, &settings, &inputs);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 1e-5, "{rule} dyn={dynamic} post={post}: off {off:e}");
        }
    }
    // Self-residual must not run stateful conv twice.
    let g_self = graph(4, 1, false, 3);
    let rocm_dev = Device::guess(&settings).on(rocm);
    for rows in [8usize, 64] {
        let plan = lower(&g_self, 0, &sizes(rows), &rocm_dev).unwrap();
        let convs = plan
            .steps
            .iter()
            .filter(|s| matches!(s.kernel.name(), "conv_rows" | "conv_span"))
            .count();
        assert_eq!(convs, 1, "rows={rows}: self-residual ran conv {convs}x");
    }
}

#[test]
fn cuda_conv_selection() {
    let cuda = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        units: 170,
        bandwidth: 1792e9,
        ..Platform::assumed(Limits::assumed())
    };
    let dev = Device::guess(&host()).on(cuda);
    let dev_bf16 = dev.clone().pinned(Pins::all(BF16_FORM));
    for (rows, width, dynamic, post, weight_w, d, want) in [
        (128usize, 1024u64, false, 1u8, false, &dev, "conv_span_cuda"),
        (128, 2304, false, 2, true, &dev_bf16, "conv_span_cuda_bf16"),
        (128, 1024, true, 1, false, &dev, "conv_span_cuda"),
        (48, 2304, false, 2, true, &dev_bf16, "conv_rows_cuda_bf16"),
        (32, 1024, false, 1, false, &dev, "conv_rows_cuda"),
        (8, 2304, false, 2, true, &dev_bf16, "conv_rows_cuda_bf16"),
        (64, 1024, true, 1, false, &dev, "conv_rows_cuda"),
    ] {
        let g = graph_with(width, 4, 1, dynamic, post, weight_w);
        let plan = lower(&g, 0, &sizes(rows), d).unwrap();
        assert!(
            plan.steps.iter().any(|s| s.kernel.name() == want),
            "rows={rows} width={width} dyn={dynamic} post={post}: got {:?}",
            plan.steps
                .iter()
                .map(|s| s.kernel.name())
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn cuda_conv_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let width = 64usize;
    let cases = [
        (4u64, 1u32, false, 0u8, false),
        (4, 1, false, 2, true),
        (4, 1, true, 1, false),
        (3, 2, true, 1, false),
        (5, 3, false, 2, true),
    ];
    for (taps, dilation, dynamic, post, w_bf16) in cases {
        let g = graph_with(width as u64, taps, dilation, dynamic, post, w_bf16);
        let base_dev = Device::guess(&settings);
        let dev = if w_bf16 {
            base_dev.pinned(Pins::all(BF16_FORM))
        } else {
            base_dev
        };
        let mut draws = Noise(0xC001_0000 ^ (taps << 8) ^ u64::from(post));
        let (mut store, mut runner): (Store, Option<Box<dyn Run>>) = (Store::default(), None);
        let static_w = w_bf16.then(|| {
            let raw = noise(vec![width, taps as usize], &mut draws);
            Tensor::f32(
                vec![width, taps as usize],
                BF16_FORM.roundtrip(raw.floats().unwrap()),
            )
        });
        let mut batches = launches();
        batches.push([run_of(0, 0, 13), vec![(0, 12)], run_of(0, 13, 20)].concat());
        batches.push([run_of(0, 1, 12), vec![(1, 0), (0, 12)], run_of(0, 13, 20)].concat());
        batches.push(run_of(2, 0, 1));
        batches.push([run_of(0, 33, 8), run_of(1, 1, 8), run_of(3, 0, 8)].concat());
        for (bi, at) in batches.iter().enumerate() {
            let mut inputs = feeds_with(at, width, taps as usize, dynamic, &mut draws);
            if w_bf16 {
                inputs.remove(1);
            }
            if post == 2 {
                inputs.push(noise(vec![at.len(), width], &mut draws));
            }
            let weights = static_w.as_slice();
            let want = run_kept(&g, weights, &mut store, 0, &inputs).unwrap();
            let plan = lower(&g, 0, &sizes(at.len()), &dev).unwrap();
            let want_name = match (at.len() >= 65, w_bf16) {
                (true, true) => "conv_span_cuda_bf16",
                (true, false) => "conv_span_cuda",
                (false, true) => "conv_rows_cuda_bf16",
                (false, false) => "conv_rows_cuda",
            };
            assert!(
                plan.steps.iter().any(|s| s.kernel.name() == want_name),
                "batch={bi} rows={}: expected {want_name}",
                at.len()
            );
            let r = match runner.as_mut() {
                Some(r) => {
                    r.replan(&plan).unwrap();
                    r
                }
                None => {
                    let mut r = open(plan, &settings).unwrap();
                    if let Some(w) = &static_w {
                        r.load(0, w.view()).unwrap();
                    }
                    runner.insert(r)
                }
            };
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = r.run(&views).unwrap().remove(0);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            let tol = if w_bf16 { 1e-2 } else { 1e-4 };
            assert!(
                off <= tol,
                "batch={bi} taps={taps} dil={dilation} dyn={dynamic} post={post} bf16={w_bf16}: off={off:e}"
            );
        }
    }
}

#[test]
fn cuda_conv_commit_sentinel() {
    let cuda = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        units: 170,
        bandwidth: 1792e9,
        ..Platform::assumed(Limits::assumed())
    };
    let dev = Device::guess(&host()).on(cuda);
    let g = graph_with(64, 4, 1, false, 0, false);
    for (rows, want_name, peek_launches) in [
        (32u64, "conv_rows_cuda", 1usize),
        (128, "conv_span_cuda", 2),
    ] {
        let peek_sizes = [(Seqs, 4), (Rows, rows), (PEEK, 1)];
        let plan = lower(&g, 0, &peek_sizes, &dev).unwrap();
        let peek_step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == want_name)
            .expect("peek cuda conv");
        assert_eq!(peek_step.kernel.launches(peek_step).len(), peek_launches);
        let cmt_steps = &plan.steps[plan.commit()];
        let cmt_step = cmt_steps
            .iter()
            .find(|s| s.kernel.name() == want_name)
            .expect("commit cuda conv");
        assert_eq!(
            cmt_step.kernel.launches(cmt_step).len(),
            1,
            "commit step must only launch state update"
        );
    }

    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let live_dev = Device::guess(&settings);
    let mut draws = Noise(0xBEEF_1259);
    let mut store = Store::default();

    // Multi-chunk prefill exercises parallel ballot scan.
    let prefill = run_of(0, 0, 300);
    let prefill_in = feeds_with(&prefill, 64, 4, false, &mut draws);
    let want_pf = run_kept(&g, &[], &mut store, 0, &prefill_in).unwrap();
    let pf_plan = lower(&g, 0, &sizes(prefill.len()), &live_dev).unwrap();
    let mut runner = open(pf_plan, &settings).unwrap();
    let pf_views: Vec<_> = prefill_in.iter().map(Tensor::view).collect();
    let got_pf = runner.run(&pf_views).unwrap().remove(0);
    assert!(max_abs_diff(got_pf.floats().unwrap(), want_pf[0].floats().unwrap()) < 1e-4);

    // Peek across slots, then commit with sentinel rejected slots.
    let mut verify = run_of(0, 300, 16);
    verify.extend(run_of(1, 0, 16));
    let verify_in = feeds_with(&verify, 64, 4, false, &mut draws);
    let peek_plan = lower(&g, 0, &[(Seqs, 4), (Rows, 32), (PEEK, 1)], &live_dev).unwrap();
    runner.replan(&peek_plan).unwrap();
    let v_views: Vec<_> = verify_in.iter().map(Tensor::view).collect();
    runner.feed(&v_views).unwrap();
    let fwd = runner.plan().forward();
    runner.submit(fwd).unwrap();

    let keep: Vec<bool> = (0..32).map(|i| i < 5 || (16..22).contains(&i)).collect();
    let masked: Vec<u8> = verify
        .iter()
        .zip(&keep)
        .flat_map(|(&(s, _), &k)| if k { s } else { u32::MAX }.to_le_bytes())
        .collect();
    let slots_buf = runner.plan().inputs[2];
    runner.held_mut().upload_at(slots_buf, 0, &masked).unwrap();
    let cmt_range = runner.plan().commit();
    runner.bind(COMMIT, 32);
    runner.submit(cmt_range).unwrap();

    // Advance reference interpreter by only the kept rows.
    let mut kept_x = Vec::new();
    let mut kept_s = Vec::new();
    let mut kept_p = Vec::new();
    let vx = verify_in[0].floats().unwrap();
    for (i, (&(s, p), &k)) in verify.iter().zip(&keep).enumerate() {
        if k {
            kept_x.extend_from_slice(&vx[i * 64..(i + 1) * 64]);
            kept_s.push(s);
            kept_p.push(p);
        }
    }
    let kn = kept_s.len();
    let kept_in = vec![
        Tensor::f32(vec![kn, 64], kept_x),
        verify_in[1].clone(),
        Tensor::u32(vec![kn], kept_s),
        Tensor::u32(vec![kn], kept_p),
    ];
    let _ = run_kept(&g, &[], &mut store, 0, &kept_in).unwrap();

    // Follow-up batch checks committed state for slots 0 and 1.
    let mut next = run_of(0, 305, 16);
    next.extend(run_of(1, 6, 16));
    let next_in = feeds_with(&next, 64, 4, false, &mut draws);
    let want_next = run_kept(&g, &[], &mut store, 0, &next_in).unwrap();
    let next_plan = lower(&g, 0, &sizes(next.len()), &live_dev).unwrap();
    runner.replan(&next_plan).unwrap();
    let n_views: Vec<_> = next_in.iter().map(Tensor::view).collect();
    let got_next = runner.run(&n_views).unwrap().remove(0);
    let off = max_abs_diff(got_next.floats().unwrap(), want_next[0].floats().unwrap());
    assert!(off < 1e-4, "post-commit sentinel off={off:e}");
}

#[test]
fn cuda_conv_rows48_commit() {
    let g = graph_with(64, 4, 1, false, 2, false);
    let mut cuda = Platform::assumed(Limits::assumed());
    cuda.backend = "cuda".into();
    cuda.arch = "sm_120".into();
    cuda.units = 170;
    cuda.bandwidth = 1792e9;
    let plan = lower(
        &g,
        0,
        &[(Seqs, 4), (Rows, 48), (PEEK, 1)],
        &Device::guess(&host()).on(cuda),
    )
    .unwrap();
    let cmt_entry = plan.steps[plan.commit()]
        .iter()
        .find_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } if s.kernel.name() == "conv_rows_cuda" => Some(entry),
            _ => None,
        })
        .expect("cc_commit32 step");
    assert_eq!(cmt_entry, "cc_commit32");

    let Some(settings) = runs()
        .into_iter()
        .find(|s| picked() == Some(Backend::Cuda) && s.gpu() == Some(Backend::Cuda))
    else {
        return;
    };
    let live_dev = Device::guess(&settings);
    let mut draws = Noise(0xC048_2026);
    let mut store = Store::default();

    // 48-row post=2 forward parity across four slots.
    let batch: Vec<(u32, u32)> = (0..4).flat_map(|s| run_of(s, 0, 12)).collect();
    let mut in0 = feeds_with(&batch, 64, 4, false, &mut draws);
    in0.push(noise(vec![batch.len(), 64], &mut draws));
    let want0 = run_kept(&g, &[], &mut store, 0, &in0).unwrap();
    let plan0 = lower(&g, 0, &sizes(batch.len()), &live_dev).unwrap();
    let mut runner = open(plan0, &settings).unwrap();
    let v0: Vec<_> = in0.iter().map(Tensor::view).collect();
    let got0 = runner.run(&v0).unwrap().remove(0);
    assert!(
        max_abs_diff(got0.floats().unwrap(), want0[0].floats().unwrap()) < 1e-4,
        "48-row post=2 forward mismatch"
    );

    // Peek and commit duplicate positions and mid-batch reset.
    let mut verify = vec![(0, 12), (0, 12), (0, 13), (1, 12), (1, 0), (1, 0), (1, 1)];
    verify.extend(run_of(2, 12, 8));
    verify.extend(run_of(3, 12, 25));
    let mut vin = feeds_with(&verify, 64, 4, false, &mut draws);
    vin.push(noise(vec![verify.len(), 64], &mut draws));
    let peek_plan = lower(
        &g,
        0,
        &[(Seqs, 4), (Rows, verify.len() as u64), (PEEK, 1)],
        &live_dev,
    )
    .unwrap();
    runner.replan(&peek_plan).unwrap();
    let vv: Vec<_> = vin.iter().map(Tensor::view).collect();
    runner.feed(&vv).unwrap();
    let fwd = runner.plan().forward();
    runner.submit(fwd).unwrap();
    let cmt = runner.plan().commit();
    runner.bind(COMMIT, verify.len() as u32);
    runner.submit(cmt).unwrap();
    let _ = run_kept(&g, &[], &mut store, 0, &vin).unwrap();

    // Follow-up verifies committed state for all four slots.
    let next: Vec<(u32, u32)> = [(0, 14), (1, 2), (2, 20), (3, 37)]
        .into_iter()
        .flat_map(|(s, p)| run_of(s, p, 4))
        .collect();
    let mut nin = feeds_with(&next, 64, 4, false, &mut draws);
    nin.push(noise(vec![next.len(), 64], &mut draws));
    let want_next = run_kept(&g, &[], &mut store, 0, &nin).unwrap();
    let next_plan = lower(&g, 0, &sizes(next.len()), &live_dev).unwrap();
    runner.replan(&next_plan).unwrap();
    let nv: Vec<_> = nin.iter().map(Tensor::view).collect();
    let got_next = runner.run(&nv).unwrap().remove(0);
    let off = max_abs_diff(got_next.floats().unwrap(), want_next[0].floats().unwrap());
    assert!(off < 1e-4, "48-row commit edge mismatch off={off:e}");

    // Partial warp width=64 with duplicate and reset past lane 15.
    let mut late = run_of(0, 0, 16);
    late.extend([(0, 15), (0, 16), (0, 0), (0, 1)]);
    let mut lin = feeds_with(&late, 64, 4, false, &mut draws);
    lin.push(noise(vec![late.len(), 64], &mut draws));
    let want_late = run_kept(&g, &[], &mut store, 0, &lin).unwrap();
    let late_plan = lower(&g, 0, &sizes(late.len()), &live_dev).unwrap();
    runner.replan(&late_plan).unwrap();
    let lv: Vec<_> = lin.iter().map(Tensor::view).collect();
    let got_late = runner.run(&lv).unwrap().remove(0);
    let off = max_abs_diff(got_late.floats().unwrap(), want_late[0].floats().unwrap());
    assert!(off < 1e-4, "partial-warp forward mismatch off={off:e}");

    let tail = run_of(0, 2, 4);
    let mut tin = feeds_with(&tail, 64, 4, false, &mut draws);
    tin.push(noise(vec![tail.len(), 64], &mut draws));
    let want_tail = run_kept(&g, &[], &mut store, 0, &tin).unwrap();
    let tail_plan = lower(&g, 0, &sizes(tail.len()), &live_dev).unwrap();
    runner.replan(&tail_plan).unwrap();
    let tv: Vec<_> = tin.iter().map(Tensor::view).collect();
    let got_tail = runner.run(&tv).unwrap().remove(0);
    let off = max_abs_diff(got_tail.floats().unwrap(), want_tail[0].floats().unwrap());
    assert!(off < 1e-4, "partial-warp state mismatch off={off:e}");

    // Single and duplicate u32::MAX positions match across Stores and Peek+Commit.
    for (tag, case) in [
        ("single-max", vec![(0, u32::MAX)]),
        ("dup-max", vec![(0, u32::MAX), (0, u32::MAX)]),
    ] {
        let mut cin = feeds_with(&case, 64, 4, false, &mut draws);
        cin.push(noise(vec![case.len(), 64], &mut draws));
        let want_s = run_kept(&g, &[], &mut store, 0, &cin).unwrap();
        let s_plan = lower(&g, 0, &sizes(case.len()), &live_dev).unwrap();
        runner.replan(&s_plan).unwrap();
        let cv: Vec<_> = cin.iter().map(Tensor::view).collect();
        let got_s = runner.run(&cv).unwrap().remove(0);
        let off = max_abs_diff(got_s.floats().unwrap(), want_s[0].floats().unwrap());
        assert!(off < 1e-4, "{tag} stores forward off={off:e}");

        let follow = run_of(0, 10, 4);
        let mut fin = feeds_with(&follow, 64, 4, false, &mut draws);
        fin.push(noise(vec![follow.len(), 64], &mut draws));
        let want_f = run_kept(&g, &[], &mut store, 0, &fin).unwrap();
        let f_plan = lower(&g, 0, &sizes(follow.len()), &live_dev).unwrap();
        runner.replan(&f_plan).unwrap();
        let fv: Vec<_> = fin.iter().map(Tensor::view).collect();
        let got_f = runner.run(&fv).unwrap().remove(0);
        let off = max_abs_diff(got_f.floats().unwrap(), want_f[0].floats().unwrap());
        assert!(off < 1e-4, "{tag} stores state off={off:e}");

        let mut pin = feeds_with(&case, 64, 4, false, &mut draws);
        pin.push(noise(vec![case.len(), 64], &mut draws));
        let want_p = run_kept(&g, &[], &mut store, 0, &pin).unwrap();
        let p_plan = lower(
            &g,
            0,
            &[(Seqs, 4), (Rows, case.len() as u64), (PEEK, 1)],
            &live_dev,
        )
        .unwrap();
        runner.replan(&p_plan).unwrap();
        let pv: Vec<_> = pin.iter().map(Tensor::view).collect();
        runner.feed(&pv).unwrap();
        let fwd = runner.plan().forward();
        runner.submit(fwd).unwrap();
        let got_p = runner.read(runner.plan().outputs[0].slot).unwrap();
        let off = max_abs_diff(got_p.floats().unwrap(), want_p[0].floats().unwrap());
        assert!(off < 1e-4, "{tag} peek forward off={off:e}");
        let cmt = runner.plan().commit();
        runner.bind(COMMIT, case.len() as u32);
        runner.submit(cmt).unwrap();

        let mut fin2 = feeds_with(&follow, 64, 4, false, &mut draws);
        fin2.push(noise(vec![follow.len(), 64], &mut draws));
        let want_f2 = run_kept(&g, &[], &mut store, 0, &fin2).unwrap();
        runner.replan(&f_plan).unwrap();
        let fv2: Vec<_> = fin2.iter().map(Tensor::view).collect();
        let got_f2 = runner.run(&fv2).unwrap().remove(0);
        let off = max_abs_diff(got_f2.floats().unwrap(), want_f2[0].floats().unwrap());
        assert!(off < 1e-4, "{tag} peek+commit state off={off:e}");
    }
}

#[derive(Clone, Debug)]
struct LegacyRowsCommit {
    fwd: KernelRef,
    out_slot: Slot,
    seqs: usize,
    width: usize,
}

impl Kernel for LegacyRowsCommit {
    fn name(&self) -> &'static str {
        "conv_rows_cuda_legacy_commit"
    }

    fn source(&self) -> Source {
        self.fwd.source()
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        let state = step.read(step.reads.len() - 1);
        vec![Launch {
            args: vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.read(3),
                step.read(0),
                state.clone(),
                Arg::Buffer(self.out_slot, Extent::Fixed(0)),
                state,
                Arg::value(&1.0f32),
                Arg::size(Keeping::Commits.rows(Extent::Fixed(16))),
                Arg::count(self.seqs),
                Arg::count(self.width),
                Arg::count(4),
                Arg::count(1),
                Arg::count(0),
                Arg::count(2),
            ],
            shape: Shape::Grid {
                across: self.seqs * self.width.div_ceil(128),
                down: 1,
                threads: 32,
            },
        }]
    }
}

#[test]
fn cuda_conv_legacy_commit() {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| picked() == Some(Backend::Cuda) && s.gpu() == Some(Backend::Cuda))
    else {
        return;
    };
    let live_dev = Device::guess(&settings);
    let g = graph_with(64, 4, 1, false, 0, false);
    let mut draws = Noise(0xC022_2026);
    let mut store = Store::default();

    let batch = run_of(0, 0, 16);
    let bin = feeds_with(&batch, 64, 4, false, &mut draws);
    let want = run_kept(&g, &[], &mut store, 0, &bin).unwrap();
    let mut plan = lower(&g, 0, &[(Seqs, 4), (Rows, 16), (PEEK, 1)], &live_dev).unwrap();
    let out_slot = plan.outputs[0].slot;
    let fwd = plan.steps[plan.forward()]
        .iter()
        .find(|s| {
            matches!(
                s.kernel.source(),
                Source::Fixed {
                    entry: "cc_rows32_f32_s",
                    ..
                }
            )
        })
        .expect("cc_rows32_f32_s forward step")
        .kernel
        .clone();
    let cmt_idx = plan.commit().start
        + plan.steps[plan.commit()]
            .iter()
            .position(|s| s.kernel.name() == "conv_rows_cuda")
            .expect("commit step");
    plan.steps[cmt_idx].kernel = KernelRef::new(LegacyRowsCommit {
        fwd,
        out_slot,
        seqs: 4,
        width: 64,
    });
    let mut runner = open(plan, &settings).unwrap();
    let bv: Vec<_> = bin.iter().map(Tensor::view).collect();
    runner.feed(&bv).unwrap();
    let fwd = runner.plan().forward();
    runner.submit(fwd).unwrap();
    let before = runner.read(out_slot).unwrap();
    let cmt = runner.plan().commit();
    runner.bind(COMMIT, 16);
    runner.submit(cmt).unwrap();
    let after = runner.read(out_slot).unwrap();
    assert_eq!(
        before.floats().unwrap(),
        after.floats().unwrap(),
        "mode=2 must not write out"
    );
    assert!(max_abs_diff(before.floats().unwrap(), want[0].floats().unwrap()) < 1e-4);

    // Follow-up confirms mode=2 committed kept state.
    let next = run_of(0, 16, 4);
    let nin = feeds_with(&next, 64, 4, false, &mut draws);
    let want_next = run_kept(&g, &[], &mut store, 0, &nin).unwrap();
    let next_plan = lower(&g, 0, &sizes(next.len()), &live_dev).unwrap();
    runner.replan(&next_plan).unwrap();
    let nv: Vec<_> = nin.iter().map(Tensor::view).collect();
    let got_next = runner.run(&nv).unwrap().remove(0);
    let off = max_abs_diff(got_next.floats().unwrap(), want_next[0].floats().unwrap());
    assert!(off < 1e-4, "legacy mode=2 state mismatch off={off:e}");
}

#[test]
fn cuda_conv_peek_promote() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let live_dev = Device::guess(&settings);
    let width = 64usize;
    for (taps, dilation) in [(4u64, 1u32), (3, 2)] {
        let g = graph_with(width as u64, taps, dilation, false, 0, false);
        let mut draws = Noise(0x50A7_0000 ^ (taps << 8) ^ u64::from(dilation));
        let mut store = Store::default();

        // Prefill slot 0 so kept conv state is non-zero.
        let prefill = run_of(0, 0, 12);
        let prefill_in = feeds_with(&prefill, width, taps as usize, false, &mut draws);
        let want_pf = run_kept(&g, &[], &mut store, 0, &prefill_in).unwrap();
        let pf_plan = lower(&g, 0, &sizes(prefill.len()), &live_dev).unwrap();
        let mut runner = open(pf_plan, &settings).unwrap();
        let pf_views: Vec<_> = prefill_in.iter().map(Tensor::view).collect();
        let got_pf = runner.run(&pf_views).unwrap().remove(0);
        assert!(max_abs_diff(got_pf.floats().unwrap(), want_pf[0].floats().unwrap()) < 1e-4);

        // Verify under Peeks, then promote spare into state.
        let verify = run_of(0, 12, 8);
        let verify_in = feeds_with(&verify, width, taps as usize, false, &mut draws);
        let peek_plan = lower(&g, 0, &[(Seqs, 4), (Rows, 8), (PEEK, 1)], &live_dev).unwrap();
        let peek_idx = peek_plan
            .steps
            .iter()
            .position(|s| s.kernel.name() == "conv_rows_cuda")
            .expect("conv_rows_cuda peek step");
        let spare = peek_plan.steps[peek_idx].also[0];
        let promote = peek_plan.promote();
        assert!(!promote.is_empty(), "expected promote step for Peeks spare");

        runner.replan(&peek_plan).unwrap();
        // Poison spare so unwritten Peeks state fails deterministically.
        let poison: Vec<u8> = vec![123.5f32; spare.len]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        runner.held_mut().upload_at(spare, 0, &poison).unwrap();

        let v_views: Vec<_> = verify_in.iter().map(Tensor::view).collect();
        runner.feed(&v_views).unwrap();
        let fwd = runner.plan().forward();
        runner.submit(fwd).unwrap();
        runner.bind(COMMIT, verify.len() as u32);
        runner.submit(promote).unwrap();

        // Advance reference interpreter by the accepted block.
        let _ = run_kept(&g, &[], &mut store, 0, &verify_in).unwrap();

        // Follow-up step reads promoted state for slot 0.
        let next = run_of(0, 20, 8);
        let next_in = feeds_with(&next, width, taps as usize, false, &mut draws);
        let want_next = run_kept(&g, &[], &mut store, 0, &next_in).unwrap();
        let next_plan = lower(&g, 0, &sizes(next.len()), &live_dev).unwrap();
        runner.replan(&next_plan).unwrap();
        let n_views: Vec<_> = next_in.iter().map(Tensor::view).collect();
        let got_next = runner.run(&n_views).unwrap().remove(0);
        let off = max_abs_diff(got_next.floats().unwrap(), want_next[0].floats().unwrap());
        assert!(
            off < 1e-4,
            "post-promote taps={taps} dil={dilation} off={off:e}"
        );
    }
}

#[test]
fn cuda_conv_legacy_override() {
    let cuda = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        units: 170,
        bandwidth: 1792e9,
        ..Platform::assumed(Limits::assumed())
    };
    let dev = Device::guess(&host()).on(cuda);
    let dev_bf16 = dev.clone().pinned(Pins::all(BF16_FORM));
    for (rows, bf16, dynamic, want_entry) in [
        (80usize, false, false, "cc_span64_f32_s"),
        (80, true, false, "cc_span64_bf16_s"),
        (80, false, true, "cc_span64_f32_d"),
        (16, false, false, "cc_rows32_f32_s"),
        (16, true, false, "cc_rows32_bf16_s"),
        (16, false, true, "cc_rows32_f32_d"),
    ] {
        let g = graph_with(256, 4, 1, dynamic, 0, bf16);
        let d = if bf16 { &dev_bf16 } else { &dev };
        let plan = lower(&g, 0, &sizes(rows), d).unwrap();
        let entry = plan
            .steps
            .iter()
            .find_map(|s| match s.kernel.source() {
                Source::Fixed { entry, .. } if s.kernel.name().contains("conv_") => Some(entry),
                _ => None,
            })
            .expect("cuda conv entry");
        assert_eq!(entry, want_entry);
    }

    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(mut settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("tessera-conv-legacy-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for legacy in [
        "cuda_conv_span_f32_s",
        "cuda_conv_span_bf16_s",
        "cuda_conv_span_f32_d",
        "cuda_conv_span_bf16_d",
        "cuda_conv_rows_f32_s",
        "cuda_conv_rows_bf16_s",
        "cuda_conv_rows_f32_d",
        "cuda_conv_rows_bf16_d",
    ] {
        std::fs::write(dir.join(format!("{legacy}.cu")), "INVALID LEGACY OVERRIDE;").unwrap();
        std::fs::write(
            dir.join(format!("{legacy}.launch.toml")),
            "block = [128, 1, 1]\n",
        )
        .unwrap();
    }
    settings.kernels = Some(dir.clone());
    let live_dev = Device::guess(&settings);
    let g = graph_with(256, 4, 1, false, 0, false);
    let mut draws = Noise(0x1E6A_C400);
    for at in [run_of(0, 0, 80), run_of(0, 0, 16)] {
        let mut store = Store::default();
        let inputs = feeds_with(&at, 256, 4, false, &mut draws);
        let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
        let plan = lower(&g, 0, &sizes(at.len()), &live_dev).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            off < 1e-4,
            "legacy override leaked rows={} off={off:e}",
            at.len()
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
