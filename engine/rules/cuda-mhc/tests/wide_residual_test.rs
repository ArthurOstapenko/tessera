//! Fused multi-stream wide-residual lowering and CUDA parity tests.

use tessera_cuda_mhc as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::{Act, DType, Dim, DimName, EntryKind, Graph, Role, Shape, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load};
use tessera_lower::module::bare_bounds;
use tessera_lower::{Arg, Backend, Device, Pins, Settings, Source, knob_faults, lower};
use tessera_rule_cases::testing::cuda::cuda_settings;
use tessera_rule_cases::testing::{gpu_runs, tuned};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Model, Norm, Port, Tensor as TrTensor, Vector, Weights};

use DimName::{Hidden, Rows};
const STREAMS: DimName = DimName::named("Streams");
const CUDA_KS: [&str; 5] = [
    "cuda_wide_read",
    "cuda_wide_read_norm",
    "cuda_wide_write",
    "cuda_wide_write_read_norm",
    "cuda_wide_wr2_norm",
];
const ROCM_KS: [&str; 4] = [
    "rocm_wide_read",
    "rocm_wide_read_norm",
    "rocm_wide_write",
    "rocm_wide_write_read_norm",
];

#[derive(Weights)]
struct WideW {
    #[shape(STREAMS)]
    read_logit: Vector,
    #[shape(STREAMS)]
    write_logit: Vector,
    #[shape(STREAMS)]
    retention_logit: Vector,
    #[shape(Hidden)]
    gain: Norm,
}

fn wide_read(streams: &TrTensor, logit: &Vector) -> TrTensor {
    let w = logit
        .stored()
        .act(Act::Sigmoid)
        .reshape(vec![1u64.into(), STREAMS.into()]);
    streams.mix(1, &w.expand(0, Rows))
}

fn wide_write(s: &TrTensor, u: &TrTensor, wl: &Vector, rl: &Vector, mf: f32) -> TrTensor {
    let b = |x: TrTensor| {
        x.reshape(vec![1u64.into(), STREAMS.into(), 1u64.into()])
            .expand(0, Rows)
            .expand(2, Hidden)
    };
    let w = b(wl.stored().act(Act::Sigmoid).scale(2.0));
    let ret = b(rl
        .stored()
        .scale(-1.0)
        .act(Act::Sigmoid)
        .scale(-mf)
        .shift(1.0));
    let u = u
        .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
        .expand(1, STREAMS);
    s.mul(&ret).add(&u.mul(&w))
}

#[derive(Clone, Copy)]
enum Mode {
    Read,
    ReadNorm,
    Write,
    Fused(bool),
    FanOut,
    Dual(bool),
}

fn wide_graph(rows: u64, streams: u64, dim: u64, mode: Mode) -> Graph {
    let m = Model::new(
        [(Rows, rows), (STREAMS, streams), (Hidden, dim)]
            .map(|(n, v)| Dim::fixed(n, v))
            .into(),
    );
    let w: WideW = tessera_trace::declare(&m);
    let port = |s: Shape| Port {
        role: Role::Logits,
        ty: TensorType::new(s, DType::F32),
    };
    let (p_s, p_u) = (
        port([Rows, STREAMS, Hidden].into()),
        port([Rows, Hidden].into()),
    );
    let rn = |s: &TrTensor, l: &Vector, eps: f32| wide_read(s, l).rms_norm(&w.gain, eps);
    if matches!(mode, Mode::Read | Mode::ReadNorm) {
        let [s] = m.entry(EntryKind::Forward, [p_s]);
        let y = match mode {
            Mode::Read => wide_read(&s.scale(1.0), &w.read_logit),
            _ => rn(&s.scale(1.0), &w.read_logit, 1e-5),
        };
        return m.finish([(Role::Logits, &y)]);
    }
    let [s, u] = m.entry(EntryKind::Forward, [p_s, p_u]);
    let pre = s.scale(1.0);
    let next = wide_write(&pre, &u.scale(1.0), &w.write_logit, &w.retention_logit, 0.1);
    let eps_b = if matches!(mode, Mode::Dual(false)) {
        2e-5
    } else {
        1e-5
    };
    let (a, b) = (
        rn(&next, &w.read_logit, 1e-5),
        rn(&next, &w.retention_logit, eps_b),
    );
    let (pre_r, ns) = (rn(&pre, &w.retention_logit, 1e-5), next.scale(1.0));
    let o = |t| (Role::Logits, t);
    match mode {
        Mode::Write => m.finish([o(&next)]),
        Mode::Fused(false) => m.finish([o(&a)]),
        Mode::Fused(true) => m.finish([o(&a), o(&ns)]),
        Mode::FanOut => m.finish([o(&pre_r), o(&a), o(&ns)]),
        Mode::Dual(true) => m.finish([o(&a), o(&b), o(&ns)]),
        Mode::Dual(false) => m.finish([o(&a), o(&b)]),
        _ => unreachable!(),
    }
}

fn preset_dev(backend: &str, arch: &str) -> Device {
    Device::guess(&Settings::default())
        .on(Platform::preset(backend, arch).expect(arch))
        .pinned(full_pins(BF16_FORM))
}

fn draw(r: &mut Noise, sh: &[usize], sc: f32) -> Tensor {
    let n: usize = sh.iter().product();
    Tensor::f32(sh.to_vec(), (0..n).map(|_| r.draw() * sc).collect())
}

fn wide_weights(r: &mut Noise, s: usize, d: usize) -> Vec<Tensor> {
    [&[s][..], &[s], &[s], &[d]]
        .into_iter()
        .zip([0.8, 0.8, 0.8, 0.5])
        .map(|(sh, sc)| draw(r, sh, sc))
        .collect()
}

fn planned_kernels(g: &Graph, dev: &Device) -> Vec<&'static str> {
    lower(g, 0, &[], dev)
        .expect("lower wide_residual")
        .steps
        .iter()
        .map(|s| s.kernel.name())
        .collect()
}

fn check_plans(dev: &Device, ks: &[&str]) {
    for (mode, dim, want) in [
        (Mode::Read, 3072, ks[0]),
        (Mode::ReadNorm, 3072, ks[1]),
        (Mode::Write, 3072, ks[2]),
        (Mode::Fused(false), 3072, ks[3]),
        (Mode::Fused(true), 3072, ks[3]),
        (Mode::Fused(true), 5632, ks[3]),
        (Mode::Fused(true), 8192, ks[3]),
    ] {
        let got = planned_kernels(&wide_graph(4, 3, dim, mode), dev);
        assert!(got.contains(&want), "dim={dim} want={want} got={got:?}");
    }
}

fn check_cuda(g: &Graph, dev: &Device, want: &str, [t, cs, sm, dyn_sm]: [usize; 4]) -> Option<u64> {
    let plan = lower(g, 0, &[], dev).expect("lower");
    let st = plan.steps.iter().find(|s| s.kernel.name() == want).unwrap();
    let Source::Fixed { text, .. } = st.kernel.source() else {
        panic!("fixed source");
    };
    let pat = format!("#define WR_THREADS {t}\n#define WR_CACHE_SLOTS {cs}\n");
    assert!(text[Backend::Cuda].contains(&pat));
    let (n, l) = (st.kernel.needs(), st.kernel.load(0).unwrap());
    assert_eq!(
        (n.group_bytes, n.dynamic_shared, l.group_bytes),
        (sm, dyn_sm, (sm + dyn_sm) as f64)
    );
    st.kernel.load_key()
}

#[test]
fn wide_residual_plans() {
    let cu = include_str!("../src/wide_residual.cu");
    assert!(knob_faults().is_empty() && bare_bounds(cu, Backend::Cuda) == 0);
    let (dev, v100, t4) = (
        preset_dev("cuda", "sm_121"),
        preset_dev("cuda", "sm_70"),
        preset_dev("cuda", "sm_75"),
    );
    let (d768, d0) = (
        tuned(&dev, &["wide_residual:threads=768"]),
        tuned(&dev, &["wide_residual:cache_slots=0"]),
    );
    check_plans(&dev, &CUDA_KS);
    use Mode::{Dual, Fused, ReadNorm};
    let mut keys = Vec::new();
    for (r, d, m, dv, ki, cfg) in [
        (4, 3072, Fused(true), &dev, 3, [256, 3, 12_416, 0]),
        (1, 5632, Fused(true), &dev, 3, [512, 3, 24_736, 0]),
        (1, 5632, ReadNorm, &dev, 1, [512, 3, 24_672, 0]),
        (4, 12_288, ReadNorm, &dev, 1, [512, 0, 96, 0]),
        (4, 8192, Fused(true), &dev, 3, [512, 4, 32_928, 0]),
        (4, 12_288, Fused(true), &dev, 3, [512, 0, 160, 0]),
        (1, 5632, Fused(true), &d768, 3, [768, 2, 24_768, 0]),
        (4, 3072, Fused(true), &d0, 3, [256, 0, 128, 0]),
        (4, 3072, Fused(true), &v100, 3, [768, 1, 12_480, 0]),
        (4, 3072, Dual(true), &dev, 4, [256, 3, 0, 24_768]),
        (1, 5632, Dual(true), &dev, 4, [512, 3, 0, 49_408]),
        (1, 5632, Dual(false), &dev, 4, [512, 3, 0, 49_408]),
        (4, 8192, Dual(true), &dev, 4, [512, 4, 0, 65_792]),
        (4, 12_288, Dual(true), &dev, 4, [512, 0, 0, 256]),
        (1, 5632, Dual(true), &d0, 4, [512, 0, 0, 256]),
        (4, 3072, Dual(true), &v100, 4, [768, 1, 0, 24_896]),
    ] {
        let g = wide_graph(r, 3, d, m);
        keys.push(check_cuda(&g, dv, CUDA_KS[ki], cfg));
        assert!(ki != 4 || !planned_kernels(&g, dv).contains(&CUDA_KS[1]));
    }
    assert_ne!(keys[1], keys[6]);
    // sm_75 falls back when dual dynamic SMEM exceeds 64 KiB.
    let t4_8k = planned_kernels(&wide_graph(4, 3, 8192, Dual(true)), &t4);
    assert!(
        !t4_8k.contains(&CUDA_KS[4]) && t4_8k.contains(&CUDA_KS[3]) && t4_8k.contains(&CUDA_KS[1])
    );
    let g5 = wide_graph(1, 3, 5632, Fused(true));
    for bad in [
        &["wide_residual:threads=512", "wide_residual:cache_slots=8"][..],
        &["wide_residual:threads=300"],
    ] {
        assert!(
            !planned_kernels(&g5, &tuned(&dev, bad))
                .iter()
                .any(|k| k.starts_with("cuda_wide"))
        );
    }
}

fn eval_gpu(
    g: &Graph,
    dev: &Device,
    s: &Settings,
    w: &[Tensor],
    xs: &[Tensor],
) -> (Vec<&'static str>, Vec<Tensor>) {
    let plan = lower(g, 0, &[], dev).expect("lower");
    let names = plan.steps.iter().map(|st| st.kernel.name()).collect();
    let mut sess = open(plan, s).expect("open");
    for (idx, wt) in w.iter().enumerate() {
        sess.load(idx as u32, wt.view()).expect("load weight");
    }
    let refs: Vec<_> = xs.iter().map(Tensor::view).collect();
    (names, sess.run(&refs).expect("run gpu"))
}

fn run_case(
    rng: &mut Noise,
    s: &Settings,
    dev: &Device,
    (mode, rows, dim, want): (Mode, usize, usize, &str),
    (max_diff, min_cos): (f32, f32),
) {
    let (w, s_in) = (wide_weights(rng, 3, dim), draw(rng, &[rows, 3, dim], 0.5));
    let xs = match mode {
        Mode::Read | Mode::ReadNorm => vec![s_in],
        _ => vec![s_in, draw(rng, &[rows, dim], 0.5)],
    };
    let g = wide_graph(rows as u64, 3, dim as u64, mode);
    let (ks, actual) = eval_gpu(&g, dev, s, &w, &xs);
    assert!(ks.contains(&want), "dim={dim} want={want} got={ks:?}");
    for (got, want) in actual.iter().zip(run(&g, &w, 0, &xs).expect("run interp")) {
        let (gv, wv) = (got.view().to_f32().unwrap(), want.floats().unwrap());
        let (diff, cos) = (max_abs_diff(&gv, wv), cosine_f32(&gv, wv));
        assert!(gv.iter().all(|v| v.is_finite()) && diff <= max_diff && cos >= min_cos);
    }
}

fn full_pins(f: &'static dyn Load) -> Pins {
    Pins::all(f).activations(f).outputs(f)
}

fn tune_wr(dev: &Device, w: u8, cs: u8) -> Device {
    tuned(
        dev,
        &[
            &format!("rocm_wide_residual:waves64={w}"),
            &format!("rocm_wide_residual:cache_slots={cs}"),
        ],
    )
}

fn assert_exact(a: &[Tensor], b: &[Tensor]) {
    let f = |t: &Tensor| t.view().to_f32().unwrap();
    for (x, y) in a.iter().zip(b) {
        assert_eq!(max_abs_diff(&f(x), &f(y)), 0.0);
    }
}

#[test]
fn wide_residual_parity() {
    let Some(s) = cuda_settings() else { return };
    let mut rng = Noise(0x51A0_0777);
    for (form, tol) in [(F32_FORM, (5e-5, 0.999999)), (BF16_FORM, (3e-2, 0.9998))] {
        let dev = Device::guess(&s).pinned(full_pins(form));
        let (t768, unc) = (
            tuned(&dev, &["wide_residual:threads=768"]),
            tuned(&dev, &["wide_residual:cache_slots=0"]),
        );
        let u256 = tuned(&unc, &["wide_residual:threads=256"]);
        for (m, r, d, k) in [
            (Mode::Read, 1usize, 128usize, CUDA_KS[0]),
            (Mode::ReadNorm, 1, 5632, CUDA_KS[1]),
            (Mode::ReadNorm, 4, 3072, CUDA_KS[1]),
            (Mode::ReadNorm, 3, 5636, CUDA_KS[1]),
            (Mode::Write, 4, 3072, CUDA_KS[2]),
            (Mode::Fused(false), 1, 3072, CUDA_KS[3]),
            (Mode::Dual(false), 1, 5632, CUDA_KS[4]),
        ] {
            run_case(&mut rng, &s, &dev, (m, r, d, k), tol);
        }
        for (r, d, dv) in [
            (4, 3072, &dev),
            (1, 5632, &dev),
            (64, 5632, &dev),
            (3, 5636, &dev),
            (2, 8192, &dev),
            (2, 12_288, &dev),
            (5, 5632, &t768),
            (3, 5632, &u256),
        ] {
            run_case(&mut rng, &s, dv, (Mode::Fused(true), r, d, CUDA_KS[3]), tol);
            run_case(&mut rng, &s, dv, (Mode::Dual(true), r, d, CUDA_KS[4]), tol);
        }
        for mode in [Mode::ReadNorm, Mode::Fused(true), Mode::Dual(true)] {
            let g = wide_graph(3, 3, 5632, mode);
            let w = wide_weights(&mut rng, 3, 5632);
            let mut xs = vec![draw(&mut rng, &[3, 3, 5632], 0.5)];
            if !matches!(mode, Mode::ReadNorm) {
                xs.push(draw(&mut rng, &[3, 5632], 0.5));
            }
            let [(_, a), (_, b)] = [&dev, &unc].map(|d| eval_gpu(&g, d, &s, &w, &xs));
            assert_exact(&a, &b);
            if matches!(mode, Mode::Dual(true)) {
                let g0 = wide_graph(3, 3, 5632, Mode::Fused(true));
                let g1 = wide_graph(3, 3, 5632, Mode::ReadNorm);
                let (_, wr) = eval_gpu(&g0, &dev, &s, &w, &xs);
                let w1 = [w[2].clone(), w[1].clone(), w[2].clone(), w[3].clone()];
                let (_, rn) = eval_gpu(&g1, &dev, &s, &w1, &wr[1..2]);
                assert_exact(&a, &[wr[0].clone(), rn[0].clone(), wr[1].clone()]);
            }
        }
    }
}

#[test]
fn rocm_wide_residual_plans() {
    let cu = include_str!("../src/wide_residual.cu");
    assert!(knob_faults().is_empty() && bare_bounds(cu, Backend::Rocm) == 0);
    let dev = preset_dev("rocm", "gfx1151");
    check_plans(&dev, &ROCM_KS);
    let dual_rocm = planned_kernels(&wide_graph(4, 3, 3072, Mode::Dual(true)), &dev);
    assert!(dual_rocm.contains(&ROCM_KS[3]) && dual_rocm.contains(&ROCM_KS[1]));
    let fan = planned_kernels(&wide_graph(2048, 3, 3072, Mode::FanOut), &dev);
    assert!(fan.contains(&ROCM_KS[1]) && fan.contains(&ROCM_KS[3]) && !fan.contains(&ROCM_KS[2]));
    let g = wide_graph(1, 3, 3072, Mode::Fused(true));
    let no_wr = |gr: &Graph, d: &Device| {
        planned_kernels(gr, d)
            .iter()
            .all(|k| !k.starts_with("rocm_wide"))
    };
    assert!(no_wr(&g, &preset_dev("rocm", "gfx942")));
    assert!(no_wr(
        &wide_graph(1, 3, 3072, Mode::Read),
        &tune_wr(&dev, 16, 8)
    ));
    let d1 = tuned(&tune_wr(&dev, 8, 2), &["rocm_wide_residual:waves_per_eu=4"]);
    let [p0, p1] = [&dev, &d1].map(|d| lower(&g, 0, &[], d).expect("lower"));
    let [s0, s1] = [&p0, &p1].map(|p| {
        p.steps
            .iter()
            .find(|s| s.kernel.name() == ROCM_KS[3])
            .unwrap()
    });
    assert!(matches!(
        s0.kernel.launches(s0)[0].args.last(),
        Some(Arg::Value(b)) if b.as_slice() == 255u32.to_ne_bytes()
    ));
    let Source::Fixed { text, .. } = s1.kernel.source() else {
        panic!("fixed source");
    };
    let src = text[Backend::Rocm];
    assert!(
        src.contains("#define WR_THREADS 512\n")
            && src.contains("#define WR_CACHE_SLOTS 2\n")
            && src.contains("#define ROCM_WR_WAVES 4\n")
            && s0.kernel.load_key() != s1.kernel.load_key()
    );
}

#[test]
fn rocm_wide_residual_parity() {
    let Some(s) = gpu_runs(Backend::Rocm) else {
        return;
    };
    let (mut rng, base) = (Noise(0x51A0_0777), Device::guess(&s));
    if base.platform.limits.lanes != 32 {
        return;
    }
    for (form, tol) in [(F32_FORM, (5e-5, 0.999999)), (BF16_FORM, (3e-2, 0.9998))] {
        let dev = base.clone().pinned(full_pins(form));
        let alt = tune_wr(&dev, 8, 2);
        for (mode, rows, dim, use_alt, want) in [
            (Mode::Read, 1usize, 128usize, false, ROCM_KS[0]),
            (Mode::ReadNorm, 4, 3072, false, ROCM_KS[1]),
            (Mode::ReadNorm, 2, 5632, false, ROCM_KS[1]),
            (Mode::Write, 4, 3072, false, ROCM_KS[2]),
            (Mode::Fused(false), 1, 3072, false, ROCM_KS[3]),
            (Mode::Fused(true), 132, 3072, false, ROCM_KS[3]),
            (Mode::Fused(true), 2, 5632, false, ROCM_KS[3]),
            (Mode::Fused(true), 2, 8192, false, ROCM_KS[3]),
            (Mode::FanOut, 4, 3072, false, ROCM_KS[3]),
            (Mode::Fused(true), 4, 3072, true, ROCM_KS[3]),
        ] {
            let d = if use_alt { &alt } else { &dev };
            run_case(&mut rng, &s, d, (mode, rows, dim, want), tol);
        }
    }
    let bf = base.pinned(full_pins(BF16_FORM));
    let (g, dim) = (wide_graph(1, 2, 3072, Mode::Fused(true)), 3072usize);
    let (w, mut sv) = (vec![0.0; 2], vec![1.0f32; dim]);
    sv.extend(vec![-1.0f32; dim]);
    let wt = [
        Tensor::f32(vec![2], w.clone()),
        Tensor::f32(vec![2], w),
        Tensor::f32(vec![2], vec![100.0; 2]),
        Tensor::f32(vec![dim], vec![1.0; dim]),
    ];
    let ins = [
        Tensor::f32(vec![1, 2, dim], sv),
        Tensor::f32(vec![1, dim], vec![1.0 / 256.0; dim]),
    ];
    let [(_, a), (_, b)] = [&bf, &tune_wr(&bf, 2, 1)].map(|d| eval_gpu(&g, d, &s, &wt, &ins));
    assert!((a[0].view().to_f32().unwrap()[0] - 0.5254).abs() < 1e-2);
    assert_exact(&a, &b);
}
