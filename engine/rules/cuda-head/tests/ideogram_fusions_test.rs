//! Live CUDA parity tests for Ideogram 4.6 fused kernels.

use tessera_cuda_head as _;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::DimName::{Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName, Graph, Mask, TensorType as TT};
use tessera_interp::{Tensor, run as interp_run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, Weight, named};
use tessera_lower::{Compute, Device, Pins, Plan, Platform, Settings, Wants, lower, lower_upto};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::cosine_f32;
use tessera_trace::{EntryKind::Forward, Linear, Model, Norm, PathSeg, Port, Role, Vector};

struct Rng(u64);

impl Rng {
    fn next_f32(&mut self, scale: f32) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((((x >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale)).collect()
    }
}

fn pack_tensor(shape: Vec<usize>, vals: &[f32], bf16: bool) -> Tensor {
    if bf16 {
        Tensor::from_bytes(shape, DType::Bf16, &BF16_FORM.pack(vals))
    } else {
        Tensor::f32(shape, vals.to_vec())
    }
}

fn as_f32(t: &Tensor) -> Vec<f32> {
    t.view().to_f32().unwrap()
}

/// Knobs the Ideogram recipes set, as `kernel:knob`.
const IDEOGRAM: &str = "cuda_adaln:enable cuda_dual_swiglu_mxfp8:enable cuda_flash_d512:enable \
    cuda_group_norm:enable cuda_mm_mxfp8_128_multi:fused_readers \
    cuda_nvfp4_dual:enable cuda_nvfp4_mm:enable \
    cuda_qkv_norm_mrope:enable cuda_swiglu_mxfp8:enable fast_mm_mxfp8_mx8:tile_rereads \
    near_narrow_cuda:enable";

/// `dev` with every Ideogram knob at `value`.
fn ideogram(mut dev: Device, value: u8) -> Device {
    for spot in IDEOGRAM.split_whitespace() {
        dev.knobs.parse(&format!("{spot}={value}")).unwrap();
    }
    dev
}

fn test_dev(gpu: Option<&Settings>, form: &'static dyn Load) -> Device {
    let pins = Pins::default().activations(form).outputs(form);
    let dev = gpu.map_or_else(
        || Device::default().on(Platform::preset("cuda", "sm_121").unwrap()),
        Device::guess,
    );
    let ideogram_bars = "adaln group_norm group_norm_merge group_norm_silu group_norm_stats";
    let dev = ideogram_bars.split_whitespace().fold(dev, Device::without);
    ideogram(dev.pinned(pins).with_compute(Compute::Bf16), 1)
}

fn kp(shape: Vec<DimExpr>, dt: DType) -> Port {
    Port {
        role: Role::Keys,
        ty: TT::new(shape, dt),
    }
}

fn lower_has(g: &Graph, dims: &[(DimName, u64)], dev: &Device, want: &str) -> Plan {
    // Other models lack the knobs and keep the default rules.
    let plain = lower(g, 0, dims, &ideogram(dev.clone(), 0)).unwrap();
    let gates = IDEOGRAM
        .split_whitespace()
        .filter_map(|s| s.strip_suffix(":enable"));
    let opted: Vec<_> = (plain.steps.iter())
        .filter(|s| gates.clone().any(|k| s.rule.starts_with(k)))
        .collect();
    assert!(opted.is_empty(), "{want}: opt-in rules ran unasked");
    let plan = lower(g, 0, dims, dev).unwrap();
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(names.contains(&want), "expected {want}, got {names:?}");
    plan
}

fn check_close(got: &[f32], want: &[f32], min_cos: f32, max_rel: f32, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}: length mismatch");
    let cos = cosine_f32(got, want);
    let max_abs = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let rms = (want.iter().map(|v| v * v).sum::<f32>() / want.len().max(1) as f32).sqrt();
    let rel = max_abs / rms.max(1e-3);
    assert!(
        cos >= min_cos && rel <= max_rel,
        "{tag}: cos={cos:.6} max_abs={max_abs:.4e} rel={rel:.4e}"
    );
}

fn mxfp8_dev(
    gpu: Option<&Settings>,
    form: &'static dyn Load,
) -> Option<(Device, &'static dyn Load)> {
    let mx8 = named("mxfp8")?;
    let pins = Pins::all(mx8).activations(form).outputs(form);
    let dev = test_dev(gpu, form).pinned(pins);
    mx_tiles(&dev).then_some((dev, mx8))
}

/// The same device, opted in to FP8 attention.
fn fp8_on(mut dev: Device) -> Device {
    dev.knobs.parse("flash_packed_d256_fp8:enable=1").unwrap();
    dev
}

fn has(plan: &Plan, kernel: &str) -> bool {
    plan.steps.iter().any(|s| s.kernel.name() == kernel)
}

/// Warp-specialized GEMMs under `rule`, on small tiles too.
fn ws_dev(mut dev: Device, rule: &str, dense_max_k: usize) -> Device {
    let kvs = format!("ws:min_rows=128 ws:attn_out=1 ws:dense_max_k={dense_max_k}");
    for kv in kvs.split(' ').chain(["prefill:min_groups_128=1"]) {
        dev.knobs.parse(&format!("cuda_mm_mxfp8_{kv}")).unwrap();
    }
    dev.favoring(rule)
}

fn mx_tiles(dev: &Device) -> bool {
    let ok = dev.platform.mxfp8_tile().is_some();
    if !ok {
        eprintln!("skip: the device has no MXFP8 tiles");
    }
    ok
}

fn pt(shape: &[usize], vals: &[f32], bf16: bool) -> Tensor {
    pack_tensor(shape.to_vec(), vals, bf16)
}

fn check_out(got: &[Tensor], want: &[Tensor], i: usize, cos: f32, rel: f32, tag: &str) {
    let (g, w) = (as_f32(&got[i]), want[i].floats().unwrap());
    check_close(&g, w, cos, rel, tag);
    // One wrong MX scale byte shows in its own row.
    let width = *want[i].shape.last().unwrap();
    let rows = g.chunks_exact(width).zip(w.chunks_exact(width));
    let worst = rows.map(|(a, b)| cosine_f32(a, b)).fold(1.0, f32::min);
    assert!(worst >= 0.99, "{tag}: worst row cos={worst:.5}");
}
fn run_gpu(plan: Plan, s: &Settings, ins: &[Tensor]) -> Vec<Tensor> {
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    open(plan, s).unwrap().run(&views).unwrap()
}

fn run_mx8(
    plan: Plan,
    s: &Settings,
    mx8: &'static dyn Load,
    ws: &[&[f32]],
    ins: &[Tensor],
) -> Vec<Tensor> {
    let mut r = open(plan, s).unwrap();
    for (i, v) in ws.iter().enumerate() {
        r.load_weight(i as u32, &Weight::Packed(mx8, mx8.pack(v)))
            .unwrap();
    }
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    r.run(&views).unwrap()
}

/// Reference weights with the MXFP8 kernels' rounding.
fn mx_ref(mx8: &dyn Load, shape: &[usize], v: &[f32]) -> Tensor {
    Tensor::f32(shape.to_vec(), mx8.roundtrip(v))
}

fn lin(m: &Model, nm: &str, r: usize, c: usize, dt: DType) -> Linear {
    Linear::of(m.weight(
        &[PathSeg::Field(nm.into())],
        TT::new(vec![(r as u64).into(), (c as u64).into()], dt),
    ))
}

fn adaln_build(w: usize, n_out: usize, dt: DType, kind: u8) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 512)]);
    let ws = match kind {
        1 => (None, None, Some(lin(&m, "w", n_out, w, dt))),
        2 => (
            Some(lin(&m, "w1", 6 * n_out, w, dt)),
            Some(lin(&m, "w3", 6 * n_out, w, dt)),
            Some(lin(&m, "w2", n_out, 6 * n_out, dt)),
        ),
        _ => (None, None, None),
    };
    let [x, branch, w_post, w_pre, mod4] = m.entry(
        Forward,
        [
            kp(vec![Rows.into(), (w as u64).into()], dt),
            kp(vec![Rows.into(), (w as u64).into()], dt),
            kp(vec![(w as u64).into()], dt),
            kp(vec![(w as u64).into()], dt),
            kp(vec![1u64.into(), ((4 * w) as u64).into()], dt),
        ],
    );
    let m4 = mod4.reshape(vec![((4 * w) as u64).into()]);
    let raw_g = m4.slice(0, w as u64, w as u64);
    let gate = Vector::of(if kind >= 2 {
        raw_g
    } else {
        raw_g.act(Act::Tanh)
    });
    let scale = Vector::of(m4.slice(0, (2 * w) as u64, w as u64));
    let mid = x.add(&branch.rms_norm(&Norm::of(w_post), 1e-5).mul_vector(&gate));
    let n2 = mid.rms_norm(&Norm::of(w_pre), 1e-5);
    let h = n2.mul_vector(&scale).add(&n2);
    let out = match ws {
        (Some(w1), Some(w3), Some(w2)) => {
            h.matmul(&w1).act(Act::Silu).mul(&h.matmul(&w3)).matmul(&w2)
        }
        (_, _, Some(wo)) => h.matmul(&wo),
        _ => h,
    };
    m.finish_many(&[(Role::Logits, &out), (Role::Taps, &mid)][..2 - usize::from(kind == 1)])
}

fn check_attn_rel(got: &[f32], want: &[f32], hd: usize, min_cos: f32, max_rel: f32, tag: &str) {
    let cos = cosine_f32(got, want);
    let rel = got
        .chunks_exact(hd)
        .zip(want.chunks_exact(hd))
        .fold(0.0f32, |mx, (gr, wr)| {
            let rms = (wr.iter().map(|v| v * v).sum::<f32>() / hd as f32)
                .sqrt()
                .max(1e-2);
            gr.iter()
                .zip(wr)
                .fold(mx, |m, (&a, &b)| m.max((a - b).abs() / b.abs().max(rms)))
        });
    assert!(
        cos >= min_cos && rel <= max_rel,
        "{tag}: cos={cos:.6} max_rel={rel:.4}"
    );
}

fn cuda_run() -> Option<Settings> {
    runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Cuda) && picked() == Some(Cuda))
}

#[test]
fn adaln_residual() {
    let gpu = cuda_run();
    let w = 4608;
    let graph = adaln_build(w, 0, DType::Bf16, 3);
    let mut dev = test_dev(gpu.as_ref(), BF16_FORM);
    let x = pt(&[1, w], &vec![1.0; w], true);
    let weight = pt(&[w], &vec![1.0; w], true);
    let mut scales = vec![0.0; 4 * w];
    scales[w..2 * w].fill(197.0 / 65536.0);
    let m = pt(&[1, 4 * w], &scales, true);
    let inputs = [x.clone(), x, weight.clone(), weight, m];
    for (legacy, expected) in [(false, 1.0), (true, 255.0 / 256.0)] {
        if legacy {
            dev.knobs.set("cuda_adaln:legacy_rms", 1).unwrap();
        }
        let plan = lower_has(&graph, &[(Rows, 1)], &dev, "cuda_adaln_fused_save");
        if let Some(s) = &gpu {
            let got = run_gpu(plan, s, &inputs);
            assert!(as_f32(&got[0]).iter().all(|&y| y == expected));
            assert!(as_f32(&got[1]).iter().all(|&y| y == 1.0));
        }
    }
}

#[test]
fn adaln_fused_cuda_parity() {
    let (gpu, rows) = (cuda_run(), 37usize);
    // Past 5120 the generic kernel reloads or recomputes the sum.
    for width in [4608, 6656, 9216] {
        for (bf16, form, dt, min_cos, max_rel) in [
            (false, F32_FORM, DType::F32, 0.999_99, 1e-3),
            (true, BF16_FORM, DType::Bf16, 0.999_5, 0.06),
        ] {
            let dev = test_dev(gpu.as_ref(), form);
            let plan = lower_has(
                &adaln_build(width, 0, dt, 0),
                &[(Rows, rows as u64)],
                &dev,
                "cuda_adaln_fused_save",
            );
            let Some(s) = &gpu else { continue };
            let mut rng = Rng(0xAD41_0001);
            let (x, b, wp, wn, m4) = (
                rng.vec(rows * width, 0.7),
                rng.vec(rows * width, 0.7),
                rng.vec(width, 0.7),
                rng.vec(width, 0.7),
                rng.vec(4 * width, 0.7),
            );
            let inputs = |mode| {
                [
                    pt(&[rows, width], &x, mode),
                    pt(&[rows, width], &b, mode),
                    pt(&[width], &wp, mode),
                    pt(&[width], &wn, mode),
                    pt(&[1, 4 * width], &m4, mode),
                ]
            };
            let g = adaln_build(width, 0, DType::F32, 0);
            let want = interp_run(&g, &[], 0, &inputs(false)).unwrap();
            let got = run_gpu(plan, s, &inputs(bf16));
            for (i, tag) in [(0, "adaln out"), (1, "adaln sum")] {
                let (g, w) = (as_f32(&got[i]), want[i].floats().unwrap());
                check_close(&g, w, min_cos, max_rel, tag);
            }
        }
    }
}

fn qkv_mrope_graph(heads: u64, hd: u64, dt: DType) -> Graph {
    let h = heads * hd;
    let m = Model::new(vec![Dim::bounded(Rows, 128)]);
    let p_coords = Port {
        role: Role::Positions,
        ty: TT::new(vec![Rows.into(), 3u64.into()], DType::U32),
    };
    let x = kp(vec![Rows.into(), (3 * h).into()], dt);
    let w = kp(vec![hd.into()], dt);
    let [qkv, wq, wk, coords] = m.entry(Forward, [x, w.clone(), w, p_coords]);
    let rotate = |off: u64, weight| {
        qkv.slice(1, off, h)
            .reshape(vec![Rows.into(), heads.into(), hd.into()])
            .rms_norm(&Norm::of(weight), 1e-5)
            .mrope(&coords, 5e6, [88, 20, 20], true)
    };
    let (q, k) = (rotate(0, wq), rotate(h, wk));
    m.finish([(Role::Logits, &q), (Role::Taps, &k)])
}

#[test]
fn qkv_mrope_parity() {
    let gpu = cuda_run();
    let (rows, heads, hd) = (29usize, 18usize, 256usize);
    let h = heads * hd;
    // The kernel rounds each angle to f32, as PyTorch does.
    for (bf16, form, dt, min_cos, max_rel) in [
        (false, F32_FORM, DType::F32, 0.999_99, 0.03),
        (true, BF16_FORM, DType::Bf16, 0.999_5, 0.05),
    ] {
        let dev = test_dev(gpu.as_ref(), form);
        let plan = lower_has(
            &qkv_mrope_graph(heads as u64, hd as u64, dt),
            &[(Rows, rows as u64)],
            &dev,
            "cuda_qkv_norm_mrope_qk",
        );
        let Some(s) = &gpu else { continue };
        let mut rng = Rng(0x909E_2026);
        let qkv = rng.vec(rows * 3 * h, 0.8);
        let wq: Vec<f32> = rng.vec(hd, 0.5).into_iter().map(|v| v + 1.0).collect();
        let wk: Vec<f32> = rng.vec(hd, 0.5).into_iter().map(|v| v + 1.0).collect();
        let coords: Vec<u32> = (0..rows as u32)
            .flat_map(|r| [r, 65536 + r * 3, 65536 + r * 5])
            .collect();
        let inputs = |mode| {
            [
                pt(&[rows, 3 * h], &qkv, mode),
                pt(&[hd], &wq, mode),
                pt(&[hd], &wk, mode),
                Tensor::u32(vec![rows, 3], coords.clone()),
            ]
        };
        let g = qkv_mrope_graph(heads as u64, hd as u64, DType::F32);
        let want = interp_run(&g, &[], 0, &inputs(false)).unwrap();
        let got = run_gpu(plan, s, &inputs(bf16));
        for (i, tag) in [(0, "qkv q"), (1, "qkv k")] {
            let (g, w) = (as_f32(&got[i]), want[i].floats().unwrap());
            check_close(&g, w, min_cos, max_rel, tag);
        }
    }
}

#[test]
fn swiglu_mxfp8_cuda_parity() {
    let gpu = cuda_run();
    let Some((dev, mx8)) = mxfp8_dev(gpu.as_ref(), BF16_FORM) else {
        return;
    };
    let (m_rows, k, n) = (193usize, 512usize, 256usize);
    let mk_graph = |dt: DType| {
        let m = Model::new(vec![Dim::bounded(Rows, 512)]);
        let w = lin(&m, "w", n, k, dt);
        let p = kp(vec![Rows.into(), (k as u64).into()], dt);
        let [gate, up] = m.entry(Forward, [p.clone(), p]);
        m.finish([(Role::Logits, &gate.act(Act::Silu).mul(&up).matmul(&w))])
    };
    let plan = lower_has(
        &mk_graph(DType::Bf16),
        &[(Rows, m_rows as u64)],
        &dev,
        "cuda_swiglu_mxfp8_prep",
    );
    let Some(s) = &gpu else { return };
    let mut rng = Rng(0x5716_0001);
    let (gv, uv, wv) = (
        rng.vec(m_rows * k, 0.8),
        rng.vec(m_rows * k, 0.8),
        rng.vec(n * k, 0.25),
    );
    let want = interp_run(
        &mk_graph(DType::F32),
        &[mx_ref(mx8, &[n, k], &wv)],
        0,
        &[
            Tensor::f32(vec![m_rows, k], gv.clone()),
            Tensor::f32(vec![m_rows, k], uv.clone()),
        ],
    )
    .unwrap();
    let ins = [
        pack_tensor(vec![m_rows, k], &gv, true),
        pack_tensor(vec![m_rows, k], &uv, true),
    ];
    let got = run_mx8(plan, s, mx8, &[&wv], &ins);
    check_out(&got, &want, 0, 0.995, 0.16, "swiglu mxfp8");
}

#[test]
fn flash_d512_cuda_parity() {
    let gpu = cuda_run();
    let (n_tok, most, d) = (137usize, 256usize, 512usize);
    let mk_graph = |dt: DType| {
        let m = Model::new(vec![Dim::bounded(Seqs, 1), Dim::bounded(Rows, most as u64)]);
        let p = kp(
            vec![Seqs.into(), Rows.into(), 1u64.into(), 512u64.into()],
            dt,
        );
        let [q, k, v] = m.entry(Forward, [p.clone(), p.clone(), p]);
        let o = m.attend(Mask::Bidirectional, 1.0 / 512f32.sqrt(), [&q, &k, &v], None);
        m.finish([(Role::Logits, &o)])
    };
    let dev = test_dev(gpu.as_ref(), BF16_FORM);
    let g = mk_graph(DType::Bf16);
    let plan = lower_has(
        &g,
        &[(Seqs, 1), (Rows, n_tok as u64)],
        &dev,
        "cuda_flash_d512",
    );
    // Rows bound at launch: padding keys stay unread.
    let at = [(Seqs, 1), (Rows, most as u64)];
    let bound = lower_upto(&g, 0, Wants::ALL, &at, &[Rows], &dev).unwrap();
    assert!(
        bound
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_flash_d512")
    );
    let Some(s) = &gpu else { return };
    let mut rng = Rng(0xD512_0001);
    let len = n_tok * d;
    let vals = [rng.vec(len, 0.7), rng.vec(len, 0.7), rng.vec(len, 0.7)];
    let ins = |rows: usize, bf16: bool| {
        vals.clone().map(|mut v| {
            v.resize(rows * d, 4.0);
            pack_tensor(vec![1, rows, 1, d], &v, bf16)
        })
    };
    let want = interp_run(&mk_graph(DType::F32), &[], 0, &ins(n_tok, false)).unwrap();
    let want = want[0].floats().unwrap();
    let got = run_gpu(plan, s, &ins(n_tok, true));
    check_close(&as_f32(&got[0]), want, 0.999_5, 0.06, "flash_d512");
    // Q rounded once: other bits, the same bound.
    let mut raw = dev.clone();
    raw.knobs.parse("cuda_flash_d512:raw_q=1").unwrap();
    let plan = lower(&g, 0, &[(Seqs, 1), (Rows, n_tok as u64)], &raw).unwrap();
    let raw = run_gpu(plan, s, &ins(n_tok, true));
    assert!(raw[0].bytes() != got[0].bytes(), "raw_q kept the bits");
    check_close(&as_f32(&raw[0]), want, 0.999_5, 0.06, "flash_d512 raw_q");
    let mut r = open(bound, s).unwrap();
    r.bind(Rows, n_tok as u32);
    let padded = ins(most, true);
    let got = r
        .run(&padded.iter().map(Tensor::view).collect::<Vec<_>>())
        .unwrap();
    check_close(
        &as_f32(&got[0])[..len],
        want,
        0.999_5,
        0.06,
        "flash_d512 bound",
    );
}

#[test]
fn packed_fp8_parity() {
    let gpu = cuda_run();
    let (heads, hd) = (8usize, 256usize);
    let mk_graph = |dt: DType, causal: bool| {
        let m = Model::new(vec![Dim::bounded(Rows, 1024)]);
        let p = kp(
            vec![Rows.into(), (heads as u64).into(), (hd as u64).into()],
            dt,
        );
        let pb = Port {
            role: Role::Positions,
            ty: TT::new(vec![Rows.into(), 2u64.into()], DType::U32),
        };
        let [q, k, v, bounds] = m.entry(Forward, [p.clone(), p.clone(), p, pb]);
        let o = m.attend_packed(causal, 1.0 / (hd as f32).sqrt(), [&q, &k, &v], &bounds);
        m.finish([(Role::Logits, &o)])
    };
    // FP8 needs the opt-in and never serves causal attention.
    let fp8 = |s: &tessera_lower::Step| s.kernel.name().starts_with("flash_packed_d256_fp8");
    let plain = test_dev(gpu.as_ref(), BF16_FORM);
    for (causal, dev) in [(true, fp8_on(plain.clone())), (false, plain)] {
        let cp = lower(&mk_graph(DType::Bf16, causal), 0, &[(Rows, 768)], &dev).unwrap();
        assert!(!cp.steps.iter().any(fp8), "FP8 attention, causal={causal}");
    }
    // 389 rows end inside a warp, so its lanes split.
    for (rows, bf16, form, dt) in [
        (768usize, true, BF16_FORM, DType::Bf16),
        (389, true, BF16_FORM, DType::Bf16),
        (768, false, F32_FORM, DType::F32),
    ] {
        let bnd: Vec<u32> = (0..rows as u32)
            .flat_map(|r| match r {
                400 => [400, 400],
                0..317 => [0, 317],
                _ => [317, rows as u32],
            })
            .collect();
        let dev = fp8_on(test_dev(gpu.as_ref(), form));
        if !mx_tiles(&dev) {
            return;
        }
        let name = "flash_packed_d256_fp8";
        let plan = lower_has(&mk_graph(dt, false), &[(Rows, rows as u64)], &dev, name);
        let Some(s) = &gpu else { continue };
        let mut rng = Rng(0xF825_6001);
        let len = rows * heads * hd;
        let (mut qv, kv, mut vv) = (rng.vec(len, 0.9), rng.vec(len, 0.9), rng.vec(len, 0.9));
        // Big V rows and peaky Q rows: P underflows E4M3.
        for (x, lo) in [(&mut vv, 64), (&mut qv, 128)] {
            for v in &mut x[(lo * heads * hd)..((lo + 64) * heads * hd)] {
                *v *= 8.0;
            }
        }
        let sh = vec![rows, heads, hd];
        let bt = Tensor::u32(vec![rows, 2], bnd.clone());
        let inputs = |mode| {
            [
                pt(&sh, &qv, mode),
                pt(&sh, &kv, mode),
                pt(&sh, &vv, mode),
                bt.clone(),
            ]
        };
        let g = mk_graph(DType::F32, false);
        let want = interp_run(&g, &[], 0, &inputs(false)).unwrap();
        let got = run_gpu(plan, s, &inputs(bf16));
        check_attn_rel(
            &as_f32(&got[0]),
            want[0].floats().unwrap(),
            hd,
            0.997,
            0.6,
            "packed_fp8",
        );
    }
}

#[test]
fn cuda_group_norm_parity() {
    let gpu = cuda_run();
    // 65536 pixels pass the 192 stats-tile cap.
    let cases = [
        (65536, 128, 32, true, true, BF16_FORM, DType::Bf16),
        (512, 512, 32, false, true, BF16_FORM, DType::Bf16),
        (1000, 256, 32, true, true, BF16_FORM, DType::Bf16),
        (256, 128, 32, true, false, F32_FORM, DType::F32),
    ];
    for (pixels, width, groups, silu, bf16, form, dt) in cases {
        let [p_d, w_d, g_d, per_d]: [DimExpr; 4] = [
            (pixels as u64).into(),
            (width as u64).into(),
            (groups as u64).into(),
            ((width / groups) as u64).into(),
        ];
        let mk_graph = |in_dt: DType| {
            let m = Model::new(vec![Dim::bounded(Seqs, 2)]);
            let w_p = kp(vec![w_d.clone()], in_dt);
            let [x, w, b] = m.entry(
                Forward,
                [
                    kp(vec![Seqs.into(), p_d.clone(), w_d.clone()], in_dt),
                    w_p.clone(),
                    w_p,
                ],
            );
            let back = x
                .add(&x)
                .reshape(vec![Seqs.into(), p_d.clone(), g_d.clone(), per_d.clone()])
                .permute(&[0, 2, 1, 3])
                .reshape(vec![
                    Seqs.into(),
                    g_d.clone(),
                    ((pixels * width / groups) as u64).into(),
                ])
                .center()
                .rms(1e-6)
                .reshape(vec![Seqs.into(), g_d.clone(), p_d.clone(), per_d.clone()])
                .permute(&[0, 2, 1, 3])
                .reshape(vec![Seqs.into(), p_d.clone(), w_d.clone()]);
            let aff = back.mul_vector(&Vector::of(w)).add_vector(&Vector::of(b));
            m.finish([(Role::Logits, &if silu { aff.act(Act::Silu) } else { aff })])
        };
        let want_k = if silu {
            "cuda_group_norm_silu"
        } else {
            "cuda_group_norm"
        };
        let dev = test_dev(gpu.as_ref(), form);
        let plan = lower_has(&mk_graph(dt), &[(Seqs, 1)], &dev, want_k);
        for s in plan.steps.iter().filter(|s| s.kernel.name() == want_k) {
            assert!((s.write.at(0) == s.reads[0].at(0)) == bf16, "w={width}");
        }
        let Some(s) = &gpu else { continue };
        let mut rng = Rng(0x6900_4099 ^ (width as u64));
        // Distinct mean and spread per group show a wrong map.
        let group = |i: usize| (i % width / (width / groups)) as f32;
        let xv = rng.vec(pixels * width, 1.5).into_iter().enumerate();
        let xv = xv.map(|(i, v)| v * (0.25 + 0.08 * group(i)) + 4.0 + 0.7 * group(i));
        let [xv, wv, bv] = [xv.collect(), rng.vec(width, 1.2), rng.vec(width, 0.4)]
            .map(|v| if bf16 { BF16_FORM.roundtrip(&v) } else { v });
        let want = interp_run(
            &mk_graph(DType::F32),
            &[],
            0,
            &[
                Tensor::f32(vec![1, pixels, width], xv.clone()),
                Tensor::f32(vec![width], wv.clone()),
                Tensor::f32(vec![width], bv.clone()),
            ],
        )
        .unwrap();
        let got = run_gpu(
            plan,
            s,
            &[
                pack_tensor(vec![1, pixels, width], &xv, bf16),
                pack_tensor(vec![width], &wv, bf16),
                pack_tensor(vec![width], &bv, bf16),
            ],
        );
        let max_err = as_f32(&got[0])
            .iter()
            .zip(want[0].floats().unwrap())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            max_err <= if bf16 { 0.02 } else { 1e-4 },
            "gn w={width} max_err={max_err:.6}"
        );
    }
}

#[test]
fn dual_swiglu_mxfp8_parity() {
    let gpu = cuda_run();
    // Odd `k_in / 256`, two swizzle groups, a partial `w2` tile.
    let (k_in, n_ffn, n_out) = (768usize, 1536usize, 272usize);
    // `ws`: the most `k` that packs weight rows.
    for (rows, bf16, form, dt, ws) in [
        (193usize, true, BF16_FORM, DType::Bf16, None),
        (193, false, F32_FORM, DType::F32, None),
        (320, true, BF16_FORM, DType::Bf16, Some(8192)),
        (320, true, BF16_FORM, DType::Bf16, Some(0)),
    ] {
        let Some((dev, mx8)) = mxfp8_dev(gpu.as_ref(), form) else {
            return;
        };
        let dev = ws.map_or(dev.clone(), |d| ws_dev(dev, "cuda_dual_swiglu_mxfp8", d));
        let want_kernel =
            ["cuda_dual_swiglu_mxfp8", "cuda_dual_swiglu_mxfp8_ws"][usize::from(ws.is_some())];
        let mk = |in_dt: DType| {
            let m = Model::new(vec![Dim::bounded(Rows, 512)]);
            let (w1, w3, w2) = (
                lin(&m, "w1", n_ffn, k_in, in_dt),
                lin(&m, "w3", n_ffn, k_in, in_dt),
                lin(&m, "w2", n_out, n_ffn, in_dt),
            );
            let [x] = m.entry(
                Forward,
                [kp(vec![Rows.into(), (k_in as u64).into()], in_dt)],
            );
            m.finish([(
                Role::Logits,
                &x.matmul(&w1).act(Act::Silu).mul(&x.matmul(&w3)).matmul(&w2),
            )])
        };
        let plan = lower_has(&mk(dt), &[(Rows, rows as u64)], &dev, want_kernel);
        assert_eq!(
            has(&plan, "cuda_mm_mxfp8_ws"),
            ws.is_some(),
            "partial w2 tile"
        );
        let Some(s) = &gpu else { continue };
        let mut rng = Rng(0xD5A1_9001 ^ (rows as u64) ^ u64::from(bf16));
        let (xv, w1v, w3v, w2v) = (
            rng.vec(rows * k_in, 0.7),
            rng.vec(n_ffn * k_in, 0.2),
            rng.vec(n_ffn * k_in, 0.2),
            rng.vec(n_out * n_ffn, 0.2),
        );
        let want = interp_run(
            &mk(DType::F32),
            &[
                mx_ref(mx8, &[n_ffn, k_in], &w1v),
                mx_ref(mx8, &[n_ffn, k_in], &w3v),
                mx_ref(mx8, &[n_out, n_ffn], &w2v),
            ],
            0,
            &[Tensor::f32(vec![rows, k_in], xv.clone())],
        )
        .unwrap();
        let got = run_mx8(
            plan,
            s,
            mx8,
            &[&w1v, &w3v, &w2v],
            &[pack_tensor(vec![rows, k_in], &xv, bf16)],
        );
        check_out(&got, &want, 0, 0.996, 0.25, "dual_swiglu");
    }
}

#[test]
fn adaln_mxfp8_mm_parity() {
    let gpu = cuda_run();
    let Some((dev, mx8)) = mxfp8_dev(gpu.as_ref(), BF16_FORM) else {
        return;
    };
    // Wide ws GEMMs, 64-row tail. Kind 1 recomputes sums.
    let dev_mm = ws_dev(dev.clone(), "cuda_adaln_mxfp8_mm", 16384);
    let (rows, w, n_out) = (320usize, 8704usize, 128usize);
    let mk_pre = |dt: DType| {
        let m = Model::new(vec![Dim::bounded(Rows, 512)]);
        let wo = lin(&m, "w", n_out, w, dt);
        let [x, w_pre, scale] = m.entry(
            Forward,
            [
                kp(vec![Rows.into(), (w as u64).into()], dt),
                kp(vec![(w as u64).into()], dt),
                kp(vec![(w as u64).into()], dt),
            ],
        );
        let n1 = x.rms_norm(&Norm::of(w_pre), 1e-5);
        m.finish([(
            Role::Logits,
            &n1.mul_vector(&Vector::of(scale)).add(&n1).matmul(&wo),
        )])
    };
    let dims = [(Rows, rows as u64)];
    let plan_mm = lower_has(
        &adaln_build(w, n_out, DType::Bf16, 1),
        &dims,
        &dev_mm,
        "cuda_adaln_mxfp8_prep_fused",
    );
    let plan_pre = lower_has(&mk_pre(DType::Bf16), &dims, &dev_mm, "cuda_mm_mxfp8_ws");
    let plan_mlp = lower_has(
        &adaln_build(w, n_out, DType::Bf16, 2),
        &dims,
        &ws_dev(dev, "cuda_dual_swiglu_mxfp8", 8192),
        "cuda_adaln_mxfp8_prep_save",
    );
    assert!(has(&plan_mlp, "cuda_dual_swiglu_mxfp8_ws") && has(&plan_mm, "cuda_mm_mxfp8_ws"));
    let Some(s) = &gpu else { return };
    let mut rng = Rng(0xAD88_2026);
    let (xv, bv, wpv, wnv, m4v, wv, sv, w1v, w3v, w2v) = (
        rng.vec(rows * w, 0.7),
        rng.vec(rows * w, 0.7),
        rng.vec(w, 0.7),
        rng.vec(w, 0.7),
        rng.vec(4 * w, 0.7),
        rng.vec(n_out * w, 0.1),
        rng.vec(w, 0.7),
        rng.vec(6 * n_out * w, 0.1),
        rng.vec(6 * n_out * w, 0.1),
        rng.vec(6 * n_out * n_out, 0.2),
    );
    let f_ins = [
        pt(&[rows, w], &xv, false),
        pt(&[rows, w], &bv, false),
        pt(&[w], &wpv, false),
        pt(&[w], &wnv, false),
        pt(&[1, 4 * w], &m4v, false),
    ];
    let b_ins = [
        pt(&[rows, w], &xv, true),
        pt(&[rows, w], &bv, true),
        pt(&[w], &wpv, true),
        pt(&[w], &wnv, true),
        pt(&[1, 4 * w], &m4v, true),
    ];
    for (plan, kind, ws, max_r, tag) in [
        (plan_mm, 1u8, vec![(&wv, vec![n_out, w])], 0.16, "adaln_mm"),
        (
            plan_mlp,
            2u8,
            vec![
                (&w1v, vec![6 * n_out, w]),
                (&w3v, vec![6 * n_out, w]),
                (&w2v, vec![n_out, 6 * n_out]),
            ],
            0.32,
            "adaln_mlp",
        ),
    ] {
        let wt: Vec<_> = ws.iter().map(|(v, sh)| mx_ref(mx8, sh, v)).collect();
        let want = interp_run(&adaln_build(w, n_out, DType::F32, kind), &wt, 0, &f_ins).unwrap();
        let w_refs: Vec<&[f32]> = ws.iter().map(|(v, _)| v.as_slice()).collect();
        let got = run_mx8(plan, s, mx8, &w_refs, &b_ins);
        check_out(&got, &want, 0, 0.995, max_r, tag);
        (1..want.len()).for_each(|o| check_out(&got, &want, o, 0.999_5, 0.06, "adaln sum"));
    }
    let want_pre = interp_run(
        &mk_pre(DType::F32),
        &[mx_ref(mx8, &[n_out, w], &wv)],
        0,
        &[f_ins[0].clone(), f_ins[3].clone(), pt(&[w], &sv, false)],
    )
    .unwrap();
    let got_pre = run_mx8(
        plan_pre,
        s,
        mx8,
        &[&wv],
        &[b_ins[0].clone(), b_ins[3].clone(), pt(&[w], &sv, true)],
    );
    check_out(&got_pre, &want_pre, 0, 0.996, 0.16, "adaln_pre_mm");
}

fn projected_qkv(dt: DType, heads: usize, rows: usize, output: Option<usize>) -> Graph {
    let h = heads * 256;
    let m = Model::new(vec![Dim::bounded(Rows, rows as u64)]);
    let wo = output.map(|n| lin(&m, "o", n, h, dt));
    let pos = |c: u64| Port {
        role: Role::Positions,
        ty: TT::new(vec![Rows.into(), c.into()], DType::U32),
    };
    let w = kp(vec![256u64.into()], dt);
    let x = kp(vec![Rows.into(), (3 * h as u64).into()], dt);
    let [qkv, wq, wk, at, b] = m.entry(Forward, [x, w.clone(), w, pos(3), pos(2)]);
    let cols = h as u64;
    let sh = vec![Rows.into(), (heads as u64).into(), 256u64.into()];
    let part = |i: u64| qkv.slice(1, i * cols, cols).reshape(sh.clone());
    let rotate = |i, w| {
        part(i)
            .rms_norm(&Norm::of(w), 1e-5)
            .mrope(&at, 5e6, [88, 20, 20], true)
    };
    let (q, k) = (rotate(0, wq), rotate(1, wk));
    let o = m.attend_packed(false, 0.0625, [&q, &k, &part(2)], &b);
    let project = |wo| o.reshape(vec![Rows.into(), cols.into()]).matmul(&wo);
    let out = wo.map(project).unwrap_or(o);
    m.finish([(Role::Logits, &out)])
}

#[test]
fn ideogram_dispatch() {
    let g = projected_qkv(DType::Bf16, 18, 4160, Some(4608));
    let pins = Pins::all(named("mxfp8_tile").unwrap())
        .activations(BF16_FORM)
        .outputs(BF16_FORM)
        .site(tessera_lower::form::Site::Residual, BF16_FORM);
    let mut dev = test_dev(None, BF16_FORM).pinned(pins);
    for knob in [
        "flash_packed_cuda:full_tiles=1,chip=sm_121",
        "flash_packed_cuda:xpre=1,chip=sm_121",
        "cuda_mm_mxfp8_ws:attn_out=1",
        "cuda_mm_mxfp8_ws:group_square=8,rows=4160..4224,chip=sm_121",
        "cuda_mm_mxfp8_ws:group_dual=8,rows=4160..4224,chip=sm_121",
    ] {
        dev.knobs.parse(knob).unwrap();
    }
    for late in [false, true] {
        if late {
            dev.knobs.parse("flash_sage_d256:enable=1").unwrap();
            dev.knobs.parse("flash_sage_d256:fp8_pv=0").unwrap();
        }
        let plan = lower(&g, 0, &[(Rows, 4160)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let early = ["cuda_qkv_norm_mrope_qk", "flash_packed_cuda_xpre"];
        let sage = ["flash_sage_d256_qkv_bf16pv", "flash_sage_d256_bf16pv"];
        let [prep, attn] = if late { sage } else { early };
        let flag = if late { "SAGE_XPRE" } else { "FA2_FULL_TILES" };
        assert_eq!(names, [prep, attn, "cuda_mm_mxfp8_ws"]);
        let tessera_lower::Source::Fixed { text, .. } = plan.steps[1].kernel.source() else {
            panic!("expected fixed CUDA attention");
        };
        assert!(text[Cuda].contains(&format!("#define {flag} 1")));
    }
}

#[test]
fn qkv_mrope_fp8_parity() {
    let gpu = cuda_run();
    let (rows, heads, hd, n_out) = (389usize, 12usize, 256usize, 1536usize);
    let h = heads * hd;
    let mk_graph = |dt, with_o: bool| projected_qkv(dt, heads, rows, with_o.then_some(n_out));
    let coords: Vec<u32> = (0..rows as u32)
        .flat_map(|r| [r, 65536 + r * 3, 65536 + r * 5])
        .collect();
    let bnd: Vec<u32> = (0..rows as u32)
        .flat_map(|r| match r {
            200 => [200, 200],
            0..173 => [0, 173],
            _ => [173, rows as u32],
        })
        .collect();
    let mut rng = Rng(0x9F80_2026);
    let mut qkv = rng.vec(rows * 3 * h, 0.9);
    for r in 32..64 {
        for c in (2 * h)..(3 * h) {
            qkv[r * 3 * h + c] *= 8.0;
        }
    }
    let wq: Vec<f32> = rng.vec(hd, 0.5).into_iter().map(|v| v + 1.0).collect();
    let wk: Vec<f32> = rng.vec(hd, 0.5).into_iter().map(|v| v + 1.0).collect();
    let wov = rng.vec(n_out * h, 0.2);
    let (ct, bt) = (
        Tensor::u32(vec![rows, 3], coords),
        Tensor::u32(vec![rows, 2], bnd),
    );
    let mk_ins = |bf16: bool| {
        [
            pt(&[rows, 3 * h], &qkv, bf16),
            pt(&[hd], &wq, bf16),
            pt(&[hd], &wk, bf16),
            ct.clone(),
            bt.clone(),
        ]
    };
    let (f_ins, at) = (mk_ins(false), [(Rows, rows as u64)]);
    for (bf16, form, dt) in [
        (true, BF16_FORM, DType::Bf16),
        (false, F32_FORM, DType::F32),
    ] {
        let dev = fp8_on(test_dev(gpu.as_ref(), form));
        if !mx_tiles(&dev) {
            return;
        }
        let name = "flash_packed_d256_fp8_qkv_prep";
        let plan = lower_has(&mk_graph(dt, false), &at, &dev, name);
        let Some(s) = &gpu else { continue };
        let want = interp_run(&mk_graph(DType::F32, false), &[], 0, &f_ins).unwrap();
        let got = run_gpu(plan, s, &mk_ins(bf16));
        check_attn_rel(
            &as_f32(&got[0]),
            want[0].floats().unwrap(),
            hd,
            0.998,
            0.35,
            "qkv_mrope_fp8",
        );
    }
    let Some((dev_o, mx8)) = mxfp8_dev(gpu.as_ref(), BF16_FORM) else {
        return;
    };
    let ws_o = ws_dev(dev_o.clone(), "cuda_mm_mxfp8_ws_o", 8192);
    let mut packed = ws_dev(dev_o.clone(), "flash_packed_cuda_o", 8192);
    for knob in ["wide_rows", "xpre", "full_tiles"] {
        let key = format!("flash_packed_cuda:{knob}");
        packed.knobs.set(&key, 1).unwrap();
    }
    for (dev, want) in [
        (packed, "flash_packed_cuda_xpre"),
        (ws_o, "cuda_mm_mxfp8_ws"),
        (fp8_on(dev_o), "flash_packed_d256_fp8_xpre"),
    ] {
        let plan = lower_has(&mk_graph(DType::Bf16, true), &at, &dev, want);
        assert_eq!(has(&plan, "cuda_mm_mxfp8_prep"), want == "cuda_mm_mxfp8_ws");
        let Some(s) = &gpu else { continue };
        let wo = [mx_ref(mx8, &[n_out, h], &wov)];
        let want_o = interp_run(&mk_graph(DType::F32, true), &wo, 0, &f_ins).unwrap();
        let got = run_mx8(plan, s, mx8, &[&wov], &mk_ins(true));
        check_out(&got, &want_o, 0, 0.997, 0.65, want);
    }
}
