//! Lowering and guard tests for prefill matmul rules.

mod common;

use tessera_cuda_linear as _;
use tessera_device_linear as _;

use common::lin_graph;
use common::{
    Epi, act_in, assert_close, avoids, cuda_gb10, cuda_host, cuda_settings, exact_layer0,
};
use common::{gpu_out, names, rand_tensor, ref_out, step_text, with_knobs, with_matmul_layer};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{Compute, Device, Pins, Plan, Platform, Settings, Shape, Site, explain, lower};
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

const K128: &str = "cuda_mm_mxfp8_128";
const K256: &str = "cuda_mm_mxfp8_256x128";
const KPREP: &str = "cuda_mm_mxfp8_prep";
const KRED: &str = "cuda_mm_mxfp8_reduce";

fn cuda_platform(arch: &str, name: &str, dyn_smem: usize) -> Platform {
    cuda_host(arch, name, dyn_smem, true, Some(arch.starts_with("sm_12")))
}

fn gb10() -> Platform {
    cuda_gb10("sm_121")
}

fn port(dims: Vec<DimExpr>, dtype: DType) -> Port {
    Port {
        role: Role::Logits,
        ty: TensorType::new(dims, dtype),
    }
}

fn weight(m: &Model, name: &str, n: u64, k: u64, dtype: DType) -> Linear {
    let ty = TensorType::new(vec![n.into(), k.into()], dtype);
    Linear::of(m.weight(&[PathSeg::Field(name.into())], ty))
}

fn pins_mx8(act: &'static dyn Stored, out: &'static dyn Stored) -> Pins {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let mut pins = Pins::all(act).pin("w", mx8);
    (pins.activations, pins.outputs) = (act, out);
    pins
}

fn dev_on(
    plat: Platform,
    act: &'static dyn Stored,
    out: &'static dyn Stored,
    c: Compute,
) -> Device {
    Device::guess(&Settings::default())
        .on(plat)
        .pinned(pins_mx8(act, out))
        .with_compute(c)
}

fn gb10_dev(act: &'static dyn Stored, out: &'static dyn Stored) -> Device {
    dev_on(gb10(), act, out, Compute::Bf16)
}

fn sm90_bf16() -> Device {
    let p = cuda_platform("sm_90", "NVIDIA H100", 227 * 1024);
    dev_on(p, BF16_FORM, BF16_FORM, Compute::Bf16)
}

fn low(g: &Graph, m: u64, dev: &Device) -> Plan {
    lower(g, 0, &[(Rows, m)], dev).expect("lower")
}

fn count(ns: &[&str], k: &str) -> usize {
    ns.iter().filter(|&&n| n == k).count()
}

fn mm_graph(n: u64, k: u64, with_add: bool, dtype: DType) -> Graph {
    lin_graph(
        8192,
        n,
        k,
        dtype,
        if with_add { Epi::Add } else { Epi::Plain },
    )
}

fn sigmoid_mul_graph(n: u64, k: u64) -> Graph {
    lin_graph(8192, n, k, DType::F32, Epi::SigMul)
}

fn multi_graph(k: u64, ns: &[(&str, u64)], dtype: DType, reshape: bool) -> Graph {
    let (m, rows): (_, DimExpr) = (Model::new(vec![Dim::bounded(Rows, 4096)]), Rows.into());
    let ws: Vec<_> = ns
        .iter()
        .map(|&(nm, n)| weight(&m, nm, n, k, dtype))
        .collect();
    let p = port(vec![rows.clone(), k.into()], dtype);
    let [x] = m.entry(EntryKind::Forward, [p]);
    let ys: Vec<_> = ws.iter().map(|w| x.matmul(w)).collect();
    let outs: Vec<_> = ys
        .iter()
        .zip(ns)
        .map(|(y, &(_, n))| {
            if reshape {
                y.reshape(vec![rows.clone(), 1u64.into(), n.into()])
            } else {
                y.clone()
            }
        })
        .collect();
    match outs.as_slice() {
        [a, b] => m.finish([(Role::Logits, a), (Role::Logits, b)]),
        [a, b, c] => m.finish([(Role::Logits, a), (Role::Logits, b), (Role::Logits, c)]),
        _ => panic!("expected 2 or 3 outputs"),
    }
}

fn multi_dev(ws: &[&str]) -> Device {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let pins = ws.iter().fold(Pins::all(BF16_FORM), |p, n| p.pin(n, mx8));
    Device::guess(&Settings::default())
        .on(gb10())
        .pinned(pins)
        .with_compute(Compute::Bf16)
}

#[test]
fn mxfp8_256x128_gb10() {
    let shapes = [
        (2048u64, 2048u64, 8192u64),
        (1536, 2048, 8192),
        (2048, 8192, 2048),
        (1536, 8192, 2048),
        (2048, 8192, 8192),
        (1536, 8192, 8192),
        (2048, 8192, 32768),
    ];
    for (act, dt, adds) in [
        (F32_FORM, DType::F32, &[false, true][..]),
        (BF16_FORM, DType::Bf16, &[false][..]),
    ] {
        let dev = gb10_dev(act, act);
        for &(m, n, k) in &shapes {
            for &add in adds {
                let g = mm_graph(n, k, add, dt);
                let p = low(&g, m, &dev);
                let want = if k >= 32768 { K256 } else { K128 };
                assert_eq!(
                    names(&p),
                    vec![KPREP, want],
                    "m={m} n={n} k={k}: {}",
                    explain(&g, 0, &[(Rows, m)], &dev).unwrap().format(10)
                );
            }
        }
    }
}

#[test]
fn mxfp8_128_sk_gb10() {
    let cases = [
        (2048u64, 256u64, 8192u64, 3usize),
        (1536, 256, 8192, 4),
        (512, 256, 8192, 8),
    ];
    for (act, dt, adds) in [
        (F32_FORM, DType::F32, &[false, true][..]),
        (BF16_FORM, DType::Bf16, &[false][..]),
    ] {
        let dev = gb10_dev(act, act);
        for &(m, n, k, want_ks) in &cases {
            for &add in adds {
                let p = low(&mm_graph(n, k, add, dt), m, &dev);
                assert_eq!(names(&p), vec!["cuda_mm_mxfp8_128_sk", KRED]);
                let Shape::Grid {
                    across,
                    down,
                    threads,
                } = p.steps[0].kernel.shape().unwrap()
                else {
                    panic!("expected grid shape");
                };
                assert_eq!(
                    (threads, across, down),
                    (
                        256,
                        (n as usize / 128) * want_ks,
                        (m as usize).div_ceil(128)
                    )
                );
            }
        }
    }
}

#[test]
fn mxfp8_qkv_shared_prep() {
    let dev = multi_dev(&["wq", "wk", "wv"]);
    let g = multi_graph(
        8192,
        &[("wq", 2048), ("wk", 256), ("wv", 256)],
        DType::F32,
        false,
    );
    for m in [2048u64, 1536] {
        let ns = names(&low(&g, m, &dev));
        let got = (
            count(&ns, KPREP),
            count(&ns, K128),
            count(&ns, "cuda_mm_mxfp8_128_sk"),
            count(&ns, KRED),
        );
        assert_eq!(got, (1, 1, 2, 2), "m={m}: {ns:?}");
    }
}

#[test]
fn arch_and_smem_guards() {
    let sm90 = sm90_bf16();
    for &(m, n, k) in &[(2048u64, 2048u64, 8192u64), (2048, 256, 8192)] {
        if let Ok(p) = lower(&mm_graph(n, k, false, DType::F32), 0, &[(Rows, m)], &sm90) {
            assert!(avoids(&p, "cuda_mm_mxfp8_"), "sm_90: {:?}", names(&p));
        }
    }
    // Dynamic and static SMEM caps distinguish aligned-K vs K32 footprints.
    let cap_dyn = dev_on(
        cuda_platform("sm_121", "NVIDIA GB10", 88 * 1024),
        BF16_FORM,
        BF16_FORM,
        Compute::Bf16,
    )
    .favoring(K256);
    assert!(
        names(&low(
            &mm_graph(2048, 512, false, DType::F32),
            2048,
            &cap_dyn
        ))
        .contains(&K256)
    );
    assert!(
        !names(&low(
            &mm_graph(2048, 608, false, DType::F32),
            2048,
            &cap_dyn
        ))
        .contains(&K256)
    );
    let mut p_st = gb10();
    p_st.limits.group_bytes = 40 * 1024;
    let cap_st = dev_on(p_st, BF16_FORM, BF16_FORM, Compute::Bf16).favoring(K128);
    assert!(names(&low(&mm_graph(2048, 512, false, DType::F32), 256, &cap_st)).contains(&K128));
    assert!(!names(&low(&mm_graph(2048, 608, false, DType::F32), 256, &cap_st)).contains(&K128));
}

#[test]
fn mxfp8_exact_rejects_prefill() {
    let cases = [
        (2048u64, 2048u64, 8192u64, K256),
        (2048, 256, 8192, K128),
        (128, 2048, 8192, K128),
    ];
    // Device-level Compute::Exact rejects both prefill rules.
    for (act, dt) in [(F32_FORM, DType::F32), (BF16_FORM, DType::Bf16)] {
        let base = dev_on(gb10(), act, act, Compute::Exact);
        for &(m, n, k, rule) in &cases {
            for add in [false, true] {
                let g = mm_graph(n, k, add, dt);
                for dev in [base.clone(), base.clone().favoring(rule)] {
                    let p = low(&g, m, &dev);
                    assert!(avoids(&p, "cuda_mm_mxfp8_"), "{rule}: {:?}", names(&p));
                }
            }
        }
    }
    // Scoped Compute::Exact override rejects both rules.
    let scoped = Device::guess(&Settings::default())
        .on(gb10())
        .with(&exact_layer0(pins_mx8(BF16_FORM, BF16_FORM)));
    for &(m, n, k, rule) in &cases {
        for add in [false, true] {
            let g = with_matmul_layer(mm_graph(n, k, add, DType::Bf16));
            let p = low(&g, m, &scoped.clone().favoring(rule));
            assert!(
                avoids(&p, "cuda_mm_mxfp8_"),
                "scoped {rule}: {:?}",
                names(&p)
            );
        }
    }
}

/// Step `fused - 1` is an unfused `tail` that emits `mid`.
fn assert_unfused(plan: &Plan, (fused, tail): (usize, &str), mid: &dyn Stored, label: &str) {
    let ns = names(plan);
    assert!(ns.len() > fused, "{label} must not fuse: {ns:?}");
    assert_eq!(ns[fused - 1], tail);
    assert!(plan.steps[fused - 1].kernel.emits(mid));
}

#[test]
fn mxfp8_bf16_declines_fusion() {
    let cases = [
        (2048u64, 2048u64, 8192u64, K256, K256, 2usize),
        (2048, 256, 8192, K128, KRED, 2),
    ];
    // BF16 matmul declines fused add for BF16/F32 outputs.
    for out in [BF16_FORM, F32_FORM] {
        let dev = gb10_dev(BF16_FORM, out);
        for &(m, n, k, rule, tail, fused) in &cases {
            let p = low(
                &mm_graph(n, k, true, DType::Bf16),
                m,
                &dev.clone().favoring(rule),
            );
            assert_unfused(&p, (fused, tail), BF16_FORM, out.name());
            assert!(p.steps.last().unwrap().kernel.emits(out));
        }
    }
    // F32 matmul -> BF16 sigmoid -> F32 mul declines fusion.
    let mid_pins = pins_mx8(BF16_FORM, F32_FORM).site(Site::Matmul, F32_FORM);
    let dev_mid = Device::guess(&Settings::default())
        .on(gb10())
        .pinned(mid_pins)
        .with_compute(Compute::Bf16);
    for &(m, n, k, rule, tail, fused) in &cases {
        let p = low(&sigmoid_mul_graph(n, k), m, &dev_mid.clone().favoring(rule));
        assert_unfused(&p, (fused, tail), F32_FORM, "mid-bf16 sigmoid");
    }
    // F32 matmul + F32 intermediates still fuse cleanly.
    for out in [F32_FORM, BF16_FORM] {
        let dev = gb10_dev(F32_FORM, out);
        for &(m, n, k, rule, tail, fused) in &cases {
            for g in [mm_graph(n, k, true, DType::F32), sigmoid_mul_graph(n, k)] {
                let p = low(&g, m, &dev.clone().favoring(rule));
                let ns = names(&p);
                assert_eq!(ns.len(), fused, "f32 intermediates should fuse: {ns:?}");
                assert_eq!(ns[fused - 1], tail);
                assert!(p.steps[fused - 1].kernel.emits(out));
            }
        }
    }
}

fn run_prefill_case(s: &Settings, c: (bool, bool, usize, usize, usize, &str, &str)) {
    let (bf16, add, m, n, k, rule, tail) = c;
    let (mx8, act) = (
        named("mxfp8").unwrap(),
        if bf16 { BF16_FORM } else { F32_FORM },
    );
    let dt = if bf16 { DType::Bf16 } else { DType::F32 };
    let dev = Device::guess(s)
        .pinned(pins_mx8(act, act))
        .with_compute(Compute::Bf16)
        .favoring(rule);
    let p = low(&mm_graph(n as u64, k as u64, add, dt), m as u64, &dev);
    assert!(
        p.steps[0].kernel.name() == KPREP || p.steps[0].kernel.name().starts_with(K128),
        "unexpected first step {:?}",
        names(&p)
    );
    assert_eq!(p.steps.last().unwrap().kernel.name(), tail);
    let mut rng = Noise(0x5EED_0000 + (m as u64) * 31 + (n as u64) * 7 + k as u64);
    let w_t = rand_tensor(&mut rng, vec![n, k], 0.25, mx8);
    let x_raw: Vec<f32> = (0..m * k).map(|_| rng.draw() * 0.5).collect();
    let r_raw: Vec<f32> = (0..m * n).map(|_| rng.draw() * 0.5).collect();
    let ref_g = mm_graph(n as u64, k as u64, add, DType::F32);
    let mut ref_in = vec![Tensor::f32(vec![m, k], act.roundtrip(&x_raw))];
    let mut ins = vec![act_in(vec![m, k], &x_raw, bf16)];
    if add {
        ref_in.push(Tensor::f32(vec![m, n], act.roundtrip(&r_raw)));
        ins.push(act_in(vec![m, n], &r_raw, bf16));
    }
    let want = ref_out(&ref_g, std::slice::from_ref(&w_t), &ref_in);
    assert_close(
        &want,
        &gpu_out(p, s, &[&w_t], &ins),
        0.998,
        2.0,
        &format!("{c:?}"),
    );
}

#[test]
fn prefill_knobs() {
    let run = |m, n, k, fav: &str, kvs: &[&str]| {
        let base = gb10_dev(BF16_FORM, BF16_FORM).favoring(fav);
        let d = with_knobs(base, "cuda_mm_mxfp8_prefill", kvs);
        low(&mm_graph(n, k, false, DType::Bf16), m, &d)
    };
    let pfx = |s: &tessera_lower::Step| step_text(s).split_once("using ").unwrap().0;
    let p_in = run(512, 256, 1024, K128, &[]);
    assert!(p_in.steps.len() == 2 && p_in.steps.iter().all(|s| !pfx(s).contains("CMX_")));
    let p_in_ev = run(512, 256, 1024, K128, &["evict=0"]);
    assert!(pfx(&p_in_ev.steps[0]).contains("#define CMX_EVICT 0"));
    let p0 = run(512, 256, 1024, K128, &["inline_max_n=0"]);
    assert!(p0.steps.len() == 3 && p0.steps.iter().all(|s| !pfx(s).contains("CMX_")));
    let ovr = &[
        "inline_max_n=0",
        "evict=0",
        "prep_min_blocks=8",
        "mm128_min_blocks=2",
        "red_min_blocks=8",
    ];
    let p1 = run(512, 256, 1024, K128, ovr);
    assert!(pfx(&p1.steps[0]).contains("#define CMX_EVICT 0"));
    assert!(pfx(&p1.steps[0]).contains("#define CMX_PREP_MIN_BLK 8"));
    assert!(pfx(&p1.steps[1]).contains("#define CMX_128_MIN_BLK 2"));
    assert!(pfx(&p1.steps[2]).contains("#define CBF_RED_MIN_BLK 8"));
    assert!(
        p0.steps
            .iter()
            .zip(&p1.steps)
            .all(|(a, b)| a.kernel.load_key() != b.kernel.load_key())
    );
    let sk = &["inline_max_n=0", "min_groups_128=1", "target_sk_groups=1"];
    assert_eq!(run(512, 256, 1024, K128, sk).steps.len(), 2);
    let has = |p: Plan, nm| p.steps.iter().any(|s| s.kernel.name() == nm);
    assert!(!has(run(64, 256, 512, K128, &[]), K128));
    assert!(has(run(64, 256, 512, K128, &["min_rows_128=64"]), K128));
    let k2 = &["min_rows_256=128", "min_groups_256=1"];
    assert!(has(run(128, 256, 512, K256, k2), K256));
    let gb = gb10_dev(BF16_FORM, BF16_FORM);
    let p_r64 = low(&mm_graph(576, 6144, false, DType::Bf16), 48, &gb);
    assert_eq!(
        p_r64.steps[1].kernel.source().entry(),
        "tessera_mm_mxfp8_r64_mx8_sk"
    );
    let p_r64_2k = low(&mm_graph(2048, 6144, false, DType::Bf16), 48, &gb);
    assert_eq!(
        p_r64_2k.steps[1].kernel.source().entry(),
        "tessera_mm_mxfp8_r64_mx8"
    );
    let p_r64_7k = low(&mm_graph(576, 7168, false, DType::Bf16), 48, &gb);
    assert_eq!(
        p_r64_7k.steps[1].kernel.source().entry(),
        "tessera_mm_mxfp8_r64_mx8_sk"
    );
    let p_mid = low(&mm_graph(1536, 4096, false, DType::Bf16), 256, &gb);
    assert_eq!(
        names(&p_mid),
        vec!["fast_mm_mxfp8_prep", "fast_mm_mxfp8_mx8"]
    );
    let p_wide = low(&mm_graph(6144, 6144, false, DType::Bf16), 256, &gb);
    assert_eq!(
        names(&p_wide),
        vec!["fast_mm_mxfp8_prep", "fast_mm_mxfp8_mx8"]
    );
    let ov = with_knobs(gb, "cuda_mm_mxfp8_prefill", &["wide_min_rows_128=128"]);
    assert!(has(
        low(&mm_graph(1536, 4096, false, DType::Bf16), 256, &ov),
        "cuda_mm_mxfp8_128_sk"
    ));
}

#[test]
fn mxfp8_prefill_cuda_parity() {
    let Some(s) = cuda_settings() else { return };
    if Device::guess(&s).platform.mxfp8_tile().is_none() {
        return;
    }
    // Cover 128, split-K, 256x128, and non-256 K%32 remainders.
    for c in [
        (false, false, 128, 128, 256, K128, K128),
        (true, false, 130, 144, 512, K128, K128),
        (false, true, 256, 256, 512, K128, K128),
        (true, false, 512, 256, 1024, K128, KRED),
        (false, false, 2048, 768, 512, K256, K256),
        (true, false, 1664, 1024, 512, K256, K256),
        (false, true, 1664, 1040, 512, K256, K256),
        (true, false, 128, 144, 32, K128, K128),
        (false, true, 130, 272, 64, K128, K128),
        (true, false, 256, 256, 96, K128, K128),
        (false, false, 128, 256, 128, K128, K128),
        (true, false, 128, 144, 160, K128, K128),
        (false, true, 256, 272, 192, K128, K128),
        (true, false, 128, 256, 224, K128, K128),
        (true, false, 256, 512, 576, K128, K128),
        (false, true, 130, 272, 608, K128, K128),
        (true, false, 512, 256, 1120, K128, KRED),
        (true, false, 1536, 1024, 608, K256, K256),
        (true, false, 1312, 1024, 544, K256, K256),
        (true, false, 1440, 1024, 544, K256, K256),
        (true, false, 1536, 1024, 32, K256, K256),
    ] {
        run_prefill_case(&s, c);
    }
}

#[test]
fn mxfp8_multi_lowering() {
    let dev = multi_dev(&["w0", "w1", "w2"]);
    let g = multi_graph(
        8192,
        &[("w0", 2048), ("w1", 256), ("w2", 256)],
        DType::Bf16,
        true,
    );
    for m in [2048u64, 512] {
        let ns = names(&low(&g, m, &dev));
        assert_eq!(
            (count(&ns, KPREP), count(&ns, "cuda_mm_mxfp8_128_multi")),
            (1, 1)
        );
        assert!(!ns.contains(&"cuda_mm_mxfp8_128_sk") && !ns.contains(&KRED));
    }
    let n128 = names(&low(&g, 128, &dev));
    let got = (
        count(&n128, KPREP),
        count(&n128, "cuda_mm_mxfp8_128_multi_sk"),
        count(&n128, "cuda_mm_mxfp8_multi_reduce"),
    );
    assert_eq!(got, (1, 1, 1));
}

fn run_multi_cuda_case(s: &Settings, bf16: bool, m: usize, ns: &[usize], k: usize, sk: bool) {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let act: &'static dyn Stored = if bf16 { BF16_FORM } else { F32_FORM };
    let dt = if bf16 { DType::Bf16 } else { DType::F32 };
    let specs: Vec<_> = ["w0", "w1", "w2"]
        .into_iter()
        .zip(ns.iter().map(|&n| n as u64))
        .collect();
    let g = multi_graph(k as u64, &specs, dt, true);
    let mut pins = specs
        .iter()
        .fold(Pins::all(act), |p, &(nm, _)| p.pin(nm, mx8));
    (pins.activations, pins.outputs) = (act, act);
    let dev = Device::guess(s).pinned(pins).with_compute(Compute::Bf16);
    let p = low(&g, m as u64, &dev);
    let want = if sk {
        "cuda_mm_mxfp8_128_multi_sk"
    } else {
        "cuda_mm_mxfp8_128_multi"
    };
    assert!(
        names(&p).contains(&want),
        "m={m} ns={ns:?} k={k}: {:?}",
        names(&p)
    );
    let mut rng = Noise(0x5A17_9C31 ^ (m as u64) ^ ((ns.len() as u64) << 16));
    let x_raw: Vec<f32> = (0..m * k).map(|_| rng.draw() * 0.4).collect();
    let x_ref = Tensor::f32(vec![m, k], act.roundtrip(&x_raw));
    let ws: Vec<_> = ns
        .iter()
        .map(|&n| rand_tensor(&mut rng, vec![n, k], 0.25, mx8))
        .collect();
    let ref_g = multi_graph(k as u64, &specs, DType::F32, true);
    let f32s = |ts: Vec<Tensor>| {
        ts.into_iter()
            .map(|t| t.view().to_f32().unwrap())
            .collect::<Vec<_>>()
    };
    let wants = f32s(tessera_interp::run(&ref_g, &ws, 0, &[x_ref]).expect("interp"));
    let x_in = act_in(vec![m, k], &act.roundtrip(&x_raw), bf16);
    let mut rt = tessera_run::open(p, s).expect("open");
    for (i, w) in ws.iter().enumerate() {
        rt.load(i as u32, w.view()).expect("load w");
    }
    let gots = f32s(rt.run(&[x_in.view()]).expect("run"));
    for (i, (w, g)) in wants.iter().zip(&gots).enumerate() {
        assert_close(
            w,
            g,
            0.998,
            2.0,
            &format!("m={m} ns={ns:?} k={k} bf16={bf16} out={i}"),
        );
    }
}

#[test]
fn mxfp8_multi_cuda_parity() {
    let Some(s) = cuda_settings() else { return };
    if Device::guess(&s).platform.mxfp8_tile().is_none() {
        return;
    }
    // Direct and split-K multi-output parity across BF16/F32.
    run_multi_cuda_case(&s, true, 1024, &[512, 256, 256], 512, false);
    run_multi_cuda_case(&s, false, 1024, &[256, 144], 512, false);
    run_multi_cuda_case(&s, true, 128, &[256, 128, 144], 1024, true);
    run_multi_cuda_case(&s, false, 128, &[256, 128], 1024, true);
    run_multi_cuda_case(&s, true, 256, &[512, 512], 576, false);
    run_multi_cuda_case(&s, false, 256, &[512, 512], 608, false);
    run_multi_cuda_case(&s, true, 128, &[256, 128], 1056, true);
}

#[test]
fn mxfp8_k32_prefill_lowering() {
    let pfx = |s: &tessera_lower::Step| step_text(s).split_once("using ").unwrap().0;
    for (act, dt, add) in [
        (BF16_FORM, DType::Bf16, false),
        (F32_FORM, DType::F32, true),
    ] {
        let dev = gb10_dev(act, act);
        for k in [576u64, 608] {
            let g = mm_graph(7168, k, add, dt);
            for m in [128u64, 256, 512, 1024] {
                let p = low(&g, m, &dev);
                assert_eq!(names(&p), vec![KPREP, K128]);
                assert!(p.steps.iter().all(|s| pfx(s).contains("CMX_K32 1")));
            }
        }
        let p512 = low(&mm_graph(7168, 512, add, dt), 256, &dev);
        assert!(p512.steps.iter().all(|s| !pfx(s).contains("CMX_K32")));
    }
    let bf = gb10_dev(BF16_FORM, BF16_FORM);
    let small = low(&mm_graph(256, 320, false, DType::Bf16), 256, &bf);
    assert_eq!(names(&small), vec!["cuda_mm_mxfp8_k32"]);
    let barred = low(
        &mm_graph(7168, 576, false, DType::Bf16),
        128,
        &bf.without(KPREP),
    );
    assert_eq!(names(&barred), vec!["cuda_mm_mxfp8_k32"]);
    let h100 = low(&mm_graph(7168, 576, false, DType::Bf16), 256, &sm90_bf16());
    assert_eq!(names(&h100), vec!["cuda_mm_mxfp8_k32"]);
}
