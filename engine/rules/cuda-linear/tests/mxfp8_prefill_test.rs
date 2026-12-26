//! Lowering, guard and fold parity tests for prefill matmul rules.
mod common;
mod mxfp8_prefill_test {
    mod ws128_test;
}
use common::*;
use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{Compute, Device, Pins, Plan, Platform, Settings, Shape, Site, explain, lower};
use tessera_rule_cases::testing::{bits, cuda::*, logits, names, picked::act_in};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Linear, Model, Role, Vector};
const K128: &str = "cuda_mm_mxfp8_128";
const K256: &str = "cuda_mm_mxfp8_256x128";
const KPREP: &str = "cuda_mm_mxfp8_prep";
const KRED: &str = "cuda_mm_mxfp8_reduce";

fn cuda_platform(arch: &str, name: &str, dyn_smem: usize) -> Platform {
    cuda_host(arch, name, dyn_smem, true, Some(arch.starts_with("sm_12")))
}
fn pins_mx8(act: &'static dyn Stored, out: &'static dyn Stored) -> Pins {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let mut pins = Pins::all(act).pin("w", mx8);
    (pins.activations, pins.outputs) = (act, out);
    pins
}
fn gb10_dev(act: &'static dyn Stored, out: &'static dyn Stored) -> Device {
    dev_on(cuda_gb10("sm_121"), pins_mx8(act, out), Compute::Bf16)
}
fn sm90_bf16() -> Device {
    let p = cuda_platform("sm_90", "NVIDIA H100", 227 * 1024);
    dev_on(p, pins_mx8(BF16_FORM, BF16_FORM), Compute::Bf16)
}
fn low(g: &Graph, m: u64, dev: &Device) -> Plan {
    lower(g, 0, &[(Rows, m)], dev).expect("lower")
}
fn count(ns: &[&str], k: &str) -> usize {
    ns.iter().filter(|&&n| n == k).count()
}
fn has_entry(p: &Plan, e: &str) -> bool {
    p.steps.iter().any(|s| s.kernel.source().entry() == e)
}
fn has_prefix(p: &Plan, pre: &str) -> bool {
    p.steps
        .iter()
        .any(|s| s.kernel.source().entry().starts_with(pre))
}
fn mm_graph(n: u64, k: u64, with_add: bool, dtype: DType) -> Graph {
    let epi = if with_add { Epi::Add } else { Epi::Plain };
    lin_graph(8192, n, k, dtype, epi)
}
fn sigmoid_mul_graph(n: u64, k: u64) -> Graph {
    lin_graph(8192, n, k, DType::F32, Epi::SigMul)
}

fn multi_graph(k: u64, ns: &[(&str, u64)], dtype: DType, reshape: bool) -> Graph {
    let (m, rows): (_, DimExpr) = (Model::new(vec![Dim::bounded(Rows, 4096)]), Rows.into());
    let mut ws = Vec::new();
    for &(nm, n) in ns {
        let ty = TensorType::new(vec![n.into(), k.into()], dtype);
        ws.push(Linear::of(m.weight(&[PathSeg::Field(nm.into())], ty)));
    }
    let ty = TensorType::new(vec![rows.clone(), k.into()], dtype);
    let [x] = m.entry(EntryKind::Forward, [logits(ty)]);
    let mut outs: Vec<_> = ws.iter().map(|w| x.matmul(w)).collect();
    if reshape {
        for (y, &(_, n)) in outs.iter_mut().zip(ns) {
            *y = y.reshape(vec![rows.clone(), 1u64.into(), n.into()]);
        }
    }
    match outs.as_slice() {
        [a, b] => m.finish([(Role::Logits, a), (Role::Logits, b)]),
        [a, b, c] => m.finish([(Role::Logits, a), (Role::Logits, b), (Role::Logits, c)]),
        _ => panic!("expected 2 or 3 outputs"),
    }
}

fn multi_dev(ws: &[&str], form: &str) -> Device {
    let mx = named(form).expect("weight form");
    let pins = ws.iter().fold(Pins::all(BF16_FORM), |p, n| p.pin(n, mx));
    dev_on(cuda_gb10("sm_121"), pins, Compute::Bf16)
}

#[test]
fn mxfp8_prefill_gb10() {
    // (m, n, k, split-K count). Zero wants the direct kernel.
    let cases = [
        2048u64, 2048, 8192, 0, 1536, 2048, 8192, 0, 2048, 8192, 2048, 0, 1536, 8192, 2048, 0,
        2048, 8192, 8192, 0, 1536, 8192, 8192, 0, 2048, 8192, 32768, 0, 2048, 256, 8192, 3, 1536,
        256, 8192, 4, 512, 256, 8192, 8,
    ];
    for (act, dt, adds) in [
        (F32_FORM, DType::F32, &[false, true][..]),
        (BF16_FORM, DType::Bf16, &[false][..]),
    ] {
        let dev = gb10_dev(act, act);
        for v in cases.chunks(4) {
            let (m, n, k, ks) = (v[0], v[1], v[2], v[3] as usize);
            for &add in adds {
                let g = mm_graph(n, k, add, dt);
                let p = low(&g, m, &dev);
                if ks > 0 {
                    assert_eq!(names(&p), vec!["cuda_mm_mxfp8_128_sk", KRED]);
                    let want = ((n as usize / 128) * ks, (m as usize).div_ceil(128));
                    assert_eq!(p.steps[0].kernel.shape(), Some(Shape::grid(want, 256)));
                    continue;
                }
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
fn arch_and_smem_guards() {
    let sm90 = sm90_bf16();
    for &(m, n, k) in &[(2048u64, 2048u64, 8192u64), (2048, 256, 8192)] {
        if let Ok(p) = lower(&mm_graph(n, k, false, DType::F32), 0, &[(Rows, m)], &sm90) {
            assert!(avoids(&p, "cuda_mm_mxfp8_"), "sm_90: {:?}", names(&p));
        }
    }
    // Dynamic and static SMEM caps distinguish aligned-K vs K32 footprints.
    let p_dyn = cuda_platform("sm_121", "NVIDIA GB10", 88 * 1024);
    let mut p_st = cuda_gb10("sm_121");
    p_st.limits.group_bytes = 40 * 1024;
    for (plat, m, kern) in [(p_dyn, 2048, K256), (p_st, 256, K128)] {
        let dev = dev_on(plat, pins_mx8(BF16_FORM, BF16_FORM), Compute::Bf16).favoring(kern);
        for (k, fits) in [(512, true), (608, false)] {
            let ns = names(&low(&mm_graph(2048, k, false, DType::F32), m, &dev));
            assert_eq!(ns.contains(&kern), fits, "{kern} k={k}: {ns:?}");
        }
    }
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
        let base = dev_on(cuda_gb10("sm_121"), pins_mx8(act, act), Compute::Exact);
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
        .on(cuda_gb10("sm_121"))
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
    let dev_mid = dev_on(cuda_gb10("sm_121"), mid_pins, Compute::Bf16);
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

fn run_prefill_case(s: &Settings, c: (bool, bool, usize, usize, usize, &str, &str), kvs: &[&str]) {
    let (bf16, add, m, n, k, rule, tail) = c;
    let (mx8, (act, dt)) = (named("mxfp8").unwrap(), act_form(bf16));
    let mk = |planar: bool| {
        let mut pins = pins_mx8(act, act);
        if planar {
            pins = pins.pin("w", named("mxfp8p").unwrap());
        }
        let dev = Device::guess(s)
            .pinned(pins)
            .with_compute(Compute::Bf16)
            .favoring(rule);
        with_knobs(dev, "cuda_mm_mxfp8_prefill", kvs)
    };
    let p = low(&mm_graph(n as u64, k as u64, add, dt), m as u64, &mk(false));
    let first = &p.steps[0];
    let n0 = first.kernel.name();
    assert!(n0 == KPREP || n0.starts_with(K128), "{:?}", names(&p));
    if kvs.contains(&"prep_warp_quads=1") {
        assert_eq!(n0, KPREP);
        assert!(step_text(first).contains("#define CMX_PREP_WARP_QUADS 1"));
    } else if kvs.iter().any(|s| s.starts_with("inline_max_n=")) {
        assert!(step_entry(first).contains("_128_in_"));
    }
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
    let got = gpu_out(p, s, &[&w_t], &ins);
    if k.is_multiple_of(256) {
        let pp = low(&mm_graph(n as u64, k as u64, add, dt), m as u64, &mk(true));
        assert!(
            has_prefix(&pp, "cuda_mxfp8p_"),
            "planar entry missing for {c:?}: {:?}",
            names(&pp)
        );
        let pgot = gpu_out(pp, s, &[&w_t], &ins);
        assert_eq!(bits(&pgot), bits(&got), "planar {c:?}");
    }
    assert_close(&want, &got, 0.998, 2.0, &format!("{c:?}"));
}

#[test]
fn prefill_knobs() {
    let gb = gb10_dev(BF16_FORM, BF16_FORM);
    let run = |m, n, k, fav: &str, kvs: &[&str]| {
        let d = with_knobs(gb.clone().favoring(fav), "cuda_mm_mxfp8_prefill", kvs);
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
    let small = ["tile_128s=1", "min_blocks=1", "prep_warp_quads=1"];
    for n in [4096, 12288] {
        let p = run(2048, n, 3072, K256, &small);
        assert_eq!(names(&p), [KPREP, K128]);
        assert_eq!(p.steps[0].kernel.shape(), Some(Shape::grid((24, 128), 128)));
        assert_eq!(p.steps[0].kernel.needs().group_bytes, 64);
        assert!(pfx(&p.steps[0]).contains("CMX_PREP_WARP_QUADS 1"));
        assert!(pfx(&p.steps[1]).contains("CMX_128_MIN_BLK 1"));
        let big = run(2048, n, 3072, K128, &["tile_128s=2"]);
        assert_eq!(names(&big), [KPREP, K256]);
        assert_eq!(
            big.steps[0].kernel.shape(),
            Some(Shape::grid((24, 64), 256))
        );
    }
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
    let in_k = &["inline_max_n=1024", "wide_min_rows_128=128"];
    let p_in576 = run(160, 576, 7168, K128, in_k);
    assert_eq!(
        p_in576.steps[0].kernel.source().entry(),
        "cuda_mxfp8_128_in_sk"
    );
    for (m, n, k, idx, want) in [
        (48, 576, 6144, 1, "tessera_mm_mxfp8_r64_mx8_sk"),
        (48, 2048, 6144, 1, "tessera_mm_mxfp8_r64_mx8"),
        (48, 576, 7168, 1, "tessera_mm_mxfp8_r64_mx8_k256_sk"),
    ] {
        let p = low(&mm_graph(n, k, false, DType::Bf16), m, &gb);
        assert_eq!(p.steps[idx].kernel.source().entry(), want);
    }
    for (n, k) in [(1536, 4096), (6144, 6144)] {
        let p = low(&mm_graph(n, k, false, DType::Bf16), 256, &gb);
        assert_eq!(names(&p), vec!["fast_mm_mxfp8_prep", "fast_mm_mxfp8_mx8"]);
    }
    let ov = with_knobs(
        gb.clone(),
        "cuda_mm_mxfp8_prefill",
        &["wide_min_rows_128=128"],
    );
    let p_ov = low(&mm_graph(1536, 4096, false, DType::Bf16), 256, &ov);
    assert!(has(p_ov, "cuda_mm_mxfp8_128_sk"));
    // sm_120 splits narrow 128-group prefill matmuls across 188 SMs.
    let sm120 = dev_on(
        cuda_platform("sm_120", "NVIDIA RTX PRO 6000", 99 * 1024),
        pins_mx8(BF16_FORM, BF16_FORM),
        Compute::Bf16,
    );
    let g_nar = mm_graph(256, 2048, false, DType::Bf16);
    assert!(has(low(&g_nar, 4096, &sm120), "cuda_mm_mxfp8_128_sk"));
    assert!(has(low(&g_nar, 4096, &gb), K128));
    let p_dev = gb10_dev(BF16_FORM, BF16_FORM)
        .pinned(pins_mx8(BF16_FORM, BF16_FORM).pin("w", named("mxfp8p").unwrap()));
    // Odd-256 planar keeps min_rows_128 and lowers at m=128.
    let p6 = low(&mm_graph(8192, 1280, false, DType::Bf16), 6, &p_dev);
    assert!(avoids(&p6, "cuda_mm_mxfp8_"));
    let p128 = low(&mm_graph(8192, 1280, false, DType::Bf16), 128, &p_dev);
    assert!(has_entry(&p128, "cuda_mxfp8p_128_plain"));
    let p128_nar = low(
        &mm_graph(256, 1280, false, DType::Bf16),
        128,
        &p_dev.clone().favoring(K128),
    );
    assert!(has_prefix(&p128_nar, "cuda_mxfp8p_"));
}

#[test]
fn mxfp8_prefill_cuda_parity() {
    let Some(s) = cuda_settings() else { return };
    if Device::guess(&s).platform.mxfp8_tile().is_none() {
        return;
    }
    // Cover 128, split-K, 256x128, and non-256 K%32 remainders.
    let cases = [
        0usize, 0, 128, 128, 256, 0, 0, 1, 0, 130, 144, 512, 0, 0, 0, 1, 256, 256, 512, 0, 0, 1, 0,
        512, 256, 1024, 0, 1, 0, 0, 2048, 768, 512, 1, 0, 1, 0, 1664, 1024, 512, 1, 0, 0, 1, 1664,
        1040, 512, 1, 0, 1, 0, 128, 144, 32, 0, 0, 0, 1, 130, 272, 64, 0, 0, 1, 0, 256, 256, 96, 0,
        0, 0, 0, 128, 256, 128, 0, 0, 1, 0, 128, 144, 160, 0, 0, 0, 1, 256, 272, 192, 0, 0, 1, 0,
        128, 256, 224, 0, 0, 1, 0, 256, 512, 576, 0, 0, 0, 1, 130, 272, 608, 0, 0, 1, 0, 512, 256,
        1120, 0, 1, 1, 0, 1536, 1024, 608, 1, 0, 1, 0, 1312, 1024, 544, 1, 0, 1, 0, 1440, 1024,
        544, 1, 0, 1, 0, 1536, 1024, 32, 1, 0,
    ];
    for v in cases.chunks(7) {
        let (bf16, add, m, n, k) = (v[0] != 0, v[1] != 0, v[2], v[3], v[4]);
        let rule = [K128, K256][v[5]];
        let tail = [rule, KRED][v[6]];
        run_prefill_case(&s, (bf16, add, m, n, k, rule, tail), &[]);
    }
    let prep = &["prep_warp_quads=1", "inline_max_n=0"];
    run_prefill_case(&s, (true, false, 130, 144, 512, K128, K128), prep);
    // Inline-X tail-N (FULL=false) sync regression for split-K and plain paths.
    let in_k = &["inline_max_n=1024", "wide_min_rows_128=128"];
    let in_p = &[
        "inline_max_n=1024",
        "wide_min_rows_128=128",
        "min_groups_128=1",
        "target_sk_groups=1",
    ];
    run_prefill_case(&s, (true, false, 160, 576, 7168, K128, KRED), in_k);
    run_prefill_case(&s, (true, false, 160, 576, 2048, K128, K128), in_p);
    // Odd-256 planar parity on 128x128 and 256x128 tiles.
    run_prefill_case(&s, (true, false, 128, 256, 1280, K128, KRED), &[]);
    let k256_odd = &["min_rows_256=256", "min_groups_256=1"];
    run_prefill_case(&s, (true, false, 256, 256, 768, K256, K256), k256_odd);
}

#[test]
fn mxfp8_multi_lowering() {
    let (sk, msk) = ("cuda_mm_mxfp8_128_sk", "cuda_mm_mxfp8_128_multi_sk");
    // F32 QKV without reshape shares one prep across separate matmuls.
    let shared = [(KPREP, 1), (K128, 1), (sk, 2), (KRED, 2)];
    let multi = [
        (KPREP, 1),
        ("cuda_mm_mxfp8_128_multi", 1),
        (sk, 0),
        (KRED, 0),
    ];
    let multi_sk = [(KPREP, 1), (msk, 1), ("cuda_mm_mxfp8_multi_reduce", 1)];
    let ws = [("w0", 2048), ("w1", 256), ("w2", 256)];
    let qkv = multi_graph(8192, &ws, DType::F32, false);
    let fused = multi_graph(8192, &ws, DType::Bf16, true);
    let dev = multi_dev(&["w0", "w1", "w2"], "mxfp8");
    let tuned = with_knobs(
        dev.clone(),
        "cuda_mm_mxfp8_prefill",
        &["prep_warp_quads=1", "min_blocks=1"],
    );
    let p = low(&fused, 512, &tuned);
    assert_eq!(p.steps[0].kernel.shape(), Some(Shape::grid((64, 32), 128)));
    assert!(step_text(&p.steps[1]).contains("#define CMX_128_MIN_BLK 1"));
    for (g, m, want) in [
        (&qkv, 2048u64, &shared[..]),
        (&qkv, 1536, &shared),
        (&fused, 2048, &multi),
        (&fused, 512, &multi),
        (&fused, 128, &multi_sk),
    ] {
        let ns = names(&low(g, m, &dev));
        for &(kernel, n) in want {
            assert_eq!(count(&ns, kernel), n, "m={m} {kernel}: {ns:?}");
        }
    }
    // Odd-multiple planar siblings (K=1280) lower via cuda_mxfp8p_128_m2*.
    let p_ws = [("w0", 2048), ("w1", 2048)];
    let p_g = multi_graph(1280, &p_ws, DType::Bf16, true);
    let p_dev = multi_dev(&["w0", "w1"], "mxfp8p");
    assert!(avoids(&low(&p_g, 6, &p_dev), "cuda_mm_mxfp8_"));
    for m in [128u64, 256] {
        let p = low(&p_g, m, &p_dev);
        assert!(
            has_prefix(&p, "cuda_mxfp8p_128_m2"),
            "odd-planar multi m={m}: {:?}",
            names(&p)
        );
    }
}

fn run_multi_cuda_case(s: &Settings, bf16: bool, m: usize, ns: &[usize], k: usize, sk: bool) {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let (act, dt) = act_form(bf16);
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
    let want = ["cuda_mm_mxfp8_128_multi", "cuda_mm_mxfp8_128_multi_sk"][usize::from(sk)];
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
        let label = format!("m={m} ns={ns:?} k={k} bf16={bf16} out={i}");
        assert_close(w, g, 0.998, 2.0, &label);
    }
}

#[test]
fn mxfp8_multi_cuda_parity() {
    let Some(s) = cuda_settings() else { return };
    if Device::guess(&s).platform.mxfp8_tile().is_none() {
        return;
    }
    // Direct and split-K multi-output parity (nb<=8 and 9..=16).
    let cases = [
        1usize, 1024, 3, 512, 256, 256, 512, 0, 0, 1024, 2, 256, 144, 0, 512, 0, 1, 128, 3, 256,
        128, 144, 1024, 1, 0, 128, 2, 256, 128, 0, 1024, 1, 1, 256, 2, 512, 512, 0, 576, 0, 0, 256,
        2, 512, 512, 0, 608, 0, 1, 128, 2, 256, 128, 0, 1056, 1, 1, 256, 2, 576, 576, 0, 512, 0, 0,
        256, 3, 640, 512, 768, 512, 0, 1, 128, 2, 576, 576, 0, 1024, 1, 0, 128, 2, 640, 640, 0,
        1024, 1,
    ];
    for v in cases.chunks(8) {
        let ns = v[3..3 + v[2]].to_vec();
        run_multi_cuda_case(&s, v[0] != 0, v[1], &ns, v[6], v[7] != 0);
    }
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
        &bf.clone().without(KPREP),
    );
    assert_eq!(names(&barred), vec!["cuda_mm_mxfp8_k32"]);
    let h100 = low(&mm_graph(7168, 576, false, DType::Bf16), 256, &sm90_bf16());
    assert_eq!(names(&h100), vec!["cuda_mm_mxfp8_k32"]);
    // K=576 uses K64 SMEM and M=40 planar uses split-K.
    let p576 = low(&mm_graph(5120, 576, false, DType::Bf16), 256, &bf);
    let (k64, gb) = (
        pfx(&p576.steps[1]),
        p576.steps[1].kernel.needs().group_bytes,
    );
    assert!(k64.contains("CMX_K64 1") && gb == 38_000);
    let p608 = low(&mm_graph(5120, 608, false, DType::Bf16), 256, &bf);
    let (k64, gb) = (
        pfx(&p608.steps[1]),
        p608.steps[1].kernel.needs().group_bytes,
    );
    assert!(!k64.contains("CMX_K64") && gb == 46_176);
    let p256 = low(
        &mm_graph(5120, 576, false, DType::Bf16),
        2048,
        &bf.clone().without("cuda_mm_mxfp8_128"),
    );
    let (k64, ds) = (
        pfx(&p256.steps[1]),
        p256.steps[1].kernel.needs().dynamic_shared,
    );
    assert!(!k64.contains("CMX_K64") && ds == 94_240);
    let pp = pins_mx8(BF16_FORM, BF16_FORM).pin("w", named("mxfp8p").unwrap());
    let p_dev = bf.pinned(pp).without("fast_mm_mxfp8_mx8");
    let p40 = low(&mm_graph(5120, 8192, false, DType::Bf16), 40, &p_dev);
    assert_eq!(p40.steps[1].kernel.source().entry(), "cuda_mxfp8p_128_sk");
}

fn swiglu_mm_graph(n: u64, k: u64, lim: Option<f32>, dt: DType) -> Graph {
    use tessera_trace::Act;
    let (m, rows): (_, DimExpr) = (Model::new(vec![Dim::bounded(Rows, 4096)]), Rows.into());
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![n.into(), k.into()], dt),
    ));
    let p = logits(TensorType::new(vec![rows, k.into()], dt));
    let [gate, up] = m.entry(EntryKind::Forward, [p.clone(), p]);
    let act = match lim {
        Some(l) => gate.min(l).act(Act::Silu).mul(&up.min(l).max(-l)),
        None => gate.act(Act::Silu).mul(&up),
    };
    m.finish([(Role::Logits, &act.matmul(&w))])
}

#[test]
fn swiglu_prep_parity() {
    let g_cl = swiglu_mm_graph(5120, 576, Some(10.0), DType::Bf16);
    let g_un = swiglu_mm_graph(2048, 512, None, DType::Bf16);
    let g_sm = swiglu_mm_graph(512, 512, None, DType::Bf16);
    let dev = gb10_dev(BF16_FORM, BF16_FORM);
    let ks = "cuda_mm_mxfp8_swiglu_prep";
    for (g, tag) in [(&g_cl, "clamped"), (&g_un, "plain"), (&g_sm, "small_n")] {
        assert_eq!(names(&low(g, 256, &dev)), vec![ks, K128], "{tag}");
    }
    let off = with_knobs(dev, "cuda_mm_mxfp8_prefill", &["swiglu_prep=0"]);
    assert!(avoids(&low(&g_cl, 256, &off), ks) && avoids(&low(&g_sm, 256, &off), ks));

    let Some(s) = cuda_settings().filter(|s| Device::guess(s).platform.mxfp8_tile().is_some())
    else {
        return;
    };
    let mx8 = named("mxfp8").expect("mxfp8 form");
    for (bf16, m, n, k, lim) in [
        (true, 256usize, 512usize, 576usize, Some(10.0f32)),
        (false, 130, 272, 576, Some(10.0)),
        (true, 256, 512, 512, None),
        (false, 130, 272, 608, Some(7.0)),
    ] {
        let forms = [(F32_FORM, DType::F32), (BF16_FORM, DType::Bf16)];
        let (act, dt) = forms[usize::from(bf16)];
        let g = swiglu_mm_graph(n as u64, k as u64, lim, dt);
        let ref_g = swiglu_mm_graph(n as u64, k as u64, lim, DType::F32);
        let d = Device::guess(&s)
            .pinned(pins_mx8(act, act))
            .with_compute(Compute::Bf16)
            .favoring(K128);
        let p = low(&g, m as u64, &d);
        assert_eq!(p.steps[0].kernel.name(), ks);
        let mut rng = Noise(0x5B19_0001 ^ (m as u64) ^ ((k as u64) << 8));
        let w_t = rand_tensor(&mut rng, vec![n, k], 0.015, mx8);
        let mk = |r: &mut Noise| (0..m * k).map(|_| r.draw() * 12.0).collect::<Vec<f32>>();
        let (g_raw, u_raw) = (mk(&mut rng), mk(&mut rng));
        let want = ref_out(
            &ref_g,
            std::slice::from_ref(&w_t),
            &[
                Tensor::f32(vec![m, k], act.roundtrip(&g_raw)),
                Tensor::f32(vec![m, k], act.roundtrip(&u_raw)),
            ],
        );
        let ins = [
            act_in(vec![m, k], &g_raw, bf16),
            act_in(vec![m, k], &u_raw, bf16),
        ];
        let got = gpu_out(p, &s, &[&w_t], &ins);
        let unf = gpu_out(
            low(
                &g,
                m as u64,
                &with_knobs(d, "cuda_mm_mxfp8_prefill", &["swiglu_prep=0"]),
            ),
            &s,
            &[&w_t],
            &ins,
        );
        let tag = format!("{m}x{n}x{k} bf={bf16}");
        assert_close(&want, &got, 0.998, 2.0, &format!("swiglu {tag}"));
        assert_close(&unf, &got, 0.999, 1.0, &format!("swiglu-vs-off {tag}"));
    }
}

/// `hn = norm(hyper + y * inj) * (1 + gain)`, then `hn @ w`.
fn hc_graph(hc: u64, hidden: u64, n: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 8192)]);
    let r = || DimExpr::from(Rows);
    let ty = |s: Vec<DimExpr>| TensorType::new(s, DType::Bf16);
    let field = |f: &str| [PathSeg::Field(f.into())];
    let gain = Vector::of(m.weight(&field("gain"), ty(vec![(hc * hidden).into()])));
    let w = Linear::of(m.weight(&field("w"), ty(vec![n.into(), (hc * hidden).into()])));
    let port = |s| logits(ty(s));
    let ports = [
        port(vec![r(), hc.into(), hidden.into()]),
        port(vec![r(), hidden.into()]),
        port(vec![r(), hc.into()]),
    ];
    let [hyper, y, inj] = m.entry(EntryKind::Forward, ports);
    let y = y
        .reshape(vec![r(), 1u64.into(), hidden.into()])
        .expand(1, hc);
    let inj = inj
        .reshape(vec![r(), hc.into(), 1u64.into()])
        .expand(2, hidden);
    let post = hyper.add(&y.mul(&inj));
    let rms = post.rms(1e-6).reshape(vec![r(), (hc * hidden).into()]);
    let hn = rms.add(&rms.mul_vector(&gain));
    let out = hn.matmul(&w);
    m.finish([
        (Role::Logits, &out),
        (Role::Logits, &hn),
        (Role::Logits, &post),
    ])
}

#[test]
fn cuda_hc_fold_parity() {
    let cuda = |s: &Settings| s.gpu() == Some(Backend::Cuda);
    let Some(settings) = runs().into_iter().find(cuda).filter(|_| picked().is_some()) else {
        return;
    };
    let (hc, hidden, n, rows) = (4usize, 2048usize, 2048usize, 1024usize);
    let g = hc_graph(hc as u64, hidden as u64, n as u64);
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let pins = Pins::all(BF16_FORM).pin("w", mx8);
    let dev = Device::guess(&settings)
        .pinned(pins)
        .with_compute(Compute::Bf16);
    if dev.platform.mxfp8_tile().is_none() {
        return;
    }
    let mut off = dev.clone();
    off.knobs.parse("cuda_mm_mxfp8_prefill:fold=0").unwrap();
    let plan = |d: &Device| lower(&g, 0, &[(Rows, rows as u64)], d).unwrap();
    let (fold, prep) = (plan(&dev), plan(&off));
    let preps = |p: &tessera_lower::Plan| {
        p.steps
            .iter()
            .filter(|s| s.kernel.name() == "cuda_mm_mxfp8_prep")
            .count()
    };
    assert_eq!((preps(&fold), preps(&prep)), (0, 1));
    let mut rng = Noise(0x4C_F01D);
    let mut fill = |len: usize, s: f32| (0..len).map(|_| rng.draw() * s).collect::<Vec<f32>>();
    let gain = Tensor::from_bytes(
        vec![hc * hidden],
        DType::Bf16,
        &BF16_FORM.pack(&fill(hc * hidden, 0.5)),
    );
    let w = Tensor::f32(
        vec![n, hc * hidden],
        mx8.roundtrip(&fill(n * hc * hidden, 0.1)),
    );
    let bf = |sh: Vec<usize>, v: &[f32]| Tensor::from_bytes(sh, DType::Bf16, &BF16_FORM.pack(v));
    let ins = [
        bf(vec![rows, hc, hidden], &fill(rows * hc * hidden, 1.0)),
        bf(vec![rows, hidden], &fill(rows * hidden, 1.0)),
        bf(vec![rows, hc], &fill(rows * hc, 1.0)),
    ];
    let outs = [fold, prep].map(|p| {
        let mut rt = open(p, &settings).unwrap();
        rt.load(0, gain.view()).unwrap();
        rt.load(1, w.view()).unwrap();
        rt.run(&ins.iter().map(Tensor::view).collect::<Vec<_>>())
            .unwrap()
    });
    for (a, b) in outs[0].iter().zip(&outs[1]) {
        assert_eq!(a.bytes(), b.bytes(), "fold changes an output");
    }
}

fn ws128_epi_graph(epi_k: usize, n: u64, k: u64, dt: DType) -> Graph {
    match epi_k {
        2 => lin_graph(8192, n, k, dt, Epi::Sigmoid),
        3 => {
            let md = Model::new(vec![Dim::bounded(Rows, 8192)]);
            let wt = |sh| TensorType::new(sh, dt);
            let w =
                Linear::of(md.weight(&[PathSeg::Field("w".into())], wt(vec![n.into(), k.into()])));
            let b = Vector::of(md.weight(&[PathSeg::Field("b".into())], wt(vec![n.into()])));
            let [x] = md.entry(
                EntryKind::Forward,
                [logits(wt(vec![Rows.into(), k.into()]))],
            );
            md.finish([(Role::Logits, &x.matmul(&w).add_vector(&b))])
        }
        _ => mm_graph(n, k, epi_k == 1, dt),
    }
}

#[test]
fn mxfp8_ws128_parity() {
    let mxp = named("mxfp8p").expect("mxfp8p form");
    let kn = |d, kv: &[&str]| with_knobs(d, "cuda_mm_mxfp8_prefill", kv);
    let p_dev = |act| {
        let mut pins = Pins::all(act).pin("w", mxp);
        (pins.activations, pins.outputs) = (act, act);
        dev_on(cuda_gb10("sm_121"), pins, Compute::Bf16)
    };
    let (dev, f32_dev) = (p_dev(BF16_FORM), p_dev(F32_FORM));
    let kvs: [&[&str]; 2] = [
        &["min_groups_128=1", "inline_max_n=0"],
        &[
            "min_groups_128=96",
            "target_sk_groups=128",
            "inline_max_n=0",
        ],
    ];
    let unaligned_sk = |p: &Plan, m: usize, n: usize, k: usize| {
        let mm = p
            .steps
            .iter()
            .find(|s| s.kernel.source().entry().contains("_ws128_"))
            .unwrap();
        let ks = mm.write.len / (m * n);
        ks > 1 && (0..ks).any(|sp| !((sp * (k / 128)) / ks).is_multiple_of(4))
    };
    let p_plain = low(&mm_graph(5120, 5120, false, DType::Bf16), 512, &dev);
    assert!(has_entry(&p_plain, "cuda_mxfp8p_ws128_plain"));
    assert_eq!(
        p_plain.steps[1].kernel.shape(),
        Some(Shape::grid((48, 1), 288))
    );
    for &(kv, m) in &[("tma_ws=0", 512u64), ("ws_min_rows=512", 256)] {
        let p = low(
            &mm_graph(5120, 5120, false, DType::Bf16),
            m,
            &kn(dev.clone(), &[kv]),
        );
        assert!(has_entry(&p, "cuda_mxfp8p_128_plain"));
    }
    for ek in [1, 2, 3] {
        let p = low(&ws128_epi_graph(ek, 1536, 1536, DType::F32), 512, &f32_dev);
        assert!(has_entry(&p, "cuda_mxfp8p_ws128_epi"));
    }
    let sk_d = dev.clone().favoring(K128);
    assert!(has_entry(
        &low(&mm_graph(1536, 2048, false, DType::Bf16), 256, &sk_d),
        "cuda_mxfp8p_ws128_sk"
    ));
    for &(m, n) in &[
        (512u64, 1536u64),
        (512, 5120),
        (2048, 4096),
        (8192, 6144),
        (8192, 8192),
    ] {
        assert!(has_entry(
            &low(&mm_graph(n, 5120, false, DType::Bf16), m, &dev),
            "cuda_mxfp8p_ws128_plain"
        ));
    }
    let m2d = multi_dev(&["w0", "w1"], "mxfp8p");
    let m3d = multi_dev(&["w0", "w1", "w2"], "mxfp8p");
    let p_m2 = low(
        &multi_graph(1536, &[("w0", 1024), ("w1", 656)], DType::Bf16, true),
        512,
        &m2d,
    );
    let p_m3 = low(
        &multi_graph(
            1024,
            &[("w0", 256), ("w1", 128), ("w2", 144)],
            DType::Bf16,
            true,
        ),
        256,
        &m3d,
    );
    assert!(
        has_entry(&p_m2, "cuda_mxfp8p_ws128_m2") && has_entry(&p_m3, "cuda_mxfp8p_ws128_m3_sk")
    );
    let p_usk = low(
        &mm_graph(1024, 5120, false, DType::Bf16),
        512,
        &kn(sk_d, kvs[1]),
    );
    let p_musk = low(
        &multi_graph(4608, &[("w0", 256), ("w1", 144)], DType::Bf16, true),
        257,
        &kn(m2d, kvs[1]),
    );
    assert!(unaligned_sk(&p_usk, 512, 1024, 5120) && unaligned_sk(&p_musk, 257, 400, 4608));

    let Some(s) = cuda_settings().filter(|s| Device::guess(s).platform.mxfp8_tile().is_some())
    else {
        return;
    };
    let entries = [
        "cuda_mxfp8p_ws128_plain",
        "cuda_mxfp8p_ws128_epi",
        "cuda_mxfp8p_ws128_sk",
    ];
    // (bf16, epi, m, n, k, kv, entry)
    let cases = [
        1usize, 0, 256, 256, 512, 0, 0, 1, 0, 257, 144, 512, 0, 0, 1, 0, 256, 16, 512, 0, 0, 1, 0,
        513, 656, 1536, 0, 0, 1, 0, 512, 1536, 5120, 0, 0, 0, 1, 300, 272, 1024, 0, 1, 0, 2, 300,
        272, 1024, 0, 1, 0, 3, 300, 272, 1024, 0, 1, 0, 0, 257, 272, 1536, 0, 0, 1, 0, 256, 256,
        2048, 1, 2, 1, 0, 512, 1024, 5120, 1, 2, 1, 0, 257, 656, 4608, 1, 2,
    ];
    for v in cases.chunks(7) {
        let (bf16, epi_k, m, n, k) = (v[0] != 0, v[1], v[2], v[3], v[4]);
        let (act, dt) = act_form(bf16);
        let mut pins = Pins::all(act).pin("w", mxp);
        (pins.activations, pins.outputs) = (act, act);
        let base = Device::guess(&s)
            .pinned(pins)
            .with_compute(Compute::Bf16)
            .favoring(K128);
        let ws_d = kn(base, kvs[v[5]]);
        let off_d = kn(ws_d.clone(), &["tma_ws=0"]);
        let g = ws128_epi_graph(epi_k, n as u64, k as u64, dt);
        let (pw, pb) = (low(&g, m as u64, &ws_d), low(&g, m as u64, &off_d));
        assert!(
            has_entry(&pw, entries[v[6]]),
            "{m}x{n}x{k}: {:?}",
            names(&pw)
        );
        assert!(v[6] != 2 || k <= 2048 || unaligned_sk(&pw, m, n, k));
        let mut rng = Noise(0x2C00_0000 ^ (m as u64 * 17) ^ (n as u64 * 31) ^ k as u64);
        let w_t = rand_tensor(&mut rng, vec![n, k], 0.25, mxp);
        let b_t = Tensor::f32(vec![n], (0..n).map(|_| rng.draw() * 0.2).collect());
        let x_raw: Vec<f32> = (0..m * k).map(|_| rng.draw() * 0.5).collect();
        let r_raw: Vec<f32> = (0..m * n).map(|_| rng.draw() * 0.5).collect();
        let mut ins = vec![act_in(vec![m, k], &x_raw, bf16)];
        if epi_k == 1 {
            ins.push(act_in(vec![m, n], &r_raw, bf16));
        }
        let ws: Vec<&Tensor> = if epi_k == 3 {
            vec![&w_t, &b_t]
        } else {
            vec![&w_t]
        };
        assert_eq!(
            bits(&gpu_out(pw, &s, &ws, &ins)),
            bits(&gpu_out(pb, &s, &ws, &ins)),
            "ws128 {m}x{n}x{k} epi={epi_k}"
        );
    }
    let m_entries = [
        "cuda_mxfp8p_ws128_m2",
        "cuda_mxfp8p_ws128_m3",
        "cuda_mxfp8p_ws128_m2_sk",
        "cuda_mxfp8p_ws128_m3_sk",
    ];
    let mcases = [
        300usize, 2, 256, 144, 0, 1024, 0, 0, 257, 3, 256, 128, 144, 1536, 0, 1, 257, 2, 256, 144,
        0, 2048, 1, 2, 256, 3, 256, 128, 144, 2048, 1, 3, 257, 2, 256, 144, 0, 4608, 1, 2, 512, 3,
        256, 256, 144, 4608, 1, 3,
    ];
    for v in mcases.chunks(8) {
        let (m, ns, k) = (v[0], &v[2..2 + v[1]], v[5]);
        let specs: Vec<_> = ["w0", "w1", "w2"]
            .into_iter()
            .zip(ns.iter().map(|&n| n as u64))
            .collect();
        let g = multi_graph(k as u64, &specs, DType::Bf16, true);
        let pins = specs
            .iter()
            .fold(Pins::all(BF16_FORM), |p, &(nm, _)| p.pin(nm, mxp));
        let ws_d = kn(
            Device::guess(&s).pinned(pins).with_compute(Compute::Bf16),
            kvs[v[6]],
        );
        let off_d = kn(ws_d.clone(), &["tma_ws=0"]);
        let (pw, pb) = (low(&g, m as u64, &ws_d), low(&g, m as u64, &off_d));
        assert!(
            has_entry(&pw, m_entries[v[7]]),
            "{}: {:?}",
            m_entries[v[7]],
            names(&pw)
        );
        assert!(v[7] < 2 || k <= 2048 || unaligned_sk(&pw, m, ns.iter().sum(), k));
        let mut rng = Noise(0x2C55_0001 ^ (m as u64) ^ (k as u64 * 13));
        let x_raw: Vec<f32> = (0..m * k).map(|_| rng.draw() * 0.4).collect();
        let ws: Vec<_> = ns
            .iter()
            .map(|&n| rand_tensor(&mut rng, vec![n, k], 0.25, mxp))
            .collect();
        let x_in = act_in(vec![m, k], &BF16_FORM.roundtrip(&x_raw), true);
        let run_p = |p: Plan| {
            let mut rt = open(p, &s).expect("open");
            for (i, w) in ws.iter().enumerate() {
                rt.load(i as u32, w.view()).expect("load w");
            }
            rt.run(&[x_in.view()]).expect("run")
        };
        for (i, (a, b)) in run_p(pw).iter().zip(&run_p(pb)).enumerate() {
            assert_eq!(
                a.bytes(),
                b.bytes(),
                "ws128 multi {} out={i}",
                m_entries[v[7]]
            );
        }
    }
}
