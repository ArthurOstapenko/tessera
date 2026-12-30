//! Lowering, bounds, knob scope, and CUDA parity tests for `cuda_mxfp8_verify`.

use tessera_cuda_dflash::mxfp8_verify::{
    HC_DI_SRC, MAX_K, MAX_M, MAX_N, MIN_M, SRC, SWIGLU_SRC, check_bounds as cb,
};
use tessera_device::Backend;
use tessera_graph::{DType, Dim, DimName::Rows, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, named};
use tessera_lower::{Compute, Device, Pins, Plan, Platform, Settings, Shape, lower};
use tessera_rule_cases::testing::cuda::{cuda_host, gpu_out, step_entry, step_text};
use tessera_rule_cases::testing::linear::rand_tensor;
use tessera_rule_cases::testing::live::{exec, live_platform};
use tessera_rules as _;
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role::Logits};

fn dev_p(arch: &str, u: usize, bw: f64, mx8: bool, b: bool, c: Compute) -> Device {
    dev_f(arch, u, bw, mx8, b, c, "mxfp8")
}
fn dev_f(arch: &str, u: usize, bw: f64, mx8: bool, b: bool, c: Compute, wf: &str) -> Device {
    let io = [F32_FORM, BF16_FORM][usize::from(b)];
    let mut p = cuda_host(arch, arch, 99 << 10, true, Some(mx8));
    (p.units, p.bandwidth, p.integrated) = (u, bw, arch == "sm_121a");
    let pins = Pins::default()
        .pin("w", named(wf).unwrap())
        .activations(io)
        .outputs(io);
    Device::default().on(p).pinned(pins).with_compute(c)
}

fn graph(fix: Option<u64>, n: u64, k: u64, b: bool, epi: u8) -> Graph {
    let dt = [DType::F32, DType::Bf16][usize::from(b)];
    let m = Model::new(fix.map_or_else(|| vec![Dim::bounded(Rows, 256)], |_| vec![]));
    let wt = TensorType::new(vec![n.into(), k.into()], dt);
    let w = Linear::of(m.weight(&[PathSeg::Field("w".into())], wt));
    let r0 = || fix.map_or_else(|| Rows.into(), Into::into);
    let ty = |d: u64| TensorType::new(vec![r0(), d.into()], dt);
    let pt = |ty| Port { role: Logits, ty };
    if epi >= 2 {
        let [x, r] = m.entry(Forward, [pt(ty(k)), pt(ty(n))]);
        let h = x.matmul(&w).add(&r);
        return match epi {
            3 => m.finish([(Logits, &h.rms(1e-5)), (Logits, &h)]),
            _ => m.finish([(Logits, &h)]),
        };
    }
    let [x] = m.entry(Forward, [pt(ty(k))]);
    m.finish([(Logits, &x.matmul(&w))])
}

fn lo(n: u64, k: u64, m: u64, b: bool, e: u8, d: &Device) -> Plan {
    lower(&graph(None, n, k, b, e), 0, &[(Rows, m)], d).unwrap()
}

fn bb(s: &str) -> usize {
    tessera_lower::module::bare_bounds(s, Backend::Cuda)
}

#[test]
fn verify_bounds() {
    let b = |m, n, k, s| cb(m, n, k, s).is_none();
    assert_eq!(bb(SRC), 0);
    assert!(b(MIN_M - 1, 64, 32, 1) && b(MAX_M + 1, 64, 32, 1) && b(7, 0, 32, 1));
    assert!(b(7, 64, 0, 1) && b(7, 64, 48, 1) && b(7, 64, 32, 0) && b(7, 64, 32, 2));
    assert!(b(7, MAX_N + 1, 32, 1) && b(7, 64, MAX_K + 1, 1) && b(5, 64, 1 << 30, 2048));
    assert!(!b(5, 3584, 7168, 1) && !b(7, 1536, 7168, 8) && !b(8, 7168, 576, 1));
}

fn meta(p: &Plan) -> (&'static str, &'static str) {
    (step_entry(&p.steps[0]), step_text(&p.steps[0]))
}

fn preset_dev(chip: &str, pins: Pins) -> Device {
    let d = Device::default().on(Platform::preset("cuda", chip).unwrap());
    d.pinned(pins).with_compute(Compute::Bf16)
}

fn has_def(src: &str, pat: &str) -> bool {
    src.lines()
        .take_while(|l| l.starts_with("#define "))
        .any(|l| l.contains(pat))
}

fn has(s: &str, ks: &[&str]) -> bool {
    ks.iter().all(|k| s.contains(k))
}

fn grid(g: usize, t: usize) -> Option<Shape> {
    Some(Shape::grid((g, 1), t))
}

#[test]
fn verify_wins() {
    let r = "cuda_mxfp8_verify";
    let es = ["m16", "m16_sk", "m8", "m8_sk"].map(|s| format!("{r}_{s}"));
    let sh = [(3584u64, 7168u64, 0, 1), (7168, 576, 0, 0)];
    let sk = [(1535, 7168, 1, 1), (1536, 6144, 1, 1)];
    let p256 = [(3072, 1280, 0, 0), (512, 256, 0, 0), (256, 2304, 1, 0)];
    for wf in ["mxfp8", "mxfp8p"] {
        let align = named(wf).unwrap().align() as u64;
        let ew = ["m16", "m16_sk", "m8", "m8_sk"].map(|s| format!("cuda_{wf}_verify_{s}"));
        for (arch, u, bw) in [("sm_121a", 48, 273e9), ("sm_120a", 170, 1792e9)] {
            for b in [true, false] {
                let d = dev_f(arch, u, bw, true, b, Compute::Bf16, wf);
                let extra = if wf == "mxfp8p" && b { &p256[..] } else { &[] };
                for &(n, k, sk, k5) in sh.iter().chain(&sk).chain(extra) {
                    if wf == "mxfp8p" && !k.is_multiple_of(align.max(256)) {
                        continue;
                    }
                    for m in [5, 7, 8, 12, 16] {
                        let (pl, ok) = (lo(n, k, m, b, 0, &d), wf == "mxfp8p");
                        let (e, t) = meta(&pl);
                        assert!(
                            pl.steps.len() == 1
                                && e == ew[usize::from(m <= 8) * 2 + sk]
                                && has(t, &["MV_PLAIN 1", "MV_EARLY 1"])
                                && t.contains("MV_K512 1") == (k5 == 1)
                                && t.contains("MV_PLANAR 1") == ok
                                && (!ok || !t.contains("MV_SHORT_K 1"))
                        );
                    }
                }
            }
        }
    }
    let ps = |d: &mut Device, s: &str| d.knobs.parse(s).unwrap();
    let dg = dev_p("sm_121a", 48, 273e9, true, true, Compute::Bf16);
    let (mut blk, mut dk) = (dg.clone(), dg.clone().favoring(r));
    let k0 = "fast_mm_mxfp8:w8a16_rows=32,rows=7..7,chip=sm_121a";
    ps(&mut blk, k0);
    let da = dev_p("sm_89", 128, 1008e9, false, true, Compute::Bf16);
    let de = dev_p("sm_121a", 48, 273e9, true, true, Compute::Exact);
    let c = |m, e, d: &Device| lo(3584, 7168, m, true, e, d);
    let no = |p: Plan| p.steps.iter().all(|s| s.rule != r);
    assert!([1, 4, 17, 64].into_iter().all(|m| no(c(m, 0, &dg))));
    assert!([&da, &de, &blk].into_iter().all(|d| no(c(7, 0, d))));
    let sg = graph(Some(7), 3584, 7168, true, 0);
    assert!(no(lower(&sg, 0, &[], &blk).unwrap()));
    let _ = lower(&graph(None, 0, 1024, true, 0), 0, &[(Rows, 7)], &dg);
    let (pr, pa) = (c(7, 3, &dg), c(7, 2, &dg));
    assert!(pr.steps.len() == 2 && pr.steps[0].rule == r && pa.steps.len() == 1);
    assert!(pa.steps[0].rule == r && meta(&pa).1.contains("MV_MID_BF16 1"));
    ps(&mut dk, "cuda_mxfp8_verify:splits=4,rows=7..7");
    ps(&mut dk, "cuda_mxfp8_verify:sk_m8_min_blocks=2,rows=7..7");
    let ((e7, t7), (e1, t1)) = (meta(&c(7, 0, &dk)), meta(&lo(128, 6144, 5, true, 0, &dg)));
    ps(&mut dk, "cuda_mxfp8_verify:min_chunks=2");
    let (_, t2) = meta(&lo(128, 6144, 5, true, 0, &dk));
    assert!(e7 == es[3] && meta(&c(8, 0, &dk)).0 == es[2] && t7.contains("MV_SK_M8_BLK 2"));
    assert!(e1 == es[3] && t1.contains("MV_ONE_CHUNK 1") && !t2.contains("MV_ONE_CHUNK 1"));
    for v in [2, 3] {
        ps(&mut dk, &format!("{r}:evict={v}"));
        assert!(meta(&c(7, 0, &dk)).1.contains(&format!("MV_EVICT {v}")));
    }
    let d120 = dev_p("sm_120", 170, 1502e9, true, true, Compute::Bf16);
    let d121 = dev_p("sm_121", 48, 273e9, true, true, Compute::Bf16);
    let ml = |n, k, m, d: &Device| meta(&lo(n, k, m, true, 0, d));
    let gs = |n, k, m, d: &Device| lo(n, k, m, true, 0, d).steps[0].kernel.shape();
    for m in 5..=8 {
        for n in [3072, 4096] {
            let p = lo(n, 3072, m, true, 0, &d120);
            let (e, s) = meta(&p);
            assert!(e == es[3] && s.contains("MV_ONE_CHUNK 1") && ml(n, 3072, m, &d121).0 == es[2]);
            assert_eq!(p.steps[0].kernel.shape(), grid(n as usize / 16 * 6, 128));
        }
    }
    assert!(ml(4097, 3072, 5, &d120).0 == es[2] && ml(4096, 3072, 9, &d120).0 == es[0]);
    let mut fixed_m = graph(Some(5), 4096, 3072, true, 0);
    fixed_m.dims.push(Dim::bounded(Rows, 16));
    let p_fm = lower(&fixed_m, 0, &[(Rows, 9)], &d120).unwrap();
    assert_eq!(meta(&p_fm).0, es[2]);
    for dev in [d120.clone().favoring(r), d121.clone().favoring(r)] {
        assert!(ml(256, 3072, 5, &dev).1.contains("MV_ONE_CHUNK 1"));
    }
    let (mut tuned, mut narrow) = (d120.clone(), d120.clone().favoring(r));
    ps(&mut tuned, "cuda_mxfp8_verify:target_groups=1024");
    assert_eq!(gs(4096, 3072, 5, &tuned), grid(256 * 3, 128));
    ps(&mut narrow, "cuda_mxfp8_verify:splits=12");
    ps(&mut narrow, "cuda_mxfp8_verify:fixed_splits=1");
    let t_nr = ml(256, 3072, 5, &narrow).1;
    assert!(has(t_nr, &["MV_ONE_HALF 1", "MV_SPLITS 12"]));
    for m in [8, 16] {
        let b = usize::from(m <= 8) * 2;
        let ((e0, t0), (e1, t1)) = (ml(2048, 4096, m, &d120), ml(2048, 4096, m, &d121));
        let (e3, t3) = ml(3584, 7168, m, &d120);
        assert!(e0 == es[b + 1] && t0.contains("MV_ONE_CHUNK 1") == (m <= 8));
        assert!(e3 == es[b + 1] && has(t3, &["MV_BN32 1", "MV_BN32_CPA 1"]));
        if m == 8 {
            assert!(e1 == es[2] && has(t1, &["MV_FMA_M 8", "MV_FMA_WARPS 4", "MV_EVICT 2"]));
        } else {
            assert!(e1 == es[1] && has(t1, &["MV_ONE_CHUNK 1", "MV_PRE_X 1"]));
        }
    }
    for (n, k, sk, cpa) in [
        (32768, 1280, 0, false),
        (4096, 1280, 1, false),
        (2048, 4096, 1, true),
    ] {
        let (e, t) = ml(n, k, 16, &d120);
        assert!(
            e == es[sk]
                && has(t, &["MV_BN32 1", "MV_EVICT 4"])
                && t.contains("MV_BN32_CPA 1") == cpa
        );
    }
    let ((_, t_nb), (e1, t1)) = (ml(5120, 2048, 16, &d120), ml(3584, 7168, 16, &d121));
    assert!(!t_nb.contains("MV_BN32 1") && e1 == es[1] && t1.contains("MV_K512_CO 1"));
    assert!(
        !t1.contains("MV_BN32 1")
            && !t1.contains("MV_EVICT 4")
            && ml(5120, 5120, 16, &d121).0 == es[1]
    );
    let (mut mc121, mut mc120) = (d121.clone(), d120.clone());
    ps(&mut mc121, "cuda_mxfp8_verify:min_chunks=1");
    ps(&mut mc120, "cuda_mxfp8_verify:min_chunks=2");
    for (n, k, g, d) in [(3584, 7168, 224 * 5, &mc121), (3584, 4096, 112 * 6, &mc120)] {
        assert_eq!(gs(n, k, 16, d), grid(g, 128));
    }
    assert_eq!(ml(1280, 5120, 12, &d121).0, es[1]);
    for wf in ["mxfp8", "mxfp8p"] {
        let df = dev_f("sm_121", 48, 273e9, true, true, Compute::Bf16, wf);
        let shared = [(8, 2304, 5120, 5), (8, 5120, 2048, 4), (8, 3584, 7168, 7)];
        let extra: &[(u64, u64, u64, usize)] = if wf == "mxfp8p" {
            &[
                (5, 576, 5120, 5),
                (6, 576, 5120, 5),
                (7, 1152, 5120, 5),
                (8, 1536, 6144, 6),
            ]
        } else {
            &[(5, 1152, 5120, 5), (6, 1536, 6144, 6), (7, 2304, 5120, 5)]
        };
        for &(m, n, k, w) in shared.iter().chain(extra) {
            let p = lo(n, k, m, true, 0, &df);
            let (e, t) = meta(&p);
            assert!(
                e == format!("cuda_{wf}_verify_m8")
                    && has(t, &[&format!("MV_FMA_M {m}"), &format!("MV_FMA_WARPS {w}")])
            );
            assert_eq!(p.steps[0].kernel.shape(), grid(n as usize, w * 32));
        }
        let no_f: &[(u64, u64, u64)] = if wf == "mxfp8" {
            &[(5, 576, 5120), (8, 1536, 6144), (16, 2304, 5120)]
        } else {
            &[(16, 2304, 5120)]
        };
        for &(m, n, k) in no_f {
            let t = ml(n, k, m, &df).1;
            assert!(has(t, &["MV_ONE_CHUNK 1", "MV_PRE_X 1"]) && !has_def(t, "MV_FMA_M"));
        }
    }
    let (mut no_fma, mut ds) = (d121.clone(), d121.clone());
    ps(&mut no_fma, "cuda_mxfp8_verify:fma_max_rows=0");
    let t_nf = ml(5120, 5120, 8, &no_fma).1;
    assert!(!has_def(t_nf, "MV_FMA_M") && !t_nf.contains("MV_K512_CO 1"));
    assert!(!has_def(ml(5120, 5120, 8, &d120).1, "MV_FMA_M"));
    let sk = |d: &Device, n, k, e| meta(&lo(n, k, 6, true, e, d)).1.contains("MV_SHORT_K 1");
    assert!(sk(&d120, 5120, 576, 0) && sk(&ds, 5120, 576, 2) && sk(&ds, 64, 32, 0));
    assert!(!sk(&ds, 5120, 2048, 0) && !sk(&ds, 512, 5120, 0));
    ps(&mut ds, "cuda_mxfp8_verify:short_k=0");
    assert!(!sk(&ds, 5120, 576, 0));
    let dgb = preset_dev("sm_121", d121.pins.clone());
    assert_eq!(dgb.cache(), Some(22e6));
    for m in [6, 8, 16] {
        let (e, t) = ml(512, 5120, m, &dgb);
        assert!(e == es[usize::from(m <= 8) * 2 + 1] && t.contains("MV_ONE_CHUNK 1"));
    }
    for m in [8u64, 16] {
        for n in [1024u64, 1536, 2048, 2304] {
            let p = lo(n, 1280, m, true, 0, &dgb);
            let (e, t) = meta(&p);
            assert!(p.steps.len() == 1 && p.steps[0].rule == r && e == es[usize::from(m <= 8) * 2]);
            assert!(has_def(t, "MV_K256 1") && !has_def(t, "MV_EVICT"));
        }
    }
    let (t_px, t_k) = (ml(384, 7168, 12, &d121).1, ml(7168, 8448, 12, &d121).1);
    let t_120 = ml(384, 7168, 12, &d120).1;
    assert!(
        ml(128, 7168, 7, &d121).1.contains("MV_ONE_HALF 1")
            && ml(128, 7168, 7, &d120).1.contains("MV_ONE_HALF 1")
            && has(t_k, &["MV_K256 1", "MV_M16_BLK 5"])
            && has(ml(2048, 1280, 12, &d120).1, &["MV_K256 1", "MV_M16_BLK 5"])
    );
    assert!(
        has(t_px, &["MV_ONE_CHUNK 1", "MV_PRE_X 1"])
            && !t_120.contains("MV_PRE_X 1")
            && !t_120.contains("MV_ONE_HALF 1")
    );
    let mut dp = dev_f("sm_121", 48, 273e9, true, true, Compute::Bf16, "mxfp8p");
    let p = lo(5120, 8192, 16, true, 0, &dp);
    let (e, t) = meta(&p);
    assert!(e == "cuda_mxfp8p_verify_m16_sk" && p.steps[0].kernel.shape() == grid(480, 128));
    assert!(has(t, &["MV_BN32 1", "MV_SK_M16_BLK 6"]) && !has_def(t, "MV_BN32_CPA 1"));
    let (e8, t8) = ml(4096, 1280, 6, &dp);
    assert!(e8 == "cuda_mxfp8p_verify_m8" && has(t8, &["MV_BN32 1", "MV_M8_BLK 6"]));
    assert!(!has_def(ml(32768, 1280, 16, &dp).1, "MV_BN32 1"));
    ps(&mut dp, "cuda_mxfp8_verify:bn32_cpa=1");
    assert!(has(
        ml(5120, 2048, 16, &dp).1,
        &["MV_BN32 1", "MV_BN32_CPA 1"]
    ));
    ps(&mut dp, "cuda_mxfp8_verify:planar_bn32=0");
    assert!(!has_def(ml(5120, 8192, 16, &dp).1, "MV_BN32 1"));
}

fn cuda_mx8_dev() -> Option<(Settings, Device)> {
    let (set, plat) = live_platform(|s| lo(64, 64, 5, true, 0, &Device::guess(s)))?;
    plat.mxfp8_tile()?;
    let d0 = Device::guess(&set);
    Some((set, d0))
}

fn assert_close(want: &[f32], got: &[f32], tag: &str) {
    let d2: f32 = want.iter().zip(got).map(|(a, b)| (a - b) * (a - b)).sum();
    let w2: f32 = want.iter().map(|a| a * a).sum();
    let (cos, rel) = (cosine_f32(want, got), (d2 / w2.max(1e-12)).sqrt());
    assert!(cos >= 0.994 && rel <= 0.10, "{tag}: {cos:.6}/{rel:.4}");
}

#[test]
fn verify_parity() {
    tessera_gpukit::testing::require_gpu();
    let Some((set, d0)) = cuda_mx8_dev() else {
        return;
    };
    let (mut rng, rule) = (Noise(0x5B08_F816), "cuda_mxfp8_verify");
    let cases = [
        (5, 3584, 7168, 0, 0),
        (6, 7168, 576, 0, 0),
        (16, 1535, 7168, 2, 0),
        (5, 128, 6144, 0, 0),
        (6, 1535, 1280, 0, 0),
        (16, 1536, 1280, 2, 0),
        (5, 128, 256, 0, 0),
        (7, 256, 2304, 0, 0),
        (6, 5120, 576, 2, 1),
        (12, 5120, 576, 0, 1),
        (6, 65, 576, 0, 1),
        (5, 17, 32, 0, 1),
        (6, 1152, 5120, 0, 0),
        (7, 1152, 5120, 2, 0),
        (8, 1025, 2048, 2, 0),
        (8, 2049, 2048, 2, 0),
        (16, 1536, 5120, 0, 0),
        (16, 3585, 4096, 2, 0),
        (16, 4097, 1280, 2, 0),
        (6, 4096, 1280, 0, 0),
        (16, 1025, 1280, 2, 0),
        (16, 2305, 5120, 2, 0),
        (16, 5120, 2048, 0, 0),
    ];
    for wf in ["mxfp8", "mxfp8p"] {
        let (mx8, pfx) = (named(wf).unwrap(), format!("cuda_{wf}_"));
        let align = (mx8.align() as u64).max(256);
        let p = Pins::default().pin("w", mx8).activations(BF16_FORM);
        let dev = d0
            .clone()
            .pinned(p.outputs(BF16_FORM))
            .with_compute(Compute::Bf16);
        let split = [3072, 4096].into_iter().map(|n| ((5, n, 3072, 0, 0), true));
        let regular = cases
            .into_iter()
            .filter(|c| wf == "mxfp8" || (c.2 % align == 0 && c.4 == 0))
            .map(|case| (case, false));
        for ((m, n, k, e, sk), six) in regular.chain(split.filter(|_| wf == "mxfp8")) {
            let mut t = |r: u64, c: u64, f: &dyn Load| {
                let v: Vec<f32> = (0..(r * c) as usize).map(|_| rng.draw() * 0.5).collect();
                let sh = vec![r as usize, c as usize];
                let bf = Tensor::from_bytes(sh.clone(), DType::Bf16, &BF16_FORM.pack(&v));
                (Tensor::f32(sh, f.roundtrip(&v)), bf)
            };
            let ((w, _), (xr, xg), (rr, rg)) =
                (t(n, k, mx8), t(m, k, BF16_FORM), t(m, n, BF16_FORM));
            let (ws, ri, gi, ni) = ([w], [xr, rr], [xg, rg], 1 + usize::from(e == 2));
            let want = run(&graph(None, n, k, false, e), &ws, 0, &ri[..ni]).unwrap();
            let want = want[0].view().to_f32().unwrap();
            let variants: &[(Option<u32>, bool)] = match (sk, e) {
                _ if six => &[(None, false), (None, true)],
                (1, _) => &[(Some(3), false)],
                (0, 0) => &[(None, false), (Some(2), false), (Some(3), false)],
                _ => &[(None, false)],
            };
            for &(ev, fixed) in variants {
                let mut d = if six || sk == 1 || (wf == "mxfp8" && k % 512 == 256) {
                    dev.clone().favoring(rule)
                } else {
                    dev.clone()
                };
                let mut pk = |s: &str| d.knobs.parse(s).unwrap();
                pk(&format!("{rule}:short_k={sk}"));
                if let Some(v) = ev {
                    pk(&format!("{rule}:evict={v}"));
                }
                for (on, k) in [(six, "splits=6"), (fixed, "fixed_splits=1")] {
                    if on {
                        pk(&format!("{rule}:{k}"));
                    }
                }
                let pl = lo(n, k, m, true, e, &d);
                if six {
                    let src = meta(&pl).1;
                    assert!(src.contains("MV_ONE_CHUNK 1") && src.contains("MV_SPLITS 6") == fixed);
                }
                let st = &pl.steps[0];
                assert!(st.rule == rule && st.kernel.source().entry().starts_with(&pfx));
                let got = gpu_out(pl, &set, &[&ws[0]], &gi[..ni]);
                assert_close(&want, &got, &format!("{wf} {m}x{n}x{k}"));
            }
        }
        // Cancelling chunks across FMA warps stay finite via FP64 fallback.
        let (a, nf, kf) = (2.0f32.powi(127), 2048usize, 5120usize);
        let (mut wr, mut xr) = (vec![0.0; nf * kf], vec![0.0; 8 * kf]);
        wr[..kf].fill(1.0);
        (xr[0], xr[512], xr[2560]) = (a, -a, a);
        let wt = Tensor::f32(vec![nf, kf], mx8.roundtrip(&wr));
        let xt = Tensor::from_bytes(vec![8, kf], DType::Bf16, &BF16_FORM.pack(&xr));
        let mut df = dev.clone().favoring(rule);
        df.knobs.parse("cuda_mxfp8_verify:fma_max_rows=8").unwrap();
        let pl = lo(nf as u64, kf as u64, 8, true, 0, &df);
        assert!(meta(&pl).1.contains("MV_FMA_M 8"));
        let got = gpu_out(pl, &set, &[&wt], &[xt]);
        assert_eq!(got[0], a, "fma cancel {wf}");
    }
}

fn check_cuda_2w_parity(
    (g, ref_g, m, pins, rule, bf16_io, tag): (&Graph, &Graph, u64, Pins, &str, bool, String),
    ws: &[Tensor],
    x_f32: &Tensor,
) {
    let Some((set, d0)) = cuda_mx8_dev() else {
        return;
    };
    let mut dev = d0.pinned(pins).with_compute(Compute::Bf16);
    if rule == "cuda_mxfp8_verify_multi" {
        dev.knobs.parse("cuda_mxfp8_verify:fma_max_rows=8").unwrap();
    }
    let pl = lower(g, 0, &[(Rows, m)], &dev).unwrap();
    assert!(pl.steps.iter().any(|st| st.rule == rule));
    let x = if !bf16_io {
        x_f32.clone()
    } else {
        let p = BF16_FORM.pack(x_f32.floats().unwrap());
        Tensor::from_bytes(x_f32.shape.clone(), DType::Bf16, &p)
    };
    let want = run(ref_g, ws, 0, std::slice::from_ref(x_f32)).unwrap();
    let got = exec(pl, ws, &[x], &set);
    assert_eq!(got.len(), want.len());
    for (i, (g_t, w_t)) in got.iter().zip(&want).enumerate() {
        let (w, g) = (w_t.view().to_f32().unwrap(), g_t.view().to_f32().unwrap());
        assert_close(&w, &g, &format!("{tag} o={i}"));
    }
}

#[test]
fn swiglu_verify_parity() {
    use tessera_trace::Act;
    assert_eq!(bb(SWIGLU_SRC), 0);
    let (mut rng, rule) = (Noise(0x5357_4947), "cuda_mxfp8_verify_swiglu");
    let cases = [
        (16u64, 512u64, 2048u64, true, false, 0.0f32),
        (8, 512, 2048, false, true, 0.0),
        (5, 64, 576, true, true, 0.0),
        (6, 512, 1280, true, false, 0.0),
        (7, 576, 5120, true, false, 10.0),
        (16, 576, 5120, true, false, 0.0),
        (6, 576, 5120, true, true, 1.5),
        (16, 1536, 5120, true, false, 0.0),
        (16, 1537, 5120, true, true, 1.5),
        (8, 1152, 5120, true, false, 0.0),
        (7, 1536, 5120, false, false, 0.0),
        (8, 2048, 5120, true, false, 0.0),
        (16, 2048, 1280, true, false, 0.0),
        (16, 2304, 1280, true, false, 0.0),
    ];
    let mk_sg = |n: u64, k: u64, dt, swap, lim: f32| {
        let md = Model::new(vec![Dim::bounded(Rows, 64)]);
        let wt = TensorType::new(vec![n.into(), k.into()], dt);
        let wg = Linear::of(md.weight(&[PathSeg::Field("gate".into())], wt.clone()));
        let wu = Linear::of(md.weight(&[PathSeg::Field("up".into())], wt));
        let ty = TensorType::new(vec![Rows.into(), k.into()], dt);
        let [x] = md.entry(Forward, [Port { role: Logits, ty }]);
        let (mut g, mut up) = (x.matmul(&wg), x.matmul(&wu));
        if lim > 0.0 {
            g = g.min(lim);
            up = if swap {
                up.max(-lim).min(lim)
            } else {
                up.min(lim).max(-lim)
            };
        }
        let ga = g.act(Act::Silu);
        md.finish([(Logits, &if swap { up.mul(&ga) } else { ga.mul(&up) })])
    };
    for wf in ["mxfp8", "mxfp8p"] {
        let (mx8, pfx) = (named(wf).unwrap(), format!("cuda_{wf}_"));
        let align = (mx8.align() as u64).max(256);
        for (m, n, k, bf16_io, swap, lim) in cases {
            if wf == "mxfp8p" && !k.is_multiple_of(align) {
                continue;
            }
            let dt = [DType::F32, DType::Bf16][usize::from(bf16_io)];
            let act = [F32_FORM, BF16_FORM][usize::from(bf16_io)];
            let pins = Pins::all(act).pin("gate", mx8).pin("up", mx8);
            let g = mk_sg(n, k, dt, swap, lim);
            let ref_g = mk_sg(n, k, DType::F32, swap, lim);
            for (a, u, bw) in [
                ("sm_120", 188, 1792e9),
                ("sm_121a", 48, 273e9),
                ("sm_121", 48, 273e9),
            ] {
                let dev = dev_p(a, u, bw, true, bf16_io, Compute::Bf16).pinned(pins.clone());
                let pl = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
                let st = &pl.steps[0];
                let ok = pl.steps.len() == 1 && st.rule == rule;
                assert!(
                    ok && st.kernel.source().entry().starts_with(&pfx),
                    "sg {wf} {a}"
                );
                if a == "sm_121" && k == 5120 {
                    let (e, t) = meta(&pl);
                    let min_n = match (wf == "mxfp8p", m <= 6) {
                        (true, true) => 512,
                        (true, false) | (false, true) => 1024,
                        (false, false) => 2048,
                    };
                    if m <= 8 && n >= min_n {
                        assert!(e.ends_with("_m8_fused") && t.contains(&format!("MV_FMA_M {m}")));
                    } else if n >= 1536 {
                        assert!(e.ends_with("_fused") && t.contains("MV_SG_FUSED 1"));
                    } else if n == 576 && (m == 7 || m == 16) {
                        assert!(has(
                            t,
                            &["MV_ONE_CHUNK 1", "MV_PRE_X 1", "MV_SG_FUSED_SK 1"]
                        ));
                    }
                }
            }
            if wf == "mxfp8p" && m == 16 {
                let mix = Pins::all(act)
                    .pin("gate", named("mxfp8").unwrap())
                    .pin("up", mx8);
                let dev = dev_p("sm_120", 188, 1792e9, true, bf16_io, Compute::Bf16).pinned(mix);
                let p_mix = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
                assert!(p_mix.steps.iter().all(|s| s.rule != rule));
            }
            if bf16_io && !swap && lim == 0.0 {
                for chip in ["sm_120", "sm_121"] {
                    let pl = lower(&g, 0, &[(Rows, m)], &preset_dev(chip, pins.clone())).unwrap();
                    let t = meta(&pl).1;
                    let ev = if has_def(t, "MV_FMA_M") {
                        has_def(t, "MV_EVICT 2")
                    } else {
                        !has_def(t, "MV_EVICT")
                    };
                    assert!(pl.steps.len() == 1 && pl.steps[0].rule == rule && ev);
                    if k == 1280 {
                        let nb = 2 * (n as usize).div_ceil(16);
                        assert_eq!(pl.steps[0].kernel.shape(), grid(nb, 128));
                    }
                }
            }
            let sc = if lim > 0.0 && lim < 3.0 { 0.8 } else { 0.25 };
            let (nu, ku) = (n as usize, k as usize);
            let ws = [0, 1].map(|_| rand_tensor(&mut rng, vec![nu, ku], sc, mx8));
            let x_f32 = rand_tensor(&mut rng, vec![m as usize, ku], 0.5, act);
            let tag = format!("sg {wf} {m}x{n}x{k} b={bf16_io} s={swap} l={lim}");
            check_cuda_2w_parity((&g, &ref_g, m, pins, rule, bf16_io, tag), &ws, &x_f32);
        }
    }
    // Keep sm_120 SwiGLU fused across BN32 shapes.
    let mx8 = named("mxfp8").unwrap();
    let bn32_sg: &[(&[u64], &[u64], &[u64])] = &[
        (&[12, 16], &[2048, 2304], &[4096, 5120, 6144, 7168]),
        (&[5, 7, 8, 12, 16], &[4096], &[2304, 4096, 5120]),
        (&[5, 7, 8, 12, 16], &[8192], &[1280, 2304]),
    ];
    for out_bf16 in [false, true] {
        let p = Pins::all(BF16_FORM).pin("gate", mx8).pin("up", mx8);
        let dev = preset_dev("sm_120", if out_bf16 { p.outputs(BF16_FORM) } else { p });
        for &(ms, ns, ks) in bn32_sg {
            for (&n, &k) in ns.iter().flat_map(|n| ks.iter().map(move |k| (n, k))) {
                let g = mk_sg(n, k, DType::Bf16, false, 0.0);
                for &m in ms {
                    let pl = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
                    let st = &pl.steps[0];
                    assert!(
                        pl.steps.len() == 1 && st.rule == rule && !has_def(meta(&pl).1, "MV_EVICT")
                    );
                }
            }
        }
    }
}

#[test]
fn hc_down_inject_parity() {
    use tessera_testkit::graphs::named_down_inject;
    assert_eq!(bb(HC_DI_SRC), 0);
    let d120 = dev_p("sm_120", 188, 1792e9, true, true, Compute::Bf16);
    let (mut rng, rule) = (Noise(0x4843_5638), "cuda_hc_down_inject_mxfp8_verify");
    for wf in ["mxfp8", "mxfp8p"] {
        let (mx8, pfx) = (named(wf).unwrap(), format!("cuda_hc_down_inject_{wf}_"));
        let align = (mx8.align() as u64).max(256);
        for (m, if1, bf16_io, hidden, rank, inject) in [
            (8u64, false, false, 128u64, 64u64, 4u64),
            (16, true, false, 512, 64, 4),
            (16, false, true, 512, 256, 4),
            (6, false, true, 320, 64, 4),
            (5, false, true, 128, 32, 4),
        ] {
            if wf == "mxfp8p" && !(4 * hidden).is_multiple_of(align) {
                continue;
            }
            let mk_g = |b| named_down_inject([hidden, rank, inject], if1, b, 16);
            let (g, ref_g) = (mk_g(bf16_io), mk_g(false));
            let act = if bf16_io { BF16_FORM } else { F32_FORM };
            let mut pins = Pins::all(act);
            pins.weights = BF16_FORM;
            let pins = pins.pin("down", mx8);
            let pl = lower(&g, 0, &[(Rows, m)], &d120.clone().pinned(pins.clone())).unwrap();
            let st = pl.steps.iter().find(|st| st.rule == rule).unwrap();
            assert!(st.kernel.source().entry().starts_with(&pfx));
            for chip in ["sm_120", "sm_121"] {
                let ppl = lower(&g, 0, &[(Rows, m)], &preset_dev(chip, pins.clone())).unwrap();
                let pst = ppl.steps.iter().find(|s| s.rule == rule).unwrap();
                assert!(!has_def(step_text(pst), "MV_EVICT"), "hc {chip} {wf}");
                if 4 * hidden == 1280 {
                    let nb = (rank as usize).div_ceil(16) + (inject as usize).div_ceil(16);
                    assert_eq!(pst.kernel.shape(), grid(nb, 128));
                }
            }
            let k = (4 * hidden) as usize;
            let ws = [
                rand_tensor(&mut rng, vec![rank as usize, k], 0.25, mx8),
                rand_tensor(&mut rng, vec![inject as usize, k], 0.25, BF16_FORM),
            ];
            let x_f32 = rand_tensor(&mut rng, vec![m as usize, k], 0.5, act);
            let tag = format!("hc {wf} m={m} if={if1} b={bf16_io}");
            check_cuda_2w_parity((&g, &ref_g, m, pins, rule, bf16_io, tag), &ws, &x_f32);
        }
    }
}

#[test]
fn verify_multi_parity() {
    let (rule, mut rng) = ("cuda_mxfp8_verify_multi", Noise(0x4D56_4D55));
    let mk = |ns: &[u64], k: u64, dt: DType| {
        let md = Model::new(vec![Dim::bounded(Rows, 64)]);
        let ty = TensorType::new(vec![Rows.into(), k.into()], dt);
        let [x] = md.entry(Forward, [Port { role: Logits, ty }]);
        let ys: Vec<_> = (0..ns.len())
            .map(|i| {
                let wt = TensorType::new(vec![ns[i].into(), k.into()], dt);
                let w = md.weight(&[PathSeg::Field(format!("w{i}"))], wt);
                x.matmul(&Linear::of(w))
            })
            .collect();
        let os: Vec<_> = ys.iter().map(|y| y.add(y).scale(0.5)).collect();
        let out: Vec<_> = os.iter().map(|o| (Logits, o)).collect();
        md.finish_many(&out)
    };
    for wf in ["mxfp8", "mxfp8p"] {
        let mx8 = named(wf).unwrap();
        for (ns, k, m, bf) in [
            (&[4096u64, 4096, 4096, 4096][..], 4096u64, 6u64, true),
            (&[2048u64, 1024, 1024][..], 2048, 5, true),
            (&[1024u64, 1024][..], 2560, 8, false),
        ] {
            let dt = [DType::F32, DType::Bf16][usize::from(bf)];
            let act = [F32_FORM, BF16_FORM][usize::from(bf)];
            let ps = (0..ns.len()).fold(Pins::all(act), |p, i| p.pin(&format!("w{i}"), mx8));
            let g = mk(ns, k, dt);
            let pl = lower(&g, 0, &[(Rows, m)], &preset_dev("sm_121", ps.clone())).unwrap();
            assert!(pl.steps.iter().any(|s| s.rule == rule));
            let (e, text) = meta(&pl);
            let tags = [format!("MV_FMA_M {m}"), format!("MV_MULTI {}", ns.len())];
            assert!(e == format!("cuda_{wf}_verify_m8_c{}", ns.len()));
            assert!(has(text, &[&tags[0], &tags[1]]));
            let p120 = lower(&g, 0, &[(Rows, m)], &preset_dev("sm_120", ps.clone())).unwrap();
            assert!(p120.steps.iter().all(|s| s.rule != rule));
            let ws: Vec<_> = ns
                .iter()
                .map(|&n| rand_tensor(&mut rng, vec![n as usize, k as usize], 0.25, mx8))
                .collect();
            let xf = rand_tensor(&mut rng, vec![m as usize, k as usize], 0.5, act);
            let rg = mk(ns, k, DType::F32);
            check_cuda_2w_parity((&g, &rg, m, ps, rule, bf, format!("m {wf} {m}")), &ws, &xf);
        }
    }
}
