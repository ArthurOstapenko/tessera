//! Lowering, bounds, knob scope, and CUDA parity tests for `cuda_mxfp8_verify`.

use tessera_cuda_dflash::mxfp8_verify::{MAX_K, MAX_M, MAX_N, MIN_M, SRC, check_bounds as cb};
use tessera_device::Backend;
use tessera_gpukit::backend::{Backend as Gpu, picked};
use tessera_graph::{DType, Dim, DimName::Rows, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, named};
use tessera_lower::{Compute, Device, Limits, Pins, Plan, Platform, Source, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role::Logits};

fn dev_p(arch: &str, u: usize, bw: f64, mx8: bool, b: bool, c: Compute) -> Device {
    let (mut l, io) = (Limits::assumed(), [F32_FORM, BF16_FORM][usize::from(b)]);
    (l.lanes, l.group_bytes, l.dynamic_group_bytes) = (32, 48 << 10, 99 << 10);
    let mut p = Platform::host(l);
    (p.backend, p.arch, p.name) = ("cuda".into(), arch.into(), arch.into());
    (p.units, p.bandwidth, p.integrated, p.memory) = (u, bw, arch == "sm_121a", 1 << 37);
    let r = p.row.as_mut().unwrap();
    (r.bf16_tile, r.mxfp8_tile) = (Some([16, 8, 16]), mx8.then_some([16, 8, 32]));
    let pins = Pins::default().pin("w", named("mxfp8").unwrap());
    let d = Device::default().on(p);
    d.pinned(pins.activations(io).outputs(io)).with_compute(c)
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

#[test]
fn verify_bounds() {
    let b = |m, n, k, s| cb(m, n, k, s).is_none();
    assert_eq!(tessera_registry::module::bare_bounds(SRC, Backend::Cuda), 0);
    assert!(b(MIN_M - 1, 64, 32, 1) && b(MAX_M + 1, 64, 32, 1) && b(7, 0, 32, 1));
    assert!(b(7, 64, 0, 1) && b(7, 64, 48, 1) && b(7, 64, 32, 0) && b(7, 64, 32, 2));
    assert!(b(7, MAX_N + 1, 32, 1) && b(7, 64, MAX_K + 1, 1) && b(5, 64, 1 << 30, 2048));
    assert!(!b(5, 3584, 7168, 1) && !b(7, 1536, 7168, 8) && !b(8, 7168, 576, 1));
}

#[test]
fn verify_wins() {
    let r = "cuda_mxfp8_verify";
    let es = ["m16", "m16_sk", "m8", "m8_sk"].map(|s| format!("{r}_{s}"));
    let meta = |p: &Plan| match p.steps[0].kernel.source() {
        Source::Fixed { entry, text, .. } => (entry, text[Backend::Cuda]),
        _ => panic!("fixed"),
    };
    let sh = [(3584, 7168, 0, 1), (7168, 576, 0, 0)];
    let sk = [(1535, 7168, 1, 1), (1536, 6144, 1, 1)];
    for (arch, u, bw) in [("sm_121a", 48, 273e9), ("sm_120a", 170, 1792e9)] {
        for b in [true, false] {
            let d = dev_p(arch, u, bw, true, b, Compute::Bf16);
            for (n, k, sk, k5) in [sh, sk].concat() {
                for m in [5, 7, 8, 12, 16] {
                    let pl = lo(n, k, m, b, 0, &d);
                    let (e, t) = meta(&pl);
                    let ok = pl.steps.len() == 1 && e == es[usize::from(m <= 8) * 2 + sk];
                    assert!(ok && t.contains("MV_PLAIN 1") && t.contains("MV_K512 1") == (k5 == 1));
                }
            }
        }
    }
    let ps = |d: &mut Device, s| d.knobs.parse(s).unwrap();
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
    let (e7, t7) = meta(&c(7, 0, &dk));
    assert!(e7 == es[3] && meta(&c(8, 0, &dk)).0 == es[2] && t7.contains("MV_SK_M8_BLK 2"));
}

#[test]
fn verify_parity() {
    tessera_gpukit::testing::require_gpu();
    let cu = runs().into_iter().find(|s| s.gpu() == Some(Gpu::Cuda));
    let Some(set) = cu.filter(|_| picked() == Some(Gpu::Cuda)) else {
        return;
    };
    let d0 = Device::guess(&set);
    let rt0 = open(lo(64, 64, 5, true, 0, &d0), &set).unwrap();
    if rt0.platform().mxfp8_tile().is_none() {
        return;
    }
    let (mx8, mut rng) = (named("mxfp8").unwrap(), Noise(0x5B08_F816));
    let p = Pins::default().pin("w", mx8).activations(BF16_FORM);
    let dev = d0.pinned(p.outputs(BF16_FORM)).with_compute(Compute::Bf16);
    for (m, n, k, e) in [(5, 3584, 7168, 0), (6, 7168, 576, 0), (16, 1535, 7168, 2)] {
        let mut t = |r: u64, c: u64, f: &dyn Load| {
            let v: Vec<f32> = (0..(r * c) as usize).map(|_| rng.draw() * 0.5).collect();
            let sh = vec![r as usize, c as usize];
            let rf = Tensor::f32(sh.clone(), f.roundtrip(&v));
            (rf, Tensor::from_bytes(sh, DType::Bf16, &BF16_FORM.pack(&v)))
        };
        let ((w, _), (xr, xg), (rr, rg)) = (t(n, k, mx8), t(m, k, BF16_FORM), t(m, n, BF16_FORM));
        let (ws, ri, gi, ni) = ([w], [xr, rr], [xg, rg], 1 + usize::from(e == 2));
        let res = run(&graph(None, n, k, false, e), &ws, 0, &ri[..ni]).unwrap();
        let pl = lo(n, k, m, true, e, &dev);
        assert_eq!(pl.steps[0].rule, "cuda_mxfp8_verify");
        let mut rt = open(pl, &set).unwrap();
        rt.load(0, ws[0].view()).unwrap();
        let vs: Vec<_> = gi[..ni].iter().map(Tensor::view).collect();
        let want = res[0].view().to_f32().unwrap();
        let got = rt.run(&vs).unwrap()[0].view().to_f32().unwrap();
        let d2: f32 = want.iter().zip(&got).map(|(x, y)| (x - y) * (x - y)).sum();
        let w2: f32 = want.iter().map(|x| x * x).sum();
        assert!(cosine_f32(&want, &got) >= 0.994 && (d2 / w2.max(1e-12)).sqrt() <= 0.10);
    }
}
