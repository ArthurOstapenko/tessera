//! Selection and live CUDA parity for `cuda_trellis_multi`.

use tessera_cuda_head as _;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::{Act, DType::F32, Dim, DimName::Rows, Graph, PathSeg::Field, TensorType as TT};
use tessera_interp::Tensor;
use tessera_lower::Compute::{Bf16, Exact};
use tessera_lower::form::{BF16_FORM, Weight, named};
use tessera_lower::{Device, Pins, Platform, Source, lower};
use tessera_mem::trellis::{INPUT_SIDE, packed};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role::Logits as L, Vector};

const RULE: &str = "cuda_trellis_multi";

fn graph(ns: &[u64], k: u64, swi: bool) -> (Graph, Vec<u64>) {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let ty = TT::new(vec![Rows.into(), k.into()], F32);
    let [x] = m.entry(Forward, [Port { role: L, ty }]);
    let wts = |t: &str, n: u64| {
        let f = |s: &str| [Field(t.into()), Field(s.into())];
        (
            Vector::of(m.weight(&f("su"), TT::new(vec![k.into()], F32))),
            Vector::of(m.weight(&f("sv"), TT::new(vec![n.into()], F32))),
            Linear::of(m.weight(&f("w"), TT::new(vec![n.into(), k.into()], F32))),
        )
    };
    let turn = |(su, sv, w): &(Vector, Vector, Linear)| {
        let h = x.mul_vector(su).hadamard(128).matmul(w).hadamard(128);
        h.mul_vector(sv)
    };
    if swi {
        let (wg, wu) = (wts("g", ns[0]), wts("u", ns[0]));
        let y = turn(&wg).act(Act::Silu).mul(&turn(&wu));
        return (m.finish([(L, &y)]), vec![ns[0], ns[0]]);
    }
    if ns.len() == 4 {
        let ws = [0, 1, 2, 3].map(|i| wts(&format!("p{i}"), ns[i]));
        let o = ws.map(|w| turn(&w)).map(|y| y.shift(0.25));
        let g = m.finish([(L, &o[0]), (L, &o[1]), (L, &o[2]), (L, &o[3])]);
        return (g, ns.to_vec());
    }
    let ws = [0, 1, 2].map(|i| wts(&format!("p{i}"), ns[i]));
    let o = ws.map(|w| turn(&w)).map(|y| y.shift(0.25));
    (m.finish([(L, &o[0]), (L, &o[1]), (L, &o[2])]), ns.to_vec())
}

#[test]
fn trellis_multi_evict_knobs() {
    let p = Pins::default().pin("*.w", named("trellis_k4").unwrap());
    let dev = Device::default().on(Platform::preset("cuda", "sm_121").unwrap());
    let base = dev.with_compute(Exact).pinned(p.activations(BF16_FORM));
    let (mut sc, spec) = (base.clone(), "cuda_trellis_multi:evict=0,rows=4..8");
    assert!(sc.knobs.set("cuda_trellis_multi:evict", 2).is_err());
    sc.knobs.parse(spec).unwrap();
    let probe = |g: &Graph, r: u64, d: &Device, w: &str| {
        let p = lower(g, 0, &[(Rows, r)], d).unwrap();
        let s = p.steps.iter().find(|s| s.rule == RULE).unwrap();
        let Source::Fixed { entry, text } = s.kernel.source() else {
            panic!()
        };
        assert_eq!(entry, w);
        let hdr = text[Cuda].split("#line 1 ").next().unwrap();
        (hdr, s.kernel.load_key())
    };
    let (g1, _) = graph(&[256], 512, true);
    let (g3, _) = graph(&[256, 256, 512], 512, false);
    for (g, w) in [(g1, "tm_swiglu"), (g3, "tm_multi")] {
        for (ks, dir) in [(2u64, 0u8), (4, 1)] {
            let mut d = base.clone();
            d.knobs.set("cuda_trellis_multi:splits", ks).unwrap();
            let (pu, ku) = probe(&g, 1, &d, w);
            d.knobs.set("cuda_trellis_multi:evict", 0).unwrap();
            let (p0, k0) = probe(&g, 1, &d, w);
            d.knobs.set("cuda_trellis_multi:evict", 1).unwrap();
            let (p1, k1) = probe(&g, 1, &d, w);
            assert!(pu.contains(&format!("#define TM_DIRECT {dir}")) && !pu.contains("TM_EVICT"));
            assert!(p0.contains("#define TM_EVICT 0") && p1.contains("#define TM_EVICT 1"));
            assert!(k0 != ku && k1 != ku && k1 != k0);
        }
        assert!(!probe(&g, 1, &sc, w).0.contains("TM_EVICT"));
        assert!(probe(&g, 4, &sc, w).0.contains("#define TM_EVICT 0"));
    }
}

#[test]
fn trellis_multi_cuda() {
    let s = runs().into_iter().find(|s| s.gpu() == Some(Cuda));
    let Some(s) = s.filter(|_| picked() == Some(Cuda)) else {
        return;
    };
    let (mut rng, mut seed) = (Noise(0x7e55_0042), 0x1357_9bdf_u64);
    let mut draw = |n: usize, sc: f32| (0..n).map(|_| rng.draw() * sc).collect::<Vec<_>>();
    let mut byte = || {
        seed = seed.wrapping_mul(6364136223846793005);
        seed = seed.wrapping_add(1442695040888963407);
        (seed >> 56) as u8
    };
    let (n1, n3, n4): (&[u64], &[u64], &[u64]) = (&[256], &[256, 256, 512], &[256, 256, 512, 512]);
    let cases = [
        ("trellis_k4", 8usize, n4, false, 1, true, 1, None),
        ("trellis_k4", 8, n3, false, 12, false, 2, None),
        ("trellis_k4_pmcgx", 8, n1, true, 1, true, 4, None),
        ("trellis_k4_pmcgx", 8, n1, true, 4, false, 4, None),
        ("trellis_k4", 8, n1, true, 12, true, 1, None),
        ("trellis_k3_mul1", 6, n3, false, 1, true, 2, None),
        ("trellis_k3_mul1", 6, n3, false, 12, false, 2, None),
        ("trellis_k3_mul1", 6, n1, true, 4, true, 2, None),
        ("trellis_k3_pmcgx", 6, n1, true, 1, false, 1, None),
        ("trellis_k2_mul1", 4, n3, false, 4, true, 1, None),
        ("trellis_k2_mul1", 4, n1, true, 8, false, 2, None),
        ("trellis_k2p5_pmcgx", 5, n1, true, 4, true, 2, None),
        ("trellis_k1p5_pmcgx", 3, n3, false, 1, true, 2, None),
        ("trellis_k4", 8, n3, false, 4, true, 4, Some(0u64)),
        ("trellis_k4_pmcgx", 8, n1, true, 4, false, 4, Some(0)),
        ("trellis_k3_mul1", 6, n3, false, 1, true, 2, Some(0)),
        ("trellis_k3_mul1", 6, n1, true, 4, true, 2, Some(0)),
    ];
    for &(fname, k2, ns, swi, rows, bf16, ks, evict) in &cases {
        let ((g, pns), form) = (graph(ns, 512, swi), named(fname).unwrap());
        let p = Pins::default().pin("*.w", form);
        let pins = if bf16 { p.activations(BF16_FORM) } else { p };
        let comp = if k2.is_multiple_of(2) { Exact } else { Bf16 };
        let mut dev = Device::guess(&s).pinned(pins).with_compute(comp);
        let ev = evict.map_or(String::new(), |v| format!(",evict={v}"));
        dev.knobs.parse(&format!("{RULE}:splits={ks}{ev}")).unwrap();
        let (base_dev, mut off) = (dev.clone().without(RULE), dev.clone());
        off.knobs.parse("cuda_trellis_multi:max_rows=0").unwrap();
        let low = |r, d| lower(&g, 0, &[(Rows, r)], d).unwrap();
        let has = |r, d| low(r, d).steps.iter().any(|x| x.rule == RULE);
        assert!(!has(rows as u64, &off) && !has(17, &dev) && has(rows as u64, &dev));
        let mut r_new = open(low(rows as u64, &dev), &s).unwrap();
        let mut r_ref = open(low(rows as u64, &base_dev), &s).unwrap();
        for (pi, &nu) in pns.iter().enumerate() {
            let (n, bi) = (nu as usize, (pi * 3) as u32);
            for (sub, len) in [(0u32, 512usize), (1u32, n)] {
                let sign = |v: f32| if v < 0.0 { -1.0 } else { 1.0 };
                let sg = draw(len, 1.0).into_iter().map(sign).collect();
                let wt = Weight::Floats(Tensor::f32(vec![len], sg));
                r_new.load_weight(bi + sub, &wt).unwrap();
                r_ref.load_weight(bi + sub, &wt).unwrap();
            }
            let mut codes = vec![0u8; n * 32 * k2];
            codes.fill_with(&mut byte);
            let wt = Weight::Packed(form, packed(512, n, INPUT_SIDE, &codes));
            r_new.load_weight(bi + 2, &wt).unwrap();
            r_ref.load_weight(bi + 2, &wt).unwrap();
        }
        let x = Tensor::f32(vec![rows, 512], draw(rows * 512, 0.5));
        let got = r_new.run(&[x.view()]).unwrap();
        let want = r_ref.run(&[x.view()]).unwrap();
        for (a, b) in got.iter().zip(&want) {
            let (af, bf) = (a.floats().unwrap(), b.floats().unwrap());
            let (diff, cos) = (max_abs_diff(af, bf), cosine_f32(af, bf));
            let ok = diff < if bf16 { 5e-2 } else { 1e-3 } && cos > 0.9999;
            assert!(ok, "{fname} {swi} r={rows}: {diff} {cos}");
        }
    }
}
