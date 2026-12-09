//! Selection and live CUDA parity for `cuda_trellis_multi`.

use tessera_cuda_head as _;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType::F32, Dim, Graph, PathSeg::Field, TensorType as TT};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, Weight, named};
use tessera_lower::{Compute, Device, Pins, lower};
use tessera_mem::trellis::{INPUT_SIDE, packed};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role::Logits as L, Vector};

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
        x.mul_vector(su)
            .hadamard(128)
            .matmul(w)
            .hadamard(128)
            .mul_vector(sv)
    };
    if swi {
        let (wg, wu) = (wts("g", ns[0]), wts("u", ns[0]));
        let y = turn(&wg).act(Act::Silu).mul(&turn(&wu));
        return (m.finish([(L, &y)]), vec![ns[0], ns[0]]);
    }
    if ns.len() == 4 {
        let ws = [0, 1, 2, 3].map(|i| wts(&format!("p{i}"), ns[i]));
        let o = ws.map(|w| turn(&w)).map(|y| y.shift(0.25));
        return (
            m.finish([(L, &o[0]), (L, &o[1]), (L, &o[2]), (L, &o[3])]),
            ns.to_vec(),
        );
    }
    let ws = [0, 1, 2].map(|i| wts(&format!("p{i}"), ns[i]));
    let o = ws.map(|w| turn(&w)).map(|y| y.shift(0.25));
    (m.finish([(L, &o[0]), (L, &o[1]), (L, &o[2])]), ns.to_vec())
}

#[test]
fn trellis_multi_cuda() {
    let Some(s) = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Cuda))
        .filter(|_| picked() == Some(Cuda))
    else {
        return;
    };
    let (mut rng, mut seed) = (Noise(0x7e55_0042), 0x1357_9bdf_u64);
    let mut draw = |n: usize, sc: f32| (0..n).map(|_| rng.draw() * sc).collect::<Vec<_>>();
    let mut byte = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 56) as u8
    };
    let (n1, n3, n4): (&[u64], &[u64], &[u64]) = (&[256], &[256, 256, 512], &[256, 256, 512, 512]);
    let cases = [
        ("trellis_k4", 8usize, n4, false, 1, true, 1),
        ("trellis_k4", 8, n3, false, 12, false, 2),
        ("trellis_k4_pmcgx", 8, n1, true, 1, true, 4),
        ("trellis_k4_pmcgx", 8, n1, true, 4, false, 4),
        ("trellis_k4", 8, n1, true, 12, true, 1),
        ("trellis_k3_mul1", 6, n3, false, 1, true, 2),
        ("trellis_k3_mul1", 6, n3, false, 12, false, 2),
        ("trellis_k3_mul1", 6, n1, true, 4, true, 2),
        ("trellis_k3_pmcgx", 6, n1, true, 1, false, 1),
        ("trellis_k2_mul1", 4, n3, false, 4, true, 1),
        ("trellis_k2_mul1", 4, n1, true, 8, false, 2),
        ("trellis_k2p5_pmcgx", 5, n1, true, 4, true, 2),
        ("trellis_k1p5_pmcgx", 3, n3, false, 1, true, 2),
    ];
    for &(fname, k2, ns, swi, rows, bf16, ks) in &cases {
        let ((g, pns), form) = (graph(ns, 512, swi), named(fname).unwrap());
        let mut pins = Pins::default().pin("*.w", form);
        if bf16 {
            pins = pins.activations(BF16_FORM);
        }
        let comp = if k2.is_multiple_of(2) {
            Compute::Exact
        } else {
            Compute::Bf16
        };
        let mut dev = Device::guess(&s).pinned(pins).with_compute(comp);
        dev.knobs
            .parse(&format!("cuda_trellis_multi:splits={ks}"))
            .unwrap();
        let (base_dev, mut off) = (dev.clone().without("cuda_trellis_multi"), dev.clone());
        off.knobs.parse("cuda_trellis_multi:max_rows=0").unwrap();
        let has = |r, d| {
            lower(&g, 0, &[(Rows, r)], d)
                .unwrap()
                .steps
                .iter()
                .any(|x| x.rule == "cuda_trellis_multi")
        };
        assert!(!has(rows as u64, &off) && !has(17, &dev) && has(rows as u64, &dev));
        let mut r_new = open(lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap(), &s).unwrap();
        let mut r_ref = open(lower(&g, 0, &[(Rows, rows as u64)], &base_dev).unwrap(), &s).unwrap();
        for (pi, &nu) in pns.iter().enumerate() {
            let (n, bi) = (nu as usize, (pi * 3) as u32);
            for (sub, len) in [(0u32, 512usize), (1u32, n)] {
                let sg = draw(len, 1.0)
                    .into_iter()
                    .map(|v| if v < 0.0 { -1.0 } else { 1.0 })
                    .collect();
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
        let (got, want) = (
            r_new.run(&[x.view()]).unwrap(),
            r_ref.run(&[x.view()]).unwrap(),
        );
        for (a, b) in got.iter().zip(&want) {
            let (af, bf) = (a.floats().unwrap(), b.floats().unwrap());
            let (diff, cos) = (max_abs_diff(af, bf), cosine_f32(af, bf));
            assert!(
                diff < if bf16 { 5e-2 } else { 1e-3 } && cos > 0.9999,
                "{fname} {swi} r={rows}: {diff} {cos}"
            );
        }
    }
}
