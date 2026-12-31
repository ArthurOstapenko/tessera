//! Lowering and parity tests for hybrid dense k4 `k4_sg=7`.

use std::slice::from_ref;
use tessera_codegen::trellis::{INPUT_SIDE, packed};
use tessera_graph::DimName::{Ffn, Hidden, Rows};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::{Backend::Metal, Device, Pins, Plan, Shape, Step, Weight, form::named};
use tessera_metal_trellis as _;
use tessera_rule_cases::testing::{self as t, trellis::*};
use tessera_run_device::testing::host;
use tessera_testkit::Noise;
use tessera_trace as tr;

fn swiglu(h: u64, f: u64, rot: bool) -> tr::Graph {
    #[rustfmt::skip]
    let m = tr::Model::new(vec![tr::Dim::bounded(Rows, 128), tr::Dim::fixed(Hidden, h), tr::Dim::fixed(Ffn, f)]);
    let w: tr::Gated<tr::Rotated> = tr::declare(&m);
    let ty = tr::TensorType::new([Rows, Hidden], tr::DType::F32);
    let [x] = m.entry(tr::EntryKind::Forward, [t::logits(ty)]);
    #[rustfmt::skip]
    let p = |i: &tr::Tensor, r: &tr::Rotated| if rot { i.mul_vector(&r.suh).hadamard(128).matmul(&r.w).hadamard(128).mul_vector(&r.svh) } else { i.matmul(&r.w) };
    let gu = p(&x, &w.gate).act(tr::Act::Silu).mul(&p(&x, &w.up));
    m.finish([(tr::Role::Logits, &p(&gu, &w.down))])
}

#[test]
fn k4_sg7() {
    let (r, f4) = ("trellis_metal", named("trellis_k4_pmul1x_f16").unwrap());
    let pins = Pins::default().pin("*.w", f4);
    let mut g = t::mock_platform("metal", "applegpu_g17d", "Apple M5 Ultra");
    (g.units, g.bandwidth, g.limits.tensor_ops) = (80, 1228e9, true);
    let dev = Device::guess(&host()).on(g).favoring(r);
    let d7 = t::tuned(&dev.pinned(pins.clone()), &["trellis_metal:k4_sg=7"]);
    let (gr, e) = (swiglu(5120, 2304, true), |p: &Plan| entries(p, |x| x == r));
    // Hybrid k4_sg=7 keeps M=1 scalar, sg32c M=2..8, sg64 M=9..64.
    assert_eq!(e(&low(&gr, 1, &d7))[0], "tm_pmul1xf16_k4_gu_d1_sk");
    for m in [2, 3, 6, 8, 24, 32, 40, 48, 56] {
        #[rustfmt::skip]
        let (bm, sg, sz) = match m { 2..=8 => (8, "sg32c", (5, 4)), 56 => (64, "sg64", (8, 6)), _ => (m, "sg64", (8, 6)) };
        let p = low(&gr, m, &d7);
        let gu = format!("tm_densetx{bm}_gu_{sg}_pmul1xf16_k4");
        let dn = format!("tm_densetx{bm}_{sg}_pmul1xf16_k4");
        let want = ["tm_turn_in_pf2", &gu, "tm_reduce_gated", &dn, "tm_reduce"];
        assert_eq!(e(&p), want, "m={m}");
        let ps: Vec<&Step> = p.steps.iter().filter(|s| s.rule == r).collect();
        assert_eq!((ps[1].kernel.sizes()[3], ps[4].kernel.sizes()[2]), sz);
        for &i in &[1, 3][..1 + usize::from(bm > 8)] {
            let k = &ps[i].kernel;
            assert_eq!(k.needs().group_bytes, 10_240);
            assert!(matches!(
                k.launches(ps[i])[0].shape,
                Shape::Grid { threads: 128, .. }
            ));
        }
    }
    assert!(e(&low(&gr, 72, &d7)).contains(&"tm_densetx48_sg_pmul1xf16_k4"));
    if let Some(s) = t::gpu_runs(Metal)
        && Device::guess(&s).platform.limits.tensor_ops
    {
        #[rustfmt::skip]
        let pdev = t::tuned(&Device::guess(&s).favoring(r).pinned(pins), &["trellis_metal:tx_min_rows=1", "trellis_metal:swiglu_sc_rows=0", "trellis_metal:tx_split_goal=640", "trellis_metal:tx_split_min_blocks=1", "trellis_metal:k4_sg=7"]);
        let (mut rng, mut rw, mut gw) = (Noise(0x7a1c_4001), vec![], vec![]);
        for (i, o) in [(512, 256), (512, 256), (256, 512)] {
            let raw = packed(i, o, INPUT_SIDE, &t::codes(o * i / 2, &mut rng));
            let (su, sv) = (rng.tensor(vec![i]), rng.tensor(vec![o]));
            let wf = Tensor::f32(vec![o, i], f4.unpack_all(&raw));
            rw.extend([wf, su.clone(), sv.clone()]);
            let wp = Weight::Packed(f4, raw);
            gw.extend([wp, Weight::Floats(su), Weight::Floats(sv)]);
        }
        for rot in [true, false] {
            let g = swiglu(512, 256, rot);
            for rows in [1usize, 2, 3, 5, 8, 16, 20, 24, 32, 40, 48, 64] {
                let x = rng.tensor(vec![rows, 512]);
                let want = run(&g, &rw, 0, from_ref(&x)).unwrap().remove(0);
                let got = t::run_on(low(&g, rows as u64, &pdev), &s, &gw, &[x]);
                let tag = format!("k4_sg7 rot={rot} m={rows}");
                t::assert_cos(got.floats().unwrap(), want.floats().unwrap(), 0.999, &tag);
            }
        }
    }
}
