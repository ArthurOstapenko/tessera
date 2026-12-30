//! A8 prefill parity against a host int8 reference.

use tessera_cuda_rocm_trellis as _;
use tessera_cuda_trellis_a8::{mode, quantize, weight_code};
use tessera_device_linear as _;
use tessera_graph::{Dim, DimName::Rows};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_lower::form::{ActDtype, BF16_FORM, Weight, named};
use tessera_lower::{Compute, Pins};
use tessera_mem::trellis::{Codebook, INPUT_SIDE, MUL1_SCALE, form_for_half, parse_form_half};
use tessera_rule_cases::testing::trellis::{
    assert_entries, assert_parity, bf16_dev, entry_of, fill_f32, first_out, gb10, has_def,
    live_cuda, live_fp16_cuda, low, pack_form, pinned, push_weight,
};
use tessera_testkit::{Noise, cosine_f32, graphs::turned, max_abs_diff};

const K: usize = 512;

/// Natural-order Walsh-Hadamard transform of each 128 block.
fn rotate(v: &mut [f32]) {
    for blk in v.chunks_mut(128) {
        for h in (0..7).map(|b| 1 << b) {
            for i in (0..128).filter(|i| i & h == 0) {
                (blk[i], blk[i + h]) = (blk[i] + blk[i + h], blk[i] - blk[i + h]);
            }
        }
        blk.iter_mut().for_each(|x| *x /= 128f32.sqrt());
    }
}

/// Host int8 product of rotated rows, then output rotation.
fn reference(x: &[f32], [suh, w, svh]: [&[f32]; 3], k: usize, span: usize) -> Vec<f32> {
    let code = |v: &f32| weight_code((v / MUL1_SCALE).round() as i32) as f32 * 4.0 * MUL1_SCALE;
    let wq: Vec<f32> = w.iter().map(code).collect();
    let mut out = Vec::new();
    for row in x.chunks(k) {
        let mut xr: Vec<f32> = row.iter().zip(suh).map(|(a, s)| a * s).collect();
        rotate(&mut xr);
        for blk in xr.chunks_mut(span) {
            let (q, s) = quantize(blk);
            blk.iter_mut().zip(q).for_each(|(v, q)| *v = q as f32 * s);
        }
        let dot = |r: &[f32]| r.iter().zip(&xr).map(|(a, b)| a * b).sum();
        let mut y: Vec<f32> = wq.chunks(k).map(dot).collect();
        rotate(&mut y);
        out.extend(y.iter().zip(svh).map(|(v, s)| v * s));
    }
    out
}

fn check_cases(cases: &[(&str, Codebook, usize, usize, usize, usize)], max_rows: u64, seed: u64) {
    let Some((target, live)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(seed);
    for &(fname, book, k, block, m, tile) in cases {
        let mut g = turned(&[Dim::bounded(Rows, max_rows)]);
        for d in &mut g.dims {
            if d.name == tessera_graph::DimName::Hidden {
                *d = Dim::fixed(tessera_graph::DimName::Hidden, k as u64);
            }
        }
        let k2 = parse_form_half(fname).unwrap().0;
        let bytes = pack_form([1, k, 128], fname, None, INPUT_SIDE, &mut rng);
        let w = form_for_half(k2, book).unwrap().unpack_all(&bytes);
        let [suh, svh, x] = [vec![k], vec![128], vec![m, k]].map(|s| fill_f32(s, 1.0, &mut rng));
        let mut dev = pinned(&live, Compute::Bf16, fname);
        dev.pins.act_dtypes.dense = ActDtype::Int8;
        for kv in [format!("prefill_tile={tile}"), format!("a8_scale={block}")] {
            dev.knobs.parse(&format!("trellis_turned:{kv}")).unwrap();
        }
        let mut runner = tessera_run::open(low(&g, m as u64, &dev), &target).unwrap();
        runner.load_weight(0, &Weight::Floats(suh.clone())).unwrap();
        let wf = Weight::Packed(named(fname).unwrap(), bytes);
        runner.load_weight(1, &wf).unwrap();
        runner.load_weight(2, &Weight::Floats(svh.clone())).unwrap();
        let got = first_out(&mut *runner, std::slice::from_ref(&x));
        let f = |t: &Tensor| t.floats().unwrap().to_vec();
        let want = reference(&f(&x), [&f(&suh), &w, &f(&svh)], k, [k, 128][block]);
        let top = want.iter().fold(0f32, |a, v| a.max(v.abs()));
        let (off, cos) = (max_abs_diff(&got, &want) / top, cosine_f32(&got, &want));
        // One int8 code step on a tie is 6e-4.
        assert!(
            off < 1e-3 && cos > 0.99999,
            "{fname} k={k} b={block} m={m} t={tile}"
        );
    }
}

/// Single-pass (K<=2048), two-pass (K>2048) token scales, and 8-row block scales.
#[test]
fn a8_turned_parity() {
    let (p, u) = (Codebook::Pmul1xF16, Codebook::Mul1F16);
    check_cases(
        &[
            ("trellis_k3_pmul1x_f16", p, K, 0, 37, 128),
            ("trellis_k2p5_pmul1x_f16", p, K, 1, 130, 128),
            ("trellis_k4_pmul1x_f16", p, 128, 0, 128, 128),
            ("trellis_k4_pmul1x_f16", p, 256, 0, 128, 128),
            ("trellis_k4_pmul1x_f16", p, K, 0, 200, 128),
            ("trellis_k4_pmul1x_f16", p, K, 0, 200, 96),
            ("trellis_k4_pmul1x_f16", p, 1024, 0, 129, 128),
            ("trellis_k4_pmul1x_f16", p, 2048, 0, 73, 128),
            ("trellis_k4_pmul1x_f16", p, 2048, 1, 73, 96),
            ("trellis_k4_pmul1x_f16", p, 3072, 0, 65, 128),
            ("trellis_k2_mul1_f16", u, K, 0, 37, 128),
            ("trellis_k3_mul1_f16", u, K, 1, 130, 128),
            ("trellis_k4_mul1_f16", u, K, 0, 200, 128),
            ("trellis_k4_mul1_f16", u, 2048, 1, 73, 96),
            ("trellis_k5_mul1_f16", u, K, 0, 65, 128),
            ("trellis_k6_mul1_f16", u, K, 1, 65, 96),
        ],
        256,
        0xA8A8,
    );
}

/// Wide mul1-f16 A8 tiles, full and tail rows.
#[test]
fn a8_wide_parity() {
    let u = Codebook::Mul1F16;
    check_cases(
        &[
            ("trellis_k5_mul1_f16", u, 2048, 1, 512, 128),
            ("trellis_k5_mul1_f16", u, 2048, 1, 517, 128),
            ("trellis_k6_mul1_f16", u, 2048, 1, 512, 128),
            ("trellis_k6_mul1_f16", u, 2048, 1, 211, 96),
            ("trellis_k5_mul1_f16", u, 2048, 1, 192, 96),
            ("trellis_k5_mul1_f16", u, 2048, 1, 211, 96),
            ("trellis_k6_mul1_f16", u, K, 1, 64, 64),
            ("trellis_k6_mul1_f16", u, K, 1, 65, 64),
            ("trellis_k5_mul1_f16", u, K, 1, 37, 32),
            ("trellis_k5_mul1_f16", u, 128, 1, 128, 128),
            ("trellis_k5_mul1_f16", u, 256, 1, 128, 128),
        ],
        1024,
        0xA851_7412,
    );
}

#[test]
fn mode_rejects_mul1() {
    for k2 in [4, 6, 8, 10, 12] {
        assert_eq!(mode([1, 1], "sm_120a", [k2, 5], [true, true], 4096), 0);
    }
    assert_eq!(mode([1, 1], "sm_120a", [8, 3], [true, true], 4096), 2);
}

/// Two-layer ReLU^2 chain with optional softcap and BF16 input.
fn relu2_chain(k: u64, h: u64, clamp: Option<f32>, bf16: bool) -> tessera_graph::Graph {
    use tessera_graph::{Act, DType::F32, Op, Row, Stage, TensorType};
    use tessera_testkit::graphs::{linear, push_node, push_relu2, with_bf16_x};
    let mut g = linear(&[Dim::bounded(Rows, 4096)], k, h);
    let mut u = g.entries[0].outputs[0].node;
    let (o, x) = (u.0 as usize, g.nodes[u.0 as usize].args[0]);
    let (xt, ht) = (g.nodes[x.0 as usize].ty.clone(), g.nodes[o].ty.clone());
    let (kd, hd) = (xt.shape.0[1].clone(), ht.shape.0[1].clone());
    let w2 = push_weight(&mut g, "w2", TensorType::new(vec![kd, hd], F32));
    if let Some(c) = clamp {
        let ss = [Stage::Scale(c.recip()), Stage::Act(Act::Tanh)];
        for s in [ss[0].clone(), ss[1].clone(), Stage::Scale(c)] {
            u = push_node(&mut g, Op::Row(Row(vec![s])), vec![u], ht.clone());
        }
    }
    let sq = push_relu2(&mut g, u, ht);
    g.entries[0].outputs[0].node = push_node(&mut g, Op::Matmul, vec![sq, w2], xt);
    if bf16 { with_bf16_x(g) } else { g }
}

/// Lowers and runs GPU parity for fused A8 ReLU^2 chains.
#[test]
fn a8_relu2_chain() {
    let k6 = named("trellis_k6_mul1_f16_rot").unwrap();
    let (cd, gc) = (
        format!("#define DTR_CLAMP_BITS {}\n", 16.0f32.to_bits()),
        relu2_chain(5632, 3584, Some(16.0), true),
    );
    let bfp = |f, bf| {
        let mut p = Pins::all(f);
        if bf {
            (p.activations, p.outputs) = (BF16_FORM, BF16_FORM);
        }
        p
    };
    let mk = |pl, p, sp: &str| {
        let mut d = bf16_dev(pl, p, &[]);
        d.pins.act_dtypes.dense = ActDtype::Int8;
        for kv in sp.split(',').filter(|s| !s.is_empty()) {
            d.knobs.parse(&format!("trellis_turned:{kv}")).unwrap();
        }
        d
    };
    let (pins, s121) = (bfp(k6, true), gb10());
    for (m, sp, e, np, a8) in [
        (4096, "", "dtr_pre_m1f_i8_k12_16", 2, 1),
        (4096, "a8_scale=1", "dtr_pre_m1f_i8_k12_16r", 1, 2),
        (64, "", "dtr_reduce_epi", 2, 0),
        (64, "a8_scale=1", "dtr_reduce_epi", 1, 2),
    ] {
        let p = low(&gc, m, &mk(&s121, pins.clone(), sp));
        assert_entries(sp, &p, &[e]);
        assert!(has_def(&p, e, &cd));
        assert!(m == 64 || has_def(&p, e, "#define Y_BF16 1\n") == (np == 2));
        assert!(a8 == 0 || has_def(&p, e, &format!("#define DTR_A8 {a8}\n")));
        let ns: Vec<_> = p.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(ns.iter().filter(|&&n| n == "trellis_prep_a8").count() == np);
        assert!(!ns.iter().any(|n| n.starts_with("map")));
        if m == 64 && np == 1 {
            let red = p.steps.iter().find(|s| entry_of(s) == e).unwrap();
            assert_eq!(red.kernel.needs().group_bytes, 1056);
        }
    }
    let off = low(&gc, 4096, &mk(&s121, pins, "a8_scale=1,a8_chain=0"));
    assert!(!has_def(&off, "dtr_pre_m1f_i8_k12_16", &cd));
    let (mut rng, live) = (Noise(0xA8C4_A102), live_fp16_cuda());
    let cases = [
        (37, "a8_scale=0"),
        (37, "a8_scale=1"),
        (65, "a8_scale=1,splits=1"),
        (65, "a8_scale=1,splits=1,prefill_tile=32"),
        (130, "a8_scale=0,splits=1"),
        (130, "a8_scale=1,splits=1"),
        (211, "a8_scale=1,splits=1,prefill_tile=96"),
    ];
    for (f, cl) in [
        ("trellis_k6_mul1_f16_rot", Some(16.0)),
        ("trellis_k6_mul1_f16_rot", None),
        ("trellis_k3_pmul1x_f16_rot", Some(16.0)),
    ] {
        let form = named(f).unwrap();
        let [b0, b1] = [(512, 256, 1), (256, 512, INPUT_SIDE)].map(|(i, o, s)| {
            let mut b = pack_form([1, i, o], f.trim_end_matches("_rot"), None, s, &mut rng);
            b.extend(tessera_mem::trellis::turn_scales(i, o));
            b
        });
        let sp = [&b0, &b1].map(|b| form.split(b).unwrap());
        let g5 = relu2_chain(512, 256, cl, true);
        let chk = low(&g5, 65, &mk(&s121, bfp(form, true), "a8_scale=1"));
        assert_eq!(chk.weights.len(), 6);
        for l in &chk.weights {
            assert_eq!(
                sp[l.weight as usize][l.part.unwrap() as usize].len(),
                l.bytes()
            );
        }
        let Some((settings, plat)) = &live else {
            continue;
        };
        let [pw0, pw1] = [b0, b1].map(|b| Weight::Packed(form, b));
        for bf16 in [false, true] {
            let (g, p) = (relu2_chain(512, 256, cl, bf16), bfp(form, bf16));
            for (m, sp) in cases {
                let (_, xg) = tessera_testkit::x_pair(m, 512, bf16, &mut rng);
                let run = |ch| {
                    let d = mk(plat, p.clone(), &format!("{sp},a8_chain={ch}"));
                    let mut r = tessera_run::open(low(&g, m as u64, &d), settings).unwrap();
                    r.load_weight(0, &pw0).unwrap();
                    r.load_weight(1, &pw1).unwrap();
                    first_out(&mut *r, std::slice::from_ref(&xg))
                };
                assert_parity(f, &run(1), &run(0), 0.9995);
            }
        }
    }
}
