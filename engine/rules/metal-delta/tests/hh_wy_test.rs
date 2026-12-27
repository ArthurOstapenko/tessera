//! Verifies Metal 4 chunkwise WY prefill for DeltaNet and DeltaProduct.

mod common;

use common::{hh_graph, hh_inputs, kda_graph, make_pair};
use tessera_attention as _;
use tessera_graph::DType;
use tessera_graph::DimName::{Rows, Seqs};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{COMMIT, Compute, Device, PEEK, Pins, Source, lower};
use tessera_metal_delta as _;
use tessera_rule_cases::testing::metal::{advance, apple, metal};
use tessera_rule_cases::testing::{has_step as has, m4_pro, retyped, to_f32, tuned};
use tessera_run_device::testing::host;
use tessera_testkit::graphs::ragged_delta;
use tessera_testkit::{Noise, delta_inputs};

fn err_metrics(got: &[f32], want: &[f32]) -> (f32, f32, f32) {
    let (mut max_abs, mut err2, mut ref2, mut dot, mut got2) =
        (0.0f32, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = (g - w).abs();
        if d > max_abs {
            max_abs = d;
        }
        let (gd, wd) = (f64::from(g), f64::from(w));
        err2 += (gd - wd) * (gd - wd);
        ref2 += wd * wd;
        got2 += gd * gd;
        dot += gd * wd;
    }
    let rel_l2 = (err2.sqrt() / ref2.sqrt().max(1e-12)) as f32;
    let cos = (dot / (got2.sqrt() * ref2.sqrt()).max(1e-12)) as f32;
    (max_abs, rel_l2, cos)
}

fn state_probe_inputs([h, kh, dk, dv, hh]: [usize; 5], bf: bool) -> ([Tensor; 7], [Tensor; 7]) {
    let n = 2 * dk;
    let mut q_vals = vec![0.0f32; n * kh * dk];
    for s in 0..2 {
        for d in 0..dk {
            for k in 0..kh {
                q_vals[((s * dk + d) * kh + k) * dk + d] = dk as f32;
            }
        }
    }
    let pack = |sh: Vec<usize>, xs: Vec<f32>| {
        let pk = bf.then(|| BF16_FORM.pack(&xs));
        let rt = Tensor::f32(
            sh.clone(),
            pk.as_ref().map_or(xs, |p| BF16_FORM.unpack_all(p)),
        );
        let dt = pk.map_or_else(|| rt.clone(), |p| Tensor::from_bytes(sh, DType::Bf16, &p));
        (dt, rt)
    };
    let (q, qr) = pack(vec![n, kh, dk], q_vals);
    let (k, kr) = pack(vec![n, kh, hh, dk], vec![0.0; n * kh * hh * dk]);
    let (v, vr) = pack(vec![n, h, hh, dv], vec![0.0; n * h * hh * dv]);
    let (g, gr) = pack(vec![n, h], vec![0.0; n * h]);
    let (b, br) = pack(vec![n, h, hh], vec![0.0; n * h * hh]);
    let sl: Vec<u32> = (0..dk).map(|_| 0).chain((0..dk).map(|_| 1)).collect();
    let po: Vec<u32> = (0..n as u32).map(|i| 10_000 + i).collect();
    let [ts, tp] = [sl, po].map(|x| Tensor::u32(vec![n], x));
    (
        [q, k, v, g, b, ts.clone(), tp.clone()],
        [qr, kr, vr, gr, br, ts, tp],
    )
}

#[test]
fn delta_hh_wy_metal() {
    let mut plat = apple("applegpu_g17d", "M5", 80, 1228e9);
    plat.limits.msl_bfloat = true;
    plat.limits.tensor_ops = true;
    let dev = Device::guess(&host()).on(plat);
    let bf_pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let g_f = hh_graph(2, [40, 40, 128, 64], 2);
    let g_b = retyped(g_f.clone(), DType::Bf16, DType::Bf16);
    let g_many = hh_graph(256, [40, 40, 128, 64], 2);
    for (g, sq, bf, r, k, wn, we) in [
        (
            &g_f,
            2u64,
            false,
            1u64,
            "",
            "delta_hh_metal_rows",
            "mdh_one_128",
        ),
        (
            &g_f,
            2,
            false,
            512,
            "",
            "delta_hh_metal_rows",
            "mdh_rec_v1_128",
        ),
        (
            &g_f,
            2,
            false,
            1024,
            "",
            "delta_hh_metal_wy_rec",
            "mdh_wy_rec_f32",
        ),
        (
            &g_f,
            2,
            false,
            4096,
            "delta_hh_metal:wy=0",
            "delta_hh_metal_rows",
            "mdh_rec_v1_128",
        ),
        (
            &g_b,
            2,
            true,
            4096,
            "",
            "delta_hh_metal_wy_rec",
            "mdh_wy_rec_bf16",
        ),
        (
            &g_b,
            2,
            true,
            4096,
            "delta_hh_metal:wy=0",
            "delta_hh_metal_rows",
            "mdh_rec_v1_128",
        ),
        (
            &g_many,
            256,
            false,
            256,
            "",
            "delta_hh_metal_rows",
            "mdh_rec_v1_128",
        ),
    ] {
        let mut d = if bf {
            dev.clone().pinned(bf_pins.clone())
        } else {
            dev.clone()
        };
        if !k.is_empty() {
            d = tuned(&d, &[k]);
        }
        let p = lower(g, 0, &[(Seqs, sq), (Rows, r)], &d).unwrap();
        let names: Vec<_> = p.steps.iter().map(|s| s.kernel.name()).collect();
        let last = p.steps.last().unwrap();
        assert!(
            has(&p, wn)
                && matches!(last.kernel.source(), Source::Fixed { entry, .. } if entry == we),
            "sq={sq} r={r} bf={bf} k={k} want={wn}/{we} steps={names:?}"
        );
    }
    // Matrix across chips, shapes, rows, dtypes: never pick delta_rows.
    let mut m5_10 = apple("applegpu_g17g", "M5", 10, 153e9);
    m5_10.limits.msl_bfloat = true;
    m5_10.limits.tensor_ops = true;
    let mut m5_80_tx = apple("applegpu_g17d", "M5", 80, 1228e9);
    m5_80_tx.limits.msl_bfloat = true;
    m5_80_tx.limits.tensor_ops = true;
    let mut m5_80_notx = apple("applegpu_g17d", "M5", 80, 1228e9);
    m5_80_notx.limits.msl_bfloat = true;
    m5_80_notx.limits.tensor_ops = false;
    let chips = [
        ("m1", apple("applegpu_g13g", "M1", 8, 68e9), false),
        ("m3_ultra", apple("applegpu_g15d", "M3", 80, 800e9), false),
        ("m4_pro", m4_pro(true), false),
        ("m5_10c_tx", m5_10, true),
        ("m5_80c_tx", m5_80_tx, true),
        ("m5_80c_notx", m5_80_notx, false),
    ];
    let shapes = [[40u64, 40, 128, 64], [8, 4, 128, 128], [4, 4, 128, 16]];
    for (cname, p_chip, has_m4_tx) in chips {
        let cdev = Device::guess(&host()).on(p_chip);
        for dims in shapes {
            let gf = hh_graph(1, dims, 2);
            let gb = retyped(gf.clone(), DType::Bf16, DType::Bf16);
            for (g, bf) in [(&gf, false), (&gb, true)] {
                let d = if bf {
                    cdev.clone().pinned(bf_pins.clone())
                } else {
                    cdev.clone()
                };
                for r in [256u64, 512, 1024, 2048, 4096] {
                    let p = lower(g, 0, &[(Seqs, 1), (Rows, r)], &d).unwrap();
                    let names: Vec<_> = p.steps.iter().map(|s| s.kernel.name()).collect();
                    assert!(
                        !has(&p, "delta_rows"),
                        "portable delta_rows stolen: chip={cname} dims={dims:?} bf={bf} r={r} steps={names:?}"
                    );
                    let work = (r as usize) * (dims[0] as usize) * (dims[3] as usize) * 128 * 2 * 4;
                    let want_wy = has_m4_tx && r >= 512 && work >= 250_000_000;
                    assert_eq!(
                        has(&p, "delta_hh_metal_wy_rec"),
                        want_wy,
                        "wy mismatch: chip={cname} dims={dims:?} bf={bf} r={r} steps={names:?}"
                    );
                    assert_eq!(
                        has(&p, "delta_hh_metal_rows"),
                        !want_wy,
                        "native mismatch: chip={cname} dims={dims:?} bf={bf} r={r} steps={names:?}"
                    );
                }
            }
        }
    }

    let Some(settings) = metal() else { return };
    let base = Device::guess(&settings);
    if !base.platform.limits.tensor_ops {
        return;
    }
    let mut draws = Noise(919);
    let rag_s: Vec<u32> = (0..254)
        .map(|i| i & 1)
        .chain([0, 0, 1, 1])
        .chain((0..254).map(|i| i & 1))
        .collect();
    let rag_p: Vec<u32> = (0..254)
        .map(|i| i >> 1)
        .chain([126, 126, 0, 1])
        .chain((0..254).map(|i| {
            if i & 1 == 0 {
                127 + (i >> 1)
            } else {
                2 + (i >> 1)
            }
        }))
        .collect();
    let c2_s: Vec<u32> = [0u32; 256].into_iter().chain([1u32; 256]).collect();
    let c2_p: Vec<u32> = (260..516u32).chain(260..516u32).collect();
    let batches: Vec<(&str, Vec<u32>, Vec<u32>)> = vec![
        ("rag_512", rag_s, rag_p),
        ("contig_2slot_posgt0_512", c2_s, c2_p),
        ("long_4096", vec![0u32; 4096], (0..4096u32).collect()),
    ];
    for ([h, kh, dk, dv], hh, bf, rel_tol, cos_min) in [
        ([8u64, 8, 128, 64], 2u32, false, 2e-5f32, 0.999999f32),
        ([8, 8, 128, 64], 2, true, 2.5e-2, 0.9995),
        ([8, 4, 128, 128], 2, true, 2.5e-2, 0.9995),
        ([8, 8, 128, 64], 3, false, 2e-5, 0.999999),
        ([8, 4, 128, 64], 3, true, 2.5e-2, 0.9995),
    ] {
        let gr = hh_graph(2, [h, kh, dk, dv], hh);
        let g = if bf {
            retyped(gr.clone(), DType::Bf16, DType::Bf16)
        } else {
            gr.clone()
        };
        let mut d = if bf {
            base.clone().pinned(bf_pins.clone())
        } else {
            base.clone()
        };
        if hh > 2 {
            d = tuned(&d, &["delta_hh_metal:wy_max_hh=3"]);
        }
        let d_short = tuned(&d, &["delta_hh_metal:wy_min_rows=256"]);
        let (mut st, mut run) = (Store::default(), None);
        let dm = [h, kh, dk, dv, u64::from(hh)].map(|v| v as usize);
        let (pi_d, pi_r) = state_probe_inputs(dm, bf);
        let probe_plan = lower(&g, 0, &[(Seqs, 2), (Rows, 2 * dk), (PEEK, 1)], &d).unwrap();
        for (tag, sl, po) in &batches {
            let (di, ri) = hh_inputs(dm, [sl, po], bf, &mut draws);
            let want = run_kept(&gr, &[], &mut st, 0, &ri).unwrap().remove(0);
            let dev_b = if sl.len() < 1024 { &d_short } else { &d };
            let plan = lower(&g, 0, &[(Seqs, 2), (Rows, sl.len() as u64)], dev_b).unwrap();
            assert!(has(&plan, "delta_hh_metal_wy_rec"));
            let gf = to_f32(&advance(&mut run, plan, &settings, None, &di).remove(0));
            let wf = want.floats().unwrap();
            let (off, rel, cos) = err_metrics(&gf, wf);
            if !bf && *tag == "long_4096" {
                let chunk_rows = (64 / hh as usize).clamp(2, 32);
                let row_elems = (h * dv) as usize;
                let mut rels: Vec<f32> = (0..sl.len().div_ceil(chunk_rows))
                    .map(|ch| {
                        let r0 = ch * chunk_rows;
                        let r1 = (r0 + chunk_rows).min(sl.len());
                        err_metrics(
                            &gf[r0 * row_elems..r1 * row_elems],
                            &wf[r0 * row_elems..r1 * row_elems],
                        )
                        .1
                    })
                    .collect();
                rels.sort_by(|a, b| a.total_cmp(b));
                let (cmin, cmed, cmax) = (rels[0], rels[rels.len() / 2], rels[rels.len() - 1]);
                eprintln!(
                    "CHUNKS hh={hh} long_4096 ({} chunks): min={cmin:.3e} med={cmed:.3e} max={cmax:.3e}",
                    rels.len()
                );
                assert!(cmax < rel_tol, "chunk rel_l2 hh={hh} max={cmax:e}");
            }
            let sw = run_kept(&gr, &[], &mut st.clone(), 0, &pi_r)
                .unwrap()
                .remove(0);
            let r = run.as_mut().unwrap();
            r.replan(&probe_plan).unwrap();
            r.bind(COMMIT, 0);
            let sg = to_f32(&r.run(&pi_d.each_ref().map(Tensor::view)).unwrap().remove(0));
            let (s_off, s_rel, s_cos) = err_metrics(&sg, sw.floats().unwrap());
            eprintln!(
                "PARITY hh={hh} dv={dv} kh={kh} bf={bf} {tag}: out(max={off:.3e}, rel_l2={rel:.3e}, cos={cos:.6}) state(max={s_off:.3e}, rel_l2={s_rel:.3e}, cos={s_cos:.6})"
            );
            assert!(
                gf.iter().all(|x| x.is_finite()) && rel < rel_tol && cos > cos_min,
                "out hh={hh} dv={dv} bf={bf} {tag} max={off:e} rel={rel:e} cos={cos}"
            );
            assert!(
                sg.iter().all(|x| x.is_finite()) && s_rel < rel_tol && s_cos > cos_min,
                "state hh={hh} dv={dv} bf={bf} {tag} max={s_off:e} rel={s_rel:e} cos={s_cos}"
            );
        }
        if hh == 2 && dv == 64 {
            let (sl, po) = (vec![0u32; 512], (4096..4608u32).collect::<Vec<_>>());
            let (di, ri) = hh_inputs(dm, [&sl, &po], bf, &mut draws);
            let pw = run_kept(&gr, &[], &mut st.clone(), 0, &ri)
                .unwrap()
                .remove(0);
            let pk = lower(&g, 0, &[(Seqs, 2), (Rows, 512), (PEEK, 1)], &d).unwrap();
            let r = run.as_mut().unwrap();
            r.replan(&pk).unwrap();
            for c in [0u32, 256] {
                r.bind(COMMIT, c);
                let out = to_f32(&r.run(&di.each_ref().map(Tensor::view)).unwrap().remove(0));
                let (off, rel, cos) = err_metrics(&out, pw.floats().unwrap());
                assert!(
                    rel < rel_tol && cos > cos_min,
                    "peek c={c} bf={bf} max={off:e} rel={rel:e} cos={cos}"
                );
            }
        }
    }
}

fn pack_delta_io(ins: [Tensor; 7], bf: bool) -> ([Tensor; 7], [Tensor; 7]) {
    if !bf {
        return (ins.clone(), ins);
    }
    let mut dt = Vec::with_capacity(7);
    let mut rt = Vec::with_capacity(7);
    for (i, t) in ins.into_iter().enumerate() {
        if i < 5 {
            let pk = BF16_FORM.pack(t.floats().unwrap());
            let sh = t.shape.clone();
            rt.push(Tensor::f32(sh.clone(), BF16_FORM.unpack_all(&pk)));
            dt.push(Tensor::from_bytes(sh, DType::Bf16, &pk));
        } else {
            rt.push(t.clone());
            dt.push(t);
        }
    }
    (dt.try_into().unwrap(), rt.try_into().unwrap())
}

fn delta_probe([h, kh, dk, dv]: [usize; 4], bf: bool, kda: bool) -> ([Tensor; 7], [Tensor; 7]) {
    let n = 2 * dk;
    let mut qv = vec![0.0f32; n * kh * dk];
    for s in 0..2 {
        for d in 0..dk {
            for k in 0..kh {
                qv[((s * dk + d) * kh + k) * dk + d] = dk as f32;
            }
        }
    }
    let sl: Vec<u32> = (0..dk).map(|_| 0).chain((0..dk).map(|_| 1)).collect();
    let po: Vec<u32> = (0..n as u32).map(|i| 10_000 + i).collect();
    let g = if kda {
        Tensor::f32(vec![n, h, dk], vec![0.0; n * h * dk])
    } else {
        Tensor::f32(vec![n, h], vec![0.0; n * h])
    };
    let raw = [
        Tensor::f32(vec![n, kh, dk], qv),
        Tensor::f32(vec![n, kh, dk], vec![0.0; n * kh * dk]),
        Tensor::f32(vec![n, h, dv], vec![0.0; n * h * dv]),
        g,
        Tensor::f32(vec![n, h], vec![0.0; n * h]),
        Tensor::u32(vec![n], sl),
        Tensor::u32(vec![n], po),
    ];
    pack_delta_io(raw, bf)
}

fn kda_inputs(
    [h, kh, dk, dv]: [usize; 4],
    [slots, pos]: [&[u32]; 2],
    bf: bool,
    draws: &mut Noise,
) -> ([Tensor; 7], [Tensor; 7]) {
    let n = slots.len();
    let (q, qr) = make_pair(vec![n, kh, dk], bf, draws, |x| x * 0.25);
    let (k, kr) = make_pair(vec![n, kh, dk], bf, draws, |x| x * 0.15);
    let (v, vr) = make_pair(vec![n, h, dv], bf, draws, |x| x * 0.5);
    let (g, gr) = make_pair(vec![n, h, dk], bf, draws, |x| -0.05 - 0.25 * x.abs());
    let (b, br) = make_pair(vec![n, h], bf, draws, |x| 0.05 + 0.15 * x.abs());
    let [ts, tp] = [slots, pos].map(|x| Tensor::u32(vec![n], x.into()));
    (
        [q, k, v, g, b, ts.clone(), tp.clone()],
        [qr, kr, vr, gr, br, ts, tp],
    )
}

type PlanCase<'a> = (
    &'a tessera_graph::Graph,
    u64,
    bool,
    u64,
    &'a str,
    &'a str,
    &'a str,
);

fn check_wy_plans(
    rows_k: &str,
    g_guard: &tessera_graph::Graph,
    sq_guard: u64,
    cases: &[PlanCase<'_>],
) -> Device {
    let mut m5 = apple("applegpu_g17d", "M5", 80, 1228e9);
    (m5.limits.msl_bfloat, m5.limits.tensor_ops) = (true, true);
    let dev = Device::guess(&host()).on(m5).with_compute(Compute::Bf16);
    let bf_pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    for &(gr, sq, bf, r, k, wn, we) in cases {
        let mut d = if bf {
            dev.clone().pinned(bf_pins.clone())
        } else {
            dev.clone()
        };
        if !k.is_empty() {
            d = tuned(&d, &[k]);
        }
        let p = lower(gr, 0, &[(Seqs, sq), (Rows, r)], &d).unwrap();
        let last = p.steps.last().unwrap();
        assert!(
            has(&p, wn)
                && matches!(last.kernel.source(), Source::Fixed { entry, .. } if entry == we),
            "sq={sq} r={r} bf={bf} k={k} want={wn}/{we}"
        );
    }
    let exact = dev.clone().with_compute(Compute::Exact);
    assert!(has(
        &lower(g_guard, 0, &[(Seqs, sq_guard), (Rows, 2048)], &exact).unwrap(),
        rows_k
    ));
    assert!(has(
        &lower(
            g_guard,
            0,
            &[(Seqs, sq_guard), (Rows, 2048), (PEEK, 1)],
            &dev
        )
        .unwrap(),
        rows_k
    ));
    let mut no_tx = apple("applegpu_g17d", "M5", 80, 1228e9);
    no_tx.limits.msl_bfloat = true;
    for chip in [apple("applegpu_g13g", "M1", 8, 68e9), m4_pro(true), no_tx] {
        let d = Device::guess(&host()).on(chip).with_compute(Compute::Bf16);
        let p = lower(g_guard, 0, &[(Seqs, sq_guard), (Rows, 2048)], &d).unwrap();
        assert!(has(&p, rows_k) && !has(&p, "delta_rows"));
    }
    dev
}

#[test]
fn delta_wy_plans() {
    let g_q4 = ragged_delta(8, [32, 16, 128, 128], 8192);
    let g_bf = retyped(g_q4.clone(), DType::Bf16, DType::Bf16);
    let g_64 = ragged_delta(2, [32, 16, 64, 128], 2048);
    let g_many = ragged_delta(256, [32, 16, 128, 128], 256);
    let (rk, wy) = ("delta_metal_rows", "delta_metal_wy_rec");
    let dev = check_wy_plans(
        rk,
        &g_q4,
        8,
        &[
            (&g_q4, 8, false, 1, "", rk, "dm_dec_128"),
            (&g_q4, 8, false, 16, "", rk, "dm_dec_128"),
            (&g_q4, 8, false, 64, "", rk, "dm_delta_128"),
            (&g_q4, 8, false, 256, "", wy, "dm_wy_rec_c64_128_v16"),
            (&g_q4, 8, false, 2048, "", wy, "dm_wy_rec_c64_128_v16"),
            (&g_q4, 8, false, 8192, "", wy, "dm_wy_rec_c64_128_v16"),
            (
                &g_q4,
                8,
                false,
                2048,
                "delta_metal:wy=0",
                rk,
                "dm_delta_128",
            ),
            (
                &g_q4,
                8,
                false,
                2048,
                "delta_metal:wy_chunk=32",
                wy,
                "dm_wy_rec_c32_128_v16",
            ),
            (
                &g_q4,
                8,
                false,
                2048,
                "delta_metal:wy_vtile=32",
                wy,
                "dm_wy_rec_c64_128_v32",
            ),
            (&g_bf, 8, true, 2048, "", wy, "dm_wy_rec_c64_128_v16"),
            (&g_64, 2, false, 1024, "", wy, "dm_wy_rec_c64_64_v32"),
            (
                &g_64,
                2,
                false,
                1024,
                "delta_metal:wy_chunk=32",
                wy,
                "dm_wy_rec_c32_64_v32",
            ),
            (&g_many, 256, false, 256, "", rk, "dm_delta_128"),
        ],
    );
    // Below WY_MIN_WORK stays on delta_metal_rows, never portable delta_rows.
    let g_small = ragged_delta(2, [8, 4, 128, 128], 2048);
    let p_sm = lower(&g_small, 0, &[(Seqs, 2), (Rows, 364)], &dev).unwrap();
    assert!(has(&p_sm, rk) && !has(&p_sm, "delta_rows"));
    // Non-multiple-of-4 width rejects WY.
    let g_odd = ragged_delta(2, [32, 16, 128, 45], 2048);
    assert!(!has(
        &lower(&g_odd, 0, &[(Seqs, 2), (Rows, 512)], &dev).unwrap(),
        wy
    ));
}

fn delta_wy_batches() -> Vec<(&'static str, Vec<u32>, Vec<u32>)> {
    let rag_s: Vec<u32> = (0..180)
        .map(|i| i & 1)
        .chain([0, 0, 1, 1])
        .chain((0..180).map(|i| i & 1))
        .collect();
    let rag_p: Vec<u32> = (0..180)
        .map(|i| i >> 1)
        .chain([89, 89, 0, 1])
        .chain((0..180).map(|i| {
            if i & 1 == 0 {
                90 + (i >> 1)
            } else {
                2 + (i >> 1)
            }
        }))
        .collect();
    let c2_s: Vec<u32> = [0u32; 200].into_iter().chain([1u32; 200]).collect();
    let c2_p: Vec<u32> = (260..460u32).chain(260..460u32).collect();
    vec![
        ("rag_364", rag_s, rag_p),
        ("contig_2slot_posgt0", c2_s, c2_p),
        ("long_1024", vec![0u32; 1024], (0..1024u32).collect()),
    ]
}

fn wy_cases(kda: bool, cases: &[([u64; 4], bool, &str)]) {
    let Some(settings) = metal() else { return };
    let base = Device::guess(&settings).with_compute(Compute::Bf16);
    if !base.platform.limits.tensor_ops {
        return;
    }
    let bf_pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let (fam, rec_k, row_k, seed) = if kda {
        ("kda_metal", "kda_metal_wy_rec", "kda_metal_rows", 811)
    } else {
        ("delta_metal", "delta_metal_wy_rec", "delta_metal_rows", 733)
    };
    let min_k = format!("{fam}:wy_min_rows=256");
    let off_k = format!("{fam}:wy=0");
    let mut draws = Noise(seed);
    let batches = delta_wy_batches();
    for &([h, kh, dk, dv], bf, knob) in cases {
        let gr = if kda {
            kda_graph(2, [h, kh, dk, dv], 2048)
        } else {
            ragged_delta(2, [h, kh, dk, dv], 2048)
        };
        let g = if bf {
            retyped(gr.clone(), DType::Bf16, DType::Bf16)
        } else {
            gr.clone()
        };
        let mut dev = if bf {
            base.clone().pinned(bf_pins.clone())
        } else {
            base.clone()
        };
        dev = tuned(&dev, &[min_k.as_str()]);
        if !knob.is_empty() {
            dev = tuned(&dev, &[knob]);
        }
        let (mut st, mut run) = (Store::default(), None);
        let dims_u = [h, kh, dk, dv].map(|v| v as usize);
        let (pi_d, pi_r) = delta_probe(dims_u, bf, kda);
        let probe_dev = tuned(&dev, &[off_k.as_str()]);
        let probe_plan = lower(&g, 0, &[(Seqs, 2), (Rows, 2 * dk), (PEEK, 1)], &probe_dev).unwrap();
        for (tag, sl, po) in &batches {
            let (di, ri) = if kda {
                kda_inputs(dims_u, [sl, po], bf, &mut draws)
            } else {
                pack_delta_io(
                    delta_inputs([h, kh, dk, dv], sl.clone(), po.clone(), &mut draws),
                    bf,
                )
            };
            let want = run_kept(&gr, &[], &mut st, 0, &ri).unwrap().remove(0);
            let plan = lower(&g, 0, &[(Seqs, 2), (Rows, sl.len() as u64)], &dev).unwrap();
            assert!(has(&plan, rec_k), "{tag} dk={dk} dv={dv} bf={bf} {knob}");
            let gf = to_f32(&advance(&mut run, plan, &settings, None, &di).remove(0));
            let (off, rel, cos) = err_metrics(&gf, want.floats().unwrap());
            let sw = run_kept(&gr, &[], &mut st.clone(), 0, &pi_r)
                .unwrap()
                .remove(0);
            let r = run.as_mut().unwrap();
            r.replan(&probe_plan).unwrap();
            r.bind(COMMIT, 0);
            let sg = to_f32(&r.run(&pi_d.each_ref().map(Tensor::view)).unwrap().remove(0));
            let (s_off, s_rel, s_cos) = err_metrics(&sg, sw.floats().unwrap());
            eprintln!(
                "{fam} dk={dk} dv={dv} bf={bf} {knob} {tag}: out(max={off:.3e} rel={rel:.3e} cos={cos:.6}) state(max={s_off:.3e} rel={s_rel:.3e} cos={s_cos:.6})"
            );
            assert!(
                gf.iter().all(|x| x.is_finite()) && rel < 1e-2 && cos > 0.9995,
                "out {tag} dk={dk} dv={dv}: max={off:e} rel={rel:e} cos={cos}"
            );
            assert!(
                bf || rel > 1e-5,
                "wy fell back to fp32 scalar on {fam} {tag} dk={dk} dv={dv}: rel={rel:e}"
            );
            assert!(
                sg.iter().all(|x| x.is_finite()) && s_rel < 1e-2 && s_cos > 0.9995,
                "state {tag} dk={dk} dv={dv}: max={s_off:e} rel={s_rel:e} cos={s_cos}"
            );
        }
        // Verify decode step after WY prefill stays on rows.
        if !bf && dk == 128 && dv == 128 && knob.is_empty() {
            let (di, ri) = if kda {
                kda_inputs(dims_u, [&[0u32], &[1024u32]], false, &mut draws)
            } else {
                let d = delta_inputs([h, kh, dk, dv], vec![0], vec![1024], &mut draws);
                (d.clone(), d)
            };
            let want = run_kept(&gr, &[], &mut st, 0, &ri).unwrap().remove(0);
            let plan = lower(&g, 0, &[(Seqs, 2), (Rows, 1)], &dev).unwrap();
            assert!(has(&plan, row_k));
            let gf = to_f32(&advance(&mut run, plan, &settings, None, &di).remove(0));
            let (off, rel, cos) = err_metrics(&gf, want.floats().unwrap());
            assert!(
                gf.iter().all(|x| x.is_finite()) && rel < 1e-2 && cos > 0.9995,
                "dec {off:e}"
            );
        }
    }
}

#[test]
fn delta_wy_metal() {
    wy_cases(
        false,
        &[
            ([32, 16, 128, 128], false, ""),
            ([32, 16, 128, 128], true, ""),
        ],
    );
}

type WyFbCase<'a> = (&'a str, Vec<u32>, f32, Option<f32>, f32);

fn wy_fallback_stress(kda: bool, seed: u64, dims: [u64; 4], cases: &[WyFbCase<'_>]) {
    let Some(settings) = metal() else { return };
    let base = Device::guess(&settings).with_compute(Compute::Bf16);
    if !base.platform.limits.tensor_ops {
        return;
    }
    let mut draws = Noise(seed);
    let (fam, rec_k, bad_n) = if kda {
        ("kda_metal", "kda_metal_wy_rec", 128usize)
    } else {
        ("delta_metal", "delta_metal_wy_rec", 8usize)
    };
    let g_fb = if kda {
        kda_graph(2, dims, 512)
    } else {
        ragged_delta(2, dims, 512)
    };
    let min_k = format!("{fam}:wy_min_rows=256");
    let dev_fb = tuned(&base, &[min_k.as_str()]);
    let dims_u = dims.map(|v| v as usize);
    for (tag, po, scale_v, bad_decay, tol) in cases {
        let sl = vec![0u32; po.len()];
        let mut ins = if kda {
            kda_inputs(dims_u, [&sl, po], false, &mut draws).0
        } else {
            delta_inputs(dims, sl, po.clone(), &mut draws)
        };
        if *scale_v != 1.0 {
            let vs: Vec<f32> = ins[2]
                .floats()
                .unwrap()
                .iter()
                .map(|x| x * scale_v)
                .collect();
            ins[2] = Tensor::f32(ins[2].shape.clone(), vs);
        }
        if let Some(dv) = *bad_decay {
            let mut ds = ins[3].floats().unwrap().to_vec();
            if dv > 0.0 {
                ds.iter_mut().take(bad_n).for_each(|x| *x = dv);
            } else if *tag == "mixed_fast" {
                for (i, x) in ds.iter_mut().enumerate() {
                    if (i & 1) != 0 {
                        *x = dv;
                    }
                }
            } else {
                ds.fill(dv);
            }
            ins[3] = Tensor::f32(ins[3].shape.clone(), ds);
        }
        let mut st = Store::default();
        let want = run_kept(&g_fb, &[], &mut st, 0, &ins).unwrap().remove(0);
        let plan = lower(&g_fb, 0, &[(Seqs, 2), (Rows, po.len() as u64)], &dev_fb).unwrap();
        assert!(has(&plan, rec_k), "{tag}");
        let mut run = None;
        let gf = to_f32(&advance(&mut run, plan, &settings, None, &ins).remove(0));
        let (off, rel, cos) = err_metrics(&gf, want.floats().unwrap());
        eprintln!("{fam}_FB {tag}: max={off:.3e} rel={rel:.3e} cos={cos:.6}");
        assert!(
            gf.iter().all(|x| x.is_finite()) && rel < *tol && cos > 0.9995,
            "fb {tag}: max={off:e} rel={rel:e} cos={cos}"
        );
    }
}

fn wy_default_fallbacks(
    is_kda: bool,
    seed: u64,
    dims: [u64; 4],
    decay_case: (&str, f32),
    strict_tol: f32,
) {
    let pad_po: Vec<u32> = (0..180u32)
        .chain(std::iter::repeat_n(179u32, 140))
        .collect();
    let seq_po: Vec<u32> = (0..320u32).collect();
    let alt_po: Vec<u32> = (0..320u32).map(|i| i & 1).collect();
    wy_fallback_stress(
        is_kda,
        seed,
        dims,
        &[
            ("padded_dup", pad_po, 1.0, None, 1e-2),
            ("wy_limit", seq_po.clone(), 2.0e7, None, strict_tol),
            ("prep_bad", seq_po.clone(), 1.0, Some(1.5), strict_tol),
            (decay_case.0, seq_po, 1.0, Some(decay_case.1), 1e-2),
            ("scan_ovf", alt_po, 1.0, None, strict_tol),
        ],
    );
}

#[test]
fn delta_wy_variants_metal() {
    wy_cases(
        false,
        &[
            ([16, 8, 128, 128], false, "delta_metal:wy_chunk=32"),
            ([16, 8, 128, 128], false, "delta_metal:wy_vtile=32"),
            ([32, 16, 128, 44], false, ""),
            ([32, 16, 64, 128], false, ""),
            ([32, 16, 64, 128], false, "delta_metal:wy_chunk=32"),
        ],
    );
    wy_default_fallbacks(false, 739, [16, 8, 128, 128], ("fast_decay", -25.0), 5e-3);
}

#[test]
fn kda_wy_plans() {
    let g = kda_graph(16, [64, 64, 128, 128], 8192);
    let g_bf = retyped(g.clone(), DType::Bf16, DType::Bf16);
    let g_64 = kda_graph(2, [32, 16, 64, 128], 2048);
    let (rk, wy) = ("kda_metal_rows", "kda_metal_wy_rec");
    check_wy_plans(
        rk,
        &g,
        16,
        &[
            (&g, 16, false, 1, "", rk, "kda_rows_128"),
            (&g, 16, false, 64, "", rk, "kda_rows_128"),
            (&g, 16, false, 256, "", wy, "kda_wy_rec_128_v16"),
            (&g, 16, false, 4096, "", wy, "kda_wy_rec_128_v16"),
            (&g, 16, false, 4096, "kda_metal:wy=0", rk, "kda_rows_128"),
            (
                &g,
                16,
                false,
                4096,
                "kda_metal:wy_vtile=32",
                wy,
                "kda_wy_rec_128_v32",
            ),
            (&g_bf, 16, true, 4096, "", wy, "kda_wy_rec_128_v16"),
            (&g_64, 2, false, 1024, "", wy, "kda_wy_rec_64_v32"),
        ],
    );
}

#[test]
fn kda_wy_metal() {
    wy_cases(
        true,
        &[
            ([16, 16, 128, 128], false, ""),
            ([16, 16, 128, 128], true, ""),
            ([16, 8, 128, 128], false, "kda_metal:wy_vtile=32"),
            ([16, 8, 128, 44], false, ""),
            ([16, 8, 64, 128], false, ""),
        ],
    );
    wy_default_fallbacks(true, 811, [16, 16, 128, 128], ("exp_min_fb", -6.0), 1e-2);
    wy_fallback_stress(
        true,
        823,
        [16, 16, 128, 128],
        &[("mixed_fast", (0..320u32).collect(), 1.0, Some(-8.0), 1e-2)],
    );
}
