//! Stacked matmul graphs with optional slice and permute views.

use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, Port, Role, TensorType, View,
    Weight,
};
use tessera_testkit::graphs::push_node;

/// Batches, n, k, x width, x offset, flags, x dtype.
pub type Spec = (u64, u64, u64, u64, u64, bool, bool, bool, DType);
const F32: DType = DType::F32;

/// A tensor type of `dtype` over `dims`.
pub fn ty(dtype: DType, dims: Vec<DimExpr>) -> TensorType {
    TensorType::new(dims, dtype)
}

/// Three dims.
pub fn d3(a: impl Into<DimExpr>, b: impl Into<DimExpr>, c: impl Into<DimExpr>) -> Vec<DimExpr> {
    vec![a.into(), b.into(), c.into()]
}

/// Pushes a permute view of `x`.
pub fn perm(g: &mut Graph, x: NodeId, order: Vec<u32>, dt: DType, dims: Vec<DimExpr>) -> NodeId {
    push_node(g, Op::View(View::Permute(order)), vec![x], ty(dt, dims))
}

/// Pushes a reshape view of `x` to `t`.
pub fn rsh(g: &mut Graph, x: NodeId, t: TensorType) -> NodeId {
    push_node(g, Op::View(View::Reshape(t.shape.clone())), vec![x], t)
}

/// Pushes weight 0 of type `t`.
pub fn add_w(g: &mut Graph, t: TensorType) -> NodeId {
    g.weights.push(Weight {
        path: vec![],
        ty: t.clone(),
    });
    push_node(g, Op::Weight(0), vec![], t)
}

/// Adds a step entry reading `ins` and writing `node`.
pub fn finish(g: &mut Graph, ins: Vec<TensorType>, node: NodeId) {
    let role = Role::Tokens;
    let inputs = ins.into_iter().map(|ty| Port { role, ty }).collect();
    let outputs = vec![Output { role, node }];
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs,
        outputs,
    });
}

/// A stacked matmul graph for `s`.
pub fn stacked_graph(s: Spec) -> Graph {
    let (b, n, k, xw, xo, sw, pin, pout, dt) = s;
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096)]);
    let (wr, wc) = if sw { (k, n) } else { (n, k) };
    let wl = add_w(&mut g, ty(F32, vec![(b * wr).into(), wc.into()]));
    let xd = |w: u64| if pin { d3(Rows, b, w) } else { d3(b, Rows, w) };
    let in_ty = ty(dt, xd(xw));
    let inp = Op::Input { entry: 0, port: 0 };
    let mut x = push_node(&mut g, inp, vec![], in_ty.clone());
    if xw != k || xo != 0 {
        let sl = Op::View(View::Slice {
            axis: 2,
            start: xo.into(),
            len: k.into(),
        });
        x = push_node(&mut g, sl, vec![x], ty(dt, xd(k)));
    }
    if pin {
        x = perm(&mut g, x, vec![1, 0, 2], dt, d3(b, Rows, k));
    }
    let mut w = rsh(&mut g, wl, ty(F32, d3(b, wr, wc)));
    if sw {
        w = perm(&mut g, w, vec![0, 2, 1], F32, d3(b, n, k));
    }
    let mut out = push_node(&mut g, Op::Matmul, vec![x, w], ty(F32, d3(b, Rows, n)));
    if pout {
        out = perm(&mut g, out, vec![1, 0, 2], F32, d3(Rows, b, n));
    }
    finish(&mut g, vec![in_ty], out);
    g
}

fn mx_spec(b: usize, w: u64, l: u64, rows_first: bool) -> tessera_testkit::graphs::Stacked {
    tessera_testkit::graphs::Stacked {
        batches: b as u64,
        block_rows: l,
        width: w,
        start: 0,
        len: l,
        extra_k: 0,
        turned: false,
        rows_first,
        out_rows_first: rows_first,
        max_rows: 2048,
    }
}

/// Checks Metal MXFP8 stacked decode parity and batch invariance.
pub fn stacked_mx_matches() {
    use crate::testing::{gpu_runs, names, rounded, run_floats};
    use tessera_interp::{Tensor, run};
    use tessera_lower::form::named;
    use tessera_lower::{Backend, Device, Pins, lower};
    use tessera_testkit::graphs::stacked;
    use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let (b, w_dim, l) = (8usize, 256u64, 64u64);
    let form = named("mxfp8").unwrap();
    let mut draws = Noise(811);
    let w = draws.tensor(vec![b * l as usize, w_dim as usize]);
    let weights = [rounded(form, &w)];
    let device = Device::guess(&settings).pinned(Pins::all(form));
    for rows_first in [false, true] {
        let g = stacked(&mx_spec(b, w_dim, l, rows_first));
        for m in [1u64, 2, 3, 4, 5, 6, 7, 8, 16, 24, 32, 33, 48, 64] {
            let (a, c) = if rows_first {
                (m as usize, b)
            } else {
                (b, m as usize)
            };
            let x = draws.tensor(vec![a, c, w_dim as usize]);
            let plan = lower(&g, 0, &[(Rows, m)], &device).unwrap();
            if m <= 8 {
                assert_eq!(names(&plan), ["stacked_mx_metal_mxfp8"], "{m} {rows_first}");
            }
            let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
            let got = run_floats(plan, &settings, &weights, std::slice::from_ref(&x));
            let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
            assert!(got.iter().all(|v| v.is_finite()), "non-finite rows={m}");
            let off = max_abs_diff(got, want);
            assert!(off < 2e-3 && cosine_f32(got, want) > 0.99999, "{m}");
            // Batch invariance: row 0 alone matches in a batch.
            if m == 4 || m == 8 {
                let (wu, lu, k) = (w_dim as usize, l as usize, m as usize);
                let (xs, os) = if rows_first {
                    (wu, lu)
                } else {
                    (k * wu, k * lu)
                };
                let xf = x.floats().unwrap();
                let x1f: Vec<f32> = (0..b).flat_map(|bi| xf[bi * xs..][..wu].to_vec()).collect();
                let x1_shape = if rows_first {
                    vec![1, b, wu]
                } else {
                    vec![b, 1, wu]
                };
                let x1 = Tensor::f32(x1_shape, x1f);
                let p1 = lower(&g, 0, &[(Rows, 1)], &device).unwrap();
                let r1 = run_floats(p1, &settings, &weights, std::slice::from_ref(&x1));
                let r1 = r1.floats().unwrap();
                for bi in 0..b {
                    let d = max_abs_diff(&r1[bi * lu..(bi + 1) * lu], &got[bi * os..bi * os + lu]);
                    assert!(d < 1e-4, "batch {bi} m={m} perm={rows_first}: {d:e}");
                }
            }
        }
    }
}

/// Checks Metal 4 MXFP8 stacked prefill lowering and fallbacks.
pub fn mxfp8_prefill_lowers() {
    use crate::testing::metal::apple;
    use crate::testing::{grid, m4_pro, m5_max, names, trellis, tuned};
    use tessera_lower::form::{BF16_FORM, named};
    use tessera_lower::{Compute, Device, Pins, lower};
    use tessera_run_device::testing::host;
    use tessera_testkit::graphs::{Stacked, stacked};

    let form = named("mxfp8").unwrap();
    let mut tx_p = m5_max();
    tx_p.limits.msl_bfloat = true;
    let dev = Device::guess(&host())
        .on(tx_p.clone())
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16);
    let g_woa = stacked(&Stacked {
        batches: 8,
        block_rows: 1024,
        width: 4096,
        start: 0,
        len: 1024,
        extra_k: 0,
        turned: false,
        rows_first: true,
        out_rows_first: true,
        max_rows: 2048,
    });
    let entries = |p: &tessera_lower::Plan| trellis::entries(p, |_| true);
    let check_plan = |d: &Device, m: u64, want_k: &[&str], want_e: &[&str], tag: &str| {
        let p = lower(&g_woa, 0, &[(Rows, m)], d).unwrap();
        assert_eq!(names(&p), want_k, "{tag} m={m}");
        assert_eq!(entries(&p), want_e, "{tag} m={m}");
    };
    let deq_k = ["tmm_cast_bf16", "mm_metal_dequant", "stacked_mx_metal_bf16"];
    for (m, want_entry) in [
        (1u64, "st_mx_m1_c2"),
        (6, "st_mx_m6_c2"),
        (7, "st_mx_m7_c2"),
        (16, "st_mx_m8_c2"),
        (24, "st_mx_m8_c2"),
        (28, "st_mx_m8_c2"),
        (32, "st_mx_m8_c2"),
    ] {
        check_plan(
            &dev,
            m,
            &["stacked_mx_metal_mxfp8"],
            &[want_entry],
            "m5_max",
        );
    }
    for (m, want_tx) in [
        (56u64, "st_tx_nt_bf16"),
        (64, "st_tx_nt_bf16"),
        (2048, "st_tx_nt_bf16_64x128"),
    ] {
        check_plan(
            &dev,
            m,
            &deq_k,
            &["tmm_cast_bf16", "mm_dequant_mxfp8_bf16", want_tx],
            "m5_max",
        );
    }
    // Verify M5 Ultra lowering for decode, MTP, and prefill.
    let mut g17d = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    g17d.limits.msl_bfloat = true;
    g17d.limits.tensor_ops = true;
    let dev_g17d = Device::guess(&host())
        .on(g17d.clone())
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16);
    for (m, want_entry) in [
        (1u64, "st_mx_m1_c2"),
        (4, "st_mx_m4_c2"),
        (5, "st_mx_mma_n8"),
        (8, "st_mx_mma_n8"),
    ] {
        check_plan(
            &dev_g17d,
            m,
            &["stacked_mx_metal_mxfp8"],
            &[want_entry],
            "g17d",
        );
    }
    for (m, want_entry) in [
        (16u64, "st_tx_nt_mx8_16x64_b32s"),
        (24, "st_tx_nt_mx8_24x64_b32s"),
    ] {
        check_plan(
            &dev_g17d,
            m,
            &["stacked_mx_metal_mxfp8", "block_metal_reduce"],
            &[want_entry, "bm_reduce"],
            "g17d",
        );
    }
    for (m, want_entry) in [
        (32u64, "st_tx_nt_mx8_32x64_b32"),
        (48, "st_tx_nt_mx8_48x64_b32"),
        (64, "st_tx_nt_mx8_64x64_b32"),
        (72, "st_tx_nt_mx8_72x64_b32"),
        (80, "st_tx_nt_mx8_80x64_b32"),
        (96, "st_tx_nt_mx8_96x64_b32"),
    ] {
        check_plan(
            &dev_g17d,
            m,
            &[
                "st_cast_bf16_pad",
                "stacked_mx_metal_mxfp8",
                "block_metal_reduce",
            ],
            &["st_cast_bf16_pad", want_entry, "bm_reduce"],
            "g17d",
        );
    }
    check_plan(
        &dev_g17d,
        2048,
        &deq_k[1..],
        &["mm_dequant_mxfp8_bf16", "st_tx_nt_f32x_128x256"],
        "g17d",
    );
    // Partial tiles and knob overrides select the matching kernels.
    for (m, knob, kernel, steps) in [
        (2000u64, "tx_tile_mode=2", "st_tx_nt_bf16_128x128_8sg", 3),
        (2048, "tx_tile_mode=1", "st_tx_nt_bf16_128x128_8sg", 3),
        (2, "mx_direct_max_rows=1", "st_tx_nt_mx8_8x64_b32s", 2),
        (5, "mx_direct_max_rows=4", "st_tx_nt_mx8_8x64_b32s", 2),
        (48, "mx_tx_pipe=1", "st_tx_nt_mx8_48x64_ks2_se", 2),
        (48, "mx_tx_pipe=0", "st_tx_nt_mx8_64x64_ks2", 2),
    ] {
        let d = tuned(&dev_g17d, &[format!("stacked_mx_metal:{knob}")]);
        let got = entries(&lower(&g_woa, 0, &[(Rows, m)], &d).unwrap());
        assert!(
            got.contains(&kernel) && got.len() == steps,
            "{knob} m={m}: {got:?}"
        );
    }
    // Verify grid and threadgroup memory across direct and streaming tiles.
    let g_wide = stacked_graph((8, 1024, 4096, 4096, 0, false, true, true, DType::F32));
    for (m, spec, we, wg, sm) in [
        (
            3u64,
            "stacked_mx_metal:mx_direct_mode=2",
            "st_mx_m3_c2",
            (128, 8, 128),
            0,
        ),
        (
            3,
            "stacked_mx_metal:mx_direct_mode=3",
            "st_mx_mma_n8",
            (128, 8, 128),
            8_192,
        ),
        (5, "", "st_mx_mma_n8", (128, 8, 128), 8_192),
        (8, "", "st_mx_mma_n8", (128, 8, 128), 8_192),
        (
            5,
            "stacked_mx_metal:mx_direct_mode=2",
            "st_mx_mma_n16",
            (64, 8, 128),
            12_288,
        ),
        (
            5,
            "stacked_mx_metal:mx_direct_mode=0",
            "st_mx_m5_c2",
            (128, 8, 128),
            0,
        ),
        (
            8,
            "stacked_mx_metal:mx_direct_mode=0",
            "st_mx_m8_c2",
            (128, 8, 128),
            0,
        ),
        (
            5,
            "stacked_mx_metal:mx_direct_max_rows=4",
            "st_tx_nt_mx8_8x64_b32s",
            (16, 32, 128),
            11_520,
        ),
    ] {
        let d = if spec.is_empty() {
            dev_g17d.clone()
        } else {
            tuned(&dev_g17d, &[spec])
        };
        let s = &lower(&g_wide, 0, &[(Rows, m)], &d).unwrap().steps[0];
        assert_eq!(
            (
                s.kernel.source().entry(),
                grid(s),
                s.kernel.needs().group_bytes
            ),
            (we, wg, sm),
            "m={m} {spec}"
        );
    }
    for (m, cy, we, sm) in [
        (12u64, 0usize, "st_tx_nt_mx8_16x64_b32s", 10_240usize),
        (20, 0, "st_tx_nt_mx8_24x64_b32s", 11_264),
        (32, 256, "st_tx_nt_mx8_32x64_b32", 10_240),
        (40, 320, "st_tx_nt_mx8_40x64_b32", 8_192),
        (48, 384, "st_tx_nt_mx8_48x64_b32", 8_192),
        (72, 576, "st_tx_nt_mx8_72x64_b32", 10_240),
        (96, 768, "st_tx_nt_mx8_96x64_b32", 10_240),
    ] {
        let p = lower(&g_wide, 0, &[(Rows, m)], &dev_g17d).unwrap();
        if cy > 0 {
            assert_eq!(grid(&p.steps[0]), (4, cy, 128), "cast m={m}");
        }
        let s = &p.steps[usize::from(cy > 0)];
        assert_eq!((s.kernel.source().entry(), grid(s)), (we, (16, 32, 128)));
        assert_eq!(s.kernel.needs().group_bytes, sm);
    }
    let d1 = tuned(&dev_g17d, &["stacked_mx_metal:mx_tx_splits=1"]);
    let p4 = &lower(&g_wide, 0, &[(Rows, 40)], &d1).unwrap().steps[1];
    assert_eq!(
        (p4.kernel.source().entry(), p4.kernel.needs().group_bytes),
        ("st_tx_nt_mx8_40x64_b32_4sg", 10_240)
    );
    // Verify BF16 prefill with F32 and BF16 inputs.
    for turned in [false, true] {
        let g_bf = stacked(&Stacked {
            batches: 8,
            block_rows: if turned { 4096 } else { 1024 },
            width: if turned { 1024 } else { 4096 },
            start: 0,
            len: 1024,
            extra_k: 0,
            turned,
            rows_first: true,
            out_rows_first: true,
            max_rows: 2048,
        });
        let want_k = if turned {
            "stacked_mx_metal_t_bf16"
        } else {
            "stacked_mx_metal_bf16"
        };
        let want_e = if turned {
            "st_tx_t_bf16_128x128_8sg"
        } else {
            "st_tx_nt_bf16_128x128_8sg"
        };
        let dev_f32x = Device::guess(&host())
            .on(g17d.clone())
            .pinned(Pins::all(BF16_FORM))
            .with_compute(Compute::Bf16);
        // Only turned weights need the F32 cast.
        let (want_fk, want_fe) = if turned {
            (vec!["tmm_cast_bf16", want_k], vec!["tmm_cast_bf16", want_e])
        } else {
            (vec![want_k], vec!["st_tx_nt_f32x_128x256"])
        };
        let pf = lower(&g_bf, 0, &[(Rows, 2048)], &dev_f32x).unwrap();
        assert_eq!(names(&pf), want_fk, "f32x turned={turned}");
        assert_eq!(entries(&pf), want_fe, "f32x turned={turned}");
        let g_bf_in = stacked_graph((8, 1024, 4096, 4096, 0, turned, true, true, DType::Bf16));
        let pb = lower(&g_bf_in, 0, &[(Rows, 2048)], &dev_f32x).unwrap();
        assert_eq!(names(&pb), [want_k], "bf16x turned={turned}");
        assert_eq!(entries(&pb), [want_e], "bf16x turned={turned}");
    }
    let dev_m4 = Device::guess(&host())
        .on(m4_pro(true))
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16);
    let pm4 = lower(&g_woa, 0, &[(Rows, 64)], &dev_m4).unwrap();
    assert!(!entries(&pm4).contains(&"st_tx_nt_bf16"));
    let dev_ex = Device::guess(&host()).on(tx_p).pinned(Pins::all(form));
    let pex = lower(&g_woa, 0, &[(Rows, 64)], &dev_ex).unwrap();
    assert!(!entries(&pex).contains(&"st_tx_nt_bf16"));
}

/// Checks Metal 4 MXFP8 stacked prefill parity against CPU reference.
pub fn mxfp8_prefill_parity() {
    use crate::testing::{gpu_runs, rounded, run_floats, trellis, tuned};
    use tessera_interp::run;
    use tessera_lower::form::named;
    use tessera_lower::{Backend, Compute, Device, Pins, lower};
    use tessera_testkit::graphs::{Stacked, stacked};
    use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let (b, l, w_dim) = (8usize, 64usize, 256usize);
    let form = named("mxfp8").unwrap();
    let mut draws = Noise(913);
    let w = draws.tensor(vec![b * l, w_dim]);
    let weights = [rounded(form, &w)];
    let dev = Device::guess(&settings)
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16);
    for rows_first in [false, true] {
        let g = stacked(&Stacked {
            batches: b as u64,
            block_rows: l as u64,
            width: w_dim as u64,
            start: 0,
            len: l as u64,
            extra_k: 0,
            turned: false,
            rows_first,
            out_rows_first: rows_first,
            max_rows: 128,
        });
        for m in [16u64, 24, 32, 48, 64, 70] {
            let (a, c) = if rows_first {
                (m as usize, b)
            } else {
                (b, m as usize)
            };
            let x = draws.tensor(vec![a, c, w_dim]);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            if dev.platform.limits.tensor_ops {
                if dev.platform.arch == "applegpu_g17d" && m <= 64 {
                    let want_entry = match m {
                        ..=32 => "st_tx_nt_mx8_32x64_ks2",
                        33..=48 => "st_tx_nt_mx8_48x64_ks2_se",
                        _ => "st_tx_nt_mx8_64x64_ks2",
                    };
                    assert_eq!(
                        trellis::entries(&plan, |_| true),
                        [want_entry, "bm_reduce"],
                        "m={m} perm={rows_first}"
                    );
                } else if m >= 64 {
                    assert_eq!(
                        trellis::entries(&plan, |_| true),
                        ["tmm_cast_bf16", "mm_dequant_mxfp8_bf16", "st_tx_nt_bf16"],
                        "m={m} perm={rows_first}"
                    );
                }
            }
            let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
            let got = run_floats(plan, &settings, &weights, std::slice::from_ref(&x));
            let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
            assert!(got.iter().all(|v| v.is_finite()), "non-finite m={m}");
            let off = max_abs_diff(got, want);
            assert!(
                off < 5e-2 && cosine_f32(got, want) > 0.9999,
                "m={m} perm={rows_first} off={off:e}"
            );
        }
    }
    if dev.platform.arch != "applegpu_g17d" {
        return;
    }
    let (b, n, k) = (8usize, 131usize, 1024usize);
    let mut g_draws = Noise(0x57a1_357a);
    let w_lg = [rounded(form, &g_draws.scaled(&[b * n, k], false, 0.25))];
    let d_ref = tuned(
        &dev,
        &[
            "stacked_mx_metal:mx_tx_pipe=1",
            "stacked_mx_metal:mx_direct_mode=0",
        ],
    );
    let d_n16 = tuned(&dev, &["stacked_mx_metal:mx_direct_mode=2"]);
    let d_tx8 = tuned(&dev, &["stacked_mx_metal:mx_direct_max_rows=4"]);
    for rf in [false, true] {
        let g = stacked(&Stacked {
            batches: b as u64,
            block_rows: n as u64,
            width: k as u64,
            start: 0,
            len: n as u64,
            extra_k: 0,
            turned: false,
            rows_first: rf,
            out_rows_first: rf,
            max_rows: 128,
        });
        for (m, cast, d_use, want_e) in [
            (5u64, false, &dev, "st_mx_mma_n8"),
            (5, false, &d_n16, "st_mx_mma_n16"),
            (5, false, &d_tx8, "st_tx_nt_mx8_8x64_b32s"),
            (8, false, &dev, "st_mx_mma_n8"),
            (8, false, &d_n16, "st_mx_mma_n16"),
            (16, false, &dev, "st_tx_nt_mx8_16x64_b32s"),
            (20, false, &dev, "st_tx_nt_mx8_24x64_b32s"),
            (32, true, &dev, "st_tx_nt_mx8_32x64_b32"),
            (40, true, &dev, "st_tx_nt_mx8_40x64_b32"),
            (48, true, &dev, "st_tx_nt_mx8_48x64_b32"),
            (64, true, &dev, "st_tx_nt_mx8_64x64_b32"),
            (72, true, &dev, "st_tx_nt_mx8_72x64_b32"),
            (80, true, &dev, "st_tx_nt_mx8_80x64_b32"),
            (96, true, &dev, "st_tx_nt_mx8_96x64_b32"),
        ] {
            let xs = if rf {
                [m as usize, b, k]
            } else {
                [b, m as usize, k]
            };
            let x = [g_draws.scaled(&xs, false, 0.25)];
            let p = lower(&g, 0, &[(Rows, m)], d_use).unwrap();
            let es = trellis::entries(&p, |_| true);
            if cast {
                assert_eq!(es[..2], ["st_cast_bf16_pad", want_e], "m={m} rf={rf}");
            } else {
                assert_eq!(es[0], want_e, "m={m} rf={rf}");
            }
            let got = run_floats(p, &settings, &w_lg, &x);
            let want = run_floats(
                lower(&g, 0, &[(Rows, m)], &d_ref).unwrap(),
                &settings,
                &w_lg,
                &x,
            );
            let (gv, wv) = (got.floats().unwrap(), want.floats().unwrap());
            assert!(
                gv.iter().all(|v| v.is_finite())
                    && max_abs_diff(gv, wv) < 5e-2
                    && cosine_f32(gv, wv) > 0.9999,
                "m={m} rf={rf}"
            );
        }
    }
}

const I8_TILES: [(usize, &str); 3] = [
    (0, "st_tx_nt_i8_64x64"),
    (1, "st_tx_nt_i8_64x128"),
    (2, "st_tx_nt_i8_128x128"),
];

/// Checks W8A8 INT8 Metal 4 stacked lowering and fallbacks.
pub fn stacked_i8_lowers() {
    use crate::testing::metal::apple;
    use crate::testing::{m4_pro, m5_max, trellis, tuned};
    use tessera_lower::form::{BF16_FORM, named};
    use tessera_lower::{Compute, Device, Pins, lower};
    use tessera_run_device::testing::host;

    let mut m5 = m5_max();
    m5.limits.msl_bfloat = true;
    let mut g17d = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    g17d.limits.msl_bfloat = true;
    g17d.limits.tensor_ops = true;
    let mx = named("mxfp8").unwrap();
    let g_wide = stacked_graph((8, 1024, 4096, 4096, 0, false, true, true, DType::F32));
    let entries = |p: &tessera_lower::Plan| trellis::entries(p, |_| true);

    for plat in [&m5, &g17d] {
        for (form, want_w) in [(mx, "st_deq_mxfp8_i8"), (BF16_FORM, "st_quant_bf16_i8")] {
            let base = Device::guess(&host())
                .on(plat.clone())
                .pinned(Pins::all(form))
                .with_compute(Compute::Bf16);
            // Default a8=0 stays off.
            let off = lower(&g_wide, 0, &[(Rows, 2048)], &base).unwrap();
            assert!(!entries(&off).contains(&"st_quant_x_i8"));

            for (tile, want_mm) in I8_TILES {
                let d = tuned(
                    &base,
                    &[
                        "stacked_i8_metal:a8=1",
                        &format!("stacked_i8_metal:a8_tile={tile}"),
                    ],
                );
                for (rows, n, k, perm, dt) in [
                    (2048u64, 1024u64, 4096u64, true, DType::F32),
                    (256, 128, 256, true, DType::Bf16),
                    (137, 70, 160, false, DType::F32),
                ] {
                    let g = stacked_graph((4, n, k, k, 0, false, perm, perm, dt));
                    let p = lower(&g, 0, &[(Rows, rows)], &d).unwrap();
                    assert_eq!(
                        entries(&p),
                        ["st_quant_x_i8", want_w, want_mm],
                        "{} {rows}x{n}x{k} perm={perm} {dt:?}",
                        plat.arch
                    );
                }
            }
            // Rows below a8_min_rows fall back, lowered threshold selects a8.
            let d_def = tuned(&base, &["stacked_i8_metal:a8=1"]);
            let low = lower(&g_wide, 0, &[(Rows, 64)], &d_def).unwrap();
            assert!(!entries(&low).contains(&"st_quant_x_i8"));
            let d_low = tuned(
                &base,
                &["stacked_i8_metal:a8=1", "stacked_i8_metal:a8_min_rows=64"],
            );
            let hit = lower(&g_wide, 0, &[(Rows, 64)], &d_low).unwrap();
            assert_eq!(
                entries(&hit),
                ["st_quant_x_i8", want_w, "st_tx_nt_i8_64x64"]
            );
        }
    }
    // Swapped weights and non-tensor-ops Metal skip a8.
    let g_sw = stacked_graph((4, 128, 256, 256, 0, true, true, true, DType::F32));
    let d_sw = tuned(
        &Device::guess(&host())
            .on(g17d)
            .pinned(Pins::all(BF16_FORM))
            .with_compute(Compute::Bf16),
        &["stacked_i8_metal:a8=1"],
    );
    assert!(!entries(&lower(&g_sw, 0, &[(Rows, 256)], &d_sw).unwrap()).contains(&"st_quant_x_i8"));
    let d_m4 = tuned(
        &Device::guess(&host())
            .on(m4_pro(true))
            .pinned(Pins::all(mx))
            .with_compute(Compute::Bf16),
        &["stacked_i8_metal:a8=1"],
    );
    assert!(
        !entries(&lower(&g_wide, 0, &[(Rows, 256)], &d_m4).unwrap()).contains(&"st_quant_x_i8")
    );
}

/// Checks W8A8 INT8 Metal 4 stacked parity against CPU reference.
pub fn stacked_i8_parity() {
    use crate::testing::{gpu_runs, rounded, run_floats, trellis, tuned};
    use tessera_interp::run;
    use tessera_lower::form::{BF16_FORM, named};
    use tessera_lower::{Backend, Compute, Device, Pins, lower};
    use tessera_testkit::{Noise, cosine_f32, max_abs_diff, x_pair_of};

    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let probe = Device::guess(&settings);
    if !probe.platform.limits.tensor_ops {
        return;
    }
    let mx = named("mxfp8").unwrap();
    let mut draws = Noise(0x57a8_0001);
    let (dm, qb) = ("st_deq_mxfp8_i8", "st_quant_bf16_i8");
    let cases = [
        ([4usize, 137, 70, 160], true, mx, dm, DType::F32),
        ([4, 137, 70, 160], false, BF16_FORM, qb, DType::Bf16),
        ([4, 256, 128, 256], true, mx, dm, DType::Bf16),
        ([4, 256, 128, 256], true, BF16_FORM, qb, DType::F32),
        ([4, 256, 128, 256], false, mx, dm, DType::F32),
    ];
    for ([b, m, n, k], perm, form, want_w, dt) in cases {
        let g_cpu = stacked_graph((
            b as u64,
            n as u64,
            k as u64,
            k as u64,
            0,
            false,
            perm,
            perm,
            DType::F32,
        ));
        let g_gpu = stacked_graph((
            b as u64, n as u64, k as u64, k as u64, 0, false, perm, perm, dt,
        ));
        let w = draws.tensor(vec![b * n, k]);
        let weights = [rounded(form, &w)];
        let x_shape = if perm { vec![m, b, k] } else { vec![b, m, k] };
        let x_vals: Vec<f32> = (0..b * m * k).map(|_| draws.draw()).collect();
        let (x_cpu, x_gpu) = x_pair_of(x_shape, x_vals, dt == DType::Bf16);
        let want = run(&g_cpu, &weights, 0, std::slice::from_ref(&x_cpu)).unwrap();
        let want = want[0].floats().unwrap();

        let base = probe
            .clone()
            .pinned(Pins::all(form))
            .with_compute(Compute::Bf16);
        let p_base = lower(&g_gpu, 0, &[(Rows, m as u64)], &base).unwrap();
        let base_t = run_floats(p_base, &settings, &weights, std::slice::from_ref(&x_gpu));
        let base_f = base_t.floats().unwrap();
        let mut ref_t0: Option<Vec<f32>> = None;

        for (tile, want_mm) in I8_TILES {
            let dev = tuned(
                &base,
                &[
                    "stacked_i8_metal:a8=1",
                    &format!("stacked_i8_metal:a8_tile={tile}"),
                ],
            );
            let plan = lower(&g_gpu, 0, &[(Rows, m as u64)], &dev).unwrap();
            assert_eq!(
                trellis::entries(&plan, |_| true),
                ["st_quant_x_i8", want_w, want_mm]
            );
            let got_t = run_floats(plan, &settings, &weights, std::slice::from_ref(&x_gpu));
            let got = got_t.floats().unwrap();
            assert!(got.iter().all(|v| v.is_finite()), "{want_mm} non-finite");
            let tag = format!("{want_w}/{want_mm} {b}x{m}x{n}x{k} perm={perm} {dt:?}");
            let (d_cpu, c_cpu) = (max_abs_diff(got, want), cosine_f32(got, want));
            let (d_bf, c_bf) = (max_abs_diff(got, base_f), cosine_f32(got, base_f));
            assert!(
                d_cpu < 0.25 && c_cpu > 0.9999,
                "{tag} cpu: d={d_cpu:e} c={c_cpu}"
            );
            assert!(
                d_bf < 0.25 && c_bf > 0.9999,
                "{tag} bf16: d={d_bf:e} c={c_bf}"
            );
            if let Some(ref t0) = ref_t0 {
                assert!(max_abs_diff(got, t0) < 1e-5, "{tag} tile mismatch");
            } else {
                ref_t0 = Some(got.to_vec());
            }
        }
    }
}
