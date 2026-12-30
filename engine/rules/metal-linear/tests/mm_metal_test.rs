//! Verifies native Metal simdgroup_matrix prefill matmul across supported forms.

mod common;

use common::*;
use tessera_graph::DimName::{Hidden, Rows, Vocab};
use tessera_graph::{Act, DType, Dim, Graph, PathSeg, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Backend, Compute, Device, Limits, Pins, Plan, Platform, lower};
use tessera_metal_linear as _;
use tessera_rule_cases::testing::head_rows;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Vector, Weights};

/// Step-entry matmul with optional epilogue mode 0..=9 and scaled inputs.
fn vocab_in(max_rows: u64, k: u64, n: u64, epi: u8, act_in: bool) -> Graph {
    let model = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, k),
        Dim::fixed(Vocab, n),
    ]);
    let port = |d| Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, d], DType::F32),
    };
    let (x, r) = if matches!(epi, 4 | 8) {
        let [x, r] = model.entry(EntryKind::Step, [port(Hidden), port(Vocab)]);
        if act_in {
            (x.scale(1.0), Some(r.scale(1.0)))
        } else {
            (x, Some(r))
        }
    } else {
        let x = model.entry(EntryKind::Step, [port(Hidden)])[0].clone();
        (if act_in { x.scale(1.0) } else { x }, None)
    };
    let mut pw = vec![PathSeg::Field("w".into())];
    let w = Linear::declare(&model, &mut pw, &[Hidden.into(), Vocab.into()]);
    let mut out = x.matmul(&w);
    if matches!(epi, 1..=3) {
        let mut pb = vec![PathSeg::Field("b".into())];
        out = out.add_vector(&Vector::declare(&model, &mut pb, &[Vocab.into()]));
    }
    out = match epi {
        2 => out.act(Act::Gelu),
        3 => out.act(Act::GeluTanh),
        4 => out.add(r.as_ref().unwrap()),
        5 => out.act(Act::Silu),
        6 => {
            let r = out.act(Act::Relu);
            r.mul(&r)
        }
        7 => {
            let c = out.scale(7.0f32.recip()).act(Act::Tanh).scale(7.0);
            let r = c.act(Act::Relu);
            r.mul(&r)
        }
        8 => r.as_ref().unwrap().mul(&out.act(Act::Sigmoid)),
        9 => out.scale(0.25).act(Act::Silu),
        _ => out,
    };
    model.finish([(Role::Logits, &out)])
}

fn vocab(max_rows: u64, k: u64, n: u64, epi: u8) -> Graph {
    vocab_in(max_rows, k, n, epi, false)
}

/// Weights pinned to the form named `name`.
fn pins(name: &str) -> Pins {
    Pins {
        weights: named(name).unwrap(),
        ..Default::default()
    }
}

fn on_metal(plat: &Platform, form: &str, bf16: bool) -> Device {
    let d = Device::guess(&host()).on(plat.clone()).pinned(pins(form));
    match bf16 {
        true => d.with_compute(Compute::Bf16),
        false => d,
    }
}

fn lower_v(dev: &Device, epi: u8, m: u64, n: u64, k: u64) -> Plan {
    lower(&vocab(m.max(16), k, n, epi), 0, &[(Rows, m)], dev).unwrap()
}

#[test]
fn mm_metal_matches() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let mut draws = Noise(97);
    let forms = [
        ("f16", false, 64usize, 5e-2f32),
        ("bf16", false, 32, 0.1),
        ("fp8", false, 32, 0.4),
        ("mxfp8", true, 9, 0.4),
        ("mxfp4", true, 9, 0.5),
        ("q8_0", true, 9, 0.1),
        ("int4_g32", true, 9, 0.5),
        ("q4_0", true, 9, 0.5),
        ("rocmfp4", true, 9, 0.5),
        ("rocmfp4_fast", true, 9, 0.5),
        ("rocmfp2", true, 9, 1.0),
    ];
    let shapes = [
        (11usize, 19usize, 32usize),
        (16, 128, 64),
        (32, 64, 64),
        (37, 131, 96),
        (71, 73, 37),
        (131, 1409, 96),
    ];
    let fill = |s: Vec<usize>, d: &mut Noise| d.scaled(&s, false, 0.5);
    let xw = |m, n, k, d: &mut Noise| ([fill(vec![m, k], d)], [fill(vec![n, k], d)]);
    let check = |g: &Graph, m: usize, p: Pins, ws: &[Tensor], xs: &[Tensor]| {
        let d1 = Device::guess(&settings)
            .favoring("mm_metal")
            .pinned(p.clone());
        let p1 = lower(g, 0, &[(Rows, m as u64)], &d1).unwrap();
        assert!(
            names(&p1).contains(&"mm_metal") && p1.steps.iter().all(|s| s.rule != "map"),
            "m={m} steps={:?}",
            p1.steps.iter().map(|s| s.rule).collect::<Vec<_>>()
        );
        let got = run_floats(p1, &settings, ws, xs);
        let d0 = Device::guess(&settings).without("mm_metal").pinned(p);
        let p0 = lower(g, 0, &[(Rows, m as u64)], &d0).unwrap();
        let base = run_floats(p0, &settings, ws, xs);
        assert!(
            max_abs_diff(got.floats().unwrap(), base.floats().unwrap()) < 5e-4,
            "m={m}"
        );
        got
    };
    let has_tx = Device::guess(&settings).platform.limits.tensor_ops;
    let check_tx =
        |g: &Graph, m: usize, fname: &str, w_t: &[Tensor], x_t: &[Tensor], got: &Tensor| {
            let d_tx = Device::guess(&settings)
                .pinned(pins(fname))
                .with_compute(Compute::Bf16);
            let p_tx = lower(g, 0, &[(Rows, m as u64)], &d_tx).unwrap();
            let entries: Vec<_> = p_tx
                .steps
                .iter()
                .map(|s| s.kernel.source().entry().to_string())
                .collect();
            let tx = run_floats(p_tx, &settings, w_t, x_t);
            assert!(max_abs_diff(tx.floats().unwrap(), got.floats().unwrap()) < 5e-2);
            entries
        };
    for &(m, n, k) in &shapes {
        let g = vocab(m as u64, k as u64, n as u64, 0);
        let (x_t, w_t) = xw(m, n, k, &mut draws);
        let want = run(&g, &w_t, 0, &x_t).unwrap();
        for &(fname, block, min_m, tol) in &forms {
            if m < min_m || (block && !k.is_multiple_of(32)) {
                continue;
            }
            let got = check(&g, m, pins(fname), &w_t, &x_t);
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(diff < tol, "{fname} {m}x{n}x{k}: diff={diff} tol={tol}");
            if has_tx && fname != "bf16" && m >= 9 && k.is_multiple_of(32) {
                let entries = check_tx(&g, m, fname, &w_t, &x_t, &got);
                let pref = if m <= 16 {
                    "mm_tx16_"
                } else if m >= 64 && n >= 128 {
                    "mm_tx64_"
                } else {
                    "mm_tx32_"
                };
                assert!(
                    entries[0].starts_with(pref),
                    "{fname} {m}x{n}x{k}: {}",
                    entries[0]
                );
            }
        }
    }
    if has_tx {
        let g17d = Device::guess(&settings).platform.arch == "applegpu_g17d";
        let red = if g17d { "bm_reduce_f1" } else { "bm_reduce" };
        let m24 = if g17d {
            "mm_tx32_mx8_32"
        } else {
            "mm_tx32_mxfp8"
        };
        for (m, n, k, want) in [
            (12usize, 131usize, 2048usize, "mm_tx16_mxfp8"),
            (24, 128, 2048, m24),
        ] {
            let g = vocab(m as u64, k as u64, n as u64, 0);
            let (x_t, w_t) = xw(m, n, k, &mut draws);
            let got = check(&g, m, pins("mxfp8"), &w_t, &x_t);
            assert_eq!(check_tx(&g, m, "mxfp8", &w_t, &x_t, &got), [want, red]);
        }
        for (fname, epi, m, n, k, want_cast, want_tmm) in [
            ("mxfp8", 0u8, 2048, 512, 1024, false, "tmm_f32x_64x128"),
            ("mxfp4", 0, 2048, 512, 1024, false, "tmm_f32x_64x128"),
            ("fp8", 0, 2048, 512, 1024, false, "tmm_f32x_64x128"),
            ("q8_0", 0, 2065, 577, 2048, false, "tmm_f32x_64x128"),
            ("mxfp8", 0, 2065, 64, 1024, false, "tmm_f32x_32x64"),
            ("q8_0", 8, 2065, 577, 256, true, "tmm_bf16_32x64"),
            ("q8_0", 9, 2065, 257, 1024, false, "tmm_f32x_64x128"),
            ("q8_0", 8, 2048, 2048, 256, true, "tmm_bf16_32x64"),
            ("mxfp8", 0, 2048, 2048, 1024, true, "tmm_bf16_64x64"),
            ("bf16", 6, 129, 133, 136, false, "tmm_f32x_32x64"),
            ("bf16", 7, 129, 133, 136, false, "tmm_f32x_32x64"),
            ("bf16", 4, 513, 515, 640, false, "tmm_f32x_64x64"),
            ("bf16", 0, 3073, 1025, 1536, true, "tmm_bf16_64x128"),
            ("bf16", 4, 3073, 1025, 1536, true, "tmm_bf16_64x128"),
        ] {
            let g = vocab(m as u64, k as u64, n as u64, epi);
            let mut xs = vec![fill(vec![m, k], &mut draws)];
            if matches!(epi, 4 | 8) {
                xs.push(fill(vec![m, n], &mut draws));
            }
            let ws = [fill(vec![n, k], &mut draws)];
            let d_base = Device::guess(&settings).pinned(pins(fname));
            let base = if epi == 0 && fname != "bf16" {
                check(&g, m, pins(fname), &ws, &xs)
            } else {
                let d = d_base.clone().without("tensor_mm_metal");
                let p0 = lower(&g, 0, &[(Rows, m as u64)], &d).unwrap();
                run_floats(p0, &settings, &ws, &xs)
            };
            let mut want: Vec<String> = want_cast
                .then(|| "tmm_cast_bf16".into())
                .into_iter()
                .collect();
            if fname != "bf16" {
                want.push(format!("mm_dequant_{}_bf16", fname.trim_end_matches("_0")));
            }
            want.push(want_tmm.into());
            let d_tx = d_base
                .with_compute(Compute::Bf16)
                .favoring("tensor_mm_metal");
            let p_tx = lower(&g, 0, &[(Rows, m as u64)], &d_tx).unwrap();
            assert_eq!(
                entries(&p_tx),
                want.iter().map(String::as_str).collect::<Vec<_>>()
            );
            let gf = run_floats(p_tx, &settings, &ws, &xs);
            assert!(
                gf.floats().unwrap().iter().all(|v| v.is_finite())
                    && max_abs_diff(gf.floats().unwrap(), base.floats().unwrap()) < 0.15
            );
        }
        // Batch invariance (m=64 vs m=129) on f32x and cast+bf16.
        let tmm_dev = Device::guess(&settings)
            .pinned(pins("bf16"))
            .with_compute(Compute::Bf16)
            .favoring("tensor_mm_metal");
        let ws = [fill(vec![133, 136], &mut draws)];
        for epi in [9u8, 8] {
            let g = vocab(256, 136, 133, epi);
            let mut x2 = vec![fill(vec![129, 136], &mut draws)];
            if epi == 8 {
                x2.push(fill(vec![129, 133], &mut draws));
            }
            let x1 = head_rows(&x2, 64);
            let run_m = |m, xs: &[Tensor]| {
                let plan = lower(&g, 0, &[(Rows, m)], &tmm_dev).unwrap();
                run_floats(plan, &settings, &ws, xs)
            };
            let (y1, y2) = (run_m(64, &x1), run_m(129, &x2));
            assert_eq!(
                max_abs_diff(&y2.floats().unwrap()[..64 * 133], y1.floats().unwrap()),
                0.0
            );
        }
    }
    let w_pin = |f: &str| Pins::default().pin("w", named(f).unwrap());
    for (m, n, k, p) in [
        (64, 64, 64, pins("bf16")),
        (37, 73, 37, w_pin("bf16")),
        (16, 64, 64, w_pin("int4_g32")),
        (16, 64, 64, w_pin("mxfp4")),
    ] {
        for epi in 1u8..=7 {
            if epi >= 6 && p.weights.name() == "int4_g32" {
                continue;
            }
            let g = vocab(m as u64, k as u64, n as u64, epi);
            let mut xs = vec![fill(vec![m, k], &mut draws)];
            if epi == 4 {
                xs.push(fill(vec![m, n], &mut draws));
            }
            let mut ws = vec![fill(vec![n, k], &mut draws)];
            if matches!(epi, 1..=3) {
                ws.push(fill(vec![n], &mut draws));
            }
            check(&g, m, p.clone(), &ws, &xs);
        }
    }
    let (f16, bf16) = (named("f16").unwrap(), named("bf16").unwrap());
    let (p_x, p_bf) = (w_pin("f16").activations(f16), w_pin("bf16"));
    let (p_xy, p_bx) = (p_x.clone().outputs(f16), p_bf.clone().activations(bf16));
    let (p_by, bxy) = (p_bf.clone().outputs(bf16), p_bx.clone().outputs(bf16));
    let io_cases = [
        (false, 0u8, [71usize, 73, 64], true, &p_xy, "mm64_f16_xy16"),
        (false, 1, [64, 64, 37], true, &p_xy, "mm64_f16_xy16_tail"),
        (false, 4, [64, 64, 64], true, &p_xy, "mm64_f16_xy16"),
        (false, 5, [64, 64, 64], true, &p_xy, "mm64_f16_xy16"),
        (false, 0, [64, 64, 64], true, &p_x, "mm64_f16_x16"),
        (false, 0, [64, 64, 64], false, &p_xy, "mm64_f16_y16"),
        (true, 0, [64, 64, 64], false, &p_bf, "mm64_bf16_h16"),
        (true, 0, [71, 73, 64], true, &bxy, "mm64_bf16_h16_xybf"),
        (true, 1, [64, 64, 37], true, &bxy, "mm64_bf16_h16_xybf_tail"),
        (true, 4, [64, 64, 64], true, &bxy, "mm64_bf16_h16_xybf"),
        (true, 5, [64, 64, 64], true, &bxy, "mm64_bf16_h16_xybf"),
        (true, 0, [64, 64, 64], true, &p_bx, "mm64_bf16_h16_xbf"),
        (true, 0, [64, 64, 64], false, &p_by, "mm64_bf16_h16_ybf"),
    ];
    for (bf, epi, [m, n, k], act, p_io, want_e) in io_cases {
        let g = vocab_in(m as u64, k as u64, n as u64, epi, act);
        let dev = if bf {
            Device::guess(&settings).with_compute(tessera_lower::Compute::Bf16)
        } else {
            Device::guess(&settings).favoring("mm_metal")
        }
        .pinned(p_io.clone());
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        let Some(mm) = plan.steps.iter().find(|s| s.rule == "mm_metal") else {
            assert!(bf);
            continue;
        };
        assert_eq!(mm.kernel.source().entry(), want_e);
        let (mut xs, mut ws) = (
            vec![fill(vec![m, k], &mut draws)],
            vec![fill(vec![n, k], &mut draws)],
        );
        if epi == 4 {
            xs.push(fill(vec![m, n], &mut draws));
        } else if epi == 1 {
            ws.push(fill(vec![n], &mut draws));
        }
        let want = run(&g, &ws, 0, &xs).unwrap();
        let got = run_floats(plan, &settings, &ws, &xs);
        assert!(max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap()) < 6e-2);
    }
    let mut draws = Noise(0x5a37);
    if Device::guess(&settings).platform.arch == "applegpu_g17d" {
        let base = Device::guess(&settings)
            .pinned(pins("mxfp8"))
            .with_compute(Compute::Bf16);
        let d_ref = tuned(&base, &["mm_metal:tx_mx8_pipe=1"]);
        let mut run_mx = |n: usize, k: usize, dev: &Device, rows: &[(usize, bool, &str)], tol| {
            let g = vocab(96, k as u64, n as u64, 0);
            let w = [draws.scaled(&[n, k], false, 0.25)];
            for &(m, cast, want_e) in rows {
                let x = [draws.scaled(&[m, k], false, 0.25)];
                let p = lower(&g, 0, &[(Rows, m as u64)], dev).unwrap();
                let es = entries(&p);
                assert_eq!(es.get(usize::from(cast)), Some(&want_e), "m={m} {es:?}");
                assert!(!cast || es[0] == "mm_cast_bf16_pad", "m={m}");
                let got = run_floats(p, &settings, &w, &x);
                let pr = lower(&g, 0, &[(Rows, m as u64)], &d_ref).unwrap();
                let want = run_floats(pr, &settings, &w, &x);
                let gf = got.floats().unwrap();
                let diff = max_abs_diff(gf, want.floats().unwrap());
                assert!(gf.iter().all(|v| v.is_finite()) && diff < tol, "m={m}");
            }
        };
        let mx_rows = [
            (8, false, "mm_tx8_mx8_32_b64s"),
            (12, false, "mm_tx16_mx8_64_b32s"),
            (16, false, "mm_tx16_mx8_64_b32s"),
            (20, false, "mm_tx24_mx8_32_b64s"),
            (32, true, "mm_tx32_mx8_64_b32"),
            (40, true, "mm_tx40_mx8_64_b32"),
            (48, true, "mm_tx48_mx8_64_b32"),
            (64, true, "mm_tx64_mx8_64_b32"),
            (72, true, "mm_tx80_mx8_32_b64"),
            (80, true, "mm_tx80_mx8_32_b64"),
            (96, true, "mm_tx96_mx8_32_b64"),
        ];
        run_mx(1027, 1024, &base, &mx_rows, 5e-2);
        let d4 = tuned(&base.favoring("mm_metal"), &["mm_metal:tx_splits=1"]);
        let mx4 = [
            (40, true, "mm_tx40_mx8_64_b32_4sg"),
            (48, true, "mm_tx48_mx8_64_b32_4sg"),
        ];
        run_mx(515, 2560, &d4, &mx4, 6e-2);
    }
    // A NaN with a full payload stays NaN in bf16.
    let g = vocab(64, 64, 64, 4);
    let dev = Device::guess(&settings).with_compute(tessera_lower::Compute::Bf16);
    let plan = lower(&g, 0, &[(Rows, 64)], &dev.pinned(p_by)).unwrap();
    if plan.steps[0].kernel.source().entry() == "mm64_bf16_h16_ybf" {
        let mut r = vec![0.5f32; 64 * 64];
        r[0] = f32::from_bits(0x7FFF_FFFF);
        let xs = [fill(vec![64, 64], &mut draws), Tensor::f32(vec![64, 64], r)];
        let got = run_floats(plan, &settings, &[fill(vec![64, 64], &mut draws)], &xs);
        assert!(got.floats().unwrap()[0].is_nan());
    }
}

#[test]
fn small_tile_select() {
    let at = |plat: &Platform, bf16| lower_v(&on_metal(plat, "bf16", bf16), 0, 64, 1024, 2304);
    let m4 = m4_pro(false);
    // BF16 wins exact mode and yields under Bf16 compute.
    assert_eq!(at(&m4, false).steps[0].rule, "mm_metal");
    let mut bf_plat = Platform {
        limits: Limits {
            msl_bfloat: true,
            ..Limits::assumed()
        },
        ..m4
    };
    assert_eq!(at(&bf_plat, true).steps[0].rule, "tiled_metal");
    bf_plat.arch = "applegpu_g14".into();
    let g14 = at(&bf_plat, true);
    assert_eq!(g14.steps[0].kernel.source().entry(), "mm64_bf16_h16");
    // Metal 4 tensor_ops selection under Compute::Bf16, fallback under Exact.
    let tx_p = m5_bf16();
    let d_mx8 = on_metal(&tx_p, "mxfp8", true);
    for (m, n, want) in [
        (12u64, 2048u64, "mm_tx16_mxfp8"),
        (24, 2048, "mm_tx32_mxfp8"),
        (64, 4096, "mm_tx64_mxfp8"),
        (2048, 2048, "tmm_cast_bf16"),
    ] {
        let p = lower_v(&d_mx8, 0, m, n, 2048);
        assert_eq!(p.steps[0].kernel.source().entry(), want, "m={m}");
        assert!(p.steps[0].kernel.needs().tensor_ops, "m={m}");
        if m == 2048 {
            assert_eq!(
                entries(&p),
                ["tmm_cast_bf16", "mm_dequant_mxfp8_bf16", "tmm_bf16_64x64"]
            );
        }
    }
    let p_ex = lower_v(&on_metal(&tx_p, "mxfp8", false), 0, 256, 2048, 2048);
    assert_eq!(p_ex.steps[0].kernel.source().entry(), "mm64_mxfp8");
    // Clamped ReLU^2 fuses on Metal dense rules.
    let d_mx4 = on_metal(&tx_p, "mxfp4", true);
    for (m, want) in [
        (12u64, "mm_tx16_mxfp4"),
        (32, "mm_tx32_mxfp4"),
        (2048, "tmm_cast_bf16"),
    ] {
        let p = lower_v(&d_mx4, 7, m, 2048, 2048);
        assert!(!names(&p).contains(&"map"), "m={m} steps={:?}", names(&p));
        assert_eq!(p.steps[0].kernel.source().entry(), want, "m={m}");
    }
    let d_bf = on_metal(&tx_p, "bf16", true);
    for m in [8u64, 64] {
        let rs = rules(&lower_v(&d_bf, 7, m, 2048, 2048));
        assert!(!rs.contains(&"map") && (m != 64 || rs.contains(&"tensor_mm_metal")));
    }
}

fn m5_bf16() -> Platform {
    let mut p = m5_max();
    p.limits.msl_bfloat = true;
    p
}

fn g17d_plat(base: &Platform) -> Platform {
    Platform {
        arch: "applegpu_g17d".into(),
        name: "Apple M5 Ultra".into(),
        units: 80,
        bandwidth: 1228e9,
        ..base.clone()
    }
}

#[test]
fn tmm_shared_cast_tiles() {
    let tx_p = m5_bf16();
    let dev = on_metal(&tx_p, "bf16", true);
    let shared_g = |max_r, k, n0, n1| {
        let sm = tessera_graph::DimName::named("Small");
        let dims = vec![
            Dim::bounded(Rows, max_r),
            Dim::fixed(Hidden, k),
            Dim::fixed(Vocab, n0),
            Dim::fixed(sm, n1),
        ];
        let m = Model::new(dims);
        let p = Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        };
        let x = m.entry(EntryKind::Step, [p])[0].clone();
        let mm = |s: &str, d: tessera_graph::DimName| {
            let mut path = vec![PathSeg::Field(s.into())];
            x.matmul(&Linear::declare(&m, &mut path, &[Hidden.into(), d.into()]))
        };
        let (y0, y1) = if n1 != n0 {
            (
                mm("w0", Vocab).add(&mm("w1", Vocab)),
                mm("w2", sm).add(&mm("w3", sm)),
            )
        } else {
            (mm("w0", Vocab), mm("w1", Vocab))
        };
        m.finish([(Role::Logits, &y0), (Role::Tokens, &y1)])
    };
    // Sibling BF16 projections sharing `x` reuse one `tmm_cast_bf16` step.
    let plan = lower(&shared_g(2048, 3072, 1536, 1536), 0, &[(Rows, 512)], &dev).unwrap();
    let c0 = plan.steps[0].write;
    let want = vec!["tmm_cast_bf16", "tmm_bf16_32x64", "tmm_bf16_32x64"];
    assert_eq!(
        (entries(&plan), grid(&plan.steps[0])),
        (want, (384, 1, 128))
    );
    assert_eq!((plan.steps[1].reads[0], plan.steps[2].reads[0]), (c0, c0));
    // Narrow N=32 sibling shares the cast.
    let g17 = on_metal(&g17d_plat(&tx_p), "bf16", true);
    let np = lower(&shared_g(8192, 2048, 2048, 32), 0, &[(Rows, 8192)], &g17).unwrap();
    let ne = entries(&np);
    assert!(ne.iter().filter(|&&e| e == "tmm_cast_bf16").count() == 1);
    assert!(!rules(&np).contains(&"tiled_metal"), "{ne:?}");
    // Tile selection covers 64x128, 64x64, and 32x64.
    let fav_dev = dev.clone().favoring("tensor_mm_metal");
    let cast = "tmm_cast_bf16";
    let cases: [(u64, u64, u64, bool, &[&str]); 7] = [
        (8192, 2048, 4096, false, &[cast, "tmm_bf16_64x128"]),
        (2048, 2048, 256, false, &[cast, "tmm_bf16_64x64"]),
        (2048, 1536, 64, false, &["tmm_f32x_64x128"]),
        (512, 2048, 2048, false, &[cast, "tmm_bf16_32x64"]),
        (2048, 256, 2048, false, &["tmm_f32x_64x128"]),
        (512, 512, 2048, true, &["tmm_f32x_64x64"]),
        (512, 256, 256, true, &["tmm_f32x_32x64"]),
    ];
    for (m, n, k, fav, want) in cases {
        assert_eq!(
            entries(&lower_v(if fav { &fav_dev } else { &dev }, 0, m, n, k)),
            want,
            "{m}x{n}x{k}"
        );
    }
}

#[test]
fn tx_g17d_split_schedule() {
    let m5s = m5_bf16();
    let mut pre_g17 = m5s.clone();
    (pre_g17.arch, pre_g17.name) = ("applegpu_g16s".into(), "Apple M4 Max".into());
    let g17d = g17d_plat(&m5s);
    let ls = |plat: &Platform, m: u64, n: u64, k: u64, specs: &[&str]| {
        let p = lower_v(&tuned(&on_metal(plat, "mxfp8", true), specs), 0, m, n, k);
        let cast = usize::from(p.steps[0].kernel.source().entry() == "mm_cast_bf16_pad");
        let s = &p.steps[cast];
        let ((a, d, th), e) = (grid(s), s.kernel.source().entry().to_string());
        let (sm, steps) = (s.kernel.needs().group_bytes, p.steps.len());
        (e, a, d, th, sm, steps, cast)
    };
    // Pre-g17 keeps legacy tx_split_goal=240 and tx_split_min_k=2048 defaults.
    let pre_dev = Device::guess(&host())
        .on(pre_g17.clone())
        .with_compute(Compute::Bf16)
        .favoring("mm_metal")
        .pinned(pins("mxfp8").activations(named("bf16").unwrap()));
    for (n, k, want_a) in [(7680u64, 5632u64, 240usize), (5632, 1536, 176)] {
        let p = lower(&vocab_in(16, k, n, 0, true), 0, &[(Rows, 16)], &pre_dev).unwrap();
        let s = p.steps.iter().find(|s| s.rule == "mm_metal").unwrap();
        let ((a, d, _), smem) = (grid(s), s.kernel.needs().group_bytes);
        assert_eq!(
            (s.kernel.source().entry(), a, d, smem),
            ("mm_tx16_xbf_mxfp8", want_a, 1, 5632)
        );
        assert!(entries(&p).iter().all(|e| !e.starts_with("bm_reduce")));
    }
    // M5 Max (applegpu_g17s, 40u) scales g17+ split-K by units.
    for (n, k, want_a, want_s) in [(7680u64, 5632u64, 240usize, 3usize), (5632, 1536, 176, 3)] {
        let (e, a, d, _, smem, steps, _) = ls(&m5s, 16, n, k, &[]);
        assert_eq!(
            (e.as_str(), a, d, smem, steps),
            ("mm_tx16_mxfp8", want_a, want_s, 5632, 2)
        );
    }
    // Raised tx_split_max_floats lifts cap on wide M=64 shapes.
    let (e64, a64, d64, _, _, s64, _) = ls(&g17d, 64, 10240, 5632, &["mm_metal:tx_mx8_opt=0"]);
    assert_eq!((e64.as_str(), a64, d64, s64), ("mm_tx64_mxfp8", 80, 7, 2));
    // applegpu_g17d uses fused stage-A at M=9..=16 and 384/1024 split-K goals.
    let b16 = "mm_tx16_mx8_64_b32s";
    for ([m, n, k], [wa, ws]) in [
        ([16u64, 1536, 5632], [24usize, 16]),
        ([16, 2560, 5632], [40, 10]),
        ([16, 5120, 5632], [80, 5]),
        ([16, 5632, 5632], [88, 5]),
        ([16, 7680, 5632], [120, 4]),
        ([16, 8192, 5632], [128, 3]),
        ([16, 15360, 5632], [240, 2]),
        ([16, 16384, 1536], [256, 1]),
        ([16, 22528, 5632], [352, 2]),
        ([16, 5632, 1536], [88, 5]),
        ([16, 5632, 2560], [88, 5]),
        ([16, 5632, 8192], [88, 5]),
        ([16, 5120, 32768], [80, 13]),
        ([16, 262144, 5632], [4096, 1]),
    ] {
        let (e, a, d, th, smem, steps, cast) = ls(&g17d, m, n, k, &[]);
        assert_eq!(
            (e.as_str(), a, d, th, smem, steps, cast),
            (b16, wa, ws, 128, 5120, usize::from(ws > 1) + 1, 0),
            "{m}x{n}x{k}"
        );
    }
    // g17d defaults to pipe=2 for 8..=96 rows.
    let (b8, b24, b24s) = (
        "mm_tx8_mx8_32_b64s",
        "mm_tx24_mx8_64_b32",
        "mm_tx24_mx8_32_b64s",
    );
    let (b32, b40, b48, b64) = (
        "mm_tx32_mx8_64_b32",
        "mm_tx40_mx8_64_b32",
        "mm_tx48_mx8_64_b32",
        "mm_tx64_mx8_64_b32",
    );
    let (b40_32, b48_32) = ("mm_tx40_mx8_32_b64", "mm_tx48_mx8_32_b64");
    let (b40_4, b48_4) = ("mm_tx40_mx8_64_b32_4sg", "mm_tx48_mx8_64_b32_4sg");
    let (b80, b96) = ("mm_tx80_mx8_32_b64", "mm_tx96_mx8_32_b64");
    let (tx64, mx64_32) = ("mm_tx64_mxfp8", "mm_tx64_mx8_32");
    let mx8: &[([u64; 3], i8, &str, [usize; 5])] = &[
        ([8, 4096, 5120], -1, b8, [128, 4, 128, 11520, 0]),
        ([24, 1536, 5120], -1, b24s, [48, 8, 128, 14336, 0]),
        ([24, 7680, 5632], -1, b24, [120, 4, 128, 10240, 1]),
        ([40, 5120, 8192], -1, b40, [80, 5, 128, 8192, 1]),
        ([40, 32768, 1280], -1, b40_32, [1024, 1, 64, 8192, 1]),
        ([40, 25600, 6144], -1, b40_4, [400, 1, 128, 10240, 1]),
        ([48, 7680, 5632], -1, b48, [120, 4, 128, 8192, 1]),
        ([48, 32768, 1280], -1, b48_32, [1024, 1, 64, 8192, 1]),
        ([48, 25600, 6144], -1, b48_4, [400, 1, 128, 10240, 1]),
        ([48, 1280, 5120], -1, b48, [20, 16, 128, 8192, 1]),
        ([56, 576, 5120], -1, b32, [18, 16, 128, 10240, 1]),
        ([56, 4096, 5120], -1, b64, [64, 5, 128, 10240, 1]),
        ([64, 4096, 5120], -1, b64, [64, 5, 128, 10240, 1]),
        ([72, 4096, 5120], -1, b80, [128, 3, 128, 8192, 1]),
        ([72, 8192, 5120], -1, b80, [256, 2, 128, 8192, 1]),
        ([80, 4096, 5120], -1, b80, [128, 3, 128, 8192, 1]),
        ([96, 4096, 5120], -1, b96, [128, 3, 128, 8192, 1]),
        ([96, 5120, 8192], -1, b96, [160, 3, 128, 8192, 1]),
        ([96, 1280, 5120], -1, b96, [40, 10, 128, 8192, 1]),
        ([48, 5120, 8192], 2, tx64, [40, 13, 256, 10752, 0]),
        ([48, 7680, 5632], 0, tx64, [60, 9, 256, 10752, 0]),
        ([64, 1280, 5120], 2, mx64_32, [40, 10, 128, 9216, 0]),
    ];
    for &([m, n, k], opt, we, [wa, ws, wth, wsm, wc]) in mx8 {
        let s = (opt >= 0).then(|| format!("mm_metal:tx_mx8_opt={opt}"));
        let specs: Vec<&str> = s.as_deref().into_iter().collect();
        let (e, a, d, th, smem, steps, cast) = ls(&g17d, m, n, k, &specs);
        assert_eq!(
            (e.as_str(), a, d, th, smem, steps, cast),
            (we, wa, ws, wth, wsm, usize::from(ws > 1) + 1 + wc, wc),
            "{m}x{n}x{k} opt={opt}"
        );
    }
    // Verify low-M NAX, pipe=1 fallback, M=256, and pre-g17 paths.
    let g17d_mx = on_metal(&g17d, "mxfp8", true);
    let g17d_p1 = tuned(&g17d_mx, &["mm_metal:tx_mx8_pipe=1"]);
    let g17d_m8 = tuned(&g17d_mx, &["mm_metal:tx_mx8_min_rows=8"]);
    let m5_mx = on_metal(&m5s, "mxfp8", true);
    let pre_mx = on_metal(&pre_g17, "mxfp8", true);
    for (dev, m, n, want) in [
        (&g17d_mx, 5u64, 4096u64, "bm_mxfp8_m5"),
        (&g17d_mx, 6, 4096, "mm_tx8_mx8_32_b64s"),
        (&g17d_mx, 7, 4096, "mm_tx8_mx8_32_b64s"),
        (&g17d_m8, 7, 4096, "bm_mxfp8_m7"),
        (&g17d_p1, 8, 8192, "bm_mxfp8_m8"),
        (&g17d_mx, 256, 4096, "tmm_cast_bf16"),
        (&m5_mx, 8, 4096, "bm_mxfp8_m8"),
        (&pre_mx, 8, 4096, "bm_mxfp8_m8_c4"),
    ] {
        assert_eq!(entries(&lower_v(dev, 0, m, n, 5120))[0], want);
    }
    // Fused posts and lower tx_mx8_pipe values keep the prior kernels.
    let (p0, p1) = ("mm_metal:tx_mx8_pipe=0", "mm_metal:tx_mx8_pipe=1");
    for (epi, n, k, specs, want) in [
        (0u8, 7680u64, 5632u64, &[p0][..], "mm_tx48_mx8_128_rp"),
        (0, 1280, 5120, &[p0], "mm_tx48_mx8_32"),
        (0, 7680, 5632, &[p1], "mm_tx48_mx8_128_pf"),
        (0, 1280, 5120, &[p1], "mm_tx48_mx8_32_pf"),
        (7, 32768, 1280, &[], "mm_tx48_mx8_128_rp"),
    ] {
        let dev = tuned(&on_metal(&g17d, "mxfp8", true), specs);
        assert_eq!(entries(&lower_v(&dev, epi, 48, n, k))[0], want);
    }
    // Explicit knob overrides still take precedence on applegpu_g17d.
    for (n, k, spec, want) in [
        (7680u64, 5632u64, "mm_metal:tx_split_goal=960", (120, 8)),
        (5632, 1536, "mm_metal:tx_split_min_k=2048", (88, 1)),
    ] {
        let (_, a, d, _, _, _, _) = ls(&g17d, 16, n, k, &[spec]);
        assert_eq!((a, d), want, "{spec}");
    }
    // q8_0 keeps split-K and fuses quantized prefill posts.
    let q8 = on_metal(&g17d, "q8_0", true);
    for (m, n, k, e, a, d, s) in [
        (16, 1024, 1024, "mm_tx16_q8_0", 32, 1, 1),
        (16, 5632, 1536, "mm_tx16_q8_0", 176, 1, 1),
        (16, 2048, 2048, "mm_tx16_q8_0", 64, 4, 2),
        (48, 7680, 5632, "mm_tx64_q8_0", 60, 2, 2),
        (64, 4096, 2048, "mm_tx64_q8_0", 32, 4, 2),
    ] {
        let p = lower_v(&q8, 0, m, n, k);
        let (ga, gd, _) = grid(&p.steps[0]);
        assert_eq!((entries(&p)[0], ga, gd, p.steps.len()), (e, a, d, s));
    }
    let cases: &[(u8, u64, u64, u64, bool, &str)] = &[
        (0, 8192, 8192, 2048, true, "tmm_bf16_64x64"),
        (0, 8192, 2048, 4096, true, "tmm_bf16_64x128"),
        (0, 4096, 256, 8192, false, "tmm_f32x_64x128"),
        (0, 8192, 256, 8192, false, "tmm_f32x_64x128"),
        (0, 8192, 256, 2048, false, "tmm_f32x_64x128"),
        (8, 8192, 8192, 256, true, "tmm_bf16_32x64"),
        (8, 8192, 2048, 512, true, "tmm_bf16_32x64"),
        (9, 2048, 256, 8192, false, "tmm_f32x_64x128"),
        (9, 8192, 256, 8192, false, "tmm_f32x_64x128"),
    ];
    for plat in [&g17d, &m5s] {
        for (form, deq) in [
            ("q8_0", "mm_dequant_q8_bf16"),
            ("mxfp8", "mm_dequant_mxfp8_bf16"),
        ] {
            let dev = on_metal(plat, form, true);
            for &(epi, m, n, k, cast, want) in cases {
                let exp: &[&str] = if cast {
                    &["tmm_cast_bf16", deq, want]
                } else {
                    &[deq, want]
                };
                assert_eq!(entries(&lower_v(&dev, epi, m, n, k)), exp);
            }
            for m in [1, 4, 8] {
                let rs = rules(&lower_v(&dev, 8, m, 8192, 256));
                assert!(!rs.contains(&"mm_metal") && !rs.contains(&"tensor_mm_metal"));
            }
        }
    }
    // Exact compute and non-tensor-ops Metal keep legacy q8_0 selection.
    let mut no_tx = g17d.clone();
    no_tx.limits.tensor_ops = false;
    for dev in [
        on_metal(&g17d, "q8_0", false),
        on_metal(&no_tx, "q8_0", true),
        on_metal(&m4_pro(false), "q8_0", true),
    ] {
        for (m, n, k, want) in [
            (16, 2048, 2048, "mm16_q8_0"),
            (64, 512, 2048, "mm64_q8_0"),
            (2048, 4096, 2048, "mm64_q8_0"),
        ] {
            assert_eq!(entries(&lower_v(&dev, 0, m, n, k))[0], want);
        }
        for (e, m, n, k) in [(8, 8192, 8192, 256), (9, 8192, 256, 8192)] {
            assert!(!rules(&lower_v(&dev, e, m, n, k)).contains(&"tensor_mm_metal"));
        }
    }
}

#[test]
fn tmm_i8_select() {
    let m5 = m5_bf16();
    let g17d = g17d_plat(&m5);
    for plat in [&m5, &g17d] {
        let d_bf = tuned(&on_metal(plat, "bf16", true), &["tensor_mm_metal:a8=1"]);
        let d_mx = tuned(&on_metal(plat, "mxfp8", true), &["tensor_mm_metal:a8=1"]);
        // BF16 or MXFP8 weights, epilogue, shape and int8 tile.
        for (bf, epi, m, n, k, tile) in [
            (true, 4u8, 2060u64, 260u64, 1024u64, "tmm_i8_64x64"),
            (false, 0, 512, 512, 1024, "tmm_i8_64x64"),
            (false, 0, 8192, 2048, 2048, "tmm_i8_128x64"),
            (true, 0, 8192, 4096, 1536, "tmm_i8_128x64"),
            (true, 0, 8192, 576, 2048, "tmm_i8_128x64"),
        ] {
            let (dev, wq) = match bf {
                true => (&d_bf, "tmm_quant_bf16_i8"),
                false => (&d_mx, "tmm_deq_mxfp8_i8"),
            };
            let got = entries(&lower_v(dev, epi, m, n, k));
            let want = ["tmm_quant_x_i8", wq, tile];
            assert_eq!(got, want, "{} {m}x{n}x{k}", plat.arch);
        }
        let d_64 = tuned(&d_bf, &["tensor_mm_metal:tile_mode=1"]);
        assert_eq!(
            entries(&lower_v(&d_64, 0, 8192, 4096, 1536)),
            ["tmm_quant_x_i8", "tmm_quant_bf16_i8", "tmm_i8_64x64"]
        );
        // Narrow N below a8_min_n skips int8 and stays on f32x/bf16.
        let narrow = entries(&lower_v(&d_bf, 0, 8192, 16, 2048));
        assert!(!narrow.contains(&"tmm_quant_x_i8"), "{narrow:?}");
    }
}
#[test]
fn mm_tx_bf16_parity() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let dev_base = Device::guess(&settings);
    if !dev_base.platform.limits.tensor_ops || !dev_base.platform.limits.msl_bfloat {
        return;
    }
    let (bf16, mut draws) = (named("bf16").unwrap(), Noise(313));
    let mut fill = |s: Vec<usize>, sc: f32| draws.scaled(&s, false, sc);
    // io bits: 1=x_bf, 2=y_bf, 4=reduce.
    type BfCase<'a> = (&'a str, u8, (usize, usize, usize), u8, &'a str, f32);
    let cases: &[BfCase<'_>] = &[
        ("mxfp8", 0, (11, 19, 64), 1, "mm_tx16_xbf_mxfp8", 0.4),
        ("mxfp8", 0, (11, 19, 64), 2, "mm_tx16_mxfp8", 0.4),
        ("mxfp8", 0, (11, 19, 64), 3, "mm_tx16_xbf_mxfp8", 0.4),
        ("mxfp4", 6, (37, 131, 96), 3, "mm_tx32_xbf_mxfp4", 0.8),
        ("mxfp4", 7, (37, 131, 96), 3, "mm_tx32_xbf_mxfp4", 0.8),
        ("q8_0", 0, (64, 128, 64), 3, "mm_tx32_xbf_q8_0", 0.2),
        (
            "int4_g32",
            0,
            (131, 1409, 96),
            3,
            "mm_tx64_xbf_int4_g32",
            0.8,
        ),
        ("fp8", 0, (32, 64, 64), 3, "mm_tx32_xbf_fp8", 0.4),
        ("mxfp8", 0, (12, 131, 2048), 7, "mm_tx16_xbf_mxfp8", 0.3),
        ("mxfp4", 7, (12, 131, 2048), 7, "mm_tx16_xbf_mxfp4", 0.5),
    ];
    for &(fname, epi, (m, n, k), io, entry, tol) in cases {
        let (x_bf, y_bf) = ((io & 1) != 0, (io & 2) != 0);
        let g = vocab_in(m as u64, k as u64, n as u64, epi, x_bf);
        let sc = if k > 256 { 0.15 } else { 0.4 };
        let (x, w) = (fill(vec![m, k], sc), fill(vec![n, k], sc));
        let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
        let mut p = pins(fname);
        if x_bf {
            p = p.activations(bf16);
        }
        if y_bf {
            p = p.outputs(bf16);
        }
        let dev = dev_base
            .clone()
            .with_compute(Compute::Bf16)
            .favoring("mm_metal")
            .pinned(p);
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        let got_e = entries(&plan);
        assert!(
            got_e.contains(&entry)
                && ((io & 4) == 0 || got_e.iter().any(|e| e.starts_with("bm_reduce")))
        );
        let want_steps = usize::from(x_bf) + 1 + usize::from((io & 4) != 0);
        assert_eq!(plan.steps.len(), want_steps, "{fname}: {:?}", rules(&plan));
        let got = run_floats(plan, &settings, &[w], &[x]);
        let gf = got.floats().unwrap();
        let diff = max_abs_diff(gf, want[0].floats().unwrap());
        assert!(
            gf.iter().all(|v| v.is_finite()) && diff < tol,
            "{fname} {m}x{n}x{k}: {diff}"
        );
    }
}

#[test]
fn int4_g17d_select() {
    let g17d = g17d_plat(&m5_bf16());
    let dev = on_metal(&g17d, "int4_g32", true);
    let (n, c, cp) = (129_280u64, "mm_int4_cast_bf16", "mm_int4_cast_pad");
    // Head M=5..8 uses bm_c2, M=15..40 BK=32 NAX, K<=512 nax8.
    let head: &[(u64, u64, &[&str], usize, usize)] = &[
        (5, 5120, &["bm_int4_g32_mx_m5"], 16160, 0),
        (8, 5120, &["bm_int4_g32_mx_m8"], 16160, 0),
        (15, 5120, &[c, "mm_int4_nax16"], 2020, 10_240),
        (20, 5120, &[c, "mm_int4_nax32"], 2020, 10_240),
        (35, 5120, &[c, "mm_int4_nax48"], 2020, 10_240),
        (40, 5120, &[c, "mm_int4_nax48"], 2020, 10_240),
        (4, 256, &["mm_int4_nax8"], 2020, 11_520),
        (8, 256, &["mm_int4_nax8"], 2020, 11_520),
    ];
    for &(m, k, want, ga, sm) in head {
        let p = lower_v(&dev, 0, m, n, k);
        let mm = p.steps.last().unwrap();
        let got = (entries(&p), mm.kernel.needs().group_bytes, grid(mm));
        assert_eq!(got, (want.to_vec(), sm, (ga, 1, 128)), "{m}x{n}x{k}");
    }
    // Knobs switch int4_nax=2/0 and mx_cols=4 while M=5 avoids nax16_b64.
    let (n2, n0, c4) = (
        "mm_metal:int4_nax=2",
        "mm_metal:int4_nax=0",
        "block_metal:mx_cols=4",
    );
    let knobs: &[(&str, u64, &[&str])] = &[
        (n2, 5, &["bm_int4_g32_mx_m5"]),
        (n2, 15, &[cp, "mm_int4_nax16_b64"]),
        (n2, 40, &[c, "mm_int4_nax40_b64"]),
        (c4, 5, &["bm_int4_g32_mx_m5_c4"]),
        (n0, 5, &["bm_int4_g32_mx_m5"]),
        (n0, 40, &["mm_tx64_int4_g32"]),
    ];
    for &(spec, m, want) in knobs {
        let d = tuned(&dev, &[spec]);
        assert_eq!(entries(&lower_v(&d, 0, m, n, 5120)), want, "{spec} m={m}");
    }
    // Exact compute avoids split-K explosion on wide vocab with bm_c2.
    let ex = on_metal(&g17d, "int4_g32", false);
    for (m, k, want) in [
        (5, 5120, "bm_int4_g32_mx_m5"),
        (8, 256, "bm_int4_g32_mx_m8"),
    ] {
        let p = lower_v(&ex, 0, m, n, k);
        assert_eq!(
            (entries(&p), grid(&p.steps[0])),
            (vec![want], (16160, 1, 128))
        );
    }
    // Tiny shapes stay on single-launch mm_tx.
    for (m, tn, k, want) in [
        (11u64, 19u64, 32u64, "mm_tx16_int4_g32"),
        (16, 128, 64, "mm_tx16_int4_g32"),
        (32, 64, 64, "mm_tx32_int4_g32"),
        (37, 131, 96, "mm_tx32_int4_g32"),
        (131, 1409, 96, "mm_tx64_int4_g32"),
    ] {
        assert_eq!(entries(&lower_v(&dev, 0, m, tn, k)), [want], "{m}x{tn}x{k}");
    }
    // Parity shapes select default BK=32 NAX and opt-in BK=64 NAX.
    let fav = dev.clone().favoring("mm_metal");
    for (m, tn, k, epi, want, splits) in [
        (4u64, 577u64, 256u64, 0u8, "mm_int4_nax8", 1usize),
        (8, 512, 256, 0, "mm_int4_nax8", 1),
        (15, 577, 1024, 0, "mm_int4_nax16", 1),
        (20, 577, 1024, 6, "mm_int4_nax32", 1),
        (40, 577, 1024, 7, "mm_int4_nax48", 1),
        (64, 577, 1024, 0, "mm_int4_nax64", 4),
    ] {
        let d = if splits > 1 {
            tuned(&fav, &[format!("mm_metal:tx_splits={splits}")])
        } else {
            fav.clone()
        };
        let es = entries(&lower(&vocab(m, k, tn, epi), 0, &[(Rows, m)], &d).unwrap());
        assert!(es.contains(&want), "{m}x{tn}x{k}: {es:?}");
    }
}

#[test]
fn int4_nax_parity() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let base = Device::guess(&settings);
    let p = &base.platform;
    if !p.limits.tensor_ops || !p.limits.msl_bfloat || !p.arch.starts_with("applegpu_g17") {
        return;
    }
    let mut draws = Noise(509);
    let dev = base
        .favoring("mm_metal")
        .pinned(pins("int4_g32"))
        .with_compute(Compute::Bf16);
    for &(m, n, k, epi, mode, want_e, splits) in &[
        (4usize, 577usize, 256usize, 0u8, 2u8, "mm_int4_nax8", 1usize),
        (8, 512, 256, 0, 2, "mm_int4_nax8", 1),
        (15, 577, 1024, 0, 1, "mm_int4_nax16", 1),
        (20, 577, 1024, 6, 1, "mm_int4_nax32", 1),
        (40, 577, 1024, 7, 1, "mm_int4_nax48", 1),
        (64, 577, 1024, 0, 1, "mm_int4_nax64", 4),
        (15, 577, 1024, 0, 2, "mm_int4_nax16_b64", 1),
        (20, 577, 1024, 6, 2, "mm_int4_nax24_b64", 1),
        (32, 577, 1024, 0, 2, "mm_int4_nax32_b64", 1),
        (35, 577, 1024, 0, 2, "mm_int4_nax40_b64", 1),
        (40, 577, 1024, 7, 2, "mm_int4_nax40_b64", 1),
        (48, 577, 1024, 0, 2, "mm_int4_nax48_b64", 1),
        (64, 577, 1024, 0, 2, "mm_int4_nax64_b64", 4),
    ] {
        let g = vocab(m as u64, k as u64, n as u64, epi);
        let x = draws.scaled(&[m, k], false, 0.25);
        let w = draws.scaled(&[n, k], false, 0.25);
        let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
        let mut specs = vec![format!("mm_metal:int4_nax={mode}")];
        if splits > 1 {
            specs.push(format!("mm_metal:tx_splits={splits}"));
        }
        let plan = lower(&g, 0, &[(Rows, m as u64)], &tuned(&dev, &specs)).unwrap();
        assert!(entries(&plan).contains(&want_e), "{:?}", entries(&plan));
        let got = run_floats(plan, &settings, &[w], &[x]);
        let gf = got.floats().unwrap();
        let diff = max_abs_diff(gf, want[0].floats().unwrap());
        let ok = gf.iter().all(|v| v.is_finite()) && diff < 0.6;
        assert!(ok, "{want_e}: diff={diff}");
    }
}
