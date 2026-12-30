//! Selection and live ROCm parity for `rocm_mm_f16_near` and `rocm_mm_bf16_near`.

use tessera_attention as _;
use tessera_rocm_kernels as _;

use tessera_gpukit::platform::Platform;
use tessera_graph::{Act, DType, Graph, Op, PathSeg, Row, Stage, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::Pins;
use tessera_lower::form::{BF16_FORM, F16_FORM, Load as Stored};
use tessera_rule_cases::testing::has_step;
use tessera_rule_cases::testing::rocm::{dev_on, fixed_rocm, load_all, packed_ref, rocm_gpu_setup};
use tessera_rule_cases::testing::trellis::low;
use tessera_run::open;
use tessera_testkit::graphs::{Near, near, push_node};

/// A near graph with optional bias and SiLU epilogues.
fn near_graph(
    [max_rows, pixels, pre_pixels, width, taps]: [u64; 5],
    with_bias: bool,
    with_silu: bool,
) -> Graph {
    let mut g = near(&Near {
        max_rows,
        pixels,
        taps,
        width,
        pre_pixels,
        bf16_y: false,
    });
    let mat = g.entries[0].outputs.last().unwrap().node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let mut out = mat;
    if with_bias {
        let b_ty = TensorType::new(vec![ty.shape.0.last().unwrap().clone()], DType::F32);
        let w_id = g.weights.len() as u32;
        g.weights.push(tessera_graph::Weight {
            path: vec![PathSeg::Field("b".into())],
            ty: b_ty.clone(),
        });
        let b = push_node(&mut g, Op::Weight(w_id), Vec::new(), b_ty);
        let add = Op::Row(Row(vec![Stage::Add]));
        out = push_node(&mut g, add, vec![mat, b], ty.clone());
    }
    if with_silu {
        let silu = Op::Row(Row(vec![Stage::Act(Act::Silu)]));
        out = push_node(&mut g, silu, vec![out], ty);
    }
    g.entries[0].outputs.last_mut().unwrap().node = out;
    g
}

fn lcg(n: usize, seed: &mut u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((*seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.8
        })
        .collect()
}

#[test]
fn rocm_near_selection() {
    let plat = Platform::preset("rocm", "gfx1151").unwrap();
    for (form, pfx, rule) in [
        (F16_FORM, "rocm_near_f16", "rocm_mm_f16_near"),
        (BF16_FORM, "rocm_near_bf16", "rocm_mm_bf16_near"),
    ] {
        let dev = dev_on(&plat, Pins::default().pin("w", form));
        for (dims, suf) in [
            ([1u64, 4, 6, 96, 7], "r16"),
            ([2, 16, 6, 192, 7], "r32"),
            ([1, 64, 0, 96, 7], "r64"),
            ([8, 256, 6, 96, 7], "r64x128"),
            ([8, 256, 0, 256, 9], "r64x128"),
            ([8, 512, 6, 1024, 2], "r128"),
            ([1, 25, 0, 16, 9], "r32"),
            ([1, 25, 0, 3, 9], "r32"),
        ] {
            let g = near_graph(dims, true, dims[3] <= 16);
            let plan = low(&g, dims[0], &dev);
            let mut steps = plan.steps.iter();
            let step = steps.find(|s| s.kernel.name() == rule).expect("near step");
            let entry = fixed_rocm(step.kernel.source()).0;
            assert_eq!(entry, format!("{pfx}_{suf}"));
            let fused = !has_step(&plan, "map");
            assert!(fused, "bias epilogue was not fused into {rule}");
        }
    }
}

#[test]
fn rocm_near_parity() {
    let Some((settings, plat)) = rocm_gpu_setup() else {
        return;
    };

    let mut seed = 0x5EED_4EAF_1234_5678u64;
    let cases: &[(&'static dyn Stored, [u64; 5], bool, bool)] = &[
        (F16_FORM, [1, 4, 6, 96, 7], true, false),
        (F16_FORM, [2, 16, 6, 96, 7], true, false),
        (F16_FORM, [2, 32, 0, 64, 3], false, false),
        (F16_FORM, [8, 256, 6, 96, 7], true, false),
        (F16_FORM, [8, 512, 6, 128, 2], true, false),
        (BF16_FORM, [2, 16, 4, 64, 3], true, false),
        (F16_FORM, [1, 25, 0, 16, 9], true, true),
        (F16_FORM, [1, 25, 0, 3, 9], true, true),
        (BF16_FORM, [1, 25, 0, 16, 9], true, true),
    ];
    for &(form, dims, with_bias, with_silu) in cases {
        let [batch, pixels, pre, width, taps] = dims;
        let g = near_graph(dims, with_bias, with_silu);
        let plan = low(&g, batch, &dev_on(&plat, Pins::default().pin("w", form)));
        let (want_rule, min_cos) = if form.name() == "f16" {
            ("rocm_mm_f16_near", 0.99995)
        } else {
            ("rocm_mm_bf16_near", 0.9995)
        };
        assert!(has_step(&plan, want_rule));
        assert!(!has_step(&plan, "map"), "epilogue was not fused");
        let mut runner = open(plan, &settings).unwrap();
        let in_p = (pre + pixels) as i32;
        let ids_f32: Vec<f32> = (0..pixels as i32)
            .flat_map(|p| {
                (0..taps as i32).map(move |t| {
                    let pos = pre as i32 + p - (taps as i32 - 1 - t);
                    if pos < 0 || pos >= in_p {
                        (in_p + 5) as f32
                    } else {
                        pos as f32
                    }
                })
            })
            .collect();
        let ids_w = Tensor::f32(vec![pixels as usize, taps as usize], ids_f32);
        let k = (width * taps) as usize;
        let w_f32 = lcg(width as usize * k, &mut seed);
        let (w_ref, w_packed) = packed_ref(form, vec![width as usize, k], &w_f32);
        let b_t = Tensor::f32(vec![width as usize], lcg(width as usize, &mut seed));
        let mut weights = vec![ids_w, w_ref];
        if with_bias {
            weights.push(b_t);
        }
        load_all(runner.as_mut(), &weights, &[None, w_packed]);
        let x_in = Tensor::f32(
            vec![batch as usize, pixels as usize, width as usize],
            lcg((batch * pixels * width) as usize, &mut seed),
        );
        let ins = if pre > 0 {
            vec![
                Tensor::f32(
                    vec![batch as usize, pre as usize, width as usize],
                    lcg((batch * pre * width) as usize, &mut seed),
                ),
                x_in,
            ]
        } else {
            vec![x_in.clone(), x_in]
        };
        let want = run(&g, &weights, 0, &ins).unwrap().pop().unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().pop().unwrap();
        let (gv, wv) = (got.floats().unwrap(), want.floats().unwrap());
        let (mut dot, mut ng, mut nw, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
        for (&a, &b) in gv.iter().zip(wv) {
            assert!(a.is_finite());
            dot += f64::from(a) * f64::from(b);
            ng += f64::from(a) * f64::from(a);
            nw += f64::from(b) * f64::from(b);
            max_abs = max_abs.max((a - b).abs());
        }
        let cos = dot / (ng.sqrt() * nw.sqrt()).max(1e-12);
        assert!(cos >= min_cos, "cos={cos:.8} max_abs={max_abs:.6}");
    }
}
