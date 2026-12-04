//! Selection and live CUDA parity tests for `cuda_gate_down_mxfp8`.

mod common;

use tessera_cuda_kernels as _;

use common::{
    assert_entries, diff_cos, exec, fill_f32, group_kb, live_platform, step_dims, step_entry,
    tok_port, tuned,
};
use tessera_device::module_text;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Hidden, Rows};
use tessera_graph::{DType, Dim, EntryKind, Graph, PathSeg, Role};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::module::module;
use tessera_lower::{Compute, Device, Pins, Plan, Settings, Shape, Site, Source, lower};
use tessera_run::open;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Linear, Model, Weights};

const SLOTS: DimName = DimName::named("Slots");
const GATE_IN: DimName = DimName::named("GateIn");
const GATE_RANK: DimName = DimName::named("GateRank");
const RULE: &str = "cuda_gate_down_mxfp8";
const F32: &str = "cuda_gatedown_f32_b4n16";
const B8: &str = "cuda_gatedown_mx8_b8n16";
const B16: &str = "cuda_gatedown_mx8_b16n64";

fn gate_down_graph(width: u64, rank: u64, slots: u64, q: u64) -> Graph {
    let more = [(GATE_IN, width * 2), (GATE_RANK, rank), (SLOTS, slots)];
    let m = Model::new(step_dims(width, &more));
    let plain_p = tok_port([Rows, Hidden], DType::F32);
    let both = if slots > 0 {
        let sl_p = tok_port([Rows, SLOTS, Hidden], DType::F32);
        let [h, msgs] = m.entry(EntryKind::Step, [plain_p, sl_p]);
        let msg = msgs.slice(1, q, 1u64).reshape([Rows, Hidden]);
        h.rms(1e-6).concat(&msg.rms(1e-6))
    } else {
        let [h, msg] = m.entry(EntryKind::Step, [plain_p.clone(), plain_p]);
        h.rms(1e-6).concat(&msg.rms(1e-6))
    };
    let mut path = vec![PathSeg::Field("down".into())];
    let w = Linear::declare(&m, &mut path, &[GATE_IN.into(), GATE_RANK.into()]);
    let out = both.reshape([Rows, GATE_IN]).matmul(&w);
    m.finish([(Role::Logits, &out)])
}

fn gate_down_unequal_graph(w_a: u64, w_b: u64, rank: u64) -> Graph {
    let dim_a = DimName::named("GateA");
    let dim_b = DimName::named("GateB");
    let m = Model::new(vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(dim_a, w_a),
        Dim::fixed(dim_b, w_b),
        Dim::fixed(GATE_IN, w_a + w_b),
        Dim::fixed(GATE_RANK, rank),
    ]);
    let pa = tok_port([Rows, dim_a], DType::F32);
    let pb = tok_port([Rows, dim_b], DType::F32);
    let [h, msg] = m.entry(EntryKind::Step, [pa, pb]);
    let both = h.rms(1e-6).concat(&msg.rms(1e-6));
    let mut path = vec![PathSeg::Field("down".into())];
    let w = Linear::declare(&m, &mut path, &[GATE_IN.into(), GATE_RANK.into()]);
    let out = both.reshape([Rows, GATE_IN]).matmul(&w);
    m.finish([(Role::Logits, &out)])
}

fn cuda_plat(arch: &str, name: &str, units: usize) -> Platform {
    common::cuda_plat([arch, name], group_kb(96), units, 1792e9)
}

/// No step of `plan` is the fused kernel.
fn not_fused(plan: &Plan) -> bool {
    plan.steps.iter().all(|s| s.kernel.name() != RULE)
}

/// An mxfp8 weight of `shape`, zero outside `set`.
fn sparse_w(shape: [usize; 2], set: &[(usize, f32)]) -> Tensor {
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let mut raw = vec![0.0f32; shape[0] * shape[1]];
    for &(at, val) in set {
        raw[at] = val;
    }
    Tensor::f32(shape.to_vec(), mxfp8.roundtrip(&raw))
}

#[test]
fn cuda_gate_down_selection() {
    let src = module_text(module("kernels/gate_down", tessera_lower::Backend::Cuda).unwrap());
    assert_entries(src, &[F32, B8, B16]);
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let dev_5090_exact = Device::guess(&Settings::default())
        .on(cuda_plat("sm_120", "NVIDIA GeForce RTX 5090", 170))
        .pinned(Pins::all(mxfp8));
    let dev_5090 = dev_5090_exact.clone().with_compute(Compute::Bf16);
    let dev_89 = Device::guess(&Settings::default())
        .on(cuda_plat("sm_89", "NVIDIA GeForce RTX 4090", 128))
        .pinned(Pins::all(mxfp8))
        .with_compute(Compute::Bf16);

    for (rows, width, rank, slots, q, want_entry) in [
        (1u64, 2304u64, 64u64, 0u64, 0u64, F32),
        (8, 2304, 64, 4, 3, F32),
        (16, 128, 64, 0, 0, F32),
        (48, 2304, 64, 4, 1, B8),
        (128, 2304, 64, 0, 0, B16),
        (2048, 2304, 64, 4, 2, B16),
    ] {
        let g = gate_down_graph(width, rank, slots, q);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev_5090).unwrap();
        assert_eq!(plan.steps.len(), 1, "rows={rows} slots={slots}");
        assert_eq!(plan.steps[0].kernel.name(), RULE);
        assert_eq!(step_entry(&plan.steps[0]), want_entry, "rows={rows}");
        assert!(not_fused(
            &lower(&g, 0, &[(Rows, rows)], &dev_5090_exact).unwrap()
        ));
        assert!(not_fused(&lower(&g, 0, &[(Rows, rows)], &dev_89).unwrap()));
    }

    // Non-256-aligned K stays on F32 small-row or declines fusion.
    let g_un16 = gate_down_unequal_graph(256, 384, 64);
    let plan_un16 = lower(&g_un16, 0, &[(Rows, 16)], &dev_5090).unwrap();
    assert_eq!(plan_un16.steps.len(), 1);
    assert_eq!(plan_un16.steps[0].kernel.name(), RULE);
    assert_eq!(step_entry(&plan_un16.steps[0]), F32);

    let g_un128 = gate_down_unequal_graph(128, 512, 64);
    assert!(not_fused(
        &lower(&g_un128, 0, &[(Rows, 128)], &dev_5090).unwrap()
    ));

    // Overridden RMS warp tree declines fusion to match parent.
    let dev_w1 = tuned(&dev_5090, &["pair_rms_concat:warps=1"]);
    let g_w1 = gate_down_graph(2304, 64, 0, 0);
    assert!(not_fused(&lower(&g_w1, 0, &[(Rows, 1)], &dev_w1).unwrap()));
    let dev_lw1 = tuned(&dev_5090, &["lane_norm:warps=1"]);
    assert!(not_fused(
        &lower(&g_un128, 0, &[(Rows, 1)], &dev_lw1).unwrap()
    ));

    // Ambiguous equal-width schedule (rows=9, w=512) declines fusion.
    let dev_bar = dev_5090
        .clone()
        .without("pair_lane_rms")
        .without("pair_block_rms");
    let g_amb = gate_down_graph(512, 64, 0, 0);
    assert!(not_fused(
        &lower(&g_amb, 0, &[(Rows, 9)], &dev_bar).unwrap()
    ));

    // Non-F32 Site::Norm pin declines fusion to preserve rounding.
    let dev_nbf = dev_bar.pinned(Pins::all(mxfp8).site(Site::Norm, BF16_FORM));
    assert!(not_fused(
        &lower(&g_amb, 0, &[(Rows, 1)], &dev_nbf).unwrap()
    ));
}

fn cuda_mxfp8_dev() -> Option<(Settings, Device)> {
    let pinned = |dev: Device| {
        let mxfp8 = named("mxfp8").expect("mxfp8 form");
        dev.pinned(Pins::all(mxfp8)).with_compute(Compute::Bf16)
    };
    let (settings, platform) = live_platform(Backend::Cuda, |s| {
        let g = gate_down_graph(256, 64, 0, 0);
        lower(&g, 0, &[(Rows, 8)], &pinned(Device::guess(s))).unwrap()
    })?;
    platform.mxfp8_tile()?;
    let dev = pinned(Device::guess(&settings).on(platform));
    Some((settings, dev))
}

#[test]
fn cuda_gate_down_parity() {
    let Some((settings, dev)) = cuda_mxfp8_dev() else {
        return;
    };
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let mut rng = Noise(0x6A7E_D001);
    let draw = |shape: Vec<usize>, r: &mut Noise| fill_f32(shape, 0.5, r);
    for (rows, width, rank, slots, q) in [
        (1usize, 2304usize, 64usize, 0usize, 0usize),
        (5, 2304, 64, 4, 3),
        (16, 2304, 64, 4, 1),
        (37, 2304, 64, 0, 0),
        (129, 2304, 64, 4, 2),
        (256, 2304, 64, 0, 0),
    ] {
        let g = gate_down_graph(width as u64, rank as u64, slots as u64, q as u64);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), RULE);
        let second = if slots > 0 {
            draw(vec![rows, slots, width], &mut rng)
        } else {
            draw(vec![rows, width], &mut rng)
        };
        let inputs = vec![draw(vec![rows, width], &mut rng), second];
        let raw_w: Vec<f32> = (0..(rank * width * 2)).map(|_| rng.draw() * 0.5).collect();
        let w = Tensor::f32(vec![rank, width * 2], mxfp8.roundtrip(&raw_w));
        let want = run(&g, std::slice::from_ref(&w), 0, &inputs).unwrap();
        let got = exec(plan, std::slice::from_ref(&w), &inputs, &settings).remove(0);
        let (diff, cos) = diff_cos(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            cos >= 0.995 && diff < 2.0,
            "gate_down rows={rows} w={width} n={rank} slots={slots}: cos={cos:.6} diff={diff:.3e}"
        );
    }

    // Pre-dot RMS normalization stays finite when A * W overflows.
    let g_ext = gate_down_graph(128, 16, 0, 0);
    let plan_ext = lower(&g_ext, 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(plan_ext.steps.len(), 1);
    assert_eq!(plan_ext.steps[0].kernel.name(), RULE);
    let a_ext = Tensor::f32(vec![1, 128], vec![4096.0f32; 128]);
    let b_ext = Tensor::f32(vec![1, 128], vec![0.0f32; 128]);
    let half_fill = |val: f32| {
        let mut raw = vec![0.0f32; 16 * 256];
        for r in 0..16 {
            raw[r * 256..r * 256 + 128].fill(val);
        }
        Tensor::f32(vec![16, 256], mxfp8.roundtrip(&raw))
    };
    let w_ext = half_fill(2.0f32.powi(110));
    let want_ext = run(
        &g_ext,
        std::slice::from_ref(&w_ext),
        0,
        &[a_ext.clone(), b_ext.clone()],
    )
    .unwrap();
    let mut runner_ext = open(plan_ext, &settings).unwrap();
    runner_ext.load(0, w_ext.view()).unwrap();
    let got_ext = runner_ext
        .run(&[a_ext.view(), b_ext.view()])
        .unwrap()
        .remove(0);
    for (&g, &w) in got_ext
        .floats()
        .unwrap()
        .iter()
        .zip(want_ext[0].floats().unwrap())
    {
        let rel = (g - w).abs() / w.abs().max(1.0);
        assert!(
            g.is_finite() && rel < 1e-4,
            "extreme mismatch: {g:e} vs {w:e}"
        );
    }

    // Overflowing FP32 squares match unfused pair_lane_rms.
    let a_ovf = Tensor::f32(vec![1, 128], vec![2.0f32.powi(70); 128]);
    let w_ones = half_fill(1.0);
    runner_ext.load(0, w_ones.view()).unwrap();
    let got_ovf = runner_ext
        .run(&[a_ovf.view(), b_ext.view()])
        .unwrap()
        .remove(0);
    assert!(got_ovf.floats().unwrap().iter().all(|&g| g == 0.0));

    // Extreme sibling row leaves ordinary row bit-identical.
    let g_mix = gate_down_graph(256, 64, 0, 0);
    let w_mix = sparse_w([64, 512], &[(0, 2.0f32.powi(20)), (1, -2.0f32.powi(20))]);
    let w_sel0 = sparse_w([64, 512], &[(0, 1.0)]);

    let mut raw_col_ord = vec![0.0f32; 64 * 512];
    for col in 1..64 {
        raw_col_ord[col * 512] = 2.0f32.powi(20);
        raw_col_ord[col * 512 + 1] = -2.0f32.powi(20);
    }
    let w_col_ord = Tensor::f32(vec![64, 512], mxfp8.roundtrip(&raw_col_ord));
    let mut raw_col_mix = raw_col_ord;
    raw_col_mix[0] = 2.0f32.powi(110);
    let w_col_mix = Tensor::f32(vec![64, 512], mxfp8.roundtrip(&raw_col_mix));

    for (rows, want_entry) in [(2usize, F32), (16usize, B8), (128usize, B16)] {
        let plan_mix = lower(&g_mix, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan_mix.steps.len(), 1);
        assert_eq!(step_entry(&plan_mix.steps[0]), want_entry);
        let mut runner_mix = open(plan_mix, &settings).unwrap();
        runner_mix.load(0, w_mix.view()).unwrap();

        let mut a_ord = vec![1.0f32; rows * 256];
        a_ord[1] = 1.0 + 1.0 / 32.0;
        let b_zero = Tensor::f32(vec![rows, 256], vec![0.0f32; rows * 256]);
        let a_ord_t = Tensor::f32(vec![rows, 256], a_ord.clone());
        let got_ord = runner_mix
            .run(&[a_ord_t.view(), b_zero.view()])
            .unwrap()
            .remove(0);

        // Small-row F32 path preserves exact cancellation.
        if rows <= 8 {
            let want_ord = run(
                &g_mix,
                std::slice::from_ref(&w_mix),
                0,
                &[a_ord_t.clone(), b_zero.clone()],
            )
            .unwrap();
            let got0 = got_ord.floats().unwrap()[0];
            let want0 = want_ord[0].floats().unwrap()[0];
            let rel = (got0 - want0).abs() / want0.abs().max(1.0);
            assert!(
                rel < 1e-4,
                "small-row exact mismatch rows={rows}: got={got0:e} want={want0:e}"
            );
        }

        let mut a_mixed = a_ord.clone();
        for c in 0..256 {
            a_mixed[256 + c] = 2.0f32.powi(44);
        }
        let got_mixed = runner_mix
            .run(&[Tensor::f32(vec![rows, 256], a_mixed).view(), b_zero.view()])
            .unwrap()
            .remove(0);

        let ord_r0 = &got_ord.floats().unwrap()[..64];
        let mix_r0 = &got_mixed.floats().unwrap()[..64];
        for (c, (&o, &m)) in ord_r0.iter().zip(mix_r0.iter()).enumerate() {
            assert_eq!(
                o.to_bits(),
                m.to_bits(),
                "cross-row leakage rows={rows} col={c}: ord={o:e} mixed={m:e}"
            );
        }
        let mix_r1 = &got_mixed.floats().unwrap()[64..128];
        for (c, &v) in mix_r1.iter().enumerate() {
            assert_eq!(v, 0.0, "extreme sibling row rows={rows} col={c}: got={v:e}");
        }

        // Lane-tree RMS overflow matches pair_lane_rms.
        let mut a_tree = vec![2.0f32.powi(50); rows * 256];
        for r in 0..rows {
            a_tree[r * 256] = (2.0f32.powi(64)).next_down();
        }
        runner_mix.load(0, w_sel0.view()).unwrap();
        let got_tree = runner_mix
            .run(&[Tensor::f32(vec![rows, 256], a_tree).view(), b_zero.view()])
            .unwrap()
            .remove(0);
        for r in 0..rows {
            let v = got_tree.floats().unwrap()[r * 64];
            assert_eq!(v, 0.0, "rms tree overflow rows={rows} r={r}: got={v:e}");
        }

        // Extreme weight column leaves ordinary columns bit-identical.
        runner_mix.load(0, w_col_ord.view()).unwrap();
        let got_c_ord = runner_mix
            .run(&[a_ord_t.view(), b_zero.view()])
            .unwrap()
            .remove(0);
        runner_mix.load(0, w_col_mix.view()).unwrap();
        let got_c_mix = runner_mix
            .run(&[a_ord_t.view(), b_zero.view()])
            .unwrap()
            .remove(0);
        let want_c_mix = run(
            &g_mix,
            std::slice::from_ref(&w_col_mix),
            0,
            &[a_ord_t, b_zero],
        )
        .unwrap();
        let g_ord = got_c_ord.floats().unwrap();
        let g_mix_c = got_c_mix.floats().unwrap();
        let w_mix_c = want_c_mix[0].floats().unwrap();
        for r in 0..rows {
            let v0 = g_mix_c[r * 64];
            let w0 = w_mix_c[r * 64];
            let rel = (v0 - w0).abs() / w0.abs().max(1.0);
            assert!(
                v0.is_finite() && rel < 1e-4,
                "extreme col0 rows={rows} r={r}: got={v0:e} want={w0:e}"
            );
            for c in 1..64 {
                let idx = r * 64 + c;
                assert_eq!(
                    g_ord[idx].to_bits(),
                    g_mix_c[idx].to_bits(),
                    "cross-col leakage rows={rows} r={r} col={c}: ord={:e} mix={:e}",
                    g_ord[idx],
                    g_mix_c[idx]
                );
            }
        }
    }

    let parent_dev = dev.clone().without(RULE);
    let run_pair = |plan, w: &Tensor, a: &Tensor, b: &Tensor| -> Vec<f32> {
        let got = exec(plan, std::slice::from_ref(w), &[a, b], &settings);
        got[0].floats().unwrap().to_vec()
    };

    // Unequal-width K % 256 != 0 preserves exact FP32 cancellation.
    let g_un = gate_down_unequal_graph(256, 384, 64);
    let plan_un = lower(&g_un, 0, &[(Rows, 16)], &dev).unwrap();
    let plan_un_p = lower(&g_un, 0, &[(Rows, 16)], &parent_dev).unwrap();
    assert_eq!(plan_un.steps.len(), 1);
    assert!(not_fused(&plan_un_p), "unequal parent plan must be unfused");
    assert_eq!(step_entry(&plan_un.steps[0]), F32);
    let mut a_un = vec![0.0f32; 16 * 256];
    for r in 0..16 {
        a_un[r * 256] = 1.0;
        a_un[r * 256 + 1] = 1.0 + 1.0 / 32.0;
    }
    let a_un_t = Tensor::f32(vec![16, 256], a_un);
    let b_un_t = Tensor::f32(vec![16, 384], vec![0.0f32; 16 * 384]);
    let w_un = sparse_w([64, 640], &[(0, 1.0), (1, -1.0)]);
    let got_un = run_pair(plan_un, &w_un, &a_un_t, &b_un_t);
    let want_un = run_pair(plan_un_p, &w_un, &a_un_t, &b_un_t);
    for r in 0..16 {
        let (g0, w0) = (got_un[r * 64], want_un[r * 64]);
        assert!(
            (g0 - w0).abs() < 1e-4 && g0.abs() > 0.1,
            "unequal cancellation r={r}: got={g0:e} want={w0:e}"
        );
    }

    // Wide-row RMS overflow matches 8-warp pair_block_rms parent.
    let g_wide = gate_down_graph(2304, 64, 0, 0);
    let plan_wide = lower(&g_wide, 0, &[(Rows, 1)], &dev).unwrap();
    let plan_wide_p = lower(&g_wide, 0, &[(Rows, 1)], &parent_dev).unwrap();
    assert_eq!(plan_wide.steps.len(), 1);
    assert_eq!(plan_wide.steps[0].kernel.name(), RULE);
    assert!(not_fused(&plan_wide_p), "wide parent plan must be unfused");
    let mut a_wide = vec![0.0f32; 2304];
    a_wide[0] = (2.0f32.powi(64)).next_down();
    for j in 1..18 {
        a_wide[128 * j] = 1.25 * 2.0f32.powi(51);
    }
    let a_wide_t = Tensor::f32(vec![1, 2304], a_wide);
    let b_wide_t = Tensor::f32(vec![1, 2304], vec![0.0f32; 2304]);
    let w_wide = sparse_w([64, 4608], &[(0, 1.0)]);
    let g0 = run_pair(plan_wide, &w_wide, &a_wide_t, &b_wide_t)[0];
    let w0 = run_pair(plan_wide_p, &w_wide, &a_wide_t, &b_wide_t)[0];
    assert_eq!(g0.to_bits(), w0.to_bits());
    assert_eq!(g0, 0.0);

    let chk_declined = |g: &Graph, rows: u64, d: &Device, w: &Tensor, a: &Tensor, b: &Tensor| {
        let p = lower(g, 0, &[(Rows, rows)], d).unwrap();
        let pp = lower(g, 0, &[(Rows, rows)], &d.clone().without(RULE)).unwrap();
        assert!(not_fused(&p));
        let (gv, wv) = (run_pair(p, w, a, b)[0], run_pair(pp, w, a, b)[0]);
        assert_eq!(gv.to_bits(), wv.to_bits());
        gv
    };

    // Tuned pair_rms_concat:warps=1 declines fusion and matches parent.
    let dev_w1 = tuned(&dev, &["pair_rms_concat:warps=1"]);
    let gw1 = chk_declined(&g_wide, 1, &dev_w1, &w_wide, &a_wide_t, &b_wide_t);
    assert!((gw1 - 48.0).abs() < 1e-4);

    // Barred pair_rms at (9, 512+512) declines and matches 8-warp.
    let dev_bar = dev
        .clone()
        .without("pair_lane_rms")
        .without("pair_block_rms");
    let g_bar = gate_down_graph(512, 64, 0, 0);
    let mut a_bar = vec![0.0f32; 9 * 512];
    a_bar[0] = (2.0f32.powi(64)).next_down();
    for l in [1usize, 2, 4, 8, 16] {
        a_bar[128 + 4 * l] = 1.25 * 2.0f32.powi(51);
    }
    let a_bar_t = Tensor::f32(vec![9, 512], a_bar);
    let b_bar_t = Tensor::f32(vec![9, 512], vec![0.0f32; 9 * 512]);
    let w_bar = sparse_w([64, 1024], &[(0, 1.0)]);
    assert_eq!(
        chk_declined(&g_bar, 9, &dev_bar, &w_bar, &a_bar_t, &b_bar_t),
        0.0
    );

    // Site::Norm=BF16 declines fusion and preserves BF16 norm rounding.
    let dev_nbf16 = dev_bar.pinned(Pins::all(mxfp8).site(Site::Norm, BF16_FORM));
    let mut a_nbf = vec![1.0f32; 512];
    a_nbf[1] = 1.0 + 2.0f32.powi(-10);
    let a_nbf_t = Tensor::f32(vec![1, 512], a_nbf);
    let b_nbf_t = Tensor::f32(vec![1, 512], vec![0.0f32; 512]);
    let w_nbf = sparse_w([64, 1024], &[(0, 1024.0), (1, -1024.0)]);
    assert_eq!(
        chk_declined(&g_bar, 1, &dev_nbf16, &w_nbf, &a_nbf_t, &b_nbf_t),
        0.0
    );
}

fn plan_grid(plan: &Plan) -> (&'static str, &'static str, usize) {
    assert_eq!(plan.steps.len(), 1);
    let step = &plan.steps[0];
    assert_eq!(step.kernel.name(), RULE);
    let Source::Fixed { text, entry } = step.kernel.source() else {
        panic!("expected fixed source");
    };
    let Shape::Grid { across, .. } = step.kernel.launches(step)[0].shape else {
        panic!("expected grid launch");
    };
    (entry, text[Backend::Cuda], across)
}

fn check_knobs_select() {
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let base = Device::guess(&Settings::default())
        .on(cuda_plat("sm_120", "NVIDIA GeForce RTX 5090", 170))
        .pinned(Pins::all(mxfp8))
        .with_compute(Compute::Bf16);
    let g = gate_down_graph(2304, 64, 0, 0);
    let cases: &[(u64, &[&str], &str, usize, &str)] = &[
        (1, &[], F32, 72, "#define GD_MIN_GROUPS 4"),
        (2048, &[], B16, 2, "#define GD_MIN_GROUPS 4"),
        (16, &["gate_down:small_max_rows=32"], F32, 40, ""),
        (
            16,
            &["gate_down:small_max_rows=32", "gate_down:large_min_rows=16"],
            F32,
            40,
            "",
        ),
        (48, &["gate_down:large_min_rows=16"], B16, 18, ""),
        (128, &["gate_down:large_min_rows=256"], B8, 16, ""),
        (1, &["gate_down:target_ctas=512"], F32, 72, ""),
        (
            1,
            &["gate_down:target_ctas=512", "gate_down:max_sk_h=18"],
            F32,
            144,
            "",
        ),
        (1, &["gate_down:target_ctas=8"], F32, 8, ""),
        (1, &["gate_down:splits=18"], F32, 144, ""),
        (
            1,
            &[
                "gate_down:splits=18,rows=4..4",
                "gate_down:min_groups=6,chip=sm_120",
            ],
            F32,
            72,
            "#define GD_MIN_GROUPS 6",
        ),
        (
            4,
            &[
                "gate_down:splits=18,rows=1..4",
                "gate_down:min_groups=6,chip=sm_120",
                "gate_down:splits=4,rows=128..4096",
            ],
            F32,
            144,
            "#define GD_MIN_GROUPS 6",
        ),
        (
            2048,
            &[
                "gate_down:splits=18,rows=1..4",
                "gate_down:min_groups=6,chip=sm_120",
                "gate_down:splits=4,rows=128..4096",
            ],
            B16,
            8,
            "#define GD_MIN_GROUPS 6",
        ),
    ];
    for &(rows, flags, want_e, want_a, want_def) in cases {
        let d = tuned(&base, flags);
        let (e, t, a) = plan_grid(&lower(&g, 0, &[(Rows, rows)], &d).unwrap());
        assert_eq!((e, a), (want_e, want_a), "rows={rows} flags={flags:?}");
        if !want_def.is_empty() {
            assert!(t.contains(want_def), "missing {want_def}");
        }
    }
    let mut d = tuned(&base, &["gate_down:splits=64"]);
    let g_short = gate_down_graph(256, 64, 0, 0);
    assert_eq!(
        plan_grid(&lower(&g_short, 0, &[(Rows, 1)], &d).unwrap()).2,
        16
    );
    for bad in [
        "gate_down:small_max_rows=7",
        "gate_down:large_min_rows=8",
        "gate_down:min_groups=7",
    ] {
        assert!(d.knobs.parse(bad).is_err(), "expected err for {bad}");
    }
}

fn check_knobs_parity() {
    let Some((settings, dev)) = cuda_mxfp8_dev() else {
        return;
    };
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let mut rng = Noise(0x6A7E_D123);
    let draw = |shape: Vec<usize>, r: &mut Noise| fill_f32(shape, 0.5, r);
    let g = gate_down_graph(2304, 64, 0, 0);
    let raw_w: Vec<f32> = (0..(64 * 4608)).map(|_| rng.draw() * 0.5).collect();
    let w = Tensor::f32(vec![64, 4608], mxfp8.roundtrip(&raw_w));
    let cases: &[(usize, &[&str], &str, usize)] = &[
        (1, &["gate_down:splits=1"], F32, 8),
        (1, &["gate_down:splits=18"], F32, 144),
        (
            4,
            &["gate_down:splits=5", "gate_down:min_groups=6"],
            F32,
            40,
        ),
        (
            4,
            &["gate_down:splits=18", "gate_down:min_groups=6"],
            F32,
            144,
        ),
        (
            16,
            &["gate_down:small_max_rows=32", "gate_down:splits=4"],
            F32,
            32,
        ),
        (
            16,
            &[
                "gate_down:large_min_rows=16",
                "gate_down:splits=4",
                "gate_down:min_groups=6",
            ],
            B16,
            8,
        ),
        (
            128,
            &[
                "gate_down:large_min_rows=256",
                "gate_down:splits=2",
                "gate_down:min_groups=6",
            ],
            B8,
            16,
        ),
        (
            128,
            &["gate_down:splits=4", "gate_down:min_groups=6"],
            B16,
            8,
        ),
    ];
    for &(rows, flags, want_e, want_a) in cases {
        let d = tuned(&dev, flags);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &d).unwrap();
        let (e, _, a) = plan_grid(&plan);
        assert_eq!((e, a), (want_e, want_a));
        let ins = [
            draw(vec![rows, 2304], &mut rng),
            draw(vec![rows, 2304], &mut rng),
        ];
        let want = run(&g, std::slice::from_ref(&w), 0, &ins).unwrap();
        let got = exec(plan, std::slice::from_ref(&w), &ins, &settings).remove(0);
        let (diff, cos) = diff_cos(got.floats().unwrap(), want[0].floats().unwrap());
        let scale = want[0]
            .floats()
            .unwrap()
            .iter()
            .fold(1.0f32, |m, v| m.max(v.abs()));
        assert!(
            cos >= 0.995 && diff / scale < 0.05,
            "rows={rows} cos={cos:.6} diff={diff:.3e}"
        );
    }
    // Scoped recipe and uneven split preserve small-row F32 cancellation.
    let w_c = sparse_w([64, 4608], &[(0, 1.0), (1, -1.0)]);
    let mut a_c = vec![0.0f32; 4 * 2304];
    for r in 0..4 {
        a_c[r * 2304] = 1.0;
        a_c[r * 2304 + 1] = 1.0 + 1.0 / 32.0;
    }
    let ins_c = [
        Tensor::f32(vec![4, 2304], a_c),
        Tensor::f32(vec![4, 2304], vec![0.0f32; 4 * 2304]),
    ];
    let want_c = run(&g, std::slice::from_ref(&w_c), 0, &ins_c).unwrap();
    let chip = dev.platform.arch.clone();
    let mg_flag = format!("gate_down:min_groups=6,chip={chip}");
    for (flags, want_a) in [
        (
            vec![
                "gate_down:splits=18,rows=1..4".to_string(),
                mg_flag,
                "gate_down:splits=4,rows=128..4096".to_string(),
            ],
            144usize,
        ),
        (vec!["gate_down:splits=5,rows=1..4".to_string()], 40usize),
    ] {
        let d = tuned(&dev, &flags);
        let plan = lower(&g, 0, &[(Rows, 4)], &d).unwrap();
        let (e, _, a) = plan_grid(&plan);
        assert_eq!((e, a), (F32, want_a));
        let got = exec(plan, std::slice::from_ref(&w_c), &ins_c, &settings).remove(0);
        let diff = max_abs_diff(got.floats().unwrap(), want_c[0].floats().unwrap());
        assert!(
            diff < 1e-4 && want_c[0].floats().unwrap()[0].abs() > 1.0,
            "F32 cancellation mismatch: diff={diff:.3e}"
        );
    }
    // Changing min_groups alone leaves output bit-identical.
    for rows in [1usize, 128usize] {
        let ins = [
            draw(vec![rows, 2304], &mut rng),
            draw(vec![rows, 2304], &mut rng),
        ];
        let d6 = tuned(&dev, &["gate_down:min_groups=6"]);
        let mut r4 = open(
            lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap(),
            &settings,
        )
        .unwrap();
        let mut r6 = open(
            lower(&g, 0, &[(Rows, rows as u64)], &d6).unwrap(),
            &settings,
        )
        .unwrap();
        r4.load(0, w.view()).unwrap();
        r6.load(0, w.view()).unwrap();
        let g4 = r4.run(&[ins[0].view(), ins[1].view()]).unwrap().remove(0);
        let g6 = r6.run(&[ins[0].view(), ins[1].view()]).unwrap().remove(0);
        let b4: Vec<u32> = g4.floats().unwrap().iter().map(|v| v.to_bits()).collect();
        let b6: Vec<u32> = g6.floats().unwrap().iter().map(|v| v.to_bits()).collect();
        assert_eq!(b4, b6);
    }
}

#[test]
fn gate_down_knobs_select() {
    check_knobs_select();
}

#[test]
fn gate_down_knobs_parity() {
    check_knobs_parity();
}
