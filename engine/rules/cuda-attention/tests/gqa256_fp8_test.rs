//! CUDA FP8 and NVFP4 listed GQA-256 kernel parity tests.

use tessera_attention as _;
use tessera_cuda_attention as _;

mod common;

use common::{SKIP, assert_close, find_entry, ragged_gqa256_graph as ragged_graph};
use tessera_device::Backend;
use tessera_graph::DimName::{self, Context, Rows, Seqs};
use tessera_graph::{DType, Graph, Op};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, NVFP4_FORM};
use tessera_lower::{Compute, Device, Pins, kept, lower};
use tessera_rule_cases::testing::reverse_pages;
use tessera_run::{Backed, HostPool, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill, x_pair_of};

const TIER_HOST_BIT: u32 = 1 << 30;

fn with_scale(mut g: Graph, scale: f32) -> Graph {
    for n in &mut g.nodes {
        if let Op::Attend(a) = &mut n.op {
            a.scale = scale;
        }
    }
    g
}

macro_rules! cuda_runs {
    () => {
        runs()
            .into_iter()
            .filter(|s| s.gpu() == Some(Backend::Cuda))
    };
}

fn fp8_dev(dev: Device, pins: Pins, splits: Option<usize>) -> Device {
    let mut dev = dev.pinned(pins).with_compute(Compute::Bf16);
    if let Some(sp) = splits {
        dev.knobs
            .parse(&format!("fast_gqa256_attend:splits={sp}"))
            .unwrap();
    }
    dev
}

fn pack_feeds(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    ids: Vec<u32>,
    slots: Vec<u32>,
    positions: Vec<u32>,
    picks: usize,
) -> [Tensor; 6] {
    let r = slots.len();
    [
        q,
        k,
        v,
        Tensor::u32(vec![r, picks], ids),
        Tensor::u32(vec![r], slots),
        Tensor::u32(vec![r], positions),
    ]
}

/// Noise q, k and v. `snap` maps k and v.
fn qkv(g: &Graph, sizes: &[(DimName, u64)], seed: u64, snap: Snap) -> [Tensor; 3] {
    let mut noise = Noise(seed);
    let mut draw = |i: usize| fill(g, &g.entries[0].inputs[i].ty, sizes, &mut noise).unwrap();
    let q = draw(0);
    let k = snap(draw(1));
    [q, k, snap(draw(2))]
}

fn upload_pages(runner: &mut dyn tessera_run::Run, plan: &tessera_lower::Plan, pages: &[u32]) {
    let bytes: Vec<u8> = pages.iter().copied().flat_map(u32::to_le_bytes).collect();
    for slot in [plan.table, plan.index_table].into_iter().flatten() {
        runner.held_mut().upload(slot, &bytes).unwrap();
    }
}

#[test]
fn gqa256_fp8_io_variants() {
    // Distinct entry names and load_keys across all 4 I/O combos.
    let variants = [
        (DType::F32, F32_FORM, 1, ""),
        (DType::Bf16, F32_FORM, 1, "bf16x_"),
        (DType::F32, BF16_FORM, 1, "bf16y_"),
        (DType::Bf16, BF16_FORM, 1, "bf16xy_"),
        (DType::Bf16, BF16_FORM, 2, "bf16x_"),
    ];
    for kv_form in [FP8_FORM, NVFP4_FORM] {
        assert_eq!(common::io_entries(kv_form, 64, &variants), (4, 4));
    }

    // Live CUDA parity across all 4 I/O variants.
    let (ctx, rows, picks) = (64usize, 16usize, 64usize);
    let sizes = [(Seqs, 1), (Context, ctx as u64), (Rows, rows as u64)];
    let g_ref = ragged_graph(1, ctx as u64, rows as u64, 24, 2, picks as u64, false);
    for (kv_form, suffix, snap, tol) in [
        (FP8_FORM, "fp8", false, 4.0e-2f32),
        (NVFP4_FORM, "nvfp4", true, 1.5e-2),
        (NVFP4_FORM, "nvfp4", false, 2.5e-1),
    ] {
        let snap_kv: Snap = if snap { snap_nvfp4 } else { |t| t };
        let [q_t, k_t, v_t] = qkv(&g_ref, &sizes, 701, snap_kv);
        let mut ids = vec![SKIP; rows * picks];
        for r in 0..rows {
            for i in 0..=r {
                ids[r * picks + i] = ((i * 5 + r) % (r + 1)) as u32;
            }
        }
        let (_, q_bf16) = x_pair_of(vec![rows, 24, 256], q_t.floats().unwrap().to_vec(), true);
        let feeds = pack_feeds(
            q_t,
            k_t,
            v_t,
            ids,
            vec![0; rows],
            (0..rows as u32).collect(),
            picks,
        );
        let want = run_kept(&g_ref, &[], &mut Store::default(), 0, &feeds).unwrap();
        let expected = want[0].floats().unwrap();
        let views_f32: Vec<_> = feeds.iter().map(Tensor::view).collect();
        let mut views_bf16 = views_f32.clone();
        views_bf16[0] = q_bf16.view();

        for settings in cuda_runs!() {
            for (q_form, y_form, splits, prefix) in [
                (F32_FORM, F32_FORM, 1, ""),
                (BF16_FORM, F32_FORM, 1, "bf16x_"),
                (F32_FORM, BF16_FORM, 1, "bf16y_"),
                (BF16_FORM, BF16_FORM, 1, "bf16xy_"),
                (BF16_FORM, BF16_FORM, 2, "bf16x_"),
            ] {
                let want_entry = format!("{prefix}tessera_gqa256_attend_{suffix}");
                let mut g = g_ref.clone();
                let bf16_q = q_form.name() == "bf16";
                if bf16_q {
                    (g.entries[0].inputs[0].ty.dtype, g.nodes[0].ty.dtype) =
                        (DType::Bf16, DType::Bf16);
                }
                let dev = fp8_dev(
                    Device::guess(&settings),
                    Pins::default().kept(kv_form).outputs(y_form),
                    Some(splits),
                );
                let plan = lower(&g, 0, &sizes, &dev).unwrap();
                assert_eq!(find_entry(&plan, "fast_gqa256_attend").0, want_entry);
                let views = if bf16_q { &views_bf16 } else { &views_f32 };
                let got = open(plan, &settings).unwrap().run(views).unwrap()[0]
                    .view()
                    .to_f32()
                    .unwrap();
                assert_close(
                    &format!("{want_entry} splits={splits} snap={snap}"),
                    &got,
                    expected,
                    tol,
                );
            }
        }
    }
}

fn snap_fp8(t: Tensor) -> Tensor {
    let shape = t.shape.clone();
    let vals: Vec<f32> = t
        .floats()
        .unwrap()
        .iter()
        .map(|&x| (x.clamp(-3.0, 3.0) * 4.0).round() * 0.25)
        .collect();
    Tensor::f32(shape, vals)
}

fn snap_nvfp4(t: Tensor) -> Tensor {
    // Exact E2M1 * 0.5 grid for lossless NVFP4 parity.
    const GRID: [f32; 8] = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0];
    let shape = t.shape.clone();
    let mut vals: Vec<f32> = t
        .floats()
        .unwrap()
        .iter()
        .map(|&x| {
            let ax = x.abs();
            let best = *GRID
                .iter()
                .min_by(|a, b| (ax - **a).abs().total_cmp(&(ax - **b).abs()))
                .unwrap();
            best.copysign(x)
        })
        .collect();
    for blk in vals.as_chunks_mut::<16>().0 {
        blk[0] = 3.0f32.copysign(if blk[0] == 0.0 { 1.0 } else { blk[0] });
    }
    Tensor::f32(shape, vals)
}

type Snap = fn(Tensor) -> Tensor;
type SnapCase = (&'static dyn Load, Snap, f32);
/// A position, a V value, and (pick slot, key) hits.
type SinkCall = (u32, f32, &'static [(usize, u32)]);

#[test]
fn gqa256_fp8_picks_holes() {
    // Non-multiple-of-32 picks, interior holes, empty tiles, empty rows.
    let forms: [SnapCase; 2] = [
        (FP8_FORM, snap_fp8, 1.0e-2),
        (NVFP4_FORM, snap_nvfp4, 1.5e-2),
    ];
    for (kv_form, snap, tol) in forms {
        for (picks, splits) in [
            (1usize, 1usize),
            (17, 1),
            (33, 1),
            (33, 2),
            (65, 1),
            (65, 3),
        ] {
            let (ctx, rows) = (96usize, 16usize);
            let sizes = [(Seqs, 1), (Context, ctx as u64), (Rows, rows as u64)];
            let g = ragged_graph(1, ctx as u64, rows as u64, 24, 2, picks as u64, false);
            let seed = 811 + picks as u64 * 13 + splits as u64;
            let [q_t, k_t, v_t] = qkv(&g, &sizes, seed, snap);
            let slots = vec![0u32; rows];
            let positions: Vec<u32> = (0..rows as u32).collect();
            let mut ids = vec![SKIP; rows * picks];
            for (r, &pos) in positions.iter().enumerate() {
                let row = &mut ids[r * picks..(r + 1) * picks];
                if r == rows - 1 {
                    continue;
                }
                if picks >= 65 && r == 4 {
                    // Empty leading and middle tiles, valid trailing tail.
                    row[64] = pos;
                    continue;
                }
                if picks >= 33 && r == 5 {
                    // Empty first tile, scattered hits in second tile.
                    row[32] = 0;
                    continue;
                }
                for (i, dst) in row.iter_mut().enumerate() {
                    if (i + r) % 3 == 0 {
                        *dst = ((pos as usize + i * 7) % (pos as usize + 1)) as u32;
                    }
                }
            }
            let feeds = pack_feeds(q_t, k_t, v_t, ids, slots, positions, picks);
            let want = run_kept(&g, &[], &mut Store::default(), 0, &feeds).unwrap();
            let expected = want[0].floats().unwrap();
            let views: Vec<_> = feeds.iter().map(Tensor::view).collect();

            for settings in cuda_runs!() {
                let dev = fp8_dev(
                    Device::guess(&settings),
                    Pins::all(BF16_FORM).kept(kv_form),
                    Some(splits),
                );
                let plan = lower(&g, 0, &sizes, &dev).unwrap();
                common::step_named(&plan, "fast_gqa256_attend");
                let got = open(plan, &settings).unwrap().run(&views).unwrap();
                assert_close(
                    &format!("{} picks={picks} splits={splits}", kv_form.name()),
                    got[0].floats().unwrap(),
                    expected,
                    tol,
                );
            }
        }
    }
}

#[test]
fn gqa256_fp8_sinks_splitk() {
    // Sinks across direct and split-K with empty splits.
    let mut sinks_data = vec![0.25f32; 24];
    sinks_data[0] = f32::NEG_INFINITY;
    sinks_data[7] = -1.5;
    sinks_data[15] = 2.0;
    sinks_data[23] = f32::NEG_INFINITY;
    let w_sink = Tensor::f32(vec![24], sinks_data);
    let z1 = |h, val| Tensor::f32(vec![1, h, 256], vec![val; h * 256]);

    for (picks, splits) in [(33usize, 1usize), (33, 2), (64, 2)] {
        let g = ragged_graph(1, 64, 1, 24, 2, picks as u64, true);
        let sizes = [(Seqs, 1), (Context, 64), (Rows, 1)];
        let calls: [SinkCall; 4] = [
            // Split 0 non-empty, split 1 empty.
            (0, 2.0, &[(0, 0)]),
            // Empty split 0 checks stale partials.
            (1, 3.0, &[(32, 0)]),
            // Both splits non-empty.
            (2, 1.5, &[(1, 0), (32, 1)]),
            // Both splits empty.
            (3, 4.0, &[]),
        ];
        let mut store = Store::default();
        let mut ref_outs = Vec::new();
        let mut feed_sets = Vec::new();
        for (pos, vval, hits) in calls {
            let mut ids = vec![SKIP; picks];
            for &(at, key) in hits {
                ids[at] = key;
            }
            let f = vec![
                z1(24, 0.25),
                z1(2, 0.125),
                z1(2, vval),
                Tensor::u32(vec![1, picks], ids),
                Tensor::u32(vec![1], vec![0]),
                Tensor::u32(vec![1], vec![pos]),
            ];
            let out = run_kept(&g, std::slice::from_ref(&w_sink), &mut store, 0, &f).unwrap();
            ref_outs.push(out);
            feed_sets.push(f);
        }

        for settings in cuda_runs!() {
            for (kv_form, tol) in [(FP8_FORM, 3.0e-2f32), (NVFP4_FORM, 5.0e-2)] {
                let dev = fp8_dev(
                    Device::guess(&settings),
                    Pins::all(F32_FORM).kept(kv_form),
                    Some(splits),
                );
                let plan = lower(&g, 0, &sizes, &dev).unwrap();
                if splits > 1 {
                    common::step_named(&plan, "fast_gqa256_reduce");
                }
                let mut runner = open(plan, &settings).unwrap();
                runner.load(0, w_sink.view()).unwrap();
                for (ci, (feeds, want)) in feed_sets.iter().zip(&ref_outs).enumerate() {
                    let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
                    let got = runner.run(&views).unwrap();
                    assert_close(
                        &format!(
                            "{} sinks picks={picks} splits={splits} call={ci}",
                            kv_form.name()
                        ),
                        got[0].floats().unwrap(),
                        want[0].floats().unwrap(),
                        tol,
                    );
                }
            }
        }
    }
}

#[test]
fn gqa256_fp8_range_nan() {
    // Extreme BF16 query dynamic range and NaN score propagation.
    let g = ragged_graph(1, 64, 1, 24, 2, 32, false);
    let sizes = [(Seqs, 1), (Context, 64), (Rows, 1)];
    let mut q_vec = vec![0.0f32; 24 * 256];
    let mut k_vec = vec![0.0f32; 2 * 256];
    let v_vec = vec![3.0f32; 2 * 256];
    for h in 0..24 {
        q_vec[h * 256] = 1.0e10;
        q_vec[h * 256 + 1] = 1.0;
    }
    for kh in 0..2 {
        k_vec[kh * 256 + 1] = 1.0;
    }
    let mut ids = vec![SKIP; 32];
    ids[0] = 0;
    let feeds_of = |q: Vec<f32>| {
        let f = |shape: Vec<usize>, vals: &[f32]| Tensor::f32(shape, vals.to_vec());
        let (k, v) = (f(vec![1, 2, 256], &k_vec), f(vec![1, 2, 256], &v_vec));
        pack_feeds(
            f(vec![1, 24, 256], &q),
            k,
            v,
            ids.clone(),
            vec![0],
            vec![0],
            32,
        )
    };
    let feeds_range = feeds_of(q_vec.clone());
    let exp_range = run_kept(&g, &[], &mut Store::default(), 0, &feeds_range).unwrap();
    let views_range: Vec<_> = feeds_range.iter().map(Tensor::view).collect();

    // Inject NaN on head 5 only.
    let mut q_nan = q_vec;
    q_nan[5 * 256 + 1] = f32::NAN;
    let feeds_nan = feeds_of(q_nan);
    let views_nan: Vec<_> = feeds_nan.iter().map(Tensor::view).collect();

    for settings in cuda_runs!() {
        for kv_form in [FP8_FORM, NVFP4_FORM] {
            let dev = fp8_dev(
                Device::guess(&settings),
                Pins::all(F32_FORM).kept(kv_form),
                None,
            );
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            let got_r = open(plan.clone(), &settings)
                .unwrap()
                .run(&views_range)
                .unwrap();
            assert_close(
                &format!("{} extreme range", kv_form.name()),
                got_r[0].floats().unwrap(),
                exp_range[0].floats().unwrap(),
                1.0e-2,
            );
            let got_n = open(plan, &settings).unwrap().run(&views_nan).unwrap();
            let out = got_n[0].floats().unwrap();
            assert!(out[5 * 256..6 * 256].iter().all(|v| v.is_nan()));
            assert!(out[0..256].iter().all(|v| (*v - 3.0).abs() <= 1.0e-2));
        }
    }
}

#[test]
fn gqa256_fp8_layouts_host() {
    // RING, DENSE, PAGED16, and mixed TIER_HOST + VRAM tile parity.
    let (ctx, rows, picks) = (64usize, 32usize, 32usize);
    let sizes = [(Seqs, 1), (Context, ctx as u64), (Rows, rows as u64)];
    let g = ragged_graph(1, ctx as u64, rows as u64, 24, 2, picks as u64, false);
    let [q_t, k_t, v_t] = qkv(&g, &sizes, 919, |t| t);
    let mut ids = vec![SKIP; rows * picks];
    for r in 0..rows {
        for i in 0..=r {
            ids[r * picks + i] = i as u32;
        }
    }
    let feeds = pack_feeds(
        q_t,
        k_t,
        v_t,
        ids,
        vec![0u32; rows],
        (0..rows as u32).collect(),
        picks,
    );
    let want = run_kept(&g, &[], &mut Store::default(), 0, &feeds).unwrap();
    let expected = want[0].floats().unwrap();
    let views: Vec<_> = feeds.iter().map(Tensor::view).collect();

    for settings in cuda_runs!() {
        for (kv_form, tol, host_tol) in [
            (FP8_FORM, 4.0e-2f32, 1.0e-2f32),
            (NVFP4_FORM, 2.5e-1, 5.0e-2),
        ] {
            for (label, layout) in [
                ("dense", kept::DENSE),
                ("ring", kept::RING),
                ("paged16", &kept::PAGED16),
            ] {
                let mut dev = fp8_dev(
                    Device::guess(&settings),
                    Pins::all(BF16_FORM).kept(kv_form),
                    None,
                );
                dev.kept = layout;
                let mut runner = open(lower(&g, 0, &sizes, &dev).unwrap(), &settings).unwrap();
                if label == "paged16" {
                    reverse_pages(runner.as_mut()).unwrap();
                }
                let got = runner.run(&views).unwrap();
                assert_close(
                    &format!("{} {label}", kv_form.name()),
                    got[0].floats().unwrap(),
                    expected,
                    tol,
                );
            }

            // Mixed TIER_HOST (page 0 zeroed, VRAM poisoned) + VRAM (page 1).
            let g_host = ragged_graph(1, 32, 1, 24, 2, 32, false);
            let h_sizes = [(Seqs, 1), (Context, 32), (Rows, 1)];
            let mut dev = fp8_dev(
                Device::guess(&settings),
                Pins::all(F32_FORM).kept(kv_form),
                None,
            );
            dev.kept = &kept::PAGED16;
            let plan = lower(&g_host, 0, &h_sizes, &dev).unwrap();
            let mut runner = open(plan.clone(), &settings).unwrap();
            if runner.open_host_kv(2, 16, Backed::Lead).unwrap() == HostPool::None {
                continue;
            }
            let z1 = |h, val| Tensor::f32(vec![1, h, 256], vec![val; h * 256]);
            let one_step = |k: f32, v: f32, ids: Vec<u32>, pos: u32| {
                pack_feeds(z1(24, 1.0), z1(2, k), z1(2, v), ids, vec![0], vec![pos], 32)
            };
            // Populate VRAM page 0 with poisoned K and V.
            upload_pages(runner.as_mut(), &plan, &[0, 1]);
            let mut ids_p0 = vec![SKIP; 32];
            ids_p0[0] = 0;
            let f_p = one_step(4.0, 8.0, ids_p0, 0);
            let v_p: Vec<_> = f_p.iter().map(Tensor::view).collect();
            runner.run(&v_p).unwrap();

            // Remap page 0 to zeroed host tier.
            upload_pages(runner.as_mut(), &plan, &[TIER_HOST_BIT, 1]);
            let mut ids_m = vec![SKIP; 32];
            (ids_m[0], ids_m[1]) = (0, 16);
            let f_m = one_step(0.0, 2.0, ids_m, 16);
            let v_m: Vec<_> = f_m.iter().map(Tensor::view).collect();
            let got = runner.run(&v_m).unwrap();
            let out = got[0].floats().unwrap();
            assert_close(
                &format!("{} tier_host mixed tile", kv_form.name()),
                out,
                &vec![1.0f32; out.len()],
                host_tol,
            );
        }
    }
}

#[test]
fn gqa256_fp8_accum() {
    // Cancellation witness and small BF16 Q (~1e-6) parity.
    let sizes = [(Seqs, 1), (Context, 32), (Rows, 2)];
    let g_cancel = ragged_graph(1, 32, 2, 24, 2, 32, false);
    let mut k_c = vec![0.0f32; 2 * 2 * 256];
    let mut v_c = vec![0.0f32; 2 * 2 * 256];
    for row in 0..2 {
        for kh in 0..2 {
            let b = (row * 2 + kh) * 256;
            for d in 0..16 {
                k_c[b + d] = 448.0;
                k_c[b + 64 + d] = -448.0;
            }
            if row == 1 {
                k_c[b + 63] = 1.0;
                v_c[b..b + 256].fill(1.0);
            }
        }
    }
    let mut ids = vec![SKIP; 64];
    (ids[0], ids[32], ids[33]) = (0, 0, 1);
    let feeds_c = pack_feeds(
        Tensor::f32(vec![2, 24, 256], vec![16.0; 2 * 24 * 256]),
        Tensor::f32(vec![2, 2, 256], k_c),
        Tensor::f32(vec![2, 2, 256], v_c),
        ids.clone(),
        vec![0, 0],
        vec![0, 1],
        32,
    );
    let want_c = run_kept(&g_cancel, &[], &mut Store::default(), 0, &feeds_c).unwrap();
    let vc: Vec<_> = feeds_c.iter().map(Tensor::view).collect();

    let g_small = with_scale(ragged_graph(1, 32, 2, 24, 2, 32, false), 10.0);
    let mut k_s = vec![0.0f32; 2 * 2 * 256];
    let mut v_s = vec![0.0f32; 2 * 2 * 256];
    k_s[2 * 256..].fill(448.0);
    v_s[2 * 256..].fill(2.0);
    let feeds_s = pack_feeds(
        Tensor::f32(vec![2, 24, 256], vec![1.0e-6; 2 * 24 * 256]),
        Tensor::f32(vec![2, 2, 256], k_s),
        Tensor::f32(vec![2, 2, 256], v_s),
        ids,
        vec![0, 0],
        vec![0, 1],
        32,
    );
    let want_s = run_kept(&g_small, &[], &mut Store::default(), 0, &feeds_s).unwrap();
    let vs: Vec<_> = feeds_s.iter().map(Tensor::view).collect();

    // Long-tail exp(-18) softmax weight survives BF16 P.
    let picks_t = 2051usize;
    let g_tail = ragged_graph(1, 32, 2, 24, 2, picks_t as u64, false);
    let (mut q_t, mut k_t, mut v_t) = (
        vec![0.0f32; 2 * 24 * 256],
        vec![0.0f32; 2 * 2 * 256],
        vec![0.0f32; 2 * 2 * 256],
    );
    (0..24).for_each(|h| q_t[(24 + h) * 256] = 16.0);
    for kh in 0..2 {
        k_t[(2 + kh) * 256] = -18.0;
        v_t[(2 + kh) * 256..(3 + kh) * 256].fill(448.0);
    }
    let mut ids_t = vec![SKIP; 2 * picks_t];
    (ids_t[0], ids_t[picks_t]) = (0, 0);
    ids_t[picks_t + 1..2 * picks_t].fill(1);
    let feeds_t = pack_feeds(
        Tensor::f32(vec![2, 24, 256], q_t),
        Tensor::f32(vec![2, 2, 256], k_t),
        Tensor::f32(vec![2, 2, 256], v_t),
        ids_t,
        vec![0, 0],
        vec![0, 1],
        picks_t,
    );
    let want_t = run_kept(&g_tail, &[], &mut Store::default(), 0, &feeds_t).unwrap();
    let vt: Vec<_> = feeds_t.iter().map(Tensor::view).collect();

    for settings in cuda_runs!() {
        let mut dev = fp8_dev(
            Device::guess(&settings),
            Pins::all(F32_FORM).kept(FP8_FORM),
            None,
        );
        let run1 = |g: &Graph, d: &Device, v: &[_]| {
            open(lower(g, 0, &sizes, d).unwrap(), &settings)
                .unwrap()
                .run(v)
                .unwrap()
        };
        assert_close(
            "cancel",
            run1(&g_cancel, &dev, &vc)[0].floats().unwrap(),
            want_c[0].floats().unwrap(),
            1.0e-2,
        );
        assert_close(
            "small q",
            run1(&g_small, &dev, &vs)[0].floats().unwrap(),
            want_s[0].floats().unwrap(),
            2.0e-2,
        );
        dev.knobs.parse("fast_gqa256_attend:splits=1").unwrap();
        let got_t = run1(&g_tail, &dev, &vt);
        let out_t = got_t[0].floats().unwrap();
        assert!(out_t[24 * 256..].iter().all(|&v| v > 0.010));
        assert_close("long-tail p", out_t, want_t[0].floats().unwrap(), 2.0e-3);
    }
}

#[test]
fn gqa256_fp8_ring_wrap() {
    // Stress >8 consecutive leading and internal empty tiles.
    let forms: [SnapCase; 2] = [
        (FP8_FORM, snap_fp8, 1.0e-2),
        (NVFP4_FORM, snap_nvfp4, 1.5e-2),
    ];
    for (kv_form, snap, tol) in forms {
        let (ctx, rows, picks) = (64usize, 16usize, 640usize);
        let sizes = [(Seqs, 1), (Context, ctx as u64), (Rows, rows as u64)];
        let g = ragged_graph(1, ctx as u64, rows as u64, 24, 2, picks as u64, false);
        let [q_t, k_t, v_t] = qkv(&g, &sizes, 1021, snap);
        let positions: Vec<u32> = (0..rows as u32).collect();
        let mut ids = vec![SKIP; rows * picks];
        for (r, &pos) in positions.iter().enumerate() {
            let row = &mut ids[r * picks..(r + 1) * picks];
            match r % 4 {
                0 => (row[384], row[423], row[639]) = (0, pos, pos / 2),
                1 => (row[3], row[421], row[577]) = (0, pos, pos / 2),
                2 => (row[105], row[416], row[620]) = (pos, 0, pos / 2),
                _ => {}
            }
        }
        let feeds = pack_feeds(q_t, k_t, v_t, ids, vec![0; rows], positions, picks);
        let want = run_kept(&g, &[], &mut Store::default(), 0, &feeds).unwrap();
        let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
        for settings in cuda_runs!() {
            for splits in [1usize, 2] {
                let base = fp8_dev(
                    Device::guess(&settings),
                    Pins::all(BF16_FORM).kept(kv_form),
                    Some(splits),
                );
                let has_mma = kv_form.name() == "fp8"
                    && base
                        .platform
                        .row
                        .as_ref()
                        .is_some_and(|r| r.mxfp8_tile.is_some());
                for fp8_mma in [false, true] {
                    if fp8_mma && !has_mma {
                        continue;
                    }
                    let mut dev = base.clone();
                    if fp8_mma {
                        dev.knobs.parse("fast_gqa256_attend:fp8_mma=1").unwrap();
                    }
                    let mut runner = open(lower(&g, 0, &sizes, &dev).unwrap(), &settings).unwrap();
                    let t = if fp8_mma { tol.max(3.0e-2) } else { tol };
                    for rep in 0..8 {
                        let got = runner.run(&views).unwrap();
                        assert_close(
                            &format!(
                                "{} ring mma={fp8_mma} splits={splits} rep={rep}",
                                kv_form.name()
                            ),
                            got[0].floats().unwrap(),
                            want[0].floats().unwrap(),
                            t,
                        );
                    }
                }
            }
        }
    }
}
