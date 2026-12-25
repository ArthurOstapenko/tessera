//! Shared-KV FP8 GQA-256 NaN-isolation and split-K tests.

mod common;

use common::qsa::{
    QsaSpec, ShareRun, base_fp8_dev, has_fp8_mma, ones_idx, pack_qsa_feeds, qsa_gqa256_graph,
    share_dev_splits, unit_kn,
};
use common::{assert_close, snap_fp8};
use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_cuda_gqa256 as _;
use tessera_cuda_rocm_qsa as _;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Pins, kept};
use tessera_rule_cases::testing::cuda::cuda_runs;
use tessera_testkit::{Noise, fill};

#[test]
fn gqa256_share_nan_isolation() {
    // E4M3 NaN must not leak across rows, slots, or tiles.
    let (seqs, ctx, rows, heads, budget) = (3usize, 128usize, 8usize, 16usize, 128u32);
    let sizes = [
        (Seqs, seqs as u64),
        (Context, ctx as u64),
        (Rows, rows as u64),
    ];
    let g = qsa_gqa256_graph(QsaSpec::basic(
        seqs as u64,
        ctx as u64,
        rows as u64,
        heads as u64,
        budget,
    ));
    let kn = unit_kn();
    let (pos_nan, neg_nan) = (f32::from_bits(0x7FC0_0000), f32::from_bits(0xFFC0_0000));
    let nan_dims = [0usize, 1, 7, 17, 128, 255];
    let mut noise = Noise(0x9A9_1501);
    let mut make_step =
        |slot_ids: Vec<u32>, pos_ids: Vec<u32>, v_nan: &[(usize, f32)], k_nan: &[(usize, f32)]| {
            let mut draw =
                |i: usize| fill(&g, &g.entries[0].inputs[i].ty, &sizes, &mut noise).unwrap();
            let q = draw(0);
            let mut kv = [
                snap_fp8(draw(1)).floats().unwrap().to_vec(),
                snap_fp8(draw(2)).floats().unwrap().to_vec(),
            ];
            for (buf, spec) in kv.iter_mut().zip([k_nan, v_nan]) {
                for &(r, val) in spec {
                    for kh in 0..2usize {
                        for &d in &nan_dims {
                            buf[(r * 2 + kh) * 256 + d] = val;
                        }
                    }
                }
            }
            let (iq, ik) = ones_idx(rows);
            pack_qsa_feeds(
                [
                    q,
                    Tensor::f32(vec![rows, 2, 256], std::mem::take(&mut kv[0])),
                    Tensor::f32(vec![rows, 2, 256], std::mem::take(&mut kv[1])),
                    iq,
                    ik,
                ],
                slot_ids,
                pos_ids,
            )
        };

    let mut runs = Vec::new();
    // Slot 0: +NaN V at 4..8, clean tile 1.
    runs.push(make_step(
        vec![0; rows],
        (0..8).collect(),
        &[(4, pos_nan), (5, pos_nan), (6, pos_nan), (7, pos_nan)],
        &[],
    ));
    for (slot, cs) in [(0u32, 1u32..6), (1, 0..6), (2, 0..5)] {
        for c in cs {
            runs.push(make_step(
                vec![slot; rows],
                (c * 8..(c + 1) * 8).collect(),
                &[],
                &[],
            ));
        }
    }
    // Slot 2: -NaN V at 40..44, +NaN K at 44..48.
    runs.push(make_step(
        vec![2; rows],
        (40..48).collect(),
        &[(0, neg_nan), (1, neg_nan), (2, neg_nan), (3, neg_nan)],
        &[(4, pos_nan), (5, pos_nan), (6, pos_nan), (7, pos_nan)],
    ));
    // Mixed query batch: even rows clean, odd rows poisoned.
    runs.push(make_step(
        vec![0, 0, 1, 2, 1, 2, 2, 2],
        vec![3, 47, 39, 43, 47, 47, 38, 42],
        &[],
        &[],
    ));
    let refs: Vec<&[Tensor]> = runs.iter().map(|r| r.as_slice()).collect();
    let row_elems = heads * 256;
    let pins = Pins::default().kept(FP8_FORM).outputs(F32_FORM);

    for settings in cuda_runs().into_iter().filter(has_fp8_mma) {
        let ctx_run = ShareRun {
            graph: &g,
            sizes: &sizes,
            settings: &settings,
            kn: &kn,
        };
        let base_dev = base_fp8_dev(&settings, pins.clone());
        let want = ctx_run.run(&base_dev, false, &refs, "tessera_gqa256_attend_fp8");
        let want_f32 = want[0].floats().unwrap();
        for sr in [2usize, 4, 8] {
            for splits in [1usize, 2] {
                let dev = share_dev_splits(&settings, pins.clone(), sr, splits);
                let got = ctx_run.run(
                    &dev,
                    false,
                    &refs,
                    &format!("tessera_gqa256_attend_fp8_share{sr}"),
                );
                let got_f32 = got[0].floats().unwrap();
                for r in [0usize, 2, 4, 6] {
                    let g_row = &got_f32[r * row_elems..(r + 1) * row_elems];
                    assert!(
                        g_row.iter().all(|v| v.is_finite()),
                        "share{sr} s={splits} r={r}: NaN leak"
                    );
                    assert_close(
                        &format!("nan share{sr} s={splits} r={r}"),
                        g_row,
                        &want_f32[r * row_elems..(r + 1) * row_elems],
                        3.5e-2,
                    );
                }
                for r in [1usize, 3, 5, 7] {
                    let g_row = &got_f32[r * row_elems..(r + 1) * row_elems];
                    for &d in &nan_dims {
                        assert!(
                            g_row[d].is_nan(),
                            "share{sr} s={splits} r={r} d={d}: expected NaN"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn gqa256_share_splitk() {
    // Split-K parity: ring wraparound, empty splits, F32/BF16, dense/paged16.
    let (ctx, rows, heads, budget) = (800usize, 16usize, 16usize, 800u32);
    let sizes = [(Seqs, 1), (Context, ctx as u64), (Rows, rows as u64)];
    let g = qsa_gqa256_graph(QsaSpec::basic(
        1,
        ctx as u64,
        rows as u64,
        heads as u64,
        budget,
    ));
    let kn = unit_kn();
    let mut noise = Noise(0x5B17_C0DE);
    let runs: Vec<[Tensor; 7]> = (0..ctx / rows)
        .map(|c| {
            let mut draw =
                |i: usize| fill(&g, &g.entries[0].inputs[i].ty, &sizes, &mut noise).unwrap();
            let (iq, ik) = ones_idx(rows);
            let pos = ((c * rows) as u32..((c + 1) * rows) as u32).collect();
            pack_qsa_feeds(
                [draw(0), snap_fp8(draw(1)), snap_fp8(draw(2)), iq, ik],
                vec![0; rows],
                pos,
            )
        })
        .collect();
    let full: Vec<&[Tensor]> = runs.iter().map(|r| r.as_slice()).collect();
    let short = [runs[0].as_slice()];
    let pins_f32 = Pins::default().kept(FP8_FORM).outputs(F32_FORM);
    let pins_bf16 = Pins::default().kept(FP8_FORM).outputs(BF16_FORM);

    for settings in cuda_runs().into_iter().filter(has_fp8_mma) {
        let ctx_run = ShareRun {
            graph: &g,
            sizes: &sizes,
            settings: &settings,
            kn: &kn,
        };
        let base_dev = base_fp8_dev(&settings, pins_f32.clone());
        let want_full = ctx_run.run(&base_dev, false, &full, "tessera_gqa256_attend_fp8");
        let want_short = ctx_run.run(&base_dev, false, &short, "tessera_gqa256_attend_fp8");
        for sr in [2usize, 4, 8] {
            let entry = format!("tessera_gqa256_attend_fp8_share{sr}");
            for (splits, pins, tag, layout) in [
                (2usize, pins_f32.clone(), "dense_f32", kept::DENSE),
                (3usize, pins_bf16.clone(), "paged16_bf16", &kept::PAGED16),
                (4usize, pins_bf16.clone(), "dense_bf16", kept::DENSE),
            ] {
                let mut dev = share_dev_splits(&settings, pins, sr, splits);
                dev.kept = layout;
                let got = ctx_run.run(&dev, tag.starts_with("paged16"), &full, &entry);
                assert_close(
                    &format!("splitk share{sr} s={splits} {tag}"),
                    &got[0].view().to_f32().unwrap(),
                    want_full[0].floats().unwrap(),
                    3.5e-2,
                );
            }
            let dev_empty = share_dev_splits(&settings, pins_bf16.clone(), sr, 8);
            let got = ctx_run.run(&dev_empty, false, &short, &entry);
            assert_close(
                &format!("splitk_empty share{sr}"),
                &got[0].view().to_f32().unwrap(),
                want_short[0].floats().unwrap(),
                3.5e-2,
            );
        }
    }
}
