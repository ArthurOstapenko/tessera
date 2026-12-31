//! Metal tree GQA and compaction lowering and parity tests.

mod common;

use common::{after, attn_inputs, chain, fl, gqa_graph, lp, lp2, max_diff, run_seq};
use tessera_device::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{Graph, Mask};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::{Device, Pins, Platform, kept, lower};
use tessera_rule_cases::testing::{gpu_runs, has_step};
use tessera_rules as _;
use tessera_tree_attn::tree_meta;

fn build(ctx: u64, dims: [u64; 3], mask: Mask, pk: u64, sk: bool) -> Graph {
    gqa_graph(1, ctx, dims, mask, (pk > 0).then_some(pk), usize::from(sk))
}

/// GQA inputs with `pk` picked ids. Each fifth is empty.
fn mk(
    dims: [usize; 3],
    rows: [Vec<u32>; 3],
    [hi, pk]: [usize; 2],
    sk: bool,
    seed: u64,
) -> Vec<Tensor> {
    let r = rows[1].len();
    let mut xs = attn_inputs(dims, 2, rows, usize::from(sk), seed);
    if pk > 0 {
        let f = |j| match j % 5 {
            4 => u32::MAX,
            _ => ((j * 3) % hi) as u32,
        };
        let ids = (0..r).flat_map(|_| (0..pk).map(f)).collect();
        xs.push(Tensor::u32(vec![r, pk], ids));
    }
    xs
}

#[test]
fn metal_lowering_selects_native() {
    let plat = Platform::preset("metal", "applegpu_g16s").unwrap();
    let (mma, vec) = ("metal_tree_gqa_mma", "metal_tree_gqa_vec");
    let chk = |kv, mask, dims, pk, want| {
        let g = build(2048, dims, mask, pk, false);
        let d = Device::default()
            .on(plat.clone())
            .pinned(Pins::all(F32_FORM).kept(kv));
        let p = lp(&g, 16, 540, &d);
        assert!(has_step(&p, want) && !has_step(&p, "tree_attend_portable"));
        let c1 = lower(&g, 1, &[(Rows, 8)], &d).unwrap();
        let c2 = lower(&g, 1, &[(Rows, 72)], &d).unwrap();
        assert!(has_step(&c1, "metal_kv_compact") && has_step(&c2, "metal_kv_compact_read"));
    };
    chk(FP8_FORM, Mask::Back(511), [24, 8, 128], 0, mma);
    chk(BF16_FORM, Mask::Causal, [24, 8, 128], 0, mma);
    chk(FP8_FORM, Mask::Causal, [16, 1, 256], 64, mma);
    chk(F32_FORM, Mask::Back(255), [24, 8, 128], 0, vec);
    let mut m4 = plat;
    (m4.limits.msl_bfloat, m4.limits.tensor_ops) = (true, true);
    for (kv, rows, pk, want) in [
        (BF16_FORM, 16, 0, "metal_tree_gqa_tx"),
        (FP8_FORM, 16, 0, "metal_tree_gqa_tx"),
        (BF16_FORM, 2, 0, mma),
        (BF16_FORM, 16, 64, mma),
    ] {
        let g = build(2048, [32, 2, 128], Mask::Causal, pk, false);
        let d = Device::default()
            .on(m4.clone())
            .pinned(Pins::all(BF16_FORM).kept(kv));
        assert!(has_step(&lp(&g, rows, 540, &d), want));
    }
}

#[test]
fn metal_tree_gqa_parity() {
    let Some(s) = gpu_runs(Backend::Metal) else {
        return;
    };
    let par: &[i32] = &[-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let run = |a: [usize; 7], mask, kv: &'static dyn Stored, io| {
        let [h, kvh, d, pre_n, m, pk, flags] = a;
        let (sk, pg, nc) = ((flags & 1) != 0, (flags & 2) != 0, (flags & 4) != 0);
        let ctx = (pre_n + m + 16) as u64;
        let g = build(ctx, [h as u64, kvh as u64, d as u64], mask, pk as u64, sk);
        let mkd = |f, fav: Option<&str>| {
            let mut dv = Device::guess(&s).pinned(Pins::all(f).kept(kv));
            if pg {
                dv.kept = &kept::PAGED16;
            }
            fav.map_or(dv.clone(), |r| dv.favoring(r))
        };
        let (dm, dc) = (mkd(io, None), mkd(F32_FORM, Some("cpu_tree_attend")));
        let (p, c) = (lp2(&g, pre_n, m, &dm), lp2(&g, pre_n, m, &dc));
        assert!(!has_step(&p[1], "tree_attend_portable"));
        if dm.platform.limits.tensor_ops && d == 128 && (h / kvh).is_multiple_of(16) && pk == 0 {
            assert!(has_step(&p[1], "metal_tree_gqa_tx"));
        }
        let pre = mk([h, kvh, d], chain(pre_n), [pre_n, pk], sk, 7);
        let full = (1u64 << m) - 1;
        let meta = if nc {
            [pre_n as u32, full as u32, (full >> 32) as u32].repeat(m)
        } else {
            tree_meta(pre_n as u32, &par[..m])
        };
        let tr = mk([h, kvh, d], after(pre_n, meta), [pre_n + m, pk], sk, 19);
        let got = run_seq(&s, &p.each_ref(), &[&pre, &tr], pg);
        let exp = run_seq(&s, &c.each_ref(), &[&pre, &tr], pg);
        let tol = if kv.name() == "f32" { 1e-5 } else { 8e-3 };
        let diff = max_diff(fl(&got[1]), fl(&exp[1]));
        assert!(diff <= tol, "{}/{pre_n}: {diff} > {tol}", kv.name());
    };
    let (f3, bf, fp) = (F32_FORM, BF16_FORM, FP8_FORM);
    run([24, 8, 128, 28, 16, 0, 4], Mask::Back(511), fp, f3);
    run([24, 8, 128, 524, 16, 0, 6], Mask::Back(511), fp, bf);
    run([24, 8, 128, 2225, 16, 0, 0], Mask::Causal, bf, f3);
    run([24, 8, 128, 4096, 8, 0, 3], Mask::Causal, fp, f3);
    run([16, 1, 256, 288, 6, 96, 0], Mask::Causal, fp, f3);
    run([8, 2, 64, 64, 12, 0, 1], Mask::Back(31), f3, f3);
    // Metal 4 BQ=128 paths: group=16, paged/dense, bf16/fp8, sinks, partial TG.
    run([32, 2, 128, 2225, 16, 0, 2], Mask::Causal, bf, bf);
    run([32, 2, 128, 524, 16, 0, 4], Mask::Back(511), fp, f3);
    run([32, 2, 128, 4096, 8, 0, 3], Mask::Causal, bf, f3);
    run([32, 2, 128, 200, 4, 0, 0], Mask::Causal, bf, bf);
    run([32, 2, 128, 96, 4, 0, 0], Mask::Causal, bf, bf);
}

#[test]
fn metal_tree_tx_multislot() {
    let Some(s) = gpu_runs(Backend::Metal) else {
        return;
    };
    let mut dm = Device::guess(&s).pinned(Pins::all(BF16_FORM).kept(BF16_FORM));
    if !dm.platform.limits.tensor_ops {
        return;
    }
    dm.kept = &kept::PAGED16;
    let mut dc = Device::guess(&s)
        .pinned(Pins::all(F32_FORM).kept(BF16_FORM))
        .favoring("cpu_tree_attend");
    dc.kept = &kept::PAGED16;
    let g = gqa_graph(2, 640, [32, 2, 128], Mask::Causal, None, 0);
    let (p, c) = (lp2(&g, 512, 12, &dm), lp2(&g, 512, 12, &dc));
    assert!(has_step(&p[1], "metal_tree_gqa_tx"));
    let pre_sl: Vec<u32> = (0..512).map(|i| (i / 256) as u32).collect();
    let pre_po: Vec<u32> = (0..512).map(|i| (i % 256) as u32).collect();
    let pre_mt: Vec<u32> = pre_po.iter().flat_map(|&p| [p + 1, 0, 0]).collect();
    let pre = mk([32, 2, 128], [pre_sl, pre_po, pre_mt], [512, 0], false, 31);
    let par = [-1, 0, 0, 1, 2, 3];
    let mut sl = Vec::with_capacity(12);
    let mut po = Vec::with_capacity(12);
    let mut mt = Vec::with_capacity(36);
    for slot in 0..2u32 {
        sl.extend([slot; 6]);
        po.extend(256..262u32);
        mt.extend(tree_meta(256, &par));
    }
    let tr = mk([32, 2, 128], [sl, po, mt], [262, 0], false, 47);
    let got = run_seq(&s, &p.each_ref(), &[&pre, &tr], true);
    let exp = run_seq(&s, &c.each_ref(), &[&pre, &tr], true);
    let diff = max_diff(fl(&got[1]), fl(&exp[1]));
    assert!(diff <= 8e-3, "tx multislot: {diff} > 0.008");
}

#[test]
fn metal_kv_compact_parity() {
    let Some(s) = gpu_runs(Backend::Metal) else {
        return;
    };
    let g = build(128, [8, 2, 64], Mask::Causal, 0, false);
    for (pg, rc) in [(false, 4usize), (true, 4), (false, 72)] {
        let mut d = Device::guess(&s).pinned(Pins::all(F32_FORM).kept(BF16_FORM));
        if pg {
            d.kept = &kept::PAGED16;
        }
        let n = rc + 16;
        let p1 = lower(&g, 1, &[(Rows, rc as u64)], &d).unwrap();
        let (p0, p2) = (lp(&g, n, n, &d), lp(&g, 1, rc + 1, &d));
        let pre = mk([8, 2, 64], chain(n), [n, 0], false, 11);
        let r32 = |off| Tensor::u32(vec![rc], (0..rc as u32).map(|i| i + off).collect());
        let cmp = vec![Tensor::u32(vec![rc], vec![0; rc]), r32(3), r32(0)];
        let last = [vec![0], vec![rc as u32], vec![rc as u32, 1, 0]];
        let dec = mk([8, 2, 64], last, [rc + 1, 0], false, 29);
        let mut st = Store::default();
        let _ = run_kept(&g, &[], &mut st, 0, &pre).unwrap();
        let _ = run_kept(&g, &[], &mut st, 1, &cmp).unwrap();
        let exp = run_kept(&g, &[], &mut st, 0, &dec).unwrap();
        let got = run_seq(&s, &[&p0, &p1, &p2], &[&pre, &cmp, &dec], pg);
        let diff = max_diff(fl(&got[2]), fl(&exp));
        assert!(diff <= 8e-3, "cmp/{pg}/{rc}: {diff} > 0.008");
    }
}
