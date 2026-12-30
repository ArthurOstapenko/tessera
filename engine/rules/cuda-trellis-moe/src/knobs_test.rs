use super::moe_decode_pick::{
    DecodeMoeTune, dec_pick, decode_slots, eff_split_k, fused_gu_pick, pick_split_k, push_dec_prune,
};
use super::moe_prefill::{PrefillMoeTune, pf_pick_for, push_pf_prune};
use super::{Pick, plan_target};
use crate::U32_MOST;
use tessera_graph::{Dim, DimName::Rows, Graph};
use tessera_lower::kept::Dense;
use tessera_lower::{Pins, Tree};
use tessera_testkit::graphs::linear;
/// A tree for `chip` with knobs from `specs`.
fn chip_tree<'a>(g: &'a Graph, rows: u64, chip: &str, specs: &[impl AsRef<str>]) -> Tree<'a> {
    let mut tree = Tree::new(g, 0, &[(Rows, rows)], &Pins::default(), &Dense).unwrap();
    for spec in specs {
        tree.knobs.parse(spec.as_ref()).unwrap();
    }
    tree.chip = chip.into();
    tree
}
#[test]
fn scoped_moe_knobs() {
    let g = linear(&[Dim::bounded(Rows, 64)], 128, 128);
    for (chip, rpe, sw, fsk, fsk_wide, dec) in [
        ("sm_120", 1, 1, 0, 4, (U32_MOST as usize, 2, 2)),
        ("sm_121", 2, 1, 8, 6, (U32_MOST as usize, 2, 2)),
        ("sm_90", 0, 0, 0, 0, (8, 0, 4)),
    ] {
        let t = chip_tree(&g, 512, chip, &[] as &[&str]);
        let tgt = plan_target(&t, 512);
        let pf = PrefillMoeTune::at(&t.knobs, tgt);
        let dm = DecodeMoeTune::at(&t.knobs, tgt);
        assert_eq!(pf.int8_f16(), 0, "{chip}");
        assert_eq!(pf.fuse_f16_max_rpe(), (chip == "sm_120").then_some(24));
        let pfv = [pf.min_rows_per_expert(), pf.down_swizzle()];
        let dmv = [dm.fc1_split_k(), dm.fc1_split_k_wide()];
        assert_eq!((pfv, dmv), ([rpe, sw], [fsk, fsk_wide]), "{chip}");
        let dec_rows = (dm.max_rows(), dm.max_rows_per_expert(), dm.group_min_rows());
        assert_eq!(dec_rows, dec, "{chip}");
        if chip == "sm_121" {
            let rpe = (pf.bm16_max_rpe(), pf.bm32_max_rpe(), pf.fuse_wide_max_rpe());
            assert_eq!(rpe, (11, 28, 24));
            let dn = (
                pf.single_ob_max_k(),
                pf.single_ob_max_mb(),
                pf.swizzle_wide_mb(),
            );
            assert_eq!(dn, (1536, 12, 10));
        }
    }
    for (ovr, want) in [
        (&[] as &[&str], [8, 7, 6]),
        (&["fc1_split_k=4"], [4, 4, 4]),
        (
            &["fc1_split_k=0", "sk4_max_ctas=0", "sk5_max_ctas=0"],
            [2, 2, 2],
        ),
    ] {
        let ovr: Vec<_> = ovr
            .iter()
            .map(|k| format!("picked_trellis_decode:{k}"))
            .collect();
        let t = chip_tree(&g, 4, "sm_121", &ovr);
        let tgt = plan_target(&t, 4);
        let dm = DecodeMoeTune::at(&t.knobs, tgt);
        let got = [(6144, 512, 64), (3584, 512, 16), (3584, 512, 128)].map(|(h, f, s)| {
            let sk = eff_split_k(&t, tgt, &dm, (f / 128) * 2 * s);
            pick_split_k(&dm, [h, f, s], sk)
        });
        assert_eq!(got, want);
    }
    let grouped = |ovr: &[&str]| {
        let t = chip_tree(&g, 4, "sm_121", ovr);
        decode_slots(&DecodeMoeTune::at(&t.knobs, plan_target(&t, 4)), 4, 32, 8).0
    };
    assert!(grouped(&[]) && !grouped(&["picked_trellis_decode:grouped=0"]));
    let s8_t = chip_tree(
        &g,
        512,
        "sm_121",
        &["picked_trellis_moe_prefill:int8_f16=1"],
    );
    assert_eq!(
        PrefillMoeTune::at(&s8_t.knobs, plan_target(&s8_t, 512)).int8_f16(),
        1
    );
}
const PF_SLOTS: [&str; 5] = ["pf_fc1", "pf_fc1f1", "pf_fc1f2", "pf_dn1", "pf_dn2"];
type Prune = fn(&mut Vec<(&'static str, usize)>, Pick);
/// Checks `p` and the defines `prune` gives it.
fn chk_prune(p: Pick, want: &str, (prune, pfx): (Prune, &str), code: [u32; 2], k: Option<usize>) {
    assert_eq!((p.entry, p.k2_gen), (want, false));
    let mut defs = Vec::new();
    prune(&mut defs, p);
    let g = |s| {
        let name = format!("{pfx}_{s}");
        defs.iter().find_map(|d| (d.0 == name).then_some(d.1))
    };
    let want = (Some(code[0] as usize), Some(code[1] as usize), k);
    assert_eq!((g("ONLY_BOOK"), g("ONLY_K2"), g("ONLY_K")), want);
}
/// Uniform q7x and mul1-f16 decode and prefill entries.
#[test]
fn book_entries() {
    let chk_dec = |book: u32, k2: u32, tag: &str, want_k: Option<usize>| {
        for (slot, kind) in ["fc1", "down_s", "down_d"].iter().enumerate() {
            let p = dec_pick(slot, &[(k2, book); 3]);
            let want = format!("dec_{kind}_{tag}_v3");
            chk_prune(p, &want, (push_dec_prune, "DEC"), [book, k2], want_k);
        }
    };
    let chk_pf = |book: u32, k2: u32, mx8: bool, tag: &str, want_k: Option<usize>| {
        for (slot, pfx) in PF_SLOTS.iter().enumerate() {
            let p = pf_pick_for(slot, &[(k2, book); 3], mx8, false, 64, false);
            let want = format!("{pfx}_{tag}");
            chk_prune(p, &want, (push_pf_prune, "PF"), [book, k2], want_k);
        }
    };
    for (k4, tag) in [(3, "k0p75"), (4, "k1"), (5, "k1p25")] {
        chk_dec(6, k4, &format!("{tag}_q7x"), None);
        for (mx8, sfx) in [(true, ""), (false, "_f16")] {
            chk_pf(6, k4, mx8, &format!("{tag}_q7x{sfx}"), None);
        }
    }
    let q7x = dec_pick(0, &[(3, 6), (5, 6), (4, 6)]);
    assert_eq!(q7x.entry, "dec_fc1_q7x_v3");
    for (k2, tag, pk2) in [
        (4u32, "k2", "k2"),
        (6, "k3", "k2"),
        (8, "k4", "k2"),
        (10, "k5", "k5"),
        (12, "k6", "k6"),
    ] {
        let wk = Some((k2 / 2) as usize);
        chk_dec(5, k2, &format!("{tag}_mul1_f16"), wk);
        chk_pf(5, k2, true, &format!("{tag}_mul1f"), wk);
        for (slot, pfx) in PF_SLOTS.iter().enumerate() {
            let f16 = pf_pick_for(slot, &[(k2, 5); 3], false, false, 64, false);
            assert_eq!(f16.entry, format!("{pfx}_{pk2}"));
            let p = pf_pick_for(slot, &[(k2, 5); 3], true, true, 64, false);
            let want = format!("{pfx}_{tag}_mul1f_s8");
            chk_prune(p, &want, (push_pf_prune, "PF"), [5, k2], wk);
        }
    }
    for (k2, tag) in [
        (3u32, "k1p5"),
        (4, "k2"),
        (5, "k2p5"),
        (6, "k3"),
        (8, "k4"),
        (9, "k4p5"),
    ] {
        let half = Some((k2 / 2) as usize);
        let dec_k = half.filter(|_| k2.is_multiple_of(2));
        chk_dec(3, k2, &format!("{tag}_pmul1x_f16"), dec_k);
        let gu = fused_gu_pick(k2, 3, k2, 3, false, true).unwrap();
        let want_gu = format!("dec_fc1_gu_{tag}_pmul1x_f16_v3");
        chk_prune(gu, &want_gu, (push_dec_prune, "DEC"), [3, k2], dec_k);
        assert_eq!(gu.smem, (2048 + 2 * 256 * k2 as usize) * 4);
        if k2 == 5 {
            assert_eq!(dec_pick(0, &[(5, 3); 3]).smem, 18_432);
            assert_eq!(dec_pick(1, &[(5, 3); 3]).smem, 14_336);
            assert_eq!(dec_pick(2, &[(5, 3); 3]).smem, 14_336);
        }
        for (slot, pfx) in PF_SLOTS.iter().enumerate() {
            let p = pf_pick_for(slot, &[(k2, 3); 3], true, true, 64, false);
            let want = format!("{pfx}_{tag}_pmul1xf_s8");
            chk_prune(p, &want, (push_pf_prune, "PF"), [3, k2], half);
            let fp8 = pf_pick_for(slot, &[(k2, 3); 3], true, false, 64, false);
            assert_eq!(fp8.entry, format!("{pfx}_{tag}_pmul1xf"));
        }
    }
    let wg2_s8 = pf_pick_for(0, &[(8, 3); 3], true, true, 128, false);
    let wg2_fp8 = pf_pick_for(0, &[(8, 3); 3], true, false, 128, false);
    assert_eq!(wg2_s8.entry, "pf_fc1_k4_pmul1xf_s8");
    assert!(wg2_s8.smem < wg2_fp8.smem);
    let wg2_m1 = pf_pick_for(0, &[(8, 5); 3], true, true, 128, false);
    assert_eq!(wg2_m1.entry, "pf_fc1_k4_mul1f_s8");
    assert!(wg2_m1.smem < wg2_fp8.smem);
    // Wide INT8 formats stage weights in shared memory.
    for (k2, book) in [(9u32, 3u32), (10, 5), (12, 5)] {
        for bm in [64usize, 128] {
            for slot in 0..PF_SLOTS.len() {
                let s8 = pf_pick_for(slot, &[(k2, book); 3], true, true, bm, false);
                let k4_s8 = pf_pick_for(slot, &[(8, book); 3], true, true, bm, false);
                let fp8 = pf_pick_for(slot, &[(k2, book); 3], true, false, bm, false);
                assert!(s8.smem > k4_s8.smem, "k2={k2} bm={bm} slot={slot}");
                if !(bm == 64 && slot == 3) {
                    assert!(s8.smem < fp8.smem, "k2={k2} bm={bm} slot={slot}");
                }
            }
        }
    }
    for (book, btag, k2s) in [
        (2u32, "pmcgx", &[(3u32, "k1p5"), (4, "k2"), (5, "k2p5")][..]),
        (4, "pmul1x", &[(3, "k1p5"), (5, "k2p5")][..]),
    ] {
        for &(k2, tag) in k2s {
            let dec_k = k2.is_multiple_of(2).then_some((k2 / 2) as usize);
            chk_dec(book, k2, &format!("{tag}_{btag}"), dec_k);
            let gu = fused_gu_pick(k2, book, k2, book, false, true).unwrap();
            let want_gu = format!("dec_fc1_gu_{tag}_{btag}_v3");
            chk_prune(gu, &want_gu, (push_dec_prune, "DEC"), [book, k2], dec_k);
            assert_eq!(gu.smem, (2048 + 2 * 256 * k2 as usize) * 4);
        }
    }
    for (codes, want) in [
        (&[(12, 5), (10, 5)][..], "dec_fc1_k6_gen_v3"),
        (&[(10, 5), (8, 3)], "dec_fc1_k5_gen_v3"),
        (&[(8, 5), (6, 5)], "dec_fc1_k2_gen_v3"),
    ] {
        assert_eq!(dec_pick(0, codes).entry, want);
    }
}
