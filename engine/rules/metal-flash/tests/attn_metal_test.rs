//! Verifies native Metal GQA split-K decode and FlashAttention-2 prefill.

use tessera_attention as _;
use tessera_graph::DimName::{self, Context, Rows, Segments, Seqs};
use tessera_graph::{Dim, Mask, Op};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, FP8_FORM, Load, NVFP4_FORM};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Device, Pins, Plan, lower};
use tessera_metal_attention as _;
use tessera_metal_flash as _;
use tessera_rule_cases::testing::metal::{advance, apple, metal, rows};
use tessera_rule_cases::testing::trellis::entries;
use tessera_rule_cases::testing::{has_step as has, names as kernels, tuned};
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, graphs, max_abs_diff};

#[test]
fn attn_metal_matches() {
    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(83);
    let layouts: [&'static dyn Layout; 2] = [&kept::Dense, &kept::PAGED16];
    let forms: [(Option<&'static dyn Load>, f32); 4] = [
        (None, 5e-3),
        (Some(BF16_FORM), 3e-2),
        (Some(FP8_FORM), 5e-2),
        (Some(NVFP4_FORM), 2e-1),
    ];
    for &(heads, kv_heads, width) in &[(4u64, 2u64, 64u64), (8, 2, 128), (6, 1, 256)] {
        let g =
            graphs::gqa_attend_rows(&[Dim::bounded(Rows, 64)], [heads, kv_heads, width], 128, 4);
        for (kv_form, tol) in forms {
            let pins = kv_form.map_or_else(Pins::default, |f| Pins::default().kept(f));
            for layout in layouts {
                let mut store = Store::default();
                let mut runner = None;
                for segs in [
                    &[(0u32, 0u32, 24u32), (2, 0, 18)][..],
                    &[(0, 24, 1), (2, 18, 1)][..],
                    &[(0, 25, 4), (2, 19, 3)][..],
                ] {
                    let (inputs, sizes) = gqa_step(&mut draws, segs, [heads, kv_heads, width], 4);
                    let n = sizes[1].1;
                    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                    let mut device = Device::guess(&settings).pinned(pins.clone());
                    device.kept = layout;
                    let plan = lower(&g, 0, &sizes, &device).unwrap();
                    let want_k = taker(n);
                    let deferred = n > 16
                        && layout.name() == "dense"
                        && width == 128
                        && kv_form.is_none_or(|f| f.name() == "bf16");
                    if !deferred {
                        assert!(has(&plan, want_k));
                    }
                    let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
                    let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                    assert!(off < tol, "d={width} {} n={n}: off {off:e}", layout.name());
                }
            }
        }
    }
    // Split-K decode at long context.
    for &(heads, count) in &[(8u64, 1u32), (6, 6)] {
        let g_long = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 600)], [heads, 1, 256], 600, 2);
        let mut store = Store::default();
        let mut runner = None;
        for &(start, cnt) in &[(0u32, 550u32), (550u32, count)] {
            let (inputs, sizes) = gqa_step(&mut draws, &[(0, start, cnt)], [heads, 1, 256], 2);
            let n = sizes[1].1;
            let want = run_kept(&g_long, &[], &mut store, 0, &inputs).unwrap();
            let mut device = Device::guess(&settings).pinned(Pins::default().kept(FP8_FORM));
            device.kept = &kept::PAGED16;
            let plan = lower(&g_long, 0, &sizes, &device).unwrap();
            let want_k: &[&str] = if cnt <= 16 {
                &["attn_metal_dec", "attn_metal_reduce"]
            } else {
                &["attn_metal_pf"]
            };
            assert!(want_k.iter().all(|k| has(&plan, k)), "{:?}", kernels(&plan));
            let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 5e-2, "split-K h={heads} n={n}: off {off:e}");
        }
    }
    // Multi-block BQ=64 causal prefill spanning ragged slots.
    let mut pf_draws = Noise(101);
    for &(heads, kv_heads, width) in &[(4u64, 2u64, 64u64), (8, 2, 128)] {
        let g =
            graphs::gqa_attend_rows(&[Dim::bounded(Rows, 96)], [heads, kv_heads, width], 128, 4);
        let segs = &[(0, 0, 44), (2, 0, 38)];
        let (inputs, sizes) = gqa_step(&mut pf_draws, segs, [heads, kv_heads, width], 4);
        let n = sizes[1].1;
        let mut store = Store::default();
        let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
        let mut dev = Device::guess(&settings).pinned(Pins::default().kept(BF16_FORM));
        dev.kept = &kept::PAGED16;
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        assert!(has(&plan, "attn_metal_pf"));
        let mut runner = None;
        let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 3e-2, "pf64 d={width} n={n}: off {off:e}");
    }
}

/// The kernel that takes a step of `rows` rows.
fn taker(rows: u64) -> &'static str {
    ["attn_metal_dec", "attn_metal_pf"][(rows > 16) as usize]
}

fn swa(mut g: tessera_graph::Graph, back: u64) -> tessera_graph::Graph {
    for n in &mut g.nodes {
        if let Op::Attend(a) = &mut n.op {
            a.mask = Mask::Back(back);
        }
    }
    g
}

/// Inputs and sizes of one GQA step over `segs`.
fn gqa_step(
    draws: &mut Noise,
    segs: &[(u32, u32, u32)],
    dims: [u64; 3],
    seqs: u64,
) -> ([Tensor; 5], [(DimName, u64); 4]) {
    let [heads, kv_heads, width] = dims.map(|d| d as usize);
    let (slots, positions) = rows(segs);
    let n = slots.len();
    let ctx = segs.iter().map(|&(_, s, c)| s + c).max().unwrap() as u64;
    let inputs = [
        draws.tensor(vec![n, heads, width]),
        draws.tensor(vec![n, kv_heads, width]),
        draws.tensor(vec![n, kv_heads, width]),
        Tensor::u32(vec![n], slots),
        Tensor::u32(vec![n], positions),
    ];
    let (n, m) = (n as u64, segs.len() as u64);
    let sizes = [(Seqs, seqs), (Rows, n), (Context, ctx), (Segments, m)];
    (inputs, sizes)
}

fn sz(r: u64, c: u64) -> [(DimName, u64); 4] {
    [(Seqs, 2), (Rows, r), (Context, c), (Segments, 1)]
}

fn dev(arch: &str, form: &'static dyn Load, bf16: bool, k: &[&str]) -> Device {
    let mut p = apple(arch, arch, 38, 400e9);
    p.limits.msl_bfloat = bf16;
    let d = Device::guess(&host()).on(p);
    tuned(&d.pinned(Pins::default().kept(form)), k)
}

const ATTN: &str = "attn_metal_reduce";
const MLA: &str = "mla_metal_reduce";

/// The split count of the `reduce` step, or 1.
fn splits(plan: &Plan, reduce: &str) -> usize {
    plan.steps
        .iter()
        .find(|s| s.kernel.name() == reduce)
        .map_or(1, |s| s.kernel.sizes()[1])
}

#[test]
fn knobs_override_attn_schedule() {
    let g = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 64)], [8, 2, 64], 2048, 2);
    let run = |r, c, k: &[&str]| {
        // Keep `listed_split` out: these knobs steer attn_metal only.
        let d = dev("apple9", BF16_FORM, false, k).without("listed_split");
        lower(&g, 0, &sz(r, c), &d).unwrap()
    };
    for (r, c, spec, want) in [
        (1, 2048, "", 8),
        (1, 2048, "attn_metal:splits=1", 1),
        (1, 384, "", 1),
        (1, 2048, "attn_metal:split_goal=4", 2),
        (1, 2048, "attn_metal:split_min_keys=4096", 1),
    ] {
        let k: &[&str] = if spec.is_empty() { &[] } else { &[spec] };
        assert_eq!(splits(&run(r, c, k), ATTN), want, "{spec}");
    }
    let pf = run(8, 2048, &["attn_metal:prefill_min_rows=8"]);
    assert!(has(&pf, "attn_metal_pf"));
    let base = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 2048)], [32, 2, 128], 8192, 2);
    let (g_swa, d_swa) = (swa(base, 2047), dev("applegpu_g14s", FP8_FORM, true, &[]));
    for r in [1u64, 2, 8, 16, 64, 2048] {
        let p = lower(&g_swa, 0, &sz(r, 131072), &d_swa).unwrap();
        assert!(has(&p, taker(r)));
    }
}

#[test]
fn knobs_scoped_rows_chip() {
    let g = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 64)], [8, 2, 64], 2048, 2);
    let specs = &[
        "attn_metal:splits=4,rows=1,chip=apple9",
        "attn_metal:prefill_min_rows=8,rows=8,chip=apple9",
    ];
    let go = |gr: &_, a, r, k: &[&str]| {
        lower(gr, 0, &sz(r, 2048), &dev(a, BF16_FORM, false, k)).unwrap()
    };
    assert_eq!(splits(&go(&g, "apple9", 1, specs), ATTN), 4);
    assert_eq!(splits(&go(&g, "apple8", 1, specs), ATTN), 8);
    assert_eq!(splits(&go(&g, "apple9", 2, specs), ATTN), 8);
    for (a, w) in [("apple9", "attn_metal_pf"), ("apple8", "attn_metal_dec")] {
        assert!(has(&go(&g, a, 8, specs), w), "{a}");
    }
    // Plan Rows (8) wins over local rows (1).
    let g_attn = tessera_testkit::freeze_local_rows(g, 1);
    let mla = graphs::mla_attend_rows(&[Dim::bounded(Rows, 64)], 16, 2048, 2);
    let g_mla = tessera_testkit::freeze_local_rows(mla, 1);
    for (gr, red, spec, want) in [
        (&g_attn, ATTN, "attn_metal:splits=4,rows=8,chip=apple9", 4),
        (&g_attn, ATTN, "attn_metal:splits=4,rows=1,chip=apple9", 8),
        (&g_mla, MLA, "mla_metal:splits=4,rows=8,chip=apple9", 4),
        (&g_mla, MLA, "mla_metal:splits=4,rows=1,chip=apple9", 16),
    ] {
        assert_eq!(splits(&go(gr, "apple9", 8, &[spec]), red), want);
    }
}

#[test]
fn knobs_tuned_parity() {
    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(257);
    let g = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 600)], [8, 2, 64], 600, 2);
    let mut store = Store::default();
    let mut runner = None;

    // Prefill 550 tokens then run tuned decode steps.
    let steps: &[(u32, u32, &[&str], &str)] = &[
        (0, 550, &[], "attn_metal_pf"),
        (550, 1, &["attn_metal:splits=1"], "attn_metal_dec"),
        (551, 1, &["attn_metal:splits=2"], "attn_metal_reduce"),
        (552, 8, &["attn_metal:prefill_min_rows=8"], "attn_metal_pf"),
    ];
    for &(start, cnt, specs, expect_k) in steps {
        let (inputs, sizes) = gqa_step(&mut draws, &[(0, start, cnt)], [8, 2, 64], 2);
        let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
        let dev = Device::guess(&settings).pinned(Pins::default().kept(BF16_FORM));
        let dev = tuned(&dev, specs);
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        assert!(has(&plan, expect_k));
        let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
        let got_f = got.floats().unwrap();
        let want_f = want[0].floats().unwrap();
        assert!(got_f.iter().all(|v| v.is_finite()), "non-finite {specs:?}");
        let off = max_abs_diff(got_f, want_f);
        assert!(off < 3e-2, "{specs:?} cnt={cnt}: off {off:e}");
    }
}

#[test]
fn attn_d128_routing() {
    let g = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 2048)], [8, 2, 128], 2048, 2);
    let g16 = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 64)], [32, 2, 128], 2048, 2);
    for (gr, arch, r, want) in [
        (&g, "applegpu_g14s", 2048u64, "attn_metal_pf"),
        (&g, "apple8", 64, "attn_metal_pf"),
        (&g, "apple9", 64, "flash_sunk_metal"),
        (&g, "applegpu_g16s", 2048, "flash_sunk_metal"),
        (&g16, "applegpu_g16s", 17, "sunk_dec_metal"),
    ] {
        let d = dev(arch, BF16_FORM, true, &[]);
        let names = kernels(&lower(gr, 0, &sz(r, 2048), &d).unwrap());
        assert!(names.contains(&want), "{arch} rows={r}: {names:?}");
    }
    let d_m2 = dev("applegpu_g14s", FP8_FORM, true, &[]);
    for (r, e, s) in [
        (1u64, "am_dec_m128_fp8", 16usize),
        (2, "am_dec_m128_fp8", 16),
        (17, "am_dec_m128_fp8", 2),
        (32, "am_dec_m128_fp8", 1),
        (64, "am_pf_128_fp8", 1),
    ] {
        let p = lower(&g16, 0, &sz(r, 2048), &d_m2).unwrap();
        let got = (entries(&p, |x| x == "attn_metal")[0], splits(&p, ATTN));
        assert_eq!(got, (e, s));
    }
    let Some(settings) = metal() else {
        return;
    };
    let (mut draws, mut store, mut runner) = (Noise(313), Store::default(), None);
    let (inputs, mut sizes) = gqa_step(&mut draws, &[(0, 0, 33), (1, 0, 17)], [8, 2, 128], 2);
    sizes[2] = (Context, 64);
    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
    let rdev = Device::guess(&settings)
        .pinned(Pins::default().kept(BF16_FORM))
        .favoring("attn_metal");
    let plan = lower(&g, 0, &sizes, &rdev).unwrap();
    assert!(has(&plan, "attn_metal_pf"));
    let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
    let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
    assert!(off < 3e-2, "d=128 multi-slot: off {off:e}");
}

fn gqa_io(dims: [u64; 3], ctx: u64, q_b: bool, o_b: bool) -> tessera_graph::Graph {
    use tessera_graph::{Node, NodeId, Row, Stage};
    let mut g = graphs::gqa_attend_rows(&[Dim::bounded(Rows, ctx)], dims, ctx, 2);
    let mut att = g.nodes.pop().unwrap();
    let sc = |ns: &mut Vec<Node>, a: NodeId, ty| {
        let op = Op::Row(Row(vec![Stage::Scale(1.0)]));
        ns.push(Node {
            op,
            args: vec![a],
            ty,
            numerics: None,
        });
        NodeId(ns.len() as u32 - 1)
    };
    if q_b {
        let ty = g.nodes[att.args[0].0 as usize].ty.clone();
        att.args[0] = sc(&mut g.nodes, att.args[0], ty);
    }
    let ty = att.ty.clone();
    g.nodes.push(att);
    let id = NodeId(g.nodes.len() as u32 - 1);
    g.entries[0].outputs[0].node = if o_b { sc(&mut g.nodes, id, ty) } else { id };
    g
}

#[test]
fn attn_metal_bf16_io() {
    let combos = [(false, false), (true, false), (false, true), (true, true)];
    let pins = Pins::default().kept(BF16_FORM).activations(BF16_FORM);
    let ok = |p: &Plan, w| has(p, w) && !has(p, "widen") && !has(p, "narrow");
    for (q_b, o_b) in combos {
        for (dims, r, arch, want) in [
            ([8u64, 2, 64], 1u64, "apple8", ATTN),
            ([32, 2, 128], 2, "apple9", ATTN),
            ([6, 1, 256], 24, "apple8", "attn_metal_pf"),
        ] {
            let mut d = dev(arch, BF16_FORM, arch == "apple9", &[]).pinned(pins.clone());
            d.kept = &kept::PAGED16;
            let p = lower(&gqa_io(dims, 2048, q_b, o_b), 0, &sz(r, 2048), &d).unwrap();
            assert!(ok(&p, want));
        }
    }
    let mut m5 = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    (m5.limits.msl_bfloat, m5.limits.tensor_ops) = (true, true);
    let d_m5 = Device::guess(&host()).on(m5).pinned(pins.clone());
    let g_m5 = gqa_io([32, 4, 128], 2048, true, true);
    let p_m5 = lower(&g_m5, 0, &sz(64, 2048), &d_m5).unwrap();
    assert!(ok(&p_m5, "attn_metal_pf"));
    assert_eq!(entries(&p_m5, |x| x == "attn_metal"), ["am_pf_tx_128_bf16"]);
    let Some(settings) = metal() else { return };
    let mut base = Device::guess(&settings).pinned(pins);
    base.kept = &kept::PAGED16;
    let (mut draws, s1, s2) = (Noise(409), ["attn_metal:splits=1"], ["attn_metal:splits=2"]);
    for (dims, pf, dec) in [
        ([8u64, 2, 64], 24u32, 1u32),
        ([32, 2, 128], 40, 2),
        ([6, 1, 256], 24, 1),
        ([6, 1, 256], 24, 4),
    ] {
        for (q_b, o_b) in combos {
            let (g, mut store, mut runner) = (gqa_io(dims, 540, q_b, o_b), Store::default(), None);
            for (segs, sp, want) in [
                (&[(0u32, 0u32, pf)][..], &[][..], "attn_metal_pf"),
                (&[(0, pf, dec)][..], &s1[..], "attn_metal_dec"),
                (&[(0, pf + dec, 512 - pf)][..], &[][..], "attn_metal_pf"),
                (&[(0, 512 + dec, dec)][..], &s2[..], ATTN),
            ] {
                let (ins, sizes) = gqa_step(&mut draws, segs, dims, 2);
                let want_t = run_kept(&g, &[], &mut store, 0, &ins).unwrap();
                let plan = lower(&g, 0, &sizes, &tuned(&base, sp)).unwrap();
                assert!(ok(&plan, want));
                let got = advance(&mut runner, plan, &settings, None, &ins).remove(0);
                assert!(max_abs_diff(got.floats().unwrap(), want_t[0].floats().unwrap()) < 5e-2);
            }
        }
    }
}

#[test]
fn attn_ring_m5() {
    let pins = Pins::default().kept(BF16_FORM).activations(BF16_FORM);
    let ok =
        |p: &Plan, w| has(p, w) && !has(p, "listed_split") && !has(p, "widen") && !has(p, "narrow");
    let mut m5 = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    (m5.limits.msl_bfloat, m5.limits.tensor_ops) = (true, true);
    let d_m5 = Device::guess(&host()).on(m5).pinned(pins.clone());
    let g_swa = swa(gqa_io([32, 2, 128], 8192, true, true), 2047);
    let sz16 = |r| [(Seqs, 16), (Rows, r), (Context, 8192), (Segments, 1)];
    let pf129 = ["attn_metal:prefill_min_rows=129"];
    for (r, sp, wk, we) in [
        (1u64, &[][..], "attn_metal_dec", "am_dec_m128_bf16"),
        (2, &[], "attn_metal_dec", "am_dec_m128_bf16"),
        (4, &[], "attn_metal_dec", "am_dec_m128_bf16"),
        (16, &[], "attn_metal_dec", "am_dec_m128_bf16"),
        (64, &[], "attn_metal_pf", "am_pf_g16_bf16"),
        (96, &pf129[..], "attn_metal_dec", "am_dec_m128_bf16"),
    ] {
        let p = lower(&g_swa, 0, &sz16(r), &tuned(&d_m5, sp)).unwrap();
        assert!(ok(&p, wk) && entries(&p, |x| x == "attn_metal").first() == Some(&we));
    }
    let d_m4 = dev("applegpu_g16s", BF16_FORM, true, &[]).pinned(pins.clone());
    for (r, w) in [(16u64, "sunk_dec_metal"), (64, "flash_sunk_metal")] {
        assert!(has(&lower(&g_swa, 0, &sz16(r), &d_m4).unwrap(), w));
    }
    let Some(settings) = metal() else { return };
    let base = Device::guess(&settings).pinned(pins);
    if !base.platform.limits.tensor_ops {
        return;
    }
    let (mut draws, g) = (Noise(521), swa(gqa_io([32, 2, 128], 512, true, true), 255));
    let (mut store, mut runner) = (Store::default(), None);
    let (s1, s2) = (["attn_metal:splits=1"], ["attn_metal:splits=2"]);
    let (dm, pf) = ("am_dec_m128_bf16", "am_pf_g16_bf16");
    let sp96 = ["attn_metal:prefill_min_rows=129", "attn_metal:splits=2"];
    for (segs, sp, wk, we) in [
        (&[(0u32, 0u32, 260u32)][..], &[][..], "attn_metal_pf", pf),
        (&[(0, 260, 1)][..], &s1[..], "attn_metal_dec", dm),
        (&[(0, 261, 1)][..], &s2[..], ATTN, dm),
        (&[(0, 262, 16)][..], &s2[..], ATTN, dm),
        (&[(0, 278, 2), (1, 0, 2)][..], &s2[..], ATTN, dm),
        (&[(0, 280, 48), (1, 2, 48)][..], &sp96[..], ATTN, dm),
    ] {
        let (ins, sizes) = gqa_step(&mut draws, segs, [32, 2, 128], 2);
        let want = run_kept(&g, &[], &mut store, 0, &ins).unwrap();
        let plan = lower(&g, 0, &sizes, &tuned(&base, sp)).unwrap();
        assert!(ok(&plan, wk) && entries(&plan, |x| x == "attn_metal").first() == Some(&we));
        let got = advance(&mut runner, plan, &settings, None, &ins).remove(0);
        let f = got.floats().unwrap();
        assert!(
            f.iter().all(|v| v.is_finite()) && max_abs_diff(f, want[0].floats().unwrap()) < 5e-2
        );
    }
    // Paged16 GQA-16 prefill with ragged multi-slot and non-16 tail.
    let mut pdev = base.clone();
    pdev.kept = &kept::PAGED16;
    let gp = gqa_io([32, 2, 128], 256, true, true);
    let (mut pstore, mut prunner) = (Store::default(), None);
    for segs in [
        &[(0u32, 0u32, 45u32), (1, 0, 37)][..],
        &[(0, 45, 35), (1, 37, 29)][..],
    ] {
        let (ins, sizes) = gqa_step(&mut draws, segs, [32, 2, 128], 2);
        let want = run_kept(&gp, &[], &mut pstore, 0, &ins).unwrap();
        let plan = lower(&gp, 0, &sizes, &pdev).unwrap();
        assert!(ok(&plan, "attn_metal_pf") && entries(&plan, |x| x == "attn_metal") == [pf]);
        let got = advance(&mut prunner, plan, &settings, None, &ins).remove(0);
        let f = got.floats().unwrap();
        assert!(
            f.iter().all(|v| v.is_finite()) && max_abs_diff(f, want[0].floats().unwrap()) < 5e-2
        );
    }
}
