//! Planner, needs, source, and CUDA tests for ReLU^2 prefill.

mod common;
mod prefill;

use common::{R2Cfg, entry_of, ergo_moe_graph, l2, r2_knobs, rel_l2, shard4};
use prefill::{
    R2Weights, eval_outs, eval_plan, eval_ref, make_ids, pf_inputs, with_direct_mix, with_mean_mix,
    with_run_means,
};
use tessera_cuda_linear as _;
use tessera_cuda_relu2 as _;
use tessera_device::{Backend, flatten_for, flatten_local};
use tessera_graph::{DimName::Rows, Graph, Op, PathSeg, Placement};
use tessera_graph_passes::MoeShard;
use tessera_interp::Tensor;
use tessera_lower::rule::ProposeFn;
use tessera_lower::{
    Compute, Device, Draft, Knobs, Plan, Platform, Rule, Settings, T, Term, Tree, lower, rules,
};
use tessera_rule_cases::testing::cuda::{
    self, cuda_sized, find_step, opt_bf16_x, step_text, without_prefix,
};
use tessera_rule_cases::testing::names;
use tessera_testkit::graphs::with_bf16_x;
use tessera_testkit::{Noise, cosine_f32, x_pair_of};

use tessera_cuda_rocm_trellis as _;
use tessera_cuda_trellis_moe as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_rules as _;

const R2_PF: &str = "picked_trellis_relu2_prefill";
const GRP: &str = "picked_trellis_r2_pf_group";
const PR: &str = "picked_trellis_r2_pf_prep";
const UP: &str = "picked_trellis_r2_pf_up";
const DN: &str = "picked_trellis_r2_pf_down";
const DNR: &str = "picked_trellis_r2_pf_down_runs";
#[rustfmt::skip]
const PF_PARITY: &[(u64, u64, &str, &str, u8, u64)] = &[
    (384, 256, "trellis_k2_mul1", "trellis_k2_mul1", 7, 96),
    (256, 256, "trellis_k4_mul1", "trellis_k4_mul1", 1, 96),
    (256, 256, "trellis_k3_pmcgx", "trellis_k3_pmcgx", 6, 96),
    (256, 256, "trellis_k2_mul1", "trellis_k3_pmcgx", 8, 96),
    (256, 256, "trellis_k2p5_pmul1x_f16", "trellis_k3_pmul1x_f16", 3, 96),
    (256, 256, "trellis_k2_mul1_f16", "trellis_k2_mul1_f16", 1, 96),
    (256, 256, "trellis_k3_mul1_f16", "trellis_k3_mul1_f16", 6, 96),
    (256, 256, "trellis_k4_mul1_f16", "trellis_k4_mul1_f16", 0, 96),
    (256, 256, "trellis_k5_mul1_f16", "trellis_k5_mul1_f16", 3, 96),
    (256, 256, "trellis_k6_mul1_f16", "trellis_k6_mul1_f16", 2, 96),
];

fn gb10_plat() -> Platform {
    cuda_sized("sm_121", "NVIDIA GB10", 48, 273e9, Some(true))
}
fn sm120_plat() -> Platform {
    cuda_sized("sm_120", "NVIDIA RTX 5090", 170, 1792e9, Some(true))
}
fn sm89_plat() -> Platform {
    cuda_sized("sm_89", "NVIDIA sm_89", 128, 1008e9, Some(false))
}
fn r2_device(p: &Platform, up: &str, dn: &str, bf: bool, c: Compute, n: usize, r: u32) -> Device {
    // Without this bar, decode takes small row counts.
    common::r2_device(p, [up, dn], bf, c, n, r)
        .without("picked_trellis_r2_dec_up")
        .without("picked_trellis_r2_dec_down")
}
fn r2_dev(plat: &Platform, up_f: &str, dn_f: &str, bf16: bool) -> Device {
    r2_device(plat, up_f, dn_f, bf16, Compute::Bf16, 1, 0)
}
fn a8_dev(plat: &Platform, f: &str, bf16: bool) -> Device {
    dev_for(plat, f, bf16, true)
}
fn dev_for(plat: &Platform, f: &str, bf: bool, a8: bool) -> Device {
    let mut dev = r2_dev(plat, f, f, bf);
    if a8 {
        dev.pins.act_dtypes.moe = tessera_lower::form::ActDtype::Int8;
    }
    dev
}
fn cuda_sm80() -> Option<(Settings, Platform)> {
    cuda::cuda_runner().filter(|(_, g)| tessera_device::sm_arch(&g.arch) >= Some(80))
}
fn low(g: &Graph, r: u64, d: &Device) -> Plan {
    lower(g, 0, &[(Rows, r)], d).unwrap()
}
fn low_k(g: &Graph, r: u64, d: &Device, k: &[(&str, u64)]) -> Plan {
    let mut d = d.clone();
    d.knobs = pf_knobs(k);
    low(g, r, &d)
}
fn pair(p: &Plan) -> (&str, &str) {
    (entry_of(p, UP), entry_of(p, DN))
}
fn smem(p: &Plan, s: &str) -> usize {
    find_step(p, s).kernel.needs().group_bytes
}
fn lbytes(p: &Plan, s: &str) -> f64 {
    find_step(p, s).kernel.load(0).unwrap().group_bytes
}
fn cap_cfg(e: u64, tk: u64, h: u64, f: u64, cap: f32) -> R2Cfg {
    let mut c = R2Cfg::new(e, tk, h, f, true, true, false);
    c.softcap = cap;
    c
}
fn assert_tol(got: &[f32], want: &[f32], cos: f32, rel: f32, lbl: &str) {
    let fin = got.iter().all(|v| v.is_finite());
    assert!(
        fin && cosine_f32(got, want) >= cos && rel_l2(got, want) < rel,
        "{lbl}"
    );
}
fn pf_knobs(pairs: &[(&str, u64)]) -> Knobs {
    r2_knobs(R2_PF, pairs)
}
fn has_def(plan: &Plan, name: &str, needle: &str) -> bool {
    let ls = step_text(find_step(plan, name)).lines();
    ls.take_while(|l| l.starts_with("#define "))
        .any(|l| l == needle)
}
fn assert_pf_selected(plan: &Plan, label: &str) {
    let ns = names(plan);
    assert!(
        [GRP, PR, UP, DN].iter().all(|w| ns.contains(w)),
        "{label}: {ns:?}"
    );
    let bad = |n: &&str| n.starts_with("picked_trellis_mma") || n.starts_with("picked_trellis_pre");
    assert!(!ns.iter().any(bad), "{label}: unfused step in {ns:?}");
}
fn assert_pf_declined(plan: &Plan, label: &str) {
    assert!(
        !names(plan)
            .iter()
            .any(|n| n.starts_with("picked_trellis_r2_pf_")),
        "{label}"
    );
}

#[test]
fn r2_ergo_shards() {
    let base = ergo_moe_graph(R2Cfg::ergo());
    let [tp, ep, epb] = [MoeShard::Tp, MoeShard::Ep, MoeShard::EpBal(24)].map(|m| shard4(&base, m));
    #[rustfmt::skip]
    let shards = [("tp0", &tp, 0u32), ("ep0", &ep, 0), ("ep1", &ep, 1), ("epb1", &epb, 1)];
    #[rustfmt::skip]
    let rs = [16, 64, 73, 74, 256, 288, 289, 512, 768, 896, 1023, 1024, 2048];
    let f = "trellis_k2_mul1";
    for (pname, plat) in [("gb10", gb10_plat()), ("sm120", sm120_plat())] {
        for (sname, g, rank) in shards {
            let dev = r2_device(&plat, f, f, true, Compute::Bf16, 4, rank);
            for r in [1, 4, 8, 9, 18, 36, 72] {
                assert_pf_declined(&low(g, r, &dev), &format!("{pname}/{sname}/spec={r}"));
            }
            let (dec_cap, bm128_min) = [(72, 1024), (288, 2048)][usize::from(pname == "gb10")];
            for r in rs {
                let (lbl, p) = (format!("{pname}/{sname}/rows={r}"), low(g, r, &dev));
                if r <= dec_cap {
                    assert_pf_declined(&p, &lbl);
                    continue;
                }
                assert_pf_selected(&p, &lbl);
                let want = match (r >= bm128_min, pname) {
                    (true, _) => ("r2_pf16_up_k2_mul1", "r2_pf16_dn1_k2_mul1"),
                    (_, "gb10") => ("r2_pf_up_k2_mul1", "r2_pf_dn1_k2_mul1"),
                    _ => ("r2_pf_up_k2_mul1", "r2_pf_dn2_k2_mul1"),
                };
                assert_eq!(pair(&p), want, "{lbl}");
            }
            let ex = r2_device(&plat, f, f, true, Compute::Exact, 4, rank);
            assert_pf_declined(&low(g, 256, &ex), "exact");
        }
    }
    let d89 = r2_device(&sm89_plat(), f, f, true, Compute::Bf16, 4, 0);
    let p89 = low(&tp, 256, &d89);
    assert_pf_selected(&p89, "sm89/tp-r0");
    assert_eq!(entry_of(&p89, UP), "r2_pf_up_k2_f16");
    let (u2, d2) = ("trellis_k2p5_pmul1x_f16", "trellis_k3_pmul1x_f16");
    let dk2 = r2_device(&sm120_plat(), u2, d2, true, Compute::Bf16, 4, 0);
    for r in [512, 2048] {
        let pk2 = low(&tp, r, &dk2);
        assert_pf_selected(&pk2, &format!("sm120/k2p5/rows={r}"));
        let got = [entry_of(&pk2, PR), entry_of(&pk2, UP), entry_of(&pk2, DN)];
        let want = ["r2_pf_prep_f16", "r2_pf_up_k2_f16", "r2_pf_dn2_k2_f16"];
        assert_eq!(got, want);
    }
    let mut ep_base = base.clone();
    for w in &mut ep_base.weights {
        if w.path.last() == Some(&PathSeg::Field("expert_norm".into())) {
            w.ty.placement = Placement::split(0);
        }
    }
    let ep_rgm = shard4(&ep_base, MoeShard::Ep);
    let bdev = || r2_device(&sm120_plat(), f, f, true, Compute::Bf16, 4, 0);
    let (rgm, mut dec, mut slow, mut unm) = ("rms_gather_mix", bdev(), bdev(), ep_rgm.clone());
    let ep_def = low(&ep_rgm, 256, &bdev());
    let ep_nosz = low_k(&ep_rgm, 256, &bdev(), &[("skip_zero", 0)]);
    assert!(names(&ep_def).contains(&rgm));
    let (def_k, nosz) = (lkey(&ep_def, DN), lkey(&ep_nosz, DN));
    assert!(def_k == lkey(&low_k(&ep_rgm, 256, &bdev(), &[("skip_zero", 1)]), DN) && def_k != nosz);
    let ld = find_step(&ep_def, DN).kernel.load(0).unwrap();
    let ln = find_step(&ep_nosz, DN).kernel.load(0).unwrap();
    assert_eq!((ld.written, ln.written), (8_388_608.0, 33_554_432.0));
    assert_eq!(ld.trip.fp8_flops, ln.trip.fp8_flops);
    dec.knobs.set("rms_gather_mix:cache_trips", 0).unwrap();
    slow.fit([(find_step(&ep_def, rgm), 1e-1)]);
    unm.regions.clear();
    fn mix(t: &Tree, a: T) -> Option<Vec<Draft>> {
        let mean = rules().into_iter().find(|r| r.name == "mean")?;
        matches!(t.node(a).term, Term::Op(Op::Mix(_))).then(|| mean.propose.at(t, a))?
    }
    let mr = Rule::made(rgm, "t", mix as ProposeFn);
    let mp = low(&ep_rgm, 256, &dec.clone().adding(mr).favoring(rgm));
    assert_eq!((find_step(&mp, "mix").rule, lkey(&mp, DN)), (rgm, nosz));
    for d in [bdev().without(rgm), bdev().favoring("lane_norm"), dec, slow] {
        assert_eq!(lkey(&low(&ep_rgm, 256, &d), DN), nosz);
    }
    let p_unm = low_k(&unm, 256, &bdev(), &[("skip_zero", 1)]);
    assert_eq!(lkey(&p_unm, DN), nosz);
}

#[test]
fn r2_step_fusion() {
    let mut c = R2Cfg::small();
    c.with_tail = false;
    let dev = r2_dev(&gb10_plat(), "trellis_k2_mul1", "trellis_k2_mul1", true);
    assert_eq!(names(&low(&ergo_moe_graph(c), 96, &dev)), [GRP, PR, UP, DN]);
}

#[test]
fn r2_format_matrix() {
    let plats = [("gb10", gb10_plat(), true), ("sm89", sm89_plat(), false)];
    #[rustfmt::skip]
    let forms = [
        ("trellis_k2_mul1", "trellis_k2_mul1", true), ("trellis_k3_mul1", "trellis_k3_mul1", true),
        ("trellis_k4_mul1", "trellis_k4_mul1", true), ("trellis_k3_pmcgx", "trellis_k3_pmcgx", true),
        ("trellis_k4_pmcgx", "trellis_k4_pmcgx", true), ("trellis_k2_mul1", "trellis_k3_pmcgx", true),
        ("trellis_k1p5_pmcgx", "trellis_k1p5_pmcgx", false), ("trellis_k2p5_pmul1x_f16", "trellis_k2p5_pmul1x_f16", false),
    ];
    let mut cfg = R2Cfg::small();
    cfg.ffn = 512;
    for (si, so) in [(true, true), (true, false), (false, true), (false, false)] {
        (cfg.signs_in, cfg.signs_out) = (si, so);
        let g = ergo_moe_graph(cfg);
        for &(up_f, dn_f, mx8_form) in &forms {
            for bf16 in [false, true] {
                for &(pname, ref plat, has_mx8) in &plats {
                    let p = low(&g, 96, &r2_dev(plat, up_f, dn_f, bf16));
                    let lbl = format!("{pname}/{up_f}/{dn_f}/bf={bf16}/si={si}/so={so}");
                    assert_pf_selected(&p, &lbl);
                    let prep = ["r2_pf_prep_f16", "r2_pf_prep"][usize::from(mx8_form && has_mx8)];
                    assert_eq!(entry_of(&p, PR), prep, "{lbl}");
                }
            }
        }
    }
}

#[test]
fn r2_extra_reader() {
    let mut c = R2Cfg::small();
    c.extra_relu_reader = true;
    let dev = r2_dev(&gb10_plat(), "trellis_k2_mul1", "trellis_k2_mul1", true);
    assert_pf_declined(&low(&ergo_moe_graph(c), 96, &dev), "extra-reader");
}

fn lkey(plan: &Plan, step: &str) -> u64 {
    find_step(plan, step).kernel.load_key().expect("load key")
}

#[test]
fn knob_overrides_apply() {
    let (g, plat) = (ergo_moe_graph(R2Cfg::small()), gb10_plat());
    let run = |k: Knobs| {
        let mut dev = r2_dev(&plat, "trellis_k2_mul1", "trellis_k2_mul1", true);
        dev.knobs = k;
        low(&g, 96, &dev)
    };
    let lk = |pairs: &[(&str, u64)]| run(pf_knobs(pairs));
    let (pf, pf16) = (lk(&[("dual_ob", 0)]), lk(&[("bm", 128)]));
    let m1 = lk(&[("mx8_dual_ob", 1)]);
    assert_eq!(entry_of(&m1, DN), "r2_pf_dn2_k2_mul1");
    assert_pf_selected(&pf, "knob-prefill");
    assert_pf_selected(&pf16, "knob-bm128");
    assert_eq!(entry_of(&pf, DN), "r2_pf_dn1_k2_mul1");
    assert_eq!(pair(&pf16), ("r2_pf16_up_k2_mul1", "r2_pf16_dn1_k2_mul1"));
    assert!(!has_def(&pf16, DN, "#define R2_PF_DN_SWIZZLE 8"));
    let dn2 = lk(&[("bm", 128), ("dual_ob", 1)]);
    assert_eq!(entry_of(&dn2, DN), "r2_pf_dn2_k2_mul1");
    let sh = lk(&[("bm", 128), ("dual_ob", 0), ("dn_split_half", 1)]);
    assert!(entry_of(&sh, DN) == "r2_pf_dn1_k2_mul1" && smem(&sh, DN) == 17_472);
    assert_ne!(lkey(&pf16, DN), lkey(&sh, DN));
    for (base, bm, dob, shv) in [(&pf16, 128, 0, 0), (&dn2, 128, 1, 0), (&pf, 64, 0, 1)] {
        let got = lk(&[("bm", bm), ("dual_ob", dob), ("dn_split_half", shv)]);
        assert_eq!(lkey(base, DN), lkey(&got, DN));
    }
    let bad = "picked_trellis_relu2_prefill:dn_split_half=2";
    assert!(Knobs::default().parse(bad).is_err());
    let sz = lk(&[("bm", 128), ("dual_ob", 1), ("skip_zero", 1)]);
    assert!(lkey(&pf16, DN) != lkey(&dn2, DN) && lkey(&dn2, DN) == lkey(&sz, DN));
    let sw = lk(&[("bm", 128), ("down_swizzle", 8)]);
    assert!(has_def(&sw, DN, "#define R2_PF_DN_SWIZZLE 8") && lkey(&pf16, DN) != lkey(&sw, DN));
    let (cs, cs_d) = (lk(&[("bm", 128), ("pre_cs", 1)]), "#define R2_PF_PRE_CS 1");
    for s in [PR, UP] {
        assert!(!has_def(&pf16, s, cs_d) && has_def(&cs, s, cs_d));
        assert_ne!(lkey(&pf16, s), lkey(&cs, s));
    }
    #[rustfmt::skip]
    let blk = lk(&[("prep_min_blocks", 8), ("up8_k2_min_blocks", 4), ("up_min_blocks", 1), ("dn_min_blocks", 1)]);
    #[rustfmt::skip]
    let defs = [(PR, "#define R2_PF_PREP_BLK 8"), (UP, "#define R2_PF_UP8_K2_BLK 4"), (UP, "#define R2_PF_UP_BLK 1"), (DN, "#define R2_PF_DN_BLK 1")];
    for (s, def) in defs {
        assert!(!has_def(&pf, s, def) && has_def(&blk, s, def) && lkey(&pf, s) != lkey(&blk, s));
    }
    // Plan Rows=96 (not routed picks 192) drives knob row scoping.
    let k_rule = "picked_trellis_relu2_prefill:prep_min_blocks=8";
    for (r, want) in [(96, true), (192, false)] {
        let mut k = Knobs::default();
        k.parse(&format!("{k_rule},rows={r}..{r}")).unwrap();
        assert_eq!(has_def(&run(k), PR, "#define R2_PF_PREP_BLK 8"), want);
    }
}

#[test]
fn r2_needs_and_smem() {
    let (g, plat) = (ergo_moe_graph(R2Cfg::small()), sm120_plat());
    #[rustfmt::skip]
    let cases = [
        ("trellis_k2_mul1", 64u64, 1u64, 21_248usize, 17_472usize), ("trellis_k3_mul1", 64, 1, 38_400, 38_464),
        ("trellis_k4_mul1", 64, 1, 42_496, 42_560), ("trellis_k3_pmcgx", 64, 0, 38_400, 38_464),
        ("trellis_k4_pmcgx", 64, 0, 42_496, 42_560), ("trellis_k2_pmcgx", 64, 0, 42_560, 42_560),
        ("trellis_k2_mul1", 128, 1, 34_816, 17_472), ("trellis_k2_mul1", 128, 0, 34_816, 34_880),
        ("trellis_k3_mul1", 128, 0, 34_816, 34_880), ("trellis_k4_mul1", 128, 0, 43_008, 43_072),
        ("trellis_k2_pmcgx", 128, 0, 43_072, 43_072),
    ];
    for (form, bm, dual_ob, up_smem, dn_smem) in cases {
        let dev = r2_dev(&plat, form, form, true);
        let plan = low_k(&g, 96, &dev, &[("bm", bm), ("dual_ob", dual_ob)]);
        assert_pf_selected(&plan, form);
        assert_eq!(smem(&plan, GRP), 8_256);
        for (name, want) in [(PR, 9_216usize), (UP, up_smem), (DN, dn_smem)] {
            let n = find_step(&plan, name).kernel.needs();
            assert!(n.mxfp8_tile && n.group_bytes == want, "{form}/{bm}/{name}");
        }
    }
}

#[test]
fn mul1_f16_prefill_metadata() {
    let g = ergo_moe_graph(R2Cfg::small());
    #[rustfmt::skip]
    let forms = [("trellis_k2_mul1_f16", 4u32), ("trellis_k3_mul1_f16", 6), ("trellis_k4_mul1_f16", 8), ("trellis_k5_mul1_f16", 10), ("trellis_k6_mul1_f16", 12)];
    #[rustfmt::skip]
    let plats = [(sm89_plat(), false), (sm120_plat(), true), (gb10_plat(), true)];
    let fp16_d = "#define R2_PF_FORCE_FP16 1";
    for (form, k2) in forms {
        let ww = 256 * k2 as usize;
        let f16 = (2 * 4096 + if ww <= 2048 { 2 * ww } else { ww }) * 4;
        for (plat, mx8) in &plats {
            let dev = r2_dev(plat, form, form, true);
            for (dual, dn_e) in [(0u64, "r2_pf_dn1_k2_f16"), (1, "r2_pf_dn2_k2_f16")] {
                let p = low_k(&g, 96, &dev, &[("bm", 64), ("dual_ob", dual)]);
                let lbl = format!("{form}/mx8={mx8}/dual={dual}");
                assert_pf_selected(&p, &lbl);
                assert_eq!(pair(&p), ("r2_pf_up_k2_f16", dn_e), "{lbl}");
                let bits = format!("#define R2_PF_K2_BITS {k2}");
                for s in [UP, DN] {
                    assert!(has_def(&p, s, fp16_d) && has_def(&p, s, "#define R2_PF_K2_BOOK 5"));
                    assert!(has_def(&p, s, &bits) && smem(&p, s) == f16);
                    assert_eq!(lbytes(&p, s), f16 as f64);
                }
            }
            if !*mx8 {
                continue;
            }
            let p = low_k(&g, 96, &dev, &[("mx8_f16", 1), ("bm", 64), ("dual_ob", 0)]);
            let w = if k2 <= 8 {
                ("r2_pf_up_k2_mx8", "r2_pf_dn1_k2_mx8", 21_248, 17_408, false)
            } else {
                ("r2_pf_up_k2_f16", "r2_pf_dn1_k2_f16", f16, f16, true)
            };
            assert!(pair(&p) == (w.0, w.1) && has_def(&p, UP, fp16_d) == w.4);
            assert!((smem(&p, UP), smem(&p, DN)) == (w.2, w.3));
            assert!((lbytes(&p, UP), lbytes(&p, DN)) == (w.2 as f64, w.3 as f64));
        }
    }
    for &(h, f, up_f, dn_f, mask, rows) in PF_PARITY {
        let (si, so, bf) = (mask & 1 != 0, mask & 2 != 0, mask & 4 != 0);
        let cfg = R2Cfg::new(8, 2, h, f, si, so, mask & 8 != 0 || mask == 7);
        let g = opt_bf16_x(ergo_moe_graph(cfg), bf);
        for plat in [gb10_plat(), sm120_plat()] {
            let mut dev = r2_dev(&plat, up_f, dn_f, bf);
            if up_f.ends_with("pmul1x_f16") {
                dev.pins.act_dtypes.moe = tessera_lower::form::ActDtype::Int8;
            }
            let lbl = format!("{up_f}/{mask}");
            assert_pf_selected(&low(&g, rows, &dev.favoring(R2_PF)), &lbl);
        }
    }
}

/// A8 needs int8 `mma.sync` and `cp.async`, so sm_86 qualifies.
#[test]
fn a8_ampere_select() {
    let (f, a8_d) = ("trellis_k2p5_pmul1x_f16", "#define R2_PF_A8 1");
    let plat = Platform::preset("cuda", "sm_86").unwrap();
    let g = ergo_moe_graph(R2Cfg::new(8, 2, 256, 256, false, false, false));
    assert!(has_def(&low(&g, 96, &a8_dev(&plat, f, false)), UP, a8_d));
    let m1 = a8_dev(&plat, "trellis_k4_mul1_f16", false);
    assert!(!has_def(&low(&g, 96, &m1), UP, a8_d));
    // Dense keeps A8 where MXFP8 cannot serve it.
    for f in [f, "trellis_k3_pmul1x_f16"] {
        let mut dev = tessera_rule_cases::testing::trellis::pinned(&plat, Compute::Bf16, f);
        dev.pins.act_dtypes.dense = tessera_lower::form::ActDtype::Int8;
        dev.knobs.parse("trellis_turned:a8_scale=1").unwrap();
        dev.knobs.parse("trellis_turned:mx8_f16=1").unwrap();
        let g = tessera_testkit::graphs::turned(&[tessera_graph::Dim::bounded(Rows, 256)]);
        let plan = low(&g, 130, &dev);
        let hit = |s: &tessera_lower::Step| s.kernel.name().contains("turned_a8");
        let a8 = plan.steps.iter().find(|s| hit(s)).unwrap();
        assert!(step_text(a8).contains("#define DTR_FORCE_FP16 1"), "{f}");
        let ex = tessera_lower::explain(&g, 0, &[(Rows, 130)], &dev).unwrap();
        let has = ex
            .knobs
            .iter()
            .any(|k| k.kernel == "trellis_turned" && k.name == "a8_scale");
        assert!(has);
    }
}

#[test]
fn a8_bm128_plan() {
    use tessera_lower::form::{ActDtype, named};
    let (g121, g120) = (gb10_plat(), sm120_plat());
    let sm86 = Platform::preset("cuda", "sm_86").unwrap();
    let g_sm = ergo_moe_graph(R2Cfg::small());
    #[rustfmt::skip]
    let forms = [
        ("trellis_k1p5_pmul1x_f16", 3u32, 39_936usize, 23_040usize), ("trellis_k2_pmul1x_f16", 4, 41_984, 25_088),
        ("trellis_k2p5_pmul1x_f16", 5, 44_032, 27_136), ("trellis_k3_pmul1x_f16", 6, 46_080, 29_184),
        ("trellis_k4_pmul1x_f16", 8, 41_984, 33_280),
    ];
    let sh_k: &[(&str, u64)] = &[("bm", 128), ("dual_ob", 0), ("dn_split_half", 1)];
    #[rustfmt::skip]
    let dn64: &[(&[(&str, u64)], &str)] = &[
        (&[("bm", 128), ("dual_ob", 1)], "r2_pf_dn2_k2_a8"), (sh_k, "r2_pf_dn1_k2_a8"),
        (&[("bm", 64)], "r2_pf_dn2_k2_a8"), (&[("bm", 32)], "r2_pf_dn2_k2_a8"),
    ];
    for plat in [&g121, &g120, &sm86] {
        for &(form, k2, sm128, sm64) in &forms {
            let dev = a8_dev(plat, form, true);
            let p = low_k(&g_sm, 96, &dev, &[("bm", 128)]);
            assert_eq!(entry_of(&p, PR), "r2_pf_prep_a8");
            assert_eq!(pair(&p), ("r2_pf16_up_k2_a8", "r2_pf16_dn1_k2_a8"));
            let bits = format!("#define R2_PF_K2_BITS {k2}");
            for (s, kind) in [(UP, 5), (DN, 6)] {
                assert!(has_def(&p, s, "#define R2_PF_A8 1") && has_def(&p, s, &bits));
                assert!(has_def(&p, s, &format!("#define R2_PF_KIND {kind}")));
                let ld = find_step(&p, s).kernel.load(0).unwrap();
                assert!(smem(&p, s) == sm128 && sm128 <= 49_152 && ld.trip.fp8_flops > 0.0);
                assert_eq!(ld.group_bytes, sm128 as f64);
            }
            for &(pairs, dn_e) in dn64 {
                let p2 = low_k(&g_sm, 96, &dev, pairs);
                assert_eq!((entry_of(&p2, DN), smem(&p2, DN)), (dn_e, sm64));
            }
        }
    }
    let f = "trellis_k2_pmul1x_f16";
    let clamp = format!("#define R2_CLAMP_BITS {}", 16.0f32.to_bits());
    #[rustfmt::skip]
    let sc = [("su", "b128_f16"), ("sv", "f16"), ("su.down", "f16"), ("sv.down", "b128_f16")];
    for ffn in [896u64, 1792, 3584, 7168] {
        let g = ergo_moe_graph(cap_cfg(512, 10, 1536, ffn, 16.0));
        let d121 = a8_dev(&g121, f, true);
        assert_eq!(entry_of(&low(&g, 2048, &d121), UP), "r2_pf_up_k2_a8");
        let p4k = low(&g, 4096, &d121);
        assert_eq!(pair(&p4k), ("r2_pf16_up_k2_a8", "r2_pf16_dn1_k2_a8"));
        assert!(has_def(&p4k, UP, &clamp));
        let prpe = low_k(&g, 2048, &d121, &[("a8_bm128_rpe", 32)]);
        assert_eq!(entry_of(&prpe, UP), "r2_pf16_up_k2_a8");
        let p120 = low(&g, 2048, &a8_dev(&g120, f, true));
        assert_eq!(entry_of(&p120, UP), "r2_pf16_up_k2_a8");
        let mut dc = a8_dev(&g121, f, true);
        for (p, s) in sc {
            dc.pins = dc.pins.pin(p, named(s).unwrap());
        }
        let pc = low(&g, 4096, &dc);
        let want = ("r2s5_r2_pf16_up_k2_a8", "r2s2_r2_pf16_dn1_k2_a8");
        assert!(entry_of(&pc, PR) == "r2s2_r2_pf_prep_a8" && pair(&pc) == want);
        let mut df16 = r2_dev(&g121, f, f, true);
        df16.pins.act_dtypes.moe = ActDtype::Fp16;
        assert_eq!(entry_of(&low(&g, 4096, &df16), UP), "r2_pf_up_k2_f16");
    }
}

#[test]
fn r2_source_symbols() {
    let gs = include_str!("../src/relu2/group.cu");
    assert!(flatten_for(Backend::Cuda, "moe_relu2_group.kernel", gs).contains("r2_pf_group"));
    let deps = [
        ("a8.cuh", tessera_cuda_trellis_a8::A8_CUH),
        tessera_cuda_relu2::RELU2_COMMON,
    ];
    let ps = include_str!("../src/relu2/prefill.cu");
    let pf = flatten_local(Backend::Cuda, "moe_relu2_pf.kernel", ps, &deps);
    #[rustfmt::skip]
    let syms = [
        "r2_pf_prep", "r2_pf16_up_k2_a8", "R2_PF_UP_FAMILY(r2_pf_up,", "R2_PF_UP_FAMILY(r2_pf16_up,",
        "R2_PF_DN_FAMILY(r2_pf_dn1,", "R2_PF_DN_FAMILY(r2_pf_dn2,", "R2_PF_DN_FAMILY(r2_pf16_dn1,",
        "_k2_mul1", "_k3_mul1", "_k4_mul1", "_k3_pmcgx", "_k4_pmcgx", "_gen",
        "r2p_dn_zero_mix", "r2p_add4",
    ];
    for needle in syms {
        assert!(pf.contains(needle), "missing {needle}");
    }
    let cfg = R2Cfg::new(4, 2, 128, 128, true, true, true);
    let (g, mut rng) = (ergo_moe_graph(cfg), Noise(19));
    let w = R2Weights::make(cfg, "trellis_k2_mul1", "trellis_k2_mul1", &mut rng);
    let x = rng.scaled(&[2, 128], false, 0.5);
    let ids = Tensor::u32(vec![2, 2], vec![0, 2, 1, 3]);
    let gts = Tensor::f32(vec![2, 2], vec![0.6, 0.4, 0.3, 0.7]);
    let out = eval_ref(&g, &w, cfg, &[x, ids, gts]);
    assert!(out.len() == 256 && out.iter().all(|v| v.is_finite()));
}

fn cuda_mx8_runner() -> Option<(Settings, Platform)> {
    let settings = cuda::cuda_settings()?;
    if Device::guess(&settings).platform.arch.is_empty() {
        return None;
    }
    cuda::cuda_runner().filter(|(_, gpu)| gpu.mxfp8_tile().is_some())
}

type PfRun = (Settings, Platform, Noise, Graph, R2Weights);

/// MXFP8 GPU, rng, graph and `form` weights for `cfg`.
fn pf_run(seed: u64, cfg: R2Cfg, form: &str) -> Option<PfRun> {
    let (set, gpu) = cuda_mx8_runner()?;
    let mut rng = Noise(seed);
    let w = R2Weights::make(cfg, form, form, &mut rng);
    Some((set, gpu, rng, ergo_moe_graph(cfg), w))
}

fn assert_pf_close(got: &[f32], want: &[f32], lbl: &str) {
    let ok = got.iter().all(|v| v.is_finite()) && cosine_f32(got, want) >= 0.995;
    assert!(ok, "{lbl}");
}

fn unfused_plan(g: &Graph, rows: u64, base_dev: &Device) -> Plan {
    let p = without_prefix(g, rows, base_dev, "picked_trellis_r2_pf_");
    let ns = names(&p);
    assert!(ns.contains(&"picked_trellis_group"), "missing group");
    let ok = |n: &&str| n.starts_with("picked_pf_t_") || n.starts_with("picked_trellis_prep");
    assert!(ns.iter().any(ok), "missing unfused baseline: {ns:?}");
    p
}

#[test]
fn cuda_pf_parity() {
    let Some((set, gpu)) = cuda_mx8_runner() else {
        return;
    };
    let mut rng = Noise(0x2A1E_5090);
    // Covers odd n_ob=3 (384), k2/k3/k4, signs, bf16_io, and tail.
    for &(h, f, up_f, dn_f, mask, rows) in PF_PARITY {
        let (si, so, bf) = (mask & 1 != 0, mask & 2 != 0, mask & 4 != 0);
        let tail = mask & 8 != 0 || mask == 7;
        let cfg = R2Cfg::new(8, 2, h, f, si, so, tail);
        let (base, w) = (
            ergo_moe_graph(cfg),
            R2Weights::make(cfg, up_f, dn_f, &mut rng),
        );
        let g = opt_bf16_x(base.clone(), bf);
        let mut dev = r2_dev(&gpu, up_f, dn_f, bf);
        let a8 = up_f.ends_with("pmul1x_f16");
        if a8 {
            dev.pins.act_dtypes.moe = tessera_lower::form::ActDtype::Int8;
        }
        let fused = low(&g, rows, &dev.clone().favoring(R2_PF));
        let lbl = format!("{up_f}/{dn_f}/h={h}/bf={bf}/tail={tail}");
        assert_pf_selected(&fused, &lbl);
        assert_eq!(has_def(&fused, UP, "#define R2_PF_A8 1"), a8, "{lbl}");
        let [r_ins, g_ins] = pf_inputs(cfg, rows as usize, bf, &mut rng);
        let (ref_y, got) = (
            eval_ref(&base, &w, cfg, &r_ins),
            eval_plan(fused, &set, &w, &g_ins),
        );
        let unf = eval_plan(unfused_plan(&g, rows, &dev), &set, &w, &g_ins);
        assert_pf_close(&got, &unf, &lbl);
        assert_pf_close(&got, &ref_y, &lbl);
        if !tail {
            assert!(l2(&ref_y) > 0.0 && rel_l2(&got, &ref_y) < 0.1 && rel_l2(&got, &unf) < 0.1);
        }
    }
}

#[test]
fn cuda_pf_knobs() {
    let cfg = R2Cfg::new(6, 2, 384, 256, true, true, false);
    let Some((set, gpu, mut rng, base, w)) = pf_run(0x9A8B_1280, cfg, "trellis_k2_mul1") else {
        return;
    };
    let g = with_bf16_x(base.clone());
    let [r_ins, g_ins] = pf_inputs(cfg, 96, true, &mut rng);
    let ref_y = eval_ref(&base, &w, cfg, &r_ins);
    let sw8 = &[("bm", 128), ("down_swizzle", 8), ("pre_cs", 1)][..];
    #[rustfmt::skip]
    let sets: &[(&str, &[(&str, u64)])] = &[
        ("bm64-dn1", &[("bm", 64), ("dual_ob", 0)]), ("bm128-dn2", &[("bm", 128), ("dual_ob", 1)]),
        ("bm128-dn1", &[("bm", 128), ("dual_ob", 0)]), ("bm128-sw8-cs1", sw8),
    ];
    let dev = r2_dev(&gpu, "trellis_k2_mul1", "trellis_k2_mul1", true);
    for &(lbl, pairs) in sets {
        let plan = low_k(&g, 96, &dev, pairs);
        assert_pf_selected(&plan, lbl);
        assert_pf_close(&eval_plan(plan, &set, &w, &g_ins), &ref_y, lbl);
    }
}

#[test]
fn run_means_fuse() {
    let cfg = R2Cfg::new(256, 8, 8192, 4096, true, false, false);
    let dev = r2_dev(&gb10_plat(), "trellis_k4_mul1", "trellis_k4_mul1", true);
    let p = low(&with_run_means(ergo_moe_graph(cfg), 8), 2048, &dev);
    let ns = names(&p);
    assert!(ns.contains(&DNR) && !ns.contains(&"mean"));
    assert_eq!(entry_of(&p, DNR), "r2_pf16_dn1_k4_mul1");
}

#[test]
fn cuda_pf_run_means() {
    let cfg = R2Cfg::new(6, 2, 384, 256, true, false, false);
    let Some((set, gpu, mut rng, base, w)) = pf_run(0x5E7C_0B12, cfg, "trellis_k4_mul1") else {
        return;
    };
    let [r_ins, g_ins] = pf_inputs(cfg, 96, true, &mut rng);
    let ref_y = eval_ref(&base, &w, cfg, &r_ins);
    let dev = r2_dev(&gpu, "trellis_k4_mul1", "trellis_k4_mul1", true);
    #[rustfmt::skip]
    let sets: &[(u64, &[(&str, u64)])] = &[
        (4, &[("bm", 64), ("dual_ob", 0)]), (8, &[("bm", 128), ("dual_ob", 0)]),
        (16, &[("bm", 128), ("dual_ob", 1)]), (32, &[("bm", 64), ("dual_ob", 1)]),
    ];
    for &(run, pairs) in sets {
        let g = with_run_means(with_bf16_x(base.clone()), run);
        let plan = low_k(&g, 96, &dev, pairs);
        let ns = names(&plan);
        assert!(ns.contains(&DNR) && !ns.contains(&"mean"));
        let outs = eval_outs(plan, &set, &w, &g_ins);
        assert_pf_close(&outs[1], &ref_y, &format!("run {run}"));
        let mean = |c: &[f32]| c.iter().sum::<f32>() / run as f32;
        let want: Vec<f32> = outs[1].chunks(run as usize).map(mean).collect();
        assert!(cosine_f32(&outs[0], &want) >= 0.9999, "run {run} means");
    }
}

const PACKS: &str = "#define R2_PF_OUT_I8 1";

#[test]
fn part8_pairs() {
    let cfg = R2Cfg::new(256, 8, 8192, 4096, true, false, false);
    let mut dev = r2_dev(&gb10_plat(), "trellis_k4_mul1", "trellis_k4_mul1", true);
    dev.knobs.set("ranks:own_part8", 1).unwrap();
    let packs = |g: &Graph| has_def(&low(g, 2048, &dev), DNR, PACKS);
    // A partial that is an output stays plain.
    assert!(!packs(&with_run_means(ergo_moe_graph(cfg), 8)));
    assert!(packs(&with_mean_mix(ergo_moe_graph(cfg), 256, 8)));
}

#[test]
fn cuda_pf_part8() {
    let cfg = R2Cfg::new(6, 2, 384, 256, true, false, true);
    let f = "trellis_k4_mul1";
    let Some((set, gpu, mut rng, _, w)) = pf_run(0x5E7C_0B13, cfg, f) else {
        return;
    };
    let [_, g_ins] = pf_inputs(cfg, 96, true, &mut rng);
    let bare = R2Cfg {
        with_tail: false,
        ..cfg
    };
    let g = with_mean_mix(with_bf16_x(ergo_moe_graph(bare)), cfg.experts, 8);
    let run = |on: u64| {
        let mut dev = r2_dev(&gpu, f, f, true);
        dev.knobs.set("ranks:own_part8", on).unwrap();
        let p = low(&g, 96, &dev);
        let (pk, m) = (has_def(&p, DNR, PACKS), lkey(&p, "rms_scale_mix"));
        (pk, m, eval_outs(p, &set, &w, &g_ins))
    };
    let ((plain, plain_mix, want), (packed, packed_mix, got)) = (run(0), run(1));
    assert!(packed && !plain && packed_mix != plain_mix);
    assert!(cosine_f32(&got[0], &want[0]) >= 0.9999);
    assert!(got[1].iter().all(|v| v.is_finite()) && cosine_f32(&got[1], &want[1]) >= 0.999);
}

#[test]
fn cuda_pf_range() {
    let cfg = R2Cfg::new(4, 2, 256, 256, true, true, false);
    let Some((set, gpu, mut rng, base, w)) = pf_run(0x7A2E_9002, cfg, "trellis_k2_mul1") else {
        return;
    };
    let ids = make_ids(48, 2, 4, &mut rng);
    // Exercises large-range overflow and tiny-range underflow in MXFP8.
    for (lbl, scale) in [("large", 8192.0f32), ("small", 2.0f32.powi(-32))] {
        for (bf16, bm) in [(false, 64u64), (true, 64), (true, 128)] {
            let f = |i| scale * (1.0 + 0.125 * ((i % 5) as f32 - 2.0));
            let (xr, xg) = x_pair_of(vec![48, 256], (0..48 * 256).map(f).collect(), bf16);
            let ref_y = eval_ref(&base, &w, cfg, &[xr, ids.clone()]);
            let dev = r2_dev(&gpu, "trellis_k2_mul1", "trellis_k2_mul1", bf16);
            let plan = low_k(&opt_bf16_x(base.clone(), bf16), 48, &dev, &[("bm", bm)]);
            assert_pf_selected(&plan, lbl);
            let got = eval_plan(plan, &set, &w, &[xg, ids.clone()]);
            assert!(got.iter().all(|v| v.is_finite()) && got.iter().any(|&v| v != 0.0));
            let peak = |v: &[f32]| v.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            let r = peak(&got) / peak(&ref_y).max(1e-38);
            assert!(
                (0.7..=1.35).contains(&r) && cosine_f32(&got, &ref_y) >= 0.99,
                "{lbl}"
            );
        }
    }
}

#[test]
fn cuda_pf_nt16_tails() {
    let Some((set, gpu)) = cuda_mx8_runner() else {
        return;
    };
    let mut rng = Noise(0x16A1_7A11);
    #[rustfmt::skip]
    let specs = [
        ("trellis_k2_mul1", false, 0.0f32, "r2_pf16_up_k2_mul1", "r2_pf16_dn1_k2_mul1", "r2_pf_dn1_k2_mul1"),
        ("trellis_k2_pmul1x_f16", true, 16.0, "r2_pf16_up_k2_a8", "r2_pf16_dn1_k2_a8", "r2_pf_dn1_k2_a8"),
    ];
    for (form, a8, cap, up_e, dn16_e, dn8_e) in specs {
        let cfg = cap_cfg(4, 2, 256, 256, cap);
        let base = ergo_moe_graph(cfg);
        let w = R2Weights::make(cfg, form, form, &mut rng);
        let (g, dev) = (with_bf16_x(base.clone()), dev_for(&gpu, form, true, a8));
        // Test NT=16 tails and dn_split_half second-half addressing.
        for nr in [5usize, 8, 37, 40, 69, 72, 101, 104] {
            let rows = if a8 { 131usize } else { 128 };
            let xv: Vec<f32> = (0..rows * 256).map(|_| rng.draw() * 0.5).collect();
            let (xr, xg) = x_pair_of(vec![rows, 256], xv, true);
            let row = |r: usize| [u32::from(r >= nr), 2 + (r as u32 & 1)];
            let ids = Tensor::u32(vec![rows, 2], (0..rows).flat_map(row).collect());
            let ref_y = eval_ref(&base, &w, cfg, &[xr, ids.clone()]);
            for (sh, dn_e) in [(0u64, dn16_e), (1, dn8_e)] {
                if sh == 0 || nr > 64 {
                    let ks = [("bm", 128), ("dual_ob", 0), ("dn_split_half", sh)];
                    let p = low_k(&g, rows as u64, &dev, &ks);
                    assert_eq!(pair(&p), (up_e, dn_e));
                    let got = eval_plan(p, &set, &w, &[xg.clone(), ids.clone()]);
                    assert_pf_close(&got, &ref_y, &format!("{form}/{nr}/{sh}"));
                }
            }
        }
    }
}

#[test]
fn cuda_pf_k3_parity() {
    let cfg = R2Cfg::new(4, 2, 256, 256, true, true, true);
    let Some((set, gpu, mut rng, base, w)) = pf_run(0x3B2F_5090, cfg, "trellis_k3_mul1") else {
        return;
    };
    let [r_ins, g_ins] = pf_inputs(cfg, 96, true, &mut rng);
    let ref_y = eval_ref(&base, &w, cfg, &r_ins);
    let dev = r2_dev(&gpu, "trellis_k3_mul1", "trellis_k3_mul1", true);
    let fused = low_k(&with_bf16_x(base), 96, &dev, &[("bm", 128), ("dual_ob", 0)]);
    assert_pf_selected(&fused, "k3_mul1/bm=128");
    assert_pf_close(&eval_plan(fused, &set, &w, &g_ins), &ref_y, "k3_mul1");
}

#[test]
fn mx8_f16_selection() {
    let g = with_bf16_x(ergo_moe_graph(R2Cfg::ergo()));
    let (up_f, dn_f) = ("trellis_k2p5_pmul1x_f16", "trellis_k3_pmul1x_f16");
    #[rustfmt::skip]
    let plats = [(gb10_plat(), true), (sm120_plat(), true), (sm89_plat(), false)];
    let (k1, k16) = (
        [("mx8_f16", 1), ("bm", 64), ("dual_ob", 0)],
        [("mx8_f16", 1), ("bm", 128), ("dual_ob", 0)],
    );
    let kd2 = [("mx8_f16", 1), ("bm", 64), ("dual_ob", 1)];
    for (plat, mx8) in plats {
        let dev = r2_dev(&plat, up_f, dn_f, true);
        let p0 = low(&g, 1024, &dev);
        assert_pf_selected(&p0, "mx8_f16=0");
        assert_eq!(entry_of(&p0, UP), "r2_pf_up_k2_f16");
        let p1 = low_k(&g, 1024, &dev, &k1);
        assert_pf_selected(&p1, "mx8_f16=1/bm64");
        if !mx8 {
            assert_eq!(entry_of(&p1, UP), "r2_pf_up_k2_f16");
            continue;
        }
        assert_eq!(pair(&p1), ("r2_pf_up_k2_mx8", "r2_pf_dn1_k2_mx8"));
        assert!(!has_def(&p1, UP, "#define R2_PF_FORCE_FP16 1"));
        assert!(has_def(&p1, UP, "#define R2_PF_K2_BITS 5"));
        assert!(has_def(&p1, DN, "#define R2_PF_K2_BITS 6"));
        let p16 = low_k(&g, 1024, &dev, &k16);
        assert_eq!(pair(&p16), ("r2_pf16_up_k2_mx8", "r2_pf16_dn1_k2_mx8"));
        assert_eq!(
            entry_of(&low_k(&g, 1024, &dev, &kd2), DN),
            "r2_pf_dn2_k2_mx8"
        );
    }
}

#[test]
fn cuda_pf_mx8f16_parity() {
    let Some((set, gpu)) = cuda_mx8_runner() else {
        return;
    };
    let mut rng = Noise(0x2A1E_5095);
    let cfg = R2Cfg::new(8, 2, 256, 256, true, true, false);
    let (base, g) = (ergo_moe_graph(cfg), with_bf16_x(ergo_moe_graph(cfg)));
    #[rustfmt::skip]
    let modes = [
        ("bm64-dn1", 64u64, 0u64, "r2_pf_up_k2_mx8", "r2_pf_dn1_k2_mx8"),
        ("bm64-dn2", 64, 1, "r2_pf_up_k2_mx8", "r2_pf_dn2_k2_mx8"),
        ("bm128-dn1", 128, 0, "r2_pf16_up_k2_mx8", "r2_pf16_dn1_k2_mx8"),
    ];
    #[rustfmt::skip]
    let pairs = [
        ("trellis_k2p5_pmul1x_f16", "trellis_k3_pmul1x_f16"), ("trellis_k2_pmul1x_f16", "trellis_k4_pmul1x_f16"),
        ("trellis_k2_mul1_f16", "trellis_k3_mul1_f16"), ("trellis_k4_mul1_f16", "trellis_k4_mul1_f16"),
    ];
    for (up_f, dn_f) in pairs {
        let w = R2Weights::make(cfg, up_f, dn_f, &mut rng);
        let [r_ins, g_ins] = pf_inputs(cfg, 96, true, &mut rng);
        let ref_y = eval_ref(&base, &w, cfg, &r_ins);
        let dev = r2_dev(&gpu, up_f, dn_f, true);
        for (lbl, bm, dual, up_e, dn_e) in modes {
            let ks = [("mx8_f16", 1), ("bm", bm), ("dual_ob", dual)];
            let p = low_k(&g, 96, &dev, &ks);
            assert_eq!(pair(&p), (up_e, dn_e));
            assert_tol(&eval_plan(p, &set, &w, &g_ins), &ref_y, 0.995, 0.15, lbl);
        }
    }
}

#[test]
fn cuda_pf_a8_bm128() {
    let Some((set, gpu)) = cuda_sm80() else {
        return;
    };
    let mut rng = Noise(0xA812_8001);
    #[rustfmt::skip]
    let modes = [(0u64, 0u64, "r2_pf16_dn1_k2_a8"), (1, 0, "r2_pf_dn2_k2_a8"), (0, 1, "r2_pf_dn1_k2_a8")];
    // F32/BF16, clamp=16, k2/k3/k4, odd rows, pruned TP/2 widths.
    #[rustfmt::skip]
    let cases = [
        ("k2-f32-odd", "trellis_k2_pmul1x_f16", 384u64, 256u64, 16.0f32, false, 131usize, true),
        ("k3-pruned-bf16", "trellis_k3_pmul1x_f16", 256, 896, 16.0, true, 131, true),
        ("k4-ws1-f32", "trellis_k4_pmul1x_f16", 256, 256, 0.0, false, 128, true),
        ("k2-flash-1k", "trellis_k2_pmul1x_f16", 1536, 896, 16.0, true, 1024, false),
    ];
    for (lbl, form, h, ffn, cap, bf16, rows, cpu) in cases {
        let cfg = cap_cfg(2, 2, h, ffn, cap);
        let base = ergo_moe_graph(cfg);
        let w = R2Weights::make(cfg, form, form, &mut rng);
        let g = opt_bf16_x(base.clone(), bf16);
        let [r_ins, g_ins] = pf_inputs(cfg, rows, bf16, &mut rng);
        let (dev, r64) = (a8_dev(&gpu, form, bf16), rows as u64);
        let ref_y = if cpu {
            eval_ref(&base, &w, cfg, &r_ins)
        } else {
            eval_plan(unfused_plan(&g, r64, &dev), &set, &w, &g_ins)
        };
        let y64 = eval_plan(low_k(&g, r64, &dev, &[("bm", 64)]), &set, &w, &g_ins);
        for (dob, sh, dn_e) in modes {
            let ks = [("bm", 128), ("dual_ob", dob), ("dn_split_half", sh)];
            let p = low_k(&g, r64, &dev, &ks);
            assert_eq!(pair(&p), ("r2_pf16_up_k2_a8", dn_e));
            let got = eval_plan(p, &set, &w, &g_ins);
            assert_tol(&got, &ref_y, 0.995, 0.1, lbl);
            assert_tol(&got, &y64, 0.9999, 5e-3, lbl);
        }
    }
}

#[test]
fn mix_fuse_plan() {
    use tessera_graph::Order;
    let c1 = cap_cfg(128, 10, 1536, 1792, 16.0);
    let b32 = with_direct_mix(ergo_moe_graph(c1), false);
    let bbf = with_direct_mix(ergo_moe_graph(c1), true);
    let (ep, tp) = (shard4(&bbf, MoeShard::Ep), shard4(&b32, MoeShard::Tp));
    let c0 = R2Cfg::new(8, 2, 256, 256, false, false, false);
    let nsg = with_direct_mix(ergo_moe_graph(c0), false);
    #[rustfmt::skip]
    let specs = [
        (&b32, gb10_plat(), "trellis_k2_pmul1x_f16", 4096u64, false, true, "m_r2_pf16_dn1_k2_a8"),
        (&ep, gb10_plat(), "trellis_k2_pmul1x_f16", 4096, true, true, "m_r2_pf16_dn1_k2_a8"),
        (&tp, gb10_plat(), "trellis_k2_pmul1x_f16", 2048, false, false, "m_r2_pf_dn2_k2_f16"),
        (&tp, sm89_plat(), "trellis_k2_pmul1x_f16", 2048, false, false, "m_r2_pf_dn2_k2_f16"),
        (&nsg, gb10_plat(), "trellis_k2_mul1", 96, false, false, "m_r2_pf_dn1_k2_mul1"),
    ];
    for (gr, plat, f, rows, bf, a8, want_e) in specs {
        let (dev, g) = (dev_for(&plat, f, bf, a8), opt_bf16_x(gr.clone(), bf));
        let p = low(&g, rows, &dev);
        let (dn, ns) = (find_step(&p, DN), names(&p));
        let wf = tessera_lower::form::named(if bf { "bf16" } else { "f32" }).unwrap();
        let nl = dn.kernel.launches(dn).len();
        assert_pf_selected(&p, want_e);
        assert!(entry_of(&p, DN) == want_e && dn.kernel.order() == Order::Any && nl == 2);
        assert!(!ns.contains(&"mix") && ns.contains(&"picked_trellis_cast_bf16") == bf);
        assert!(has_def(&p, DN, "#define R2_PF_MIX 1") && p.order() == Order::Any);
        assert!(dn.kernel.accepts(dn.reads.len() - 1, wf));
        if rows == 4096 {
            let pm = low(&with_run_means(g.clone(), 8), rows, &dev);
            let mn = names(&pm);
            assert!(!mn.contains(&DNR) && entry_of(&pm, DN) == want_e);
            assert!(mn.contains(&"picked_trellis_cast_bf16") == bf);
        }
        let p0 = low_k(&g, rows, &dev, &[("fuse_mix", 0)]);
        assert!(names(&p0).contains(&"mix") && !entry_of(&p0, DN).starts_with("m_"));
        assert_eq!(find_step(&p0, DN).kernel.order(), Order::PerConfig);
    }
    let cfg = R2Cfg::new(4, 2, 128, 128, false, false, false);
    let (g, mut rng) = (with_direct_mix(ergo_moe_graph(cfg), false), Noise(0x1017));
    let w = R2Weights::make(cfg, "trellis_k2_mul1", "trellis_k2_mul1", &mut rng);
    let x = rng.scaled(&[2, 128], false, 0.5);
    let ids = Tensor::u32(vec![2, 2], vec![0, 2, 1, 3]);
    let gts = rng.scaled(&[2, 2], false, 0.5);
    let out = eval_ref(&g, &w, cfg, &[x, ids, gts]);
    assert!(out.len() == 256 && out.iter().all(|v| v.is_finite()));
}

#[test]
fn cuda_pf_mix_parity() {
    let Some((set, gpu)) = cuda_sm80() else {
        return;
    };
    let mut rng = Noise(0x1017_A801);
    #[rustfmt::skip]
    let cases = [
        ("a8-f32", "trellis_k2_pmul1x_f16", cap_cfg(4, 2, 384, 256, 16.0), false, true, 131usize),
        ("a8-bf16-k10", "trellis_k2_pmul1x_f16", cap_cfg(16, 10, 1536, 896, 16.0), true, true, 131),
        ("mx8-f32-nosg", "trellis_k2_mul1", R2Cfg::new(4, 2, 256, 256, false, false, false), false, false, 96),
    ];
    for (lbl, form, cfg, bf, a8, rows) in cases {
        let base = with_direct_mix(ergo_moe_graph(cfg), bf);
        let g = opt_bf16_x(base.clone(), bf);
        let w = R2Weights::make(cfg, form, form, &mut rng);
        let ([mut r_all, mut g_all], tk) = (pf_inputs(cfg, rows, bf, &mut rng), cfg.top_k as usize);
        let gates = rng.scaled(&[rows, tk], false, 0.5);
        r_all.push(gates.clone());
        g_all.push(gates);
        let (dev, r64) = (dev_for(&gpu, form, bf, a8), rows as u64);
        let ref_y = if cfg.hidden <= 384 {
            eval_ref(&base, &w, cfg, &r_all)
        } else {
            eval_plan(low_k(&g, r64, &dev, &[("fuse_mix", 0)]), &set, &w, &g_all)
        };
        for (bm, dob, sh) in [(64u64, 0u64, 0u64), (64, 1, 0), (128, 0, 0), (128, 0, 1)] {
            if bm == 128 && !a8 && tessera_device::sm_arch(&gpu.arch) < Some(120) {
                continue;
            }
            let ks = [("bm", bm), ("dual_ob", dob), ("dn_split_half", sh)];
            let p = low_k(&g, r64, &dev, &ks);
            assert!(!names(&p).contains(&"mix") && entry_of(&p, DN).starts_with("m_"));
            assert_tol(&eval_plan(p, &set, &w, &g_all), &ref_y, 0.995, 0.1, lbl);
        }
        // All-off-rank and mixed-off-rank ids check zeroing and tile skip.
        if lbl == "a8-f32" {
            let k128 = [("bm", 128), ("dual_ob", 0)];
            let kref = [("bm", 128), ("dual_ob", 0), ("fuse_mix", 0)];
            let run = |ks: &[(&str, u64)], idv| {
                let ids = Tensor::u32(vec![rows, tk], idv);
                let ins = [g_all[0].clone(), ids, g_all[2].clone()];
                eval_plan(low_k(&g, r64, &dev, ks), &set, &w, &ins)
            };
            assert!(run(&k128, vec![99; rows * tk]).iter().all(|&v| v == 0.0));
            let mut mv = vec![99u32; rows * tk];
            for r in (0..rows).step_by(2) {
                mv[r * tk] = (r % cfg.experts as usize) as u32;
            }
            let (got, want) = (run(&k128, mv.clone()), run(&kref, mv));
            assert_tol(&got, &want, 0.9999, 1e-3, "off-rank");
        }
    }
}
