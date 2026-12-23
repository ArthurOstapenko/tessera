use crate::fuse::{
    AddNorm, check_add_norm, check_hc_post, check_map_norm_with, check_narrow_add_norm,
    check_narrow_step, check_plain_add_with, rs_scratch_bytes, slot_dead_after,
};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::kernels::{AllReduce, Map, MapStage, ReduceScatter};
use tessera_lower::{
    Arg, ByBackend, DType, Kernel, KernelRef, Launch, Output, Plan, Shape, Slot, Source, Step,
};

/// Kernel `.0` with one launch of the values `.1`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Named(&'static str, [u32; 3]);

impl Kernel for Named {
    fn name(&self) -> &'static str {
        self.0
    }
    fn source(&self) -> Source {
        let (entry, text) = (self.0, ByBackend::default());
        Source::Fixed { entry, text }
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        let args = self.1.iter().map(Arg::value).collect();
        vec![Launch {
            args,
            shape: Shape::Line(1),
        }]
    }
}

/// An all-reduce kernel writing `w` over `wire`.
fn ar_k(w: Slot, wire: DType) -> KernelRef {
    let (len, bf16) = (w.len, w.form.name() == "bf16");
    KernelRef::new(AllReduce { len, wire, bf16 })
}

fn st(r: &[Slot], w: Slot, a: &[Slot], k: &'static str) -> Step {
    let kr = if k.is_empty() {
        ar_k(w, DType::F32)
    } else {
        KernelRef::new(Named(k, [0; 3]))
    };
    let also = a.into();
    Step {
        also,
        ..Step::new(kr, "t", r.into(), w)
    }
}

fn pl(steps: Vec<Step>, o: Option<Slot>) -> Plan {
    let shape = vec![6144];
    let outputs = o.map(|slot| Output { slot, shape }).into_iter().collect();
    Plan {
        outputs,
        steps,
        ..Default::default()
    }
}

/// `pl` split over `ranks` ranks.
fn ranked(steps: Vec<Step>, o: Option<Slot>, ranks: u32) -> Plan {
    Plan {
        ranks,
        ..pl(steps, o)
    }
}

fn two(a: Step, b: Step) -> Plan {
    pl(vec![a, b], None)
}

fn slot(b: u32, w: usize, bf16: bool) -> Slot {
    let form = if bf16 { BF16_FORM } else { F32_FORM };
    let s = Slot::floats(b, w);
    Slot { form, ..s }
}

fn win(s: Slot, offset: usize, len: usize) -> Slot {
    Slot { offset, len, ..s }
}

/// A step running `k` with launch values `v`.
fn named(k: &'static str, v: [u32; 3], reads: &[Slot], dst: Slot) -> Step {
    Step::new(KernelRef::new(Named(k, v)), "t", reads.into(), dst)
}

/// `check_add_norm` on `first` then `next`.
fn add_norm(first: Step, next: Step, vals: &[u32], ptr: impl Fn(Slot) -> u64) -> Option<AddNorm> {
    let p = two(first, next);
    check_add_norm(&p, &p.steps[0], 1, &p.steps[1], vals, ptr)
}

/// A plan of copies of `s`, keeping `live`.
fn plan_of(s: &[&Step], live: Option<Slot>) -> Plan {
    pl(s.iter().map(|x| (*x).clone()).collect(), live)
}

/// Two-rank scratch bytes where FP8 fits within `cap` values.
fn scratch(s: &[&Step], live: Option<Slot>, cap: usize) -> usize {
    let mut p = plan_of(s, live);
    p.ranks = 2;
    let fits = |r: usize, w, d| r * w <= cap && w <= 8192 && d == DType::Fp8;
    rs_scratch_bytes(&p, 0..p.steps.len(), fits)
}

/// A one-stage `Map` of `a` and `b` into `d`.
fn map2(a: Slot, b: Slot, d: Slot, stage: MapStage) -> Step {
    let k = Map(vec![stage], vec![None], vec![a.form, b.form], d.form, true);
    Step::new(KernelRef::new(k), "t", vec![a, b], d)
}

/// A reduce-scatter of `total` values into `dst`.
fn rs_step(total: usize, wire: DType, bf16: bool, dst: Slot) -> Step {
    let k = ReduceScatter {
        start: 0,
        total,
        wire,
        bf16,
    };
    Step::new(KernelRef::new(k), "t", vec![slot(0, total, bf16)], dst)
}

/// An all-reduce then `intel_hc_post`, with BF16 flags per slot.
fn hc_case(hidden: usize, hc: usize, bf: [bool; 4]) -> (Plan, [Slot; 4]) {
    let [hyper_b, y_b, inj_b, out_b] = bf;
    let (src, ar) = (slot(0, hidden, y_b), slot(1, hidden, y_b));
    let hyper = slot(2, hc * hidden, hyper_b);
    let inj = slot(3, hc, inj_b);
    let out = slot(4, hc * hidden, out_b);
    let p = two(
        st(&[src], ar, &[], ""),
        st(&[hyper, ar, inj], out, &[], "intel_hc_post"),
    );
    (p, [src, hyper, inj, out])
}

fn p_id(s: Slot) -> u64 {
    s.buffer as u64
}

fn off(s: Slot) -> u64 {
    s.buffer as u64 + 10
}

fn addr(s: Slot) -> u64 {
    (s.buffer as u64 + 1) * 1000
}

/// A width-`w` add-norm saving to `save`, as `bf16` or F32.
fn alias_save(w: usize, bf16: bool, save: Slot) -> Option<AddNorm> {
    let [s0, s1, s2, s3, s4] = [0, 1, 2, 3, 4].map(|b| slot(b, w, bf16));
    let next = st(&[s1, s2, s3], s4, &[save], "block_add_norm_save");
    add_norm(
        st(&[s0], s1, &[], ""),
        next,
        &[1, w as u32, 1e-5f32.to_bits()],
        p_id,
    )
}

/// Norm `name` after an all-reduce. `want` marks unit offset.
fn norm_case(name: &'static str, want: bool, s: [Slot; 6], v: &[u32]) {
    let [s0, s1, s2, c, nar_b, out_b] = s;
    let (save, add) = (name.ends_with("_save"), name.contains("add_norm"));
    let reads: &[Slot] = if add { &[s1, s2, c] } else { &[s1, c] };
    let also: &[Slot] = if save { &[nar_b] } else { &[] };
    let g = add_norm(st(&[s0], s1, &[], ""), st(reads, out_b, also, name), v, off).unwrap();
    let t = (g.from, g.weight, g.out, g.rows, g.width);
    let u = (g.plus_one, g.save.is_some(), g.resid != 0);
    assert_eq!((t, u), ((10, 13, 14, 1, 6144), (want, save, add)));
}

/// Narrowed add-norm `name`. A live AR or narrow output refuses.
fn narrow_case(name: &'static str, one: bool, s: [Slot; 6], v: &[u32]) {
    let [s0, s1, s2, c, nar_b, out_b] = s;
    let cn = |p: &Plan| check_narrow_add_norm(p, &p.steps[0], 1, 2, v, p_id);
    let ns = vec![
        st(&[s0], s1, &[], ""),
        st(&[s1], nar_b, &[], "narrow"),
        st(&[nar_b, s2, c], out_b, &[s2], name),
    ];
    let ng = cn(&pl(ns.clone(), None)).unwrap();
    assert!(!ng.io_bf16 && ng.ar_round_bf16 && !ng.resid_bf16 && ng.out_bf16 && !ng.save_bf16);
    assert_eq!((ng.plus_one, ng.save.is_some()), (one, true), "{name}");
    assert!(cn(&pl(ns.clone(), Some(s1))).is_none());
    assert!(cn(&pl(ns, Some(nar_b))).is_none());
}

#[test]
fn fuse_ar_checks() {
    let [s0, s1, s2, s3] = [0, 1, 2, 3].map(|b| Slot::floats(b, 6144));
    let (sm0, sm3) = (Slot::floats(0, 2048), Slot::floats(3, 2048));
    let (b0, b1) = (st(&[s1, s2], s3, &[s2], ""), st(&[s3], sm0, &[], ""));
    let a = two(st(&[s1, s2], s1, &[s2], ""), st(&[s1], s3, &[], ""));
    let b = pl(vec![b0.clone(), b1.clone(), st(&[sm0], sm3, &[], "")], None);
    let c3 = st(&[win(s1, 8192, 4096)], Slot::floats(3, 4096), &[], "");
    let c = pl(vec![b0, b1, c3], None);
    assert!(slot_dead_after(&a, 0, s1));
    assert!(slot_dead_after(&b, 0, s1));
    assert!(!slot_dead_after(&c, 0, s1));
    let v = [1, 6144, 1e-5f32.to_bits()];
    let ar01 = || st(&[s0], s1, &[], "");
    let p = two(ar01(), st(&[s1, s2], s3, &[], "block_norm"));
    let bad = st(&[s1, Slot::floats(2, 2048)], s3, &[], "lane_norm");
    assert!(add_norm(ar01(), bad, &v, p_id).is_none());
    let live = pl(p.steps, Some(s1));
    assert!(check_add_norm(&live, &live.steps[0], 1, &live.steps[1], &v, p_id).is_none());
    // Uncached BF16 re-reads residual, so overlapping save corrupts it.
    let r = slot(2, 8256, true);
    assert!(alias_save(8256, true, r).is_none());
    assert!(alias_save(8256, true, win(r, 64, r.len)).is_none());
    assert!(alias_save(8256, true, slot(5, 8256, true)).is_some());
    assert!(alias_save(8192, true, slot(2, 8192, true)).is_some());
    assert!(alias_save(8256, false, slot(2, 8256, false)).is_some());
    let [a, b, c, d] = [0, 1, 3, 4].map(|i| slot(i, 6144, true));
    let next = st(&[b, s2, c], d, &[s2], "block_add_norm_save");
    let mg = add_norm(st(&[a], b, &[], ""), next, &v, p_id).unwrap();
    assert!(mg.io_bf16 && !mg.resid_bf16 && mg.w_bf16 && mg.out_bf16 && !mg.save_bf16);
    assert!(!mg.ar_round_bf16);
    let (nar_b, out_b) = (slot(5, 6144, true), slot(4, 6144, true));
    let ck = |name, want| norm_case(name, want, [s0, s1, s2, c, nar_b, out_b], &v);
    let pair = |a: &'static str, b: &'static str| (ck(a, false), ck(b, true));
    pair("block_add_norm_save", "block_add_norm1_save");
    pair("lane_add_norm_save", "lane_add_norm1_save");
    pair("block_add_norm", "block_add_norm1");
    pair("lane_add_norm", "lane_add_norm1");
    pair("block_norm", "block_norm1");
    pair("lane_norm", "lane_norm1");
    let narrow = |name, one| narrow_case(name, one, [s0, s1, s2, c, nar_b, out_b], &v);
    narrow("block_add_norm_save", false);
    narrow("block_add_norm1_save", true);
    let rej = |s, vals: &[u32]| assert!(add_norm(ar01(), s, vals, p_id).is_none());
    let wide = Slot { len: 12288, ..c };
    let extra = [1, 6144, v[2], 8192, 64];
    rej(st(&[s1, wide], out_b, &[], "block_norm1"), &v);
    rej(st(&[s1, c], out_b, &[], "lane_norm1"), &extra);
    let add3 = st(&[s1, s2, c], out_b, &[nar_b], "block_add3_norm1_save");
    rej(add3, &v);
    let over = |write, also| {
        let next = st(&[s1, s2, s3], write, &[also], "block_add_norm_save");
        add_norm(ar01(), next, &v, p_id)
    };
    assert!(over(s0, Slot::floats(4, 6144)).is_some());
    assert!(over(Slot::floats(4, 6144), s0).is_some());
}

#[test]
fn hc_post_gates() {
    let (hidden, hc) = (6144usize, 4usize);
    let vals = [1u32, hc as u32, hidden as u32];
    let post = |p: &Plan, step: &Step, v: &[u32]| check_hc_post(p, &p.steps[0], 1, step, v, off);
    let case = |a, b, c, d| hc_case(hidden, hc, [a, b, c, d]);
    // Only whole vec4 columns fuse.
    for odd in [6143usize, 1] {
        let (p, _) = hc_case(odd, hc, [false; 4]);
        assert!(post(&p, &p.steps[1], &[1, hc as u32, odd as u32]).is_none());
    }
    // Uniform f32 leaves flags at zero.
    let (p, _) = case(false, false, false, false);
    let g = post(&p, &p.steps[1], &vals).unwrap();
    let got = (
        g.from, g.hyper, g.inj, g.out, g.rows, g.hc, g.hidden, g.flags, g.io_bf16, g.wire,
    );
    assert_eq!(got, (10, 12, 13, 14, 1, hc, hidden, 0, false, DType::F32));
    // Uniform bf16 leaves flags at 0xF.
    let (p, _) = case(true, true, true, true);
    let g = post(&p, &p.steps[1], &vals).unwrap();
    assert_eq!((g.flags, g.io_bf16), (0xF, true));
    // Mixed forms need the flags argument.
    let (p, _) = case(true, true, false, true);
    assert!(post(&p, &p.steps[1], &vals).is_none());
    let mut four = vals.to_vec();
    four.push(0b1011);
    assert_eq!(post(&p, &p.steps[1], &four).unwrap().flags, 0b1011);
    four[3] = 0;
    assert!(post(&p, &p.steps[1], &four).is_none());
    let (p, [src, hyper, inj, out]) = case(false, false, false, false);
    let ar = Slot::floats(1, hidden);
    let post_k = "intel_hc_post";
    // Wrong `y`, aliased `out`, or plain `hc_post` all refuse.
    for (r, o, k) in [
        ([hyper, inj, src], out, post_k),
        ([hyper, ar, win(out, 0, hc)], out, post_k),
        ([hyper, ar, inj], src, post_k),
        ([hyper, ar, inj], out, "hc_post"),
    ] {
        assert!(post(&p, &st(&r, o, &[], k), &vals).is_none(), "{r:?}");
    }
    // Counts must describe the all-reduce output exactly.
    for bad in [
        [1, hc as u32, hidden as u32 - 4],
        [1, hc as u32 + 1, hidden as u32],
    ] {
        assert!(post(&p, &p.steps[1], &bad).is_none());
    }
    // A live all-reduce output blocks the fold.
    let live = pl(p.steps, Some(ar));
    assert!(post(&live, &live.steps[1], &vals).is_none());
}

/// Rows and width of the reduce-scatter cases.
const ROWS: usize = 512;
const WIDTH: usize = 6144;
const LEN: usize = ROWS * WIDTH;
const VALS: [u32; 3] = [ROWS as u32, WIDTH as u32, 1e-5f32.to_bits()];

/// The slots of the reduce-scatter cases.
fn rs_slots() -> [Slot; 9] {
    let (rs_f32, nar_b) = (slot(1, LEN, false), slot(2, LEN, true));
    let (resid, sum) = (slot(3, LEN, false), slot(4, LEN, false));
    let (w, out, res_b) = (slot(5, WIDTH, true), slot(6, LEN, true), slot(3, LEN, true));
    let (src_f, src_b) = (slot(0, LEN, false), slot(0, LEN, true));
    [rs_f32, nar_b, resid, sum, w, out, res_b, src_f, src_b]
}

fn rs_of(wire: DType, bf16: bool, dst: Slot) -> Step {
    rs_step(LEN * 2, wire, bf16, dst)
}

fn nm(n: &'static str, reads: &[Slot], dst: Slot) -> Step {
    named(n, VALS, reads, dst)
}

fn gr(inp: Slot) -> Step {
    st(&[inp], slot(7, LEN, true), &[], "gather_rows")
}

fn sc(s: &[&Step], live: Option<Slot>) -> usize {
    scratch(s, live, LEN)
}

/// `check_map_norm_with` for step 0 into steps `a` and `n`.
fn map_norm(p: &Plan, ar: (Slot, bool), a: usize, n: usize, ov: Option<u64>) -> Option<AddNorm> {
    check_map_norm_with(p, &p.steps[0], ar, a, n, &VALS, ov, addr)
}

/// Norm `name` after RS, narrow and add.
fn map_norm_case(name: &'static str) {
    let [rs_f32, nar_b, resid, sum, w, out, res_b, ..] = rs_slots();
    let (rs, rs_b) = (
        rs_of(DType::Fp8, false, rs_f32),
        rs_of(DType::Fp8, true, nar_b),
    );
    let (nar, add) = (
        st(&[rs_f32], nar_b, &[], "narrow"),
        map2(resid, nar_b, sum, MapStage::Add),
    );
    let r1 = |p: &Plan, ov| map_norm(p, (nar_b, false), 1, 2, ov);
    let want = name.ends_with('1');
    let norm = nm(name, &[sum, w], out);
    let plan = plan_of(&[&rs, &nar, &add, &norm], Some(sum));
    let narrowed = check_narrow_step(&plan, &plan.steps[0], 1).unwrap();
    let g = map_norm(&plan, (narrowed, true), 2, 3, None).unwrap();
    let t = (g.rows, g.width, g.save, g.ar_round_bf16, g.plus_one);
    assert_eq!(t, (ROWS, WIDTH, Some(5000), true, want), "{name}");
    // Aliased output over residual requires a scratch redirect.
    let al = nm(name, &[sum, w], res_b);
    let aliased = plan_of(&[&rs_b, &add, &al], Some(sum));
    let out_ov = r1(&aliased, Some(9999)).unwrap();
    assert!(r1(&aliased, None).is_none() && (out_ov.out, out_ov.plus_one) == (9999, want));
    let gra = gr(res_b);
    let s2 = sc(&[&rs_b, &add, &al, &gra], Some(sum));
    let s3 = sc(&[&rs, &nar, &add, &al, &gra], Some(sum));
    let s0 = sc(&[&rs_b, &add, &norm, &gr(out)], Some(sum));
    assert_eq!((s2, s3, s0), (res_b.bytes(), res_b.bytes(), 0), "{name}");
    // Dead sum elides save.
    let g2 = r1(&plan_of(&[&rs_b, &add, &norm], None), None).unwrap();
    let g2s = (g2.save, g2.io_bf16, g2.ar_round_bf16, g2.plus_one);
    assert_eq!(g2s, (None, true, false, want), "{name}");
}

#[test]
fn rs_map_norm_checks() {
    for name in ["block_norm", "block_norm1", "lane_norm", "lane_norm1"] {
        map_norm_case(name);
    }
    let [rs_f32, nar_b, resid, sum, w, out, res_b, src_f, src_b] = rs_slots();
    let mk_map = |stage, dst| map2(resid, nar_b, dst, stage);
    let (rs_b, add) = (rs_of(DType::Fp8, true, nar_b), mk_map(MapStage::Add, sum));
    let r1 = |p: &Plan, ov| map_norm(p, (nar_b, false), 1, 2, ov);
    let mul = mk_map(MapStage::Mul, sum);
    let k = nm("block_norm", &[sum, w], out);
    assert!(r1(&plan_of(&[&rs_b, &mul, &k], None), None).is_none());
    // Ineligible grouped norm1 reserves zero scratch.
    let grp = named(
        "block_norm1",
        [VALS[0] * 2, VALS[1] / 2, VALS[2]],
        &[sum, w],
        res_b,
    );
    assert_eq!(sc(&[&rs_b, &add, &grp, &gr(res_b)], Some(sum)), 0);
    // A BF16 or FP8 wire keeps `src` apart from outputs.
    let ck = |wire, bf16, dst, next| add_norm(rs_of(wire, bf16, dst), next, &VALS, addr).is_some();
    let n1 = nm("block_norm1", &[rs_f32, w], src_f);
    let mut ns = nm("block_add_norm1_save", &[rs_f32, resid, w], out);
    ns.also = vec![src_f];
    let nd = nm("block_norm1", &[src_b, w], out);
    assert!(!ck(DType::Bf16, false, rs_f32, n1.clone()) && !ck(DType::Bf16, false, rs_f32, ns));
    assert!(!ck(DType::Fp8, true, src_b, nd) && ck(DType::F32, false, rs_f32, n1));
    let n_src = nm("block_norm1", &[sum, w], src_b);
    let p_src = plan_of(&[&rs_b, &add, &n_src], Some(sum));
    assert!(r1(&p_src, None).is_none() && r1(&p_src, Some(9999)).is_some());
    let gr_src = gr(src_b);
    let s_src = [&rs_b, &add, &n_src, &gr_src];
    assert_eq!(sc(&s_src, Some(sum)), src_b.bytes());
    // Grid-ineligible shape or wire reserves zero scratch.
    let rs_bf = rs_of(DType::Bf16, true, nar_b);
    assert_eq!(scratch(&s_src, Some(sum), LEN - 1), 0);
    assert_eq!(sc(&[&rs_bf, &add, &n_src, &gr_src], Some(sum)), 0);
    let add_s = mk_map(MapStage::Add, src_f);
    let n_sav = nm("block_norm1", &[src_f, w], res_b);
    let p_sav = plan_of(&[&rs_b, &add_s, &n_sav], Some(src_f));
    assert!(r1(&p_sav, None).is_none() && r1(&p_sav, Some(9999)).is_none());
    assert_eq!(sc(&[&rs_b, &add_s, &n_sav, &gr(res_b)], Some(src_f)), 0);
}

#[test]
fn plain_add_checks() {
    let [ai, ao, re, ou] = [0, 1, 2, 3].map(|b| slot(b, 7168, true));
    let ar = Step::new(ar_k(ao, DType::Bf16), "t", vec![ai], ao);
    let chk = |p: &Plan| check_plain_add_with(p, &p.steps[0], (ao, false), 1, false, addr);
    let pair =
        |d, stage, live, ranks| ranked(vec![ar.clone(), map2(re, ao, d, stage)], live, ranks);
    let p4 = pair(ou, MapStage::Add, None, 4);
    let g = chk(&p4).unwrap();
    assert_eq!(
        (g.weight, g.save, g.rows, g.width, g.from, g.resid, g.out),
        (0, None, 28, 256, 1000, 3000, 4000)
    );
    let six = pair(ou, MapStage::Add, None, 6);
    assert_eq!(chk(&six).unwrap().width, 7168);
    let in_place = pair(re, MapStage::Add, None, 4);
    assert_eq!(chk(&in_place).unwrap().out, 3000);
    for bad in [
        pair(ai, MapStage::Add, None, 4),
        pair(ou, MapStage::Add, Some(ao), 4),
        pair(ou, MapStage::Mul, None, 4),
    ] {
        assert!(chk(&bad).is_none());
    }
    let n = 128 * 7168;
    let rf = slot(1, n, false);
    let [nb, rr, ro] = [2, 3, 4].map(|b| slot(b, n, true));
    let rs = rs_step(n * 4, DType::Fp8, false, rf);
    let nar_s = st(&[rf], nb, &[], "narrow");
    let rp = ranked(vec![rs, nar_s, map2(rr, nb, ro, MapStage::Add)], None, 4);
    let nar = check_narrow_step(&rp, &rp.steps[0], 1).unwrap();
    let rg = check_plain_add_with(&rp, &rp.steps[0], (nar, true), 2, true, addr).unwrap();
    assert_eq!(
        (rg.weight, rg.rows, rg.width, rg.ar_round_bf16, rg.io_bf16),
        (0, 128, 7168, true, false)
    );
}
