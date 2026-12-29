//! Warp-split-K narrow and multi-output MXFP8 CUDA decode GEMV.

use crate::mxfp8_decode::check_bounds;
use crate::{MatmulSite, match_matmul_with, plain_bf16};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{Op, Order, Stage};
use tessera_kernel_registry::names;
use tessera_linear::gemv_epilogue;
use tessera_linear::io::{mx8_code, mx8_weight, x_accepts};
use tessera_lower::form::{BF16_FORM, Load as Stored, writable};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};

pub(crate) const SRC: &str = include_str!("mxfp8_narrow.cu");
const MIN_MULTI_N: usize = 512;
pub(crate) const MAX_MULTI: usize = 4;

tessera_device::device_module!(
    cuda_text,
    cuda_source_with = Cuda("mxfp8_narrow.kernel", SRC, crate::LINEAR_UTIL)
);

tessera_kernel_registry::knob_table! {
    kernel "mxfp8_narrow" as NarrowTune;
    warps = 8, knob 1..=8;
    min_blocks = 2, knob 1..=8;
    load_hint, knob 0..=2, unset;
    load_hint = 1, chip "sm_120";
    unroll = 8, knob 1..=8;
    max_narrow_n = 512, knob 0..=u32::MAX as u64;
    min_narrow_k = 2048, knob 256..=16384;
    wide_narrow_max_n = 0, knob 0..=u32::MAX as u64;
    wide_narrow_max_n = 2048, chip "sm_120";
    wide_narrow_max_n = u32::MAX as usize, chip "sm_121";
    wide_narrow_min_k = 5120, knob 256..=16384;
    wide_narrow_min_k = 2048, chip "sm_120";
    wide_narrow_min_k = 4096, chip "sm_121";
}

tessera_kernel_registry::knob_table! {
    kernel "mxfp8_multi" as MultiTune;
    warps = 8, knob 1..=8;
    min_blocks = 2, knob 1..=8;
    load_hint, knob 0..=2, unset;
    unroll = 4, knob 1..=8;
    max_multi = MAX_MULTI, knob 2..=4;
}

fn load_hint_for(hint: Option<usize>, chip: &str) -> usize {
    hint.unwrap_or(if chip.starts_with("sm_121") { 1 } else { 0 })
}

/// Narrow (`count == 1`) or multi-output (`count == 2..=4`) MXFP8 GEMV.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.count == 1 { "cuda_gemv_mxfp8_narrow" } else { "cuda_gemv_mxfp8_multi" },
    sizes = [1, self.total_n(), self.k],
    work = self.total_n() * self.k,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, self.smem(), self.cfg[0] * 32),
    accepts = input == 0 && plain_bf16(form) == Some(self.x_bf16) || (1..=self.count as usize).contains(&input) && form.name() == self.form.name(),
    emits = x_accepts(self.y_bf16, form),
    emits_at = output >= self.count as usize || x_accepts(self.y_bf16, form),
    source = kernel_source(self),
    launches = kernel_launches,
    shape = kernel_shape(self),
    load = kernel_load,
    load_key = load_key(((self.count, self.ns, self.k, self.form.name()), (self.x_bf16, self.y_bf16, self.epi.0, self.epi.1, self.cfg))),
    pdl,
)]
struct Mxfp8Gemv {
    count: u8,
    ns: [usize; MAX_MULTI],
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    // (mode, mid_bf16_mask, ep_a, ep_b)
    epi: (u8, u8, f32, f32),
    // [warps, min_blocks, load_hint, unroll]
    cfg: [usize; 4],
    form: &'static dyn Stored,
}

impl Mxfp8Gemv {
    fn total_n(self) -> usize {
        self.ns[..self.count as usize].iter().sum()
    }
    fn smem(self) -> usize {
        let extra = [4096, self.cfg[0] * 4][usize::from(self.count == 1)];
        extra + usize::from(self.form.name() != "mxfp8p") * self.cfg[0] * 268 * 4
    }
}

fn kernel_source(k: &Mxfp8Gemv) -> Source {
    const ENTRIES: [[&str; 4]; 2] = [
        names!(["tessera_mxfp8_"] "narrow" "multi2" "multi3" "multi4"),
        names!(["tessera_mxfp8p_"] "narrow" "multi2" "multi3" "multi4"),
    ];
    let planar = k.form.name() == "mxfp8p";
    let e = ENTRIES[usize::from(planar)][(k.count as usize).clamp(1, MAX_MULTI) - 1];
    let (w, b, u) = [
        ("MM_WARPS", "MM_BLK", "MM_UNROLL"),
        ("MN_WARPS", "MN_BLK", "MN_UNROLL"),
    ][usize::from(k.count == 1)];
    let [nw, nb, nl, nu] = k.cfg;
    let mut defs = io_defs(
        [(w, nw), (b, nb), ("MN_LOAD", nl), (u, nu)],
        k.x_bf16,
        k.y_bf16,
        false,
    );
    defs.extend(k.k.is_multiple_of(1024).then_some(("MN_K1024", 1)));
    if k.epi.0 != 0 {
        defs.push(("MN_EPI", usize::from(k.epi.0)));
        defs.extend((k.epi.1 != 0).then_some(("MN_MID_BF16", usize::from(k.epi.1))));
    }
    defs.extend(mx8_code(k.form));
    defs.extend(planar.then_some(("MN_PLANAR", 1)));
    cuda_source_with(e, defs)
}

fn kernel_shape(k: &Mxfp8Gemv) -> Shape {
    let gx = [k.ns[0], k.total_n() / k.cfg[0]][usize::from(k.count > 1)];
    Shape::grid((gx, 1), k.cfg[0] * 32)
}

fn kernel_launches(k: &Mxfp8Gemv, step: &Step) -> Vec<Launch> {
    let c = k.count as usize;
    let mut args = Vec::with_capacity(2 + 3 * c);
    args.push(step.read(0));
    args.extend((0..c).map(|i| step.read(1 + i)));
    args.extend((0..c).map(|i| if c == 1 { step.out() } else { step.out_at(i) }));
    args.extend(k.ns[..c].iter().map(|&n| Arg::count(n)));
    args.push(Arg::count(k.k));
    if k.epi.0 != 0 {
        args.extend([Arg::value(&k.epi.2), Arg::value(&k.epi.3)]);
    }
    vec![Launch {
        args,
        shape: kernel_shape(k),
    }]
}

fn kernel_load(k: &Mxfp8Gemv, _: usize) -> Option<Load> {
    let (c, total_n, w, planar) = (
        k.count as usize,
        k.total_n(),
        k.cfg[0],
        k.form.name() == "mxfp8p",
    );
    let (x_w, y_w) = ([4, 2][usize::from(k.x_bf16)], [4, 2][usize::from(k.y_bf16)]);
    let (xl, sh) = [(8.0 / w as f64, w as f64), (8.0, 1.0)][usize::from(c == 1)];
    // Issued load count, L2 bytes amortize broadcast x.
    let (loads, width, int) = if c == 1 && planar {
        (2.0, 20.0, 16.0)
    } else {
        (2.0625 + xl, (33.0 + x_w as f64 / sh) / (2.0625 + xl), 48.0)
    };
    let held = [56.0, 80.0, 72.0, 80.0][usize::from(c > 1) * 2 + usize::from(!k.x_bf16)];
    let (groups, trips, shared, reads) = if c == 1 {
        let t = (k.k as f64 / (w * 1024) as f64).max(0.25);
        let r = vec![k.form.bytes(total_n * k.k) as f64, (k.k * x_w) as f64];
        (total_n, t, [2.0, 0.0][usize::from(planar)], r)
    } else {
        let mut r = vec![(k.k * x_w) as f64];
        r.extend(k.ns[..c].iter().map(|&n| k.form.bytes(n * k.k) as f64));
        let extra = usize::from(k.k & 512 != 0) + usize::from(k.k & 256 != 0);
        let t = (k.k as f64 / 1024.0).max(0.25);
        (total_n / w, t, 3.0 + 0.5 * extra as f64 / t, r)
    };
    Some(Load {
        threads: groups * w * 32,
        group: w * 32,
        trips,
        trip: Ops {
            float: 40.0,
            int,
            loads,
            width,
            fresh: 1.0,
            shared,
            held,
            e4m3: 32.0,
            ..Ops::default()
        },
        reads,
        written: (total_n * y_w) as f64,
        flight: 512.0,
        group_bytes: k.smem() as f64,
    })
}

pub(crate) fn narrow_mid_bf16(tree: &Tree, at: T, mat: T, mode: u32) -> Option<u8> {
    if mode == 0 {
        return Some(0);
    }
    let scale = matches!(tree.node(at).term, Term::Stage(Stage::Scale(_)));
    let act = [at, tree.node(at).args[0]][usize::from(scale)];
    let mut m = if scale {
        u8::from(plain_bf16(tree.node(act).form)?) << 2
    } else {
        0
    };
    let pre = tree.node(act).args[0];
    if pre != mat {
        m |= u8::from(plain_bf16(tree.node(pre).form)?) << 1;
    }
    Some(m | u8::from(plain_bf16(tree.node(mat).form)?))
}

fn narrow_cfg(tune: &NarrowTune<'_>, k: usize, chip: &str) -> [usize; 4] {
    [
        tune.warps().min(k.div_ceil(1024)).max(1),
        tune.min_blocks(),
        load_hint_for(tune.load_hint(), chip),
        tune.unroll(),
    ]
}

fn propose_narrow(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_bf16 = plain_bf16(writable(tree.node(at).form))?;
    let (mat, mode, ep_a, ep_b) = gemv_epilogue(tree, at)?;
    let s = match_matmul_with(tree, mat, |f| mx8_weight(f) || f.name() == "mxfp8p", 256)?;
    let tgt = Target {
        rows: 1,
        chip: &tree.chip,
    };
    let (tune, has) = (NarrowTune::at(&tree.knobs, tgt), |nm| {
        tree.knobs.at("mxfp8_narrow", nm, &tgt).is_some()
    });
    let wide_n = [tune.wide_narrow_max_n(), 0]
        [usize::from(has("max_narrow_n") && !has("wide_narrow_max_n"))];
    let wide_k = [
        tune.wide_narrow_min_k(),
        tune.wide_narrow_min_k().max(tune.min_narrow_k()),
    ][usize::from(has("min_narrow_k") && !has("wide_narrow_min_k"))];
    let fits = (s.n <= tune.max_narrow_n().min(i32::MAX as usize) && s.k >= tune.min_narrow_k())
        || (s.n <= wide_n.min(i32::MAX as usize) && s.k >= wide_k);
    if (s.form.name() == "mxfp8p" && crate::mxfp8_decode::has_blocking_knobs(tree, 1))
        || s.m != 1
        || s.n == 0
        || !fits
    {
        return None;
    }
    check_bounds(1, s.n, s.k)?;
    let mid = narrow_mid_bf16(tree, at, mat, mode)?;
    let k = Mxfp8Gemv {
        count: 1,
        ns: [s.n, 0, 0, 0],
        k: s.k,
        x_bf16: s.x_bf16,
        y_bf16,
        epi: (mode as u8, mid, ep_a, ep_b),
        cfg: narrow_cfg(&tune, s.k, &tree.chip),
        form: s.form,
    };
    Some(vec![Draft::new(k, [s.x_t, s.w_t], s.n)])
}

fn is_epi(term: &Term) -> bool {
    matches!(term, Term::Stage(Stage::Add | Stage::Mul | Stage::Act(_)))
}

pub(crate) fn feeds_epilogue(tree: &Tree, t: T) -> bool {
    let us = tree.users(t);
    !tree.root(t)
        && us
            .first()
            .is_some_and(|&u| us.iter().all(|&v| v == u) && is_epi(&tree.node(u).term))
}

pub(crate) fn find_multi_group(
    tree: &Tree,
    at: T,
    head: &MatmulSite,
    w: usize,
    max_multi: usize,
) -> Option<Vec<(T, T, usize)>> {
    let cmp = tree.compute_at(at);
    let is_sib = |t: T| {
        let n = tree.node(t);
        if n.term != Term::Op(Op::Matmul) || n.args.first() != Some(&head.x_t) {
            return None;
        }
        let s = match_matmul_with(tree, t, |f| mx8_weight(f) || f.name() == "mxfp8p", 256)?;
        (s.m == head.m
            && s.n > 0
            && s.n.is_multiple_of(w)
            && s.form.name() == head.form.name()
            && (s.k, s.x_bf16, s.y_bf16) == (head.k, head.x_bf16, head.y_bf16)
            && tree.compute_at(t) == cmp)
            .then_some((t, s.w_t, s.n))
    };
    let mut raw = Vec::new();
    let mut prev = None;
    let mut has_before = false;
    for &t in tree.users(head.x_t) {
        if Some(t) == prev {
            continue;
        }
        prev = Some(t);
        if t == at {
            if !has_before {
                return None;
            }
            raw.push((at, head.w_t, head.n));
        } else if let Some(s) = is_sib(t) {
            if t.0 < at.0 {
                has_before = true;
            }
            raw.push(s);
        }
    }
    if !has_before {
        return None;
    }
    let sibs: Vec<_> = raw
        .into_iter()
        .filter_map(|(t, wt, n)| {
            if feeds_epilogue(tree, t) {
                return None;
            }
            let first = tree.users(t).first().map_or(u32::MAX, |u| u.0);
            Some((t, wt, n, first, tree.outputs.iter().any(|(o, _)| *o == t)))
        })
        .collect();
    let max_av = max_multi.clamp(2, MAX_MULTI) - 1;
    let can_link = |a: usize| a + 1 < sibs.len() && !sibs[a].4 && sibs[a].3 >= sibs[a + 1].0.0;
    let group_ok = |m: usize| {
        m >= MIN_MULTI_N && m / w <= i32::MAX as usize && check_bounds(head.m, m, head.k).is_some()
    };
    let mut av: Vec<usize> = Vec::with_capacity(max_av);
    for (hi, &(t, wt, n, _, is_o)) in sibs.iter().enumerate() {
        av.retain(|&j| sibs[j].3 >= t.0);
        let nx = can_link(hi) && av.iter().all(|&j| sibs[j].3 >= sibs[hi + 1].0.0);
        let split_32 = av.len() == 2
            && max_av > 2
            && can_link(hi + 1)
            && !can_link(hi + 2)
            && sibs[hi + 1]
                .2
                .checked_add(sibs[hi + 2].2)
                .is_some_and(group_ok);
        if av.len() == max_av || (!av.is_empty() && !nx) || split_32 {
            let tot = av
                .iter()
                .rev()
                .try_fold(n, |a, &j| a.checked_add(sibs[j].2));
            let ok = tot.is_some_and(group_ok);
            if t == at {
                let mut g = vec![(t, wt, n)];
                g.extend(av.iter().rev().map(|&j| (sibs[j].0, sibs[j].1, sibs[j].2)));
                return ok.then_some(g);
            }
            if ok {
                av.clear();
                continue;
            }
            if av.len() == max_av {
                av.remove(0);
            }
        }
        if t == at {
            return None;
        }
        if !is_o {
            av.push(hi);
        }
    }
    None
}

pub(crate) fn finish_multi<K: Kernel + 'static>(
    head: &MatmulSite,
    group: &[(T, T, usize)],
    make: impl FnOnce(u8, [usize; MAX_MULTI]) -> Option<K>,
) -> Option<Vec<Draft>> {
    let (mut ns, mut reads) = ([0usize; MAX_MULTI], vec![Read::Node(head.x_t)]);
    for (i, &(_, wt, n)) in group.iter().enumerate() {
        ns[i] = n;
        reads.push(Read::Node(wt));
    }
    let k = make(group.len() as u8, ns)?;
    let mut d = Draft::new(k, reads, head.m * ns[0]);
    for &(t, _, n) in &group[1..] {
        d = d.also(t, head.m * n);
    }
    Some(vec![d])
}

fn propose_multi(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let tgt = Target {
        rows: 1,
        chip: &tree.chip,
    };
    let (tune, head) = (
        MultiTune::at(&tree.knobs, tgt),
        match_matmul_with(tree, at, |f| mx8_weight(f) || f.name() == "mxfp8p", 256)?,
    );
    let w = tune.warps();
    if head.m != 1 || head.n == 0 || !head.n.is_multiple_of(w) || feeds_epilogue(tree, at) {
        return None;
    }
    let group = find_multi_group(tree, at, &head, w, tune.max_multi())?;
    let cfg = [
        w,
        tune.min_blocks(),
        load_hint_for(tune.load_hint(), &tree.chip),
        tune.unroll(),
    ];
    finish_multi(&head, &group, |count, ns| {
        Some(Mxfp8Gemv {
            count,
            ns,
            k: head.k,
            x_bf16: head.x_bf16,
            y_bf16: head.y_bf16,
            epi: (0, 0, 1.0, 1.0),
            cfg,
            form: head.form,
        })
    })
}

cuda_rule!("cuda_gemv_mxfp8_narrow", propose_narrow);
cuda_rule!("cuda_gemv_mxfp8_multi", propose_multi);

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_hc_down_inject_mxfp8",
    sizes = [1, self.n_dn + self.n_inj, self.k],
    work = (self.n_dn + self.n_inj) * self.k,
    guess = GUESS * 0.08,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, self.smem(), self.cfg[0] * 32),
    accepts = match input { 0 => plain_bf16(form) == Some(self.x_bf16), 1 => form.name() == self.form.name(), 2 => form.name() == BF16_FORM.name(), _ => false },
    emits = hc_di_emits_at(self, 0, form),
    emits_at = hc_di_emits_at,
    source = hc_di_source(self),
    launches = hc_di_launches,
    shape = Shape::grid((self.n_dn + self.n_inj, 1), self.cfg[0] * 32),
    load = hc_di_load,
    load_key = load_key(((self.n_dn, self.n_inj, self.k, self.form.name()), (self.x_bf16, self.dn_bf16, self.inj_bf16, self.down_main, self.cfg))),
    pdl,
)]
struct HcDownInjectMx8 {
    n_dn: usize,
    n_inj: usize,
    k: usize,
    s1_dn: f32,
    s1_inj: f32,
    s2_inj: f32,
    x_bf16: bool,
    dn_bf16: bool,
    inj_bf16: bool,
    down_main: bool,
    cfg: [usize; 4],
    form: &'static dyn Stored,
}

impl HcDownInjectMx8 {
    fn smem(self) -> usize {
        self.cfg[0] * 268 * 4 + self.cfg[0] * 4
    }
}

fn hc_di_emits_at(k: &HcDownInjectMx8, output: usize, form: &dyn Stored) -> bool {
    output < 2
        && plain_bf16(form)
            == Some(if (output == 0) == k.down_main {
                k.dn_bf16
            } else {
                k.inj_bf16
            })
}

fn hc_di_source(k: &HcDownInjectMx8) -> Source {
    let [nw, nb, nl, nu] = k.cfg;
    let mut defs = io_defs(
        [
            ("MN_WARPS", nw),
            ("MN_BLK", nb),
            ("MN_LOAD", nl),
            ("MN_UNROLL", nu),
        ],
        k.x_bf16,
        false,
        false,
    );
    defs.extend(k.k.is_multiple_of(1024).then_some(("MN_K1024", 1)));
    defs.extend(k.dn_bf16.then_some(("DN_BF16", 1)));
    defs.extend(k.inj_bf16.then_some(("INJ_BF16", 1)));
    defs.extend(mx8_code(k.form));
    cuda_source_with("tessera_mxfp8_hc_down_inject", defs)
}

fn hc_di_launches(k: &HcDownInjectMx8, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out_at(usize::from(!k.down_main)),
        step.out_at(usize::from(k.down_main)),
        Arg::count(k.n_dn),
        Arg::count(k.n_inj),
        Arg::count(k.k),
        Arg::value(&k.s1_dn),
        Arg::value(&k.s1_inj),
        Arg::value(&k.s2_inj),
    ];
    vec![Launch {
        args,
        shape: Shape::grid((k.n_dn + k.n_inj, 1), k.cfg[0] * 32),
    }]
}

fn hc_di_load(k: &HcDownInjectMx8, _: usize) -> Option<Load> {
    let w = k.cfg[0];
    let x_w = if k.x_bf16 { 2 } else { 4 };
    let dn_w = if k.dn_bf16 { 2 } else { 4 };
    let inj_w = if k.inj_bf16 { 2 } else { 4 };
    let trips = (k.k as f64 / (w * 1024) as f64).max(0.25);
    Some(Load {
        threads: (k.n_dn + k.n_inj) * w * 32,
        group: w * 32,
        trips,
        trip: Ops {
            float: 40.0,
            int: 48.0,
            loads: 3.0,
            width: 16.0,
            fresh: 1.0,
            shared: 10.0,
            held: 10.0,
            e4m3: 32.0,
            ..Ops::default()
        },
        reads: vec![
            (k.k * x_w) as f64,
            k.form.bytes(k.n_dn * k.k) as f64,
            (2 * k.n_inj * k.k) as f64,
        ],
        written: (k.n_dn * dn_w + k.n_inj * inj_w) as f64,
        flight: 512.0,
        group_bytes: k.smem() as f64,
    })
}

tessera_composites::want! {
    /// MXFP8 down rows and BF16 inject gates.
    const DOWN_INJECT = "cuda_hc_down_inject_mxfp8" reads "hc_down_inject" {
        inputs: ["x", "down", "inject"],
        outputs: ["down", "inject"],
        values: ["down_scale", "inject_scale", "inject_gain"],
        bodies: [0x475b_f638_685d_629b],
    }
}

/// Matched `hc_down_inject` site shared across narrow weight formats.
pub(crate) struct HcDiSite {
    pub x: T,
    pub w_dn: T,
    pub w_inj: T,
    pub m: usize,
    pub n_dn: usize,
    pub n_inj: usize,
    pub k: usize,
    pub s1_dn: f32,
    pub s1_inj: f32,
    pub s2_inj: f32,
    pub x_bf16: bool,
    pub dn_bf16: bool,
    pub inj_bf16: bool,
    pub down_main: bool,
    pub main: usize,
    pub other: (T, usize),
    pub form: &'static dyn Stored,
}

impl HcDiSite {
    /// Wraps `kernel` in a dual-output draft for this site.
    pub(crate) fn draft(self, kernel: impl Kernel + 'static) -> Draft {
        Draft::new(kernel, [self.x, self.w_dn, self.w_inj], self.main)
            .also(self.other.0, self.other.1)
    }
}

/// Matches `hc_down_inject` when `w_ok` accepts the down weight.
pub(crate) fn match_hc_di(
    tree: &Tree,
    at: T,
    want: &tessera_composites::Want,
    w_ok: impl FnOnce(&dyn Stored) -> bool,
) -> Option<HcDiSite> {
    let tessera_composites::Named {
        inputs: [x, w_dn, w_inj],
        outputs: [down, inject],
        values: [s1_dn, s1_inj, s2_inj],
        counts: [],
        taps: [],
        compute: _,
        body: _,
    } = tessera_composites::Named::find(tree, at, want)?;
    let (w_dn_node, w_inj_node) = (tree.node(w_dn), tree.node(w_inj));
    if !tree.leaf(w_dn)
        || !tree.leaf(w_inj)
        || !w_ok(w_dn_node.form)
        || w_inj_node.form.name() != BF16_FORM.name()
    {
        return None;
    }
    let (&[n_dn, k], &[n_inj, k_inj]) = (w_dn_node.shape.as_slice(), w_inj_node.shape.as_slice())
    else {
        return None;
    };
    if n_dn == 0 || n_inj == 0 || k == 0 || k != k_inj || tree.node(x).shape.last() != Some(&k) {
        return None;
    }
    let x_el = tree.elements(x);
    let m = x_el.checked_div(k)?;
    if m == 0
        || x_el != m.checked_mul(k)?
        || tree.elements(down) != m.checked_mul(n_dn)?
        || tree.elements(inject) != m.checked_mul(n_inj)?
    {
        return None;
    }
    n_dn.checked_add(n_inj)?;
    n_inj.checked_mul(k)?.checked_mul(2)?;
    let x_bf16 = plain_bf16(tree.node(x).form)?;
    let dn_bf16 = plain_bf16(writable(tree.node(down).form))?;
    let inj_bf16 = plain_bf16(writable(tree.node(inject).form))?;
    let down_main = down == at;
    let (main, other) = if down_main {
        (m * n_dn, (inject, m * n_inj))
    } else {
        (m * n_inj, (down, m * n_dn))
    };
    if tree.outputs.iter().any(|&(o, _)| o == other.0) {
        return None;
    }
    if other.0.0 < at.0
        && ((other.0.0 + 1)..at.0)
            .map(T)
            .any(|u| tree.node(u).args.contains(&other.0))
    {
        return None;
    }
    Some(HcDiSite {
        x,
        w_dn,
        w_inj,
        m,
        n_dn,
        n_inj,
        k,
        s1_dn,
        s1_inj,
        s2_inj,
        x_bf16,
        dn_bf16,
        inj_bf16,
        down_main,
        main,
        other,
        form: w_dn_node.form,
    })
}

fn propose_hc_down_inject(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let s = match_hc_di(tree, at, &DOWN_INJECT, mx8_weight)?;
    if s.m != 1 || s.k < 256 || !s.k.is_multiple_of(256) || s.n_dn + s.n_inj > i32::MAX as usize {
        return None;
    }
    check_bounds(1, s.n_dn, s.k)?;
    let tgt = Target {
        rows: 1,
        chip: &tree.chip,
    };
    let tune = NarrowTune::at(&tree.knobs, tgt);
    if s.n_dn > tune.max_narrow_n().min(i32::MAX as usize) || s.k < tune.min_narrow_k() {
        return None;
    }
    let kernel = HcDownInjectMx8 {
        n_dn: s.n_dn,
        n_inj: s.n_inj,
        k: s.k,
        s1_dn: s.s1_dn,
        s1_inj: s.s1_inj,
        s2_inj: s.s2_inj,
        x_bf16: s.x_bf16,
        dn_bf16: s.dn_bf16,
        inj_bf16: s.inj_bf16,
        down_main: s.down_main,
        cfg: narrow_cfg(&tune, s.k, &tree.chip),
        form: s.form,
    };
    Some(vec![s.draft(kernel)])
}

cuda_rule!("cuda_hc_down_inject_mxfp8", propose_hc_down_inject);
