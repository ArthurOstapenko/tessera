//! Fused Metal HyperConn residual injection with grouped RMSNorm and gating.

use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_kernels::hc_post::{gain_shape_ok, match_post_norm, peel_reshape};
use tessera_lower::form::bf16_flag;
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Backend, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree,
    define_prefix, load_key, plan_target, prefixed,
};

const THREADS: usize = 256;
const DEFAULT_WARPS: usize = 8;
const WIDE_WARPS: usize = 16;
const DEFAULT_WIDE_MAX_ROWS: usize = 32;
const DEFAULT_INJECT_MIN_ROWS: usize = 33;
const LACKS: &[Backend] = Backend::Metal.others();

tessera_lower::knob_table! {
    kernel "metal_hc_post_norm" as NormTune;
    warps = 0, knob 0..=32;
    wide_max_rows = DEFAULT_WIDE_MAX_ROWS, knob 0..=1024;
    inject_min_rows = DEFAULT_INJECT_MIN_ROWS, knob 1..=4096;
}

crate::metal_module! {
    kernel = "hc_post_metal",
    file = "hc_post_metal.metal",
    rule = "metal_hc_post_gated",
    check = propose_gated,
    define = threads: MHCP_THREADS = 256,
}

fn is_f32(f: &dyn Stored) -> bool {
    f.name() == F32_FORM.name()
}

fn norm_threads(ntune: NormTune, rows: usize, hidden: usize) -> usize {
    let warps = if ntune.warps() > 0 {
        ntune.warps()
    } else {
        let items = if hidden.is_multiple_of(8) {
            hidden / 8
        } else if hidden.is_multiple_of(4) {
            hidden / 4
        } else {
            hidden
        };
        let cap = if hidden > 2048 && rows <= ntune.wide_max_rows() {
            WIDE_WARPS
        } else {
            DEFAULT_WARPS
        };
        items.div_ceil(32).clamp(1, cap)
    };
    warps * 32
}

fn expand_src(tree: &Tree, id: T, axis_want: u32, target: &[usize]) -> Option<T> {
    let n = tree.node(id);
    let Term::Op(Op::View(View::Expand { axis, .. })) = n.term else {
        return None;
    };
    if tree.root(id) || axis != axis_want || n.shape != target {
        return None;
    }
    let inner = n.args[0];
    let s = &tree.node(inner).shape;
    let ok = s.len() == target.len()
        && s[axis_want as usize] == 1
        && s.iter()
            .zip(target)
            .enumerate()
            .all(|(i, (&a, &b))| i == axis_want as usize || a == b);
    ok.then(|| peel_reshape(tree, inner))
}

struct PostSite {
    rows: usize,
    hc: usize,
    hidden: usize,
    total: usize,
    hyper: T,
    y: T,
    inj: T,
    gated: Option<(T, T)>,
}

fn peel_sigmoid_expand(tree: &Tree, id: T, expect_shape: &[usize], rows: usize) -> Option<T> {
    let last = expect_shape.len().checked_sub(1)? as u32;
    let en = (!tree.root(id)).then(|| tree.node(id))?;
    let Term::Op(Op::View(View::Expand { axis, .. })) = en.term else {
        return None;
    };
    if axis != last || en.shape != expect_shape {
        return None;
    }
    let sig_id = *en.args.first()?;
    let sn = (!tree.root(sig_id)).then(|| tree.node(sig_id))?;
    let ok = sn.term == Term::Stage(Stage::Act(Act::Sigmoid))
        && sn.shape.len() == expect_shape.len()
        && sn.shape[last as usize] == 1
        && sn.shape[..last as usize] == expect_shape[..last as usize]
        && tree.elements(sig_id) == rows;
    if !ok {
        return None;
    }
    let gate = peel_reshape(tree, *sn.args.first()?);
    (tree.elements(gate) == rows && is_f32(tree.node(gate).form)).then_some(gate)
}

fn match_gated_add(tree: &Tree, y: T, rows: usize, hidden: usize) -> Option<(T, T, T)> {
    let yn = (!tree.root(y)).then(|| tree.node(y))?;
    let [a, b] = yn.args[..] else { return None };
    if yn.term != Term::Stage(Stage::Add) || yn.shape.is_empty() {
        return None;
    }
    let y_elems = rows * hidden;
    [(a, b), (b, a)].into_iter().find_map(|(main_y, mul_id)| {
        let mn = (!tree.root(mul_id)).then(|| tree.node(mul_id))?;
        let [ma, mb] = mn.args[..] else { return None };
        if mn.term != Term::Stage(Stage::Mul)
            || mn.shape != yn.shape
            || tree.elements(main_y) != y_elems
            || !is_f32(tree.node(main_y).form)
        {
            return None;
        }
        [(ma, mb), (mb, ma)].into_iter().find_map(|(y2, exp_id)| {
            if tree.elements(y2) != y_elems || !is_f32(tree.node(y2).form) {
                return None;
            }
            let gate = peel_sigmoid_expand(tree, exp_id, &yn.shape, rows)?;
            Some((main_y, y2, gate))
        })
    })
}

fn find_post(tree: &Tree, at: T) -> Option<PostSite> {
    let add = tree.node(at);
    let [a, b] = add.args[..] else { return None };
    if add.term != Term::Stage(Stage::Add) || !is_f32(add.form) {
        return None;
    }
    for (hyper, mul_id) in [(a, b), (b, a)] {
        if tree.root(mul_id) {
            continue;
        }
        let (hn, mn) = (tree.node(hyper), tree.node(mul_id));
        if !is_f32(hn.form)
            || mn.term != Term::Stage(Stage::Mul)
            || mn.shape != hn.shape
            || add.shape != hn.shape
            || hn.shape.len() < 2
        {
            continue;
        }
        let rank = hn.shape.len();
        let (hc, hidden, total) = (hn.shape[rank - 2], hn.shape[rank - 1], tree.elements(hyper));
        let stride = hc.checked_mul(hidden)?;
        if hc < 2
            || u32::try_from(hc).is_err()
            || hidden == 0
            || total == 0
            || total != tree.elements(at)
            || !total.is_multiple_of(stride)
        {
            continue;
        }
        let rows = total / stride;
        if u32::try_from(rows).is_err() || u32::try_from(hidden).is_err() {
            continue;
        }
        let [ma, mb] = mn.args[..] else { continue };
        for (ye, ie) in [(ma, mb), (mb, ma)] {
            let (Some(y_raw), Some(inj)) = (
                expand_src(tree, ye, (rank - 2) as u32, &hn.shape),
                expand_src(tree, ie, (rank - 1) as u32, &hn.shape),
            ) else {
                continue;
            };
            if !is_f32(tree.node(y_raw).form)
                || !is_f32(tree.node(inj).form)
                || tree.elements(y_raw) != rows.checked_mul(hidden)?
                || tree.elements(inj) != rows.checked_mul(hc)?
            {
                continue;
            }
            let (y, gated) = match match_gated_add(tree, y_raw, rows, hidden) {
                Some((ym, y2, gate)) => (ym, Some((y2, gate))),
                None => (y_raw, None),
            };
            return Some(PostSite {
                hyper,
                y,
                inj,
                gated,
                rows,
                hc,
                hidden,
                total,
            });
        }
    }
    None
}

/// Fused Metal HyperConn gated residual injection.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_hc_post_gated",
    sizes = [self.rows, self.hc, self.hidden],
    work = self.rows * self.hc * self.hidden,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    accepts = is_f32(form),
    emits = is_f32(form),
    needs = Needs::metal(THREADS, 0),
    source = PORT.source(self.tune, "mhcp_post_gated"),
    launches = gated_launches,
    load = gated_load,
    load_key = load_key((self.rows, self.hc, self.hidden, self.tune)),
)]
struct MetalHcPostGated {
    rows: usize,
    hc: usize,
    hidden: usize,
    tune: base::Tune,
}

fn gated_items(rows: usize, hidden: usize) -> usize {
    rows * if hidden.is_multiple_of(8) {
        hidden / 8
    } else {
        hidden
    }
}

fn gated_launches(k: &MetalHcPostGated, step: &Step) -> Vec<Launch> {
    let mut args: Vec<Arg> = (0..5).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.hc),
        Arg::count(k.hidden),
    ]);
    let shape = Shape::grid(
        (gated_items(k.rows, k.hidden).div_ceil(THREADS), 1),
        THREADS,
    );
    vec![Launch { args, shape }]
}

fn gated_load(k: &MetalHcPostGated, _: usize) -> Option<Load> {
    let (h, y) = (k.rows * k.hc * k.hidden, k.rows * k.hidden);
    let reads = [4 * h, 4 * y, 4 * k.rows * k.hc, 4 * y, 4 * k.rows]
        .into_iter()
        .map(|b| b as f64)
        .collect();
    Some(Load {
        threads: gated_items(k.rows, k.hidden).div_ceil(THREADS) * THREADS,
        group: THREADS,
        trips: k.hc as f64,
        reads,
        written: (4 * h) as f64,
        flight: THREADS as f64,
        ..Load::default()
    })
}

/// Fused Metal HyperConn residual injection and grouped RMSNorm.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.n_inj > 0 { "metal_hc_post_norm_inject" } else { "metal_hc_post_norm" },
    sizes = [self.rows, self.hc, self.hidden, self.n_inj],
    work = self.rows * self.hc * self.hidden * (1 + self.n_inj),
    guess = if self.n_inj > 0 { GUESS * 0.15 } else { GUESS * 0.2 },
    order = Order::PerConfig,
    accepts = pn_accepts,
    emits = is_f32(form),
    emits_at = is_f32(form),
    needs = Needs::metal(self.threads, self.smem_bytes()),
    source = pn_source(self),
    launches = pn_launches,
    load = pn_load,
    load_key = load_key((
        self.rows, self.hc, self.hidden, self.n_inj, self.gated, self.gain_bf16,
        self.w_bf16, self.s1.to_bits(), self.s2.to_bits(), self.threads, self.tune,
    )),
)]
struct MetalHcPostNorm {
    rows: usize,
    hc: usize,
    hidden: usize,
    n_inj: usize,
    eps: f32,
    s1: f32,
    s2: f32,
    gated: bool,
    gain_bf16: bool,
    w_bf16: bool,
    threads: usize,
    tune: base::Tune,
}

impl MetalHcPostNorm {
    fn smem_bytes(&self) -> usize {
        (self.threads / 32) * if self.n_inj > 0 { 24 } else { 4 }
    }

    fn is_fast(&self) -> bool {
        self.hidden.is_multiple_of(8) && self.hidden <= self.threads * 8
    }

    fn entry(&self) -> &'static str {
        let idx = if self.is_fast() {
            0
        } else if self.hidden.is_multiple_of(4) {
            2
        } else {
            4
        } + usize::from(self.gated);
        const P: [&str; 6] = [
            "mhcp_post_norm_plain",
            "mhcp_post_norm_gated",
            "mhcp_post_norm_vec4_plain",
            "mhcp_post_norm_vec4_gated",
            "mhcp_post_norm_scalar_plain",
            "mhcp_post_norm_scalar_gated",
        ];
        const I: [&str; 6] = [
            "mhcp_inj_plain",
            "mhcp_inj_gated",
            "mhcp_inj_v4_plain",
            "mhcp_inj_v4_gated",
            "mhcp_inj_sc_plain",
            "mhcp_inj_sc_gated",
        ];
        if self.n_inj > 0 { I[idx] } else { P[idx] }
    }
}

fn pn_source(k: &MetalHcPostNorm) -> Source {
    let entry = k.entry();
    let Source::Fixed { text, .. } = PORT.source(k.tune, entry) else {
        unreachable!("metal module source is fixed");
    };
    if k.threads == THREADS {
        return Source::Fixed { text, entry };
    }
    let th = format!("{}u", k.threads);
    let prefix = define_prefix([("MHCP_NORM_THREADS", th.as_str())]).expect("valid define");
    Source::only(
        Backend::Metal,
        prefixed(&prefix, text[Backend::Metal]),
        entry,
    )
}

fn pn_accepts(k: &MetalHcPostNorm, i: usize, f: &dyn Stored) -> bool {
    let has_w = k.n_inj > 0;
    let total = 4 + usize::from(has_w) + if k.gated { 2 } else { 0 };
    match i {
        3 => bf16_flag(f) == Some(k.gain_bf16),
        4 if has_w => bf16_flag(f) == Some(k.w_bf16),
        _ => i < total && is_f32(f),
    }
}

fn pn_launches(k: &MetalHcPostNorm, step: &Step) -> Vec<Launch> {
    let has_w = k.n_inj > 0;
    let n_in = 4 + usize::from(has_w) + if k.gated { 2 } else { 0 };
    let mut args: Vec<Arg> = (0..n_in).map(|i| step.read(i)).collect();
    args.extend((0..2 + usize::from(has_w)).map(|i| step.out_at(i)));
    args.extend([Arg::count(k.rows), Arg::count(k.hc), Arg::count(k.hidden)]);
    let flags = u32::from(k.gain_bf16) | (u32::from(k.w_bf16) << 1);
    if has_w {
        args.extend([
            Arg::count(k.n_inj),
            Arg::value(&k.eps),
            Arg::value(&k.s1),
            Arg::value(&k.s2),
            Arg::value(&flags),
        ]);
    } else {
        args.extend([Arg::value(&k.eps), Arg::value(&flags)]);
    }
    let across = if has_w { k.rows } else { k.rows * k.hc };
    vec![Launch {
        args,
        shape: Shape::grid((across, 1), k.threads),
    }]
}

fn pn_load(k: &MetalHcPostNorm, _: usize) -> Option<Load> {
    let (h, y) = (k.rows * k.hc * k.hidden, k.rows * k.hidden);
    let mut reads = vec![
        (4 * h) as f64,
        (4 * y) as f64,
        (4 * k.rows * k.hc) as f64,
        (if k.gain_bf16 { 2 } else { 4 } * k.hc * k.hidden) as f64,
    ];
    if k.n_inj > 0 {
        reads.push((if k.w_bf16 { 2 } else { 4 } * k.n_inj * k.hc * k.hidden) as f64);
    }
    if k.gated {
        reads.extend([(4 * y) as f64, (4 * k.rows) as f64]);
    }
    let step_t = if k.is_fast() {
        1
    } else if k.hidden.is_multiple_of(4) {
        k.hidden.div_ceil(k.threads * 4)
    } else {
        k.hidden.div_ceil(k.threads)
    };
    let (groups, trips, written) = if k.n_inj > 0 {
        (k.rows, k.hc * step_t, 8 * h + 4 * k.rows * k.n_inj)
    } else {
        (k.rows * k.hc, step_t, 8 * h)
    };
    Some(Load {
        threads: groups * k.threads,
        group: k.threads,
        trips: trips as f64,
        reads,
        written: written as f64,
        flight: k.threads as f64,
        group_bytes: k.smem_bytes() as f64,
        ..Load::default()
    })
}

fn propose_gated(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let site = find_post(tree, at)?;
    let (y2, gate) = site.gated?;
    let items = site.rows.checked_mul(if site.hidden.is_multiple_of(8) {
        site.hidden / 8
    } else {
        site.hidden
    })?;
    u32::try_from(items.div_ceil(THREADS)).ok()?;
    let k = MetalHcPostGated {
        rows: site.rows,
        hc: site.hc,
        hidden: site.hidden,
        tune: port.tune(&tree.knobs, &plan_target(tree, site.rows)),
    };
    Some(vec![Draft::new(
        k,
        [site.hyper, site.y, site.inj, y2, gate],
        site.total,
    )])
}

fn find_norm(tree: &Tree, at: T) -> Option<(PostSite, T, T, T, f32, bool)> {
    let (n, site) = match_post_norm(tree, at, false, |norm| {
        let site = find_post(tree, norm.post_id)?;
        let ok = tree.elements(at) == site.total
            && gain_shape_ok(&tree.node(norm.gain_id).shape, site.hc, site.hidden)
            && site
                .rows
                .checked_mul(site.hc)
                .and_then(|g| u32::try_from(g).ok())
                .is_some();
        ok.then_some(site)
    })?;
    Some((site, n.post_id, n.rms_id, n.gain_id, n.eps, n.gain_bf16))
}

fn build_norm_kernel(
    tree: &Tree,
    site: &PostSite,
    (gain_id, eps, gain_bf16): (T, f32, bool),
    inj: Option<(T, usize, f32, f32, bool)>,
) -> (MetalHcPostNorm, Vec<T>) {
    let target = plan_target(tree, site.rows);
    let ntune = NormTune::at(&tree.knobs, target);
    let mut reads = vec![site.hyper, site.y, site.inj, gain_id];
    let (n_inj, s1, s2, w_bf16) = match inj {
        Some((w_id, n, a, b, wb)) => {
            reads.push(w_id);
            (n, a, b, wb)
        }
        None => (0, 1.0, 1.0, false),
    };
    if let Some((y2, gate)) = site.gated {
        reads.extend([y2, gate]);
    }
    let k = MetalHcPostNorm {
        rows: site.rows,
        hc: site.hc,
        hidden: site.hidden,
        n_inj,
        eps,
        s1,
        s2,
        gated: site.gated.is_some(),
        gain_bf16,
        w_bf16,
        threads: norm_threads(ntune, site.rows, site.hidden),
        tune: PORT.tune(&tree.knobs, &target),
    };
    (k, reads)
}

fn propose_post_norm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, post_id, _, gain_id, eps, gain_bf16) = find_norm(tree, at)?;
    let (k, reads) = build_norm_kernel(tree, &site, (gain_id, eps, gain_bf16), None);
    Some(vec![
        Draft::new(k, reads, site.total).also(post_id, site.total),
    ])
}

fn peel_scale(tree: &Tree, id: T) -> Option<(T, f32)> {
    let Term::Stage(Stage::Scale(s)) = tree.node(id).term else {
        return Some((id, 1.0));
    };
    let inner = tree.node(id).args[0];
    (!tree.root(inner) && is_f32(tree.node(inner).form)).then_some((inner, s))
}

fn has_leak(tree: &Tree, lo: u32, hi: u32, skip: T, target: T) -> bool {
    (lo..hi)
        .map(T)
        .any(|u| u != skip && tree.node(u).args.contains(&target))
}

fn propose_post_inj(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (sig_id, s2) = is_f32(tree.node(at).form).then(|| peel_scale(tree, at))??;
    let sc1_id = (tree.node(sig_id).term == Term::Stage(Stage::Act(Act::Sigmoid)))
        .then(|| tree.node(sig_id).args[0])?;
    if tree.root(sc1_id) || !is_f32(tree.node(sc1_id).form) {
        return None;
    }
    let (mat_id, s1) = peel_scale(tree, sc1_id)?;
    let mat = tree.node(mat_id);
    let [hn_id, w_id] = mat.args[..] else {
        return None;
    };
    let w_bf16 = (s1.is_finite()
        && s2.is_finite()
        && mat.term == Term::Op(Op::Matmul)
        && tree.root(hn_id)
        && hn_id.0 < at.0
        && tree.leaf(w_id))
    .then(|| bf16_flag(tree.node(w_id).form))??;
    let [n_inj, k_dim] = tree.node(w_id).shape[..] else {
        return None;
    };
    let (site, post_id, rms_id, gain_id, eps, gain_bf16) = find_norm(tree, hn_id)?;
    let ntune = NormTune::at(&tree.knobs, plan_target(tree, site.rows));
    let ok = n_inj > 0
        && u32::try_from(n_inj).is_ok()
        && u32::try_from(k_dim).is_ok()
        && site.rows >= ntune.inject_min_rows()
        && tree.node(hn_id).shape.last() == Some(&k_dim)
        && tree.node(at).shape.last() == Some(&n_inj)
        && site.hc.checked_mul(site.hidden) == Some(k_dim)
        && n_inj.checked_mul(k_dim).is_some()
        && site.rows.checked_mul(n_inj) == Some(tree.elements(at))
        && !has_leak(tree, post_id.0 + 1, at.0, rms_id, post_id)
        && !has_leak(tree, hn_id.0 + 1, at.0, mat_id, hn_id);
    if !ok {
        return None;
    }
    let (k, reads) = build_norm_kernel(
        tree,
        &site,
        (gain_id, eps, gain_bf16),
        Some((w_id, n_inj, s1, s2, w_bf16)),
    );
    let d = Draft::new(k, reads, site.rows * n_inj)
        .also(hn_id, site.total)
        .also(post_id, site.total);
    Some(vec![d])
}

fn why(_: &Tree, _: T) -> Option<String> {
    None
}

tessera_lower::rule!(
    "metal_hc_post_norm",
    propose_post_norm,
    why = why,
    lacks = LACKS
);
tessera_lower::rule!(
    "metal_hc_post_norm_inject",
    propose_post_inj,
    why = why,
    lacks = LACKS
);
