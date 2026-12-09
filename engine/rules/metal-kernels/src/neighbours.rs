//! 3x3 and arbitrary-tap near MMA convolutions on Metal.

use tessera_graph::{Op, Order, Stage};
use tessera_lower::form::{BF16_FORM, F16_FORM, F32_FORM, Load as Stored, writable};
use tessera_lower::sites::Near;
use tessera_lower::{
    Arg, Backend, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Step, T, Term, Tree, load_key,
    plan_target,
};

tessera_lower::kernel_module! {
    file = "neighbours.metal",
    base = tessera_kernels::neighbours,
    rule = "neighbours_metal",
    needs = [tile],
    name = "neighbours_metal",
    code = tessera_lower::form::metal_code,
    entries = ["nb_mma_aligned", "nb_mma_general"],
}

const LACKS: &[Backend] = Backend::Metal.others();
const BK: usize = 32;
const STRIDE: usize = 36;
const THREADS: usize = 128;

const MODE_NONE: u32 = 0;
const MODE_ADD: u32 = 1;
const MODE_BIAS_F32: u32 = 2;
const MODE_BIAS_ADD_F32: u32 = 3;
const MODE_BIAS_BF16: u32 = 4;
const MODE_BIAS_ADD_BF16: u32 = 5;

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.w_form.name() == "f16" { "near_metal_f16" } else { "near_metal" },
    source = PORT.source(self.tune, self.entry),
    order = Order::PerConfig,
    sizes = [self.dims[0], self.dims[1], self.dims[2]],
    work = self.dims[0] * self.dims[1] * self.dims[2],
    guess = GUESS,
    emits = form.name() == F32_FORM.name(),
    accepts = near_accepts,
    needs = Needs { tile: true, ..Needs::metal(THREADS, near_smem(self)) },
    launches = near_launches,
    load = near_load,
    load_key = load_key((
        self.dims,
        self.pre_pixels,
        self.mode,
        self.bm,
        self.bn,
        self.w_form.name(),
        self.tune,
    )),
)]
struct MetalNear {
    /// `[m, n, k, pixels, in_pixels, cin, taps]`.
    dims: [usize; 7],
    pre_pixels: usize,
    mode: u32,
    bm: usize,
    bn: usize,
    w_form: &'static dyn Stored,
    entry: &'static str,
    tune: tessera_kernels::neighbours::Tune,
}

fn near_smem(k: &MetalNear) -> usize {
    if k.w_form.name() == F16_FORM.name() {
        k.bm * (k.bn + 4) * 4
    } else {
        (k.bm + k.bn) * STRIDE * 4
    }
}

fn has_other(mode: u32) -> bool {
    mode != MODE_NONE
}

fn has_bias2(mode: u32) -> bool {
    mode == MODE_BIAS_ADD_F32 || mode == MODE_BIAS_ADD_BF16
}

fn near_accepts(k: &MetalNear, input: usize, form: &dyn Stored) -> bool {
    let epi_base = 3 + usize::from(k.pre_pixels > 0);
    let bias_bf16 = k.mode >= MODE_BIAS_BF16;
    match input {
        0 => form.name() == F32_FORM.name(),
        1 => form.name() == k.w_form.name(),
        2 => !form.narrow(),
        3 if k.pre_pixels > 0 => form.name() == F32_FORM.name(),
        i if i == epi_base && has_other(k.mode) => {
            if k.mode == MODE_BIAS_BF16 {
                form.name() == BF16_FORM.name()
            } else {
                form.name() == F32_FORM.name()
            }
        }
        i if i == epi_base + 1 && has_bias2(k.mode) => {
            let want = if bias_bf16 {
                BF16_FORM.name()
            } else {
                F32_FORM.name()
            };
            form.name() == want
        }
        _ => false,
    }
}

fn near_load(k: &MetalNear, _: usize) -> Option<Load> {
    let [m, n, kk, pixels, in_pixels, cin, taps] = k.dims;
    let (gm, gn) = (m.div_ceil(k.bm), n.div_ceil(k.bn));
    let batch = m / pixels;
    let mut reads = vec![
        (4 * batch * (in_pixels - k.pre_pixels) * cin) as f64,
        (gm.div_ceil(8) * k.w_form.bytes(n * kk)) as f64,
        (4 * pixels * taps) as f64,
    ];
    if k.pre_pixels > 0 {
        reads.push((4 * batch * k.pre_pixels * cin) as f64);
    }
    if k.mode == MODE_ADD || has_bias2(k.mode) {
        reads.push((4 * m * n) as f64);
    }
    if k.mode >= MODE_BIAS_F32 {
        reads.push(((if k.mode >= MODE_BIAS_BF16 { 2 } else { 4 }) * n) as f64);
    }
    Some(Load {
        threads: gm * gn * THREADS,
        group: THREADS,
        trips: kk.div_ceil(BK) as f64,
        reads,
        written: (4 * m * n) as f64,
        flight: THREADS as f64,
        group_bytes: near_smem(k) as f64,
        ..Load::default()
    })
}

fn near_launches(k: &MetalNear, step: &Step) -> Vec<Launch> {
    let base = 3 + usize::from(k.pre_pixels > 0);
    let slot = |present, idx| step.read(if present { idx } else { 0 });
    let [m, n, kk, pixels, in_pixels, cin, taps] = k.dims;
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        slot(k.pre_pixels > 0, 3),
        slot(has_other(k.mode), base),
        slot(has_bias2(k.mode), base + 1),
        step.out(),
        Arg::count(m),
        Arg::count(n),
        Arg::count(kk),
        Arg::count(pixels),
        Arg::count(in_pixels),
        Arg::count(cin),
        Arg::count(taps),
        Arg::count(k.pre_pixels),
        Arg::value(&k.mode),
    ];
    let tiles = m.div_ceil(k.bm) * n.div_ceil(k.bn);
    vec![Launch {
        args,
        shape: Shape::grid((tiles, 1), THREADS),
    }]
}

struct NearSite {
    nodes: [T; 3],
    pre: Option<(T, usize)>,
    dims: [usize; 7],
    w_form: &'static dyn Stored,
}

fn match_matmul(tree: &Tree, mat: T) -> Option<NearSite> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x, w] = node.args[..] else {
        return None;
    };
    if !tree.leaf(w) || writable(node.form).name() != F32_FORM.name() {
        return None;
    }
    let w_node = tree.node(w);
    if !matches!(w_node.form.name(), "f16" | "f32" | "bf16") {
        return None;
    }
    let [n, k] = w_node.shape[..] else {
        return None;
    };
    let x_elems = tree.elements(x);
    if n < 16 || k == 0 || !x_elems.is_multiple_of(k) {
        return None;
    }
    let m = x_elems / k;
    let near: Near = tree.site(x)?;
    let dims = [m, n, k, near.pixels, near.in_pixels, near.cin, near.taps];
    if dims.iter().any(|&v| v == 0 || u32::try_from(v).is_err())
        || !near.cin.is_multiple_of(BK)
        || k != near.taps * near.cin
        || tree.elements(mat) != m.checked_mul(n)?
        || tree.node(near.src).form.name() != F32_FORM.name()
    {
        return None;
    }
    let (src, pre) = match near.peel_concat(tree) {
        Some((p, body, pp)) if u32::try_from(pp).is_ok() => (body, Some((p, pp))),
        _ => (near.src, None),
    };
    Some(NearSite {
        nodes: [src, w, near.ids],
        pre,
        dims,
        w_form: w_node.form,
    })
}

fn classify_addend(tree: &Tree, rhs: T, out_shape: &[usize], m: usize, n: usize) -> Option<u32> {
    let rn = tree.node(rhs);
    if tree.elements(rhs) == n && rn.shape.last().copied() == Some(n) {
        return match rn.form.name() {
            "f32" => Some(MODE_BIAS_F32),
            "bf16" => Some(MODE_BIAS_BF16),
            _ => None,
        };
    }
    let same_full =
        tree.elements(rhs) == m * n && rn.shape == out_shape && rn.form.name() == F32_FORM.name();
    same_full.then_some(MODE_ADD)
}

struct MatchedNear {
    site: NearSite,
    mode: u32,
    other: Option<T>,
    bias2: Option<T>,
}

fn match_near_site(tree: &Tree, at: T) -> Option<MatchedNear> {
    let out = tree.node(at);
    if writable(out.form).name() != F32_FORM.name() {
        return None;
    }
    if out.term == Term::Op(Op::Matmul) {
        return Some(MatchedNear {
            site: match_matmul(tree, at)?,
            mode: MODE_NONE,
            other: None,
            bias2: None,
        });
    }
    if out.term != Term::Stage(Stage::Add) {
        return None;
    }
    let [lhs, rhs] = out.args[..] else {
        return None;
    };
    for (cand, extra) in [(lhs, rhs), (rhs, lhs)] {
        if cand == extra || tree.root(cand) {
            continue;
        }
        if let Some(site) = match_matmul(tree, cand) {
            let [m, n, ..] = site.dims;
            if let Some(mode) = classify_addend(tree, extra, &out.shape, m, n) {
                return Some(MatchedNear {
                    site,
                    mode,
                    other: Some(extra),
                    bias2: None,
                });
            }
            continue;
        }
        let inner = tree.node(cand);
        if inner.term != Term::Stage(Stage::Add)
            || tree.node(extra).form.name() != F32_FORM.name()
            || tree.node(extra).shape != out.shape
        {
            continue;
        }
        let [ia, ib] = inner.args[..] else {
            continue;
        };
        for (mat, bias) in [(ia, ib), (ib, ia)] {
            if mat == bias || tree.root(mat) {
                continue;
            }
            let Some(site) = match_matmul(tree, mat) else {
                continue;
            };
            let [m, n, ..] = site.dims;
            if tree.elements(extra) != m * n {
                continue;
            }
            let combined = match classify_addend(tree, bias, &inner.shape, m, n) {
                Some(MODE_BIAS_F32) => MODE_BIAS_ADD_F32,
                Some(MODE_BIAS_BF16) => MODE_BIAS_ADD_BF16,
                _ => continue,
            };
            return Some(MatchedNear {
                site,
                mode: combined,
                other: Some(extra),
                bias2: Some(bias),
            });
        }
    }
    None
}

fn pick_entry(w_name: &str, m: usize, n: usize) -> (usize, usize, &'static str) {
    match w_name {
        "f16" if m <= 24 => (32, 32, "near32x32_f16"),
        "f16" if n >= 128 && n.is_multiple_of(64) && m.div_ceil(32) * n.div_ceil(64) >= 32 => {
            (32, 64, "near32x64_f16")
        }
        "f16" if m <= 48 => (32, 32, "near32x32_f16"),
        "f16" => (64, 32, "near64x32_f16"),
        "f32" if m <= 48 => (32, 32, "near32x32_f32"),
        "f32" => (64, 32, "near64x32_f32"),
        _ if m <= 48 => (32, 32, "near32x32_bf16"),
        _ => (64, 32, "near64x32_bf16"),
    }
}

fn propose_near(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let hit = match_near_site(tree, at)?;
    let site = hit.site;
    let [m, n, _, pixels, in_pixels, _, taps] = site.dims;
    // Leave plain 3x3 F32/BF16 same-size vision convs to neighbours_metal.
    if taps == 9 && in_pixels == pixels && hit.mode == MODE_NONE && site.w_form.name() != "f16" {
        return None;
    }
    let (bm, bn, entry) = pick_entry(site.w_form.name(), m, n);
    let pre_pixels = site.pre.map_or(0, |(_, pp)| pp);
    let tune = PORT.tune(&tree.knobs, &plan_target(tree, m));
    let k = MetalNear {
        dims: site.dims,
        pre_pixels,
        mode: hit.mode,
        bm,
        bn,
        w_form: site.w_form,
        entry,
        tune,
    };
    let reads = site
        .nodes
        .into_iter()
        .chain(site.pre.map(|(p, _)| p))
        .chain(hit.other)
        .chain(hit.bias2);
    Some(vec![Draft::new(k, reads, m * n)])
}

tessera_lower::rule!("near_metal", propose_near, lacks = LACKS);
