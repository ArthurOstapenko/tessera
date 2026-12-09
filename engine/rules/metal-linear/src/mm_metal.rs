//! Native Metal simdgroup_matrix prefill matmul across dense and block forms.

use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Backend, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Tree, sites,
};

const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = include_str!("mm_metal.metal");
/// Low default guess so Metal prefers native prefill matmul.
const GUESS: f64 = 1.0e-12;

/// `(form, bk, min_m, e16_if_block, e32, e64)`.
type Entry = (
    &'static str,
    usize,
    usize,
    Option<&'static str>,
    &'static str,
    &'static str,
);

const ENTRIES: &[Entry] = &[
    ("f16", 32, 64, None, "mm32_f16", "mm64_f16"),
    ("bf16", 16, 32, None, "mm32_bf16", "mm64_bf16"),
    ("fp8", 32, 32, None, "mm32_fp8", "mm64_fp8"),
    (
        "mxfp8",
        32,
        9,
        Some("mm16_mxfp8"),
        "mm32_mxfp8",
        "mm64_mxfp8",
    ),
    ("q8_0", 32, 9, Some("mm16_q8_0"), "mm32_q8_0", "mm64_q8_0"),
    (
        "int4_g32",
        32,
        9,
        Some("mm16_int4_g32"),
        "mm32_int4_g32",
        "mm64_int4_g32",
    ),
    ("q4_0", 32, 9, Some("mm16_q4_0"), "mm32_q4_0", "mm64_q4_0"),
];

fn tail_entry(form: &str, m32: bool) -> &'static str {
    match (form, m32) {
        ("f16", true) => "mm32_f16_tail",
        ("f16", false) => "mm64_f16_tail",
        ("bf16", true) => "mm32_bf16_tail",
        ("bf16", false) => "mm64_bf16_tail",
        (_, true) => "mm32_fp8_tail",
        (_, false) => "mm64_fp8_tail",
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "mm_metal",
    source = tessera_lower::Source::metal(SOURCE, self.entry),
    order = Order::PerConfig,
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS,
    emits = crate::f32_only,
    accepts = mm_accepts,
    needs = mm_needs(self),
    launches = mm_launches,
    load = mm_load,
)]
struct MetalMm {
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    bn: usize,
    bk: usize,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn mm_accepts(k: &MetalMm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.form.name(),
        _ => false,
    }
}

fn mm_threads(bm: usize) -> usize {
    if bm <= 32 { 128 } else { 256 }
}

fn mm_smem(k: &MetalMm) -> usize {
    (k.bm + k.bn) * (k.bk + 4) * 4
}

fn mm_needs(k: &MetalMm) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: mm_smem(k),
        group_threads: mm_threads(k.bm),
        tile: true,
        compiler: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn mm_load(k: &MetalMm, _: usize) -> Option<Load> {
    let (gm, gn) = (k.m.div_ceil(k.bm), k.n.div_ceil(k.bn));
    let threads = mm_threads(k.bm);
    Some(Load {
        threads: gm * gn * threads,
        group: threads,
        trips: k.k.div_ceil(k.bk) as f64,
        reads: vec![
            (4 * k.m * k.k) as f64,
            (gm.div_ceil(16) * k.form.bytes(k.n * k.k)) as f64,
        ],
        written: (4 * k.m * k.n) as f64,
        flight: 64.0,
        group_bytes: mm_smem(k) as f64,
        ..Load::default()
    })
}

fn mm_launches(k: &MetalMm, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.m.div_ceil(k.bm) * k.n.div_ceil(k.bn),
        down: 1,
        threads: mm_threads(k.bm),
    };
    vec![Launch::plain(step, &[k.m, k.n, k.k], shape)]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Matmul = tree.site(at)?;
    if site.picked.is_some()
        || site.m < 9
        || site.k == 0
        || site.n == 0
        || tree.node(site.x).form.name() != "f32"
        || tree.node(at).form.name() != "f32"
    {
        return None;
    }
    let &(fname, bk, min_m, e16, e32, e64) = ENTRIES.iter().find(|e| e.0 == site.form.name())?;
    let aligned = site.k.is_multiple_of(bk);
    if (fname == "bf16" && tree.compute_at(at) == Compute::Bf16)
        || site.m < min_m
        || (e16.is_some() && !aligned)
    {
        return None;
    }
    let (bm, bn, entry) = if let Some(e16) = e16
        && site.m <= 16
    {
        (16, 32, e16)
    } else {
        let m32 = site.m <= 32;
        let e = match (aligned, m32) {
            (true, true) => e32,
            (true, false) => e64,
            (false, _) => tail_entry(fname, m32),
        };
        (if m32 { 32 } else { 64 }, 64, e)
    };
    let (m, n, k, form) = (site.m, site.n, site.k, site.form);
    let kernel = MetalMm {
        m,
        n,
        k,
        bm,
        bn,
        bk,
        form,
        entry,
    };
    Some(vec![Draft::new(
        kernel,
        [Read::Node(site.x), Read::Node(site.w)],
        m * n,
    )])
}

tessera_lower::rule!("mm_metal", propose, lacks = LACKS);
