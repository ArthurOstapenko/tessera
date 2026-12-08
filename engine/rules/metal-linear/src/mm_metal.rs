//! Native Metal simdgroup_matrix prefill matmul across dense and block forms.

use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Backend, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Tree, sites,
};

const THREADS_32: usize = 128;
const THREADS_64: usize = 256;
const BN_16: usize = 32;
const BN: usize = 64;
const BK: usize = 32;
const BK_BF16: usize = 16;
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
    ("f16", BK, 64, None, "mm32_f16", "mm64_f16"),
    ("bf16", BK_BF16, 32, None, "mm32_bf16", "mm64_bf16"),
    ("fp8", BK, 32, None, "mm32_fp8", "mm64_fp8"),
    (
        "mxfp8",
        BK,
        9,
        Some("mm16_mxfp8"),
        "mm32_mxfp8",
        "mm64_mxfp8",
    ),
    ("q8_0", BK, 9, Some("mm16_q8_0"), "mm32_q8_0", "mm64_q8_0"),
    (
        "int4_g32",
        BK,
        9,
        Some("mm16_int4_g32"),
        "mm32_int4_g32",
        "mm64_int4_g32",
    ),
    ("q4_0", BK, 9, Some("mm16_q4_0"), "mm32_q4_0", "mm64_q4_0"),
];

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
    if bm <= 32 { THREADS_32 } else { THREADS_64 }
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
    let gm = k.m.div_ceil(k.bm);
    let gn = k.n.div_ceil(k.bn);
    let bands = gm.div_ceil(8);
    let threads = mm_threads(k.bm);
    Some(Load {
        threads: gm * gn * threads,
        group: threads,
        trips: k.k.div_ceil(k.bk) as f64,
        reads: vec![
            (4 * k.m * k.k) as f64,
            (bands * k.form.bytes(k.n * k.k)) as f64,
        ],
        written: (4 * k.m * k.n) as f64,
        flight: 64.0,
        group_bytes: mm_smem(k) as f64,
        ..Load::default()
    })
}

fn mm_launches(k: &MetalMm, step: &Step) -> Vec<Launch> {
    let across = k.m.div_ceil(k.bm) * k.n.div_ceil(k.bn);
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(k.m),
            Arg::count(k.n),
            Arg::count(k.k),
        ],
        shape: Shape::Grid {
            across,
            down: 1,
            threads: mm_threads(k.bm),
        },
    }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Matmul = tree.site(at)?;
    if site.picked.is_some() || site.m < 9 || site.k == 0 || site.n == 0 {
        return None;
    }
    if tree.node(site.x).form.name() != "f32" || tree.node(at).form.name() != "f32" {
        return None;
    }
    let &(_, bk, min_m, e16, e32, e64) = ENTRIES.iter().find(|e| e.0 == site.form.name())?;
    if site.form.name() == "bf16" && tree.compute_at(at) == Compute::Bf16 {
        return None;
    }
    if site.m < min_m || (e16.is_some() && !site.k.is_multiple_of(bk)) {
        return None;
    }
    let (bm, bn, entry) = if let Some(e16) = e16
        && site.m <= 16
    {
        (16, BN_16, e16)
    } else if site.m <= 32 {
        (32, BN, e32)
    } else {
        (64, BN, e64)
    };
    let kernel = MetalMm {
        m: site.m,
        n: site.n,
        k: site.k,
        bm,
        bn,
        bk,
        form: site.form,
        entry,
    };
    Some(vec![Draft::new(
        kernel,
        [Read::Node(site.x), Read::Node(site.w)],
        site.m * site.n,
    )])
}

fn why(_: &Tree, _: T) -> Option<String> {
    None
}

tessera_lower::rule!("mm_metal", propose, why = why, lacks = LACKS);
