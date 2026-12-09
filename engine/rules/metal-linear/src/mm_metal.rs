//! Native Metal simdgroup_matrix prefill matmul across dense and block forms.

use tessera_graph::{Act, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Backend, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Term, Tree,
    sites,
};

const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = include_str!("mm_metal.metal");
const TX_SOURCE: &str = concat!(
    "// tessera:safe_math\n// tessera:metal4\n",
    include_str!("mm_metal.metal")
);
/// Low default guess so Metal prefers native prefill matmul.
const GUESS: f64 = 1.0e-12;
const EPI_BIAS: u32 = 1;
const EPI_ADD: u32 = 2;
const EPI_GELU: u32 = 4;
const EPI_GELU_TANH: u32 = 8;
const EPI_SILU: u32 = 16;
const EPI_BIAS_BF16: u32 = 32;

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

fn tx_entry(form: &str, m64: bool) -> Option<&'static str> {
    Some(match (form, m64) {
        ("f16", false) => "mm_tx32_f16",
        ("f16", true) => "mm_tx64_f16",
        ("fp8", false) => "mm_tx32_fp8",
        ("fp8", true) => "mm_tx64_fp8",
        ("mxfp8", false) => "mm_tx32_mxfp8",
        ("mxfp8", true) => "mm_tx64_mxfp8",
        ("q8_0", false) => "mm_tx32_q8_0",
        ("q8_0", true) => "mm_tx64_q8_0",
        ("int4_g32", false) => "mm_tx32_int4_g32",
        ("int4_g32", true) => "mm_tx64_int4_g32",
        ("q4_0", false) => "mm_tx32_q4_0",
        ("q4_0", true) => "mm_tx64_q4_0",
        _ => return None,
    })
}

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
    source = mm_source(self),
    order = Order::PerConfig,
    sizes = [self.m, self.n, self.k, usize::from(self.tensor) + 1],
    work = self.m * self.n * self.k,
    guess = GUESS,
    emits = crate::f32_only,
    accepts = mm_accepts,
    needs = mm_needs(self),
    launches = mm_launches,
    load = mm_load,
    load_key = tessera_lower::load_key((self.m, self.n, self.k, self.epi, self.form.name(), self.entry)),
)]
struct MetalMm {
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    bn: usize,
    bk: usize,
    epi: u32,
    tensor: bool,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn mm_source(k: &MetalMm) -> tessera_lower::Source {
    let src = if k.tensor { TX_SOURCE } else { SOURCE };
    tessera_lower::Source::metal(src, k.entry)
}

fn mm_accepts(k: &MetalMm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.form.name(),
        2 if (k.epi & EPI_BIAS_BF16) != 0 => form.name() == "bf16",
        2 if (k.epi & (EPI_BIAS | EPI_ADD)) != 0 => form.name() == "f32",
        _ => false,
    }
}

fn mm_threads(k: &MetalMm) -> usize {
    if k.tensor || k.bm <= 32 { 128 } else { 256 }
}

fn mm_smem(k: &MetalMm) -> usize {
    if k.tensor {
        k.bn * (k.bk + 8) * 2
    } else {
        (k.bm + k.bn) * (k.bk + 4) * 4
    }
}

fn mm_needs(k: &MetalMm) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: mm_smem(k),
        group_threads: mm_threads(k),
        tile: !k.tensor,
        msl_bfloat: k.tensor,
        tensor_ops: k.tensor,
        compiler: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn mm_load(k: &MetalMm, _: usize) -> Option<Load> {
    let (gm, gn) = (k.m.div_ceil(k.bm), k.n.div_ceil(k.bn));
    let threads = mm_threads(k);
    let mut reads = vec![
        (4 * k.m * k.k) as f64,
        (gm.div_ceil(16) * k.form.bytes(k.n * k.k)) as f64,
    ];
    if (k.epi & EPI_BIAS) != 0 {
        reads.push((if (k.epi & EPI_BIAS_BF16) != 0 { 2 } else { 4 } * k.n) as f64);
    } else if (k.epi & EPI_ADD) != 0 {
        reads.push((4 * k.m * k.n) as f64);
    }
    Some(Load {
        threads: gm * gn * threads,
        group: threads,
        trips: k.k.div_ceil(k.bk) as f64,
        reads,
        written: (4 * k.m * k.n) as f64,
        flight: if k.tensor { 512.0 } else { 64.0 },
        group_bytes: mm_smem(k) as f64,
        ..Load::default()
    })
}

fn mm_launches(k: &MetalMm, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.m.div_ceil(k.bm) * k.n.div_ceil(k.bn),
        down: 1,
        threads: mm_threads(k),
    };
    let other = step.read(if (k.epi & (EPI_BIAS | EPI_ADD)) != 0 {
        2
    } else {
        0
    });
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::value(&k.epi),
        other,
    ];
    vec![Launch { args, shape }]
}

fn tx_kernel(site: &sites::Matmul, bk: usize) -> Option<MetalMm> {
    let m64 = site.m >= 64 && site.n >= 128 && site.m.div_ceil(64) * site.n.div_ceil(128) >= 32;
    let entry = tx_entry(site.form.name(), m64)?;
    let (bm, bn) = if m64 { (64usize, 128) } else { (32, 64) };
    if i32::try_from(bm.saturating_mul(site.k)).is_err()
        || i32::try_from(site.m.min(bm).saturating_mul(site.n)).is_err()
    {
        return None;
    }
    Some(MetalMm {
        m: site.m,
        n: site.n,
        k: site.k,
        bm,
        bn,
        bk,
        epi: 0,
        tensor: true,
        form: site.form,
        entry,
    })
}

fn base_site(tree: &Tree, at: T, epi: u32, other: Option<T>) -> Option<Vec<Draft>> {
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
    let compute = tree.compute_at(at);
    if (fname == "bf16" && compute == Compute::Bf16)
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
        epi,
        tensor: false,
        form,
        entry,
    };
    let reads: Vec<Read> = [Some(site.x), Some(site.w), other]
        .into_iter()
        .flatten()
        .map(Read::Node)
        .collect();
    let mut drafts = Vec::with_capacity(2);
    if epi == 0
        && compute == Compute::Bf16
        && aligned
        && m >= 17
        && let Some(tx_k) = tx_kernel(&site, bk)
    {
        drafts.push(Draft::new(tx_k, reads.clone(), m * n).choice(0));
    }
    let idx = drafts.len();
    drafts.push(Draft::new(kernel, reads, m * n).choice(idx));
    Some(drafts)
}

fn match_add(tree: &Tree, add: T, act: u32) -> Option<Vec<Draft>> {
    let node = tree.node(add);
    if node.term != Term::Stage(Stage::Add) || node.form.name() != "f32" {
        return None;
    }
    let (&a, &b) = (node.args.first()?, node.args.get(1)?);
    let n = *node.shape.last()?;
    for (mm, other) in [(a, b), (b, a)] {
        if mm == other || tree.root(mm) || tree.node(mm).shape != node.shape {
            continue;
        }
        let o = tree.node(other);
        let bias = tree.elements(other) == n && o.shape.last() == Some(&n);
        let bits = match (o.form.name(), o.shape == node.shape, bias) {
            ("f32", true, _) => EPI_ADD,
            ("f32", false, true) => EPI_BIAS,
            ("bf16", false, true) => EPI_BIAS | EPI_BIAS_BF16,
            _ => continue,
        };
        if let Some(d) = base_site(tree, mm, act | bits, Some(other)) {
            return Some(d);
        }
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some(d) = base_site(tree, at, 0, None) {
        return Some(d);
    }
    let node = tree.node(at);
    if node.form.name() != "f32" {
        return None;
    }
    let act = match node.term {
        Term::Stage(Stage::Add) => return match_add(tree, at, 0),
        Term::Stage(Stage::Act(Act::Gelu)) => EPI_GELU,
        Term::Stage(Stage::Act(Act::GeluTanh)) => EPI_GELU_TANH,
        Term::Stage(Stage::Act(Act::Silu)) => EPI_SILU,
        _ => return None,
    };
    let inner = *node.args.first()?;
    (!tree.root(inner))
        .then(|| match_add(tree, inner, act).or_else(|| base_site(tree, inner, act, None)))?
}

tessera_lower::rule!("mm_metal", propose, lacks = LACKS);
