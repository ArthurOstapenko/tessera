//! Native Metal half-MMA FlashAttention-2 over packed variable-length sequences.

use tessera_graph::{Op, Order, View};
use tessera_lower::Backend;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Kernel, Lanes, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree,
};

const THREADS: usize = 256;
const WARPS: usize = 8;
const BQ: usize = 64;
const BK: usize = 32;
const PS_STRIDE: usize = 36;
const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = include_str!("packed_metal.metal");
/// Low default guess so Metal prefers native packed attention.
const GUESS: f64 = 1.0e-12;

macro_rules! pm_entries {
    ($($w:literal => $k:ident),* $(,)?) => {
        &[$(($w, [
            concat!("pm_", stringify!($k), "_f32"),
            concat!("pm_", stringify!($k), "_bf16"),
            concat!("pm_", stringify!($k), "_f16"),
        ])),*]
    };
}

const KV_FORMS: [&str; 3] = ["f32", "bf16", "f16"];
const FULL_ENTRIES: &[(usize, [&str; 3])] = pm_entries!(
    64 => full_64, 72 => full_72, 80 => full_80, 96 => full_96, 128 => full_128,
);
const CAUSAL_ENTRIES: &[(usize, [&str; 3])] = pm_entries!(
    64 => causal_64, 72 => causal_72, 80 => causal_80, 96 => causal_96, 128 => causal_128,
);

fn find_entry(width: usize, causal: bool, form: &str) -> Option<&'static str> {
    let fi = KV_FORMS.iter().position(|f| *f == form)?;
    let table = if causal {
        &CAUSAL_ENTRIES
    } else {
        &FULL_ENTRIES
    };
    let (_, names) = table.iter().find(|(w, _)| *w == width)?;
    Some(names[fi])
}

fn smem_bytes(width: usize) -> usize {
    (2 * BK * (width + 8) + BQ * PS_STRIDE) * 2 + (WARPS * 64 + BQ * 2) * 4
}

#[derive(Clone, Copy, Debug)]
struct Spec {
    rows: usize,
    heads: usize,
    kv_heads: usize,
    width: usize,
    scale: f32,
    strides: [usize; 3],
    cols: [usize; 3],
    kv_form: &'static dyn Stored,
    entry: &'static str,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "packed_metal",
    sizes = [self.0.rows, self.0.heads, self.0.kv_heads, self.0.width],
    work = self.0.rows * self.0.rows * self.0.heads * self.0.width,
    guess = GUESS,
    accepts = accepts,
    emits = emits,
    needs = needs(&self.0),
    order = Order::PerConfig,
    source = Source::metal(SOURCE, self.0.entry),
    launches = launches,
    load = load,
)]
struct PackedMetal(Spec);

fn emits(_: &PackedMetal, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn accepts(k: &PackedMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 | 2 => form.name() == k.0.kv_form.name(),
        _ => !form.narrow(),
    }
}

fn needs(s: &Spec) -> Needs {
    Needs {
        lanes: Lanes::OneOf(&[32]),
        group_bytes: smem_bytes(s.width),
        group_threads: THREADS,
        tile: true,
        compiler: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn load(k: &PackedMetal, _: usize) -> Option<Load> {
    let s = &k.0;
    let blocks = s.rows.div_ceil(BQ);
    let groups = blocks * s.heads;
    let keys = s.rows as f64;
    let kv_eb = s.kv_form.element_bytes();
    let kv_bytes = 2.0 * kv_eb * keys * (s.kv_heads * s.width) as f64 * blocks as f64;
    let q_bytes = (4 * s.rows * s.heads * s.width) as f64;
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: keys / BK as f64,
        reads: vec![q_bytes, kv_bytes],
        written: q_bytes,
        flight: 256.0,
        group_bytes: smem_bytes(s.width) as f64,
        ..Load::default()
    })
}

fn launches(k: &PackedMetal, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let across = s.rows.div_ceil(BQ) * s.heads;
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.out(),
        Arg::value(&s.scale),
        Arg::count(s.rows),
        Arg::count(s.heads),
        Arg::count(s.kv_heads),
    ];
    for i in 0..3 {
        args.push(Arg::count(s.strides[i]));
        args.push(Arg::count(s.cols[i]));
    }
    vec![Launch {
        args,
        shape: Shape::Grid {
            across,
            down: 1,
            threads: THREADS,
        },
    }]
}

fn peel_slice(tree: &Tree, at: T, rows: usize, width: usize) -> (T, usize, usize) {
    let mut node = at;
    while !tree.root(node) && matches!(tree.node(node).term, Term::Op(Op::View(View::Reshape(_)))) {
        node = tree.node(node).args[0];
    }
    let Term::Op(Op::View(View::Slice { axis, start, len })) = &tree.node(node).term else {
        return (at, width, 0);
    };
    if tree.root(node) {
        return (at, width, 0);
    }
    let src = tree.node(node).args[0];
    let shape = &tree.node(src).shape;
    let stride = shape.last().copied().unwrap_or(0);
    let ok = (*axis as usize) + 1 == shape.len()
        && tree.node(src).form.name() == tree.node(at).form.name()
        && tree.elements(src) == rows * stride
        && stride.is_multiple_of(4);
    let Some(col) = tree.eval(start).and_then(|v| usize::try_from(v).ok()) else {
        return (at, width, 0);
    };
    let Some(got) = tree.eval(len).and_then(|v| usize::try_from(v).ok()) else {
        return (at, width, 0);
    };
    if ok && got == width && col.is_multiple_of(4) && col + width <= stride {
        (src, stride, col)
    } else {
        (at, width, 0)
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: tessera_sites::Attend = tree.site(at)?;
    let bounds = site.packed?;
    let a = &site.sizes;
    if site.q_form.name() != "f32" || a.out_form.name() != "f32" {
        return None;
    }
    if a.k_form.name() != a.v_form.name() || a.kv_heads == 0 || !a.heads.is_multiple_of(a.kv_heads)
    {
        return None;
    }
    if tree.node(site.k).shape.first() != Some(&a.queries)
        || tree.node(site.v).shape.first() != Some(&a.queries)
    {
        return None;
    }
    let causal = a.mask.causal();
    let entry = find_entry(a.width, causal, a.k_form.name())?;
    let (q, qs, qc) = peel_slice(tree, site.q, a.queries, a.heads * a.width);
    let (k, ks, kc) = peel_slice(tree, site.k, a.queries, a.kv_heads * a.width);
    let (v, vs, vc) = peel_slice(tree, site.v, a.queries, a.kv_heads * a.width);
    let spec = Spec {
        rows: a.queries,
        heads: a.heads,
        kv_heads: a.kv_heads,
        width: a.width,
        scale: site.scale,
        strides: [qs, ks, vs],
        cols: [qc, kc, vc],
        kv_form: a.k_form,
        entry,
    };
    Some(vec![Draft::new(
        PackedMetal(spec),
        [q, k, v, bounds],
        site.out(),
    )])
}

fn why(_: &Tree, _: T) -> Option<String> {
    None
}

tessera_lower::rule!("packed_metal", propose, why = why, lacks = LACKS);
