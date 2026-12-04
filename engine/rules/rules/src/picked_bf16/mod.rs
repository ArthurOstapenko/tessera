//! CUDA warp-cooperative BF16 picked decode kernels.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, Order, Stage};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, writable};
use tessera_lower::module::Target;
use tessera_lower::sites;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Term, Tree, load_key,
};

const SRC: &str = include_str!("decode.cu");

tessera_device::device_module!(
    picked_bf16_source,
    picked_bf16_source_with = Cuda("picked_bf16_dec.kernel", SRC, &[])
);

tessera_lower::knob_table! {
    kernel "cuda_picked_bf16" as PickedBf16Tune;
    warps = 4, knob 1..=8;
    rn = 1, knob 1..=4;
    min_blocks = 4, knob 1..=8;
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn check_bounds(
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    stride: usize,
    offset: usize,
    repeat: usize,
    first: usize,
) -> Option<()> {
    if rows == 0
        || n == 0
        || k == 0
        || !k.is_multiple_of(8)
        || count == 0
        || stride == 0
        || repeat == 0
        || !rows.is_multiple_of(repeat)
    {
        return None;
    }
    if offset.checked_add(n)? > stride {
        return None;
    }
    u16::try_from(rows).ok()?;
    u32::try_from(n).ok()?;
    u32::try_from(k).ok()?;
    u32::try_from(count).ok()?;
    u32::try_from(stride).ok()?;
    u32::try_from(offset).ok()?;
    u32::try_from(repeat).ok()?;
    u32::try_from(first).ok()?;
    let x_rows = rows / repeat;
    x_rows.checked_mul(k)?.checked_mul(4)?;
    count.checked_mul(stride)?.checked_mul(k)?.checked_mul(2)?;
    rows.checked_mul(n)?.checked_mul(4)?;
    Some(())
}

/// Warp-cooperative BF16 picked decode matmul or fused SwiGLU.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.fused { "cuda_picked_bf16_gu" } else { "cuda_picked_bf16" },
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k * if self.fused { 2 } else { 1 },
    accepts = dec_accepts,
    emits = dec_emits,
    needs = needs(Backend::Cuda, 0, self.warps * 32),
    order = Order::PerConfig,
    source = dec_source(self),
    launches = dec_launches,
    shape = dec_shape(self),
    load = dec_load,
    load_key = load_key((
        (self.rows, self.n, self.k, self.count, self.stride, self.offset, self.repeat),
        (self.first, self.x_bf16, self.y_bf16, self.fused, self.warps, self.rn, self.min_blocks),
    )),
    unproven,
)]
struct CudaPickedBf16 {
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    stride: usize,
    offset: usize,
    repeat: usize,
    first: usize,
    x_bf16: bool,
    y_bf16: bool,
    fused: bool,
    warps: usize,
    rn: usize,
    min_blocks: usize,
}

fn dec_accepts(k: &CudaPickedBf16, input: usize, form: &dyn Stored) -> bool {
    let ids_idx = if k.fused { 3 } else { 2 };
    if input == 0 {
        plain_bf16(form) == Some(k.x_bf16)
    } else if input < ids_idx {
        form.name() == "bf16"
    } else if input == ids_idx {
        form.name() == "u32"
    } else {
        false
    }
}

fn dec_emits(k: &CudaPickedBf16, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.y_bf16)
}

fn dec_shape(k: &CudaPickedBf16) -> Shape {
    Shape::grid((k.n.div_ceil(k.warps * k.rn), k.rows), k.warps * 32)
}

fn dec_source(k: &CudaPickedBf16) -> Source {
    let entry = if k.fused {
        "cuda_picked_bf16_gu"
    } else {
        "cuda_picked_bf16_dec"
    };
    let defs = [
        ("PBF16_DEC_WARPS", k.warps),
        ("PBF16_DEC_RN", k.rn),
        ("PBF16_DEC_MIN_BLK", k.min_blocks),
        ("PBF16_DEC_X_BF16", usize::from(k.x_bf16)),
        ("PBF16_DEC_Y_BF16", usize::from(k.y_bf16)),
    ];
    picked_bf16_source_with(entry, defs)
}

fn dec_launches(k: &CudaPickedBf16, step: &Step) -> Vec<Launch> {
    let mut args = if k.fused {
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out(),
        ]
    } else {
        vec![step.read(0), step.read(1), step.read(2), step.out()]
    };
    let counts = [k.n, k.k, k.count, k.stride, k.offset, k.repeat, k.first];
    args.extend(counts.into_iter().map(Arg::count));
    vec![Launch {
        args,
        shape: dec_shape(k),
    }]
}

fn dec_load(k: &CudaPickedBf16, _: usize) -> Option<Load> {
    let w_factor = if k.fused { 2 } else { 1 };
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let x_rows = k.rows / k.repeat;
    let across = k.n.div_ceil(k.warps * k.rn);
    let threads = k.warps * 32;
    let w_bytes = (2 * k.rows * k.n * k.k) as f64;
    let mut reads = vec![w_bytes];
    if k.fused {
        reads.push(w_bytes);
    }
    reads.push((x_elem * x_rows * k.k) as f64);
    reads.push((4 * k.rows) as f64);
    Some(Load {
        threads: across * k.rows * threads,
        group: threads,
        trips: k.k.div_ceil(256) as f64,
        trip: Ops {
            float: (k.rn * 16) as f64,
            int: (k.rn * 8) as f64,
            loads: (1 + k.rn) as f64,
            width: (16 * w_factor) as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        reads,
        written: (y_elem * k.rows * k.n) as f64,
        flight: (512 * w_factor) as f64,
        ..Load::default()
    })
}

fn match_pick(tree: &Tree, at: T) -> Option<(sites::Matmul, sites::Picked, bool)> {
    let site: sites::Matmul = tree.site(at)?;
    let pick = site.picked?;
    if site.form.name() != "bf16" || tree.node(pick.ids).form.name() != "u32" {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(site.x).form)?;
    let x_elems = tree.elements(site.x);
    if site.k == 0 || !x_elems.is_multiple_of(site.k) {
        return None;
    }
    let x_rows = x_elems / site.k;
    if x_rows == 0 || !site.m.is_multiple_of(x_rows) || site.m / x_rows != pick.repeat {
        return None;
    }
    if tree.elements(pick.ids) != site.m || tree.elements(at) != site.m.checked_mul(site.n)? {
        return None;
    }
    let first = pick.first.unwrap_or(0);
    check_bounds(
        site.m,
        site.n,
        site.k,
        pick.count,
        pick.stride,
        pick.offset,
        pick.repeat,
        first,
    )?;
    Some((site, pick, x_bf16))
}

fn make_draft(
    tree: &Tree,
    site: &sites::Matmul,
    pick: &sites::Picked,
    x_bf16: bool,
    y_bf16: bool,
    w_up: Option<T>,
) -> Option<Vec<Draft>> {
    let target = Target {
        rows: (site.m / pick.repeat) as u64,
        chip: &tree.chip,
    };
    let tune = PickedBf16Tune::at(&tree.knobs, target);
    let warps = tune.warps();
    let rn = tune.rn();
    u32::try_from(site.n.div_ceil(warps * rn)).ok()?;
    let dec = CudaPickedBf16 {
        rows: site.m,
        n: site.n,
        k: site.k,
        count: pick.count,
        stride: pick.stride,
        offset: pick.offset,
        repeat: pick.repeat,
        first: pick.first.unwrap_or(0),
        x_bf16,
        y_bf16,
        fused: w_up.is_some(),
        warps,
        rn,
        min_blocks: tune.min_blocks(),
    };
    let reads = match w_up {
        Some(wu) => vec![site.x, site.w, wu, pick.ids],
        None => vec![site.x, site.w, pick.ids],
    };
    Some(vec![Draft::new(dec, reads, site.m * site.n)])
}

fn match_fused_gu(tree: &Tree, at: T, y_bf16: bool) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let (a, b) = (node.args[0], *node.args.get(1)?);
    let silu = Term::Stage(Stage::Act(Act::Silu));
    for (cand, other) in [(a, b), (b, a)] {
        if cand == other || tree.root(cand) || tree.root(other) {
            continue;
        }
        let cnode = tree.node(cand);
        if cnode.term != silu {
            continue;
        }
        let gate_mat = cnode.args[0];
        if tree.root(gate_mat) {
            continue;
        }
        let Some((gs, gp, x_bf16)) = match_pick(tree, gate_mat) else {
            continue;
        };
        let Some((us, up, _)) = match_pick(tree, other) else {
            continue;
        };
        let same = gs.x == us.x
            && gp.ids == up.ids
            && gs.m == us.m
            && gs.n == us.n
            && gs.k == us.k
            && gp.count == up.count
            && gp.stride == up.stride
            && gp.offset == up.offset
            && gp.repeat == up.repeat
            && gp.first == up.first;
        if same {
            return make_draft(tree, &gs, &gp, x_bf16, y_bf16, Some(us.w));
        }
    }
    None
}

fn propose_picked_bf16(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_bf16 = plain_bf16(writable(tree.node(at).form))?;
    if let Some(drafts) = match_fused_gu(tree, at, y_bf16) {
        return Some(drafts);
    }
    let (site, pick, x_bf16) = match_pick(tree, at)?;
    make_draft(tree, &site, &pick, x_bf16, y_bf16, None)
}

cuda_rule!("cuda_picked_bf16", propose_picked_bf16);
