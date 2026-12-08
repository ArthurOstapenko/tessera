//! WY GDN rule: BF16 QK MMA, F32 state.

use crate::kit::{kernel_file, plan_target};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Needs, Ops, Read, Shape,
    Step, T, Tree, load_key, sites,
};

const TWY_THREADS_DEF: usize = 128;
const TWY_VTILE: usize = 16;
const SSD_VTILE: usize = 32;
const TWY_SMEM_BYTES: usize = 32_944;
const SSD_SMEM_BYTES: usize = 29_360;
const DEC_FAST_MAX_ROWS: usize = 16;
const MIN_ROWS_DEF: usize = 4;
const SSM_MIN_ROWS_DEF: usize = 17;
const MIN_SLOT_ROWS_DEF: usize = 4;

/// Upper dimension caps preventing u32 index wraparound.
pub(crate) const MAX_ROWS: usize = 1 << 20;
pub(crate) const MAX_WIDTH: usize = 1 << 20;

tessera_registry::knob_table! {
    kernel "cuda_delta_tree_wy";
    min_rows = MIN_ROWS_DEF, knob 2..=64;
    min_slot_rows = MIN_SLOT_ROWS_DEF, knob 0..=64;
    max_rows = 0, knob 0..=65536;
}

tessera_registry::knob_table! {
    kernel "cuda_ssm_tree_wy" as SsmWyTune;
    min_rows = SSM_MIN_ROWS_DEF, knob 2..=64;
    min_slot_rows = MIN_SLOT_ROWS_DEF, knob 0..=64;
    max_rows = 0, knob 0..=65536;
}

kernel_file! {
    file = "delta_tree_wy.cu",
    rule = "cuda_delta_tree_wy",
    check = propose_tree_wy,
    concrete {
        twy_threads: TWY_THREADS = 128;
        twy_groups: TWY_GROUPS = 3, knob 1..=3;
    }
}

/// Encodes plain float forms: 0=f32, 1=bf16, 2=f16.
fn form_code(form: &dyn Stored) -> Option<u32> {
    match form.name() {
        "f32" => Some(0),
        "bf16" => Some(1),
        "f16" => Some(2),
        _ => None,
    }
}

fn slot_matches(io_mask: u32, slot: usize, form: &dyn Stored) -> bool {
    form_code(form) == Some((io_mask >> (slot * 2)) & 3)
}

/// Validates grid and dimension bounds against u32 wraparound.
pub(crate) fn check_twy_bounds(
    seqs: usize,
    dims: [usize; 4],
    rows: usize,
    bounds: [usize; 2],
) -> Option<usize> {
    let [heads, kv_heads, key_width, width] = dims;
    let [min_rows, max_rows] = bounds;
    if key_width != 128 || seqs == 0 || heads == 0 || kv_heads == 0 {
        return None;
    }
    if !heads.is_multiple_of(kv_heads) {
        return None;
    }
    if width == 0 || width > MAX_WIDTH || !width.is_multiple_of(8) {
        return None;
    }
    if rows < min_rows || rows > MAX_ROWS || (max_rows != 0 && rows > max_rows) {
        return None;
    }
    let v_tiles = width.div_ceil(TWY_VTILE);
    let blocks = seqs.checked_mul(heads)?.checked_mul(v_tiles)?;
    u32::try_from(blocks).ok()?;
    Some(blocks)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.erase { "cuda_delta_tree_wy" } else { "cuda_ssm_tree_wy" },
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * if self.erase { 4 } else { 3 },
    guess = if self.preferred { GUESS * 0.125 } else { GUESS * 0.25 },
    accepts = twy_accepts,
    emits = twy_emits,
    needs = Needs {
        bf16_tile: true,
        ..needs(Backend::Cuda, if self.erase { TWY_SMEM_BYTES } else { SSD_SMEM_BYTES }, TWY_THREADS_DEF)
    },
    order = Order::PerConfig,
    source = PORT.source(
        self.tune,
        if self.erase { "cuda_delta_tree_wy_128" } else { "cuda_ssm_ssd_128" },
    ),
    launches = twy_launches,
    commit = twy_commit,
    load = twy_load,
    load_key = twy_load_key(self),
    no_spare,
)]
struct CudaDeltaTreeWy {
    site: sites::Delta,
    keeping: Keeping,
    io_mask: u32,
    blocks: usize,
    preferred: bool,
    tune: base::Tune,
    erase: bool,
}

fn slot_bytes(io_mask: u32, slot: usize, elems: usize) -> f64 {
    (elems
        * if ((io_mask >> (slot * 2)) & 3) == 0 {
            4
        } else {
            2
        }) as f64
}

fn twy_load_key(k: &CudaDeltaTreeWy) -> u64 {
    let d = &k.site;
    load_key((
        k.erase,
        d.seqs,
        d.rows,
        d.heads,
        d.kv_heads,
        d.width,
        k.keeping as u8,
        k.io_mask,
    ))
}

fn twy_load(k: &CudaDeltaTreeWy, _: usize) -> Option<Load> {
    if k.erase {
        return None;
    }
    let d = &k.site;
    let (rows, active) = (d.rows.most().max(1), d.seqs.min(d.rows.most().max(1)));
    let state_b = (active * d.heads * d.key_width * d.width * 4) as f64;
    let v_b = slot_bytes(k.io_mask, 2, rows * d.heads * d.width);
    let o_b = slot_bytes(k.io_mask, 5, rows * d.heads * d.width);
    let qk = rows * d.kv_heads * d.key_width;
    let qkd_b = slot_bytes(k.io_mask, 0, qk)
        + slot_bytes(k.io_mask, 1, qk)
        + slot_bytes(k.io_mask, 3, rows * d.heads)
        + slot_bytes(k.io_mask, 4, rows * d.heads);
    let v_tiles = d.width.div_ceil(SSD_VTILE);
    Some(Load {
        threads: active * d.heads * v_tiles * TWY_THREADS_DEF,
        group: TWY_THREADS_DEF,
        trips: rows.div_ceil(32) as f64,
        trip: Ops {
            bf16_flops: 6_656.0,
            float: 48.0,
            special: 32.0 / TWY_THREADS_DEF as f64,
            held: 136.0,
            ..Ops::default()
        },
        reads: vec![state_b + v_b, qkd_b],
        written: if k.keeping == Keeping::Peeks {
            o_b
        } else {
            state_b + o_b
        },
        flight: 64.0,
        group_bytes: SSD_SMEM_BYTES as f64,
    })
}

fn twy_accepts(k: &CudaDeltaTreeWy, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => slot_matches(k.io_mask, input, form),
        5 | 6 => form.name() == "u32",
        7 => form.name() == "f32",
        _ => false,
    }
}

fn twy_emits(k: &CudaDeltaTreeWy, form: &dyn Stored) -> bool {
    slot_matches(k.io_mask, 5, form)
}

fn twy_launches(k: &CudaDeltaTreeWy, step: &Step) -> Vec<Launch> {
    let site = &k.site;
    let rows = k.keeping.rows(site.rows);
    let store = usize::from(k.keeping != Keeping::Peeks);
    let mut args = Vec::with_capacity(18);
    for idx in 0..8 {
        args.push(step.read(idx));
    }
    args.push(step.out());
    args.push(k.keeping.keep(step));
    args.push(Arg::value(&site.scale));
    for count in [site.seqs, site.heads, site.kv_heads, site.width] {
        args.push(Arg::count(count));
    }
    args.push(Arg::size(rows));
    args.push(Arg::count(store));
    args.push(Arg::count(k.io_mask as usize));
    vec![Launch {
        args,
        shape: Shape::grid((k.blocks, 1), TWY_THREADS_DEF),
    }]
}

fn twy_commit(k: &CudaDeltaTreeWy) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaDeltaTreeWy { keeping, ..*k })
}

fn propose_site(tree: &Tree, at: T, port: &'static base::Port, erase: bool) -> Option<Vec<Draft>> {
    if tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    let site = if erase {
        tree.site(at)?
    } else {
        let s: sites::Ssm = tree.site(at)?;
        sites::Delta {
            scale: 1.0,
            reads: [s.reads[2], s.reads[1], s.reads[0], s.reads[3], s.reads[4]],
            state: s.state,
            seqs: s.seqs,
            rows: s.rows,
            heads: s.heads,
            kv_heads: s.groups,
            key_width: s.state_dim,
            width: s.head_dim,
            vector_decay: false,
        }
    };
    if site.vector_decay {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;

    let mut io_mask = 0u32;
    for (i, &r) in site.reads.iter().enumerate() {
        io_mask |= form_code(tree.node(r).form)? << (i * 2);
    }
    io_mask |= form_code(writable(tree.node(at).form))? << 10;
    // Leave pure-F32 delta sites to `cuda_delta_rows` (`cuda_delta_wy128`).
    if erase && io_mask == 0 {
        return None;
    }

    let rows = site.rows.most();
    let plan = plan_target(tree, rows);
    let (min_rows, min_slot_rows, max_rows) = if erase {
        let cfg = Tune::at(&tree.knobs, plan);
        (cfg.min_rows(), cfg.min_slot_rows(), cfg.max_rows())
    } else {
        let cfg = SsmWyTune::at(&tree.knobs, plan);
        (cfg.min_rows(), cfg.min_slot_rows(), cfg.max_rows())
    };
    let twy_blocks = check_twy_bounds(
        site.seqs,
        [site.heads, site.kv_heads, site.key_width, site.width],
        rows,
        [min_rows, max_rows],
    )?;
    let blocks = if erase {
        twy_blocks
    } else {
        site.seqs * site.heads * site.width.div_ceil(SSD_VTILE)
    };
    let keeping = tree.keeping();
    let preferred = rows > DEC_FAST_MAX_ROWS
        || keeping == Keeping::Peeks
        || rows >= site.seqs.saturating_mul(min_slot_rows);

    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let kernel = CudaDeltaTreeWy {
        site,
        keeping,
        io_mask,
        blocks,
        preferred,
        tune: port.tune(&tree.knobs, &plan),
        erase,
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

fn propose_tree_wy(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    propose_site(tree, at, port, true).map(Ok)
}

fn propose_ssm_tree_wy(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_site(tree, at, &PORT, false)
}

cuda_rule!("cuda_ssm_tree_wy", propose_ssm_tree_wy);
