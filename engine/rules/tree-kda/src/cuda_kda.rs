//! Zero-spill CUDA tree-topology KDA/GDN lowering rule.

use crate::{MAX_NODES, io_match, match_kda};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, GUESS, Keeping, Kernel, KernelRef, Launch, Needs, Shape, Source,
    Step, T, Tree,
};

tessera_lower::knob_table! {
    kernel "cuda_tree_kda" as TreeKdaTune;
    v_tile = 8, knob 8..=32;
    v_tile = 32, chip "sm_89";
    v_tile = 32, chip "sm_120";
    v_tile = 32, chip "sm_121";
    cow_slots = 5, knob 1..=5;
    cow_slots = 2, chip "sm_89";
    cow_slots = 2, chip "sm_120";
    cow_slots = 2, chip "sm_121";
    min_blocks = 4, knob 1..=8;
    min_blocks = 2, chip "sm_89";
    min_blocks = 2, chip "sm_120";
    min_blocks = 2, chip "sm_121";
    fast_math = 1, knob 0..=1;
}

tessera_device::device_module!(kda_text = Cuda("tree_kda.cu", include_str!("tree_kda.cu"), &[]));

fn norm_v_tile(v: usize, width: usize) -> usize {
    let v = if v >= 32 {
        32
    } else if v >= 16 {
        16
    } else {
        8
    };
    if width < 16 {
        8
    } else if width < 32 && v > 16 {
        16
    } else {
        v
    }
}

fn kda_k_slots(key_width: usize) -> usize {
    if key_width <= 64 { 16 } else { 32 }
}

fn kda_smem(
    v_tile: usize,
    cow_slots: usize,
    k_slots: usize,
    commit_only: bool,
    vector_decay: bool,
) -> usize {
    let red_rows = if v_tile == 16 { 2 } else { 4 };
    let red = 2 * red_rows * v_tile * 4;
    if commit_only {
        let kg = (1 + usize::from(vector_decay)) * 4 * k_slots * 4;
        let meta = 8 + 8 * MAX_NODES + 2 * MAX_NODES;
        return (kg + red + meta).next_multiple_of(16);
    }
    let threads = 4 * v_tile;
    let cow = cow_slots * k_slots * threads * 4;
    let qkg = (2 + usize::from(vector_decay)) * 4 * k_slots * 4;
    let meta = 24 + 4 * MAX_NODES;
    (cow + qkg + red + meta).next_multiple_of(16)
}

fn kda_source(k: &CudaTreeKda) -> Source {
    let k_slots = kda_k_slots(k.key_width);
    let commit_only = usize::from(k.keeping == Keeping::Commits);
    let slots = if commit_only != 0 { 1 } else { k.cow_slots };
    let text = tessera_device::cuda_prefixed(
        kda_text(),
        [
            ("TKDA_V_TILE", k.v_tile),
            ("TKDA_MAX_SLOTS", slots),
            ("TKDA_MIN_BLOCKS", k.min_blocks),
            ("TKDA_K_SLOTS", k_slots),
            ("TKDA_COMMIT_ONLY", commit_only),
            ("TKDA_FAST", usize::from(k.fast_math)),
            ("TKDA_VEC_DECAY", usize::from(k.vector_decay)),
        ],
    );
    Source::Fixed {
        text: ByBackend::from_fn(move |_| text),
        entry: "tessera_tree_kda_rows",
    }
}

fn kda_needs(k: &CudaTreeKda) -> Needs {
    let k_slots = kda_k_slots(k.key_width);
    let commit_only = k.keeping == Keeping::Commits;
    Needs {
        dynamic_shared: kda_smem(k.v_tile, k.cow_slots, k_slots, commit_only, k.vector_decay),
        ..needs(Backend::Cuda, 0, 4 * k.v_tile)
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_tree_kda_rows",
    sizes = [self.seqs, self.rows.most(), self.heads, self.width],
    work = self.out() * self.key_width * 4,
    guess = GUESS * 0.25,
    order = if self.fast_math { Order::PerConfig } else { Order::Fixed },
    accepts = kda_accepts,
    emits = kda_emits,
    needs = kda_needs(self),
    source = kda_source(self),
    launches = kda_launches,
    commit = kda_commit,
    no_spare,
    pdl,
)]
struct CudaTreeKda {
    scale: f32,
    seqs: usize,
    rows: Extent,
    heads: usize,
    kv_heads: usize,
    key_width: usize,
    width: usize,
    vector_decay: bool,
    fast_math: bool,
    keeping: Keeping,
    bf16_mask: u32,
    v_tile: usize,
    cow_slots: usize,
    min_blocks: usize,
}

impl CudaTreeKda {
    fn out(&self) -> usize {
        self.rows.most() * self.heads * self.width
    }
}

fn kda_accepts(k: &CudaTreeKda, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => io_match(((k.bf16_mask >> input) & 1) != 0, form),
        5..=7 => form.name() == "u32",
        8 => form.name() == "f32",
        _ => false,
    }
}

fn kda_emits(k: &CudaTreeKda, form: &dyn Stored) -> bool {
    io_match(((k.bf16_mask >> 5) & 1) != 0, form)
}

fn kda_commit(k: &CudaTreeKda) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaTreeKda { keeping, ..*k })
}

fn kda_launches(k: &CudaTreeKda, step: &Step) -> Vec<Launch> {
    let (ds, st) = if k.vector_decay {
        (k.key_width, 1)
    } else {
        (1, 0)
    };
    let store_flags = usize::from(k.keeping != Keeping::Peeks)
        | (usize::from(k.fast_math) << 1)
        | (usize::from(k.keeping == Keeping::Commits) << 2)
        | ((k.bf16_mask as usize) << 8);
    let mut args: Vec<Arg> = (0..9).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        k.keeping.keep(step),
        Arg::value(&k.scale),
        Arg::count(k.seqs),
        Arg::size(k.keeping.rows(k.rows)),
        Arg::size(k.rows),
        Arg::count(k.heads),
        Arg::count(k.kv_heads),
        Arg::count(k.key_width),
        Arg::count(k.width),
        Arg::count(ds),
        Arg::count(st),
        Arg::count(store_flags),
    ]);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: (k.seqs * k.heads).max(1),
            down: k.width.div_ceil(k.v_tile).clamp(1, 65_535),
            threads: 4 * k.v_tile,
        },
    }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let sp = match_kda(tree, at, false)?;
    if sp.householder != 1 {
        return None;
    }
    let target = Target {
        rows: sp.rows.most() as u64,
        chip: &tree.chip,
    };
    let tune = TreeKdaTune::at(&tree.knobs, target);
    let v_tile = norm_v_tile(tune.v_tile(), sp.width);
    let fast_math = sp.fast_math && tune.fast_math() != 0;
    let k_slots = kda_k_slots(sp.key_width);
    let mut cow_slots = tune.cow_slots().clamp(1, 5);
    let mut min_blocks = tune.min_blocks().clamp(1, 8);
    let pin_slots = tree
        .knobs
        .lookup_at("cuda_tree_kda", "cow_slots", &target)
        .is_some();
    let pin_blocks = tree
        .knobs
        .lookup_at("cuda_tree_kda", "min_blocks", &target)
        .is_some();
    let ctas = sp.seqs * sp.heads * sp.width.div_ceil(v_tile);
    if v_tile == 32 && !pin_blocks && k_slots == 16 && min_blocks < 4 {
        min_blocks = 4;
    } else if v_tile == 32
        && k_slots == 32
        && fast_math
        && !pin_slots
        && !pin_blocks
        && cow_slots == 2
        && min_blocks == 2
    {
        let wave2 = match tree.chip.as_str() {
            "sm_89" => 256,
            "sm_120" => 340,
            "sm_121" => 96,
            _ => usize::MAX,
        };
        if ctas > wave2 {
            cow_slots = 1;
            min_blocks = 3;
        }
    }
    let kernel = CudaTreeKda {
        scale: sp.scale,
        seqs: sp.seqs,
        rows: sp.rows,
        heads: sp.heads,
        kv_heads: sp.kv_heads,
        key_width: sp.key_width,
        width: sp.width,
        vector_decay: sp.vector_decay,
        fast_math,
        keeping: sp.keeping,
        bf16_mask: sp.bf16_mask,
        v_tile,
        cow_slots,
        min_blocks,
    };
    Some(vec![Draft::new(kernel, sp.reads, kernel.out())])
}

cuda_rule!("cuda_tree_kda_rows", propose);
