//! CUDA snapshot KV compaction (1-launch <=64, 2-stage >64).

use crate::common::{
    CompactSpec, LOCAL, MAX_COMPACT_ROWS, compact_drafts, match_compact, page_shift,
};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, ByBackend, Draft, GUESS, Kernel, Launch, Load, Shape, Source, Step, T, Tree, load_key,
};

const LEGACY_THREADS: usize = 64;
const LEGACY_SMEM: usize = MAX_COMPACT_ROWS * 256;
const VEC_PTR_SMEM: usize = MAX_COMPACT_ROWS * 16;

tessera_lower::knob_table! {
    kernel "cuda_kv_compact" as CompactTune;
    vec = 1, knob 0..=1;
    tile_shift = 1, knob 1..=4;
    warps = 4, knob 1..=8;
}

tessera_device::device_module!(
    tree_compact_text = Cuda("tree_compact.cu", include_str!("tree_compact.cu"), LOCAL)
);

fn compact_name(stage: u8) -> &'static str {
    match stage {
        0 => "cuda_kv_compact",
        1 => "cuda_kv_compact_read",
        _ => "cuda_kv_compact_write",
    }
}

fn compact_source(k: &CudaKvCompact) -> Source {
    let entry = match k.stage {
        0 => "tree_kv_compact",
        1 => "tree_kv_compact_read",
        _ => "tree_kv_compact_write",
    };
    let defs: Vec<(&'static str, usize)> = if k.vec {
        vec![
            ("TREE_COMPACT_VEC", 1),
            ("TREE_COMPACT_TILE", k.tile_bytes()),
            ("TREE_COMPACT_WARPS", k.warps as usize),
        ]
    } else {
        vec![("TREE_COMPACT_VEC", 0)]
    };
    let text = tessera_device::cuda_prefixed(tree_compact_text(), defs);
    Source::Fixed {
        text: ByBackend::from_fn(move |_| text),
        entry,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = compact_name(self.stage),
    sizes = [self.s.rows, self.s.row_bytes],
    work = self.s.rows * self.s.row_bytes * if self.stage == 0 { 2 } else { 1 },
    guess = GUESS * if self.stage == 0 { 0.10 } else { 0.12 },
    accepts = compact_accepts,
    emits = compact_emits,
    needs = needs(Backend::Cuda, self.smem_bytes(), self.threads()),
    order = Order::PerConfig,
    source = compact_source(self),
    launches = compact_launches,
    load = compact_load,
    load_key = load_key((
        self.s.rows,
        self.s.context,
        self.s.row_bytes,
        self.s.kept.name(),
        self.s.sparse,
        self.s.kept_form.name(),
        self.stage,
        self.vec,
        self.tile_shift,
        self.warps,
    )),
)]
struct CudaKvCompact {
    s: CompactSpec,
    /// 0: in-place, 1: read scratch, 2: write scratch.
    stage: u8,
    vec: bool,
    tile_shift: u8,
    warps: u8,
}

impl CudaKvCompact {
    fn tile_bytes(&self) -> usize {
        16usize << self.tile_shift
    }

    fn threads(&self) -> usize {
        if self.vec {
            self.warps as usize * 32
        } else {
            LEGACY_THREADS
        }
    }

    fn smem_bytes(&self) -> usize {
        if self.stage != 0 {
            0
        } else if self.vec {
            MAX_COMPACT_ROWS * self.tile_bytes() + VEC_PTR_SMEM
        } else {
            LEGACY_SMEM
        }
    }

    fn grid(&self) -> (usize, usize) {
        let s = &self.s;
        if !self.vec {
            let across = if self.stage == 0 {
                s.row_bytes.div_ceil(256).max(1)
            } else {
                s.row_bytes.div_ceil(LEGACY_THREADS).max(1)
            };
            return (across, 1);
        }
        if self.stage == 0 {
            (s.row_bytes.div_ceil(self.tile_bytes()).max(1), 1)
        } else {
            (
                s.row_bytes.div_ceil(512).max(1),
                s.rows.div_ceil(self.warps as usize).max(1),
            )
        }
    }
}

fn compact_accepts(k: &CudaKvCompact, input: usize, form: &dyn Stored) -> bool {
    match (k.stage, input) {
        (0, 3) | (1, 2) | (2, 3) => form.name() == k.s.kept_form.name(),
        (2, 2) => form.name() == F32_FORM.name(),
        _ => !form.narrow(),
    }
}

fn compact_emits(k: &CudaKvCompact, form: &dyn Stored) -> bool {
    if k.stage == 1 {
        form.name() == F32_FORM.name()
    } else {
        !form.narrow()
    }
}

fn compact_load(k: &CudaKvCompact, _: usize) -> Option<Load> {
    let s = &k.s;
    let bytes = (s.rows * s.row_bytes) as f64;
    let (across, down) = k.grid();
    let threads = k.threads();
    let trips = if k.vec && k.stage != 0 {
        1.0
    } else {
        s.rows as f64
    };
    Some(Load {
        threads: across * down * threads,
        group: threads,
        trips,
        reads: vec![bytes],
        written: bytes,
        flight: 256.0,
        ..Load::default()
    })
}

fn compact_launches(k: &CudaKvCompact, step: &Step) -> Vec<Launch> {
    let s = &k.s;
    let table = step
        .kept_for(s.kept, !s.sparse)
        .unwrap_or_else(|| step.read(0));
    let mut args = match k.stage {
        1 => vec![
            step.read(0),
            step.read(1),
            step.read(2),
            Arg::KeptHost(step.reads[2]),
            step.out(),
        ],
        _ => vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            Arg::KeptHost(step.reads[3]),
            step.out(),
        ],
    };
    args.extend([
        Arg::count(s.rows),
        Arg::count(s.context),
        Arg::count(s.row_bytes),
        table,
        Arg::count(page_shift(s.kept)),
    ]);
    let (across, down) = k.grid();
    let shape = Shape::Grid {
        across,
        down,
        threads: k.threads(),
    };
    vec![Launch { args, shape }]
}

fn check_kv_compact(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let m = match_compact(tree, at, true)?;
    let tune = CompactTune::at(
        &tree.knobs,
        Target {
            rows: m.spec.rows as u64,
            chip: &tree.chip,
        },
    );
    let vec = tune.vec() != 0;
    let tile_shift = tune.tile_shift() as u8;
    let warps = tune.warps() as u8;
    Some(Ok(compact_drafts(m, |s, stage| CudaKvCompact {
        s,
        stage,
        vec,
        tile_shift,
        warps,
    })))
}

cuda_rule!("cuda_kv_compact", check = check_kv_compact);
