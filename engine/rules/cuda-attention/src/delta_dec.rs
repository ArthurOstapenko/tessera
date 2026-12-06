//! Coalesced 2-warp CUDA Gated DeltaNet decode rule.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, ByBackend, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Source,
    Step, T, Tree, sites,
};

const DEC_MAX_ROWS: usize = 16;
const DEC_FAST_THREADS: usize = 64;
const DEC_FAST_TILE_W: usize = 16;
const DEC_FAST_SMEM: usize = 1_280;
const MIN_SEQS_GATE: usize = 5;
const MIN_HEADS_GATE: usize = 8;

tessera_registry::knob_table! {
    kernel "cuda_delta_dec_fast";
    dec_max_rows = DEC_MAX_ROWS, knob 0..=16;
}

tessera_device::device_module!(
    delta_dec_text = Cuda("delta_dec.cu", include_str!("delta_dec.cu"), &[])
);

fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

fn dec_source(flags: u8) -> Source {
    let entry = if flags == 0 {
        "cuda_delta_dec128_fast"
    } else {
        "cuda_delta_dec128_fast_bf16"
    };
    Source::Fixed {
        text: ByBackend::from_fn(|_| delta_dec_text()),
        entry,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_delta_dec_fast",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = GUESS * 0.20,
    accepts = dec_accepts,
    emits = dec_emits,
    needs = dec_needs(),
    order = Order::PerConfig,
    source = dec_source(self.flags),
    launches = dec_launches,
    commit = dec_commit,
    no_spare,
)]
struct CudaDeltaDecFast {
    site: sites::Delta,
    keeping: Keeping,
    /// Per-tensor BF16 bitmask: bit0=q..bit4=rate, bit5=out.
    flags: u8,
}

impl CudaDeltaDecFast {
    fn bf16(&self, bit: u8) -> bool {
        (self.flags & (1u8 << bit)) != 0
    }
}

fn dec_needs() -> Needs {
    needs(Backend::Cuda, DEC_FAST_SMEM, DEC_FAST_THREADS)
}

fn dec_accepts(k: &CudaDeltaDecFast, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => form_bf16(form) == Some(k.bf16(input as u8)),
        5 | 6 => !form.narrow(),
        7 => form.name() == F32_FORM.name(),
        _ => false,
    }
}

fn dec_emits(k: &CudaDeltaDecFast, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(k.bf16(5))
}

fn dec_launches(k: &CudaDeltaDecFast, step: &Step) -> Vec<Launch> {
    let s = &k.site;
    let rows = k.keeping.rows(s.rows);
    let store_flags = usize::from(k.keeping != Keeping::Peeks) | (usize::from(k.flags) << 8);
    let blocks = s.seqs.min(rows.most()) * s.heads * (s.width / DEC_FAST_TILE_W);
    let tail = [
        step.out(),
        k.keeping.keep(step),
        Arg::value(&s.scale),
        Arg::count(s.seqs),
        Arg::count(s.heads),
        Arg::count(s.kv_heads),
        Arg::count(s.width),
        Arg::size(rows),
        Arg::count(store_flags),
    ];
    let args = (0..8).map(|i| step.read(i)).chain(tail).collect();
    let shape = Shape::Grid {
        across: blocks,
        down: 1,
        threads: DEC_FAST_THREADS,
    };
    vec![Launch { args, shape }]
}

fn dec_commit(k: &CudaDeltaDecFast) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaDeltaDecFast { keeping, ..*k })
}

fn check_grid_bounds(site: &sites::Delta) -> bool {
    let max_slots = site.seqs.min(site.rows.most());
    let j_tiles = site.width / DEC_FAST_TILE_W;
    let Some(blocks) = max_slots
        .checked_mul(site.heads)
        .and_then(|n| n.checked_mul(j_tiles))
    else {
        return false;
    };
    blocks > 0
        && blocks <= i32::MAX as usize
        && site.seqs <= i32::MAX as usize
        && site.heads <= u32::MAX as usize
        && site.width <= u32::MAX as usize
}

fn propose_dec_fast(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Delta = tree.site(at)?;
    if site.vector_decay
        || site.key_width != 128
        || site.width < DEC_FAST_TILE_W
        || !site.width.is_multiple_of(DEC_FAST_TILE_W)
        || site.kv_heads == 0
        || site.heads == 0
        || !site.heads.is_multiple_of(site.kv_heads)
        || site.seqs == 0
        || (site.seqs < MIN_SEQS_GATE && site.heads < MIN_HEADS_GATE)
    {
        return None;
    }
    let rows_most = site.rows.most();
    if rows_most == 0 || rows_most > DEC_MAX_ROWS || !check_grid_bounds(&site) {
        return None;
    }
    let target = Target {
        rows: rows_most as u64,
        chip: &tree.chip,
    };
    let dec_max = Tune::at(&tree.knobs, target).dec_max_rows();
    if dec_max > DEC_MAX_ROWS || rows_most > dec_max {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;
    let out_bf16 = form_bf16(tree.node(at).form)?;
    let mut flags = u8::from(out_bf16) << 5;
    for (i, r) in site.reads.into_iter().enumerate() {
        let bf16 = form_bf16(tree.node(r).form)?;
        flags |= u8::from(bf16) << i;
    }
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let kernel = CudaDeltaDecFast {
        site,
        keeping: tree.keeping(),
        flags,
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

cuda_rule!("cuda_delta_dec_fast", propose_dec_fast);
