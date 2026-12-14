//! Native CUDA Tensor-Core full attention for head_dim = 512.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Mask, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Attn, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree, load_key,
    sites,
};

const SRC: &str = include_str!("kernel.cu");
const BQ: usize = 64;
/// Padded smem row, in BF16 elements.
const ROW: usize = 512 + 8;
const THREADS: usize = 256;
const WARPS: usize = THREADS / 32;

// Off by default: a recipe turns it on with `enable=1`.
tessera_lower::knob_table! {
    kernel "cuda_flash_d512" as D512Tune;
    key_tiles = 2, knob 1..=2;
    enable = 0, knob 0..=1;
    raw_q = 0, knob 0..=1;
}

tessera_device::device_module!(
    flash_d512_source,
    flash_d512_source_with = Cuda("flash_d512.kernel", SRC, &[tessera_device::ATTN_XPRE])
);

/// CUDA BF16 Tensor-Core bidirectional attention for `head_dim = 512`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_flash_d512",
    sizes = self.attn.sizes(),
    work = self.attn.seqs * self.attn.heads * self.attn.queries * self.attn.seen() * 512,
    guess = GUESS * 0.2,
    accepts = d512_accepts,
    emits = d512_emits,
    needs = d512_needs(self),
    order = Order::PerConfig,
    source = d512_source(self),
    launches = d512_launches,
    load = d512_load,
    load_key = load_key((
        self.attn.seqs,
        self.attn.queries,
        self.attn.seen(),
        self.attn.heads,
        self.attn.kv_heads,
        self.y_bf16,
        self.key_tiles,
    )),
)]
struct FlashD512 {
    attn: Attn,
    scale: f32,
    y_bf16: bool,
    /// 16-key tiles per step.
    key_tiles: usize,
    /// Q enters QK as loaded, the scores take the scale.
    raw_q: bool,
}

impl FlashD512 {
    fn keys_per_step(&self) -> usize {
        16 * self.key_tiles
    }

    /// K and V stages with partial scores, or staged Q.
    fn smem(&self) -> usize {
        let bk = self.keys_per_step();
        let stages = 2 * bk * ROW * 2 + WARPS * 16 * bk * 4;
        stages.max(BQ * ROW * 2)
    }
}

fn d512_accepts(_: &FlashD512, input: usize, form: &dyn Stored) -> bool {
    input < 3 && form.name() == "bf16"
}

fn d512_emits(k: &FlashD512, form: &dyn Stored) -> bool {
    form.name() == if k.y_bf16 { "bf16" } else { "f32" }
}

fn d512_needs(k: &FlashD512) -> Needs {
    Needs {
        bf16_tile: true,
        dynamic_shared: k.smem(),
        ..needs(Backend::Cuda, 0, THREADS)
    }
}

fn d512_source(k: &FlashD512) -> Source {
    let mut defs = vec![("D512_KT", k.key_tiles)];
    if k.y_bf16 {
        defs.push(("D512_Y_BF16", 1));
    }
    if k.raw_q {
        defs.push(("D512_RAW_Q", 1));
    }
    flash_d512_source_with("cuda_flash_d512_k", defs)
}

fn d512_launches(k: &FlashD512, step: &Step) -> Vec<Launch> {
    let a = &k.attn;
    let shape = Shape::Grid {
        across: a.seqs * a.heads,
        down: a.queries.div_ceil(BQ),
        threads: THREADS,
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::value(&k.scale),
        Arg::count(a.seqs),
        Arg::count(a.queries),
        Arg::size(a.keys),
        Arg::count(a.heads),
        Arg::count(a.kv_heads),
    ];
    vec![Launch { args, shape }]
}

fn d512_load(k: &FlashD512, len: usize) -> Option<Load> {
    let a = &k.attn;
    let blocks = a.queries.div_ceil(BQ);
    let groups = a.seqs * a.heads * blocks;
    let seen = a.seen().max(1);
    let x_w = 2;
    let y_w = if k.y_bf16 { 2 } else { 4 };
    let q_bytes = (x_w * len) as f64;
    let k_bytes = (x_w * a.seqs * seen * a.kv_heads * 512 * blocks) as f64;
    let v_bytes = (x_w * a.seqs * seen * a.kv_heads * 512 * blocks) as f64;
    let mut load = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: seen.div_ceil(k.keys_per_step()) as f64,
        reads: vec![q_bytes, k_bytes, v_bytes],
        written: (y_w * len) as f64,
        flight: 1024.0,
        group_bytes: k.smem() as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn check(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    if D512Tune::of(&tree.knobs).enable() == 0 {
        return None;
    }
    let site: sites::Attend = tree.site(at)?;
    if site.packed.is_some() || site.rows.is_some() {
        return None;
    }
    let a = site.sizes;
    if a.width != 512 || a.mask != Mask::Bidirectional {
        return None;
    }
    if a.seqs == 0 || a.queries == 0 || a.seen() == 0 || a.kv_heads == 0 {
        return None;
    }
    // Sequences sit at the largest key stride.
    if a.keys.runtime() && a.seqs > 1 {
        return None;
    }
    if !a.heads.is_multiple_of(a.kv_heads) {
        return None;
    }
    // F32 inputs keep the generic flash numerics.
    if (site.q_form.name(), a.k_form.name(), a.v_form.name()) != ("bf16", "bf16", "bf16") {
        return None;
    }
    let y_bf16 = match a.out_form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    let target = Target {
        rows: a.queries as u64,
        chip: &tree.chip,
    };
    let tune = D512Tune::at(&tree.knobs, target);
    let kernel = FlashD512 {
        attn: a,
        scale: site.scale,
        y_bf16,
        key_tiles: tune.key_tiles(),
        raw_q: tune.raw_q() == 1,
    };
    if kernel.raw_q && (site.scale.is_nan() || site.scale <= 0.0) {
        return Some(Err("flash_d512 raw_q requires a positive scale".into()));
    }
    let draft = Draft::new(kernel, [site.q, site.k, site.v], site.out());
    Some(Ok(vec![draft]))
}

cuda_rule!("cuda_flash_d512", check = check);
