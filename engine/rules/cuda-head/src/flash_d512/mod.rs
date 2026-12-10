//! Native CUDA Tensor-Core full attention for head_dim = 512.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Mask, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Attn, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree, load_key,
    sites,
};

const SRC: &str = include_str!("kernel.cu");
const BQ: usize = 64;
const BK: usize = 16;
const THREADS: usize = 512;
const SMEM_BYTES: usize = (BQ * 512 + 2 * BK * 512) * 2;

tessera_device::device_module!(
    flash_d512_source,
    flash_d512_source_with = Cuda("flash_d512.kernel", SRC)
);

/// CUDA BF16/FP16 Tensor-Core bidirectional attention for `head_dim = 512`.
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
        self.x_bf16,
        self.y_bf16,
    )),
)]
struct FlashD512 {
    attn: Attn,
    scale: f32,
    x_bf16: bool,
    y_bf16: bool,
}

fn d512_accepts(k: &FlashD512, input: usize, form: &dyn Stored) -> bool {
    input < 3 && form.name() == if k.x_bf16 { "bf16" } else { "f32" }
}

fn d512_emits(k: &FlashD512, form: &dyn Stored) -> bool {
    form.name() == if k.y_bf16 { "bf16" } else { "f32" }
}

fn d512_needs(k: &FlashD512) -> Needs {
    Needs {
        fp16_tile: !k.x_bf16,
        bf16_tile: k.x_bf16,
        dynamic_shared: SMEM_BYTES,
        ..needs(Backend::Cuda, 0, THREADS)
    }
}

fn d512_source(k: &FlashD512) -> Source {
    flash_d512_source_with(
        "cuda_flash_d512_k",
        crate::bf16_defs("D512_X_BF16", k.x_bf16, "D512_Y_BF16", k.y_bf16),
    )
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
        Arg::count(a.seen()),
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
    let x_w = if k.x_bf16 { 2 } else { 4 };
    let y_w = if k.y_bf16 { 2 } else { 4 };
    let q_bytes = (x_w * len) as f64;
    let k_bytes = (x_w * a.seqs * seen * a.kv_heads * 512 * blocks) as f64;
    let v_bytes = (x_w * a.seqs * seen * a.kv_heads * 512 * blocks) as f64;
    let mut load = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: seen.div_ceil(BK) as f64,
        reads: vec![q_bytes, k_bytes, v_bytes],
        written: (y_w * len) as f64,
        flight: 1024.0,
        group_bytes: SMEM_BYTES as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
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
    if !a.heads.is_multiple_of(a.kv_heads) {
        return None;
    }
    let x_bf16 = match (site.q_form.name(), a.k_form.name(), a.v_form.name()) {
        ("f32", "f32", "f32") => false,
        ("bf16", "bf16", "bf16") => true,
        _ => return None,
    };
    let y_bf16 = match a.out_form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    let kernel = FlashD512 {
        attn: a,
        scale: site.scale,
        x_bf16,
        y_bf16,
    };
    Some(vec![Draft::new(
        kernel,
        [site.q, site.k, site.v],
        site.out(),
    )])
}

cuda_rule!("cuda_flash_d512", propose);
