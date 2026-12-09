//! Tensor Core FP16 MMA kernel for `fp8_g128` matmul.

use tessera_cuda_linear::match_matmul;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_linear::io::{weight_x_accepts, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree, load_key,
};

const SRC: &str = include_str!("mma.cu");
const BLOCK_THREADS: usize = 128;
const TILE_COLS: usize = 32;

tessera_device::device_module!(
    cuda_text,
    cuda_source = Cuda("fp8_g128_mma.kernel", SRC, &[])
);

/// Four-warp K-split `m16n8k16` Tensor Core kernel for `fp8_g128`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fp8_g128_mma",
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS * 0.12,
    order = Order::PerConfig,
    needs = Needs {
        bf16_tile: true,
        ..needs(Backend::Cuda, self.smem_bytes(), BLOCK_THREADS)
    },
    accepts = weight_x_accepts(input, self.x_bf16, self.form, form),
    emits = x_accepts(self.y_bf16, form),
    source = self.source(),
    launches = Fp8G128Mma::build_launches,
    shape = self.grid(),
    load = Fp8G128Mma::cost_load,
    load_key = load_key((self.m, self.n, self.k, self.x_bf16, self.y_bf16)),
)]
struct Fp8G128Mma {
    m: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    form: &'static dyn Stored,
}

impl Fp8G128Mma {
    fn m_tiles(&self) -> usize {
        self.m.div_ceil(8)
    }

    fn smem_bytes(&self) -> usize {
        let mt = self.m_tiles();
        (16 * 132 + 4 * mt * 512 + 4 * mt * 8) * 4
    }

    fn grid(&self) -> Shape {
        Shape::Grid {
            across: self.n.div_ceil(TILE_COLS),
            down: 1,
            threads: BLOCK_THREADS,
        }
    }

    fn source(&self) -> Source {
        let entry = match self.m_tiles() {
            1 => "tessera_fp8_g128_mma8",
            _ => "tessera_fp8_g128_mma16",
        };
        cuda_source(entry, [])
    }

    fn build_launches(&self, step: &Step) -> Vec<Launch> {
        let flags = u32::from(self.x_bf16) | (u32::from(self.y_bf16) << 1);
        let mut call = Launch::plain(step, &[self.m, self.n, self.k], self.grid());
        call.args.push(Arg::value(&flags));
        vec![call]
    }

    fn cost_load(&self, _: usize) -> Option<Load> {
        let elem = |bf16| if bf16 { 2 } else { 4 };
        let mt = self.m_tiles();
        let ctas = self.n.div_ceil(TILE_COLS);
        let w_bytes = self.form.bytes(self.n * self.k) as f64;
        let x_bytes = (self.m * self.k * elem(self.x_bf16)) as f64;
        let y_bytes = (self.m * self.n * elem(self.y_bf16)) as f64;
        Some(Load {
            threads: ctas * BLOCK_THREADS,
            group: BLOCK_THREADS,
            trips: (self.k / 512) as f64,
            trip: Ops {
                float: (mt * 8) as f64,
                int: 24.0,
                loads: 1.0,
                width: 16.0,
                fresh: 1.0,
                bf16_flops: (mt * 2048) as f64,
                held: if mt == 1 { 109.0 } else { 127.0 },
                ..Ops::default()
            },
            reads: vec![w_bytes, x_bytes],
            written: y_bytes,
            flight: 512.0,
            group_bytes: self.smem_bytes() as f64,
        })
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = match_matmul(tree, at, "fp8_g128", 512)?;
    if !(5..=16).contains(&site.m) {
        return None;
    }
    Some(vec![Draft::new(
        Fp8G128Mma {
            m: site.m,
            n: site.n,
            k: site.k,
            x_bf16: site.x_bf16,
            y_bf16: site.y_bf16,
            form: site.form,
        },
        [site.x_t, site.w_t],
        site.m * site.n,
    )])
}

cuda_rule!("cuda_fp8_g128_mma", propose);
