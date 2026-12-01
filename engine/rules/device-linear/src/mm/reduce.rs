//! Split-K reduction kernel and shared matmul draft helper.

use super::linear_source_with;
use crate::epi::{has_bias2, has_other, rocm_o_bf16};
use crate::{Backend, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::io::{RocmSource, epi_accepts, push_epi_reads, rocm_needs, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T};

/// Deterministic split-K reduction and matmul epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.rocm.is_some() { "rocm_mm_reduce" } else { "fast_mm_reduce" },
    sizes = [self.m, self.n, self.ks],
    work = self.m * self.n * self.ks,
    accepts = mm_red_accepts,
    emits = mm_red_emits,
    needs = mm_red_needs(self.rocm.is_some()),
    order = Order::PerConfig,
    source = if let Some(src) = self.rocm.0 {
        tessera_lower::Source::rocm(src, "rocm_mm_reduce")
    } else {
        linear_source_with(
            "tessera_mm_reduce",
            io_defs(
                self.min_blocks.map(|v| ("MM_RED_BLK", v as usize)),
                false,
                self.y_bf16,
                self.o_bf16,
            ),
        )
    },
    launches = mm_red_launches,
    load = mm_red_load,
    load_key = tessera_lower::load_key((
        self.m,
        self.n,
        self.ks,
        self.mode,
        self.rocm.is_some(),
        self.min_blocks,
        self.y_bf16,
        self.o_bf16,
    )),
    unproven,
)]
pub(super) struct FastMmReduce {
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) ks: usize,
    pub(super) mode: u32,
    pub(super) rocm: RocmSource,
    pub(super) min_blocks: Option<u32>,
    pub(super) y_bf16: bool,
    pub(super) o_bf16: bool,
}

fn mm_red_accepts(r: &FastMmReduce, input: usize, form: &dyn Stored) -> bool {
    if input >= 1 {
        return epi_accepts(r.mode, input, 1, r.o_bf16, form);
    }
    form.name() == "f32"
}

fn mm_red_emits(r: &FastMmReduce, form: &dyn Stored) -> bool {
    x_accepts(r.y_bf16, form)
}

fn mm_red_needs(rocm: bool) -> Needs {
    if rocm {
        return rocm_needs(0, 256, false);
    }
    needs(Backend::Cuda, 0, 256)
}

fn mm_red_load(r: &FastMmReduce, _: usize) -> Option<Load> {
    let y_elem = if r.y_bf16 { 2 } else { 4 };
    let mut reads = vec![(4 * r.ks * r.m * r.n) as f64];
    push_epi_reads(&mut reads, r.mode, r.o_bf16, r.m, r.n);
    Some(Load {
        threads: (r.m * r.n).div_ceil(256) * 256,
        group: 256,
        trips: r.ks as f64,
        reads,
        written: (y_elem * r.m * r.n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn mm_red_launches(r: &FastMmReduce, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: (r.m * r.n).div_ceil(256),
        down: 1,
        threads: 256,
    };
    let other = if has_other(r.mode) {
        step.read(1)
    } else {
        step.read(0)
    };
    let bias = if has_bias2(r.mode) {
        step.read(2)
    } else {
        step.read(0)
    };
    let args = vec![
        step.read(0),
        other,
        bias,
        step.out(),
        Arg::count(r.m),
        Arg::count(r.n),
        Arg::count(r.ks),
        Arg::value(&r.mode),
    ];
    vec![Launch { args, shape }]
}

/// Drafts a matmul and, when split, its reduction.
pub fn mm_draft<K: Kernel + 'static>(
    mm: K,
    [m, n]: [usize; 2],
    [x, w]: [T; 2],
    ks: usize,
    mode: u32,
    [other, bias2]: [Option<T>; 2],
    rocm: RocmSource,
) -> Vec<Draft> {
    if ks > 1 {
        let red = FastMmReduce {
            m,
            n,
            ks,
            mode,
            rocm,
            min_blocks: None,
            y_bf16: false,
            o_bf16: rocm.is_some() && rocm_o_bf16(mode),
        };
        let red_reads = [Read::Draft(0)]
            .into_iter()
            .chain(other.map(Read::Node))
            .chain(bias2.map(Read::Node));
        return vec![
            Draft::new(mm, [x, w], ks * m * n),
            Draft::new(red, red_reads, m * n),
        ];
    }
    let reads = [x, w].into_iter().chain(other).chain(bias2);
    vec![Draft::new(mm, reads, m * n)]
}
