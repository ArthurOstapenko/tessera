//! Warp-specialized 2D TMA MXFP8 prefill kernel and helpers (128x128x128).

use super::{
    CudaMxfp8Mm, PrefillSite, check_bounds, mm_prefill_launches, pre_len, prefill_base_load,
    y_bytes,
};
use tessera_device::epilogue::{self, has_other};
use tessera_device::{Backend, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::Epi;
use tessera_linear::io::{epi_accepts, push_epi_reads, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Draft, Kernel, KernelRef, Load, Needs, Read, RowPlan, Shape, Source, load_key,
};

/// Dynamic shared memory bytes for `WsSmem` (2-stage BK=128 plus epilogue).
pub(crate) const SMEM_WS128: usize = 80_000;
pub(crate) const THREADS_WS128: usize = 288;
pub(crate) const WS128_SRC: &str = include_str!("ws128.cu");

tessera_device::device_module!(
    pub(crate) mxfp8_ws128_source,
    pub(crate) mxfp8_ws128_source_with = Cuda(
        "mxfp8_ws128.kernel",
        WS128_SRC,
        crate::PREFILL_UTIL
    )
);

/// Whether a planar `mxfp8p` prefill matmul can use WS128 TMA.
pub(crate) fn can_ws128(
    planar: bool,
    k: usize,
    m: usize,
    inline_x: bool,
    flat: u8,
    min_rows: usize,
) -> bool {
    planar && !inline_x && flat == 0 && k.is_multiple_of(512) && m >= min_rows
}

/// Persistent CTA grid covering `tiles` across `units` SMs.
pub(crate) fn ws128_grid(tiles: usize, units: usize) -> Shape {
    let ctas = if units > 0 { tiles.min(units) } else { tiles };
    Shape::grid((ctas.max(1), 1), THREADS_WS128)
}

pub(crate) fn mm_entry(k: &CudaMxfp8Mm) -> &'static str {
    let planar = k.form.name() == "mxfp8p";
    macro_rules! pick {
        ($s:literal) => {
            if planar {
                concat!("cuda_mxfp8p_", $s)
            } else {
                concat!("cuda_mxfp8_", $s)
            }
        };
    }
    match (k.big, k.inline_x, k.ks > 1, k.mode == 0) {
        (true, _, _, true) => pick!("256x128_plain"),
        (true, _, _, false) => pick!("256x128_epi"),
        (false, true, true, _) => pick!("128_in_sk"),
        (false, true, false, true) => pick!("128_in_plain"),
        (false, true, false, false) => pick!("128_in_epi"),
        (false, false, true, _) => pick!("128_sk"),
        (false, false, false, true) => pick!("128_plain"),
        (false, false, false, false) => pick!("128_epi"),
    }
}

pub(crate) fn single_entry(ks: usize, plain: bool) -> &'static str {
    match (ks > 1, plain) {
        (true, _) => "cuda_mxfp8p_ws128_sk",
        (false, true) => "cuda_mxfp8p_ws128_plain",
        (false, false) => "cuda_mxfp8p_ws128_epi",
    }
}

pub(crate) fn multi_entry(count: u8, ks: usize) -> &'static str {
    match (ks > 1, count) {
        (true, 2) => "cuda_mxfp8p_ws128_m2_sk",
        (true, 3) => "cuda_mxfp8p_ws128_m3_sk",
        (false, 2) => "cuda_mxfp8p_ws128_m2",
        (false, 3) => "cuda_mxfp8p_ws128_m3",
        _ => unreachable!("multi ws128 supports 2 or 3 outputs"),
    }
}

pub(super) fn ws_smem(stages: usize, plain_bf16: bool) -> usize {
    let rings = match stages {
        3 => 89_216,
        4 => 90_240,
        _ => return SMEM_WS128,
    };
    rings + if plain_bf16 { 4096 } else { 9216 }
}

pub(super) fn group_width(swiz: usize) -> usize {
    if swiz == 0 { 1024 } else { swiz * 128 }
}

pub(super) fn ws128_source(
    entry: &'static str,
    y_bf16: bool,
    o_bf16: bool,
    stages: usize,
    swiz: usize,
    band: usize,
) -> Source {
    let defs = [
        (stages > 2).then_some(("WS128_W_STAGES", stages)),
        (swiz > 0).then_some(("WS128_SWIZ", swiz)),
        (band > 0).then_some(("WS128_BAND", band)),
    ];
    mxfp8_ws128_source_with(
        entry,
        io_defs(defs.into_iter().flatten(), false, y_bf16, o_bf16),
    )
}

/// Warp-specialized 2D TMA planar MXFP8 prefill matmul (`128x128x128`).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.ks > 1 { "cuda_mm_mxfp8_128_sk" } else { "cuda_mm_mxfp8_128" },
    sizes = [self.m, self.n, self.k],
    work = (self.m as f64) * (self.n as f64) * (self.k as f64),
    accepts = match input {
        0 => form.name() == "f32",
        1 => form.name() == self.form.name(),
        _ => epi_accepts(self.mode, input, 2, self.o_bf16, form),
    },
    emits = x_accepts(self.y_bf16, form),
    needs = Needs {
        mxfp8_tile: true,
        dynamic_shared: self.smem(),
        ..needs(Backend::Cuda, 0, THREADS_WS128)
    },
    order = Order::PerConfig,
    source = ws128_source(single_entry(self.ks, self.mode == 0), self.y_bf16, self.o_bf16, self.ws_w_stages, self.ws_swiz, self.ws_band),
    launches = mm_prefill_launches(step, self.grid(), self.m, self.n, self.k, self.ks, self.mode),
    shape = self.grid(),
    load = ws_load,
    load_key = load_key((
        "ws128", self.units, self.m, self.n, self.k, self.ks, self.mode,
        [self.y_bf16, self.o_bf16], self.form.name(), self.ws_w_stages, self.ws_swiz, self.ws_band,
    )),
    row_plan = Some(RowPlan {
        rows: self.m,
        align: 128,
        min_rows: self.strip[0],
        row_reads: if self.ks == 1 && has_other(self.mode) && epilogue::per_out(self.mode) { 4 } else { 0 },
        packed_reads: 1,
        packed_writes: u16::from(self.ks > 1),
        stream_reads: 0,
        stream_writes: 0,
    }),
    slice_rows = self.slice(rows),
    unproven,
)]
pub(super) struct CudaMxfp8Ws128 {
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    strip: [usize; 2],
    mode: u32,
    y_bf16: bool,
    o_bf16: bool,
    form: &'static dyn Stored,
    units: usize,
    ws_min_rows: usize,
    ws_w_stages: usize,
    ws_swiz: usize,
    ws_band: usize,
    mm_blk: Option<u32>,
}

impl CudaMxfp8Ws128 {
    fn smem(self) -> usize {
        ws_smem(
            self.ws_w_stages,
            self.y_bf16 && self.ks == 1 && self.mode == 0,
        )
    }

    fn grid(self) -> Shape {
        ws128_grid(
            self.n.div_ceil(128) * self.m.div_ceil(128) * self.ks,
            self.units,
        )
    }

    fn slice(self, rows: usize) -> Option<(KernelRef, Vec<usize>)> {
        let ks = if self.ks > 1 {
            (self.ks * self.m.div_ceil(rows)).min(self.strip[1])
        } else {
            1
        };
        check_bounds(rows, self.n, self.k, ks)?;
        let kernel = if rows >= self.ws_min_rows {
            KernelRef::new(Self {
                m: rows,
                ks,
                ..self
            })
        } else {
            KernelRef::new(CudaMxfp8Mm {
                big: false,
                m: rows,
                n: self.n,
                k: self.k,
                ks,
                strip: self.strip,
                mode: self.mode,
                y_bf16: self.y_bf16,
                o_bf16: self.o_bf16,
                w_f32: false,
                inline_x: false,
                x_bf16: false,
                evict: None,
                form: self.form,
                min_blocks: self.mm_blk,
            })
        };
        Some((kernel, vec![ks * rows * self.n]))
    }
}

fn ws_load(k: &CudaMxfp8Ws128, _: usize) -> Option<Load> {
    let m_tiles = k.m.div_ceil(128);
    let groups = k.n.div_ceil(128) * k.ks * m_tiles;
    let y_elem = y_bytes(k.ks, k.y_bf16);
    let mut reads = vec![
        k.form.bytes(k.n * k.k) as f64,
        (4 * pre_len(k.m, k.k)) as f64,
    ];
    if k.ks == 1 && m_tiles > 1 {
        let width = group_width(k.ws_swiz);
        let w_grp = k.form.bytes(k.n.min(width) * k.k) as f64;
        reads.resize(reads.len() + k.n.div_ceil(width) * (m_tiles / 2), w_grp);
    }
    if k.ks == 1 {
        push_epi_reads(&mut reads, k.mode, k.o_bf16, k.m, k.n);
    }
    let stats = (
        (k.k / 128) as f64 / k.ks as f64,
        (y_elem * k.m * k.n) as f64,
        112.0,
        10_240.0 / (THREADS_WS128 as f64 * 16.0),
    );
    let mut load = prefill_base_load(groups, THREADS_WS128, reads, stats);
    load.group_bytes = k.smem() as f64;
    load.trip.fp8_flops = (2 * 128 * 128 * 128 / THREADS_WS128) as f64;
    Some(load)
}

/// Builds a WS128 TMA or fallback prefill matmul draft.
pub(super) fn mm_draft(
    s: &PrefillSite,
    big: bool,
    ks: usize,
    epi: Option<&Epi>,
    reads: impl IntoIterator<Item = Read>,
) -> Draft {
    let inline = !big && s.inline_x;
    let planar = s.b.form.name() == "mxfp8p";
    let use_ws = !big && s.tma_ws && can_ws128(planar, s.b.k, s.b.m, inline, 0, s.ws_min_rows);
    let len = ks * s.b.m * s.b.n;
    if use_ws {
        let k = CudaMxfp8Ws128 {
            m: s.b.m,
            n: s.b.n,
            k: s.b.k,
            ks,
            strip: s.strip,
            mode: epi.map_or(0, |e| e.mode),
            y_bf16: epi.is_some_and(|e| e.y_bf16),
            o_bf16: epi.is_some_and(|e| e.o_bf16),
            form: s.b.form,
            units: s.units,
            ws_min_rows: s.ws_min_rows,
            ws_w_stages: s.ws_w_stages,
            ws_swiz: s.ws_swiz,
            ws_band: s.ws_band,
            mm_blk: s.mm_blk,
        };
        return Draft::new(k, reads, len);
    }
    Draft::new(super::mm_kernel(s, big, ks, epi), reads, len)
}
