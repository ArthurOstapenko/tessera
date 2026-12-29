//! Split-phase async one-shot ARX send and wait-reduce launchers.

use super::{
    Arx, LANES_RING_BIT, LANES_SINGLE_BIT, MAX_RANKS, THREADS, fp4_elems, fp4_send_fit, pipe_align,
    pipe_step, prefers_two_shot, send_fit, slot, sum_chunk, use_pipe_gather, use_single_cta,
    use_single_lane, wire_bytes, wire_elems,
};
use tessera_device::resident::Error;
use tessera_engine_comm::ArxLink;
use tessera_gpukit::device::{Device, DeviceBuffer};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_mem::DType;
use tessera_registry::progress::Step;
use tessera_run::{AddNorm, GatherOp, SliceOp, SplitSum, Sum};

const TWO_NORM_MAX_WIDTH: usize = 8192;
const ONE_PIECE_SLICE: usize = 256 << 10;
const TWO_NORM_PIECES: usize = 16;

/// Total ARX kernels compiled by `Arx::on`.
pub(crate) const fn kernel_count(split_phase: bool, fp4_ops: Option<u8>) -> u64 {
    let base = if split_phase { 99 } else { 53 };
    match fp4_ops {
        Some(ops) => {
            let split_extra = if split_phase {
                if ops >= 1 { 8 } else { 4 }
            } else {
                0
            };
            base + 2 * (ops as u64 + 1) + split_extra
        }
        None => base,
    }
}

/// Compiled pipelined FP4/RFP4 ARX kernels (monolithic and split).
pub(super) struct Fp4Kernels<D: Device> {
    pub gr: [D::Kernel; 2],
    pub rs: Option<[D::Kernel; 2]>,
    pub two: Option<[D::Kernel; 2]>,
    pub gr_send: Option<[D::Kernel; 2]>,
    pub gr_wait: Option<[D::Kernel; 2]>,
    pub rs_send: Option<[D::Kernel; 2]>,
    pub rs_wait: Option<[D::Kernel; 2]>,
}

impl<D: Device> Fp4Kernels<D> {
    pub(super) fn compile(
        ctx: &D,
        text: &str,
        split_text: Option<&str>,
        ops: u8,
        step: &Step,
    ) -> Result<Self, Error> {
        let pair = |src: &str, b: &str| -> Result<[D::Kernel; 2], Error> {
            Ok([
                compile_one(ctx, src, &format!("tessera_arx_{b}_fp8"), step)?,
                compile_one(ctx, src, &format!("tessera_arx_{b}_bf16io_fp8"), step)?,
            ])
        };
        let rs_split = split_text.filter(|_| ops >= 1);
        Ok(Self {
            gr: pair(text, "gr")?,
            rs: (ops >= 1).then(|| pair(text, "rs")).transpose()?,
            two: (ops >= 2).then(|| pair(text, "two")).transpose()?,
            gr_send: split_text.map(|s| pair(s, "gr_send")).transpose()?,
            gr_wait: split_text.map(|s| pair(s, "gr_wait")).transpose()?,
            rs_send: rs_split.map(|s| pair(s, "rs_send")).transpose()?,
            rs_wait: rs_split.map(|s| pair(s, "rs_wait")).transpose()?,
        })
    }
}

pub(super) fn compile_tail<D: Device>(
    ctx: &D,
    text: &str,
    step: &Step,
) -> Result<[D::Kernel; 5], Error> {
    Ok([
        compile_one(ctx, text, "tessera_arx_allgather", step)?,
        compile_one(ctx, text, "tessera_arx_allgather_bf16io", step)?,
        compile_one(ctx, text, "tessera_arx_allgather_uneven", step)?,
        compile_one(ctx, text, "tessera_arx_allgather_uneven_bf16io", step)?,
        compile_one(ctx, text, "tessera_arx_move_fwd", step)?,
    ])
}

pub(super) fn compile_one<D: Device>(
    ctx: &D,
    text: &str,
    entry: &str,
    step: &Step,
) -> Result<D::Kernel, Error> {
    let kernel = ctx.compile(text, entry)?;
    step.advance(1);
    Ok(kernel)
}

pub(super) fn compile_wired<D: Device>(
    ctx: &D,
    text: &str,
    base: &str,
    step: &Step,
) -> Result<[D::Kernel; 3], Error> {
    let k = |w: &str| compile_one(ctx, text, &format!("tessera_arx_{base}_{w}"), step);
    Ok([k("bf16")?, k("f32")?, k("fp8")?])
}

fn compile_pair<D: Device>(
    ctx: &D,
    text: &str,
    base: &str,
    step: &Step,
) -> Result<[[D::Kernel; 3]; 2], Error> {
    Ok([
        compile_wired(ctx, text, base, step)?,
        compile_wired(ctx, text, &format!("{base}_bf16io"), step)?,
    ])
}

/// Compiled one-shot, two-shot, and reduce-scatter fused add-norm ARX kernels.
pub(super) struct NormKernels<D: Device> {
    pub one: [[D::Kernel; 3]; 2],
    pub two: [[D::Kernel; 3]; 2],
    pub rs: [[D::Kernel; 3]; 2],
    pub scratch: Option<(DeviceBuffer<D>, usize)>,
    pub retired: Vec<DeviceBuffer<D>>,
}

impl<D: Device> NormKernels<D> {
    pub(super) fn compile(ctx: &D, text: &str, step: &Step) -> Result<Self, Error> {
        Ok(Self {
            one: compile_pair(ctx, text, "one_norm", step)?,
            two: compile_pair(ctx, text, "two_norm", step)?,
            rs: compile_pair(ctx, text, "rs_norm", step)?,
            scratch: None,
            retired: Vec::new(),
        })
    }
}

pub(crate) fn norm_flags(a: &AddNorm) -> u32 {
    u32::from(a.w_bf16)
        | (u32::from(a.resid_bf16) << 1)
        | (u32::from(a.out_bf16) << 2)
        | (u32::from(a.save_bf16) << 3)
        | (1 << 4)
        | (u32::from(a.ar_round_bf16) << 5)
        | (u32::from(a.plus_one) << 6)
}

/// True when `rows x width` fits two-shot add-norm.
pub(crate) fn can_two_norm(rows: usize, width: usize, wire: DType, ranks: usize) -> bool {
    let Some(len) = rows.checked_mul(width) else {
        return false;
    };
    if rows == 0
        || width == 0
        || width > TWO_NORM_MAX_WIDTH
        || !width.is_multiple_of(16)
        || !rows.is_multiple_of(ranks)
        || (wire == DType::Fp8 && !width.is_multiple_of(1024))
        || len > send_fit(wire, ranks)
    {
        return false;
    }
    let chunk_rows = rows / ranks;
    let slice = wire_bytes(wire, chunk_rows * width);
    slice <= ONE_PIECE_SLICE || chunk_rows.is_multiple_of(TWO_NORM_PIECES)
}

/// True when owned `rows x width` fits fused reduce-scatter add-norm.
pub(crate) fn can_rs_norm(rows: usize, width: usize, wire: DType, ranks: usize) -> bool {
    let Some(len) = rows.checked_mul(width) else {
        return false;
    };
    let Some(total) = len.checked_mul(ranks) else {
        return false;
    };
    if rows == 0
        || width == 0
        || ranks == 0
        || width > TWO_NORM_MAX_WIDTH
        || !width.is_multiple_of(16)
        || !matches!(wire, DType::F32 | DType::Bf16 | DType::Fp8)
        || total > send_fit(wire, ranks)
    {
        return false;
    }
    let slice = wire_bytes(wire, len);
    let single = slice <= ONE_PIECE_SLICE;
    let piece_rows = if single { rows } else { rows / TWO_NORM_PIECES };
    (single || rows.is_multiple_of(TWO_NORM_PIECES))
        && (wire != DType::Fp8 || (piece_rows * width).is_multiple_of(1024))
}

type WiredPair<'a, D> = (
    &'a [<D as Device>::Kernel; 3],
    &'a [<D as Device>::Kernel; 3],
);
type WiredFp4<'a, D> = Option<&'a [<D as Device>::Kernel; 2]>;

/// Compiled split-phase ARX send and wait kernels.
pub(super) struct SplitKernels<D: Device> {
    pub one_send: [D::Kernel; 3],
    pub one_send_bf16: [D::Kernel; 3],
    pub one_wait: [D::Kernel; 3],
    pub one_wait_bf16: [D::Kernel; 3],
    pub one_wait_norm: [D::Kernel; 3],
    pub one_wait_norm_bf16: [D::Kernel; 3],
    pub gr_send: [D::Kernel; 3],
    pub gr_send_bf16: [D::Kernel; 3],
    pub gr_wait: [D::Kernel; 3],
    pub gr_wait_bf16: [D::Kernel; 3],
    pub rs_send: [D::Kernel; 3],
    pub rs_send_bf16: [D::Kernel; 3],
    pub rs_wait: [D::Kernel; 3],
    pub rs_wait_bf16: [D::Kernel; 3],
    pub ag_send: D::Kernel,
    pub ag_send_bf16: D::Kernel,
    pub ag_wait: D::Kernel,
    pub ag_wait_bf16: D::Kernel,
}

impl<D: Device> SplitKernels<D> {
    pub(super) fn compile(ctx: &D, text: &str, step: &Step) -> Result<Self, Error> {
        Ok(Self {
            one_send: compile_wired(ctx, text, "one_send", step)?,
            one_send_bf16: compile_wired(ctx, text, "one_send_bf16io", step)?,
            one_wait: compile_wired(ctx, text, "one_wait", step)?,
            one_wait_bf16: compile_wired(ctx, text, "one_wait_bf16io", step)?,
            one_wait_norm: compile_wired(ctx, text, "one_wait_norm", step)?,
            one_wait_norm_bf16: compile_wired(ctx, text, "one_wait_norm_bf16io", step)?,
            gr_send: compile_wired(ctx, text, "gr_send", step)?,
            gr_send_bf16: compile_wired(ctx, text, "gr_send_bf16io", step)?,
            gr_wait: compile_wired(ctx, text, "gr_wait", step)?,
            gr_wait_bf16: compile_wired(ctx, text, "gr_wait_bf16io", step)?,
            rs_send: compile_wired(ctx, text, "rs_send", step)?,
            rs_send_bf16: compile_wired(ctx, text, "rs_send_bf16io", step)?,
            rs_wait: compile_wired(ctx, text, "rs_wait", step)?,
            rs_wait_bf16: compile_wired(ctx, text, "rs_wait_bf16io", step)?,
            ag_send: compile_one(ctx, text, "tessera_arx_ag_send", step)?,
            ag_send_bf16: compile_one(ctx, text, "tessera_arx_ag_send_bf16io", step)?,
            ag_wait: compile_one(ctx, text, "tessera_arx_ag_wait", step)?,
            ag_wait_bf16: compile_one(ctx, text, "tessera_arx_ag_wait_bf16io", step)?,
        })
    }
}

/// Splits `len` into balanced `align`-aligned chunks capped at `max_part`.
pub(crate) fn balanced_part(len: usize, max_part: usize, align: usize) -> usize {
    if len <= max_part || max_part == 0 || align == 0 {
        return max_part;
    }
    let chunks = len.div_ceil(max_part);
    len.div_ceil(chunks).next_multiple_of(align).min(max_part)
}

/// CTA grid size for one-shot fused add-norm.
pub(crate) fn one_norm_grid(wbytes: usize, single_cta_bytes: usize, rows: usize, cap: u32) -> u32 {
    if use_single_cta(wbytes, single_cta_bytes) {
        1
    } else {
        (rows as u32).clamp(1, cap)
    }
}

/// True when `len` on `wire` fits one-shot split sum.
pub(crate) fn can_split_sum(
    split_phase: bool,
    broken: bool,
    mesh: bool,
    ranks: usize,
    two_shot_bytes: usize,
    len: usize,
    wire: DType,
) -> bool {
    if !split_phase || broken || len == 0 || !matches!(wire, DType::F32 | DType::Bf16 | DType::Fp8)
    {
        return false;
    }
    let two_shot = mesh || ranks == 4;
    let (first, use_two) = sum_chunk(len, wire, ranks, two_shot, two_shot_bytes);
    !use_two && first == len && u32::try_from(len).is_ok()
}

/// Returns `max_part` for split `gather_rows` (`0` = one-shot).
pub(crate) fn split_gr_max_part(
    enabled: bool,
    mesh: bool,
    (rank, ranks): (usize, usize),
    pipe_gather_bytes: usize,
    fp4_mode: u8,
    op: SliceOp,
) -> Option<u32> {
    if !enabled
        || op.len == 0
        || op.start != rank.checked_mul(op.len)?
        || op.len.checked_mul(ranks) != Some(op.total)
        || !matches!(op.wire, DType::F32 | DType::Bf16 | DType::Fp8)
    {
        return None;
    }
    u32::try_from(op.len).ok()?;
    let part_align = pipe_align(op.wire);
    let aligned = (op.from & 15) == 0 && (op.to & 15) == 0;
    let pipelined = (mesh || ranks == 4)
        && aligned
        && op.len.is_multiple_of(part_align)
        && use_pipe_gather(op.wire, op.total, pipe_gather_bytes);
    if pipelined {
        let slot_elems = if fp4_mode > 0 && op.wire == DType::Fp8 {
            fp4_elems(ArxLink::SLOT_BYTES, fp4_mode)
        } else {
            wire_elems(op.wire, ArxLink::SLOT_BYTES)
        };
        let cap = (slot_elems / part_align) * part_align;
        if cap == 0 {
            return None;
        }
        let step = op.len.min(balanced_part(op.len, cap, part_align));
        if step == 0 || step > cap || !step.is_multiple_of(part_align) {
            return None;
        }
        return u32::try_from(step).ok();
    }
    let one_max = match op.wire {
        DType::Fp8 => wire_elems(op.wire, ArxLink::SLOT_BYTES - 4096),
        _ => wire_elems(op.wire, ArxLink::SLOT_BYTES),
    };
    (op.len <= one_max).then_some(0)
}

/// Returns `max_part` for split `reduce_scatter`.
pub(crate) fn split_rs_max_part(
    enabled: bool,
    mesh: bool,
    (rank, ranks): (usize, usize),
    fp4_mode: u8,
    op: SliceOp,
) -> Option<u32> {
    if !enabled
        || !(mesh || ranks == 4)
        || op.len == 0
        || (op.from & 15) != 0
        || (op.to & 15) != 0
        || op.start != rank.checked_mul(op.len)?
        || op.len.checked_mul(ranks) != Some(op.total)
        || !matches!(op.wire, DType::F32 | DType::Bf16 | DType::Fp8)
    {
        return None;
    }
    u32::try_from(op.len).ok()?;
    let part_align = pipe_align(op.wire);
    if !op.len.is_multiple_of(part_align) {
        return None;
    }
    let fit = if fp4_mode > 0 && op.wire == DType::Fp8 {
        fp4_send_fit(ranks, fp4_mode)
    } else {
        send_fit(op.wire, ranks)
    };
    let max_part = ((fit / ranks) / part_align) * part_align;
    let step = op.len.min(balanced_part(op.len, max_part, part_align));
    (step > 0).then(|| u32::try_from(step).ok()).flatten()
}

/// Resolved launch parameters for split `all_gather`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SplitAgCfg {
    pub rows: u32,
    pub step_rows: u32,
    pub cols: usize,
    pub max_bytes: usize,
    pub packed: [u64; 4],
    pub lane_flags: u32,
}

/// Resolves split `all_gather` chunking and wire flags.
pub(crate) fn split_ag_cfg(
    enabled: bool,
    mesh: bool,
    (rank, ranks): (usize, usize),
    single_lane_bytes: usize,
    op: GatherOp<'_>,
) -> Option<SplitAgCfg> {
    if !enabled
        || op.rows == 0
        || op.widths.len() != ranks
        || !(2..=MAX_RANKS).contains(&ranks)
        || op
            .widths
            .iter()
            .any(|&w| w == 0 || u32::try_from(w).is_err())
    {
        return None;
    }
    let rows_u32 = u32::try_from(op.rows).ok()?;
    let my_width = op.widths[rank];
    let cols = op
        .widths
        .iter()
        .try_fold(0usize, |a, &w| a.checked_add(w))?;
    if my_width.checked_mul(op.rows) != Some(op.part) || cols.checked_mul(op.rows) != Some(op.total)
    {
        return None;
    }
    let max_width = *op.widths.iter().max()?;
    let elem_bytes = if op.bf16 { 2 } else { 4 };
    if max_width.checked_mul(elem_bytes)? > ArxLink::SLOT_BYTES {
        return None;
    }
    let cap_rows = (ArxLink::SLOT_BYTES / elem_bytes / max_width).max(1);
    let step_rows = balanced_part(op.rows, cap_rows, 1).min(op.rows);
    let step_u32 = u32::try_from(step_rows).ok()?;
    let mut packed = [0u64; 4];
    for (r, &w) in op.widths.iter().enumerate() {
        packed[r / 2] |= (w as u64) << ((r % 2) * 32);
    }
    let max_bytes = step_rows.checked_mul(max_width)?.checked_mul(elem_bytes)?;
    let pad_ring = !mesh && op.widths.iter().any(|&w| w != my_width);
    let single = !pad_ring && step_rows >= op.rows && use_single_lane(max_bytes, single_lane_bytes);
    let ring_bit = if pad_ring { LANES_RING_BIT } else { 0 };
    let lane_flags = ring_bit | if single { LANES_SINGLE_BIT } else { 0 };
    Some(SplitAgCfg {
        rows: rows_u32,
        step_rows: step_u32,
        cols,
        max_bytes,
        packed,
        lane_flags,
    })
}

impl<D> Arx<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    fn is_direct_addr(&self, from: u64, bytes: usize, wire: DType, bf16: bool) -> bool {
        let identity = (bf16 && wire == DType::Bf16) || (!bf16 && wire == DType::F32);
        let db = self.mem.send + (2 * ArxLink::SEND_BYTES) as u64;
        let span = (ArxLink::DIRECT_SLOTS * ArxLink::DIRECT_SLOT_BYTES) as u64;
        let mask = (ArxLink::DIRECT_SLOT_BYTES - 1) as u64;
        self.direct_stage
            && identity
            && from >= db
            && from - db < span
            && ((from - db) & mask) == 0
            && bytes <= ArxLink::DIRECT_SLOT_BYTES
    }

    pub(super) fn supports_split(&self, len: usize, wire: DType) -> bool {
        self.split.is_some()
            && can_split_sum(
                self.split_phase,
                self.broken,
                self.mem.mesh,
                self.mem.ranks as usize,
                self.two_shot_bytes,
                len,
                wire,
            )
    }

    fn launch_wired(
        &self,
        pair: (&[<D as Device>::Kernel; 3], &[<D as Device>::Kernel; 3]),
        fp4: Option<&[<D as Device>::Kernel; 2]>,
        bf16: bool,
        wire: DType,
        grid: u32,
        args: &mut KernelArgs,
    ) -> Result<bool, Error> {
        let kernel = if wire == DType::Fp8
            && let Some(fp4) = fp4
        {
            &fp4[usize::from(bf16)]
        } else if bf16 {
            &pair.1[slot(wire)]
        } else {
            &pair.0[slot(wire)]
        };
        self.ctx.programmatic(self.pdl);
        self.ctx
            .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, args)?;
        Ok(true)
    }

    pub(super) fn launch_sum_send(&mut self, op: SplitSum) -> Result<bool, Error> {
        if !self.supports_split(op.len, op.wire) {
            return Ok(false);
        }
        let Some(sp) = self.split.as_ref() else {
            return Ok(false);
        };
        let elem_bytes = if op.bf16 { 2 } else { 4 };
        let total_bytes = op
            .len
            .checked_mul(elem_bytes)
            .ok_or_else(|| Error::Plan("arx split sum byte size overflow".into()))?;
        let n = u32::try_from(op.len).map_err(|_| Error::Plan("arx split sum too long".into()))?;
        let wbytes = wire_bytes(op.wire, op.len);
        let single = !self.direct_stage && use_single_lane(wbytes, self.single_lane_bytes);
        let lanes = if single {
            self.mem.lanes | LANES_SINGLE_BIT
        } else {
            self.mem.lanes
        };
        let direct = !single && self.is_direct_addr(op.from, total_bytes, op.wire, op.bf16);
        let cap = self
            .max_grid_cap
            .min((self.ctx.platform().units as u32).max(1));
        let grid = if direct || use_single_cta(wbytes, self.single_cta_bytes) {
            1
        } else {
            self.grid(n.div_ceil(pipe_step(op.wire)), cap)
        };
        let mut args = KernelArgs::new();
        args.u64(self.mem.send)
            .u64(self.mem.ctl)
            .device_ptr(self.state.device_ptr())
            .device_ptr(self.blocks.device_ptr())
            .u64(op.from)
            .u32(n)
            .u32(lanes);
        self.launch_wired(
            (&sp.one_send, &sp.one_send_bf16),
            None,
            op.bf16,
            op.wire,
            grid,
            &mut args,
        )
    }

    pub(super) fn launch_add_norm_inner(
        &mut self,
        a: AddNorm,
        wait_only: bool,
    ) -> Result<bool, Error> {
        let Some(len) = a.rows.checked_mul(a.width) else {
            return Ok(false);
        };
        let wbytes = wire_bytes(a.wire, len);
        let max_elems = match a.wire {
            DType::Fp8 => wire_elems(a.wire, ArxLink::SLOT_BYTES - 4096),
            _ => wire_elems(a.wire, ArxLink::SLOT_BYTES),
        };
        let ranks = self.mem.ranks as usize;
        let can_two = self.mem.mesh || ranks == 4;
        let want_two = can_two && prefers_two_shot(len, a.wire, ranks, self.two_shot_bytes);
        let use_two = want_two && !wait_only && can_two_norm(a.rows, a.width, a.wire, ranks);
        let fits = !self.broken
            && a.rows > 0
            && a.width > 0
            && a.width.is_multiple_of(16)
            && u32::try_from(len).is_ok()
            && (use_two || (!want_two && len <= max_elems));
        if !fits {
            return Ok(false);
        }
        let io = usize::from(a.io_bf16);
        let kernel = match (use_two, wait_only, a.io_bf16) {
            (true, _, _) => &self.norm.two[io][slot(a.wire)],
            (false, false, _) => &self.norm.one[io][slot(a.wire)],
            (false, true, true) => match self.split.as_ref() {
                Some(sp) => &sp.one_wait_norm_bf16[slot(a.wire)],
                None => return Ok(false),
            },
            (false, true, false) => match self.split.as_ref() {
                Some(sp) => &sp.one_wait_norm[slot(a.wire)],
                None => return Ok(false),
            },
        };
        let single =
            !use_two && !self.direct_stage && use_single_lane(wbytes, self.single_lane_bytes);
        let lanes = if single {
            self.mem.lanes | LANES_SINGLE_BIT
        } else {
            self.mem.lanes
        };
        let mut args = self.base_args();
        args.u64(a.from)
            .u64(a.resid)
            .u64(a.weight)
            .u64(a.out)
            .u64(a.save.unwrap_or(0))
            .u32(a.rows as u32)
            .u32(a.width as u32)
            .u32(a.eps.to_bits())
            .u32(norm_flags(&a));
        self.finish_args_with(&mut args, lanes);
        let grid = if use_two {
            self.grid((len as u32).div_ceil(pipe_step(a.wire)), self.max_grid_cap)
        } else {
            let cap = (self.ctx.platform().units as u32).max(1);
            let want = one_norm_grid(wbytes, self.single_cta_bytes, a.rows, cap);
            self.grid(want, cap)
        };
        self.ctx.programmatic(self.pdl);
        self.ctx
            .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?;
        Ok(true)
    }

    pub(super) fn launch_sum_wait(&mut self, op: SplitSum) -> Result<bool, Error> {
        if !self.supports_split(op.len, op.wire) {
            return Ok(false);
        }
        self.launch_sum_dispatch(op, false, true)?;
        Ok(true)
    }

    pub(super) fn prep_rs_scratch_inner(&mut self, bytes: usize) -> Result<(), Error> {
        if !self.mem.mesh || self.broken || bytes == 0 {
            return Ok(());
        }
        if self.norm.scratch.as_ref().is_some_and(|(_, n)| *n >= bytes) {
            return Ok(());
        }
        let buf = DeviceBuffer::alloc(&self.ctx, bytes)?;
        if let Some((old, _)) = self.norm.scratch.replace((buf, bytes)) {
            self.norm.retired.push(old);
        }
        Ok(())
    }

    pub(super) fn rs_scratch_ptr(&self, bytes: usize) -> Option<u64> {
        if !self.mem.mesh || self.broken || bytes == 0 {
            return None;
        }
        self.norm
            .scratch
            .as_ref()
            .filter(|(_, n)| *n >= bytes)
            .map(|(b, _)| b.device_ptr())
    }

    pub(super) fn reclaim_scratch_inner(&mut self) -> Result<(), Error> {
        if !self.norm.retired.is_empty() {
            self.ctx.finish()?;
            self.norm.retired.clear();
        }
        Ok(())
    }

    pub(super) fn supports_rs_norm(&self, rows: usize, width: usize, wire: DType) -> bool {
        !self.broken
            && self.mem.mesh
            && self.carries(wire)
            && rows
                .checked_mul(width)
                .is_some_and(|len| u32::try_from(len).is_ok())
            && can_rs_norm(rows, width, wire, self.mem.ranks as usize)
    }

    pub(super) fn launch_rs_add_norm(&mut self, a: AddNorm) -> Result<bool, Error> {
        if (a.from & 15) != 0 || !self.supports_rs_norm(a.rows, a.width, a.wire) {
            return Ok(false);
        }
        let kernel = &self.norm.rs[usize::from(a.io_bf16)][slot(a.wire)];
        let mut args = self.base_args();
        args.u64(a.from)
            .u64(a.resid)
            .u64(a.weight)
            .u64(a.out)
            .u64(a.save.unwrap_or(0))
            .u32(a.rows as u32)
            .u32(a.width as u32)
            .u32(a.eps.to_bits())
            .u32(norm_flags(&a));
        self.finish_args_with(&mut args, self.mem.lanes);
        let elems = (a.rows * a.width * self.mem.ranks as usize) as u32;
        let grid = self.grid(elems.div_ceil(pipe_step(a.wire)), self.max_grid_cap);
        self.ctx.programmatic(self.pdl);
        self.ctx
            .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?;
        Ok(true)
    }

    pub(super) fn launch_wait_norm(&mut self, a: AddNorm) -> Result<bool, Error> {
        if !self.split_phase || self.split.is_none() {
            return Ok(false);
        }
        self.launch_add_norm_inner(a, true)
    }

    fn gr_max_part(&self, op: SliceOp) -> Option<u32> {
        let fp4_mode = if self.fp4.as_ref().is_some_and(|k| k.gr_send.is_some()) {
            self.wire_fp4
        } else {
            0
        };
        split_gr_max_part(
            self.split_phase && !self.broken && self.split.is_some(),
            self.mem.mesh,
            (self.mem.rank as usize, self.mem.ranks as usize),
            self.pipe_gather_bytes,
            fp4_mode,
            op,
        )
    }

    fn gr_launch_cfg(&self, op: SliceOp, max_part: u32) -> (u32, u32) {
        let ranks = self.mem.ranks as usize;
        let units = (self.ctx.platform().units as u32).max(1);
        if max_part == 0 {
            let wbytes = wire_bytes(op.wire, op.len);
            let single = use_single_lane(wbytes, self.single_lane_bytes);
            let lanes = if single {
                self.mem.lanes | LANES_SINGLE_BIT
            } else {
                self.mem.lanes
            };
            let grid = if use_single_cta(wbytes, self.single_cta_bytes) {
                1
            } else {
                let elems = (op.len * ranks) as u32;
                self.grid(
                    elems.div_ceil(pipe_step(op.wire)),
                    self.gather_max_grid.min(units),
                )
            };
            return (lanes, grid);
        }
        let elems = (op.len.min(max_part as usize) * ranks) as u32;
        let grid = self.grid(
            elems.div_ceil(pipe_step(op.wire)),
            self.max_grid_cap.min(units),
        );
        (self.mem.lanes, grid)
    }

    pub(super) fn supports_split_gr(&self, op: SliceOp) -> bool {
        self.gr_max_part(op).is_some()
    }

    fn launch_slice_send(
        &mut self,
        op: SliceOp,
        max_part: u32,
        is_gr: bool,
        (lanes, grid): (u32, u32),
    ) -> Result<bool, Error> {
        let Some(sp) = self.split.as_ref() else {
            return Ok(false);
        };
        let len =
            u32::try_from(op.len).map_err(|_| Error::Plan("arx split slice too long".into()))?;
        let mut args = KernelArgs::new();
        args.u64(self.mem.send)
            .u64(self.mem.ctl)
            .device_ptr(self.state.device_ptr())
            .device_ptr(self.blocks.device_ptr())
            .u64(op.from);
        if is_gr {
            args.u32(len).u32(max_part).u32(lanes);
        } else {
            args.u64(op.to)
                .u32(len)
                .u32(max_part)
                .u32(self.mem.rank)
                .u32(self.mem.ranks);
        }
        let (kernels, fp4) = self.slice_wired(sp, is_gr, max_part, true);
        self.launch_wired(kernels, fp4, op.bf16, op.wire, grid, &mut args)
    }

    fn slice_wired<'a>(
        &'a self,
        sp: &'a SplitKernels<D>,
        is_gr: bool,
        max_part: u32,
        send: bool,
    ) -> (WiredPair<'a, D>, WiredFp4<'a, D>) {
        let pair = match (is_gr, send) {
            (true, true) => (&sp.gr_send, &sp.gr_send_bf16),
            (true, false) => (&sp.gr_wait, &sp.gr_wait_bf16),
            (false, true) => (&sp.rs_send, &sp.rs_send_bf16),
            (false, false) => (&sp.rs_wait, &sp.rs_wait_bf16),
        };
        let fp4 = if is_gr {
            (max_part > 0)
                .then(|| {
                    self.fp4.as_ref().and_then(|k| {
                        if send {
                            k.gr_send.as_ref()
                        } else {
                            k.gr_wait.as_ref()
                        }
                    })
                })
                .flatten()
        } else {
            self.fp4.as_ref().and_then(|k| {
                if send {
                    k.rs_send.as_ref()
                } else {
                    k.rs_wait.as_ref()
                }
            })
        };
        (pair, fp4)
    }

    pub(super) fn launch_gr_send(&mut self, op: SliceOp) -> Result<bool, Error> {
        let Some(max_part) = self.gr_max_part(op) else {
            return Ok(false);
        };
        let cfg = self.gr_launch_cfg(op, max_part);
        self.launch_slice_send(op, max_part, true, cfg)
    }

    fn launch_slice_wait(
        &mut self,
        op: SliceOp,
        max_part: u32,
        is_gr: bool,
        (lanes, grid): (u32, u32),
    ) -> Result<bool, Error> {
        let Some(sp) = self.split.as_ref() else {
            return Ok(false);
        };
        let len =
            u32::try_from(op.len).map_err(|_| Error::Plan("arx split slice too long".into()))?;
        let mut args = self.base_args();
        args.u64(op.from).u64(op.to).u32(len);
        if is_gr {
            args.u32(len);
        }
        args.u32(max_part);
        self.finish_args_with(&mut args, lanes);
        let (kernels, fp4) = self.slice_wired(sp, is_gr, max_part, false);
        self.launch_wired(kernels, fp4, op.bf16, op.wire, grid, &mut args)
    }

    pub(super) fn launch_gr_wait(&mut self, op: SliceOp) -> Result<bool, Error> {
        let Some(max_part) = self.gr_max_part(op) else {
            return Ok(false);
        };
        let cfg = self.gr_launch_cfg(op, max_part);
        self.launch_slice_wait(op, max_part, true, cfg)
    }

    fn rs_max_part(&self, op: SliceOp) -> Option<u32> {
        let fp4_mode = if self.fp4.as_ref().is_some_and(|k| k.rs_send.is_some()) {
            self.wire_fp4
        } else {
            0
        };
        split_rs_max_part(
            self.split_phase && !self.broken && self.split.is_some(),
            self.mem.mesh,
            (self.mem.rank as usize, self.mem.ranks as usize),
            fp4_mode,
            op,
        )
    }

    fn rs_grid(&self, op: SliceOp, max_part: u32) -> u32 {
        let ranks = self.mem.ranks as usize;
        let units = (self.ctx.platform().units as u32).max(1);
        let elems = (op.len.min(max_part as usize) * ranks) as u32;
        self.grid(
            elems.div_ceil(pipe_step(op.wire)),
            self.max_grid_cap.min(units),
        )
    }

    pub(super) fn supports_split_rs(&self, op: SliceOp) -> bool {
        self.rs_max_part(op).is_some()
    }

    pub(super) fn launch_rs_send(&mut self, op: SliceOp) -> Result<bool, Error> {
        let Some(max_part) = self.rs_max_part(op) else {
            return Ok(false);
        };
        let cfg = (self.mem.lanes, self.rs_grid(op, max_part));
        self.launch_slice_send(op, max_part, false, cfg)
    }

    pub(super) fn launch_rs_wait(&mut self, op: SliceOp) -> Result<bool, Error> {
        let Some(max_part) = self.rs_max_part(op) else {
            return Ok(false);
        };
        let cfg = (self.mem.lanes, self.rs_grid(op, max_part));
        self.launch_slice_wait(op, max_part, false, cfg)
    }

    fn ag_cfg(&self, op: GatherOp<'_>) -> Option<SplitAgCfg> {
        split_ag_cfg(
            self.split_phase && !self.broken && self.split.is_some(),
            self.mem.mesh,
            (self.mem.rank as usize, self.mem.ranks as usize),
            self.single_lane_bytes,
            op,
        )
    }

    fn ag_grid(&self, cfg: SplitAgCfg, bf16: bool) -> u32 {
        if use_single_cta(cfg.max_bytes, self.single_cta_bytes) {
            return 1;
        }
        let units = (self.ctx.platform().units as u32).max(1);
        let vec_w = if bf16 { 8 } else { 4 };
        let want = (cfg.step_rows as usize * cfg.cols).div_ceil((THREADS * vec_w) as usize) as u32;
        self.grid(want, self.gather_max_grid.min(units))
    }

    pub(super) fn supports_split_ag(&self, op: GatherOp<'_>) -> bool {
        self.ag_cfg(op).is_some()
    }

    fn launch_ag_phase(&mut self, op: GatherOp<'_>, wait: bool) -> Result<bool, Error> {
        let (Some(cfg), Some(sp)) = (self.ag_cfg(op), self.split.as_ref()) else {
            return Ok(false);
        };
        let (grid, lanes) = (self.ag_grid(cfg, op.bf16), self.mem.lanes | cfg.lane_flags);
        let mut args = if wait {
            let mut a = self.base_args();
            a.u64(op.from).u64(op.to);
            a
        } else {
            let mut a = KernelArgs::new();
            a.u64(self.mem.send)
                .u64(self.mem.ctl)
                .device_ptr(self.state.device_ptr())
                .device_ptr(self.blocks.device_ptr())
                .u64(op.from);
            a
        };
        args.u32(cfg.rows).u32(cfg.step_rows);
        for p in cfg.packed {
            args.u64(p);
        }
        if wait {
            self.finish_args_with(&mut args, lanes);
        } else {
            args.u32(self.mem.rank).u32(self.mem.ranks).u32(lanes);
        }
        let kernel = match (wait, op.bf16) {
            (false, false) => &sp.ag_send,
            (false, true) => &sp.ag_send_bf16,
            (true, false) => &sp.ag_wait,
            (true, true) => &sp.ag_wait_bf16,
        };
        self.ctx.programmatic(self.pdl);
        self.ctx
            .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?;
        Ok(true)
    }

    pub(super) fn launch_ag_send(&mut self, op: GatherOp<'_>) -> Result<bool, Error> {
        self.launch_ag_phase(op, false)
    }

    pub(super) fn launch_ag_wait(&mut self, op: GatherOp<'_>) -> Result<bool, Error> {
        self.launch_ag_phase(op, true)
    }
}
