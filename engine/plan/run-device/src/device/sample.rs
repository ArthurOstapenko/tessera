//! Draws and verify redraws from device logits.

use super::Runner;
use tessera_gpukit::Error as GpuError;
use tessera_gpukit::device::{Device, DeviceBuffer, cached_source};
use tessera_gpukit::launch::{KernelArgs, Launch, launch_grid};
use tessera_graph::DType;
use tessera_lower::Slot;
use tessera_mem::Backing;
use tessera_run::run::Run;
use tessera_run::{Drawn, Error, SampleRow, VerifyRow};

const SOURCE: &str = include_str!("sample.cu");
const ENTRY: &str = "sample_f32";
const VERIFY: &str = "verify_f32";
const THREADS: u32 = 256;

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// The device address of `slot`, if `len` F32 floats fit.
    fn sample_ptr(&self, slot: Slot, len: usize) -> Result<Option<u64>, Error> {
        self.check_ready()?;
        if len > slot.len {
            let short = tessera_gpukit::Error::Gpu("the logits slot is shorter than its rows");
            return Err(short.into());
        }
        let plain = slot.form.dtype() == DType::F32 && !slot.form.narrow();
        if !self.can_sample_rows() || !plain {
            return Ok(None);
        }
        Ok(Some(self.buffer(slot).device_ptr() + slot.at(0) as u64))
    }

    /// One draw per row, or `None` for the host.
    pub(super) fn draw_rows(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[SampleRow],
    ) -> Result<Option<Vec<u32>>, Error> {
        let Some(ptr) = self.sample_ptr(slot, rows.len() * vocab)? else {
            return Ok(None);
        };
        Ok(DeviceSampler::draw_in(
            &mut self.sampler,
            self.ctx,
            ptr,
            vocab,
            rows,
        )?)
    }

    /// Queues one draw per row into device pointer `dst`.
    pub(super) fn draw_rows_into(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[SampleRow],
        dst: u64,
        param_slot: (usize, usize),
    ) -> Result<bool, Error> {
        let Some(ptr) = self.sample_ptr(slot, rows.len() * vocab)? else {
            return Ok(false);
        };
        let ok = DeviceSampler::draw_into_in(
            &mut self.sampler,
            self.ctx,
            ptr,
            vocab,
            rows,
            dst,
            param_slot,
        )?;
        if ok && !rows.is_empty() {
            self.fence.mark(self.ctx, self.ctx.note_queued());
        }
        Ok(ok)
    }

    /// Each verify row's redraw, or `None` for the host.
    pub(super) fn verify_draws(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[VerifyRow],
    ) -> Result<Option<Vec<Drawn>>, Error> {
        let end = rows.iter().map(|r| r.row as usize + 1).max().unwrap_or(0);
        let Some(ptr) = self.sample_ptr(slot, end * vocab)? else {
            return Ok(None);
        };
        Ok(DeviceSampler::verify_in(
            &mut self.sampler,
            self.ctx,
            ptr,
            vocab,
            rows,
        )?)
    }
}

/// The kernel's row: `min_p` as the host's logarithm.
#[repr(C)]
#[derive(Clone, Copy)]
struct Param {
    temp: f32,
    top_p: f32,
    min_p_ln: f32,
    unit: f32,
    top_k: u32,
}

const _: () = assert!(std::mem::size_of::<Param>() == PARAM);

/// Bytes of the kernel's row, and of its verify row.
const PARAM: usize = 20;
const VERIFY_PARAM: usize = PARAM + 8;

impl Param {
    fn of(r: &SampleRow) -> Self {
        let min_p_ln = match r.min_p > 0.0 {
            true => r.min_p.ln(),
            false => f32::NEG_INFINITY,
        };
        Self {
            temp: r.temp,
            top_p: r.top_p,
            min_p_ln,
            unit: r.unit,
            top_k: r.top_k,
        }
    }

    /// The kernel's bytes of this row, as its `#[repr(C)]` layout.
    fn put(&self, out: &mut Vec<u8>) {
        for v in [self.temp, self.top_p, self.min_p_ln, self.unit] {
            out.extend(v.to_ne_bytes());
        }
        out.extend(self.top_k.to_ne_bytes());
    }
}

/// Cached sampling kernel and reusable parameter/output buffers.
pub struct DeviceSampler<D: Device> {
    kernel: D::Kernel,
    verify: Option<D::Kernel>,
    params: Option<DeviceBuffer<D>>,
    out: Option<DeviceBuffer<D>>,
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> DeviceSampler<D> {
    /// Whether the kernel's reductions and float steps hold here.
    pub fn supported(ctx: &D) -> bool {
        // Extra flags may flush or fuse the host's float steps.
        ctx.platform().limits.lanes == 32 && !tessera_gpukit::cache::flagged()
    }

    pub fn open() -> Result<Self, GpuError> {
        // A flagged kernel would stay in the shared cache.
        if tessera_gpukit::cache::flagged() {
            return Err(GpuError::Gpu("the sampler needs plain compiler flags"));
        }
        Ok(Self {
            kernel: cached_source::<D>(SOURCE, ENTRY)?,
            verify: None,
            params: None,
            out: None,
        })
    }

    fn alloc_io(ctx: &D, bytes: usize) -> Result<DeviceBuffer<D>, GpuError> {
        let size = bytes.max(4);
        match ctx.unified() {
            true => DeviceBuffer::pinned(ctx, size),
            false => DeviceBuffer::alloc(ctx, size),
        }
    }

    /// Draws with `slot`'s sampler, or `None` for the host.
    pub fn draw_in(
        slot: &mut Option<Option<Self>>,
        ctx: &D,
        logits_ptr: u64,
        vocab: usize,
        rows: &[SampleRow],
    ) -> Result<Option<Vec<u32>>, GpuError> {
        match Self::opened(slot, ctx, rows.iter()) {
            Some(sampler) => sampler.launch(ctx, logits_ptr, vocab, rows).map(Some),
            None => Ok(None),
        }
    }

    /// Queues draws into device pointer `dst_ptr` without host sync.
    pub fn draw_into_in(
        slot: &mut Option<Option<Self>>,
        ctx: &D,
        logits_ptr: u64,
        vocab: usize,
        rows: &[SampleRow],
        dst_ptr: u64,
        param_slot: (usize, usize),
    ) -> Result<bool, GpuError> {
        match Self::opened(slot, ctx, rows.iter()) {
            Some(sampler) => {
                sampler.launch_into(ctx, logits_ptr, vocab, rows, dst_ptr, param_slot)?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Verifies with `slot`'s sampler, or `None` for the host.
    pub fn verify_in(
        slot: &mut Option<Option<Self>>,
        ctx: &D,
        logits_ptr: u64,
        vocab: usize,
        rows: &[VerifyRow],
    ) -> Result<Option<Vec<Drawn>>, GpuError> {
        match Self::opened(slot, ctx, rows.iter().map(|r| &r.sample)) {
            Some(sampler) => sampler.verify(ctx, logits_ptr, vocab, rows).map(Some),
            None => Ok(None),
        }
    }

    /// `slot`'s sampler, if it opens and suits `rows`.
    fn opened<'a>(
        slot: &'a mut Option<Option<Self>>,
        ctx: &D,
        mut rows: impl Iterator<Item = &'a SampleRow>,
    ) -> Option<&'a mut Self> {
        // Infinite temperatures keep the host's meaning.
        if !Self::supported(ctx) || rows.any(|r| !r.temp.is_finite()) {
            return None;
        }
        let opened = slot.get_or_insert_with(|| {
            Self::open()
                .inspect_err(|e| eprintln!("tessera: sampling on the host: {e}"))
                .ok()
        });
        opened.as_mut()
    }

    /// Each row's redraw without its draft, from device F32 `logits_ptr`.
    pub fn verify(
        &mut self,
        ctx: &D,
        logits_ptr: u64,
        vocab: usize,
        rows: &[VerifyRow],
    ) -> Result<Vec<Drawn>, GpuError> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        Self::check(ctx, rows.iter().map(|r| &r.sample))?;
        let mut params = Vec::with_capacity(rows.len() * VERIFY_PARAM);
        for r in rows {
            Param::of(&r.sample).put(&mut params);
            params.extend([r.draft.to_ne_bytes(), r.row.to_ne_bytes()].concat());
        }
        if self.verify.is_none() {
            self.verify = Some(cached_source::<D>(SOURCE, VERIFY)?);
        }
        let raw = self.run(ctx, true, (logits_ptr, vocab), &params, size_of::<Drawn>())?;
        let at = |c: &[u8], i: usize| u64::from_le_bytes(c[i..i + 8].try_into().expect("8 bytes"));
        let drawn = raw.chunks(size_of::<Drawn>());
        Ok(drawn
            .map(|c| {
                Drawn::new(
                    u32::from_le_bytes([c[16], c[17], c[18], c[19]]),
                    at(c, 0),
                    at(c, 8),
                )
            })
            .collect())
    }

    /// Draws one token per row from device F32 `logits_ptr`.
    pub fn draw(
        &mut self,
        ctx: &D,
        logits_ptr: u64,
        vocab: usize,
        rows: &[SampleRow],
    ) -> Result<Vec<u32>, GpuError> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        Self::check(ctx, rows.iter())?;
        self.launch(ctx, logits_ptr, vocab, rows)
    }

    /// Fails unless this device and `rows` suit the kernel.
    fn check<'a>(ctx: &D, mut rows: impl Iterator<Item = &'a SampleRow>) -> Result<(), GpuError> {
        if !Self::supported(ctx) {
            return Err(GpuError::Gpu(
                "the sampler needs 32-lane waves and plain flags",
            ));
        }
        if rows.any(|r| !r.temp.is_finite()) {
            return Err(GpuError::Gpu("the sampler needs finite temperatures"));
        }
        Ok(())
    }

    /// `draw`, once the rows are known to suit the kernel.
    fn launch(
        &mut self,
        ctx: &D,
        logits_ptr: u64,
        vocab: usize,
        rows: &[SampleRow],
    ) -> Result<Vec<u32>, GpuError> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut params = Vec::with_capacity(rows.len() * PARAM);
        rows.iter().for_each(|r| Param::of(r).put(&mut params));
        let raw = self.run(ctx, false, (logits_ptr, vocab), &params, 4)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect())
    }

    /// Queues `sample_f32` into `dst_ptr` using parameter slot `param_slot`.
    fn launch_into(
        &mut self,
        ctx: &D,
        logits_ptr: u64,
        vocab: usize,
        rows: &[SampleRow],
        dst_ptr: u64,
        (slot_idx, total_slots): (usize, usize),
    ) -> Result<(), GpuError> {
        if rows.is_empty() {
            return Ok(());
        }
        let mut params = Vec::with_capacity(rows.len() * PARAM);
        rows.iter().for_each(|r| Param::of(r).put(&mut params));
        let pbytes = params.len();
        let total = total_slots.max(slot_idx + 1);
        let need = total * pbytes;
        if self.params.as_ref().is_none_or(|b| b.size() < need) {
            ctx.finish()?;
            self.params = Some(Self::alloc_io(ctx, need.next_power_of_two())?);
        }
        let off = slot_idx * pbytes;
        let pbuf = self.params.as_mut().expect("allocated above");
        if let Some(mapped) = pbuf.mapped_mut() {
            mapped[off..off + pbytes].copy_from_slice(&params);
        } else {
            pbuf.upload(off, &params)
                .map_err(|_| GpuError::Gpu("sampler params upload failed"))?;
        }
        let vocab_u32 = u32::try_from(vocab).expect("vocab fits in u32");
        let mut args = KernelArgs::new();
        args.device_ptr(logits_ptr)
            .device_ptr(pbuf.device_ptr() + off as u64)
            .device_ptr(dst_ptr)
            .bytes(&vocab_u32.to_ne_bytes());
        launch_grid(ctx, &self.kernel, rows.len(), 1, THREADS, 0, &mut args)
    }

    /// Launches a block per `pslice` row, reading `each` bytes each.
    fn run(
        &mut self,
        ctx: &D,
        verify: bool,
        (logits_ptr, vocab): (u64, usize),
        pslice: &[u8],
        each: usize,
    ) -> Result<Vec<u8>, GpuError> {
        let rows = pslice.len() / if verify { VERIFY_PARAM } else { PARAM };
        let (pbytes, obytes) = (pslice.len(), rows * each);
        if self.params.as_ref().is_none_or(|b| b.size() < pbytes) {
            self.params = Some(Self::alloc_io(ctx, pbytes.next_power_of_two())?);
        }
        if self.out.as_ref().is_none_or(|b| b.size() < obytes) {
            self.out = Some(Self::alloc_io(ctx, obytes.next_power_of_two())?);
        }
        let pbuf = self.params.as_mut().expect("allocated above");
        let obuf = self.out.as_ref().expect("allocated above");
        if let Some(mapped) = pbuf.mapped_mut() {
            mapped[..pbytes].copy_from_slice(pslice);
        } else {
            pbuf.write_bytes(pslice)?;
        }
        let vocab_u32 = u32::try_from(vocab).expect("vocab fits in u32");
        let mut args = KernelArgs::new();
        args.device_ptr(logits_ptr)
            .device_ptr(pbuf.device_ptr())
            .device_ptr(obuf.device_ptr())
            .bytes(&vocab_u32.to_ne_bytes());
        let kernel = match verify {
            true => self.verify.as_ref().expect("compiled by verify"),
            false => &self.kernel,
        };
        launch_grid(ctx, kernel, rows, 1, THREADS, 0, &mut args)?;
        ctx.finish()?;
        let mut raw = vec![0u8; obytes];
        if let Some(mapped) = obuf.mapped() {
            raw.copy_from_slice(&mapped[..obytes]);
        } else {
            obuf.read_bytes(&mut raw)?;
        }
        Ok(raw)
    }
}
