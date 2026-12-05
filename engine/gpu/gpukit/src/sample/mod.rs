//! On-GPU top-k/top-p/min-p/temperature sampler for F32 logits.

use crate::Error;
use crate::device::{Device, DeviceBuffer, cached_source};
use crate::launch::{KernelArgs, Launch, launch_grid};
use tessera_mem::Backing;

const SOURCE: &str = include_str!("sample.cu");
const ENTRY: &str = "sample_f32";
const VERIFY: &str = "verify_f32";
const THREADS: u32 = 256;

/// Per-row sampling settings for the device sampler.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleRow {
    pub temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub unit: f32,
    pub top_k: u32,
}

impl SampleRow {
    pub const fn new(temp: f32, top_p: f32, min_p: f32, unit: f32, top_k: u32) -> Self {
        Self {
            temp,
            top_p,
            min_p,
            unit,
            top_k,
        }
    }
}

/// A verify row: settings, draw unit, draft and logits row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerifyRow {
    pub sample: SampleRow,
    /// The draft the redraw leaves out, or `NO_DRAFT`.
    pub draft: u32,
    pub row: u32,
}

impl VerifyRow {
    pub const fn new(sample: SampleRow, draft: u32, row: u32) -> Self {
        Self { sample, draft, row }
    }
}

/// The draft of a row past the last draft.
pub const NO_DRAFT: u32 = u32::MAX;

/// One verify row's redraw, kept total and draft weight.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Drawn {
    pub total: u64,
    pub held: u64,
    pub id: u32,
    pad: u32,
}

impl Drawn {
    pub const fn new(id: u32, total: u64, held: u64) -> Self {
        Self {
            total,
            held,
            id,
            pad: 0,
        }
    }
}

const _: () = assert!(std::mem::size_of::<Drawn>() == 24);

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
        ctx.platform().limits.lanes == 32 && !crate::cache::flagged()
    }

    pub fn open() -> Result<Self, Error> {
        // A flagged kernel would stay in the shared cache.
        if crate::cache::flagged() {
            return Err(Error::Gpu("the sampler needs plain compiler flags"));
        }
        Ok(Self {
            kernel: cached_source::<D>(SOURCE, ENTRY)?,
            verify: None,
            params: None,
            out: None,
        })
    }

    fn alloc_io(ctx: &D, bytes: usize) -> Result<DeviceBuffer<D>, Error> {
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
    ) -> Result<Option<Vec<u32>>, Error> {
        match Self::opened(slot, ctx, rows.iter()) {
            Some(sampler) => sampler.launch(ctx, logits_ptr, vocab, rows).map(Some),
            None => Ok(None),
        }
    }

    /// Verifies with `slot`'s sampler, or `None` for the host.
    pub fn verify_in(
        slot: &mut Option<Option<Self>>,
        ctx: &D,
        logits_ptr: u64,
        vocab: usize,
        rows: &[VerifyRow],
    ) -> Result<Option<Vec<Drawn>>, Error> {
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
    ) -> Result<Vec<Drawn>, Error> {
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
    ) -> Result<Vec<u32>, Error> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        Self::check(ctx, rows.iter())?;
        self.launch(ctx, logits_ptr, vocab, rows)
    }

    /// Fails unless this device and `rows` suit the kernel.
    fn check<'a>(ctx: &D, mut rows: impl Iterator<Item = &'a SampleRow>) -> Result<(), Error> {
        if !Self::supported(ctx) {
            return Err(Error::Gpu(
                "the sampler needs 32-lane waves and plain flags",
            ));
        }
        if rows.any(|r| !r.temp.is_finite()) {
            return Err(Error::Gpu("the sampler needs finite temperatures"));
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
    ) -> Result<Vec<u32>, Error> {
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

    /// Launches a block per `pslice` row, reading `each` bytes each.
    fn run(
        &mut self,
        ctx: &D,
        verify: bool,
        (logits_ptr, vocab): (u64, usize),
        pslice: &[u8],
        each: usize,
    ) -> Result<Vec<u8>, Error> {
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
