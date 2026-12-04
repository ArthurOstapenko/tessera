//! On-GPU top-k/top-p/min-p/temperature sampler for F32 logits.

use crate::Error;
use crate::device::{Device, DeviceBuffer, cached_source};
use crate::launch::{KernelArgs, Launch, launch_grid};
use tessera_mem::Backing;

const SOURCE: &str = include_str!("sample.cu");
const ENTRY: &str = "sample_f32";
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

const _: () = assert!(std::mem::size_of::<Param>() == 20);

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
}

/// Cached sampling kernel and reusable parameter/output buffers.
pub struct DeviceSampler<D: Device> {
    kernel: D::Kernel,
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
        // Infinite temperatures keep the host's meaning.
        if !Self::supported(ctx) || rows.iter().any(|r| !r.temp.is_finite()) {
            return Ok(None);
        }
        let opened = slot.get_or_insert_with(|| {
            Self::open()
                .inspect_err(|e| eprintln!("tessera: sampling on the host: {e}"))
                .ok()
        });
        match opened {
            Some(sampler) => sampler.launch(ctx, logits_ptr, vocab, rows).map(Some),
            None => Ok(None),
        }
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
        if !Self::supported(ctx) {
            return Err(Error::Gpu(
                "the sampler needs 32-lane waves and plain flags",
            ));
        }
        if rows.iter().any(|r| !r.temp.is_finite()) {
            return Err(Error::Gpu("the sampler needs finite temperatures"));
        }
        self.launch(ctx, logits_ptr, vocab, rows)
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
        let params: Vec<Param> = rows.iter().map(Param::of).collect();
        let pbytes = std::mem::size_of_val(params.as_slice());
        let obytes = rows.len() * std::mem::size_of::<u32>();
        if self.params.as_ref().is_none_or(|b| b.size() < pbytes) {
            self.params = Some(Self::alloc_io(ctx, pbytes.next_power_of_two())?);
        }
        if self.out.as_ref().is_none_or(|b| b.size() < obytes) {
            self.out = Some(Self::alloc_io(ctx, obytes.next_power_of_two())?);
        }
        let pbuf = self.params.as_mut().expect("allocated above");
        let obuf = self.out.as_ref().expect("allocated above");
        // SAFETY: `Param` is `#[repr(C)]` plain data without padding.
        let pslice = unsafe { std::slice::from_raw_parts(params.as_ptr().cast::<u8>(), pbytes) };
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
        launch_grid(ctx, &self.kernel, rows.len(), 1, THREADS, 0, &mut args)?;
        ctx.finish()?;
        let mut raw = vec![0u8; obytes];
        if let Some(mapped) = obuf.mapped() {
            raw.copy_from_slice(&mapped[..obytes]);
        } else {
            obuf.read_bytes(&mut raw)?;
        }
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect())
    }
}
