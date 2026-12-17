//! The inputs of one forward launch.

use crate::model::Handoff;
use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};
use tessera_engine_hooks::Error;
use tessera_interp::Tensor;

/// An input whose bytes never change, fed once per plan.
pub struct Resident {
    pub(crate) bytes: Bytes,
    pub(crate) shape: Vec<usize>,
    pub(crate) id: u64,
}

/// Where a resident input's bytes come from.
pub(crate) enum Bytes {
    Kept(Tensor),
    /// Built for each feed, then dropped.
    Made(Box<dyn Fn() -> Tensor + Send>),
}

pub(crate) static RESIDENT_IDS: AtomicU64 = AtomicU64::new(1);

/// A fixed input's id. Resident ids start at 1.
pub(crate) const FIXED: u64 = 0;

impl Resident {
    pub fn new(tensor: Tensor) -> Self {
        let shape = tensor.shape.clone();
        Self::with(Bytes::Kept(tensor), shape)
    }

    /// An input of `shape` that `make` builds for each feed.
    pub fn lazy(shape: Vec<usize>, make: impl Fn() -> Tensor + Send + 'static) -> Self {
        Self::with(Bytes::Made(Box::new(make)), shape)
    }

    fn with(bytes: Bytes, shape: Vec<usize>) -> Self {
        let id = RESIDENT_IDS.fetch_add(1, Ordering::Relaxed);
        Self { bytes, shape, id }
    }

    fn host(&self) -> Cow<'_, Tensor> {
        match &self.bytes {
            Bytes::Kept(t) => Cow::Borrowed(t),
            Bytes::Made(make) => Cow::Owned(make()),
        }
    }
}

/// One launch input.
#[derive(Clone, Copy)]
pub enum Input<'a> {
    /// Fed on every launch.
    Host(&'a Tensor),
    /// The same bytes on each launch, fed once per plan.
    Fixed(&'a Tensor),
    /// Fed when its slot does not hold it.
    Resident(&'a Resident),
    /// Another model's output, copied on the device if it can.
    Handoff(&'a Handoff<'a>),
    /// Device F32 `[rows, width]` matrix tail-padded to `[filled, width]`.
    DeviceRows {
        addr: u64,
        rows: usize,
        filled: usize,
        width: usize,
    },
}

impl<'a> Input<'a> {
    pub(crate) fn shape(self) -> Cow<'a, [usize]> {
        match self {
            Self::Host(t) | Self::Fixed(t) => Cow::Borrowed(&t.shape),
            Self::Resident(r) => Cow::Borrowed(&r.shape),
            Self::Handoff(h) => Cow::Borrowed(&h.shape),
            Self::DeviceRows { filled, width, .. } => Cow::Owned(vec![filled, width]),
        }
    }

    /// The input on the host.
    pub(crate) fn host(self) -> Result<Cow<'a, Tensor>, Error> {
        match self {
            Self::Host(t) | Self::Fixed(t) => Ok(Cow::Borrowed(t)),
            Self::Resident(r) => Ok(r.host()),
            Self::Handoff(h) => h.to_host().map(Cow::Owned),
            Self::DeviceRows { .. } => Err(tessera_run::Error::Unaddressed(0).into()),
        }
    }
}
