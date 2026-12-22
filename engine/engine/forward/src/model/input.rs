//! Launch inputs, and outputs that later launches read.

use super::{Executor, Left, Model, cut, extents, padded};
use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};
use tessera_engine_hooks::Error;
use tessera_interp::Tensor;
use tessera_lower::Slot;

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

/// Two packed matrices and leading zero rows.
pub(super) struct Tail<'a> {
    pub(super) pad: usize,
    pub(super) first: usize,
    pub(super) rest: Box<Handoff<'a>>,
    pub(super) id: u64,
}

/// Leading rows of one output that [`Model::launch`] left in place.
pub struct Handoff<'a> {
    pub(super) model: &'a Model,
    pub(super) tail: Option<Tail<'a>>,
    pub(super) at: usize,
    pub(crate) shape: Vec<usize>,
}

impl<'a> Handoff<'a> {
    /// Joins two F32 matrices, padding on the left.
    pub fn stack(mut self, rest: Self, pad: usize) -> Result<Self, Error> {
        if self.tail.is_some()
            || rest.tail.is_some()
            || self.shape.len() != 2
            || rest.shape.len() != 2
            || self.shape[1] != rest.shape[1]
            || !std::ptr::eq(self.model, rest.model)
        {
            return Err(Error::Rows);
        }
        let (first, most) = (self.shape[0], isize::MAX as usize / 4);
        let rows = (first.checked_add(rest.shape[0]))
            .and_then(|v| v.checked_add(pad))
            .filter(|r| r.checked_mul(self.shape[1]).is_some_and(|n| n <= most))
            .ok_or(Error::Rows)?;
        self.shape[0] = rows;
        self.tail = Some(Tail {
            pad,
            first,
            rest: Box::new(rest),
            id: RESIDENT_IDS.fetch_add(1, Ordering::Relaxed),
        });
        Ok(self)
    }

    /// The output's slot, address and device, if on a device.
    pub(super) fn device(&self) -> Option<(Slot, u64, String)> {
        let (Executor::Planned(p), Some(Left::Planned(layout))) =
            (&self.model.executor, &self.model.left)
        else {
            return None;
        };
        if layout.bucketed {
            let at = &self.model.graph.entries[layout.entry].outputs[self.at];
            let axes = &self.model.graph.nodes[at.node.0 as usize].ty.shape;
            let stored = extents(&self.model.graph, axes, &layout.planned);
            let real = extents(&self.model.graph, axes, &layout.sizes);
            let buckets = &self.model.buckets;
            // A padded inner or derived axis moves the rows.
            if stored[1..] != self.shape[1..] || padded(axes, &stored, &real, buckets).is_err() {
                return None;
            }
        }
        let slot = layout.plan.outputs[self.at].slot;
        Some((slot, p.runner.address(slot)?, p.runner.device()))
    }

    /// The rows on the host.
    pub fn to_host(&self) -> Result<Tensor, Error> {
        let m = self.model;
        if let Some(tail) = &self.tail {
            let a = m.handoff(self.at, tail.first)?.to_host()?;
            let b = tail.rest.to_host()?;
            let mut rows = Vec::new();
            rows.try_reserve_exact(self.shape[0] * self.shape[1])
                .map_err(|_| Error::Rows)?;
            rows.resize(tail.pad * self.shape[1], 0.);
            rows.extend_from_slice(a.floats().map_err(|_| Error::Rows)?);
            rows.extend_from_slice(b.floats().map_err(|_| Error::Rows)?);
            return Ok(Tensor::f32(self.shape.clone(), rows));
        }
        let full = match (&m.executor, &m.left) {
            (Executor::Planned(p), Some(Left::Planned(layout))) => {
                cut(p, &m.graph, layout, &m.buckets, self.at, &self.shape)?
            }
            (_, Some(Left::Host(_, outs))) => {
                let t = &outs[self.at];
                let row = t.len() / t.shape[0].max(1) * t.dtype().bytes();
                let bytes = &t.bytes()[..self.shape[0] * row];
                Tensor::from_bytes(self.shape.clone(), t.dtype(), bytes)
            }
            _ => unreachable!("a handoff needs a launch"),
        };
        Ok(full)
    }
}
