//! Rows the device and host samplers share.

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
