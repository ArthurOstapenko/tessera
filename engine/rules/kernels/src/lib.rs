//! Kernels and their lowering rules. Linking this crate registers them.

tessera_automod::dir!(
    "src",
    private,
    skip = [
        "argmax",
        "attn_res",
        "batched",
        "gate",
        "gate_down",
        "gate_mm",
        "mean",
        "neighbours",
        "rope",
        "route",
        "ssm"
    ]
);
pub mod argmax;
pub mod attn_res;
pub mod batched;
pub mod gate;
pub mod gate_down;
pub mod gate_mm;
pub mod mean;
pub mod neighbours;
pub mod rope;
pub mod route;
pub mod ssm;

// Linking this crate registers the view rules too.
use tessera_views as _;

pub use norm::rms_norm::RmsNorm;
pub use tessera_views::{BLOCK, spin, spin_inline, spin_pair, spin_pair_inline};

pub(crate) use tessera_lower::form::{WIDE, io_name, io_pair};
pub(crate) use tessera_lower::plan_target;
use tessera_lower::{Load, Ops};

/// Trips unrolled, so a lane keeps several loads in flight.
pub(crate) const AHEAD: u32 = 4;

/// A SIMD group per row. It reads each row twice.
pub(crate) fn per_lane_row(
    rows: usize,
    width: usize,
    lanes: usize,
    trip: Ops,
    shared: f64,
) -> Load {
    let all = 4.0 * (rows * width) as f64;
    Load {
        threads: rows * lanes,
        group: 256,
        trips: width.div_ceil(lanes * WIDE as usize) as f64,
        trip,
        reads: vec![2.0 * all, shared],
        written: all,
        flight: (4 * WIDE * AHEAD) as f64,
        ..Load::default()
    }
}

/// One thread per row of `width`, reading each row twice.
pub(crate) fn per_row(rows: usize, width: usize, trip: Ops, shared: f64) -> Load {
    let all = 4.0 * (rows * width) as f64;
    Load {
        threads: rows,
        group: 256,
        trips: width as f64,
        trip,
        reads: vec![2.0 * all, shared],
        written: all,
        flight: 4.0,
        ..Load::default()
    }
}
