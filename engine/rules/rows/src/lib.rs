//! Row norm and reduction rules. Linking this crate registers them.

/// A static name: literals and one choice per `(flag) { arms }`.
#[macro_export]
macro_rules! flag_name {
    (@go [$($acc:literal)*] []) => { concat!($($acc),*) };
    (@go $acc:tt [$lit:literal $($rest:tt)*]) => {
        $crate::flag_name!(@push $acc $lit [$($rest)*])
    };
    (@go $acc:tt [$sel:tt $arms:tt $($rest:tt)*]) => {
        $crate::flag_name!(@seg $acc $sel $arms [$($rest)*])
    };
    (@seg $acc:tt ($sel:expr) { $($pat:pat => $s:literal),+ $(,)? } $rest:tt) => {
        match $sel { $($pat => $crate::flag_name!(@push $acc $s $rest),)+ }
    };
    (@push [$($acc:literal)*] $s:literal [$($rest:tt)*]) => {
        $crate::flag_name!(@go [$($acc)* $s] [$($rest)*])
    };
    ($($seg:tt)+) => { $crate::flag_name!(@go [] [$($seg)+]) };
}

mod by_sum;
mod l2_clip;
mod log_scale;
pub mod mean;
mod norm;
mod softmax;
mod softmax_lanes;

pub use norm::rms_norm::RmsNorm;
pub use norm::{RowCfg, slice_under};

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
