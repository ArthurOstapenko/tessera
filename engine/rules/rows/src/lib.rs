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
mod steer;

pub use norm::rms_norm::RmsNorm;
pub use norm::{RowCfg, slice_under};

pub(crate) use tessera_lower::form::{WIDE, io_name};
pub(crate) use tessera_lower::plan_target;

use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::module::Target;
use tessera_lower::sites::Stage;
use tessera_lower::{Knobs, Load, Ops, Tree};

/// Coerces input and output forms to supported plain/writable float forms.
pub(crate) fn io_pair(
    in_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
) -> (&'static dyn Stored, &'static dyn Stored) {
    (plain(in_form), writable(out_form))
}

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

/// One row stage's rule, from a closure on its site.
macro_rules! stage_rule {
    ($name:literal, $kernel:expr) => {
        $crate::stage_rule!($name, $kernel, |site| site.reads());
    };
    ($name:literal, knobs: $kernel:expr) => {
        $crate::stage_rule!($name, tree: |tree, _, site| $crate::at_stage(tree, site, $kernel));
    };
    ($name:literal, tree: $kernel:expr) => {
        fn propose(
            tree: &tessera_lower::Tree,
            at: tessera_lower::T,
        ) -> Option<Vec<tessera_lower::Draft>> {
            let site: tessera_lower::sites::Stage = tree.site(at)?;
            let kernel = ($kernel)(tree, at, &site)?;
            Some(vec![tessera_lower::Draft::new(
                kernel,
                tree.node(at).args.clone(),
                site.len,
            )])
        }

        tessera_lower::rule!($name, propose);
    };
    // The third closure gives the reads, else the site's.
    ($name:literal, $kernel:expr, $reads:expr) => {
        fn propose(
            tree: &tessera_lower::Tree,
            at: tessera_lower::T,
        ) -> Option<Vec<tessera_lower::Draft>> {
            let site: tessera_lower::sites::Stage = tree.site(at)?;
            let kernel = $crate::at_site(&site, $kernel)?;
            let reads = $crate::at_site(&site, $reads);
            Some(vec![tessera_lower::Draft::new(kernel, reads, site.len)])
        }

        tessera_lower::rule!($name, propose);
    };
}

pub(crate) use stage_rule;

/// `f` at `site`, typing the closure `stage_rule!` is given.
pub(crate) fn at_site<R>(site: &Stage, f: impl FnOnce(&Stage) -> R) -> R {
    f(site)
}

/// Types `f` for stage `site`, `knobs`, and target.
pub(crate) fn at_stage<R>(
    tree: &Tree,
    site: &Stage,
    f: impl FnOnce(&Stage, &Knobs, Target<'_>) -> R,
) -> R {
    let target = plan_target(tree, site.len / site.width.max(1));
    f(site, &tree.knobs, target)
}
