//! Runs lowered plans on a live GPU.

mod device;
mod frame;
#[cfg(test)]
mod graphs_test;
mod kv;
#[cfg(test)]
mod kv_test;
mod lanes;
#[cfg(test)]
mod lanes_test;
mod mx4_kn;
mod paged;
#[cfg(test)]
mod paged_test;
mod rank;
#[cfg(test)]
mod router_lane_test;
#[cfg(test)]
mod runtime_test;
#[cfg(test)]
mod shelf_test;
mod tap_stage;
pub mod testing;
#[cfg(test)]
mod tiny_test;

pub(crate) type Grid<'a> = Option<&'a mut (dyn tessera_run::Sum + 'static)>;
pub(crate) fn pause_grid(sum: &mut Grid<'_>) -> Result<(), tessera_run::Error> {
    sum.as_deref_mut().map_or(Ok(()), tessera_run::Sum::pause)
}

/// `Default` without the `D: Default` bound that `derive` adds.
macro_rules! device_default {
    ($t:ident $(, $f:ident $(= $v:expr)?)* $(,)?) => {
        impl<D: tessera_gpukit::device::Device> Default for $t<D> {
            fn default() -> Self {
                Self { $($f: $crate::device_default!(@value $($v)?)),* }
            }
        }
    };
    (@value $v:expr) => { $v };
    (@value) => { Default::default() };
}
pub(crate) use device_default;

use tessera_engine_settings::Settings;
use tessera_gpukit::backend::dispatch;
use tessera_lower::Plan;
use tessera_run::RankRun;
use tessera_run::open::{GPU, Opened, Opener};
pub use tessera_run::{Run, open};

fn plain(plan: Plan, settings: &Settings) -> Opened<Box<dyn Run>> {
    dispatch(settings.gpu(), device::Open(plan, settings))
        .map_err(|device::Open(plan, _)| Box::new(plan))
}

fn ranked(plan: Plan, settings: &Settings) -> Opened<Box<dyn RankRun>> {
    dispatch(settings.gpu(), rank::OpenRank(plan, settings))
        .map_err(|rank::OpenRank(plan, _)| Box::new(plan))
}

tessera_registry::register!(
    [tessera_run::open::OPENERS]: Ordered(GPU)<Opener>,
    "gpu" => Opener { gpu: true, reads: true, plain, ranked: Some(ranked) }
);
