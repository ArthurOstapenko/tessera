//! Host settings and runners for tests.

use crate::{Error, Run};
use tessera_codegen::Precision;
use tessera_engine_settings::Settings;
use tessera_lower::Plan;

/// A host runner that runs every tree in lockstep.
pub fn lockstep(plan: Plan, settings: &Settings) -> Result<Box<dyn Run>, Error> {
    let (lanes, memory) = (settings.host_lanes, settings.memory);
    let runner = crate::cpu::Runner::new(plan, lanes, Precision::EXACT, memory, false)?;
    Ok(Box::new(runner))
}

/// Settings for plans on the host.
pub fn host() -> Settings {
    Settings::default()
}
