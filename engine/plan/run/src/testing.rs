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

/// Multi-layer map plan for sliced execution parity tests.
pub fn layered_plan(layers: usize, len: usize, scale: f32) -> Plan {
    use tessera_graph::Act;
    use tessera_lower::kernels::{Map, MapStage};
    use tessera_lower::{KernelRef, Output, Slot, Step};

    let bytes = len * 4;
    let mut plan = Plan {
        id: Plan::fresh(),
        buffers: vec![bytes, bytes * 2, bytes],
        zones: vec![0, 0, 0],
        inputs: vec![Slot::floats(0, len)],
        outputs: vec![Output {
            slot: Slot::floats(2, len),
            shape: vec![len],
        }],
        ..Plan::default()
    };
    let s_a = Slot::floats(1, len);
    let mut s_b = Slot::floats(1, len);
    s_b.offset = bytes;
    let mk = |site: &str, k: Map, reads: Vec<Slot>, write: Slot| Step {
        kernel: KernelRef::new(k),
        rule: "test",
        site: Some(site.to_owned()),
        reads,
        write,
        also: Vec::new(),
        covers: Vec::new(),
        zone: 0,
        lane: 0,
        table: None,
        index_table: None,
    };
    for l in 0..layers {
        let inp = if l == 0 { Slot::floats(0, len) } else { s_a };
        let out = if l + 1 == layers {
            Slot::floats(2, len)
        } else {
            s_a
        };
        plan.steps.push(mk(
            &format!("layer.{l}.attention@n0"),
            Map::plain(vec![MapStage::Scale(scale), MapStage::Act(Act::Silu)]),
            vec![inp],
            s_b,
        ));
        plan.steps.push(mk(
            &format!("layer.{l}.moe@n1"),
            Map::plain(vec![MapStage::Add]),
            vec![s_b, Slot::floats(0, len)],
            out,
        ));
    }
    plan
}
