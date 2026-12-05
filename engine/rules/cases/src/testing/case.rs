//! The JSON form of one lowering case.

use serde::Deserialize;
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Backend, Compute, Device, Limits, Pins, Platform};
use tessera_run_device::testing::host;
use tessera_testkit::graphs::{Gate, resid_gate};

/// One graph, one row count, one device, one expected pick.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub name: String,
    pub graph: Graph,
    pub rows: u64,
    pub platform: Target,
    pub pins: PinSet,
    pub compute: Compute,
    pub knobs: Vec<String>,
    pub want: Want,
    /// Parity bound. Required for a `pick`, absent for a `decline`.
    pub tol: Option<f32>,
}

/// A graph builder from `tessera_testkit::graphs` and its spec.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Graph {
    Gate(Gate),
}

/// The device the pick check lowers for.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Target {
    /// The host this test runs on.
    Host,
    Mock(Mock),
}

/// A GPU platform the pick check imitates.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mock {
    pub backend: String,
    pub arch: String,
    pub units: usize,
    /// Replaces the base `group_threads`.
    pub group_threads: Option<usize>,
    /// Replaces the base `group_bytes`.
    pub group_bytes: Option<usize>,
}

/// Named weight, activation and output forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinSet {
    F32,
    Bf16,
    /// F32 weights, bf16 activations and outputs.
    Bf16Act,
    Fp8,
}

/// A kernel entry to find, or a prefix to refuse.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Want {
    Pick { kernel: String, entry: String },
    Decline(String),
}

impl Graph {
    pub fn build(&self) -> tessera_graph::Graph {
        match self {
            Graph::Gate(spec) => resid_gate(spec),
        }
    }
}

impl Graph {
    /// The spec as text. `sized` keeps the widths and bounds.
    pub fn shape(&self, sized: bool) -> String {
        match self {
            Graph::Gate(spec) => {
                let mut spec = spec.clone();
                if !sized {
                    (spec.width, spec.max_rows) = (0, 0);
                }
                format!("{spec:?}")
            }
        }
    }
}

impl PinSet {
    pub fn pins(self) -> Pins {
        match self {
            PinSet::F32 => Pins::all(F32_FORM),
            PinSet::Bf16 => Pins::all(BF16_FORM)
                .activations(BF16_FORM)
                .outputs(BF16_FORM),
            PinSet::Bf16Act => Pins::all(F32_FORM)
                .activations(BF16_FORM)
                .outputs(BF16_FORM),
            PinSet::Fp8 => Pins::all(FP8_FORM).activations(FP8_FORM).outputs(FP8_FORM),
        }
    }
}

impl Case {
    /// The backend name parity runs on.
    pub fn backend(&self) -> &str {
        match &self.platform {
            Target::Host => "host",
            Target::Mock(m) => &m.backend,
        }
    }

    /// The arch name the dominance report groups by.
    pub fn arch(&self) -> &str {
        match &self.platform {
            Target::Host => "host",
            Target::Mock(m) => &m.arch,
        }
    }

    /// Adds the case's pins, compute and knobs to `base`.
    pub fn tune(&self, base: Device) -> Result<Device, String> {
        let mut dev = base.pinned(self.pins.pins()).with_compute(self.compute);
        for knob in &self.knobs {
            dev.knobs.parse(knob)?;
        }
        Ok(dev)
    }

    /// The device the pick check lowers for.
    pub fn mock(&self) -> Result<Device, String> {
        let base = match &self.platform {
            Target::Host => Device::guess(&host()),
            Target::Mock(m) => Device::default().on(m.platform()?),
        };
        self.tune(base)
    }
}

impl Mock {
    /// The shared GPU base, then this case's fields.
    pub fn platform(&self) -> Result<Platform, String> {
        if Backend::named(&self.backend).is_none() {
            return Err(format!("no backend named {}", self.backend));
        }
        let mut limits = Limits::assumed();
        limits.group_bytes = 48 * 1024;
        limits.dynamic_group_bytes = 99 * 1024;
        if let Some(threads) = self.group_threads {
            limits.group_threads = threads;
        }
        if let Some(bytes) = self.group_bytes {
            limits.group_bytes = bytes;
        }
        let mut plat = Platform::assumed(limits);
        plat.backend.clone_from(&self.backend);
        plat.arch.clone_from(&self.arch);
        plat.units = self.units;
        plat.bandwidth = 273e9;
        Ok(plat)
    }
}
