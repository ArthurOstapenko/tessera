//! The JSON form of one lowering case.

use serde::Deserialize;
use std::collections::BTreeMap;
use tessera_graph::DimName;
use tessera_lower::form::{Load, named};
use tessera_lower::{Backend, Compute, Device, Limits, Pins, Platform};
use tessera_run_device::testing::host;
use tessera_testkit::graphs::{
    AttnRes, Gate, GateBlend, GateDown, GdnAb, HcMix, HcPost, Hyper, Multi, Narrow, Near, NormGate,
    PickedRows, RmsMix, Route, SharedMlp, Swiglu, WideTopK, attn_res, gate_blend, gate_down,
    gdn_ab, hc_mix, hc_post, hyper, multi, narrow, near, norm_gate, picked_rows, resid_gate,
    rms_mix, route, shared_mlp, swiglu, wide_top_k,
};

/// One graph, its sizes, one device, one expected plan.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub name: String,
    pub graph: Graph,
    /// Dim name to size, for lowering and inputs.
    pub sizes: BTreeMap<String, u64>,
    pub platform: Target,
    pub pins: PinSet,
    pub compute: Compute,
    pub knobs: Vec<String>,
    pub gain: Gain,
    /// Noise offset and gain by weight path or `input:<port>`.
    pub spread: Vec<(String, f32, f32)>,
    pub want: Want,
    /// Parity bound. Required when the want picks a step.
    pub tol: Option<Tol>,
}

/// The scale of input noise and of weight noise.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gain {
    pub inputs: f32,
    pub weights: f32,
}

/// The larger of `abs` and `peak` times the reference peak.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tol {
    pub abs: f32,
    pub peak: f32,
}

/// A graph builder from `tessera_testkit::graphs` and its spec.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Graph {
    Gate(Gate),
    Multi(Multi),
    Swiglu(Swiglu),
    GdnAb(GdnAb),
    PickedRows(PickedRows),
    Near(Near),
    Hyper(Hyper),
    RmsMix(RmsMix),
    Route(Route),
    WideTopK(WideTopK),
    GateDown(GateDown),
    GateBlend(GateBlend),
    HcMix(HcMix),
    HcPost(HcPost),
    Narrow(Narrow),
    SharedMlp(SharedMlp),
    AttnRes(AttnRes),
    NormGate(NormGate),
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
    /// The hardware name. It picks a known chip cost model.
    pub name: String,
    pub units: usize,
    /// Bytes a second.
    pub bandwidth: f64,
    /// Replaces the base `lanes`.
    pub lanes: Option<usize>,
    /// Replaces the base `group_threads`.
    pub group_threads: Option<usize>,
    /// Replaces the base `group_bytes`.
    pub group_bytes: Option<usize>,
    /// The bf16 matrix tile, if the device has one.
    pub bf16_tile: Option<[usize; 3]>,
    /// The block-scaled mxfp8 tile, if the device has one.
    pub mxfp8_tile: Option<[usize; 3]>,
}

/// Forms of weights, activations and outputs, by name.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinSet {
    pub weights: String,
    /// A null keeps the device default.
    #[serde(deserialize_with = "Option::deserialize")]
    pub activations: Option<String>,
    pub outputs: String,
    /// Weight path patterns and their forms. The last match wins.
    pub named: Vec<(String, String)>,
}

/// The steps a plan must have, or a failure.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Want {
    /// A step with this kernel and fixed entry.
    Pick { kernel: String, entry: String },
    /// A step with this kernel name, of any source.
    Kernel(String),
    /// No kernel name or entry starts with this prefix.
    Decline(String),
    /// Lowering fails.
    Fails,
    /// Every one of these wants.
    All(Vec<Want>),
}

/// `spec` as text, with `fields` zeroed unless `sized`.
macro_rules! sizeless {
    ($spec:expr, $sized:expr, $($field:ident),+) => {{
        let mut spec = $spec.clone();
        if !$sized {
            $(spec.$field = 0;)+
        }
        format!("{spec:?}")
    }};
}

impl Graph {
    pub fn build(&self) -> tessera_graph::Graph {
        match self {
            Graph::Gate(spec) => resid_gate(spec),
            Graph::Multi(spec) => multi(spec),
            Graph::Swiglu(spec) => swiglu(spec),
            Graph::GdnAb(spec) => gdn_ab(spec),
            Graph::PickedRows(spec) => picked_rows(spec),
            Graph::Near(spec) => near(spec),
            Graph::Hyper(spec) => hyper(spec),
            Graph::RmsMix(spec) => rms_mix(spec),
            Graph::Route(spec) => route(spec),
            Graph::WideTopK(spec) => wide_top_k(spec),
            Graph::GateDown(spec) => gate_down(spec),
            Graph::GateBlend(spec) => gate_blend(spec),
            Graph::HcMix(spec) => hc_mix(spec),
            Graph::HcPost(spec) => hc_post(spec),
            Graph::Narrow(spec) => narrow(spec),
            Graph::SharedMlp(spec) => shared_mlp(spec),
            Graph::AttnRes(spec) => attn_res(spec),
            Graph::NormGate(spec) => norm_gate(spec),
        }
    }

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
            Graph::Multi(spec) => {
                let mut spec = spec.clone();
                if !sized {
                    (spec.k, spec.max_rows) = (0, 0);
                    spec.outputs.iter_mut().for_each(|p| p.n = 0);
                }
                format!("{spec:?}")
            }
            Graph::Swiglu(spec) => {
                let mut spec = spec.clone();
                if !sized {
                    (spec.k, spec.n, spec.max_rows) = (0, 0, 0);
                }
                format!("{spec:?}")
            }
            Graph::GdnAb(spec) => {
                let mut spec = spec.clone();
                if !sized {
                    (spec.k, spec.n, spec.max_rows) = (0, 0, 0);
                }
                format!("{spec:?}")
            }
            Graph::PickedRows(spec) => {
                let mut spec = spec.clone();
                if !sized {
                    (spec.k, spec.n, spec.max_rows) = (0, 0, 0);
                }
                format!("{spec:?}")
            }
            Graph::Near(spec) => {
                let mut spec = spec.clone();
                if !sized {
                    (spec.pixels, spec.width, spec.max_rows) = (0, 0, 0);
                }
                format!("{spec:?}")
            }
            Graph::Hyper(spec) => {
                let mut spec = spec.clone();
                if !sized {
                    (spec.rows, spec.hidden) = (0, 0);
                }
                format!("{spec:?}")
            }
            Graph::RmsMix(spec) => {
                let mut spec = spec.clone();
                if !sized {
                    (spec.width, spec.max_rows) = (0, 0);
                }
                format!("{spec:?}")
            }
            Graph::Route(spec) => sizeless!(spec, sized, width, top_k, max_rows),
            Graph::WideTopK(spec) => sizeless!(spec, sized, max_rows, max_width, top_k),
            Graph::GateDown(spec) => sizeless!(spec, sized, rank, max_rows),
            Graph::GateBlend(spec) => sizeless!(spec, sized, width, rank, max_rows),
            Graph::HcMix(spec) => sizeless!(spec, sized, hidden, rank, inject, max_rows),
            Graph::HcPost(spec) => sizeless!(spec, sized, hc, hidden, max_rows),
            Graph::Narrow(spec) => sizeless!(spec, sized, k, n, max_rows),
            Graph::SharedMlp(spec) => sizeless!(spec, sized, k, n, max_rows),
            Graph::AttnRes(spec) => sizeless!(spec, sized, prev, width, max_rows),
            Graph::NormGate(spec) => sizeless!(spec, sized, heads, width, max_rows),
        }
    }
}

/// The registered form called `name`.
pub fn form(name: &str) -> Result<&'static dyn Load, String> {
    named(name).ok_or_else(|| format!("no form named {name}"))
}

impl PinSet {
    pub fn pins(&self) -> Result<Pins, String> {
        let mut pins = Pins::all(form(&self.weights)?).outputs(form(&self.outputs)?);
        if let Some(act) = &self.activations {
            pins = pins.activations(form(act)?);
        }
        for (path, name) in &self.named {
            pins = pins.pin(path, form(name)?);
        }
        Ok(pins)
    }
}

impl Want {
    /// Whether parity has a step to run.
    pub fn picks(&self) -> bool {
        match self {
            Want::Pick { .. } | Want::Kernel(_) => true,
            Want::Decline(_) | Want::Fails => false,
            Want::All(all) => all.iter().any(Want::picks),
        }
    }
}

impl Tol {
    /// The bound for one reference output.
    pub fn bound(self, want: &[f32]) -> f32 {
        let mut peak = 0.0f32;
        for v in want {
            peak = peak.max(v.abs());
        }
        self.abs.max(self.peak * peak)
    }
}

impl Case {
    /// Offset and gain of `name`, else `gain`. Last match wins.
    pub fn spread_of(&self, name: &str, gain: f32) -> (f32, f32) {
        match self.spread.iter().rev().find(|(n, _, _)| n == name) {
            Some((_, offset, gain)) => (*offset, *gain),
            None => (0.0, gain),
        }
    }

    /// Whether a live device of `arch` is this case's chip.
    pub fn own_chip(&self, arch: &str) -> bool {
        match &self.platform {
            Target::Host => true,
            Target::Mock(m) => {
                let limits = [m.lanes, m.group_threads, m.group_bytes];
                m.arch == arch && limits.iter().all(Option::is_none)
            }
        }
    }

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

    /// Each size, keyed by its built-in dim name.
    pub fn dims(&self) -> Result<Vec<(DimName, u64)>, String> {
        let mut out = Vec::new();
        for (name, size) in &self.sizes {
            let dim = DimName::parse(name);
            if matches!(dim, DimName::Named(_)) {
                return Err(format!("no built-in dim named {name}"));
            }
            out.push((dim, *size));
        }
        Ok(out)
    }

    /// Adds the case's pins, compute and knobs to `base`.
    pub fn tune(&self, base: Device) -> Result<Device, String> {
        let mut dev = base.pinned(self.pins.pins()?).with_compute(self.compute);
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
        if let Some(lanes) = self.lanes {
            limits.lanes = lanes;
        }
        if let Some(threads) = self.group_threads {
            limits.group_threads = threads;
        }
        if let Some(bytes) = self.group_bytes {
            limits.group_bytes = bytes;
        }
        let mut plat = Platform::assumed(limits);
        plat.backend.clone_from(&self.backend);
        plat.arch.clone_from(&self.arch);
        plat.name.clone_from(&self.name);
        plat.units = self.units;
        plat.bandwidth = self.bandwidth;
        if let Some(row) = plat.row.as_mut() {
            row.bf16_tile = self.bf16_tile;
            row.mxfp8_tile = self.mxfp8_tile;
        }
        Ok(plat)
    }
}
