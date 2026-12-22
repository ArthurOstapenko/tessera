//! Helpers the kernel tests share.
#![allow(dead_code)]

use tessera_graph::{DimName, Graph};
use tessera_interp::Tensor;
use tessera_lower::{Device, Plan, Settings, lower};
use tessera_testkit::{Noise, fill};

/// Noise for each input of the first entry of `g`.
pub fn inputs(g: &Graph, sizes: &[(DimName, u64)], noise: &mut Noise) -> Vec<Tensor> {
    let ports = &g.entries[0].inputs;
    ports
        .iter()
        .map(|p| fill(g, &p.ty, sizes, noise).unwrap())
        .collect()
}

/// `g` at `sizes` on the guessed device of `settings`.
pub fn guessed(g: &Graph, sizes: &[(DimName, u64)], settings: &Settings) -> Plan {
    lower(g, 0, sizes, &Device::guess(settings)).unwrap()
}
