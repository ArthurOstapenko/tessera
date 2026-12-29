//! Names, flags, weights and runs of the ReLU^2 decode tests.

use tessera_graph::Graph;
use tessera_interp::{Tensor, run};
use tessera_lower::form::Load;
use tessera_lower::{Arg, Plan, Settings, Weight};
use tessera_mem::trellis;
use tessera_rule_cases::testing::cuda::find_step;
use tessera_run::open;
use tessera_testkit::Noise;

pub const R2_DEC: &str = "picked_trellis_relu2_decode";
pub const R2_PF: &str = "picked_trellis_relu2_prefill";
pub const GRP: &str = "picked_trellis_r2_pf_group";
pub const UP: &str = "picked_trellis_r2_dec_up";
pub const DN: &str = "picked_trellis_r2_dec_down";
pub const PF_UP: &str = "picked_trellis_r2_pf_up";

pub fn step_flags(plan: &Plan, name: &str) -> u32 {
    match find_step(plan, name).launches()[0].args.last() {
        Some(Arg::Value(raw)) => u32::from_le_bytes(raw.as_slice().try_into().unwrap()),
        _ => panic!("expected flags arg on {name}"),
    }
}

pub fn pack_trellis(e: usize, k: usize, n: usize, k2: usize, r: &mut Noise) -> Vec<u8> {
    let raw: Vec<u8> = (0..(e * n * k * k2 / 16))
        .map(|_| (r.word() & 0xFF) as u8)
        .collect();
    trellis::packed(k, n, 0, &raw)
}

/// The device's output and the interpreter's, on unpacked weights.
pub fn run_pair(
    plan: Plan,
    settings: &Settings,
    g: &Graph,
    ref_w: &[Tensor],
    packed: [(usize, &'static dyn Load, &[u8]); 2],
    inputs: &[Tensor],
) -> (Vec<f32>, Vec<f32>) {
    let mut runner = open(plan, settings).unwrap();
    for (i, w) in ref_w.iter().enumerate() {
        match packed.iter().find(|&&(idx, _, _)| idx == i) {
            Some(&(_, f, b)) => runner.load_weight(i as u32, &Weight::Packed(f, b.to_vec())),
            None => runner.load(i as u32, w.view()),
        }
        .unwrap();
    }
    let vs: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let (got, want) = (runner.run(&vs).unwrap(), run(g, ref_w, 0, inputs).unwrap());
    let f = |v: Vec<Tensor>| v[0].floats().unwrap().to_vec();
    (f(got), f(want))
}
