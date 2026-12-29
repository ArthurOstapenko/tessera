//! Shared CUDA test platforms, runners, graphs and step helpers.
#![allow(dead_code)]

use tessera_graph::DimName::Rows;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::{Compute, Device, Pins, Plan, Settings};

pub use tessera_rule_cases::testing::linear::*;

/// The live device of `s` with `pins` and `compute`.
pub fn live_dev(s: &Settings, pins: Pins, compute: Compute) -> Device {
    Device::guess(s).pinned(pins).with_compute(compute)
}

/// True when the entry of a step starts with `pre`.
pub fn has_prefix(p: &Plan, pre: &str) -> bool {
    p.steps
        .iter()
        .any(|s| s.kernel.source().entry().starts_with(pre))
}

/// Parameters for a live CUDA `hc_down_inject` parity check.
pub struct HcDiCase {
    pub rule: &'static str,
    pub down_form: &'static dyn Stored,
    pub m: u64,
    pub dims: [u64; 3],
    pub inject_first: bool,
    pub bf16_io: bool,
    pub compute: Compute,
    pub check_spills: bool,
}

/// `hc_down_inject` pins: `act` I/O, BF16 weights, `down` form.
pub fn hc_di_pins(act: &'static dyn Stored, down: &'static dyn Stored) -> Pins {
    let mut pins = Pins::all(act);
    pins.weights = BF16_FORM;
    pins.pin("down", down)
}

/// Runs live CUDA parity for `hc_down_inject`.
pub fn run_hc_di_cuda(rng: &mut tessera_testkit::Noise, c: &HcDiCase) -> Option<String> {
    use tessera_interp::run;
    use tessera_lower::form::F32_FORM;
    use tessera_lower::lower;
    use tessera_rule_cases::testing::{
        cuda::{assert_close, cuda_settings, step_text},
        picked::act_in,
        to_f32,
    };
    use tessera_testkit::graphs::named_down_inject;
    let s = cuda_settings()?;
    let [hidden, rank, inject] = c.dims;
    let act = if c.bf16_io { BF16_FORM } else { F32_FORM };
    let pins = hc_di_pins(act, c.down_form);
    let mut dev = live_dev(&s, pins, c.compute);
    if c.rule == "cuda_hc_down_inject_q8" && c.m > 4 {
        dev.knobs.set("q8_narrow:max_rows", c.m).unwrap();
    }
    let mk_g = |bf16| named_down_inject(c.dims, c.inject_first, bf16, c.m.max(1));
    let plan = lower(&mk_g(c.bf16_io), 0, &[(Rows, c.m)], &dev).unwrap();
    let st = plan.steps.iter().find(|st| st.rule == c.rule).unwrap();
    let text = step_text(st).to_string();
    assert_eq!(text.contains("#define X_BF16 1"), c.bf16_io);
    let k = (4 * hidden) as usize;
    let w_dn = rand_tensor(rng, vec![rank as usize, k], 0.25, c.down_form);
    let w_inj = rand_tensor(rng, vec![inject as usize, k], 0.25, BF16_FORM);
    let x_f32 = rand_tensor(rng, vec![c.m as usize, k], 0.5, act);
    let x_gpu = act_in(vec![c.m as usize, k], x_f32.floats().unwrap(), c.bf16_io);
    let ws = [w_dn.clone(), w_inj.clone()];
    let want = run(&mk_g(false), &ws, 0, std::slice::from_ref(&x_f32)).unwrap();
    let mut rt = tessera_run::open(plan, &s).unwrap();
    if c.check_spills {
        for i in 0..rt.plan().steps.len() {
            let spill = rt.step_attrs(i).unwrap().local_bytes;
            assert_eq!(spill, 0, "{} spill {i}", c.rule);
        }
    }
    rt.load(0, w_dn.view()).unwrap();
    rt.load(1, w_inj.view()).unwrap();
    let got = rt.run(&[x_gpu.view()]).unwrap();
    let tol = if c.bf16_io { 5e-2 } else { 2e-3 };
    for (i, (gt, wt)) in got.iter().zip(&want).enumerate() {
        let tag = format!("{} m={} o={i}", c.rule, c.m);
        assert_close(&to_f32(wt), &to_f32(gt), 0.9999, tol, &tag);
    }
    Some(text)
}
