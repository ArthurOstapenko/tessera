//! A hyper-connection plan bound to fewer rows at run time.

use tessera_fused as _;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Cache, Device, Pins, View};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{Hyper, hyper};
use tessera_testkit::{Noise, fill, max_abs_diff, weights};

#[test]
fn hc_dynamic_bf16_parity() {
    let spec = Hyper {
        rows: 8,
        count: 4,
        hidden: 32,
        bounded: true,
        head: false,
    };
    let g = hyper(&spec);
    let mut noise = Noise(0x4843_0003);
    let ws = weights(&g, &mut noise);
    for settings in runs() {
        let mut dev = Device::guess(&settings);
        dev.pins = Pins::all(BF16_FORM);
        let mut plans = Cache::default();
        let plan = plans
            .upto(&g, 0, &[(Rows, 8)], &[Rows], &dev)
            .unwrap()
            .0
            .clone();
        let mut runner = open(plan, &settings).unwrap();
        for (i, w) in ws.iter().enumerate() {
            runner.load(i as u32, w.view()).unwrap();
        }
        for active in [1u64, 5] {
            let ports = &g.entries[0].inputs;
            let small: Vec<Tensor> = (ports.iter())
                .map(|p| fill(&g, &p.ty, &[(Rows, active)], &mut noise).unwrap())
                .collect();
            let want = run(&g, &ws, 0, &small).unwrap();
            // Inputs fill all eight rows, zeros past `active`.
            let padded: Vec<Tensor> = (small.iter())
                .map(|t| {
                    let mut v = t.floats().unwrap().to_vec();
                    v.resize(v.len() / active as usize * 8, 0.0);
                    let mut shape = t.shape.to_vec();
                    shape[0] = 8;
                    Tensor::f32(shape, v)
                })
                .collect();
            runner.bind(Rows, active as u32);
            let views: Vec<View> = padded.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap();
            for (w, g) in want.iter().zip(&got) {
                let wf = w.floats().unwrap();
                let diff = max_abs_diff(&g.floats().unwrap()[..wf.len()], wf);
                assert!(diff < 5e-2, "bf16 diff={diff} active={active}");
            }
        }
    }
}
