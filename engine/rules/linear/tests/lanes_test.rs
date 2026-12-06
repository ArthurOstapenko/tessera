//! Lane kernels against the CPU interpreter.

// The other matmul rules come from here.
use tessera_kernels as _;
use tessera_linear as _;

use tessera_graph::DimName::Rows;
use tessera_interp::run;

mod common;
use common::{Finish, finished, linear, noise};
use tessera_interp::Tensor;
use tessera_lower::Pins;
use tessera_lower::form::named;
use tessera_lower::{Device, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::{emulations as runs, host, lockstep};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::Act;

/// Rows picking single weights read them back exactly.
#[test]
fn lanes_read_back() {
    let mut draws = Noise(23);
    // Widths that lanes do not divide, and one they do.
    for (k, n) in [(52usize, 7usize), (4, 3), (1024, 96)] {
        let g = linear(k as u64, n as u64);
        let w = noise(vec![n, k], &mut draws);
        let forms = common::forms(k).into_iter();
        for ((m, settings), form) in [1usize, 5]
            .into_iter()
            .cycle()
            .zip(runs().iter().cycle())
            .zip(forms)
        {
            let ws = form.roundtrip(w.floats().unwrap());
            let device = Device::guess(settings)
                .favoring("lanes")
                .pinned(Pins::all(form));
            let plan = lower(&g, 0, &[(Rows, m as u64)], &device).unwrap();
            let mut runner = open(plan, settings).unwrap();
            runner
                .load(0, Tensor::f32(vec![n, k], ws.clone()).view())
                .unwrap();
            let pick = |r: usize| 13 * r % k;
            let basis = Vec::from_iter((0..m * k).map(|i| f32::from(i % k == pick(i / k))));
            let x = Tensor::f32(vec![m, k], basis);
            let picked = runner.run(&[x.view()]).unwrap();
            let label = format!("{m}x{k}->{n} as {} on {}", form.name(), runner.device());
            for (r, out) in picked[0].floats().unwrap().chunks(n).enumerate() {
                let want: Vec<f32> = (0..n).map(|c| ws[c * k + pick(r)]).collect();
                assert_eq!(out, &want[..], "{label}: row {r}");
            }
        }
    }
}

/// `thin` and `lanes` past their row limit, at 64 lanes.
#[test]
fn split_matches_cpu() {
    let mut draws = Noise(29);
    let residual: Finish = |x, product| x.add(&product);
    let gate: Finish = |x, product| product.act(Act::Silu).mul(x);
    // Several chunks, the last one short.
    let (k, n, m) = (64usize, 64usize, 70usize);
    // Three columns leave a short set at `n`.
    let cases = [
        (residual, "f32", "thin", ""),
        (gate, "bf16", "thin", ""),
        (gate, "f32", "lanes", ""),
        (residual, "bf16", "lanes", "lanes:cols=3"),
    ];
    for (finish, form, rule, knob) in cases {
        let form = named(form).unwrap();
        let g = finished(k as u64, n as u64, finish);
        let w = noise(vec![n, k], &mut draws);
        let rounded = form.roundtrip(w.floats().unwrap());
        let weights = [Tensor::f32(w.shape.clone(), rounded)];
        let x = noise(vec![m, k], &mut draws);
        let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
        for settings in runs() {
            let settings = Settings {
                host_lanes: 64,
                ..settings
            };
            let mut device = Device::guess(&settings)
                .favoring(rule)
                .pinned(Pins::all(form));
            device.knobs.parse(&format!("{rule}:split=1")).unwrap();
            if !knob.is_empty() {
                device.knobs.parse(knob).unwrap();
            }
            let plan = lower(&g, 0, &[(Rows, m as u64)], &device).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            let split: &'static str = format!("{rule}_split").leak();
            assert_eq!(names, [form.suffixed(split)]);
            // A GPU plan has the GPU's lanes, not the host's.
            let on_host = settings.backend == host().backend;
            let opens = [open, lockstep];
            for open in &opens[..1 + usize::from(on_host)] {
                let mut runner = open(plan.clone(), &settings).unwrap();
                runner.load(0, weights[0].view()).unwrap();
                let got = runner.run(&[x.view()]).unwrap().remove(0);
                let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                let label = format!("{rule} as {} on {}", form.name(), runner.device());
                assert!(off <= 1e-3, "{label}: off by {off:e}");
            }
        }
    }
}
