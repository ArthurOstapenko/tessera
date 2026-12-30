use tessera_graph::{DimName::Rows, trim};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::{Device, Pins, form, lower};
use tessera_rows as _;
use tessera_rule_cases::testing::{bits, run_floats};
use tessera_run_device::testing::host;
use tessera_testkit::{graphs::steer as graph, max_abs_diff};

#[test]
fn steer_rows() {
    for (w, rule) in [(7, "steer"), (132, "steer"), (132, "lane_steer")] {
        let mut d = vec![0.0; 2 * w];
        (d[0], d[w - 1], d[w + 1]) = (0.6, 0.8, 1.0);
        let (p, m) = if w == 7 { (0.75, 0.0) } else { (3.0, 2.0) };
        let weights = [
            Tensor::f32(vec![2, w], d),
            Tensor::f32(vec![2, 2], vec![p, m, 2.0, 1.0]),
        ];
        let batch = [(0, 0.0f32), (0, 1.5), (1, -0.5), (u32::MAX, 1.0)];
        for form in [form::F32_FORM, form::BF16_FORM] {
            let g = graph(w, form.narrow());
            let picked = trim(&g, 0).unwrap();
            assert_eq!(picked.entries[0].inputs[1], g.entries[0].inputs[1]);
            let pins = Pins::default().activations(form);
            let dev = Device::guess(&host()).favoring(rule).pinned(pins);
            for selections in [&batch[1..2], &batch[2..3], &batch[..]] {
                let rows = selections.len();
                let controls = selections.iter().flat_map(|&(s, v)| [s, v.to_bits()]);
                let mut x = vec![2.25; w * rows];
                x[1] = -0.0;
                let control = Tensor::u32(vec![rows, 2], controls.collect());
                let inputs = [Tensor::f32(vec![rows, w], x), control];
                let expected = run(&g, &weights, 0, &inputs).unwrap();
                let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
                let step = plan.steps.iter().find(|s| s.rule == rule).unwrap();
                assert_eq!(step.reads[0].form.name(), form.name());
                assert_eq!(step.write.form.name(), form.name());
                let got = run_floats(plan, &host(), &weights, &inputs);
                let out = got.floats().unwrap();
                let want = form.roundtrip(expected[0].floats().unwrap());
                assert!(max_abs_diff(out, &want) < if form.narrow() { 2e-2 } else { 1e-4 });
                if rows > 1 {
                    let raw = inputs[0].floats().unwrap();
                    assert_eq!(bits(&out[..w]), bits(&raw[..w]));
                    assert_eq!(bits(&out[3 * w..]), bits(&raw[3 * w..]));
                }
            }
        }
    }
}
