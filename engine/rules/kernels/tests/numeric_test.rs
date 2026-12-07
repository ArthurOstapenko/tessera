//! Numeric parity for host-runnable kernels missing coverage, plus OpenCL renders.

use tessera_codegen::Dialect;
use tessera_graph::DimName::{Rows, Vocab};
use tessera_graph::{DType, Dim, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, Pins};
use tessera_lower::{Device, lower};
use tessera_rule_cases::testing::{gap, names};
use tessera_run_device::testing::host;
use tessera_testkit::graphs::{Bias, Gate, Gates, Out, Rms, Route, resid_gate, route};
use tessera_testkit::{Noise, fill, weights};
use tessera_trace::Model;

fn rows_width_graph(dtype: DType, width: u64, reduce: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16), Dim::fixed(Vocab, width)]);
    let [x] = m.entry(
        EntryKind::Step,
        [Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, Vocab], dtype),
        }],
    );
    let out = if reduce { x.unit_sum() } else { x.softmax() };
    m.finish([(Role::Logits, &out)])
}

fn stress_rows(rows: usize, width: usize) -> Vec<f32> {
    let mut data = Vec::with_capacity(rows * width);
    for r in 0..rows {
        match r % 4 {
            0 => data.extend(vec![1e-30; width]),
            1 => data.extend(vec![1e30; width]),
            2 => data.extend((0..width).map(|c| if c % 2 == 0 { 4e6 } else { -3.9e6 })),
            _ => data.extend(vec![0.5; width]),
        }
    }
    data
}

#[test]
fn unit_sum_edges() {
    for width in [7u64, 64, 601] {
        let g = rows_width_graph(DType::F32, width, true);
        let rows = 4usize;
        let inp = Tensor::f32(
            vec![rows, width as usize],
            stress_rows(rows, width as usize),
        );
        let want = run(&g, &[], 0, std::slice::from_ref(&inp)).unwrap();
        let dev = Device::guess(&host()).favoring("unit_sum");
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(names(&plan), ["unit_sum"], "unit_sum must be picked");
        let diff = gap(plan, &host(), &[], std::slice::from_ref(&inp), &want);
        assert!(diff < 1e-5, "width {width} off by {diff:e}");
    }
}

#[test]
fn softmax_edges() {
    for width in [37u64, 512] {
        let g = rows_width_graph(DType::F32, width, false);
        let rows = 9usize;
        let mut data = stress_rows(rows - 1, width as usize);
        data.extend((0..width as usize).map(|c| if c == 0 { 88.0 } else { -88.0 }));
        let mut noise = Noise(11);
        let rand = noise.tensor(vec![rows, width as usize]);
        for inp in [Tensor::f32(vec![rows, width as usize], data.clone()), rand] {
            let want = run(&g, &[], 0, std::slice::from_ref(&inp)).unwrap();
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &Device::guess(&host())).unwrap();
            let diff = gap(plan, &host(), &[], std::slice::from_ref(&inp), &want);
            assert!(diff < 1e-6, "softmax width {width} off by {diff:e}");
        }
    }
}

fn gate_spec(width: u64) -> Gate {
    Gate {
        branch: tessera_testkit::graphs::Branch::One,
        weights: true,
        scaled: false,
        width,
        max_rows: 8,
        eps: 1e-6,
        post_norm: Rms::Weighted,
        out_norm: Rms::Weighted,
        swap_add: false,
        outputs: vec![Out::Out, Out::X],
    }
}

#[test]
fn gate_chain_parity() {
    for width in [1000u64, 3072] {
        let g = resid_gate(&gate_spec(width));
        let mut noise = Noise(5);
        let wts = weights(&g, &mut noise);
        let sizes = [(Rows, 5u64)];
        let ins: Vec<Tensor> = g.entries[0]
            .inputs
            .iter()
            .map(|p| fill(&g, &p.ty, &sizes, &mut noise).unwrap())
            .collect();
        let want = run(&g, &wts, 0, &ins).unwrap();
        let pinned = Device::guess(&host()).pinned(Pins::all(BF16_FORM));
        let plan = lower(&g, 0, &sizes, &pinned).unwrap();
        assert!(
            names(&plan).contains(&"rms_norm_bf16"),
            "bf16 rms must be picked: {:?}",
            names(&plan)
        );
        let diff = gap(plan, &host(), &wts, &ins, &want);
        assert!(diff < 2e-2, "gate width {width} off by {diff:e}");
    }
}

#[test]
fn router_parity() {
    let specs = [
        Route {
            width: 37,
            top_k: 5,
            max_rows: 16,
            bf16: false,
            bias: Bias::Weight,
            gates: Gates::Sum,
            scale: 1.0,
        },
        Route {
            width: 64,
            top_k: 8,
            max_rows: 16,
            bf16: false,
            bias: Bias::None,
            gates: Gates::Softmax,
            scale: 2.5,
        },
        Route {
            width: 128,
            top_k: 4,
            max_rows: 16,
            bf16: false,
            bias: Bias::Input,
            gates: Gates::Picked,
            scale: 1.0,
        },
    ];
    for spec in specs {
        let g = route(&spec);
        let mut noise = Noise(3);
        let wts = weights(&g, &mut noise);
        let sizes = [(Rows, 6u64)];
        let ins: Vec<Tensor> = g.entries[0]
            .inputs
            .iter()
            .map(|p| fill(&g, &p.ty, &sizes, &mut noise).unwrap())
            .collect();
        let want = run(&g, &wts, 0, &ins).unwrap();
        let plan = lower(&g, 0, &sizes, &Device::guess(&host())).unwrap();
        assert!(names(&plan).contains(&"top_k"), "router lost top_k");
        let tol = if spec.bf16 { 5e-2 } else { 1e-4 };
        let diff = gap(plan, &host(), &wts, &ins, &want);
        assert!(diff < tol, "router {spec:?} off by {diff:e}");
    }
}

#[test]
fn opencl_text_renders() {
    let gate = resid_gate(&gate_spec(1000));
    let mut noise = Noise(9);
    let _ = weights(&gate, &mut noise);
    let graphs = [
        (rows_width_graph(DType::F32, 601, true), vec![(Rows, 4u64)]),
        (rows_width_graph(DType::F32, 512, false), vec![(Rows, 4u64)]),
        (route(&specs_all()[0]), vec![(Rows, 4u64)]),
        (gate, vec![(Rows, 4u64)]),
    ];
    let dev = Device::guess(&host()).pinned(Pins::all(BF16_FORM));
    for (g, sizes) in graphs {
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        for step in &plan.steps {
            let tessera_lower::Source::Made(body) = step.kernel.source() else {
                continue;
            };
            let text = body.text().bounded(Dialect::OpenCl, None);
            assert!(
                text.contains("kernel void"),
                "{} lost its kernel",
                step.kernel.name()
            );
            assert!(
                text.contains(body.entry.as_str()),
                "{} lost its entry",
                step.kernel.name()
            );
            assert_eq!(
                text.matches('{').count(),
                text.matches('}').count(),
                "{} braces unbalanced",
                step.kernel.name()
            );
        }
    }
}

fn specs_all() -> [Route; 1] {
    [Route {
        width: 256,
        top_k: 8,
        max_rows: 16,
        bf16: false,
        bias: Bias::Weight,
        gates: Gates::Sum,
        scale: 1.0,
    }]
}
