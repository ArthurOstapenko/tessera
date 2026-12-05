//! Screened greedy head ids on CUDA against `tessera_gemv_bf16`.

use tessera_cuda_screen as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{Dim, Graph, Op, PathSeg, TWIN};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Compute, Device, Pins, Plan, Settings, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{linear, linear_then, push_node};

const N: usize = 9001;
const K: usize = 768;
const RULE: &str = "cuda_screened_head";
const CHAIN: [&str; 3] = ["cuda_screen_absum", "cuda_screen_bound", "cuda_screen_pick"];

fn head(greedy: bool) -> Graph {
    let (rows, size) = ([Dim::bounded(Rows, 16)], [K as u64, N as u64]);
    if !greedy {
        return linear(&rows, size[0], size[1]);
    }
    let mut g = linear_then(&rows, size, |_, logits| logits.top_k(1u64));
    let mut twin = g.weights[0].clone();
    twin.path.push(PathSeg::Field(TWIN.into()));
    push_node(&mut g, Op::Weight(1), Vec::new(), twin.ty.clone());
    g.weights.push(twin);
    g
}

/// Head bf16, twin q8_0, Exact, `rule` first, GB10 off GPUs.
fn plan(run: &Settings, rule: &str, greedy: bool, rows: usize) -> Plan {
    let pins = Pins::default().pin("w", BF16_FORM);
    let pins = pins.pin(&format!("w.{TWIN}"), named("q8_0").expect("q8_0"));
    let dev = Device::guess(run).pinned(pins).with_compute(Compute::Exact);
    let p = Platform::preset("cuda", "sm_121").expect("a GB10 preset");
    let dev = if run.gpu().is_some() { dev } else { dev.on(p) };
    let dev = dev.favoring(rule);
    lower(&head(greedy), 0, &[(Rows, rows as u64)], &dev).expect("lowers")
}

fn names(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

#[test]
fn screen_cuda_ids() {
    let host = |rows| names(&plan(&Settings::default(), RULE, true, rows));
    assert_eq!([host(1), host(8)], [CHAIN, CHAIN]);
    assert!(!host(9).contains(&CHAIN[2]));
    let cuda = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda));
    let Some(run) = cuda.filter(|_| picked() == Some(Backend::Cuda)) else {
        return;
    };
    // Zero row, NaN input, three-way tie, NaN head row.
    let mut noise = Noise(9);
    let mut x: Vec<f32> = (0..8 * K).map(|_| noise.draw()).collect();
    x[K..2 * K].fill(0.0);
    x[3 * K + 5] = f32::NAN;
    let mut w: Vec<f32> = (0..N * K).map(|_| noise.draw() * 0.25).collect();
    for at in 0..K {
        for row in [17, 4321, 8000] {
            w[row * K + at] = 0.5 * x[at].signum();
        }
        // Row 123 would lead row 2 but for its NaN.
        w[123 * K + at] = 0.9 * x[2 * K + at].signum();
    }
    w[123 * K] = f32::NAN;
    let w = Tensor::f32(vec![N, K], BF16_FORM.roundtrip(&w));
    let gemv = plan(&run, "fast_gemv", false, 1);
    let Source::Fixed { entry, .. } = gemv.steps[0].kernel.source() else {
        panic!("{:?}", names(&gemv));
    };
    assert_eq!(entry, "tessera_gemv_bf16");
    let mut rt = open(gemv, &run).expect("opens");
    rt.load(0, w.view()).expect("loads");
    let mut want = Vec::new();
    for row in x.chunks(K) {
        let one = Tensor::f32(vec![1, K], row.to_vec());
        let logits = rt.run(&[one.view()]).expect("runs");
        let logits = logits[0].view().to_f32().expect("floats");
        // The first best id, NaN and -inf aside.
        let valid = (0..N).filter(|&i| logits[i] > f32::NEG_INFINITY);
        let best = valid.reduce(|a, i| if logits[i] > logits[a] { i } else { a });
        want.push(best.unwrap_or(N));
    }
    for rows in [1, 3, 8] {
        let screened = plan(&run, RULE, true, rows);
        assert_eq!(names(&screened), CHAIN);
        let mut rt = open(screened, &run).expect("opens");
        rt.load(0, w.view()).expect("loads");
        rt.load(1, w.view()).expect("loads");
        let input = Tensor::f32(vec![rows, K], x[..rows * K].to_vec());
        let ids = rt.run(&[input.view()]).expect("runs")[0].indices();
        assert_eq!(ids.expect("ids"), want[..rows], "rows={rows}");
    }
}
