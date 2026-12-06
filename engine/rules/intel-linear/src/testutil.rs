//! Shared builders for Intel Xe2 rule and parity tests.

use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Hidden, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, Role};
use tessera_interp::{Tensor, run};
pub use tessera_lower::form::named;
pub use tessera_lower::{Device, Pins};
use tessera_lower::{Limits, Pick, Settings, Shape, lower};
use tessera_run::open;
pub use tessera_testkit::Noise;
pub use tessera_testkit::graphs::{linear, ragged_delta, with_stage};
use tessera_testkit::{cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Taps, TensorType, Weights};

fn b70_limits(group_bytes: usize) -> Platform {
    let mut limits = Limits::assumed();
    limits.lanes = 32;
    limits.group_bytes = group_bytes;
    Platform::new(Asked {
        backend: "intel",
        arch: "0xe223".into(),
        name: "Intel(R) Arc(TM) Pro B70 Graphics".into(),
        driver: String::new(),
        limits,
        units: 32,
        bandwidth: 608e9,
        integrated: false,
        memory: 30 << 30,
    })
}

fn b70() -> Platform {
    b70_limits(64 << 10)
}

pub fn b70_platform() -> Platform {
    b70_limits(128 * 1024)
}

fn plan_of(g: &Graph, rows: u64) -> tessera_lower::Plan {
    let dev = Device::default().on(b70());
    lower(g, 0, &[(Rows, rows)], &dev).unwrap()
}

pub fn picks(g: &Graph, rows: u64) -> Vec<String> {
    plan_of(g, rows)
        .steps
        .iter()
        .map(|s| s.kernel.entry().to_string())
        .collect()
}

pub fn across(g: &Graph, rows: u64) -> usize {
    match plan_of(g, rows).steps[0].launches()[0].shape {
        Shape::Grid { across, .. } => across,
        _ => panic!("delta runs a grid"),
    }
}

pub fn conv_graph(seqs: u64, width: u64, taps: u64, dilation: u64, max_rows: u64) -> Graph {
    let dims = vec![
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Hidden, width),
        Dim::bounded(Rows, max_rows),
    ];
    let m = Model::new(dims);
    let ids = TensorType::new([Rows], DType::U32);
    let tok = TensorType::new([Rows, Hidden], DType::F32);
    let [x, slots, pos] = m.entry(
        EntryKind::Step,
        [
            Port {
                role: Role::Tokens,
                ty: tok,
            },
            Port {
                role: Role::Slots,
                ty: ids.clone(),
            },
            Port {
                role: Role::Positions,
                ty: ids,
            },
        ],
    );
    let mut path = vec![PathSeg::Field("taps".into())];
    let w = Taps::declare(&m, &mut path, &[width.into(), taps.into()]);
    let hist = (taps - 1) * dilation;
    let state = m.kept(TensorType::new(
        vec![
            DimExpr::from(Seqs),
            DimExpr::Const(hist),
            DimExpr::from(Hidden),
        ],
        DType::F32,
    ));
    let out = x.conv_rows(&w, dilation as u32, &state, [&slots, &pos]);
    m.finish([(Role::Logits, &out)])
}

pub fn intel_gpu() -> (Settings, tessera_gpukit::LowerPlatform) {
    let settings = Settings {
        backend: Pick::Gpu(Backend::Intel),
        ..Settings::default()
    };
    let plat = Device::guess(&settings).platform;
    (settings, plat)
}

pub fn check_linear_parity(
    dev: &Device,
    settings: &Settings,
    prefix: &str,
    forms: &[(&str, f32)],
    shapes: &[(u64, usize, usize)],
    seed: u64,
    max_rows: u64,
) {
    let rows = [Dim::bounded(Rows, max_rows)];
    let mut draws = Noise(seed);
    for &(fname, tol) in forms {
        let form = named(fname).unwrap();
        let dev = dev.clone().pinned(Pins::all(form));
        for &(m, n, k) in shapes {
            let g = linear(&rows, k as u64, n as u64);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.name().starts_with(prefix)),
                "{fname} {m}x{n}x{k} got {:?}",
                plan.steps
                    .iter()
                    .map(|s| s.kernel.name())
                    .collect::<Vec<_>>()
            );
            let x = Tensor::f32(
                vec![m as usize, k],
                (0..m as usize * k).map(|_| draws.draw()).collect(),
            );
            let raw: Vec<f32> = (0..n * k).map(|_| draws.draw() * 0.5).collect();
            let w = Tensor::f32(vec![n, k], form.roundtrip(&raw));
            let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
            let mut runner = open(plan, settings).unwrap();
            runner.load(0, w.view()).unwrap();
            let got = runner.run(&[x.view()]).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            println!("{prefix} {fname:9} {m:3}x{n:4}x{k:3} cos={cos:.6} max_abs={diff:.3e}");
            assert!(
                cos >= tol,
                "{prefix} {fname} {m}x{n}x{k}: cos={cos} max_abs={diff}"
            );
        }
    }
}
