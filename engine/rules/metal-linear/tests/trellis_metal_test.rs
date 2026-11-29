//! Dense Metal trellis decode, prefill, and Hadamard fusion parity.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_linear as _;

use tessera_codegen::trellis::{INPUT_SIDE, packed};
use tessera_graph::DimName::{Ffn, Hidden, Rows};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Device, Pins, Plan, Source, Weight, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{
    DType, Dim, EntryKind, Graph, Linear, Model, Port, Role, TensorType, Vector, Weights,
};

const RULE: &str = "trellis_metal";
const INP: usize = 256;
const OUT: usize = 128;

#[derive(Weights)]
struct DenseWeights {
    #[shape(Hidden, Ffn)]
    w: Linear,
    #[shape(Hidden)]
    su: Vector,
    #[shape(Ffn)]
    sv: Vector,
}

/// Mode: 0 plain, 1 rotated, 2 rotated without trailing `sv`.
fn dense_graph(mode: u8) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 128),
        Dim::fixed(Hidden, INP as u64),
        Dim::fixed(Ffn, OUT as u64),
    ]);
    let w: DenseWeights = tessera_trace::declare(&m);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty,
        }],
    );
    let y = match mode {
        0 => x.matmul(&w.w),
        1 => x
            .mul_vector(&w.su)
            .hadamard(128)
            .matmul(&w.w)
            .hadamard(128)
            .mul_vector(&w.sv),
        _ => x.mul_vector(&w.su).hadamard(128).matmul(&w.w).hadamard(128),
    };
    m.finish([(Role::Logits, &y)])
}

fn entries(plan: &Plan) -> Vec<&'static str> {
    plan.steps
        .iter()
        .filter_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } if s.rule == RULE => Some(entry),
            _ => None,
        })
        .collect()
}

fn fill_f32(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| draws.draw()).collect();
    Tensor::f32(shape, data)
}

fn pack_codes(bits: usize, draws: &mut Noise) -> Vec<u8> {
    let len = OUT * INP * bits / 8;
    let codes: Vec<u8> = (0..len).map(|_| (draws.draw() * 256.0) as u8).collect();
    packed(INP, OUT, INPUT_SIDE, &codes)
}

#[test]
fn metal_trellis_matches_cpu() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu().is_some()) else {
        return;
    };
    let mut draws = Noise(71);
    let su = fill_f32(vec![INP], &mut draws);
    let sv = fill_f32(vec![OUT], &mut draws);

    let cases: &[(&str, usize, u8, &[usize])] = &[
        ("trellis_k2_pmcgx", 2, 1, &[1, 2, 3, 5, 8, 12, 24, 40]),
        ("trellis_k3_pmcgx", 3, 1, &[1, 2, 4, 7, 8, 24, 40]),
        ("trellis_k4_pmcgx", 4, 2, &[1, 3, 8, 12, 40]),
        ("trellis_k3", 3, 0, &[1, 6, 12, 40]),
        ("trellis_k2_mul1", 2, 1, &[1, 4, 24]),
    ];

    for &(form_name, bits, mode, row_counts) in cases {
        let g = dense_graph(mode);
        let form = named(form_name).unwrap();
        let raw = pack_codes(bits, &mut draws);
        let w_f32 = Tensor::f32(vec![OUT, INP], form.unpack_all(&raw));
        let weights = [w_f32, su.clone(), sv.clone()];
        let dev = Device::guess(&settings)
            .favoring(RULE)
            .pinned(Pins::default().pin("w", form));

        for &rows in row_counts {
            let x = fill_f32(vec![rows, INP], &mut draws);
            let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            if dev.platform.backend == "metal" {
                let got_entries = entries(&plan);
                assert!(!got_entries.is_empty(), "{form_name} mode={mode} m={rows}");
                if rows <= 8 {
                    assert_eq!(got_entries[0], "tm_turn_in_swiz");
                } else if rows > 16 {
                    assert_eq!(got_entries[0], "tm_turn_in_pf");
                }
            }
            let mut runner = open(plan, &settings).unwrap();
            runner
                .load_weight(0, &Weight::Packed(form, raw.clone()))
                .unwrap();
            runner.load_weight(1, &Weight::Floats(su.clone())).unwrap();
            runner.load_weight(2, &Weight::Floats(sv.clone())).unwrap();
            let got = runner.run(&[x.view()]).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                cos > 0.999,
                "{form_name} mode={mode} m={rows}: cosine {cos}"
            );
        }
    }
}
