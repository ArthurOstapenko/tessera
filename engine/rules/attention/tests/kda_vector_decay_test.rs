//! Vector-decay KDA delta rule parity and shape checks.

#[allow(dead_code)]
mod common;

use tessera_attention as _;
use tessera_kernels as _;

use common::{close, delta_feeds, delta_spec, only_kernels, rows, run_step, with_native};
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::{Device, Pick, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, cosine_f32, graphs};

fn check_parity(got: &Tensor, want: &Tensor, label: &str) {
    close(got, want, 1e-4, label);
    let cos = cosine_f32(got.floats().unwrap(), want.floats().unwrap());
    assert!(cos > 0.999999, "{label}: cos {cos}");
}

/// Key, value, decay and rate shapes after the rows.
const KDA: [&[usize]; 4] = [&[2, 16], &[4, 8], &[4, 16], &[4]];

/// Whole and ragged KDA vector decay match the interpreter.
#[test]
fn delta_kda_matches_interp() {
    let spec = delta_spec(32, 4, graphs::Decay::Vector, 0);
    let g = graphs::delta_rule(&spec);
    let mut draws = Noise(17);
    let inputs = delta_feeds(&[2, 24], KDA, &mut draws);
    let want = run(&g, &[], 0, &inputs).unwrap();
    for settings in with_native() {
        let device = Device::guess(&settings);
        let plan = lower(&g, 0, &[(Seqs, 2), (Context, 24)], &device).unwrap();
        only_kernels(&plan, |n| n.ends_with("delta"));
        let mut runner = open(plan, &settings).unwrap();
        let views: Vec<_> = inputs.iter().map(|t| t.view()).collect();
        let got = runner.run(&views).unwrap().remove(0);
        check_parity(&got, &want[0], &format!("whole {:?}", settings.backend));
    }

    // Ragged kept state across prefill and decode batches.
    let rg = graphs::delta_rule(&graphs::DeltaRule {
        max_rows: Some(32),
        ..spec
    });
    let launches: [&[(u32, u32, u32)]; 2] = [&[(0, 0, 12), (1, 0, 7)], &[(0, 12, 1), (1, 7, 2)]];
    for settings in with_native() {
        let (mut store, mut runner) = (Store::default(), None);
        for batch in launches {
            let (slots, positions) = rows(batch);
            let n = slots.len();
            let mut step_inputs = delta_feeds(&[n], KDA, &mut draws);
            step_inputs.extend([Tensor::u32(vec![n], slots), Tensor::u32(vec![n], positions)]);
            let want = run_kept(&rg, &[], &mut store, 0, &step_inputs).unwrap();
            let device = Device::guess(&settings);
            let plan = lower(&rg, 0, &[(Seqs, 2), (Rows, n as u64)], &device).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(names.iter().any(|n| n.ends_with("delta_rows")), "{names:?}");
            let got = run_step(&mut runner, plan, &settings, &step_inputs);
            let tag = format!("ragged {batch:?} {:?}", settings.backend);
            check_parity(&got, &want[0], &tag);
        }
    }
}

/// Scalar ragged delta lowers without fallback at decode and prefill.
#[test]
fn delta_scalar_lowering() {
    let g = tessera_testkit::graphs::ragged_delta(8, [48, 16, 128, 128], 2048);
    let dev = Device::guess(&Settings {
        backend: Pick::Gpu(tessera_lower::Backend::Cuda),
        ..host()
    });
    for rows in [1u64, 2048] {
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(names, ["delta_rows"]);
    }
}
