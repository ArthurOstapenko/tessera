use super::StepRunner;
use tessera_graph::Role;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::{Recipe, Settings, Wants, Weight};
use tessera_models::drama3::{Config, tts_stepper};
use tessera_models::shared::PlainExperts;
use tessera_testkit::{Noise, max_abs_diff, weights};

#[test]
fn matches_interp_wants() {
    let cfg = Config::small();
    let g = tts_stepper::<PlainExperts>(&cfg);
    let mut noise = Noise(7);
    let ws = weights(&g, &mut noise);
    let loaded: Vec<Weight> = ws.iter().cloned().map(Weight::Floats).collect();
    let settings = Settings::default();
    let mut runner = StepRunner::open(g.clone(), 16, &Recipe::default(), &settings).unwrap();
    for (at, w) in loaded.iter().enumerate() {
        runner.load_one(at as u32, w).unwrap();
    }

    let h = cfg.stack.hidden as usize;
    let ple0 = Tensor::f32(vec![2, h], (0..2 * h).map(|_| noise.draw()).collect());
    let pos0 = Tensor::u32(vec![2], vec![0, 1]);
    let sl0 = Tensor::u32(vec![2], vec![0, 0]);
    let taps_only = Wants::role(&g, 0, Role::Taps);
    let out0 = runner
        .run_step(
            0,
            &[ple0.clone(), pos0.clone(), sl0.clone()],
            2,
            1,
            1,
            taps_only,
        )
        .unwrap();
    assert_eq!(out0.len(), 1);

    let ple1 = Tensor::f32(vec![1, h], (0..h).map(|_| noise.draw()).collect());
    let pos1 = Tensor::u32(vec![1], vec![2]);
    let sl1 = Tensor::u32(vec![1], vec![0]);
    let out1 = runner
        .run_step(
            0,
            &[ple1.clone(), pos1.clone(), sl1.clone()],
            1,
            2,
            1,
            Wants::ALL,
        )
        .unwrap();
    assert_eq!(out1.len(), 2);

    let mut store = Store::default();
    let want0 = run_kept(&g, &ws, &mut store, 0, &[ple0, pos0, sl0]).unwrap();
    let want1 = run_kept(&g, &ws, &mut store, 0, &[ple1, pos1, sl1]).unwrap();
    assert!(max_abs_diff(out0[0].floats().unwrap(), want0[0].floats().unwrap()) < 1e-4);
    assert!(max_abs_diff(out1[0].floats().unwrap(), want1[0].floats().unwrap()) < 1e-4);
    assert!(max_abs_diff(out1[1].floats().unwrap(), want1[1].floats().unwrap()) < 1e-4);
}
