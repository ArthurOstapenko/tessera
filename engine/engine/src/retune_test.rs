use crate::retune::Loaded;
use crate::testing::{gen_ids, host_settings, open_engine, req, toy_decoder};
use tessera_graph::DimName::{Context, Rows, Segments, Seqs};
use tessera_lower::{Compute, Device, Launching, Recipe, Settings, kept, lower};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

#[test]
fn loaded_rejects_shifted() {
    let graph = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    let device = Device::guess(&Settings::default()).with(&Recipe::default());
    let sizes = [(Seqs, 1), (Rows, 1), (Context, 16), (Segments, 1)];
    let plan = lower(&graph, 0, &sizes, &device).unwrap();
    let loaded = Loaded::from_plan(&plan);
    assert!(loaded.covers(&plan));
    assert!(!plan.weights.is_empty());

    let mut shifted = plan.clone();
    shifted.weights[0].slot.offset += 64;
    assert!(!loaded.covers(&shifted));

    let mut sized = plan.clone();
    let cur = sized.weights[0].bytes();
    sized.weights[0].bytes = Some(cur.saturating_sub(1));
    assert!(!loaded.covers(&sized));
}

#[test]
fn retune_resets_lanes() {
    let graph = stepper::<Norm, Swiglu>(&Config::toy(2, 64));
    let w = weights(&graph, &mut Noise(17));
    let base = Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    };
    let next = Recipe {
        compute: Compute::Bf16,
        ..base.clone()
    };
    let mut engine = open_engine(&graph, &w, 64, &base, &host_settings());
    let lanes = engine.lanes.as_mut().unwrap();
    lanes.set(0, &[3, 2, 1, 0]);
    let _ = lanes.take_dirty();
    assert!(lanes.pending().is_empty());
    assert!(engine.retune(&next).unwrap());
    let dirty = engine.lanes.as_ref().unwrap().pending();
    assert_eq!(dirty, vec![(0, &[0, 1, 2, 3][..])]);
}

fn check_retune(seed: u64, base: &Recipe, next: &Recipe, warmup: &[u32], prompts: &[&[u32]]) {
    let (graph, w) = toy_decoder(2, 16, seed);
    for settings in tessera_run_device::testing::runs() {
        let mut engine = open_engine(&graph, &w, 16, base, &settings);
        let _ = gen_ids(&mut engine, req(warmup, 4));
        assert!(engine.retune(next).unwrap());
        assert!(!engine.kernels().contains_key("lanes"));
        for prompt in prompts {
            let mut fresh = open_engine(&graph, &w, 16, next, &settings);
            assert_eq!(
                gen_ids(&mut engine, req(prompt, 5)),
                gen_ids(&mut fresh, req(prompt, 5))
            );
        }
    }
}

#[test]
fn retune_matches_fresh() {
    let mut next = Recipe {
        barred: vec!["lanes".into()],
        launch: Launching {
            graphs: false,
            pdl: false,
        },
        ..Recipe::default()
    };
    next.shape.parse("tiled:band=4").unwrap();
    check_retune(
        41,
        &Recipe::default(),
        &next,
        &[3, 9, 4, 2],
        &[&[1, 5, 2], &[7, 3, 8, 4, 6]],
    );
}

#[test]
fn retune_paged_matches() {
    let base = Recipe {
        kept: crate::Engine::paged_layout(),
        ..Recipe::default()
    };
    let next = Recipe {
        barred: vec!["lanes".into()],
        ..base.clone()
    };
    check_retune(53, &base, &next, &[2, 6, 1, 8], &[&[4, 7, 2]]);
}
