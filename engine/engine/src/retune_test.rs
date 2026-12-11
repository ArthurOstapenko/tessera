use crate::testing::{gen_ids, open_engine, req, toy_decoder};
use tessera_interp::Tensor;
use tessera_lower::{Launching, Recipe};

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

/// Plan variants run over the loaded weights, or fail.
#[test]
fn variants_keep_weights() {
    use crate::model::{Executor, Model};
    use tessera_graph::{DType, Dim, DimExpr, EntryKind, Port, Role, TensorType};
    use tessera_lower::{Cache, Knobs, Pins, Weight, form::BF16_FORM};
    use tessera_trace::{DimName::Rows, Linear, PathSeg};
    let m = tessera_trace::Model::new(vec![Dim::bounded(Rows, 8)]);
    let ty = |s: Vec<DimExpr>| TensorType::new(s, DType::F32);
    let w = m.weight(&[PathSeg::Field("w".into())], ty(vec![4.into(), 4.into()]));
    let ty = ty(vec![Rows.into(), 4.into()]);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Tokens,
            ty,
        }],
    );
    let g = m.finish([(Role::Logits, &x.matmul(&Linear::of(w)))]);
    let eye = Tensor::f32(vec![4, 4], (0..16).map(|i| f32::from(i % 5 == 0)).collect());
    let x = Tensor::f32(vec![2, 4], (0..8).map(|i| i as f32).collect());
    let mut knobs = Knobs::default();
    knobs.set("batch:rows", 4).unwrap();
    for settings in tessera_run_device::testing::runs() {
        let mut model = Model::open(g.clone(), &Recipe::default(), &settings).unwrap();
        model.load(&[Weight::Floats(eye.clone())]).unwrap();
        assert_eq!(model.add_variant(&knobs), 1);
        model.use_variant(1);
        let y = model.run(std::slice::from_ref(&x)).unwrap();
        assert_eq!(y[0].floats().unwrap(), x.floats().unwrap());
        model.launch(&[crate::Input::Host(&x)]).unwrap();
        let top = model.handoff(0, 1).unwrap();
        let full = model.handoff(0, 2).unwrap();
        let joined = top.stack(full, 1).unwrap();
        let mut next = Model::open(g.clone(), &Recipe::default(), &settings).unwrap();
        next.load(&[Weight::Floats(eye.clone())]).unwrap();
        let data = x.floats().unwrap();
        let want = [&[0.; 4], &data[..4], data].concat();
        for _ in 0..2 {
            let y = next.run_inputs(&[crate::Input::Handoff(&joined)]).unwrap();
            assert_eq!(y[0].floats().unwrap(), want);
        }
        model.plan_for(std::slice::from_ref(&x)).unwrap();
        assert!(model.handoff(0, 1).is_err());
        model.launch(&[crate::Input::Host(&x)]).unwrap();
        model.launch_overlap(&[&x]).unwrap();
        assert!(model.handoff(0, 1).is_err());
        model.finish_overlap().unwrap();
        // Other weight forms would read holes in the loaded arena.
        let Executor::Planned(p) = &mut model.executor else {
            continue;
        };
        p.variants[0] = (
            p.device.clone().pinned(Pins::all(BF16_FORM)),
            Cache::default(),
        );
        let bad = model.run(std::slice::from_ref(&x));
        assert!(
            matches!(bad, Err(crate::Error::VariantWeights(1))),
            "{bad:?}"
        );
    }
}
