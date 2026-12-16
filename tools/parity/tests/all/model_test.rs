//! Launch inputs and plan variants of one forward model.
use tessera_graph::Role;
use tessera_interp::Tensor;
use tessera_lower::Recipe;
use tessera_run_device::testing::runs;

#[test]
fn resident_inputs_refeed() {
    use tessera_engine::{DType, Input, Model, Resident};
    use tessera_graph::{Dim, EntryKind, Port, TensorType};
    use tessera_trace::DimName::Rows;

    let m = tessera_trace::Model::new(vec![Dim::bounded(Rows, 8)]);
    let ty = TensorType::new(vec![Rows.into(), 4u64.into()], DType::F32);
    let port = || Port {
        role: Role::Tokens,
        ty: ty.clone(),
    };
    let [a, b] = m.entry(EntryKind::Forward, [port(), port()]);
    let g = m.finish([(Role::Logits, &a.add(&b))]);
    let t = |rows: usize, v: f32| Tensor::f32(vec![rows, 4], vec![v; rows * 4]);
    let (two, four, other) = (
        Resident::new(t(2, 1.0)),
        Resident::new(t(4, 3.0)),
        t(2, 5.0),
    );
    for settings in runs() {
        let mut model = Model::open(g.clone(), &Recipe::default(), &settings).unwrap();
        assert!(!model.interpreted());
        // Plan switches and other inputs in the slot refeed it.
        let launches = [
            (Input::Resident(&two), t(2, 10.0), 11.0),
            (Input::Resident(&two), t(2, 20.0), 21.0),
            (Input::Resident(&four), t(4, 10.0), 13.0),
            (Input::Resident(&two), t(2, 10.0), 11.0),
            (Input::Host(&other), t(2, 10.0), 15.0),
            (Input::Resident(&two), t(2, 30.0), 31.0),
        ];
        for (x, y, sum) in launches {
            let out = model.run_inputs(&[x, Input::Host(&y)]).unwrap();
            assert_eq!(out[0].floats().unwrap(), vec![sum; y.len()]);
        }
    }
}

#[test]
fn bucket_padding_cut() {
    use tessera_engine::{DType, Error, Input, Model};
    use tessera_graph::{Dim, EntryKind};
    use tessera_models::shared::{join_rows, port};
    use tessera_trace::DimName::{Hidden, Rows};

    let m = tessera_trace::Model::new(vec![Dim::bounded(Rows, 8), Dim::fixed(Hidden, 4)]);
    let input = port(Role::Tokens, [Rows, Hidden], DType::F32);
    let [x] = m.entry(EntryKind::Forward, [input]);
    // Joined rows hold bucket padding inside one axis.
    let g = m.finish([(Role::Logits, &x.add(&x)), (Role::Taps, &join_rows(&x, &x))]);
    let t = |rows: usize| Tensor::f32(vec![rows, 4], vec![1.0; rows * 4]);
    for settings in runs() {
        let open = || Model::open(g.clone(), &Recipe::default(), &settings).unwrap();
        let mut model = open().bucketed(&[Rows]);
        assert_eq!(model.run(&[t(8)]).unwrap()[1].shape, vec![16, 4]);
        assert!(matches!(model.run(&[t(3)]), Err(Error::BucketAxis)));
        model.launch(&[Input::Host(&t(3))]).unwrap();
        let rows = model.handoff(0, 3).unwrap().to_host().unwrap();
        assert_eq!(rows.floats().unwrap(), &[2.0; 12]);
        let joined = model.handoff(1, 6).unwrap();
        assert!(matches!(joined.to_host(), Err(Error::BucketAxis)));
        let fed = open().run_inputs(&[Input::Handoff(&joined)]);
        assert!(matches!(fed, Err(Error::BucketAxis)));
    }
}

#[test]
fn plan_variants_switch() {
    use tessera_engine::{DType, Knobs, Model};
    use tessera_graph::{Dim, EntryKind, Port, TensorType};
    use tessera_trace::DimName::Rows;

    let m = tessera_trace::Model::new(vec![Dim::bounded(Rows, 8)]);
    let ty = TensorType::new(vec![Rows.into(), 4u64.into()], DType::F32);
    let port = || Port {
        role: Role::Tokens,
        ty: ty.clone(),
    };
    let [a, b] = m.entry(EntryKind::Forward, [port(), port()]);
    let g = m.finish([(Role::Logits, &a.add(&b))]);
    let t = |v: f32| Tensor::f32(vec![2, 4], vec![v; 8]);
    let mut knobs = Knobs::default();
    knobs.set("batch:rows", 4).unwrap();
    for settings in runs() {
        let mut model = Model::open(g.clone(), &Recipe::default(), &settings).unwrap();
        assert_eq!(model.add_variant(&knobs), 1);
        // Each switch plans with the variant's knobs.
        for (at, v) in [(1, 1.0), (0, 2.0), (1, 3.0)] {
            model.use_variant(at);
            let out = model.run(&[t(v), t(1.0)]).unwrap();
            assert_eq!(out[0].floats().unwrap(), vec![v + 1.0; 8]);
        }
    }
}
