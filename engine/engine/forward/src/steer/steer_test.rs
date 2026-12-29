use super::*;
use tessera_interp::{Store, run_kept};
use tessera_models::shared::{PlainExperts, Swiglu};
use tessera_models::{decoder, ds41, glm53f, mistral5, nemotron_h, qwen35};
use tessera_testkit::{Noise, Scratch, steer_fixture, weights};

fn dense() -> Graph {
    decoder::stepper::<tessera_trace::Norm, Swiglu>(&decoder::Config::toy(1, 8))
}

#[test]
fn writer_sites() {
    let dir = Scratch::new("writers");
    let moe = glm53f::stepper::<PlainExperts>(&glm53f::Config::glm53f_small());
    let wide = mistral5::stepper::<mistral5::Moe>(&mistral5::Config::mistral5_small());
    let hyper = ds41::stepper::<ds41::Moe>(&ds41::Config::ds41_small());
    let single = nemotron_h::stepper(&nemotron_h::Config::small());
    let delta = qwen35::stepper(&qwen35::small());
    let cap = |g: &Graph| capture(&mut g.clone()).unwrap().1.indices;
    assert_eq!(cap(&wide), [0, 1, 2, 4, 5, 6, 7]);
    assert_eq!(dimensions(&single).unwrap(), (32, 4));
    assert_eq!(cap(&single), [0, 3, 4, 7]);
    assert_eq!(cap(&delta), [0, 1, 2, 3]);
    let check = |mut g: Graph, implicit: usize, solo_moe: usize| {
        let orig = g.clone();
        let off = rewrite(&mut g, &SteeringPlan::default()).unwrap();
        assert!(off.is_empty() && orig == g);
        let (h, l) = dimensions(&g).unwrap();
        let (full, shared) = (dir.join("f.safetensors"), dir.join("s.safetensors"));
        steer_fixture(&full, "full", "full", "project", h, l);
        steer_fixture(&shared, "shared", "shared", "add", h, l);
        let paths = format!("{},{}", full.display(), shared.display());
        let plan = SteeringPlan::load(&paths, None, h, l, None).unwrap();
        let ws = rewrite(&mut g, &plan).unwrap();
        verify(&g).unwrap();
        let is_steer = |n: &&Node| matches!(&n.op, Op::Row(Row(r)) if r == &[Stage::Steer]);
        let steered = g.nodes.iter().filter(is_steer).count();
        let mixed = orig.regions.iter().filter(|r| r.kind == Composite::Moe);
        let (mixed, blocks) = (
            mixed.count(),
            orig.regions.iter().filter(|r| r.kind.block()).count(),
        );
        assert_eq!(steered, blocks + implicit + mixed);
        assert_eq!(ws.len(), 2 * (l + mixed) - solo_moe);
        tessera_graph::trim(&g, 0).unwrap();
    };
    for g in [dense(), moe, wide, hyper] {
        check(g, 0, 0);
    }
    check(single, 1, 1);
    check(delta, 2, 0);
}

#[test]
fn bounded_ports() {
    use crate::bounded_io_test::small_cfg;
    use crate::bounded_kv::{BoundedKvMode, apply_bounded_kv};
    use tessera_engine_hooks::Row as HRow;
    let mut g = decoder::stepper::<tessera_trace::Norm, Swiglu>(&decoder::Config::toy(1, 512));
    let cfg = small_cfg(BoundedKvMode::Merge);
    let plan = apply_bounded_kv(&mut g, &cfg).unwrap();
    let rows = [0, 1].map(|position| HRow {
        slot: 0,
        token: 3,
        position,
    });
    let feed = |role| {
        let port = g.entries[0].inputs.iter().find(|p| p.role == role).unwrap();
        text_port(&g, port, &rows).unwrap()
    };
    assert_eq!(feed(Role::FramePositions).indices().unwrap(), [0, 1]);
    let bias = feed(Role::SlotBias);
    assert_eq!(bias.shape, [1, cfg.c_max(), plan.total_bias_heads]);
    assert!(bias.floats().unwrap().iter().all(|&v| v == 0.0));
}

#[test]
fn answer_sums() {
    use tessera_lower::{Recipe, Settings, Wants, Weight};
    let mut g = dense();
    let (h, l) = dimensions(&g).unwrap();
    let (entry, mut sums) = capture(&mut g).unwrap();
    let ws = weights(&g, &mut Noise(64));
    let feeds = [vec![3, 1, 4, 2], vec![0, 1, 2, 3], vec![0; 4]].map(|v| Tensor::u32(vec![4], v));
    let outs = run_kept(&g, &ws, &mut Store::default(), entry, &feeds).unwrap();
    assert_eq!(outs.len(), 2 * l);
    sums.add(&outs, 1, 1..3).unwrap();
    assert_eq!(sums.count, [0., 2.]);
    assert!(sums.values[..2 * l * h].iter().all(|&v| v == 0.));
    for (i, out) in outs.iter().enumerate() {
        let x = out.floats().unwrap();
        for j in 0..h {
            let want = f64::from(x[h + j]) + f64::from(x[2 * h + j]);
            assert_eq!(sums.values[(2 * l + i) * h + j], want);
        }
    }
    let mut run = crate::StepRunner::open(g, 8, &Recipe::default(), &Settings::default()).unwrap();
    for (at, w) in ws.into_iter().enumerate() {
        run.load_one(at as u32, &Weight::Floats(w)).unwrap();
    }
    let got = run.run_step(entry, &feeds, 4, 3, 1, Wants::ALL).unwrap();
    sums.add(&got, 0, 1..3).unwrap();
    assert_eq!(sums.count, [2., 2.]);
    let (a, b) = sums.values.split_at(2 * l * h);
    assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4));
}
