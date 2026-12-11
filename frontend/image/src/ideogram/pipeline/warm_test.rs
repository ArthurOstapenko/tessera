use super::warm::plan_max;
use tessera_engine::{Linear, Model, Recipe, Settings, ideogram46, qwen3_vl, sizer};

#[test]
fn sizes_resident_stages() {
    let guard = sizer::sizing();
    let recipe = Recipe::default();
    let settings = Settings::default();
    let vision = qwen3_vl::vision_stacked_program::<Linear>(&qwen3_vl::Config::small().vision);
    let mut tower = Model::open(vision.clone(), &recipe, &settings).unwrap();
    plan_max(&mut tower, &vision).unwrap();
    let first = guard.sized();
    assert!(first.weights > 0 && first.scratch > 0);
    let step = ideogram46::step_program(&ideogram46::Config::small());
    let mut model = Model::open(step.clone(), &recipe, &settings).unwrap();
    plan_max(&mut model, &step).unwrap();
    let peak = guard.sized();
    assert!(peak.weights > first.weights && peak.scratch > first.scratch);
    let _updates = super::warm::integrators(4096, &settings, true).unwrap();
    assert!(guard.sized().scratch > peak.scratch);
}
