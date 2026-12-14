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

/// The HTTP side reads what a cold variant costs.
#[test]
fn board_reads() {
    use super::adapters::Board;
    use crate::http::Refused;
    use tessera_overlay::adapters::{Choice, Policy};
    let board = Board::default();
    let ink: Vec<Choice> = serde_json::from_str(r#"[{"name": "ink"}]"#).unwrap();
    board.plan(30, [20, 12], Policy::Cached, true);
    assert_eq!(board.cold(Policy::Auto, &ink).unwrap(), 20);
    assert_eq!(board.cold(Policy::Dynamic, &ink).unwrap(), 12);
    board.plan(15, [20, 12], Policy::Dynamic, false);
    assert_eq!(board.cold(Policy::Auto, &ink).unwrap(), 0);
    let refused = board.cold(Policy::Cached, &ink).unwrap_err();
    assert!(refused.to_string().contains("lora_mode dynamic"));
    assert_eq!(refused.downcast_ref::<Refused>().unwrap().status, 400);
}
