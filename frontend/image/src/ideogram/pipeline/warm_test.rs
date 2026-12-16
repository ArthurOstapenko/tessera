use super::warm::plan_max;
use crate::ideogram::magic::remote_test::chat_server;
use crate::ideogram::magic::{HostedMagicPrompt, MagicEngine, Preset};
use crate::ideogram::request_test::{cat, rules};
use serde_json::json;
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

/// The HTTP side reads the posted pool and variant costs.
#[test]
fn board_reads() {
    use super::adapters::{Board, Variant};
    use crate::http::Refused;
    use tessera_overlay::adapters::{Catalog, Choice, Policy, Pool};
    let dir = tessera_testkit::Scratch::new("lora-list");
    let head = r#"{"x.lora_A.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]},"x.lora_B.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[4,8]}}"#;
    let mut raw = (head.len() as u64).to_le_bytes().to_vec();
    raw.extend(head.bytes().chain([0; 8]));
    std::fs::write(dir.join("ink.safetensors"), raw).unwrap();
    let catalog = Catalog::open(&dir).unwrap();
    let ink: Vec<Choice> = serde_json::from_str(r#"[{"name": "ink"}]"#).unwrap();
    let chosen = catalog.select(&ink, Policy::Cached).unwrap();
    let receipt = chosen.receipt(Policy::Cached, false);
    let (board, mut pool) = (Board::default(), Pool::new(10));
    pool.keep(receipt, 4, std::time::Duration::ZERO, Variant::default());
    board.post(&pool);
    let listed = board.listing(&catalog).unwrap();
    assert_eq!(listed["available"][0], "ink");
    assert_eq!(listed["resident"][0]["model_loaded"], false);
    assert_eq!(listed["held_bytes"], 4);
    let cold = |policy| board.cold(&catalog.select(&ink, policy).unwrap());
    board.plan(30, [20, 12], [Policy::Cached; 2], true);
    assert_eq!(cold(Policy::Auto).unwrap(), 20);
    assert_eq!(cold(Policy::Dynamic).unwrap(), 12);
    board.plan(15, [20, 12], [Policy::Dynamic, Policy::Cached], false);
    assert_eq!(cold(Policy::Auto).unwrap(), 0);
    let refused = cold(Policy::Cached).unwrap_err();
    assert!(refused.to_string().contains("lora_mode dynamic"));
    assert_eq!(refused.downcast_ref::<Refused>().unwrap().status, 400);
}

/// Hive screens what Magic Prompt writes, before any DiT work.
#[test]
fn screens_expansions() {
    let caption = r#"{"compositional_deconstruction":{"background":"MARKER","elements":[]}}"#;
    let (chat, _) = chat_server(200, json!({"choices": [{"message": {"content": caption}}]}));
    let hate = json!({"output": [{"classes": [{"class_name": "hate", "value": 3}]}]});
    let (hive, _) = chat_server(200, hate);
    let mut rules = rules();
    (rules.opts.hive.text, rules.opts.hive.text_url) = (Some("key".into()), Some(hive));
    let preset = Preset::named("gemini-flash-v1").unwrap();
    let engine = MagicEngine::Hosted(HostedMagicPrompt::at(&chat, preset, "k".into(), true));
    let plan = crate::ideogram::request::check(&cat(), &rules).unwrap();
    let pieces = [crate::ideogram::intake::Piece::new("a cat")];
    let err = super::expand::group(&engine, &rules, &plan, &pieces, (0, 1), None).unwrap_err();
    let msg = err.to_string();
    assert!(msg.starts_with("revised prompt flagged"), "{msg}");
    assert_eq!(crate::http::failure(&err).status, 400);
}
