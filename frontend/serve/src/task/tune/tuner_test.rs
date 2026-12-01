use super::tuner::{Reload, Tuner, values};
use crate::Slot;
use crate::mocks::{MockGenerator, json, tuned};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::sync::Arc;
use tessera_engine::turns::{Rules, Turns};
use tessera_engine::{Engine, Knobs, Norm, Pick, Recipe, Settings, Target};
use tessera_models::decoder::{Config, Swiglu, stepper};

/// The mocks, with a tuner over a host toy model.
fn slot() -> Slot {
    tuned_slot().0
}

/// The same, with the tuner. The running recipe bars `k`.
fn tuned_slot() -> (Slot, Arc<Tuner>) {
    let g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    let settings = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let recipe = Recipe {
        barred: vec!["k".into()],
        ..Recipe::default()
    };
    let engine = Engine::open(g.clone(), 16, &recipe, &settings).unwrap();
    let rules = Rules {
        budget: None,
        learn: false,
        quantum: 4.0,
    };
    let asker = Turns::new(rules).seat("m", 0, 0).asker();
    let tuner = Arc::new(Tuner::new("m", &engine, &g, 4, &recipe, (asker, None)));
    let generator = Arc::new(MockGenerator::default());
    (tuned(&generator, tuner.clone()), tuner)
}

/// The status and error text of a recipe with `shape`.
fn refused(slot: &Slot, path: &str, shape: Value) -> (u16, String) {
    let (status, body) = json(slot, path, Some(json!({"recipe": {"shape": shape}})));
    (
        status,
        body["error"]["message"].as_str().unwrap_or("").into(),
    )
}

#[test]
fn shape_refusals() {
    let slot = slot();
    let cases = [
        (
            json!([["attn_res:warps", 99]]),
            "`attn_res:warps` takes 1 to 32",
        ),
        (
            json!([["attn_res:warps,rows=24..32", 99]]),
            "`attn_res:warps,rows=24..32` takes 1 to 32",
        ),
        (
            json!([["attn_res:warps", 4], ["attn_res:warps", 4]]),
            "`attn_res:warps=4` changes nothing",
        ),
        (
            json!([["attn_res:warps,chip=nochip", 4]]),
            "chip `nochip` is outside the platform tables",
        ),
        (
            json!([["attn_res:nope", 4]]),
            "no kernel knob called `attn_res:nope`",
        ),
        (
            json!([["nokernel:warps", 4]]),
            "no kernel knob called `nokernel:warps`",
        ),
    ];
    for (shape, want) in cases {
        for path in ["/tune/explain", "/tune/apply"] {
            let (status, text) = refused(&slot, path, shape.clone());
            assert_eq!(status, 400, "{path} {shape}: {text}");
            assert!(text.contains(want), "{path}: `{text}` lacks `{want}`");
        }
    }
    let shape = json!([["attn_res:warps,rows=24..32", 4]]);
    let ask = json!({"recipe": {"shape": shape}, "rows": [1, 24]});
    let (status, body) = json(&slot, "/tune/explain", Some(ask));
    assert_eq!(status, 200, "{body}");
    let rows: Vec<&Value> = body["decode"].as_array().unwrap().iter().collect();
    let targets: Vec<&Value> = rows.iter().map(|r| &r["target"]["rows"]).collect();
    assert_eq!(targets, [&json!(1), &json!(24)]);
}

#[test]
fn schema_kinds() {
    let (status, body) = json(&slot(), "/tune/schema", None);
    assert_eq!(status, 200);
    let knobs = body["knobs"].as_array().unwrap();
    let find = |kernel: &str, name: &str| {
        let hit = knobs
            .iter()
            .find(|k| k["kernel"] == kernel && k["name"] == name);
        hit.unwrap_or_else(|| panic!("no {kernel}:{name}")).clone()
    };
    let warps = find("attn_res", "warps");
    assert_eq!(
        (&warps["kind"], &warps["base"], &warps["define"]),
        (&json!("base"), &json!(9), &json!("AR_WARPS"))
    );
    let files = warps["files"].as_array().unwrap();
    assert!(
        files
            .iter()
            .any(|f| f["backend"] == "cuda" && f["reads"] == true)
    );
    let n3 = find("attn_res", "min_groups_n3");
    assert_eq!(n3["unset"], true);
    assert_eq!(
        n3["entries"],
        json!([{"value": 3, "rows": null, "chip": "sm_100"}])
    );
    assert_eq!(find("fast_gemv_bf16", "warps")["kind"], "plain");
}

#[test]
fn values_resolve() {
    let rules = BTreeSet::from(["attn_res_cuda"]);
    let mut knobs = Knobs::default();
    knobs.set("attn_res:warps,rows=24..32", 4).unwrap();
    let at = |rows, chip| values(&rules, "cuda", &Target { rows, chip }, &knobs);
    let pick = |all: Value, name: &str| {
        let hit = all.as_array().unwrap().iter().find(|v| v["name"] == name);
        let hit = hit.unwrap().clone();
        (hit["value"].clone(), hit["from"].clone())
    };
    assert_eq!(pick(at(1, "sm_121"), "warps"), (json!(9), json!("base")));
    assert_eq!(pick(at(24, "sm_121"), "warps"), (json!(4), json!("recipe")));
    let n3 = |chip| pick(at(1, chip), "min_groups_n3");
    assert_eq!(n3("sm_100"), (json!(3), json!("entry")));
    assert_eq!(n3("sm_121"), (json!(0), json!("unset")));
    assert_eq!(values(&rules, "rocm", &Target::NONE, &knobs), json!([]));
}

#[test]
fn apply_keeps_fields() {
    let (slot, tuner) = tuned_slot();
    let ask = json!({"recipe": {"shape": [["attn_res:warps", 4]]}});
    let (status, body) = json(&slot, "/tune/apply", Some(ask.clone()));
    assert_eq!((status, &body["applying"]), (200, &json!(true)));
    assert_eq!(json(&slot, "/tune/apply", Some(ask)).0, 400);
    let recipe = tuner.take().unwrap();
    assert_eq!(recipe.barred, ["k"]);
    assert_eq!(recipe.shape.get("attn_res", "warps"), Some(4));
}

#[test]
fn reload_stages() {
    let mut reload = Reload::default();
    assert!(!reload.applying() && reload.take().is_none());
    reload.ask(Recipe::default()).unwrap();
    assert!(reload.applying());
    assert!(reload.ask(Recipe::default()).is_err());
    assert!(reload.take().is_some());
    // Loading: nothing to take, and a new apply waits.
    assert!(reload.take().is_none() && reload.applying());
    assert!(reload.ask(Recipe::default()).is_err());
    reload.done(0.5, Some("failed".into()));
    assert!(!reload.applying());
    reload.ask(Recipe::default()).unwrap();
}
