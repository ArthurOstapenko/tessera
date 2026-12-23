use crate::recipe::{RecipeCmd, machine_from, render, render_v2};
use crate::size::Specs;
use crate::source::{OpenedRecipe, Origin, V2State, open_any, split};
use crate::source_test::{recipe_dir, toml_dir, ws};
use serde_json::Value;
use std::path::Path;
use tessera_recipe::v2::{self, Ask, Bundle, Machine};
use tessera_recipe::{Host, Recipe};
use tessera_tasks::task::Task as _;

pub(crate) const SAMPLE: &str = concat!(
    "name = \"demo-stack\"\nabout = \"Base stack\"\n",
    "[weights]\nhf = \"org/model@0123456789abcdef0123456789abcdef01234567\"\n",
    "[lower]\ncompute = \"bf16\"\n[serve]\ntask = \"generate\"\nweight_dtype = \"mxfp8\"\nmtp = 3\n",
    "[profile.p1]\nabout = \"1x Blackwell\"\n",
    "filter = { backend = \"cuda\", arch = \"sm_120*\", gpus = 1, min_vram_gib = 80 }\n",
    "[profile.p1.serve]\nslots = 4\n[profile.p2]\nabout = \"2x GB10\"\n",
    "filter = { backend = \"cuda\", arch = \"sm_121*\", gpus = 2, min_vram_gib = 110, integrated = true }\n",
    "unset = [\"mtp\"]\n[profile.p2.serve]\nslots = 11\nmoe = \"tp\"\nsums = \"arx\"\n",
);

#[test]
fn split_parses_profile_flag() {
    let dir = toml_dir("cmd-profile-flag", SAMPLE);
    let cmd = format!("--recipe {} --profile fast recipe --json", dir.display());
    let (origin, rest) = split(&ws(&cmd)).unwrap();
    assert!(matches!(origin, Some(Origin::Profiled(_, _))) && rest == ["recipe", "--json"]);
    assert!(split(&ws("--profile fast serve")).is_err());
    let opened = open_any(&origin.unwrap()).unwrap();
    assert!(
        matches!(opened, Some(OpenedRecipe::V1 { profile, .. }) if profile.as_deref() == Some("fast"))
    );
}

/// `probe[:recipe backend]|flags|machine`, sizes in GiB.
const MACHINES: &str = include_str!("recipe_machines.txt");

fn probe(p: &str) -> Specs {
    let (b, a, i, [mem, free, h0, h1]) = match p {
        "d" => ("cuda", "sm_120", false, [32, 30, 64, 48]),
        "m" => ("metal", "applegpu_g14s", true, [24, 20, 32, 16]),
        _ => ("rocm", "gfx1151", true, [96, 80, 128, 112]),
    };
    let mut s = Specs::default();
    (s.name, s.backend, s.arch, s.integrated) = (format!("{p}-gpu"), b.into(), a.into(), i);
    (s.memory, s.free, s.host) = (mem << 30, Some(free << 30), [h0 << 30, h1 << 30]);
    s
}

/// The shared v2 test vectors.
fn vectors() -> Value {
    serde_json::from_str(include_str!("../../recipe/src/resolve-vectors.json")).unwrap()
}

/// The `demo-llm` recipe from the vectors, opened with flags.
fn demo(name: &str, vecs: &Value) -> V2State {
    let [model, overlays] = ["models", "overlays"].map(|k| vecs[k]["demo-llm"].clone());
    let files = [("model.json", model), ("overlays.json", overlays)];
    let dir = recipe_dir(name, &files);
    let dir = dir.display();
    let args = format!("--recipe {dir} --variant k4 --component spec=none");
    let (origin, _) = split(&ws(&args)).unwrap();
    match open_any(&origin.unwrap()).unwrap() {
        Some(OpenedRecipe::V2(state)) => *state,
        _ => panic!("expected v2"),
    }
}

/// The machine that `spec` flags make from probe `p`.
fn machine(p: &str, spec: &str, bundle: &Bundle) -> Machine {
    let flags = RecipeCmd::parse(&ws(spec), &|_| None).unwrap();
    machine_from(&probe(p), &flags, bundle).unwrap()
}

#[test]
fn v2_machines() {
    let bundle = demo("cmd-v2-machines", &vectors()).bundle;
    for row in MACHINES.lines() {
        let (head, rest) = row.split_once('|').unwrap();
        let (flags, want) = rest.split_once('|').unwrap();
        let mut bundle = bundle.clone();
        bundle.spec_backend = head.get(2..).map(String::from);
        let m = machine(&head[..1], flags, &bundle);
        let g = [m.device_memory_bytes, m.host_memory_bytes].map(|x| x >> 30);
        let (b, a, d, s) = (&m.backend, &m.device_arch, &m.device, m.shares_host_memory);
        let (n, fab) = (m.nodes, m.fabric.as_deref().unwrap_or("-"));
        let got = format!("{b} {a} {d} {n} {fab} {s} {g:?}");
        assert_eq!(got, want, "{row}");
    }
    let empty = RecipeCmd::parse(&["--backend".into(), String::new()], &|_| None).unwrap();
    let err = machine_from(&probe("d"), &empty, &bundle).unwrap_err();
    assert!(err.to_string().contains("backend is required"), "{err}");
    let specs = "--backend cuda|--backend metal|--backend host|--arch sm_121|--arch gfx1100|--backend cuda --arch sm_121 --vram-gib 128|--backend cuda --arch sm_86 --vram-gib 24|--backend metal --vram-gib 64|--backend metal --vram-gib 16 --host-gib 24";
    for spec in specs.split('|') {
        let [d, m, r] = ["d", "m", "r"].map(|p| machine(p, spec, &bundle));
        assert!(d == m && m == r, "{spec}");
    }
}

#[test]
fn v2_render() {
    let state = demo("cmd-v2-render", &vectors());
    let m = machine("d", "", &state.bundle);
    let out = v2::resolve(&state.bundle, &state.extra, &m, &state.ask).unwrap();
    let json = render_v2(&state.bundle, &out, &state.ask, false, true).unwrap();
    let js: Value = serde_json::from_str(&json).unwrap();
    assert!(js["ram_step"] == 32 && js["class"] == "cuda.sm_120.32g.1x");
    for key in ["options", "stops", "layers"] {
        assert!(!js[key].as_array().unwrap().is_empty(), "{key}");
    }
}

/// Tuned text and the list marker.
#[test]
fn v2_tuned_text() {
    let vecs = vectors();
    let state = demo("cmd-v2-tuned", &vecs);
    let m = machine("d", "", &state.bundle);
    let ask = Ask::default();
    let show = |id: &str, overlays| {
        let model = vecs["models"][id].clone();
        let bundle = Bundle {
            model,
            overlays,
            ..state.bundle.clone()
        };
        let out = v2::resolve(&bundle, &[], &m, &ask).unwrap();
        [false, true].map(|l| render_v2(&bundle, &out, &ask, l, false).unwrap())
    };
    let doc = vecs["overlays"]["demo-tuned"].clone();
    let [text, list] = show("demo-tuned", vec![v2::OverlayDoc { doc, remote: false }]);
    assert!(text.contains(r#""name": "k4""#) && text.contains("Tuned recipe."));
    assert!(list.contains("* k4 [quality] K4 (kv=fp8, slots=4) tuned\n"));
    assert!(list.contains("K2 (kv=bf16, slots=1)\n"));
    let [text, _] = show("demo-tuned", vec![]);
    assert!(text.contains("Not tuned for this machine."));
    let [text, list] = show("demo-det", vec![]);
    assert!(!text.contains("uned") && !list.contains("uned"));
}

/// `recipe` prints a `model.json` that serves what the TOML did.
#[test]
fn recipe_output_reloads() {
    let text = "name = \"Local Demo\"\nmodule = \"m.wasm\"\nscript = \"s.js\"\nnames = \"n.toml\"\n\
        [weights]\npath = \"w\"\n[lower]\ncompute = \"bf16\"\n[serve]\ntask = \"image\"\nslots = 2\n\
        [config.pipeline]\nsteps = 4\n";
    let dir = toml_dir("cmd-recipe-reload", text);
    let recipe = Recipe::read(&dir).unwrap();
    let printed = render(&recipe, None, &Host::default(), false, false).unwrap();
    std::fs::remove_file(dir.join("recipe.toml")).unwrap();
    std::fs::write(dir.join("model.json"), printed).unwrap();
    let mut want = recipe.clone();
    // The id is a slug: the name stays served.
    want.name = "local-demo".into();
    want.serve
        .insert("served_model_name".into(), "Local Demo".into());
    let got = v2::read(&dir).unwrap();
    assert_eq!(format!("{got:?}"), format!("{want:?}"));
}

#[test]
fn renders_effective() {
    let raw = Recipe::parse(SAMPLE, Path::new("/demo/recipe.toml")).unwrap();
    let host_p1 = Host {
        backend: "cuda".into(),
        arch: "sm_120a".into(),
        device: "NVIDIA RTX PRO 6000".into(),
        gpus: 1,
        vram_bytes: 96u64 << 30,
        host_bytes: 256u64 << 30,
        integrated: false,
    };
    let printed = render(&raw, None, &host_p1, false, false).unwrap();
    let parts = r#""name": "p1"|Profile p1 (auto)|"slots": 4|"mtp": 3|"summary": "1x Blackwell""#;
    assert!(parts.split('|').all(|s| printed.contains(s)), "{printed}");
    let json_out = render(&raw, Some("p2"), &host_p1, false, true).unwrap();
    let v: Value = serde_json::from_str(&json_out).unwrap();
    assert!(v["profile"] == "p2" && v["selection"] == "explicit" && v["filter_matches"] == false);
    assert!(v["serve"]["slots"] == 11 && v["serve"].get("mtp").is_none());
    let list_out = render(&raw, None, &host_p1, true, false).unwrap();
    assert!(list_out.contains("* p1 [match]") && list_out.contains("  p2 [no match:"));
}
