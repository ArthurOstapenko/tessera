use crate::recipe::{RecipeCmd, machine_from, render, render_v2};
use crate::size::Specs;
use crate::source::{OpenedRecipe, Origin, V2State, open_any, split};
use crate::source_test::{recipe_dir, ws};
use serde_json::Value;
use std::path::Path;
use tessera_engine::Memory;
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
    let cmd = "--recipe recipe/gemma-4-e4b.toml --profile fast recipe --json";
    let (origin, rest) = split(&ws(cmd)).unwrap();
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
fn machine(p: &str, spec: &str, bundle: &Bundle, memory: Memory) -> Machine {
    let flags = RecipeCmd::parse(&ws(spec), &|_| None).unwrap();
    machine_from(&probe(p), &flags, bundle, memory).unwrap()
}

#[test]
fn v2_machines() {
    let bundle = demo("cmd-v2-machines", &vectors()).bundle;
    for row in MACHINES.lines() {
        let (head, rest) = row.split_once('|').unwrap();
        let (flags, want) = rest.split_once('|').unwrap();
        let mut bundle = bundle.clone();
        bundle.spec_backend = head.get(2..).map(String::from);
        let m = machine(&head[..1], flags, &bundle, Memory::Device);
        let g = [m.device_memory_bytes, m.host_memory_bytes].map(|x| x >> 30);
        let r = [m.room_bytes, m.host_room_bytes].map(|x| x >> 30);
        let (b, a, d, s) = (&m.backend, &m.device_arch, &m.device, m.shares_host_memory);
        let (n, fab) = (m.nodes, m.fabric.as_deref().unwrap_or("-"));
        let got = format!("{b} {a} {d} {n} {fab} {s} {g:?} {r:?}");
        assert_eq!(got, want, "{row}");
    }
    let empty = RecipeCmd::parse(&["--backend".into(), String::new()], &|_| None).unwrap();
    let err = machine_from(&probe("d"), &empty, &bundle, Memory::Device).unwrap_err();
    assert!(err.to_string().contains("backend is required"), "{err}");
    let specs = "--backend cuda|--backend metal|--backend host|--arch sm_121|--arch gfx1100|--backend cuda --arch sm_121 --vram-gib 128|--backend cuda --arch sm_86 --vram-gib 24|--backend metal --vram-gib 64|--backend metal --vram-gib 16 --host-gib 24";
    for spec in specs.split('|') {
        let [d, m, r] = ["d", "m", "r"].map(|p| machine(p, spec, &bundle, Memory::Device));
        assert!(d == m && m == r, "{spec}");
    }
}

#[test]
fn v2_render() {
    let state = demo("cmd-v2-render", &vectors());
    let disc = "--backend cuda --arch sm_86 --vram-gib 24";
    let gib = |n: u64| n << 30;
    let res = |b| tessera_engine::device_reserve(b, false);
    let less = |b| b - res(b);
    let (dev, cap) = (Memory::Device, |n| Memory::Bytes(gib(n)));
    // Memory, installed GiB, room, reserve and budget.
    for (f, mem, d, room, reserve, budget) in [
        ("", dev, 32, less(gib(30)), 0, less(gib(32))),
        (disc, dev, 24, gib(24), res(gib(24)), less(gib(24))),
        (disc, cap(14), 24, gib(14), 0, gib(14)),
        (disc, cap(32), 24, less(gib(24)), 0, gib(32)),
    ] {
        let class = ["cuda.sm_86.24g.1x", "cuda.sm_120.32g.1x"][usize::from(f.is_empty())];
        let mut m = machine("d", f, &state.bundle, mem);
        let once = m.clone();
        crate::machine::cap_room(&mut m, mem);
        assert_eq!(m, once, "{f} {mem:?}");
        assert!(m.device_memory_bytes == gib(d) && m.room_bytes == room);
        let out = v2::resolve(&state.bundle, &state.extra, &m, &state.ask).unwrap();
        let show = |json| render_v2(&state.bundle, &out, &state.ask, mem, false, json).unwrap();
        let js: Value = serde_json::from_str(&show(true)).unwrap();
        assert!(js["ram_step"] == d && js["class"] == class, "{f} {mem:?}");
        for (key, want) in [
            ("device_memory_bytes", gib(d)),
            ("room_bytes", room),
            ("reserve_bytes", reserve),
            ("engine_budget_bytes", budget),
        ] {
            assert_eq!(js["machine"][key], want, "{f} {mem:?} {key}");
        }
        if f.is_empty() {
            for key in ["options", "envelope", "layers"] {
                assert!(!js[key].as_array().unwrap().is_empty(), "{key}");
            }
            let toml = show(false);
            assert!(toml.contains("# class: cuda.sm_120.32g.1x"));
            assert!(toml.contains("# variant: k4 (quality)\n# Auto-sized, not tested\n"));
        }
    }
}

/// Provenance text and the list marker.
#[test]
fn v2_provenance() {
    let vecs = vectors();
    let state = demo("cmd-v2-tested", &vecs);
    let m = machine("d", "", &state.bundle, Memory::Device);
    let ask = Ask::default();
    let show = |id: &str, overlays| {
        let model = vecs["models"][id].clone();
        let bundle = Bundle {
            model,
            overlays,
            ..state.bundle.clone()
        };
        let out = v2::resolve(&bundle, &[], &m, &ask).unwrap();
        [false, true].map(|l| render_v2(&bundle, &out, &ask, Memory::Device, l, false).unwrap())
    };
    let doc = vecs["overlays"]["demo-v21"].clone();
    let [text, list] = show("demo-v21", vec![v2::OverlayDoc { doc, remote: false }]);
    assert!(text.contains("# variant: k3 (fast)\n# Tested recipe\n"));
    assert!(list.contains("* k3 [fast] K3 (kv=fp8, slots=4) tested\n"));
    assert!(!list.contains("K4 (kv=fp8, slots=2) tested"));
    let [text, list] = show("demo-det", vec![]);
    assert!(!text.contains("Tested recipe") && !text.contains("Auto-sized"));
    assert!(!list.contains(" tested"));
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
    let toml_out = render(&raw, None, &host_p1, false, false).unwrap();
    for s in "# profile: p1 (auto)|# filter: matched|slots = 4|mtp = 3".split('|') {
        assert!(toml_out.contains(s), "{s}");
    }
    let json_out = render(&raw, Some("p2"), &host_p1, false, true).unwrap();
    let v: Value = serde_json::from_str(&json_out).unwrap();
    assert!(v["profile"] == "p2" && v["selection"] == "explicit" && v["filter_matches"] == false);
    assert!(v["serve"]["slots"] == 11 && v["serve"].get("mtp").is_none());
    let list_out = render(&raw, None, &host_p1, true, false).unwrap();
    assert!(list_out.contains("* p1 [match]") && list_out.contains("  p2 [no match:"));
}
