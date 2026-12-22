use crate::recipe::{RecipeCmd, machine_from, render, render_v2};
use crate::size::Specs;
use crate::source::{OpenedRecipe, Origin, open_any, split};
use std::path::Path;
use tessera_engine::Memory;
use tessera_recipe::{Host, REMOTE_ALLOW, REMOTE_CHECKED, REMOTE_EXTRA, Recipe};
use tessera_tasks::task::Task as _;

const SAMPLE: &str = concat!(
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
    let (origin, rest) = split(&argv(cmd)).unwrap();
    assert!(matches!(origin, Some(Origin::Profiled(_, _))) && rest == ["recipe", "--json"]);
    assert!(split(&argv("--profile fast serve")).is_err());
    let opened = open_any(&origin.unwrap()).unwrap();
    assert!(
        matches!(opened, Some(OpenedRecipe::V1 { profile, .. }) if profile.as_deref() == Some("fast"))
    );
}

/// `probe[:recipe backend]|flags|machine`, sizes in GiB.
const MACHINES: &str = include_str!("recipe_machines.txt");

fn argv(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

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

#[test]
fn v2_render() {
    let dir = tessera_testkit::scratch("cmd-v2");
    std::fs::create_dir_all(&dir).unwrap();
    let vecs: serde_json::Value =
        serde_json::from_str(include_str!("../../recipe/src/resolve-vectors.json")).unwrap();
    for (file, key) in [("model.json", "models"), ("overlays.json", "overlays")] {
        std::fs::write(dir.join(file), vecs[key]["demo-llm"].to_string()).unwrap();
    }
    let d = dir.display();
    let args = format!("--recipe {d} --variant k4 --component spec=none");
    let (origin, _) = split(&argv(&args)).unwrap();
    let Some(OpenedRecipe::V2(state)) = open_any(origin.as_ref().unwrap()).unwrap() else {
        panic!("expected v2");
    };
    let flags = |f: &str| RecipeCmd::parse(&argv(f), &|_| None).unwrap();
    for row in MACHINES.lines() {
        let (head, rest) = row.split_once('|').unwrap();
        let (f, want) = rest.split_once('|').unwrap();
        let mut bundle = state.bundle.clone();
        bundle.spec_backend = head.get(2..).map(String::from);
        let m = machine_from(&probe(&head[..1]), &flags(f), &bundle, Memory::Device).unwrap();
        let g = [m.device_memory_bytes, m.host_memory_bytes].map(|x| x >> 30);
        let r = [m.room_bytes, m.host_room_bytes].map(|x| x >> 30);
        let (b, a, d, s) = (&m.backend, &m.device_arch, &m.device, m.shares_host_memory);
        let (n, fab) = (m.nodes, m.fabric.as_deref().unwrap_or("-"));
        let got = format!("{b} {a} {d} {n} {fab} {s} {g:?} {r:?}");
        assert_eq!(got, want, "{row}");
    }
    let empty = RecipeCmd::parse(&["--backend".into(), String::new()], &|_| None).unwrap();
    let err = machine_from(&probe("d"), &empty, &state.bundle, Memory::Device).unwrap_err();
    assert!(err.to_string().contains("backend is required"), "{err}");
    let specs = "--backend cuda|--backend metal|--backend host|--arch sm_121|--arch gfx1100|--backend cuda --arch sm_121 --vram-gib 128|--backend cuda --arch sm_86 --vram-gib 24|--backend metal --vram-gib 64|--backend metal --vram-gib 16 --host-gib 24";
    for spec in specs.split('|') {
        let m = |p| machine_from(&probe(p), &flags(spec), &state.bundle, Memory::Device).unwrap();
        assert!(m("d") == m("m") && m("m") == m("r"), "{spec}");
    }
    let disc = "--backend cuda --arch sm_86 --vram-gib 24";
    let res = |b| tessera_engine::device_reserve(b, false);
    for (f, mem, d, rb, rv, eb, cls) in [
        (
            "",
            Memory::Device,
            32u64,
            (30 << 30) - res(30 << 30),
            0,
            (32 << 30) - res(32 << 30),
            "cuda.sm_120.32g.1x",
        ),
        (
            disc,
            Memory::Device,
            24,
            24 << 30,
            res(24 << 30),
            (24 << 30) - res(24 << 30),
            "cuda.sm_86.24g.1x",
        ),
        (
            disc,
            Memory::Bytes(14 << 30),
            24,
            14 << 30,
            0,
            14 << 30,
            "cuda.sm_86.24g.1x",
        ),
        (
            disc,
            Memory::Bytes(32 << 30),
            24,
            (24 << 30) - res(24 << 30),
            0,
            32 << 30,
            "cuda.sm_86.24g.1x",
        ),
    ] {
        let mut m = machine_from(&probe("d"), &flags(f), &state.bundle, mem).unwrap();
        let once = m.clone();
        crate::machine::cap_room(&mut m, mem);
        assert_eq!(m, once, "{f} {mem:?}");
        let out = tessera_recipe::v2::resolve(&state.bundle, &state.extra, &m, &state.ask).unwrap();
        let json = render_v2(&state.bundle, &out, &state.ask, mem, false, true).unwrap();
        let js: serde_json::Value = serde_json::from_str(&json).unwrap();
        let (db, jm) = (d << 30, &js["machine"]);
        assert!(m.device_memory_bytes == db && m.room_bytes == rb && js["ram_step"] == d);
        assert!(js["class"] == cls && jm["device_memory_bytes"] == db && jm["room_bytes"] == rb);
        assert_eq!(
            (
                jm["reserve_bytes"].as_u64(),
                jm["engine_budget_bytes"].as_u64()
            ),
            (Some(rv), Some(eb)),
            "{f} {mem:?}"
        );
        if f.is_empty() {
            let full = |k: &str| !js[k].as_array().unwrap().is_empty();
            assert!(full("options") && full("envelope") && full("layers"));
            let toml = render_v2(&state.bundle, &out, &state.ask, mem, false, false).unwrap();
            assert!(
                toml.contains("# class: cuda.sm_120.32g.1x")
                    && toml.contains("# variant: k4 (quality)\n# Auto-sized, not tested\n")
            );
        }
    }
    // Provenance text, list marker, and launch note.
    let (m32, ea) = (
        machine_from(&probe("d"), &flags(""), &state.bundle, Memory::Device).unwrap(),
        tessera_recipe::v2::Ask::default(),
    );
    let chk = |m: &str, ov: Option<&str>| {
        let b = tessera_recipe::v2::Bundle {
            model: vecs["models"][m].clone(),
            overlays: ov
                .map(|k| tessera_recipe::v2::OverlayDoc {
                    doc: vecs["overlays"][k].clone(),
                    remote: false,
                })
                .into_iter()
                .collect(),
            ..state.bundle.clone()
        };
        let o = tessera_recipe::v2::resolve(&b, &[], &m32, &ea).unwrap();
        (
            render_v2(&b, &o, &ea, Memory::Device, false, false).unwrap(),
            render_v2(&b, &o, &ea, Memory::Device, true, false).unwrap(),
        )
    };
    let ((tt, lt), (td, ld)) = (chk("demo-v21", Some("demo-v21")), chk("demo-det", None));
    assert!(
        tt.contains("# variant: k3 (fast)\n# Tested recipe\n")
            && lt.contains("* k3 [fast] K3 (kv=fp8, slots=4) tested\n")
            && !lt.contains("K4 (kv=fp8, slots=2) tested")
    );
    assert!(!td.contains("Tested recipe") && !td.contains("Auto-sized") && !ld.contains(" tested"));
    struct Cap(std::sync::Mutex<Vec<String>>);
    impl tessera_engine::progress::Report for Cap {
        fn report(&self, _: &tessera_engine::progress::Event) {}
        fn note(&self, t: &str) {
            self.0.lock().unwrap().push(t.into());
        }
    }
    let st = tessera_frontend_settings::read();
    let cur =
        crate::machine::v2_machine(&crate::size::specs(&st), None, None, None, st.memory).unwrap();
    let (step, dl) = (
        tessera_recipe::v2::classify(&cur).unwrap().ram_step,
        tessera_testkit::scratch("cmd-v21-launch"),
    );
    std::fs::create_dir_all(&dl).unwrap();
    let wf = |f, v: serde_json::Value| std::fs::write(dl.join(f), v.to_string()).unwrap();
    wf(
        "model.json",
        serde_json::json!({"schema": "2.1.0", "kind": "model", "model": {"id": "l21", "native_max_model_len": 4096, "min_context": 1024, "target_context": 2048, "max_slots": 4}, "base": {"serve": {"task": "embed"}}, "kv": {"ladder": ["fp8"], "bytes_per_token": {"fp8": 1}}, "variants": [{"name": "k4", "default": true, "weights": {"path": "."}, "size": {"device_bytes": 1024}}]}),
    );
    wf(
        "overlays.json",
        serde_json::json!({"schema": "2.1.0", "kind": "overlays", "model_id": "l21", "overlays": {cur.backend: {"scoped": [{"for": {"variant": "k4", "nodes": 1}, "tested": {"variant": "k4", "ram_step": step, "min_room_bytes": 0, "kv_dtype": "fp8", "slots": 1, "kv_cache_tokens": 2048, "max_model_len": 2048}}]}}}),
    );
    let launch = |fl: &[String]| {
        let cap = std::sync::Arc::new(Cap(Default::default()));
        let src = crate::source::Source::open(
            Some(Origin::Recipe(dl.display().to_string())),
            tessera_engine::progress::Progress::new(cap.clone()),
        )
        .unwrap();
        let _ = (
            src.serve_probe(fl).unwrap(),
            src.serve_options_ranked(fl, Default::default(), None)
                .unwrap(),
        );
        cap.0.lock().unwrap().clone()
    };
    assert!(
        launch(&[]) == ["tesserax: Tested recipe"]
            && launch(&argv("--slots 2")) == ["tesserax: Auto-sized, not tested"]
    );
    assert_eq!(
        [None, Some(2048), Some(1984)]
            .map(|a| crate::source::launch_note(true, Some(2048), a) == "tesserax: Tested recipe"),
        [true, true, false]
    );
    wf(
        "model.json",
        serde_json::json!({"schema": "2.1.0", "kind": "model", "model": {"id": "l21n"}, "base": {"serve": {"task": "embed"}}, "variants": [{"name": "fp16", "default": true, "weights": {"path": "."}, "size": {"device_bytes": 1024}}]}),
    );
    let _ = std::fs::remove_file(dl.join("overlays.json"));
    assert!(launch(&[]).is_empty());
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
    let v: serde_json::Value = serde_json::from_str(&json_out).unwrap();
    assert!(v["profile"] == "p2" && v["selection"] == "explicit" && v["filter_matches"] == false);
    assert!(v["serve"]["slots"] == 11 && v["serve"].get("mtp").is_none());
    let list_out = render(&raw, None, &host_p1, true, false).unwrap();
    assert!(list_out.contains("* p1 [match]") && list_out.contains("  p2 [no match:"));
}

/// A recipe `mtp = "auto"` reaches `--mtp` as a valid value.
#[test]
fn mtp_auto_parses() {
    let text = SAMPLE.replace("mtp = 3", "mtp = \"auto\"");
    let recipe = Recipe::parse(&text, Path::new("/demo/recipe.toml")).unwrap();
    let flags = recipe.flags();
    let (flag, value) = flags.iter().find(|(f, _)| f == "--mtp").unwrap();
    let mut o = tessera_serve::start::Options::default();
    assert!(o.flag(flag, value.clone().unwrap()).is_some());
    assert!(o.flag("--mtp", "0".into()).is_none());
    assert!(o.flag("--mtp", "bogus".into()).is_none());
}

/// Every serve flag must be classified for remote recipes.
#[test]
fn remote_flags_classified() {
    use std::collections::BTreeSet;
    use tessera_serve::{ranks, start};
    let loc: BTreeSet<&str> = "also api_key api_key_file asr bounded_kv_pool clip codec_path \
        cors_origin dense_overlay diarizer group head host join_timeout kernel_cache lora max_body mentat \
        mentat_shape overlay peer_port peers port port_file rank ranks recall_embed recall_lru_mb \
        recall_max_chars recall_store recall_tier recall_top_k ring script tclass \
        trust_chat_template tts tune vad verbs"
        .split_whitespace()
        .collect();
    let allow: BTreeSet<&str> = REMOTE_ALLOW.iter().copied().collect();
    let chk: BTreeSet<&str> = REMOTE_CHECKED.iter().copied().collect();
    assert!(allow.is_disjoint(&chk) && allow.is_disjoint(&loc) && chk.is_disjoint(&loc));
    let mut known: BTreeSet<String> = tessera_serve::task::SERVE_ENTRIES
        .iter()
        .flat_map(|e| e.flags)
        .map(|f| f.name.trim_start_matches("--").replace('-', "_"))
        .collect();
    let text = format!("{} {}", start::flags(), ranks::FLAGS);
    for t in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-')) {
        if let Some(n) = t.strip_prefix("--").filter(|n| !n.is_empty()) {
            known.insert(n.replace('-', "_"));
        }
    }
    let ok = |s: &str| allow.contains(s) || chk.contains(s) || loc.contains(s);
    for s in &known {
        assert!(ok(s), "unclassified `{s}`");
    }
    for list in [REMOTE_ALLOW, REMOTE_CHECKED, REMOTE_EXTRA] {
        assert!(list.iter().all(|s| known.contains(*s)));
    }
}
