use crate::machine::v2_machine;
use crate::source::{
    OpenedRecipe::{V1, V2},
    Origin, P2pFlags, Source, kindling_arch, open_side, router_origin, split, split_flags,
};
use serde_json::{Value, json};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use tessera_engine::Memory::Device;
use tessera_engine::progress::{Event, Progress, Report};
use tessera_recipe::v2;
use tessera_serve::{ranks::Ranks, start::Options};

const GLM53: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/recipes/glm53-moe"
);

pub(crate) fn ws(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

pub(crate) fn fresh(name: &str) -> PathBuf {
    let dir = tessera_testkit::scratch(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A fresh folder that holds each JSON file.
pub(crate) fn recipe_dir(name: &str, files: &[(&str, Value)]) -> PathBuf {
    let dir = fresh(name);
    for (file, doc) in files {
        std::fs::write(dir.join(file), doc.to_string()).unwrap();
    }
    dir
}

/// The recipe in `dir`, opened.
pub(crate) fn open_dir(dir: &Path) -> Source {
    let origin = Origin::Recipe(dir.display().to_string());
    Source::open(Some(origin), Progress::default()).unwrap()
}

/// Two ranks on loopback listeners, and their `--peers` value.
pub(crate) fn rank_pair() -> ([Ranks; 2], String) {
    let ports = [(); 2].map(|()| tessera_testkit::tcp_bind().unwrap());
    let addr = |l: &TcpListener| l.local_addr().unwrap().to_string();
    let peers = ports.each_ref().map(addr).join(",");
    let mut rank = 0..;
    let ranks = ports.map(|port| {
        let mut o = Options::default();
        o.flag("--rank", rank.next().unwrap().to_string()).unwrap();
        o.flag("--peers", peers.clone()).unwrap();
        o.ranks.listen(port);
        o.ranks
    });
    (ranks, peers)
}

fn origin(v: &str) -> Option<Origin> {
    split(&ws(&format!("--model {v}"))).ok()?.0
}

#[test]
fn parses_hub_models() {
    let hub = |v| match origin(v) {
        Some(Origin::Hub(s)) => s,
        _ => String::new(),
    };
    assert_eq!(hub("hf:Qwen/Qwen3-0.6B"), "Qwen/Qwen3-0.6B");
    assert_eq!(hub("hf:a/b@main"), "a/b@main");
    assert!(matches!(origin("models/qwen"), Some(Origin::Model(_))));
    for bad in ["hf:", "hf:a", "hf:a/", "hf:a/b/c", "hf:a/b@"] {
        assert!(origin(bad).is_none(), "{bad}");
    }
}

#[test]
fn pairs_model_override() {
    let cache = || Some(tessera_testkit::scratch("recipes"));
    let mut s = open_dir(Path::new(GLM53));
    s.cache = cache();
    let opts = s.options(&[]).unwrap();
    let l = opts.lower.unwrap();
    let names: Vec<&str> = l.rules.iter().map(|r| r.name).collect();
    assert!(names == ["glm53_moe"] && l.favor.as_deref() == Some("glm53_moe"));
    assert!(opts.module.is_some());
    let def = Source::open_or_kind(None, None, Progress::default()).unwrap();
    let def = def.recipe.unwrap();
    assert!(def.weights.hf.is_some() && def.flags().iter().any(|(f, _)| f == "--manifest"));
    let paired = |cmd: &str, cache| {
        let (orig, rest) = split(&ws(cmd)).unwrap();
        assert!(rest.is_empty() && matches!(orig, Some(Origin::Paired(_, _))));
        let mut s = Source::open(orig, Progress::default()).unwrap();
        s.cache = cache;
        s.options(&[]).unwrap()
    };
    let lw = Path::new("local/weights");
    for cmd in [
        "--recipe recipe/gemma-4-e4b.toml --model local/weights",
        "--model local/weights --recipe recipe/gemma-4-e4b.toml",
    ] {
        let o = paired(cmd, None);
        assert!(o.model == lw && o.name.as_deref() == Some("gemma-4-e4b") && o.kv_dtype.is_none());
    }
    let o = paired(&format!("--recipe {GLM53} --model local/weights"), cache());
    assert!(o.model == lw && o.module.is_some());
    assert_eq!(o.lower.unwrap().favor.as_deref(), Some("glm53_moe"));
    assert!(split(&ws("--recipe gemma-4-e4b --recipe qwen3-0.6b")).is_err());
    assert!(split(&ws("--model a --model b")).is_err());
}

#[test]
fn parses_router_origin() {
    let ro = router_origin;
    let of = |value: &str| split(&ws(&format!("--recipe {value}"))).unwrap().0.unwrap();
    for (value, spec) in [
        ("gemma-4-e4b", "gemma-4-e4b"),
        ("m:cuda:2x@feat/x", "m:cuda:2x@feat/x"),
        ("catalog:m", "m"),
        ("kindling:m:metal", "m:metal"),
    ] {
        let got = of(value);
        assert!(matches!(got, Origin::Kindling(s) if s == spec), "{value}");
    }
    let path = of("recipe");
    assert!(matches!(path, Origin::Recipe(_)), "an existing path wins");
    let missing = open_side(Some(&of("missing.toml")), None).err().unwrap();
    assert!(missing.to_string().contains("missing.toml"));
    assert!(matches!(ro("hf:Qwen/Qwen3-0.6B"), Ok(Origin::Hub(s)) if s == "Qwen/Qwen3-0.6B"));
    assert!(ro("hf:bad").is_err() && matches!(ro("qwen3-0.6b"), Ok(Origin::Kindling(_))));
    for recipe in [
        GLM53,
        "git+https://x/r#0123456789abcdef0123456789abcdef01234567",
    ] {
        assert!(matches!(ro(recipe), Ok(Origin::Recipe(_))), "{recipe}");
    }
    assert!(matches!(ro("models/qwen"), Ok(Origin::Model(_))));
    assert_eq!(kindling_arch("host", "cpu"), std::env::consts::ARCH);
    assert_eq!(kindling_arch("cuda", "sm_75"), "sm_75");
}

#[test]
fn v2_flags_override() {
    let sp = |s: &str| split(&ws(s));
    let cmd = "--recipe kindling:qwen4 --recipe-overlay a.json --variant k4 --component ple=nf4_row --slots 4 --kv-dtype fp8 serve --max-model-len 131072";
    let (o, r) = sp(cmd).unwrap();
    assert!(matches!(o, Some(Origin::Selected(_, _))));
    assert_eq!(r, ["serve", "--max-model-len", "131072"]);
    let bads = "--variant k4 serve|--recipe m --component bad serve|--kv-dtype fp8 serve";
    for bad in bads.split('|') {
        assert!(sp(bad).is_err(), "{bad}");
    }
    let (v1p, _) = sp("--recipe recipe/gemma-4-e4b.toml --slots 4 serve").unwrap();
    assert!(open_side(v1p.as_ref(), None).is_err());
    let cache = fresh("v2-g");
    let index = cache.join("kindling/main/index.v2.json");
    std::fs::create_dir_all(index.parent().unwrap()).unwrap();
    std::fs::write(&index, r#"{"schema":"2.0.0","models":{}}"#).unwrap();
    let side = |id: &str| open_side(Some(&Origin::Kindling(id.into())), Some(&cache));
    let fallback = side("minimax-h3").unwrap();
    assert!(matches!(fallback, Some(V1 { recipe, .. }) if recipe.name == "minimax-h3"));
    for miss in ["unknown-model", "minimax-h3:cuda", "minimax-h3@main"] {
        assert!(side(miss).is_err(), "{miss}");
    }
    std::fs::write(&index, "{bad").unwrap();
    assert!(side("minimax-h3").is_err());
    let doc = json!({"schema": "2.0.0", "kind": "model", "model": {"id": "tiny", "native_max_model_len": 1048576, "min_context": 131072, "target_context": 262144, "max_slots": 16}, "kv": {"ladder": ["fp8"], "bytes_per_token": {"fp8": 1}}, "variants": [{"name": "k4", "default": true, "min_kv": "fp8", "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 1000000}}]});
    let tiny = recipe_dir("v2-t", &[("model.json", doc)]);
    let nv2 = recipe_dir("v2-n", &[("model.json", json!({"weights": true}))]);
    let (td, nd) = (tiny.display().to_string(), nv2.display().to_string());
    let orig = sp(&format!("--recipe {td} --model local/w")).unwrap().0;
    let src = Source::open(orig, Progress::default()).unwrap();
    let flags = ws("--max-model-len 131072 --kv-cache-tokens 262144");
    let opts = src.options(&flags).unwrap();
    assert!(opts.max_model_len == 131072 && opts.kv_cache_tokens == Some(262144));
    assert!(matches!(router_origin(&td), Ok(Origin::Recipe(_))));
    assert!(matches!(router_origin(&nd), Ok(Origin::Model(_))));
    let git = |a: &str| {
        let mut c = std::process::Command::new("git");
        let o = c.arg("-C").arg(&tiny).args(ws(a)).output().unwrap();
        assert!(o.status.success(), "{a}");
        String::from_utf8_lossy(&o.stdout).trim().to_string()
    };
    let cmds = "init -q|config user.email t@t|config user.name t|add model.json|commit -q -m i";
    for c in cmds.split('|') {
        git(c);
    }
    let url = format!("git+file://{td}#{}", git("rev-parse HEAD"));
    let got = open_side(Some(&Origin::Recipe(url)), Some(&cache)).unwrap();
    assert!(matches!(got, Some(V2(s)) if s.bundle.remote));
    let mut s2 = open_dir(&tiny);
    assert!(s2.early_preflight(&[]).unwrap());
    // Reject :Nx rank conflicts and missing peers on serve.
    s2.v2.as_mut().unwrap().bundle.spec_count = Some(2);
    let b2 = &s2.v2.as_ref().unwrap().bundle;
    let specs = crate::size::specs(&tessera_frontend_settings::read());
    let ce = v2_machine(&specs, Some(4), None, Some(b2), Device).unwrap_err();
    assert!(ce.to_string().contains("conflicts with 4 ranks"), "{ce}");
    let pe = s2.serve_probe(&[]).err().unwrap();
    assert!(pe.to_string().contains("requires --peers"), "{pe}");
}

/// The room picks the variant, and its manifest follows.
#[test]
fn v2_room_picks_variant() {
    let specs = crate::size::specs(&tessera_frontend_settings::read());
    let room = crate::size::room(&specs);
    let res = tessera_engine::device_reserve(room, specs.integrated);
    let u = room.saturating_sub(res);
    let bpt = (u / 32768).max(1);
    let (bsz, ssz) = (u.saturating_sub(4096 * bpt), u.saturating_sub(16384 * bpt));
    let doc = json!({"schema": "2.0.0", "kind": "model", "model": {"id": "two", "native_max_model_len": 131072, "min_context": 131072, "target_context": 131072, "max_slots": 4}, "kv": {"ladder": ["fp8"], "bytes_per_token": {"fp8": bpt}}, "variants": [{"name": "big", "default": true, "serve": {"manifest": "big-m"}, "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": bsz}}, {"name": "small", "serve": {"manifest": "small-m"}, "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": ssz}}]});
    let two = recipe_dir("v2-2", &[("model.json", doc)]);
    let cmd = format!("--recipe {} --model hf:acme/m", two.display());
    let mut hub = Source::open(split(&ws(&cmd)).unwrap().0, Progress::default()).unwrap();
    hub.cache = None;
    let err = hub.options(&[]).err().unwrap().to_string();
    assert!(err.contains("does not fit"), "{err}");
    let fl8 = ws("--max-model-len 8192 --slots 1 --kv-dtype fp8");
    let hm = |r| hub.hub_manifest(Some(&r), &fl8);
    let r1 = hub.resolve_v2(&fl8).unwrap().unwrap();
    assert_eq!(hm(r1).as_deref(), Some("small-m"));
    let f4 = ws("--max-model-len 8192 --slots 4 --kv-dtype fp8");
    assert!(hub.resolve_v2(&f4).is_err());
    let mut m = v2_machine(&specs, None, None, None, Device).unwrap();
    m.device_memory_bytes = bsz + 16384 * bpt + res;
    for (room, want) in [(bsz + 16384 * bpt, "big-m"), (ssz + 8192 * bpt, "small-m")] {
        m.room_bytes = room;
        let r = hub.resolve_v2_on(&fl8, m.clone()).unwrap().unwrap();
        assert_eq!(hm(r).as_deref(), Some(want));
    }
}

#[test]
fn splits_p2p_flags() {
    let (o, p, r) = split_flags(&ws("--no-p2p --recipe gemma-4-e4b fetch")).unwrap();
    assert!(
        matches!(o, Some(Origin::Kindling(ref s)) if s == "gemma-4-e4b") && p.no_p2p && !p.p2p_seed
    );
    assert_eq!(r, ["fetch"]);
    let (_, p, r) = split_flags(&ws("--p2p-seed serve --no-p2p")).unwrap();
    assert!(p.no_p2p && p.p2p_seed && r == ["serve"]);
    let (_, p, r) = split_flags(&ws("serve -- --no-p2p --p2p-seed")).unwrap();
    assert!(p == P2pFlags::default() && r == ["serve", "--", "--no-p2p", "--p2p-seed"]);
}

/// A failed join names the server from the picked profile.
#[test]
fn serve_names_profile() {
    let dir = fresh("prof-mentat");
    let text = "name=\"base-name\"\n[weights]\npath=\"w\"\n[profile.auto]\nfilter={gpus=2}\n[profile.auto.serve]\nserved_model_name=\"profile-served\"\n";
    std::fs::write(dir.join("recipe.toml"), text).unwrap();
    let flags = ws("--mentat 127.0.0.1:1 --ranks 2 --join-timeout 1");
    let got = open_dir(&dir).serve_options_ranked(&flags, Default::default(), None);
    let err = got.err().unwrap().to_string();
    assert!(
        err.contains("profile-served") && !err.contains("base-name"),
        "{err}"
    );
}

/// `serve_probe` keeps `base.serve` HTTP flags for one or more nodes.
#[test]
fn probe_keeps_http() {
    let doc = json!({"schema": "2.0.0", "kind": "model", "model": {"id": "probe-http", "native_max_model_len": 4096, "min_context": 4096, "target_context": 4096, "max_slots": 4}, "base": {"serve": {"max_connections": 512, "served_model_name": "pretty-name", "api_key": "secret", "port": 9123}}, "kv": {"ladder": ["fp8"], "bytes_per_token": {"fp8": 1}}, "variants": [{"name": "k4", "default": true, "min_kv": "fp8", "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 1000000}}]});
    let sc = json!({"scoped": [{"for": {"nodes": 2}, "size": {"device_bytes": 1000000}}]});
    let ov = json!({"schema": "2.0.0", "kind": "overlays", "model": "probe-http", "overlays": {"host": sc, "cuda": sc, "metal": sc, "rocm": sc, "intel": sc}});
    let files = [("model.json", doc), ("overlays.json", ov)];
    let src = open_dir(&recipe_dir("v2-probe-http", &files));
    for flags in ["", "--rank 0 --peers 127.0.0.1:1,127.0.0.1:2"] {
        let o = src.serve_probe(&ws(flags)).unwrap();
        assert!(o.max_connections == 512 && o.port == 9123, "{flags}");
        let names = (o.name.as_deref(), o.api_key.as_deref());
        assert_eq!(names, (Some("pretty-name"), Some("secret")), "{flags}");
    }
}

/// Keeps the notes of a launch.
struct Notes(std::sync::Mutex<Vec<String>>);
impl Report for Notes {
    fn report(&self, _: &Event) {}
    fn note(&self, t: &str) {
        self.0.lock().unwrap().push(t.into());
    }
}

#[test]
fn v2_launch_notes() {
    let st = tessera_frontend_settings::read();
    let specs = crate::size::specs(&st);
    let cur = crate::machine::v2_machine(&specs, None, None, None, st.memory).unwrap();
    let step = v2::classify(&cur).unwrap().ram_step;
    let launch = |model: Value, overlays: Option<Value>, flags: &str| {
        let mut files = vec![("model.json", model)];
        files.extend(overlays.map(|o| ("overlays.json", o)));
        let dir = recipe_dir("cmd-v21-launch", &files);
        let notes = std::sync::Arc::new(Notes(Default::default()));
        let origin = Origin::Recipe(dir.display().to_string());
        let src = Source::open(Some(origin), Progress::new(notes.clone())).unwrap();
        src.serve_probe(&ws(flags)).unwrap();
        src.serve_options_ranked(&ws(flags), Default::default(), None)
            .unwrap();
        notes.0.lock().unwrap().clone()
    };
    let model = json!({"schema": "2.1.0", "kind": "model", "model": {"id": "l21", "native_max_model_len": 4096, "min_context": 1024, "target_context": 2048, "max_slots": 4}, "base": {"serve": {"task": "embed"}}, "kv": {"ladder": ["fp8"], "bytes_per_token": {"fp8": 1}}, "variants": [{"name": "k4", "default": true, "weights": {"path": "."}, "size": {"device_bytes": 1024}}]});
    let overlays = json!({"schema": "2.1.0", "kind": "overlays", "model_id": "l21", "overlays": {cur.backend: {"scoped": [{"for": {"variant": "k4", "nodes": 1}, "tested": {"variant": "k4", "ram_step": step, "min_room_bytes": 0, "kv_dtype": "fp8", "slots": 1, "kv_cache_tokens": 2048, "max_model_len": 2048}}]}}});
    let tested = launch(model.clone(), Some(overlays.clone()), "");
    assert_eq!(tested, ["tesserax: Tested recipe"]);
    let sized = launch(model, Some(overlays), "--slots 2");
    assert_eq!(sized, ["tesserax: Auto-sized, not tested"]);
    for (agreed, tested) in [(None, true), (Some(2048), true), (Some(1984), false)] {
        let note = crate::source::launch_note(true, Some(2048), agreed);
        assert_eq!(note == "tesserax: Tested recipe", tested, "{agreed:?}");
    }
    let model = json!({"schema": "2.1.0", "kind": "model", "model": {"id": "l21n"}, "base": {"serve": {"task": "embed"}}, "variants": [{"name": "fp16", "default": true, "weights": {"path": "."}, "size": {"device_bytes": 1024}}]});
    assert!(launch(model, None, "").is_empty());
}
