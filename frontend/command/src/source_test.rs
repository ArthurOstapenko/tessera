use crate::machine::v2_machine;
use crate::source::{
    OpenedRecipe::V2, Origin, P2pFlags, Source, kindling_arch, open_side, router_origin, split,
    split_flags,
};
use serde_json::{Value, json};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use tessera_engine::progress::{Event, Progress, Report};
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

/// A fresh folder that holds the TOML recipe `text`.
pub(crate) fn toml_dir(name: &str, text: &str) -> PathBuf {
    let dir = fresh(name);
    std::fs::write(dir.join("recipe.toml"), text).unwrap();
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
    let def = def.resolve_v2(&[]).unwrap().unwrap();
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
        "--recipe recipe/gemma-4-e4b.json --model local/weights",
        "--model local/weights --recipe recipe/gemma-4-e4b.json",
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
    let v1 = toml_dir("v1-slots", "name = \"v1\"\n[weights]\npath = \"w\"\n");
    let (v1p, _) = sp(&format!("--recipe {} --slots 4 serve", v1.display())).unwrap();
    assert!(open_side(v1p.as_ref(), None).is_err());
    let cache = fresh("v2-g");
    let index = cache.join("kindling/main/index.v2.json");
    std::fs::create_dir_all(index.parent().unwrap()).unwrap();
    std::fs::write(&index, r#"{"schema":"2.0.0","models":{}}"#).unwrap();
    let side = |id: &str| open_side(Some(&Origin::Kindling(id.into())), Some(&cache));
    let fallback = side("minimax-h3").unwrap();
    assert!(matches!(fallback, Some(V2(s)) if s.bundle.model_id() == Some("minimax-h3")));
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
    // Only a hand-set pool may exceed the offered slots.
    let by_hand = src.options(&ws("--slots 32 --kv-cache-tokens 4194304"));
    assert_eq!(by_hand.unwrap().slots, 32);
    let refused = src.options(&ws("--slots 32")).err().unwrap();
    assert!(refused.to_string().contains("not offered"), "{refused}");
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
    let ce = v2_machine(&specs, Some(4), None, Some(b2)).unwrap_err();
    assert!(ce.to_string().contains("conflicts with 4 ranks"), "{ce}");
    let pe = s2.serve_probe(&[]).err().unwrap();
    assert!(pe.to_string().contains("requires --peers"), "{pe}");
}

/// Installed memory picks the variant, and its manifest follows.
#[test]
fn v2_memory_picks_variant() {
    let doc = json!({"schema": "2.0.1", "kind": "model", "model": {"id": "two", "native_max_model_len": 131072}, "variants": [{"name": "big", "default": true, "serve": {"manifest": "big-m"}, "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 64u64 << 30}}, {"name": "small", "serve": {"manifest": "small-m"}, "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 32u64 << 30}}]});
    let two = recipe_dir("v2-2", &[("model.json", doc)]);
    let cmd = format!("--recipe {} --model hf:acme/m", two.display());
    let mut hub = Source::open(split(&ws(&cmd)).unwrap().0, Progress::default()).unwrap();
    hub.cache = None;
    let specs = crate::size::specs(&tessera_frontend_settings::read());
    let mut m = v2_machine(&specs, None, None, None).unwrap();
    let mut manifest = |gib: u64| {
        (m.device_memory_bytes, m.host_memory_bytes) = (gib << 30, gib << 30);
        let r = hub.resolve_v2_on(&[], m.clone());
        r.map(|r| hub.hub_manifest(r.as_ref(), &[]).unwrap())
    };
    assert_eq!(manifest(96).unwrap(), "big-m");
    assert_eq!(manifest(48).unwrap(), "small-m");
    let err = manifest(24).unwrap_err().to_string();
    assert!(
        err.contains("it needs 34.4 GB and 25.8 GB is installed"),
        "{err}"
    );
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
    let probe = open_dir(&dir).serve_probe(&flags).unwrap();
    assert_eq!(probe.name.as_deref(), Some("profile-served"));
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
    let late = src.serve_probe(&ws("--also --api-key k")).err();
    assert!(late.unwrap().to_string().starts_with("--api-key sets"));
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
    let backend = crate::size::specs(&tessera_frontend_settings::read()).backend;
    let launch = |model: Value, overlays: Option<Value>, flags: &str| {
        let mut files = vec![("model.json", model)];
        files.extend(overlays.map(|o| ("overlays.json", o)));
        let dir = recipe_dir("cmd-tuned-launch", &files);
        let notes = std::sync::Arc::new(Notes(Default::default()));
        let origin = Origin::Recipe(dir.display().to_string());
        let src = Source::open(Some(origin), Progress::new(notes.clone())).unwrap();
        src.serve_probe(&ws(flags)).unwrap();
        src.serve_options_ranked(&ws(flags), Default::default(), None)
            .unwrap();
        notes.0.lock().unwrap().clone()
    };
    let model = json!({"schema": "2.0.1", "kind": "model", "model": {"id": "lt", "native_max_model_len": 4096}, "base": {"serve": {"task": "embed"}}, "variants": [{"name": "k4", "weights": {"path": "."}}]});
    let overlays = json!({"schema": "2.0.1", "kind": "overlays", "model_id": "lt", "overlays": {backend: {"serve": {"slots": 1, "kv_cache_tokens": 2048, "max_model_len": 2048, "kv_dtype": "fp8"}}}});
    let tuned = launch(model.clone(), Some(overlays), "");
    assert_eq!(tuned, ["tesserax: Tuned recipe"]);
    let untuned = launch(model, None, "");
    assert_eq!(untuned, ["tesserax: Not tuned for this machine"]);
    let model = json!({"schema": "2.0.1", "kind": "model", "model": {"id": "lt"}, "base": {"serve": {"task": "embed"}}, "variants": [{"name": "k4", "weights": {"path": "."}}]});
    assert!(launch(model, None, "").is_empty());
}
