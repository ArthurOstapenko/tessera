use crate::source::{
    OpenedRecipe::V2, Origin, P2pFlags, Source, kindling_arch, open_side, router_origin, split,
    split_flags,
};
use crate::{machine::v2_machine, serve::OnServe, serve::Serve, task::Target};
use serde_json::{Value, json};
use std::{net::TcpListener, path::Path, path::PathBuf};
use tessera_engine::progress::{Event, Progress, Report};
use tessera_recipe::Files;
use tessera_serve::{ranks::Ranks, start::Options};
use tessera_tasks::{Error, task::Collect, task::Sink, task::Task};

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
fn open(origin: Option<Origin>) -> Source {
    Source::open_as(origin, Progress::default(), (Files::Whole, None)).unwrap()
}
/// The recipe in `dir`, opened.
pub(crate) fn open_dir(dir: &Path) -> Source {
    open(Some(Origin::Recipe(dir.display().to_string())))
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
#[test]
fn pairs_model_override() {
    let cache = || Some(tessera_testkit::scratch("recipes"));
    let (mut s, lw) = (open_dir(Path::new(GLM53)), Path::new("local/weights"));
    s.cache = cache();
    let opts = s.options(&[]).unwrap();
    let l = opts.lower.unwrap();
    let names: Vec<&str> = l.rules.iter().map(|r| r.name).collect();
    assert!(names == ["glm53_moe"] && l.favor.as_deref() == Some("glm53_moe"));
    assert!(opts.module.is_some());
    let def = Source::open_or_kind(None, None, Progress::default(), None).unwrap();
    let def = def.resolve_v2(&[]).unwrap().unwrap();
    assert!(def.weights.hf.is_some() && def.flags().iter().any(|(f, _)| f == "--manifest"));
    let paired = |cmd: &str, cache| {
        let (orig, rest) = split(&ws(cmd)).unwrap();
        assert!(rest.is_empty() && matches!(orig, Some(Origin::Paired(_, _))));
        let mut s = open(orig);
        s.cache = cache;
        s.options(&[]).unwrap()
    };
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
    let origin = |v| split(&ws(&format!("--model {v}"))).ok()?.0;
    let hub = |v| match origin(v) {
        Some(Origin::Hub(s)) => s,
        _ => String::new(),
    };
    assert!(hub("hf:Qwen/Qwen3-0.6B") == "Qwen/Qwen3-0.6B" && hub("hf:a/b@main") == "a/b@main");
    assert!(matches!(origin("models/qwen"), Some(Origin::Model(_))));
    let bad = ["hf:", "hf:a", "hf:a/", "hf:a/b/c", "hf:a/b@"];
    assert!(bad.into_iter().all(|b| origin(b).is_none()));
    let ro = router_origin;
    let of = |value: &str| split(&ws(&format!("--recipe {value}"))).unwrap().0.unwrap();
    let ks = "gemma-4-e4b=gemma-4-e4b|m:cuda:2x@feat/x=m:cuda:2x@feat/x|catalog:m=m|kindling:m:metal=m:metal";
    for (v, spec) in ks.split('|').map(|p| p.split_once('=').unwrap()) {
        assert!(matches!(of(v), Origin::Kindling(s) if s == spec), "{v}");
    }
    assert!(matches!(of("recipe"), Origin::Recipe(_)));
    let missing = open_side(Some(&of("missing.toml")), None).err().unwrap();
    assert!(missing.to_string().contains("missing.toml"));
    assert!(matches!(ro("hf:Qwen/Qwen3-0.6B"), Ok(Origin::Hub(s)) if s == "Qwen/Qwen3-0.6B"));
    assert!(ro("hf:bad").is_err() && matches!(ro("qwen3-0.6b"), Ok(Origin::Kindling(_))));
    let git = "git+https://x/r#0123456789abcdef0123456789abcdef01234567";
    for r in [GLM53, git] {
        assert!(matches!(ro(r), Ok(Origin::Recipe(_))), "{r}");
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
    assert!(bads.split('|').all(|b| sp(b).is_err()));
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
    let miss = ["unknown-model", "minimax-h3:cuda", "minimax-h3@main"];
    assert!(miss.iter().all(|m| side(m).is_err()));
    std::fs::write(&index, "{bad").unwrap();
    assert!(side("minimax-h3").is_err());
    let doc = json!({"schema": "2.0.0", "kind": "model", "model": {"id": "tiny", "native_max_model_len": 1048576, "min_context": 131072, "target_context": 262144, "max_slots": 16}, "kv": {"ladder": ["fp8"], "bytes_per_token": {"fp8": 1}}, "variants": [{"name": "k4", "default": true, "min_kv": "fp8", "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 1000000}}]});
    let tiny = recipe_dir("v2-t", &[("model.json", doc)]);
    let nv2 = recipe_dir("v2-n", &[("model.json", json!({"weights": true}))]);
    let (td, nd) = (tiny.display().to_string(), nv2.display().to_string());
    let src = open(sp(&format!("--recipe {td} --model local/w")).unwrap().0);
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
    let pe = s2.serve_probe(&[]).err().unwrap().to_string();
    assert!(pe.contains("requires --peers"), "{pe}");
}
/// Installed memory picks the variant, and its manifest follows.
#[test]
fn v2_memory_picks_variant() {
    let doc = json!({"schema": "2.0.1", "kind": "model", "model": {"id": "two", "native_max_model_len": 131072}, "variants": [{"name": "big", "default": true, "serve": {"manifest": "big-m"}, "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 64u64 << 30}}, {"name": "small", "serve": {"manifest": "small-m"}, "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 32u64 << 30}}]});
    let two = recipe_dir("v2-2", &[("model.json", doc)]);
    let cmd = format!("--recipe {} --model hf:acme/m", two.display());
    let mut hub = open(split(&ws(&cmd)).unwrap().0);
    hub.cache = None;
    let specs = crate::size::specs(&tessera_frontend_settings::read());
    let mut m = v2_machine(&specs, None, None, None).unwrap();
    let mut manifest = |gib: u64| {
        (m.device_memory_bytes, m.host_memory_bytes) = (gib << 30, gib << 30);
        let r = hub.resolve_v2_on(&[], m.clone());
        r.map(|r| hub.hub_manifest(r.as_ref(), &[]).unwrap())
    };
    assert!(manifest(96).unwrap() == "big-m" && manifest(48).unwrap() == "small-m");
    let e = manifest(24).unwrap_err().to_string();
    assert!(e.contains("it needs 34.4 GB and 25.8 GB is installed"));
}
#[test]
fn splits_p2p_flags() {
    let (o, p, r) = split_flags(&ws("--no-p2p --recipe gemma-4-e4b fetch")).unwrap();
    assert!(matches!(o, Some(Origin::Kindling(ref s)) if s == "gemma-4-e4b") && p.no_p2p);
    assert!(!p.p2p_seed && r == ["fetch"]);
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
    let e = got.err().unwrap().to_string();
    assert!(e.contains("profile-served") && !e.contains("base-name"));
}
/// `serve_probe` keeps `base.serve` HTTP flags for one or more nodes.
#[test]
fn probe_keeps_http() {
    let doc = json!({"schema": "2.0.0", "kind": "model", "model": {"id": "probe-http", "native_max_model_len": 4096, "min_context": 4096, "target_context": 4096, "max_slots": 4}, "base": {"serve": {"max_connections": 512, "served_model_name": "pretty-name", "api_key": "secret", "port": 9123}}, "kv": {"ladder": ["fp8"], "bytes_per_token": {"fp8": 1}}, "variants": [{"name": "k4", "default": true, "min_kv": "fp8", "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 1000000}}]});
    let sc = json!({"scoped": [{"for": {"nodes": 2}, "size": {"device_bytes": 1000000}}]});
    let ov = json!({"schema": "2.0.0", "kind": "overlays", "model": "probe-http", "overlays": {"host": sc, "cuda": sc, "metal": sc, "rocm": sc, "intel": sc}});
    let files = [("model.json", doc), ("overlays.json", ov)];
    let dir = recipe_dir("v2-probe-http", &files);
    let src = open_dir(&dir);
    for flags in ["", "--rank 0 --peers 127.0.0.1:1,127.0.0.1:2"] {
        let o = src.serve_probe(&ws(flags)).unwrap();
        assert!(o.max_connections == 512 && o.port == 9123, "{flags}");
        assert!((o.name.as_deref(), o.api_key.as_deref()) == (Some("pretty-name"), Some("secret")));
    }
    let late = src.serve_probe(&ws("--also --api-key k")).err();
    assert!(late.unwrap().to_string().starts_with("--api-key sets"));
    let pair = format!("--recipe {} --model local/w", dir.display());
    let two = open(split(&ws(&pair)).unwrap().0).options(&ws(&format!("--also {pair}")));
    let e = two.err().unwrap().to_string();
    assert!(e.ends_with("before the first --also"), "{e}");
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
        let p = Progress::new(notes.clone());
        let src = Source::open_as(Some(origin), p, (Files::Whole, None)).unwrap();
        let f = ws(flags);
        src.serve_probe(&f).unwrap();
        src.serve_options_ranked(&f, Default::default(), None)
            .unwrap();
        notes.0.lock().unwrap().clone()
    };
    let model = json!({"schema": "2.0.1", "kind": "model", "model": {"id": "lt", "native_max_model_len": 4096}, "base": {"serve": {"task": "embed"}}, "variants": [{"name": "k4", "weights": {"path": "."}}]});
    let overlays = json!({"schema": "2.0.1", "kind": "overlays", "model_id": "lt", "overlays": {backend: {"serve": {"slots": 1, "kv_cache_tokens": 2048, "max_model_len": 2048, "kv_dtype": "fp8"}}}});
    let t = launch(model.clone(), Some(overlays), "");
    let u = launch(model, None, "");
    assert!(t == ["tesserax: Tuned recipe"] && u == ["tesserax: Not tuned for this machine"]);
    let model = json!({"schema": "2.0.1", "kind": "model", "model": {"id": "lt"}, "base": {"serve": {"task": "embed"}}, "variants": [{"name": "k4", "weights": {"path": ".", "extra_magnets": {"draft": "magnet:?xt=urn:btih:x"}}}]});
    assert!(launch(model, None, "--draft /x").is_empty());
}
#[test]
fn hub_open_forwards_manifest() {
    let sha = "0123456789abcdef0123456789abcdef01234567";
    let (cache, p) = (fresh("hub-serve-manifest"), Progress::default());
    let hf = |n| cache.join("hf/acme").join(n).join(sha);
    let (demo, other) = (hf("demo"), hf("other"));
    for (d, f) in [(&demo, ".complete.k2"), (&other, ".complete.k4")] {
        std::fs::create_dir_all(d).unwrap();
        std::fs::write(d.join(f), b"").unwrap();
    }
    let orig = Some(Origin::Hub(format!("acme/demo@{sha}")));
    let tgt = (Files::Whole, Some("k2"));
    let src = Source::open_in(orig, p, tgt, Some(cache.clone())).unwrap();
    let raw = format!("--manifest k2 --also --model hf:acme/other@{sha} --manifest k4");
    let (flags, o) = (ws(&raw), src.options(&ws(&raw)).unwrap());
    assert!(src.fetched.as_deref() == Some(demo.as_path()) && o.model == demo);
    assert!(o.manifest() == Some("k2") && o.also.len() == 1 && o.also[0].model == other);
    assert!(o.also[0].manifest() == Some("k4") && o.name.as_deref() == Some("acme/demo"));
    let doc = json!({"schema": "2.0.1", "kind": "model", "model": {"id": "ov", "native_max_model_len": 4096}, "variants": [{"name": "k3", "default": true, "serve": {"manifest": "k3"}, "weights": {"hf": format!("acme/demo@{sha}")}}]});
    let mut rec = open_dir(&recipe_dir("hub-manifest-override", &[("model.json", doc)]));
    rec.cache = Some(cache);
    let ro = rec.options(&ws("--manifest k2")).unwrap();
    assert!(ro.model == demo && ro.manifest() == Some("k2"));
    struct Cap;
    impl Target<Serve> for Cap {
        fn takes(f: &str) -> Option<bool> {
            OnServe::takes(f)
        }
        fn extra() -> String {
            String::new()
        }
        fn run(_: Serve, s: Source, sink: &mut dyn Sink) -> Result<(), Error> {
            sink.note(s.hub_manifest(None, &[]).as_deref().unwrap_or(""));
            Ok(())
        }
    }
    let serve = Serve::parse(&flags, &OnServe::takes).unwrap();
    let mut sink = Collect::default();
    Cap::call(serve, None, &mut sink).unwrap();
    assert!(sink.notes == ["k2"] && Serve::parse(&ws("--manifest=k2"), &OnServe::takes).is_err());
}
