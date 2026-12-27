use serde_json::{Value, json};
use std::fs;
use tessera_script::{Limits, Script};

#[test]
fn resolve_vectors() {
    let doc: Value = serde_json::from_str(include_str!("resolve-vectors.json")).unwrap();
    let mut s = Script::load("resolve.js", crate::RESOLVE_JS, Limits::default()).unwrap();
    let eq = |id: &str, a: &Value, b: &Value, ks: &str| {
        ks.split(',')
            .for_each(|k| assert_eq!(a[k], b[k], "{id}: {k}"));
    };
    fn arr<'a>(v: &'a Value, k: &str) -> &'a [Value] {
        v[k].as_array().unwrap()
    }
    let ov = &doc["overlays"];
    let ck = "variant,role,default,tuned,kv_dtype,slots,kv_cache_tokens,max_model_len,need_bytes,host_bytes,stops";
    for v in arr(&doc, "vectors") {
        let id = v["id"].as_str().unwrap();
        let m = &doc["models"][v["model_ref"].as_str().unwrap()];
        let ovs: Vec<_> = arr(v, "overlay_refs")
            .iter()
            .map(|r| &ov[r.as_str().unwrap()])
            .collect();
        let inp = json!({"model": m, "overlays": ovs, "machine": v["machine"], "ask": v["ask"]});
        let (got, exp) = (s.call("resolve", &inp, &mut []).unwrap(), &v["expect"]);
        eq(id, &got["machine"], exp, "ram_step,class");
        let (go, eo) = (arr(&got, "options"), arr(exp, "options"));
        assert_eq!(go.len(), eo.len(), "{id}: opts");
        go.iter()
            .zip(eo)
            .for_each(|(g, w)| eq(id, g, w, "variant,role,label,tuned"));
        let (ga, ea) = (arr(&got, "all_options"), arr(exp, "all_options"));
        assert_eq!(ga.len(), ea.len(), "{id}: all_options");
        ga.iter()
            .zip(ea)
            .for_each(|(g, w)| eq(id, g, w, "variant,role"));
        let (gc, wc) = (&got["chosen"], &exp["chosen"]);
        assert_eq!(gc.is_null(), wc.is_null(), "{id}: chosen null");
        if !wc.is_null() {
            eq(id, gc, wc, ck);
            assert!(
                wc["recipe"].is_null() || gc["recipe"] == wc["recipe"],
                "{id}: recipe"
            );
            for (k, x) in wc["components"].as_object().into_iter().flatten() {
                assert_eq!(gc["components"][k]["rung"], *x, "{id}: {k}");
            }
        }
        let ns: std::collections::BTreeSet<_> = arr(&got, "notes")
            .iter()
            .map(|n| n["kind"].as_str().unwrap())
            .collect();
        assert_eq!(
            json!(ns),
            if exp["note_kinds"].is_null() {
                json!([])
            } else {
                exp["note_kinds"].clone()
            },
            "{id}: notes"
        );
    }
    for v in arr(&doc, "synthetic_machines") {
        let spec: crate::v2::Synthetic = serde_json::from_value(v["input"].clone()).unwrap();
        let want: crate::v2::Machine = serde_json::from_value(v["expect"].clone()).unwrap();
        assert_eq!(crate::v2::synthetic_machine(&spec).unwrap(), want);
    }
    for bad_ver in ["0.8.2-", "0.8.2+", "0.8.2+???", "0.8.2-01"] {
        let inp = json!({"model": doc["models"]["demo-llm"], "overlays": [], "machine": {"backend": "cuda", "device_arch": "sm_121", "shares_host_memory": true, "device_memory_bytes": 137438953472u64, "host_memory_bytes": 137438953472u64, "tesserax": bad_ver}, "ask": {}});
        assert!(s.call("resolve", &inp, &mut []).unwrap()["chosen"].is_null());
    }
    for (ver, want) in [
        ("2.1.0", "newer resolver"),
        ("2.0.0-rc.1", "invalid schema"),
        ("2.0.0+build", "invalid schema"),
    ] {
        let bad = json!({"model": {"schema": ver, "kind": "model", "model": {"id": "x"}, "variants": []}, "overlays": [], "machine": {"backend": "cuda"}, "ask": {}});
        assert!(
            s.call("resolve", &bad, &mut [])
                .unwrap_err()
                .to_string()
                .contains(want),
            "{ver}"
        );
    }
    // A stated pool needs the other three settings.
    let part = json!({"schema": "2.0.1", "kind": "overlays", "overlays": {"cuda": {"serve": {"kv_cache_tokens": 131072, "slots": 1}, "scoped": [{"for": {"nodes": 1}, "default_variant": "ghost", "rungs": {"spec": "ghost"}}, {"for": {"nodes": 1}, "kv": {"ladder": null}}]}}});
    let mut run = |ov: &Value| {
        s.call("resolve", &json!({"model": doc["models"]["demo-tuned"], "overlays": [ov], "machine": {"backend": "cuda"}, "ask": {}}), &mut [])
    };
    let err = run(&part).unwrap_err().to_string();
    assert!(
        err.contains("without a valid max_model_len, kv_dtype"),
        "{err}"
    );
    // Names the model lacks are noted and skipped.
    let mut named = part.clone();
    named["overlays"]["cuda"]["serve"] = json!({});
    let first = json!({"for": {"nodes": 1}, "rungs": {"spec": "mtp3"}});
    named["overlays"]["cuda"]["scoped"]
        .as_array_mut()
        .unwrap()
        .insert(0, first);
    let out = run(&named).unwrap();
    let kinds: Vec<_> = arr(&out, "notes")
        .iter()
        .map(|n| n["kind"].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        ["unknown_variant_in_overlay", "unknown_rung_in_overlay"]
    );
    assert!(
        out["chosen"]["variant"] == "k4" && out["chosen"]["components"]["spec"]["rung"] == "mtp3"
    );

    // Larger machines inherit variant/rungs without smaller memory_gb KV caps.
    let mem_ov: Value = serde_json::from_str(r#"{"schema":"2.0.1","kind":"overlays","model_id":"demo-tuned","overlays":{"metal":{"scoped":[{"for":{"memory_gb":256},"default_variant":"k4"},{"for":{"variant":"k4","memory_gb":256},"rungs":{"spec":"mtp3"},"serve":{"slots":8,"kv_cache_tokens":2097152,"max_model_len":1048576,"kv_dtype":"bf16"}},{"for":{"variant":"k2","memory_gb":256},"serve":{"slots":8,"kv_cache_tokens":2097152,"max_model_len":1048576,"kv_dtype":"bf16"}}]}}}"#).unwrap();
    let mac512 = json!({"backend": "metal", "device_arch": "applegpu_g17d", "nodes": 1, "shares_host_memory": true, "device_memory_bytes": 512u64 << 30, "host_memory_bytes": 512u64 << 30, "tesserax": "0.8.24"});
    let sized512 = s.call("resolve", &json!({"model": doc["models"]["demo-tuned"], "overlays": [&mem_ov], "machine": &mac512, "ask": {}}), &mut []).unwrap();
    let c = &sized512["chosen"];
    assert!(c["variant"] == "k4" && c["components"]["spec"]["rung"] == "mtp3");
    assert!(c["tuned"] == false && c["slots"] == 16);
    assert!(c["kv_cache_tokens"].as_u64().unwrap() > 2_097_152);

    // k2 sizes from its required component rung's weights.
    let sized512k2 = s.call("resolve", &json!({"model": doc["models"]["demo-tuned"], "overlays": [&mem_ov], "machine": &mac512, "ask": {"variant": "k2"}}), &mut []).unwrap();
    let c = &sized512k2["chosen"];
    assert!(c["variant"] == "k2" && c["slots"] == 16);
    assert!(c["kv_cache_tokens"].as_u64().unwrap() > 2_097_152);

    // Unsized demo-new falls back to the 256 GB stated KV.
    let unsized_ov: Value = serde_json::from_str(r#"{"schema":"2.0.1","kind":"overlays","model_id":"demo-new","overlays":{"metal":{"scoped":[{"for":{"memory_gb":256},"serve":{"slots":8,"kv_cache_tokens":2097152,"max_model_len":262144,"kv_dtype":"bf16"}}]}}}"#).unwrap();
    let unsized512 = s.call("resolve", &json!({"model": doc["models"]["demo-new"], "overlays": [&unsized_ov], "machine": &mac512, "ask": {}}), &mut []).unwrap();
    let c = &unsized512["chosen"];
    assert!(c["variant"] == "full" && c["slots"] == 8 && c["kv_cache_tokens"] == 2_097_152);

    // Shared paged pools below 128K/slot work in tunedStop.
    let shared_ov: Value = serde_json::from_str(r#"{"schema":"2.0.1","kind":"overlays","model_id":"demo-tuned","overlays":{"cuda":{"scoped":[{"for":{"variant":"k4","memory_gb":96},"serve":{"slots":16,"kv_cache_tokens":786432,"max_model_len":786432,"kv_dtype":"fp8"}}]}}}"#).unwrap();
    let pro96 = json!({"backend": "cuda", "device_arch": "sm_120", "nodes": 1, "shares_host_memory": false, "device_memory_bytes": 96u64 << 30, "host_memory_bytes": 128u64 << 30, "tesserax": "0.8.24"});
    let shared_out = s.call("resolve", &json!({"model": doc["models"]["demo-tuned"], "overlays": [&shared_ov], "machine": &pro96, "ask": {"slots": 12, "variant": "k4"}}), &mut []).unwrap();
    let c = &shared_out["chosen"];
    assert!(c["slots"] == 12 && c["kv_cache_tokens"] == 786_432 && c["max_model_len"] == 786_432);
}

#[test]
fn v2_runtime() {
    use crate::v2::{Ask, Machine, check_overlay, classify, load_overlay, open_local, resolve};
    let doc: Value = serde_json::from_str(include_str!("resolve-vectors.json")).unwrap();
    let m: Machine = serde_json::from_value(json!({"backend": "cuda", "device_arch": "sm_121", "device": "GB10", "nodes": 2, "fabric": "ring", "shares_host_memory": true, "device_memory_bytes": 128u64 << 30, "host_memory_bytes": 128u64 << 30, "tesserax": "0.8.2"})).unwrap();
    let c = classify(&m).unwrap();
    assert!(c.ram_step == 128 && c.class == "cuda.sm_121.128g.2x.ring");
    let dir = tessera_testkit::scratch("v2-local");
    fs::create_dir_all(&dir).unwrap();
    let (model, base_ov) = (&doc["models"]["demo-llm"], &doc["overlays"]["demo-llm"]);
    let wf = |p, s: String| fs::write(p, s).unwrap();
    wf(dir.join("model.json"), model.to_string());
    wf(dir.join("overlays.json"), base_ov.to_string());
    let extra_path = dir.join("extra.json");
    let extra_ov = json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": {"cuda": {"serve": {"reuse_prefix": false}}}});
    wf(extra_path.clone(), extra_ov.to_string());
    let bundle = open_local(&dir).unwrap().unwrap();
    let ov = load_overlay(&extra_path.display().to_string(), Some("demo-llm"), None).unwrap();
    let mut m1 = m.clone();
    (m1.nodes, m1.fabric) = (1, None);
    let ask = Ask {
        slots: Some(2),
        ..Ask::default()
    };
    let r = resolve(&bundle, &[ov], &m1, &ask).unwrap().recipe.unwrap();
    assert_eq!(
        r.serve.get("reuse_prefix"),
        Some(&toml::Value::Boolean(false))
    );
    assert_eq!(r.serve.get("slots"), Some(&toml::Value::Integer(2)));
    let unsafe_ov = json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": {"cuda": {"serve": {"host": "0.0.0.0"}}}});
    assert!(check_overlay(&unsafe_ov, "git+x").is_err());
    for bad in json!([{"serve":{"host":"0.0.0.0"}},{"weights":{"path":"/tmp/w"}},{"weights":{"hf":"acme/m@main"}},{"weights":{"magnet":"http://bad"}},{"weights":{"extra":{"evil":"a/b@0123456789abcdef0123456789abcdef01234567"}}}]).as_array().unwrap() {
        let ov = json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": {"cuda": {"scoped": [{"for": {"variant": "k4"}, "components": {"spec": {"draft": bad}}}]}}});
        assert!(check_overlay(&ov, "git+x").is_err(), "{ov}");
    }
    let ok = json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": {"cuda": {"scoped": [{"for": {"variant": "k4"}, "components": {"spec": {"draft": {"serve": {"mtp": 2}, "weights": {"hf": "acme/d@0123456789abcdef0123456789abcdef01234567"}}}}}]}}});
    assert!(check_overlay(&ok, "git+x").is_ok());
    // Pinned kindling ref resolves v2 and lists unknown models.
    let (cache, pin) = (
        tessera_testkit::scratch("v2-cache"),
        "0123456789abcdef0123456789abcdef01234567",
    );
    let root = cache.join("kindling").join(pin);
    fs::create_dir_all(&root).unwrap();
    let idx = json!({"schema": "2.0.0", "models": {"demo-llm": model}}).to_string();
    let ovs = json!({"schema": "2.0.0", "overlays": {"demo-llm": base_ov}}).to_string();
    wf(root.join("index.v2.json"), idx);
    wf(root.join("overlays.v2.json"), ovs);
    let open = |id| crate::kindling::load_v2(&format!("{id}@{pin}"), Some(&cache));
    assert_eq!(open("demo-llm").unwrap().model_id(), Some("demo-llm"));
    assert!(
        open("missing")
            .unwrap_err()
            .to_string()
            .contains("models are demo-llm")
    );

    // v2 weights propagate magnet, revision, and extra_magnets.
    let mag =
        "magnet:?xt=urn:btmh:12200123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let draft = "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567";
    let clip = "magnet:?xt=urn:btih:fedcba9876543210fedcba9876543210fedcba98";
    let p2p_model = json!({"schema": "2.0.0", "kind": "model", "model": {"id": "p2p", "native_max_model_len": 131072, "min_context": 32768, "target_context": 65536, "max_slots": 4}, "kv": {"ladder": ["fp8"], "bytes_per_token": {"fp8": 1024}}, "components": [{"name": "spec", "ladder": [{"name": "draft", "weights": {"extra_magnets": {"draft": draft}}, "size": {"device_bytes": 1000000}}]}], "variants": [{"name": "k4", "default": true, "weights": {"magnet": mag, "revision": "v1", "extra_magnets": {"clip": clip}}, "size": {"device_bytes": 10000000}}]});
    let p2p_ov = json!({"schema": "2.0.0", "kind": "overlays", "model_id": "p2p", "overlays": {"cuda": {"weights": {"revision": "v2", "extra_magnets": {"clip": null}}}}});
    let bad_ov = json!({"schema": "2.0.0", "kind": "overlays", "model_id": "p2p", "overlays": {"cuda": {"weights": {"magnet": "http://bad"}}}});
    assert!(check_overlay(&p2p_ov, "git+x").is_ok() && check_overlay(&bad_ov, "git+x").is_err());
    let mut pb = crate::v2::Bundle {
        model: p2p_model,
        overlays: vec![crate::v2::OverlayDoc {
            doc: p2p_ov,
            remote: true,
        }],
        dir,
        remote: true,
        source: "kindling:p2p".into(),
        spec_backend: None,
        spec_count: None,
    };
    let pr = resolve(&pb, &[], &m1, &Ask::default())
        .unwrap()
        .recipe
        .unwrap();
    assert_eq!(
        (pr.weights.magnet.as_deref(), pr.weights.revision.as_deref()),
        (Some(mag), Some("v2"))
    );
    assert!(
        !pr.weights.extra_magnets.contains_key("clip")
            && pr.weights.extra_magnets["draft"] == draft
    );

    // Explicit ask.variant filters unrelated variant notes in require_recipe.
    (pb.model, pb.overlays) = (model.clone(), vec![]);
    pb.model["variants"][0]["min_kv"] = json!("bf16");
    let mut small = m1.clone();
    (small.device_memory_bytes, small.host_memory_bytes) = (18 << 30, 18 << 30);
    let ask: Ask = serde_json::from_value(json!({"variant": "k4", "kv_dtype": "fp8"})).unwrap();
    let msg =
        crate::v2::require_recipe(&resolve(&pb, &[], &small, &ask).unwrap(), "demo-llm", &ask)
            .unwrap_err()
            .to_string();
    assert!(
        msg.contains("does not fit") && !msg.contains("min_kv"),
        "{msg}"
    );

    // A variant too big to serve names its size.
    pb.model = model.clone();
    small.host_memory_bytes = 64 << 30;
    let big: Ask = serde_json::from_value(json!({"variant": "bf16"})).unwrap();
    let out = resolve(&pb, &[], &small, &big).unwrap();
    let msg = crate::v2::require_recipe(&out, "demo-llm", &big)
        .unwrap_err()
        .to_string();
    assert!(
        msg.contains("it needs 76.2 GB and 68.7 GB is installed"),
        "{msg}"
    );
    small.host_memory_bytes = 18 << 30;

    // Local overlay cannot disable remote model validation.
    let loc = [crate::v2::OverlayDoc {
        doc: json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": {"cuda": {"serve": {"host": "0.0.0.0"}}}}),
        remote: false,
    }];
    let def = Ask::default();
    pb.model = model.clone();
    let r = resolve(&pb, &loc, &m1, &def).unwrap().recipe.unwrap();
    assert!(r.serve.get("host").and_then(|v| v.as_str()) == Some("0.0.0.0"));
    for bad in json!([{"serve":{"host":"0.0.0.0"}},{"weights":{"hf":"a/b@main"}},{"weights":{"file":"../x"}},{"config":{"../etc":{}}},{"config":{"/etc":{}}},{"config":{"a\\b":{}}},{"config":{"a\0b":{}}},{"draft":{"path":"/tmp/x"}},{"draft":{"lower":{"shape":[["spec:len",4]]}}}]).as_array().unwrap() {
        (pb.model, pb.model["base"]) = (model.clone(), bad.clone());
        assert!(resolve(&pb, &loc, &m1, &def).is_err(), "{bad}");
    }
    pb.model = model.clone();
    pb.model["base"]["draft"] = json!({"lower": {"pins": {"kept": "bf16"}}});
    pb.model["base"]["config"] = json!({"draft/config.json": {"quant": "bf16"}});
    assert!(resolve(&pb, &loc, &m1, &def).is_ok());
    // Prototype-sensitive keys, non-object draft.lower, and cross-field remote checks.
    let mut s = Script::load("resolve.js", crate::RESOLVE_JS, Limits::default()).unwrap();
    for key in ["__proto__", "constructor", "prototype"] {
        let mut bm = model.clone();
        bm["base"]["serve"] = json!({key: {"x": 1}});
        let bo = json!({"schema": "2.0.0", "kind": "overlays", "overlays": {"cuda": {"serve": {key: 1}}}});
        let inp = json!({"model": &bm, "overlays": [], "machine": &m1, "ask": {}});
        assert!(
            crate::v2::check_model(&bm, "g").is_err()
                && check_overlay(&bo, "g").is_err()
                && s.call("resolve", &inp, &mut []).is_err(),
            "{key}"
        );
    }
    let ov_doc = |doc, remote| crate::v2::OverlayDoc { doc, remote };
    let empty_loc = [ov_doc(
        json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": {}}),
        false,
    )];
    (pb.model, pb.model["base"]) = (model.clone(), json!({"draft": {"lower": []}}));
    assert!(resolve(&pb, &loc, &m1, &def).is_err());
    for bad in [
        json!({"asr_batch": 4}),
        json!({"task": "live"}),
        json!({"max_model_len": 1024, "max-model-len": 2048}),
    ] {
        (pb.model, pb.model["base"]["serve"]) = (model.clone(), bad);
        assert!(resolve(&pb, &empty_loc, &m1, &def).is_err());
    }
    pb.model = model.clone();
    pb.model["base"]["serve"] = json!({"max_model_len": 1024});
    pb.overlays = vec![ov_doc(
        json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": {"cuda": {"serve": {"max-model-len": 2048}}}}),
        true,
    )];
    assert!(resolve(&pb, &empty_loc, &m1, &def).is_err());
    let mut bs = pb.clone();
    (bs.remote, bs.model) = (
        false,
        json!({"schema": "9.0.0", "kind": "model", "model": {"id": "x"}, "variants": []}),
    );
    assert!(resolve(&bs, &[], &m1, &def).is_err() && classify(&m1).unwrap().ram_step == 128);
    (pb.model, pb.overlays) = (model.clone(), vec![]);
    assert!(resolve(&pb, &[], &m1, &def).unwrap().recipe.is_some());

    // Remote invalid live setting and scoped component override fail.
    let ov_j =
        |o| json!({"schema": "2.0.0", "kind": "overlays", "model_id": "demo-llm", "overlays": o});
    pb.model = model.clone();
    pb.model["base"]["serve"] = json!({"asr_batch": 4});
    let mn_loc = [ov_doc(
        ov_j(
            json!({"cuda": {"scoped": [{"for": {"nodes": 2}, "size": {"device_bytes": 10000000}}]}}),
        ),
        false,
    )];
    assert!(resolve(&pb, &mn_loc, &m, &def).is_err());
    pb.model = model.clone();
    pb.overlays = vec![ov_doc(
        ov_j(
            json!({"cuda": {"scoped": [{"for": {"variant": "k4"}, "components": {"spec": {"draft": {"weights": {"extra": {"asr": "acme/asr@0123456789abcdef0123456789abcdef01234567"}}}}}}]}}),
        ),
        true,
    )];
    assert!(resolve(&pb, &empty_loc, &m1, &def).is_err());
    // Surface upgrade_tesserax, overlay_skipped_tesserax, and component errors.
    let req_err = |b: &_, mm: &Machine, a: &Ask| {
        crate::v2::require_recipe(&resolve(b, &[], mm, a).unwrap(), "demo-llm", a)
            .unwrap_err()
            .to_string()
    };
    (pb.remote, pb.model, pb.overlays) = (false, model.clone(), vec![]);
    pb.model["variants"][1]["min_tesserax"] = json!(">=9.0.0");
    let va: Ask = serde_json::from_value(json!({"variant": "k4"})).unwrap();
    assert!(req_err(&pb, &m1, &va).contains("upgrade tesserax"));
    pb.model = model.clone();
    pb.overlays = vec![ov_doc(
        ov_j(
            json!({"cuda": {"min_tesserax": ">=9.0.0", "scoped": [{"for": {"nodes": 2}, "size": {"device_bytes": 10000000}}]}}),
        ),
        false,
    )];
    assert!(req_err(&pb, &small, &def).contains("upgrade tesserax"));
    (pb.model, pb.overlays) = (model.clone(), vec![]);
    for (k, v, want) in [
        ("nope", "x", "unknown component"),
        ("spec", "nope", "has no rung"),
        ("table", "none", "is required"),
    ] {
        let mut ca = Ask::default();
        ca.components.insert(k.into(), v.into());
        assert!(req_err(&pb, &m1, &ca).contains(want), "{k}={v}");
    }
    // Non-KV models honor ask.slots and emit component ask notes.
    let nkv = json!({"schema": "2.0.0", "kind": "model", "model": {"id": "emb", "max_slots": 8}, "components": [{"name": "aux", "required": true, "ladder": [{"name": "lo", "serve": {"mtp": 1}, "size": {"device_bytes": 1000}}, {"name": "hi", "serve": {"mtp": 2}, "size": {"device_bytes": 1u64 << 40}}]}], "variants": [{"name": "fp16", "default": true, "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 1000000}}]});
    (pb.model, pb.overlays) = (nkv, vec![]);
    let sa: Ask = serde_json::from_value(json!({"slots": 4})).unwrap();
    let out = resolve(&pb, &[], &m1, &sa).unwrap();
    assert_eq!(out.raw["chosen"]["slots"], 4);
    assert_eq!(
        out.recipe.as_ref().unwrap().serve.get("slots"),
        Some(&toml::Value::Integer(4))
    );
    let bad_s: Ask = serde_json::from_value(json!({"slots": 16})).unwrap();
    assert!(resolve(&pb, &[], &m1, &bad_s).unwrap().recipe.is_none());
    let mut c_nkv = Ask::default();
    c_nkv.components.insert("aux".into(), "hi".into());
    assert!(req_err(&pb, &m1, &c_nkv).contains("does not fit"));
}

#[test]
fn v2_local_files() {
    use crate::v2::{Synthetic, check_model, open_local, read, resolve, synthetic_machine};
    const HF: &str = "a/b@0123456789abcdef0123456789abcdef01234567";
    let doc = |base: Value, variant: Value| {
        let model = json!({"id": "local", "title": "local", "workload": "llm", "default_model_name": "local"});
        json!({"schema": "2.0.1", "kind": "model", "model": model, "base": base, "variants": [variant]})
    };
    let dir = tessera_testkit::scratch("v2-local-files");
    fs::create_dir_all(&dir).unwrap();
    let write = |doc: Value| fs::write(dir.join("model.json"), doc.to_string()).unwrap();
    let base = json!({"module": "m.wasm", "names": "names.toml", "weights": {"path": "w"}});
    write(doc(base.clone(), json!({"name": "a", "script": "s.js"})));
    let recipe = read(&dir).unwrap();
    assert_eq!(recipe.dir, dir);
    let at = |p: &str| Some(dir.join(p));
    let weights = recipe.weights(None, None, &Default::default()).unwrap();
    assert_eq!(weights, dir.join("w"));
    assert_eq!(recipe.module(), at("m.wasm"));
    assert_eq!(recipe.script(), at("s.js"));
    assert_eq!(recipe.names(), at("names.toml"));
    // A variant can drop what the base states.
    write(doc(base, json!({"name": "a", "module": null})));
    assert!(read(&dir).unwrap().module().is_none());
    // A remote document that states any of them is refused.
    let host = Synthetic {
        backend: "host".into(),
        memory_gib: 64.0,
        ..Synthetic::default()
    };
    let machine = synthetic_machine(&host).unwrap();
    let local = [
        json!({"module": "m.wasm"}),
        json!({"script": "s.js"}),
        json!({"names": "n.toml"}),
    ];
    for state in local.into_iter().chain([json!({"weights": {"path": "w"}})]) {
        for (base, variant) in [(&state, &json!({})), (&json!({}), &state)] {
            let mut remote = doc(base.clone(), variant.clone());
            remote["base"]
                .as_object_mut()
                .unwrap()
                .entry("weights")
                .or_insert(json!({"hf": HF}));
            remote["variants"][0]["name"] = json!("a");
            assert!(check_model(&remote, "git+x").is_err(), "{remote}");
            let mut bundle = open_local(&dir).unwrap().unwrap();
            (bundle.model, bundle.remote, bundle.source) = (remote, true, "git+x".into());
            assert!(resolve(&bundle, &[], &machine, &Default::default()).is_err());
        }
    }
}
