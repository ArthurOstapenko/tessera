use crate::machine::{free_bytes, peers_count, v2_ask, v2_machine};
use crate::source::{
    OpenedRecipe::V2, Origin, P2pFlags, Source, kindling_arch, open_side, router_origin, split,
    split_flags,
};
use tessera_engine::{Memory::*, progress::Progress};

const GLM53: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/recipes/glm53-moe"
);

fn ws(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

fn fresh(name: &str) -> std::path::PathBuf {
    let dir = tessera_testkit::scratch(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn origin(v: &str) -> Option<Origin> {
    split(&ws(&format!("--model {v}"))).ok()?.0
}

#[test]
fn parses_hub_models() {
    let hub = |v| match origin(v) {
        Some(Origin::Hub(s)) => Some(s),
        _ => None,
    };
    assert_eq!(
        hub("hf:Qwen/Qwen3-0.6B").as_deref(),
        Some("Qwen/Qwen3-0.6B")
    );
    assert_eq!(hub("hf:a/b@main").as_deref(), Some("a/b@main"));
    assert!(matches!(origin("models/qwen"), Some(Origin::Model(_))));
    for bad in ["hf:", "hf:a", "hf:a/", "hf:a/b/c", "hf:a/b@"] {
        assert!(origin(bad).is_none(), "{bad}");
    }
    use crate::size::{check_fit, check_room};
    let f = 6 << 30;
    assert!(check_room(f, f).is_ok() && check_fit(f, f, 4 << 30, Some(5 << 30)).is_ok());
    let e1 = check_room(15_910_108_672, f).unwrap_err().to_string();
    let e2 = check_fit(f, f, f, Some(5 << 30)).unwrap_err().to_string();
    assert!(e1.contains("15.91 GB") && check_fit(f, f, f, None).is_ok());
    assert!(e2.contains("max buffer"));
}

#[test]
fn pairs_model_override() {
    let p = Progress::default;
    let mut s = Source::open(Some(Origin::Recipe(GLM53.into())), p()).unwrap();
    s.cache = Some(tessera_testkit::scratch("recipes"));
    let opts = s.options(&[]).unwrap();
    let l = opts.lower.unwrap();
    let names: Vec<&str> = l.rules.iter().map(|r| r.name).collect();
    assert!(names == ["glm53_moe"] && l.favor.as_deref() == Some("glm53_moe"));
    assert!(opts.module.is_some());
    let def = Source::open_or_kind(None, None, p())
        .unwrap()
        .recipe
        .unwrap();
    assert!(def.weights.hf.is_some() && def.flags().iter().any(|(f, _)| f == "--manifest"));
    let lw = std::path::Path::new("local/weights");
    let cmds = [
        "--recipe recipe/gemma-4-e4b.toml --model local/weights",
        "--model local/weights --recipe recipe/gemma-4-e4b.toml",
    ];
    for cmd in cmds {
        let (orig, rest) = split(&ws(cmd)).unwrap();
        assert!(rest.is_empty() && matches!(orig, Some(Origin::Paired(_, _))));
        let mut s = Source::open(orig, p()).unwrap();
        s.cache = None;
        let o = s.options(&[]).unwrap();
        assert!(o.model == lw && o.name.as_deref() == Some("gemma-4-e4b") && o.kv_dtype.is_none());
    }
    let orig = split(&ws(&format!("--recipe {GLM53} --model local/weights")))
        .unwrap()
        .0;
    let mut s = Source::open(orig, p()).unwrap();
    s.cache = Some(tessera_testkit::scratch("recipes"));
    let o = s.options(&[]).unwrap();
    assert!(o.model == lw && o.module.is_some());
    assert_eq!(o.lower.unwrap().favor.as_deref(), Some("glm53_moe"));
    assert!(split(&ws("--recipe gemma-4-e4b --recipe qwen3-0.6b")).is_err());
    assert!(split(&ws("--model a --model b")).is_err());
}

#[test]
fn parses_router_origin() {
    let ro = router_origin;
    let of = |value: &str| split(&ws(&format!("--recipe {value}"))).unwrap().0.unwrap();
    let same = ["gemma-4-e4b", "m:cuda:2x@feat/x"].map(|s| (s, s));
    for (value, spec) in [
        same[0],
        same[1],
        ("catalog:m", "m"),
        ("kindling:m:metal", "m:metal"),
    ] {
        assert!(
            matches!(of(value), Origin::Kindling(ref s) if s == spec),
            "{value}"
        );
    }
    assert!(matches!(ro("qwen3-0.6b"), Ok(Origin::Kindling(_))));
    assert!(
        matches!(of("recipe"), Origin::Recipe(_)),
        "an existing path wins"
    );
    let missing = open_side(Some(&of("missing.toml")), None).err().unwrap();
    assert!(missing.to_string().contains("missing.toml"));
    assert!(matches!(ro("hf:Qwen/Qwen3-0.6B"), Ok(Origin::Hub(ref s)) if s == "Qwen/Qwen3-0.6B"));
    let g = "git+https://x/r#0123456789abcdef0123456789abcdef01234567";
    assert!(ro("hf:bad").is_err() && matches!(ro(GLM53), Ok(Origin::Recipe(_))));
    assert!(
        matches!(ro(g), Ok(Origin::Recipe(_))) && matches!(ro("models/qwen"), Ok(Origin::Model(_)))
    );
    assert_eq!(
        (
            peers_count(&ws("--peers a:1,b:2")),
            peers_count(&ws("--ranks 4")),
            peers_count(&ws("--ranks 0"))
        ),
        (Some(2), Some(4), None)
    );
    assert!(
        kindling_arch("host", "cpu") == std::env::consts::ARCH
            && kindling_arch("cuda", "sm_75") == "sm_75"
    );
    let mut sp = crate::size::Specs::default();
    (sp.free, sp.host, sp.backend, sp.memory) = (
        Some(20 << 30),
        [128 << 30, 100 << 30],
        "cuda".into(),
        24 << 30,
    );
    let m = |mem| v2_machine(&sp, None, None, None, mem).unwrap();
    let got = [
        Bytes(14 << 30),
        Bytes(19_500 << 20),
        Bytes(32 << 30),
        Device,
        Off,
    ]
    .map(|x| {
        (
            m(x).device_memory_bytes >> 30,
            m(x).room_bytes >> 30,
            m(x).reserve_bytes,
        )
    });
    assert_eq!(got, [14, 19, 19, 19, 19].map(|room| (24, room, Some(0))));
}

#[test]
fn v2_flags_override() {
    let sp = |s: &str| split(&ws(s));
    let cmd = "--recipe kindling:qwen4 --recipe-overlay a.json --variant k4 --component ple=nf4_row --slots 4 --kv-dtype fp8 serve --max-model-len 131072";
    let (o, r) = sp(cmd).unwrap();
    assert!(
        matches!(o, Some(Origin::Selected(_, _))) && r == ["serve", "--max-model-len", "131072"]
    );
    for bad in "--variant k4 serve|--recipe m --component bad serve|--kv-dtype fp8 serve".split('|')
    {
        assert!(sp(bad).is_err(), "{bad}");
    }
    let v1p = sp("--recipe recipe/gemma-4-e4b.toml --slots 4 serve")
        .unwrap()
        .0;
    assert!(open_side(v1p.as_ref(), None).is_err());
    let (tiny, cache, nv2, two) = (fresh("v2-t"), fresh("v2-g"), fresh("v2-n"), fresh("v2-2"));
    let kmain = cache.join("kindling/main");
    std::fs::create_dir_all(&kmain).unwrap();
    std::fs::write(
        kmain.join("index.v2.json"),
        r#"{"schema":"2.0.0","models":{}}"#,
    )
    .unwrap();
    let fb = open_side(Some(&Origin::Kindling("minimax-h3".into())), Some(&cache)).unwrap();
    assert!(
        matches!(fb, Some(crate::source::OpenedRecipe::V1 { ref recipe, .. }) if recipe.name == "minimax-h3")
    );
    for miss in ["unknown-model", "minimax-h3:cuda", "minimax-h3@main"] {
        assert!(
            open_side(Some(&Origin::Kindling(miss.into())), Some(&cache)).is_err(),
            "{miss}"
        );
    }
    std::fs::write(kmain.join("index.v2.json"), "{bad").unwrap();
    assert!(open_side(Some(&Origin::Kindling("minimax-h3".into())), Some(&cache)).is_err());
    let doc = serde_json::json!({"schema": "2.0.0", "kind": "model", "model": {"id": "tiny", "native_max_model_len": 1048576, "min_context": 131072, "target_context": 262144, "max_slots": 16}, "kv": {"ladder": ["fp8"], "bytes_per_token": {"fp8": 1}}, "variants": [{"name": "k4", "default": true, "min_kv": "fp8", "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 1000000}}]});
    std::fs::write(tiny.join("model.json"), doc.to_string()).unwrap();
    std::fs::write(nv2.join("model.json"), r#"{"weights":true}"#).unwrap();
    let (td, nd) = (tiny.display().to_string(), nv2.display().to_string());
    let orig = sp(&format!("--recipe {td} --model local/w")).unwrap().0;
    let src = Source::open(orig, Progress::default()).unwrap();
    let opts = src
        .options(&ws("--max-model-len 131072 --kv-cache-tokens 262144"))
        .unwrap();
    assert!(opts.max_model_len == 131072 && opts.kv_cache_tokens == Some(262144));
    assert!(
        matches!(router_origin(&td), Ok(Origin::Recipe(_)))
            && matches!(router_origin(&nd), Ok(Origin::Model(_)))
    );
    let a = v2_ask(&Default::default(), &ws("--max-model-len 8192")).unwrap();
    let ac = v2_ask(
        &Default::default(),
        &ws("--kv-cache-tokens 16384 --slots 2 --kv-dtype fp8"),
    )
    .unwrap();
    assert!(a.allow_below_floor.is_none() && a.min_context == Some(8192));
    assert_eq!(
        (ac.min_context, ac.slots, ac.kv_dtype.as_deref()),
        (Some(8192), Some(2), Some("fp8"))
    );
    for bad in ["--max-model-len 0", "--kv-cache-tokens 0", "--slots 0"] {
        assert!(v2_ask(&Default::default(), &ws(bad)).is_err(), "{bad}");
    }
    let specs = crate::size::specs(&tessera_frontend_settings::read());
    let room = crate::size::room(&specs);
    let res = tessera_engine::device_reserve(room, specs.integrated);
    let u = room.saturating_sub(res);
    let bpt = (u / 32768).max(1);
    let (bsz, ssz) = (u.saturating_sub(4096 * bpt), u.saturating_sub(16384 * bpt));
    let two_doc = serde_json::json!({"schema": "2.0.0", "kind": "model", "model": {"id": "two", "native_max_model_len": 131072, "min_context": 131072, "target_context": 131072, "max_slots": 4}, "kv": {"ladder": ["fp8"], "bytes_per_token": {"fp8": bpt}}, "variants": [{"name": "big", "default": true, "serve": {"manifest": "big-m"}, "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": bsz}}, {"name": "small", "serve": {"manifest": "small-m"}, "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": ssz}}]});
    std::fs::write(two.join("model.json"), two_doc.to_string()).unwrap();
    let po = sp(&format!("--recipe {} --model hf:acme/m", two.display()))
        .unwrap()
        .0;
    let mut hub = Source::open(po, Progress::default()).unwrap();
    hub.cache = None;
    let err = hub.options(&[]).err().unwrap().to_string();
    assert!(err.contains("does not fit"), "{err}");
    let fl8 = ws("--max-model-len 8192 --slots 1 --kv-dtype fp8");
    let hm = |r| hub.hub_manifest(Some(&r), &fl8);
    let r1 = hub.resolve_v2(&fl8).unwrap().unwrap();
    assert_eq!(hm(r1).as_deref(), Some("small-m"));
    let f4 = ws("--max-model-len 8192 --slots 4 --kv-dtype fp8");
    assert!(hub.resolve_v2(&f4).is_err());
    let mut mb = v2_machine(&specs, None, None, None, Device).unwrap();
    (mb.room_bytes, mb.device_memory_bytes) = (bsz + 16384 * bpt, bsz + 16384 * bpt + res);
    let rb = hub.resolve_v2_on(&fl8, mb.clone()).unwrap().unwrap();
    mb.room_bytes = ssz + 8192 * bpt;
    let rs = hub.resolve_v2_on(&fl8, mb).unwrap().unwrap();
    assert_eq!(
        (hm(rb).as_deref(), hm(rs).as_deref()),
        (Some("big-m"), Some("small-m"))
    );
    let mut ms = crate::size::Specs::default();
    (ms.backend, ms.integrated, ms.memory) = ("metal".into(), true, 24 << 30);
    (ms.free, ms.host) = (Some(20 << 30), [32 << 30, 12 << 30]);
    assert!(free_bytes(&ms) == Some(20 << 30) && crate::size::room(&ms) == 20 << 30);
    ms.backend = "cuda".into();
    assert_eq!(free_bytes(&ms), Some(12 << 30));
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
    let url = format!("git+file://{}#{}", tiny.display(), git("rev-parse HEAD"));
    let got = open_side(Some(&Origin::Recipe(url)), Some(&cache)).unwrap();
    assert!(matches!(got, Some(V2(s)) if s.bundle.remote));
    let mut s2 = Source::open(Some(Origin::Recipe(td)), Progress::default()).unwrap();
    assert!(s2.early_preflight(&[]).unwrap());
    // Reject :Nx rank conflicts and missing peers on serve.
    s2.v2.as_mut().unwrap().bundle.spec_count = Some(2);
    let b2 = &s2.v2.as_ref().unwrap().bundle;
    let ce = v2_machine(&specs, Some(4), None, Some(b2), Device).unwrap_err();
    assert!(ce.to_string().contains("conflicts with 4 ranks"), "{ce}");
    let pe = s2.serve_probe(&[]).err().unwrap();
    assert!(pe.to_string().contains("requires --peers"), "{pe}");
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

#[test]
fn syncs_v2_memory() {
    use crate::machine::sync_v2_machine_with;
    let (dir, prof, pdir) = (
        fresh("v2-multinode-sync"),
        fresh("prof-mentat"),
        fresh("v2-probe-http"),
    );
    let doc = serde_json::json!({"schema": "2.0.0", "kind": "model", "model": {"id": "ds-sync-test", "native_max_model_len": 262144, "min_context": 131072, "target_context": 262144, "max_slots": 16}, "kv": {"ladder": ["nvfp4"], "bytes_per_token": {"nvfp4": 4096}}, "variants": [{"name": "k4", "default": true, "min_kv": "nvfp4", "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 160u64 << 30}}]});
    let ov = serde_json::json!({"schema": "2.0.0", "kind": "overlays", "model": "ds-sync-test", "overlays": {"cuda": {"scoped": [{"for": {"nodes": 2}, "size": {"device_bytes": 80u64 << 30}}]}}});
    std::fs::write(dir.join("model.json"), doc.to_string()).unwrap();
    std::fs::write(dir.join("overlays.json"), ov.to_string()).unwrap();
    let mk_specs = |g: u64| crate::size::Specs {
        name: "GB10".into(),
        backend: "cuda".into(),
        arch: "sm_121".into(),
        integrated: true,
        memory: 128 << 30,
        free: Some(g << 30),
        host: [128 << 30, g << 30],
        ..Default::default()
    };
    let (s0, s1) = (mk_specs(112), mk_specs(94));
    let src = Source::open(
        Some(Origin::Recipe(dir.display().to_string())),
        Progress::default(),
    )
    .unwrap();
    let bundle = &src.v2.as_ref().unwrap().bundle;
    let flag = |r: &tessera_recipe::Recipe, k: &str| {
        r.flags()
            .into_iter()
            .find(|(f, _)| f == k)
            .and_then(|(_, v)| v)
    };
    // Without sync, rank 0 and rank 1 diverge on slots.
    let r0 = src
        .resolve_v2_on(
            &[],
            v2_machine(&s0, Some(2), None, Some(bundle), Device).unwrap(),
        )
        .unwrap()
        .unwrap();
    let r1 = src
        .resolve_v2_on(
            &[],
            v2_machine(&s1, Some(2), None, Some(bundle), Device).unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        (
            flag(&r0, "--slots").as_deref(),
            flag(&r1, "--slots").as_deref()
        ),
        (Some("16"), Some("8"))
    );
    assert_ne!(
        flag(&r0, "--kv-cache-tokens"),
        flag(&r1, "--kv-cache-tokens")
    );
    // With cluster sync, both ranks converge to identical settings.
    let (l0, l1) = (
        tessera_testkit::tcp_bind().unwrap(),
        tessera_testkit::tcp_bind().unwrap(),
    );
    let peers = format!("{},{}", l0.local_addr().unwrap(), l1.local_addr().unwrap());
    let flags = ws(&format!("--peers {peers}"));
    let mk_rank = |rank: u32, l| {
        let mut o = tessera_serve::start::Options::default();
        o.flag("--rank", rank.to_string()).unwrap();
        o.flag("--peers", peers.clone()).unwrap();
        o.ranks.listen(l);
        o.ranks
    };
    let (mut rk0, mut rk1) = (mk_rank(0, l0), mk_rank(1, l1));
    let (mut set0, set1) = (
        tessera_engine::Settings::default(),
        tessera_engine::Settings::default(),
    );
    let sync = |rk0: &mut _, rk1: &mut _, set0: &_| {
        std::thread::scope(|sc| {
            let h = sc.spawn(|| {
                sync_v2_machine_with(
                    rk1,
                    "ds-sync-test",
                    &flags,
                    bundle,
                    &s1,
                    &set1,
                    &Progress::default(),
                )
                .unwrap()
            });
            let a0 = sync_v2_machine_with(
                rk0,
                "ds-sync-test",
                &flags,
                bundle,
                &s0,
                set0,
                &Progress::default(),
            )
            .unwrap();
            (a0, h.join().unwrap())
        })
    };
    set0.memory = Bytes(108 << 30);
    let (a0, a1) = sync(&mut rk0, &mut rk1, &set0);
    assert!(
        a0 == a1
            && a0.room_bytes == 92 << 30
            && a0.reserve_bytes == Some(0)
            && a0.host_room_bytes == 94 << 30
    );
    // Rank 0 cap becomes cluster minimum without double reserve.
    set0.memory = Bytes(89 << 30);
    let (c0, c1) = sync(&mut rk0, &mut rk1, &set0);
    assert!(c0 == c1 && c0.room_bytes == 89 << 30 && c0.reserve_bytes == Some(0));
    let (y0, y1) = (
        src.resolve_v2_on(&flags, c0).unwrap().unwrap(),
        src.resolve_v2_on(&flags, c1).unwrap().unwrap(),
    );
    assert_eq!(flag(&y0, "--slots").as_deref(), Some("8"));
    assert!(
        [
            "--slots",
            "--kv-cache-tokens",
            "--max-model-len",
            "--kv-dtype"
        ]
        .iter()
        .all(|k| flag(&y0, k) == flag(&y1, k))
    );
    // Loopback preflight: sized+unsized agree, failures and mismatches propagate.
    let (cfg, g) = (
        tessera_serve::ranks::RankConfig {
            slots: 8,
            max_model_len: 131_072,
            kv_cache_tokens: Some(5_152_768),
            kv_dtype: None,
        },
        1_000_000_000u64,
    );
    let local = |c: &tessera_serve::ranks::RankConfig,
                 cap: u64|
     -> Result<Option<_>, crate::source::Stop> {
        let r = crate::size::plan_clamped(
            c.kv_cache_tokens,
            c.max_model_len,
            cap,
            0,
            false,
            true,
            |kv| {
                Ok(tessera_engine::sizer::Sizes {
                    weights: 84_790_000_000,
                    kept: kv.unwrap() as u64 * 5_628,
                    ..Default::default()
                })
            },
        )?;
        crate::size::check_fit(r.need, r.avail, 0, None).map(|()| Some(r))
    };
    let run_one = |rk: &mut _,
                   c: &_,
                   f: &(dyn Fn() -> Result<_, _> + Sync)|
     -> Result<Option<usize>, crate::source::Stop> {
        let p = crate::size::start_preflight(rk, "flat", &set1, &Progress::default())?;
        crate::size::finish_preflight(p, c, f(), &Progress::default())
    };
    let pair_pre = |rk0: &mut _, rk1: &mut _, c1: &_, f1: &(dyn Fn() -> Result<_, _> + Sync)| {
        std::thread::scope(|sc| {
            let h = sc.spawn(|| run_one(rk1, c1, f1));
            (run_one(rk0, &cfg, &|| Ok(None)), h.join().unwrap())
        })
    };
    let (r0, r1) = pair_pre(&mut rk0, &mut rk1, &cfg, &|| local(&cfg, 113_490_000_000));
    assert!(r0.unwrap() == Some(5_099_456) && r1.unwrap() == Some(5_099_456));
    let bad = tessera_serve::ranks::RankConfig {
        kv_cache_tokens: Some(4_000_000),
        ..cfg.clone()
    };
    for (c1, w0, w1, f1) in [
        (
            &cfg,
            "rank 1",
            "recipe needs",
            (&|| local(&cfg, 80 * g)) as &(dyn Fn() -> Result<_, _> + Sync),
        ),
        (&cfg, "rank 1", "bad header", &|| {
            Err(crate::source::Stop::Failed("bad header".into()))
        }),
        (&bad, "kv_cache_tokens", "kv_cache_tokens", &|| {
            local(&bad, 120 * g)
        }),
    ] {
        let (e0, e1) = pair_pre(&mut rk0, &mut rk1, c1, f1);
        assert!(
            e0.unwrap_err().to_string().contains(w0) && e1.unwrap_err().to_string().contains(w1)
        );
    }
    std::fs::write(prof.join("recipe.toml"), "name=\"base-name\"\n[weights]\npath=\"w\"\n[profile.auto]\nfilter={gpus=2}\n[profile.auto.serve]\nserved_model_name=\"profile-served\"\n").unwrap();
    let pe = Source::open(
        Some(Origin::Recipe(prof.display().to_string())),
        Progress::default(),
    )
    .unwrap()
    .serve_options_ranked(
        &ws("--mentat 127.0.0.1:1 --ranks 2 --join-timeout 1"),
        Default::default(),
        None,
    )
    .err()
    .unwrap()
    .to_string();
    assert!(
        pe.contains("profile-served") && !pe.contains("base-name"),
        "{pe}"
    );
    // serve_probe preserves base.serve HTTP flags identically for multi-node.
    let pdoc = serde_json::json!({"schema": "2.0.0", "kind": "model", "model": {"id": "probe-http", "native_max_model_len": 4096, "min_context": 4096, "target_context": 4096, "max_slots": 4}, "base": {"serve": {"max_connections": 512, "served_model_name": "pretty-name", "api_key": "secret", "port": 9123}}, "kv": {"ladder": ["fp8"], "bytes_per_token": {"fp8": 1}}, "variants": [{"name": "k4", "default": true, "min_kv": "fp8", "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 1000000}}]});
    let sc =
        serde_json::json!({"scoped": [{"for": {"nodes": 2}, "size": {"device_bytes": 1000000}}]});
    let pov = serde_json::json!({"schema": "2.0.0", "kind": "overlays", "model": "probe-http", "overlays": {"host": sc, "cuda": sc, "metal": sc, "rocm": sc, "intel": sc}});
    std::fs::write(pdir.join("model.json"), pdoc.to_string()).unwrap();
    std::fs::write(pdir.join("overlays.json"), pov.to_string()).unwrap();
    let psrc = Source::open(
        Some(Origin::Recipe(pdir.display().to_string())),
        Progress::default(),
    )
    .unwrap();
    let (solo, multi) = (
        psrc.serve_probe(&[]).unwrap(),
        psrc.serve_probe(&ws("--rank 0 --peers 127.0.0.1:1,127.0.0.1:2"))
            .unwrap(),
    );
    let http = |o: &tessera_serve::start::Options| {
        (o.max_connections, o.name.clone(), o.api_key.clone(), o.port)
    };
    assert_eq!(
        http(&solo),
        (512, Some("pretty-name".into()), Some("secret".into()), 9123)
    );
    assert_eq!(http(&multi), http(&solo));
}

#[test]
fn clamps_kv_budget() {
    use crate::size::{Specs, base_room, check_fit, kv_page_rows, plan_clamped};
    use tessera_engine::sizer::Sizes;
    let (page, mem, g) = (kv_page_rows(), 24u64 << 30, 1_000_000_000u64);
    let sp = |free| Specs {
        backend: "cuda".into(),
        memory: mem,
        free: Some(free),
        ..Default::default()
    };
    let db = tessera_engine::device_budget(Device, mem, false).unwrap();
    assert_eq!(
        [
            base_room(&sp(mem), Device),
            base_room(&sp(db - 1), Device),
            base_room(&sp(mem), Bytes(20 << 30)),
            base_room(&sp(mem), Off)
        ],
        [db, db - 1, 20 << 30, mem]
    );
    for (req, mlen, w, f, bpt, cap, el, want) in [
        (
            Some(5_152_768),
            131_072,
            84_790_000_000u64,
            0u64,
            5_628u64,
            113_490_000_000u64,
            true,
            Some(5_099_456),
        ),
        (
            Some(10_000_000),
            131_072,
            70 * g,
            25 * g,
            2_000,
            114 * g,
            true,
            Some(9_333_184),
        ),
        (
            Some(262_144),
            131_072,
            100 * g,
            0,
            100_000,
            113_107_200_000,
            true,
            Some(131_072),
        ),
        (
            Some(262_144),
            131_072,
            100 * g,
            0,
            100_000,
            110 * g,
            true,
            None,
        ),
        (
            Some(8_192),
            4_097,
            0,
            0,
            1_000,
            4_160_000,
            true,
            Some(4_160),
        ),
        (Some(8_192), 4_097, 0, 0, 1_000, 4_150_000, true, None),
        (Some(4_100), 4_097, 0, 0, 1_000, 4_160_000, true, None),
        (
            Some(5_152_768),
            131_072,
            84_790_000_000,
            0,
            5_628,
            113_490_000_000,
            false,
            None,
        ),
        (
            None,
            4096,
            db + 1,
            0,
            0,
            base_room(&sp(mem), Device),
            true,
            None,
        ),
    ] {
        let r = plan_clamped(req, mlen, cap, 0, false, el, |kv| {
            Ok(Sizes {
                weights: w,
                kept: f + kv.unwrap_or(0) as u64 * bpt,
                ..Default::default()
            })
        })
        .unwrap();
        assert!(
            r.clamped == want
                && r.clamped.map_or_else(
                    || r.need <= r.avail
                        || check_fit(r.need, r.avail, 0, None)
                            .unwrap_err()
                            .to_string()
                            .contains("recipe needs"),
                    |to| to.is_multiple_of(page) && r.need <= r.avail
                )
        );
    }
    let step = plan_clamped(Some(1024), 512, 1000, 0, false, true, |kv| {
        Ok(Sizes {
            kept: (kv.unwrap() as u64).div_ceil(128) * 128,
            ..Default::default()
        })
    })
    .unwrap();
    assert!(step.clamped == Some(832) && step.need <= 1000);
}

#[test]
fn calibrates_boot_memory() {
    let dry = tessera_engine::sizer::Sizes {
        weights: 9,
        kept: 3,
        scratch: 1,
        ple: 2,
        ..Default::default()
    };
    for (integrated, device, host, want) in [
        (false, Some(15), 40, Some((2, 12))),
        (false, Some(2), 40, None),
        (false, None, 40, None),
        (true, Some(15), 40, Some((2, 12))),
        (true, None, 18, Some((3, 13))),
        (true, None, 4, None),
    ] {
        assert_eq!(crate::size::calibrate(dry, integrated, device, host), want);
    }
}
