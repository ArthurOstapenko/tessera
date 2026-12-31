use super::draft::{
    auto_batch_adaptive as ab, auto_dflash_adaptive as ad, auto_sparse_adaptive as asp,
};
use super::draft_test::{paged, spec_opts};
use super::generate::{Opened, check_lowering, draft_recipe, kv_ready, lowering, warm_bucket};
use super::tune::reopen;
use super::{Pick, pick};
use crate::ranks::Ranks;
use crate::ranks_test::{Spy, both, finish, pair};
use crate::start::{Options, flags};
use std::{path::Path, sync::Arc};
use tessera_engine::form::{BF16_FORM, F32_FORM};
use tessera_engine::progress::{Event, Open, Progress, State};
use tessera_engine::testing::{float_weights, host_settings, set_budget};
use tessera_engine::{Backend, Compute, DType, Dtype, Engine, Pick as DevicePick, Pins, Recipe};
use tessera_engine::{Error, Memory, Norm, Settings, Site, mla};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
/// A recipe with `pins`.
fn pinned(pins: Pins) -> Recipe {
    Recipe {
        pins,
        ..Recipe::default()
    }
}
/// Owned flags parse, and the most given flags pick.
#[test]
fn flags_pick_entries() {
    let mut o = Options::default();
    assert!(o.switch("--guided") && !o.explain_lowering && o.switch("--explain-lowering"));
    assert!(o.explain_lowering && o.switch("--require-fast-path") && o.require_fast_path);
    let fl = flags();
    assert!(fl.contains("--explain-lowering") && fl.contains("--kv-dtype"));
    assert!(fl.contains("--head-dtype") && o.flag("--image-size", "big".into()).is_none());
    assert!(o.flag("--max-batch-rows", "0".into()).is_none());
    assert!(o.flag("--max-batch-rows", "64".into()).is_some() && o.max_batch_rows == Some(64));
    for bad in ["int4_g32", "nvfp4_g16", "bogus"] {
        assert!(o.flag("--kv-dtype", bad.into()).is_none());
    }
    let bf = Pins::default().kept(BF16_FORM);
    let kept = |o: &Options, p| draft_recipe(o, p, Recipe::default()).pins.kept.name();
    assert!(o.flag("--kv-dtype", "f32".into()).is_some() && kept(&o, bf.clone()) == "f32");
    o.dtypes = vec![Dtype::parse("@kept=fp8").unwrap()];
    assert_eq!(kept(&o, bf.clone()), "bf16");
    assert!(o.flag("--kv-dtype", "bf16".into()).is_some() && kept(&o, Pins::default()) == "fp8");
    o.dtypes.clear();
    for k in ["int4", "nvfp4", "fp8"] {
        o.flag("--kv-dtype", k.into()).unwrap();
        assert!(kept(&o, bf.clone()) == "bf16" && kept(&o, Pins::default()) == "fp8");
    }
    for f in ["--head-dtype", "--draft-head-dtype"] {
        let _ = ["bogus", "int4"].map(|d| assert!(fl.contains(f) && o.flag(f, d.into()).is_none()));
        let _ = ["native", "ec_mxfp8", "int4_g32"].map(|d| o.flag(f, d.into()).unwrap());
    }
    let cfg = super::generate::config_with_vision(&o, &Settings::default());
    assert!(o.head_dtype.as_deref() == Some("int4_g32") && cfg.draft_head() == Some("int4_g32"));
    let _ = ["--head-dtype", "--draft-head-dtype"].map(|f| o.flag(f, "native".into()).unwrap());
    assert!(o.head_dtype.as_deref() == Some("native") && o.config.draft_head() == Some("native"));
    let base = Pins::all(BF16_FORM).pin("*.down", BF16_FORM);
    o.lower = Some(pinned(Pins::all(F32_FORM).kept(BF16_FORM)));
    let m = lowering(&o, Some(base.clone()));
    assert_eq!((m.pins.weights.name(), m.pins.named.len()), ("bf16", 1));
    assert_eq!(m.pins.kept.name(), "fp8");
    o.kv_dtype = None;
    let r = lowering(&o, Some(base.clone()));
    assert!(r.pins.kept.name() == "bf16" && r.pins.named.len() == 1 && r.pins.is_native());
    (o.lower, o.lower_kept) = (Some(Recipe::default()), Some(F32_FORM));
    let p = lowering(&o, Some(Pins::all(BF16_FORM).kept(BF16_FORM)));
    assert_eq!(p.pins.kept.name(), "f32");
    o.lower_kept = None;
    o.lower = Some(pinned(Pins::all(F32_FORM).activations(F32_FORM)));
    let f = lowering(&o, Some(base));
    assert!(!f.pins.is_native() && f.pins.activations.name() == "f32");
    assert!(o.flag("--task", "paint".into()).is_none());
    assert!(matches!(pick(&o).map(|e| &e.pick), Ok(Pick::Plain)));
    o.flag("--draft", "d".into()).unwrap();
    assert!(matches!(pick(&o).map(|e| e.pick), Ok(Pick::Given(f)) if f == ["--draft"]));
    assert!(o.flag("--mtp", "0".into()).is_none());
    o.flag("--mtp", "2".into()).unwrap();
    assert!(matches!(pick(&o).map(|e| e.pick), Ok(Pick::Given(f)) if f == ["--draft", "--mtp"]));
    o.flag("--task", "image".into()).unwrap();
    assert!(pick(&o).is_err());
    for (s, m, c, want) in [
        (1, false, Some((128, 8)), false),
        (4, false, None, false),
        (4, false, Some((8, 8)), false),
        (4, true, Some((128, 8)), false),
        (4, false, Some((128, 8)), true),
    ] {
        assert!(ab(s, m, c) == want && ad(s, m, c, false) == want);
    }
    assert!(asp(false, Some((128, 8))) && !asp(true, Some((128, 8))) && !asp(false, Some((8, 8))));
    assert!(ad(1, false, None, true) && !ad(1, true, None, true));
    let (model, d) = (Path::new("/models/qwen"), Path::new("/d"));
    assert_eq!(super::draft::draft_path(Some("auto"), model), model);
    assert_eq!(super::draft::draft_path(Some("/d"), model), d);
    let mut page = Options::default();
    assert!(page.flag("--kv-cache-tokens", "0".into()).is_none());
    assert!(page.flag("--kv-cache-tokens", "1024".into()).is_some());
    let pr = lowering(&page, None);
    assert_eq!((pr.kept.name(), pr.kept_rows), ("paged", Some(1024)));
}
#[test]
fn dtypes_fold() {
    let mut lower = Recipe::default();
    lower.dtype.push(Dtype::parse("@kept=bf16").unwrap());
    let mut opts = Options::default();
    opts.lower.replace(lower);
    let given = "@kept=fp8 @norm=f32 :operand=bf16 *.down@sum=fp8 layer.*@norm=bf16";
    let scoped = "layer.0,2.attention@kept=bf16 layer.1-26@matmul:operand=bf16 layer.0@sum=bf16";
    for flag in given.split(' ').chain(scoped.split(' ')) {
        assert!(opts.flag("--dtype", flag.into()).is_some(), "{flag}");
    }
    let recipe = lowering(&opts, None);
    let norm = recipe.pins.site_form(Site::Norm).map(|f| f.name());
    assert_eq!((recipe.pins.kept.name(), norm), ("fp8", Some("f32")));
    assert_eq!(recipe.sums.named, [("*.down".into(), DType::Fp8)]);
    assert_eq!(recipe.sums.spots, [("layer.0".into(), DType::Bf16)]);
    assert_eq!(recipe.compute, Compute::Bf16);
    let l0 = recipe.pins.at("layer.0.attention");
    assert_eq!(l0.site_form(Site::Norm).map(|f| f.name()), Some("bf16"));
    assert!(l0.kept.name() == "bf16" && recipe.pins.at("layer.1.attention").kept.name() == "fp8");
    assert!(recipe.scoped.len() == 1 && recipe.scoped[0].at == "layer.1-26");
    assert_eq!(recipe.scoped[0].compute, Some(Compute::Bf16));
    let bad = "@sum=u8 @nowhere=bf16 a.*@norm=bf16 layer.0@output=bf16 layer.0@activation=native";
    for bad in bad.split(' ').chain(["layer.0@kept=native", "@kept"]) {
        assert!(opts.flag("--dtype", bad.into()).is_none(), "{bad}");
    }
    assert!(recipe.pins.is_native() && !recipe.pins.is_native_kept());
    let mut kv = Options::default();
    assert!(lowering(&kv, None).pins.is_native_kept());
    let set = |o: &mut Options, k, v: &str| o.flag(k, v.into()).is_some();
    assert!(set(&mut opts, "--dtype", "@activation=f32"));
    assert!(!lowering(&opts, None).pins.is_native());
    assert!(set(&mut opts, "--dtype", "@activation=native"));
    assert!(set(&mut opts, "--dtype", "@kept=native"));
    let nat = lowering(&opts, None);
    assert!(nat.pins.is_native() && nat.pins.is_native_kept());
    let json = serde_json::to_string(&nat.pins).unwrap();
    assert_eq!(serde_json::from_str::<Pins>(&json).unwrap(), nat.pins);
    assert!(set(&mut kv, "--kv-dtype", "native") && lowering(&kv, None).pins.is_native_kept());
    assert!(set(&mut kv, "--kv-dtype", "f32") && !lowering(&kv, None).pins.is_native_kept());
    assert!(set(&mut opts, "--shape", "p2p_sum:threads=256"));
    assert!(!set(&mut opts, "--shape", "p2p_sum:threads=7"));
    assert!(!set(&mut opts, "--shape", "p2p_sum:lanes=64"));
    let sh = lowering(&opts, None).shape;
    assert_eq!(sh.get("p2p_sum", "threads"), Some(256));
    assert!(set(&mut opts, "--shape", "spec:draft_mode=1"));
    assert_eq!(opts.draft_knobs().get("spec", "draft_mode"), None);
    assert!(!set(&mut opts, "--draft-shape", "spec:suffix_max=8"));
    assert!(set(&mut opts, "--draft-shape", "p2p_sum:threads=128"));
    assert_eq!(opts.draft_knobs().get("p2p_sum", "threads"), Some(128));
    let mut dl = Recipe::default();
    dl.shape.set("p2p_sum:threads", 64).unwrap();
    opts.draft_lower = Some(dl.clone());
    assert_eq!(opts.draft_knobs().get("p2p_sum", "threads"), Some(128));
    assert!(opts.draft_dtypes().is_empty());
    opts.draft_shapes = Default::default();
    let dr = draft_recipe(&opts, Pins::default(), dl.clone());
    assert!(dr.shape.get("p2p_sum", "threads") == Some(64) && dr.dtype.is_empty());
    // Explicit `[draft.lower].pins` still honors CLI `--kv-dtype`.
    let dk = |o: &Options, p, dl| draft_recipe(o, p, dl).pins.kept.name();
    let mut dl_pins = dl;
    dl_pins.pins.weights = tessera_engine::form::named("fp8").unwrap();
    opts.flag("--kv-dtype", "int4".into()).unwrap();
    assert_eq!(dk(&opts, Pins::default(), dl_pins), "fp8");
    let dl_f32 = pinned(Pins::all(F32_FORM).kept(BF16_FORM));
    opts.flag("--kv-dtype", "f32".into()).unwrap();
    assert_eq!(dk(&opts, Pins::all(BF16_FORM), dl_f32), "f32");
}
#[test]
fn warm_flags() {
    let (mut o, flag) = (Options::default(), "--warm-buckets");
    assert!(o.warm && o.warm_buckets.is_empty());
    for bad in "|1,|1,,2|0|4,0|-1|a|18446744073709551616".split('|') {
        assert!(o.flag(flag, bad.into()).is_none(), "{bad}");
    }
    o.flag(flag, "1,4,256".into()).unwrap();
    assert!(o.warm_buckets == [1, 4, 256] && !o.switch("--no-warm") && o.warm);
    let mut off = Options::default();
    assert!(off.switch("--no-warm") && !off.warm && off.flag(flag, "1".into()).is_none());
}
#[test]
fn deep_warm_fails_offline() {
    let mut cfg = mla::Config::glm53_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 1024);
    cfg.index.as_mut().unwrap().keep = 512;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let recipe: Recipe = serde_json::from_str(
        r#"{"scoped":[{"at":"*","barred":["listed","listed_fused","cpu_listed"]}]}"#,
    )
    .unwrap();
    // Ordinary serving skips deep warm and emits phase progress.
    let (open, spy) = (Arc::new(Open::default()), Arc::new(Spy::default()));
    let mut opts = spec_opts(Ranks::default(), 1, Vec::new());
    opts.max_batch_rows = Some(4);
    opts.progress = Progress::new(open.clone()).also(spy.clone());
    let host = host_settings();
    let mut serving = Engine::open(g.clone(), 1024, &recipe, &host).unwrap();
    let check = |decode: &str| {
        assert!(open.steps().is_empty());
        let seen = spy.take();
        let starts = seen.iter().filter(|e| e.state == State::Start);
        let got: Vec<_> = starts.map(|e| &*e.name).collect();
        let expected = ["check lowering", "warm plans", decode, "warm prefill 4"];
        assert_eq!(got, expected);
        let ends = |e: &&Event| e.state == State::Done && &*e.name == "warm plans";
        let warm = seen.iter().rfind(ends).unwrap();
        assert_eq!((warm.done, warm.total), (2, Some(2)));
    };
    check_lowering(&opts, &mut serving, None).unwrap();
    check("warm decode 1");
    opts.flag("--warm-buckets", "4,4,256".into()).unwrap();
    super::tune::check_retune((&opts, &host), &mut serving, &recipe, (3, 0)).unwrap();
    check("warm decode 4");
    // Shallow warm passes while deep warm fails offline checks.
    let _session = tessera_engine::check::start("sm_121").unwrap();
    let cuda = Settings {
        backend: DevicePick::Gpu(Backend::Cuda),
        ..Settings::default()
    };
    let mut offline = Engine::open(g, 1024, &recipe, &cuda).unwrap();
    offline.warm(4, true).unwrap();
    offline.warm(1, false).unwrap();
    let err = check_lowering(&opts, &mut offline, None).unwrap_err();
    for part in ["phase=prefill", "rows=4", "context=1024"] {
        assert!(err.contains(part), "{err}");
    }
}
/// Reopens as `Source::reload` does, over a faux model.
fn reloaded(o: &Options, now: &Recipe) -> (Opened, Recipe, Option<String>) {
    reopen(now, Recipe::default(), |r: &Recipe| opened(o, r)).unwrap()
}
/// Opens a faux model under `r`, as `Source::engine_as` does.
fn opened(o: &Options, r: &Recipe) -> Result<Opened, String> {
    let settings = host_settings();
    let g = stepper::<Norm, Swiglu>(&Config::toy(2, 128));
    let stored = float_weights(&g, 3);
    let links = o.ranks.rejoin(&settings, r)?;
    let mut engine = o.ranks.open(links, g, 128, (r, &settings))?;
    engine.load(&stored).map_err(|e| e.to_string())?;
    let kv_on = kv_ready(o, &settings, &mut engine, &Progress::default())?;
    Ok((engine, kv_on))
}
#[test]
fn kv_rolls_back() {
    // KV stores need paged rows, so every rank rolls back.
    let ran = both(pair(), |rank, ranks| {
        let dir = tessera_testkit::scratch(&format!("{}-kvrb{rank}", std::process::id()));
        let o = spec_opts(ranks, 4, vec![format!("ssd:{},size=1M", dir.display())]);
        let ((mut eng, kv_on), now, failed) = reloaded(&o, &paged());
        finish(&mut eng, rank);
        (kv_on, now.kept.page().is_some(), failed.unwrap_or_default())
    });
    for (kv_on, paged, failed) in ran {
        assert!(kv_on && paged && failed.contains("kv store"), "{failed}");
    }
}
#[test]
fn warm_oom_policy() {
    let mut mc = mla::Config::glm53_small();
    (mc.stack.max_seqs, mc.stack.max_context) = (1, 4096);
    let (g, r) = (mla::stepper::<mla::RotatedMoe>(&mc), Recipe::default());
    let open = |m| {
        let mut s = host_settings();
        s.memory = m;
        Engine::open(g.clone(), 4096, &r, &s).unwrap()
    };
    assert!(warm_bucket((false, false, true), ("decode", 1, 1), Err(Error::Stateful)).is_ok());
    let off = warm_bucket((true, false, false), ("decode", 8, 1), Err(Error::Stateful));
    assert!(off.unwrap_err().contains("offline"));
    let (mut p, mut dp) = (open(Memory::Off), open(Memory::Off));
    p.warm_minimal(1, false).unwrap();
    let min_d1 = p.bytes();
    p.warm_minimal(2, true).unwrap();
    let min_p2 = p.bytes();
    p.warm_minimal(16, true).unwrap();
    dp.warm_at(1, false, 1).unwrap();
    assert!(min_d1 < min_p2 && min_p2 < p.bytes() && min_d1 < dp.bytes());
    let mut o = spec_opts(Ranks::default(), 4, Vec::new());
    o.max_batch_rows = Some(1);
    set_budget(&mut p, 1);
    let e = check_lowering(&o, &mut p, None).unwrap_err();
    assert!(e.contains("startup") && e.contains("phase=decode, rows=1"));
    check_lowering(&o, &mut open(Memory::Bytes(min_d1)), None).unwrap();
    o.max_batch_rows = Some(128);
    let e = check_lowering(&o, &mut open(Memory::Bytes(min_d1)), None).unwrap_err();
    assert!(e.contains("startup") && e.contains("phase=prefill, rows=2"));
    check_lowering(&o, &mut open(Memory::Bytes(min_p2)), None).unwrap();
    o.flag("--warm-buckets", "1".into()).unwrap();
    check_lowering(&o, &mut open(Memory::Bytes(min_d1)), None).unwrap();
    o.warm_buckets.clear();
    assert!(o.switch("--no-warm") && o.switch("--explain-lowering"));
    check_lowering(&o, &mut p, None).unwrap();
    let errs = both(pair(), |_, ranks| {
        let (s, mut o) = (host_settings(), spec_opts(ranks, 4, Vec::new()));
        let mut rf = Recipe::default();
        (rf.favor, o.max_batch_rows, o.require_fast_path) = (Some("nope".into()), Some(1), true);
        let l = o.ranks.rejoin(&s, &rf).unwrap();
        let mut e = o.ranks.open(l, g.clone(), 4096, (&rf, &s)).unwrap();
        check_lowering(&o, &mut e, None).unwrap_err()
    });
    assert!(errs.iter().all(|e| e.contains("rank 0:")));
}
