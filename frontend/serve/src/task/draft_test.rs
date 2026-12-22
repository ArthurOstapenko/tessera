use super::draft::{SpecRun, retune_step, serve_tuned, settle};
use super::intake::{Arrival, Feed, Waker};
use super::tune::{Asked, ReloadMode, Tuner};
use std::sync::{Arc, mpsc, mpsc::Sender};
use tessera_engine::{Engine, Error, Event, Norm, Recipe, Request, Settings, Sink, SpecStats};
use tessera_engine::{PathSeg, Pins, form, testing::host_settings, turns::Turns};
use tessera_engine::{metrics::WAITING, progress::Progress, progress::Unit};
use tessera_models::{decoder::Config, decoder::stepper, shared::Swiglu};
use tessera_tasks::{Job, api::Tune};
#[test]
fn draft_waiting_metrics() {
    struct Spy(Vec<u64>, Option<mpsc::Sender<Job>>, usize, Option<Error>);
    impl SpecRun for Spy {
        fn generate(&mut self, _: Request, sink: &mut Sink) -> Result<SpecStats, Error> {
            self.0.push(WAITING.get());
            if let Some(err) = self.3.take() {
                return Err(err);
            }
            if let Some(tx) = self.1.take() {
                let _ = tx.send(Job::new(Request::default(), Box::new(|_| true)));
                self.0.push(WAITING.get());
            }
            if self.2 > 0 && self.0.len() >= self.2 {
                return Err(Error::Guided);
            }
            let _ = sink(Event::Token(7));
            Ok(SpecStats::default())
        }
        fn settle(&mut self) -> Result<(), Error> {
            Ok(())
        }
        fn follow(&mut self) -> Result<(), Error> {
            Ok(())
        }
    }
    let mk = |c: Sender<_>| Job::new(Default::default(), Box::new(move |e| c.send(e).is_ok()));
    let feed = |rx| Feed::new(rx, Box::new(Arrival::default()));
    let ((ev, got), (tx, rx)) = (mpsc::channel(), mpsc::channel());
    let (peer, d) = (mk(ev.clone()), Settings::default());
    tx.send(mk(ev.clone())).unwrap();
    let mut spy = Spy(vec![], Some(tx), 0, None);
    serve_tuned(&d, &mut feed(rx), None, ("test", true), &mut spy).unwrap();
    assert_eq!((spy.0, WAITING.get()), (vec![1, 2, 1], 1));
    let (mut s, (tx, rx), r) = (host_settings(), mpsc::channel(), Default::default());
    s.memory = tessera_engine::Memory::Bytes(1);
    let g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    let mut spy = Spy(vec![], None, 3, Engine::open(g, 16, &r, &s).err());
    (0..4).for_each(|_| tx.send(mk(ev.clone())).unwrap());
    drop((tx, ev));
    assert!(serve_tuned(&s, &mut feed(rx), None, ("t", true), &mut spy).is_err());
    assert_eq!((spy.0, WAITING.get()), (vec![4, 3, 2], 1));
    drop(peer);
    let got: Vec<_> = got.iter().collect();
    let e = &got[1];
    assert!(matches!(e, Event::Error { message: m, retryable: false } if m.contains("available")));
    assert!(got[2] == Event::Token(7) && WAITING.get() == 0);
}
#[test]
fn mtp_recipe_paged() {
    let (s, mut o) = (host_settings(), crate::start::Options::default());
    let d = |o: &_| super::mtp::draft_recipe((o, &s), Default::default(), &None, true);
    assert!(d(&o).kept.page().is_none());
    o.kv_stores.push("ram:,size=1M".into());
    assert!(d(&o).kept.page().is_some());
    let mut c = tessera_engine::qwen35::small();
    (c.stack.max_seqs, c.stack.max_context) = (1, 16);
    c.stack.taps = vec![tessera_engine::qwen35::mtp_tap_layer(&c)];
    let tg = tessera_engine::qwen35::stepper(&c);
    let mg = tessera_engine::qwen35::mtp_stepper(&tessera_engine::qwen35::mtp_config(&c));
    let mut e = Engine::open(tg, 16, &Recipe::default(), &s).unwrap();
    let mut dr = tessera_engine::MtpDrafter::open(mg, 16, &Recipe::default(), &s).unwrap();
    let mut mo = crate::start::Options::default();
    mo.given.insert("--prefix-marks", vec!["0".into()]);
    assert!(super::mtp::check_mtp_marks(&mo, &mut e, &mut dr).is_ok());
    mo.given.insert("--prefix-marks", vec!["64".into()]);
    assert!(super::mtp::check_mtp_marks(&mo, &mut e, &mut dr).is_err());
    mo.given.insert("--reuse-prefix", vec![]);
    assert!(super::mtp::check_mtp_marks(&mo, &mut e, &mut dr).is_ok());
}
#[test]
fn retune_target_paths() {
    let g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    let (o, s, mut cur) = (Default::default(), host_settings(), Recipe::default());
    cur.shape.set("spec:tree_budget", 8).unwrap();
    let mut eng = Engine::open(g.clone(), 16, &cur, &s).unwrap();
    let seat = Turns::new(tessera_routes::mocks::RULES).seat("m", 0, 0);
    seat.loaded(1, 0.0, 1);
    let w = (Waker::Seat(seat.asker()), None);
    let t = Tuner::new("m", &eng, &g, 4, &cur, w).reload_mode(ReloadMode::Retune);
    let call = |e: &mut Engine, c: &mut Recipe, a: Asked| {
        let (err, fatal) = retune_step((&o, &s), (e, c), a.recipe, (4, 8));
        settle(&t, fatal, |t| t.loaded(e, c, 0.0, err))
    };
    let ok = br#"{"recipe":{"shape":[["spec:tree_budget",8],["attn_res:warps",4]]}}"#;
    let step = tessera_engine::turns::Turn::Step { admit: true };
    assert!(t.apply(ok).unwrap()["live"] == false && seat.next() == step);
    let taken = t.take().unwrap();
    seat.stepped((false, 0), 1);
    assert!(call(&mut eng, &mut cur, taken).is_ok() && seat.next() == step);
    let r = t.recipe();
    assert!(r["loads"] == 1 && r["error"].is_null() && eng.knob("attn_res", "warps", 1) == Some(4));
    assert!(t.apply(br#"{"recipe":{"kept_rows":8}}"#).unwrap()["live"] == false);
    call(&mut eng, &mut cur, t.take().unwrap()).unwrap();
    assert!(t.recipe()["error"].to_string().contains("full reload"));
    assert!(cur.kept_rows.is_none() && cur.shape.get("attn_res", "warps") == Some(4));
    let mut bad = cur.clone();
    (bad.favor, bad.require_favored) = (Some("no_such_rule".into()), true);
    assert!(t.apply(br#"{"force":true}"#).is_ok());
    let mut a = t.take().unwrap();
    (a.recipe, a.force) = (bad, false);
    let err = call(&mut eng, &mut cur, a).unwrap_err();
    let r = t.recipe();
    assert!(r["error"] == err && r["closed"] == true && r["recipe"] == serde_json::json!(cur));
    assert!(t.apply(ok).unwrap_err().contains("worker stopped"));
}
#[test]
fn live_only_mode() {
    let g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    let (cur, s) = (Recipe::default(), host_settings());
    let eng = Engine::open(g.clone(), 16, &cur, &s).unwrap();
    let seat = Turns::new(tessera_routes::mocks::RULES).seat("m", 0, 0);
    let w = || (Waker::Seat(seat.asker()), None);
    let mk = |m| Tuner::new("m", &eng, &g, 4, &cur, w()).reload_mode(m);
    let put = |t: &Tuner, s| t.apply(format!(r#"{{"recipe":{{"shape":[{s}]}}}}"#).as_bytes());
    let t = mk(ReloadMode::Retune);
    let res = put(&t, r#"["spec:suffix_max",64]"#).unwrap();
    let asked = t.take().unwrap();
    assert!(res["applying"] == true && res["live"] == true && asked.live);
    assert_eq!(asked.recipe.shape.get("spec", "suffix_max"), Some(64));
    t.loaded_live(&asked.recipe, 0.001);
    assert_eq!(t.recipe()["loads"], 1);
    let boot = [
        r#"["spec:tree_budget",8]"#,
        r#"["spec:dflash_overlap",0]"#,
        r#"["spec:ttt_lr",100]"#,
        r#"["spec:dual_dwell",12]"#,
        r#"["spec:tree_budget",8],["attn_res:warps",4]"#,
    ];
    for s in boot {
        assert!(put(&t, s).unwrap_err().contains("boot-only spec"));
    }
    let res = put(&t, r#"["spec:lp_scale",1200],["attn_res:warps",4]"#).unwrap();
    assert!(res["live"] == false && res["lowered"].is_object() && !t.take().unwrap().live);
    let err = t.apply(br#"{"draft":{"shape":[]}}"#).unwrap_err();
    assert!(err.contains("no drafter"));
    let t = mk(ReloadMode::LiveOnly);
    assert_eq!(t.schema()["reload_mode"], "live_only");
    let live = put(&t, r#"["spec:draft_mode",2],["spec:draft_chain",2]"#).unwrap();
    assert_eq!(live["live"], true);
    t.loaded_live(&t.take().unwrap().recipe, 0.001);
    assert_eq!(t.apply(b"{}").unwrap()["unchanged"], true);
    assert!(t.apply(br#"{"force":true}"#).is_err() && put(&t, r#"["attn_res:warps",4]"#).is_err());
}
#[test]
fn ranked_guided_steps() {
    use super::draft::guided_steps as gs;
    use tessera_engine::Steps::{Masked, Plain};
    assert!(gs(false, true) == Ok((None, Masked)) && gs(false, false) == Ok((None, Plain)));
    let msg = Some("batched speculative decoding");
    assert!(gs(true, false) == Ok((msg, Plain)) && gs(true, true).is_err());
}
fn open_spec_pair(r: &crate::ranks::Ranks, rec: &Recipe) -> (Engine, tessera_engine::MtpDrafter) {
    use tessera_engine::{MtpDrafter, Place, qwen35, testing::float_weights as fw};
    let (s, tg) = (
        host_settings(),
        stepper::<Norm, Swiglu>(&Config::toy(2, 128)),
    );
    let mut mc = qwen35::small();
    (mc.stack.max_seqs, mc.stack.max_context) = (2, 128);
    let mg = qwen35::mtp_stepper(&qwen35::mtp_config(&mc));
    let (tw, mw) = (fw(&tg, 3), fw(&mg, 7));
    let (t_links, d_links) = super::draft::split_links(r.rejoin(&s, rec).unwrap());
    let mut e = r.open(t_links, tg, 128, (rec, &s)).unwrap();
    e.load(&tw).unwrap();
    let (sums, grid, link) = d_links.unwrap();
    let p = Place::mesh(sums.ranks() as usize, vec![], false)
        .with_link(link.latency, link.rate, link.tag)
        .with_grid(grid);
    let mut d = MtpDrafter::open_ranked(mg, 128, (rec, &s), p, sums).unwrap();
    d.load(&mw).unwrap();
    e.ready().unwrap();
    (e, d)
}
fn spec_opts(r: crate::ranks::Ranks, slots: usize, kv: Vec<String>) -> crate::start::Options {
    crate::start::Options {
        ranks: r,
        slots,
        kv_stores: kv,
        ..Default::default()
    }
}
#[test]
fn spec_kv_startup() {
    use super::generate::{kv_ready as kvr, kv_ready_with as kvw};
    use super::mtp::{ready_mtp_kv as mkv, ready_mtp_peer as mpr};
    use tessera_engine::{kv::KvConfig, progress::Progress};
    let mut paged = Recipe {
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    paged.kept_rows = Some(32);
    let (s, p) = (host_settings(), Progress::default());
    let ram = Some(KvConfig::default_ram(1 << 20));
    // Default RAM mismatch across ranks attaches none without hanging.
    let ([lead, other], r1, p1) = (crate::ranks_test::pair(), paged.clone(), p.clone());
    let f = std::thread::spawn(move || {
        let ((mut e, mut d), o) = (open_spec_pair(&other, &r1), spec_opts(other, 2, vec![]));
        let cfg = kvw((&o, &p1), Ok(None), &mut e).unwrap();
        let out = (
            mpr(&o, &mut e, &mut d, cfg, &p1).unwrap(),
            e.host_tier_info().is_some(),
        );
        e.follow().unwrap();
        out
    });
    let ((mut e, mut d), o) = (open_spec_pair(&lead, &paged), spec_opts(lead, 2, vec![]));
    let cfg = kvw((&o, &p), Ok(ram.clone()), &mut e).unwrap();
    assert!(mpr(&o, &mut e, &mut d, cfg, &p).unwrap().is_none() && e.host_tier_info().is_none());
    e.dismiss().unwrap();
    assert_eq!(f.join().unwrap(), (None, false));
    // Target-only DFlash path matches default mismatch and explicit error.
    let ([lead, other], r1) = (crate::ranks_test::pair(), paged.clone());
    let (s1, p1) = (s.clone(), p.clone());
    let f = std::thread::spawn(move || {
        let ((mut e, _), mut o) = (open_spec_pair(&other, &r1), spec_opts(other, 2, vec![]));
        assert!(kvw((&o, &p1), Ok(None), &mut e).unwrap().is_none());
        o.kv_stores = vec!["ram:,size=1M".into()];
        kvr(&o, &s1, &mut e, &p1).unwrap_err()
    });
    let ((mut e, _), o0) = (open_spec_pair(&lead, &paged), spec_opts(lead, 2, vec![]));
    assert!(kvw((&o0, &p), Ok(ram), &mut e).unwrap().is_none());
    let (e0, e1) = (kvr(&o0, &s, &mut e, &p).unwrap_err(), f.join().unwrap());
    assert!(e0.contains("ranks differ, kinds [0, 2]") && e1.contains("ranks differ, kinds [0, 2]"));
    // Asymmetric MTP drafter failure fails both ranks cleanly.
    let ssd = |t| {
        let d = tessera_testkit::Scratch::new(t);
        (vec![format!("ssd:{},size=1M", d.display())], d)
    };
    let ([lead, other], (k0, _d0), (k1, d1)) =
        (crate::ranks_test::pair(), ssd("mtpf0"), ssd("mtpf1"));
    std::fs::write(d1.join("mtp"), b"x").unwrap();
    let (r1, s1, p1) = (paged.clone(), s.clone(), p.clone());
    let f = std::thread::spawn(move || {
        let ((mut e, mut d), o) = (open_spec_pair(&other, &r1), spec_opts(other, 2, k1));
        mkv(&o, &s1, &mut e, &mut d, &p1).unwrap_err()
    });
    let ((mut e, mut d), o) = (open_spec_pair(&lead, &paged), spec_opts(lead, 2, k0));
    let (m0, m1) = (
        mkv(&o, &s, &mut e, &mut d, &p).unwrap_err(),
        f.join().unwrap(),
    );
    assert!(m0.contains("rank 1: mtp kv store:") && m1.contains("rank 1: mtp kv store:"));
    // SSD attaches, slot skew fails, and parse errors agree.
    let ([lead, other], (k0, _d2), (k1, _d3)) =
        (crate::ranks_test::pair(), ssd("mtpok0"), ssd("mtpok1"));
    let (r1, s1, p1) = (paged.clone(), s.clone(), p.clone());
    let f = std::thread::spawn(move || {
        let ((mut e, mut d), mut o) = (open_spec_pair(&other, &r1), spec_opts(other, 2, k1));
        let ok = mkv(&o, &s1, &mut e, &mut d, &p1).unwrap().is_some();
        let skew = mkv(&o, &s1, &mut e, &mut d, &p1).unwrap_err();
        o.slots = 1;
        let skip = mkv(&o, &s1, &mut e, &mut d, &p1).unwrap();
        o.kv_stores = vec!["bogus".into()];
        let bad = mkv(&o, &s1, &mut e, &mut d, &p1).unwrap_err();
        e.follow().unwrap();
        (ok, skew, skip, bad)
    });
    let ((mut e, mut d), mut o) = (open_spec_pair(&lead, &paged), spec_opts(lead, 2, k0));
    let ok0 = mkv(&o, &s, &mut e, &mut d, &p).unwrap().is_some();
    o.slots = 1;
    let s0 = mkv(&o, &s, &mut e, &mut d, &p).unwrap_err();
    let k0_skip = mkv(&o, &s, &mut e, &mut d, &p).unwrap();
    o.kv_stores.clear();
    let b0 = mkv(&o, &s, &mut e, &mut d, &p).unwrap_err();
    e.dismiss().unwrap();
    let (ok1, s1, k1_skip, b1) = f.join().unwrap();
    assert!(ok0 && ok1 && k0_skip.is_none() && k1_skip.is_none() && e.kv_store_stats().is_some());
    assert!(s0 == s1 && s0.contains("ranks differ, active [0, 1]"));
    assert!(b0.contains("rank 1:") && b1.contains("rank 1:"));
}
#[test]
fn draft_head_recipe() {
    let (h, bf) = ([PathSeg::Field("head".into())], form::BF16_FORM);
    let (s, lm) = (host_settings(), Pins::all(form::named("mxfp8").unwrap()));
    let bp = lm.clone().pin("head", form::named("int4_g32").unwrap());
    let nat = lm.clone().pin("head", bf);
    let lb = Pins::all(bf).pin("head", bf);
    let mut o = spec_opts(Default::default(), 1, vec![]);
    let nm = |p: &Pins| (p.form(&h).name(), p.weights.name());
    let dr = |o: &_, p: &Pins, k| super::mtp::draft_recipe((o, &s), p.clone(), &None, k).pins;
    let chk = |o: &mut crate::start::Options, d: &str, l: &Pins, p: &Pins, w| {
        o.draft_lower.insert(Recipe::default()).pins = l.clone();
        let _ = (!d.is_empty()).then(|| o.flag("--draft-head-dtype", d.into()).unwrap());
        let a = nm(&super::draft::initial_draft_recipe(o, p.clone()).pins);
        assert_eq!((a, nm(&dr(o, p, false))), (w, w));
    };
    chk(&mut o, "", &lb, &bp, ("bf16", "bf16"));
    chk(&mut o, "int4_g32", &lb, &bp, ("int4_g32", "bf16"));
    assert_eq!(nm(&dr(&o, &Pins::default(), true)), ("bf16", "bf16"));
    assert_eq!(nm(&super::lowering(&o, Some(Pins::all(bf))).pins).0, "bf16");
    chk(&mut o, "native", &lm, &nat, ("bf16", "mxfp8"));
}
#[test]
fn draft_head_rejects() {
    let gate = |o: &_| super::pick(o).and_then(|e| super::hooks(o, e));
    let mut o = spec_opts(Default::default(), 1, Vec::new());
    let m = serde_json::from_str(r#"{"config.json":{}}"#).unwrap();
    o.config = tessera_bundle::Overrides::new(m);
    assert!(gate(&o).is_ok() && o.flag("--draft-head-dtype", "native".into()).is_some());
    assert!(gate(&o).is_ok() && o.flag("--draft-head-dtype", "int4_g32".into()).is_some());
    assert!(gate(&o).is_err() && o.given.insert("--draft", vec![]).is_none() && gate(&o).is_ok());
    assert!(o.given.insert("--mtp", vec![]).is_none() && gate(&o).is_ok());
    assert!(o.given.remove("--draft").is_some() && gate(&o).is_ok());
    let t = Arc::new(Turns::new(tessera_routes::mocks::RULES));
    let (sl, st) = (
        Default::default(),
        Progress::default().step("l", Unit::Items, None),
    );
    let l = super::Load::new(&o, crate::loading_test::INFO, &sl, st, None, &t);
    assert!(super::mtp::open(&l, host_settings()).is_err_and(|e| e.contains("headless")));
}
#[test]
fn draft_recipe_inheritance() {
    use tessera_engine::{Compute, DType, Dtype};
    let j = r#"{"sums":{"all":"Bf16","named":[["*.down","Fp8"]],"spots":[["layer.0","F16"]]},"compute":"bf16","launch":{"graphs":false,"pdl":false},"favor":"tgt","require_favored":true,"barred":["b"],"scoped":[{"at":"layer.0","barred":["k"]}],"kept":"paged","kept_rows":64,"index_rows":[32,32]}"#;
    let mut lo: Recipe = serde_json::from_str(j).unwrap();
    (lo.pins, lo.config) = (Pins::all(form::F32_FORM), Some("{}".into()));
    let (s, bf) = (host_settings(), Pins::all(form::BF16_FORM));
    let mut o = spec_opts(Default::default(), 1, vec![]);
    o.lower = Some(lo.clone());
    let m = |o: &_, k| super::mtp::draft_recipe((o, &s), bf.clone(), &None, k);
    let d = |o: &_| super::draft::initial_draft_recipe(o, bf.clone());
    let chk = |o: &_, p: &dyn Fn(&Recipe) -> bool| [m(o, true), m(o, false), d(o)].iter().all(p);
    let def = |r: &Recipe| r.compute == Compute::Exact && r.launch.graphs && r.launch.pdl;
    let df = d(&o);
    assert!(df.sums == lo.sums && df.compute == lo.compute && df.launch == lo.launch);
    assert!(df.favor.is_none() && df.barred.is_empty() && df.scoped.is_empty());
    assert!(df.kept.page().is_none() && df.kept_rows.is_none() && df.index_rows.is_none());
    assert!(df.config.is_none() && !df.require_favored && df.pins.weights.name() == "bf16");
    o.require_favored = true;
    assert!(chk(&o, &|r| r.require_favored));
    let (mut dl, mut ex, mut rl) = (Recipe::default(), Recipe::default(), Recipe::default());
    dl.shape.set("p2p_sum:threads", 64).unwrap();
    (dl.favor, o.require_favored) = (Some("x".into()), false);
    o.draft_lower = Some(dl.clone());
    assert!(chk(&o, &|r| r.sums == lo.sums
        && def(r)
        && !r.require_favored));
    o.require_favored = true;
    assert!(chk(&o, &|r| r.require_favored
        && r.favor.as_deref() == Some("x")));
    (o.require_favored, dl.require_favored) = (false, true);
    o.draft_lower = Some(dl);
    assert!(chk(&o, &|r| r.require_favored));
    (ex.sums.all, ex.sums.named) = (Some(DType::F32), vec![("*.up".into(), DType::Bf16)]);
    o.draft_lower = Some(ex.clone());
    assert!(chk(&o, &|r| r.sums == ex.sums && def(r)));
    rl.dtype.push(Dtype::parse("@sum=f32").unwrap());
    o.draft_lower = Some(rl);
    let st = Some(&("*".into(), DType::F32));
    assert!(chk(&o, &|r| r.sums.all == Some(DType::F32)
        && r.sums.named.last() == st));
    assert!(chk(&o, &|r| r.sums.spots.last() == st));
}
