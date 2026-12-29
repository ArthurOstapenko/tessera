//! Integration test for `--kv-store` host-RAM and SSD KV caching.
use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::decoder::stepper;
use tessera_engine::kv::KvConfig;
use tessera_engine::shared::Swiglu;
use tessera_engine::testing::{
    batch_events, collect_ids, float_weights, gen_ids, host_settings, loopback_links, req,
};
use tessera_engine::{Batch, Engine, Event, Fair, Norm, Place, Recipe};
use tessera_models::decoder;
use tessera_serve::start::Options;
use tessera_testkit::Scratch;
fn open(links: Option<[Sockets; 2]>, recipe: &Recipe, cfg: Option<&KvConfig>) -> Engine {
    let settings = host_settings();
    let g = stepper::<Norm, Swiglu>(&decoder::Config::toy(2, 128));
    let stored = float_weights(&g, 3);
    let mut eng = match links {
        Some([sums, ctrl]) => {
            let place = Place::mesh(2, Vec::new(), false);
            let c: Box<dyn Transport> = Box::new(ctrl);
            Engine::open_ranked(g, 128, (recipe, &settings), place, sums, c).unwrap()
        }
        None => Engine::open(g, 128, recipe, &settings).unwrap(),
    };
    eng.load(&stored).unwrap();
    if let Some(cfg) = cfg {
        eng.set_kv_store(cfg).unwrap();
    }
    eng
}
#[test]
fn disk_kv_restores() {
    let mut opts = Options::default();
    let mut set = |flag, value: &str| opts.flag(flag, value.into()).is_some();
    assert!(set("--kv-store", "ram:,size=4G"));
    assert!(set("--kv-store", "ssd:/tmp/kv,size=8G,persist=on"));
    assert!(set("--kv-keep", "sessions") && set("--kv-system-after", "2"));
    assert!(!set("--kv-store", "ssd:/tmp/kv") && !set("--kv-keep", "bogus"));
    assert!(!set("--kv-cache-dir", "/tmp/kv"));
    let (d, d_tp) = (Scratch::new("dk"), Scratch::new("dktp"));
    let recipe = Recipe {
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    let p1: Vec<u32> = (0..70).map(|i| (i * 5 + 1) % 32).collect();
    let p2: Vec<u32> = p1.iter().copied().chain([4, 9, 13]).collect();
    let want = gen_ids(&mut open(None, &recipe, None), req(&p2, 4));
    let run_one = |eng: &mut Engine, tokens: Vec<u32>| -> Vec<Event> {
        let mut batch = Batch::new(eng, Box::new(Fair));
        batch.reuse();
        batch_events(&mut batch, &tokens, 4)
    };
    let ssd_cfg = |dir: &std::path::Path| {
        KvConfig::parse(&format!("ssd:{},size=1M,persist=on", dir.display())).unwrap()
    };
    let restored = |evs: &[Event]| {
        assert!(evs.first() == Some(&Event::Kept(64)) && collect_ids(evs) == want);
    };
    let mut eng = open(None, &recipe, Some(&ssd_cfg(&d)));
    let _ = run_one(&mut eng, p1.clone());
    assert_eq!(eng.kv_store_stats().unwrap().saves, 1);
    drop(eng);
    let mut eng = open(None, &recipe, Some(&ssd_cfg(&d)));
    restored(&run_one(&mut eng, p2.clone()));
    let st = eng.kv_store_stats().unwrap();
    assert_eq!((st.hits, st.saves), (1, 0));
    // Host-RAM tier restores after VRAM eviction without touching disk.
    let mut ram_recipe = recipe.clone();
    ram_recipe.share_kept(128);
    let mut ram_eng = open(None, &ram_recipe, Some(&KvConfig::default_ram(1 << 20)));
    let _ = run_one(&mut ram_eng, p1.clone());
    assert_eq!(ram_eng.kv_store_stats().unwrap().saves, 1);
    let filler: Vec<u32> = (0..70).map(|i| (i * 7 + 3) % 32).collect();
    let _ = run_one(&mut ram_eng, filler);
    restored(&run_one(&mut ram_eng, p2.clone()));
    assert_eq!(ram_eng.kv_store_stats().unwrap().hits, 1);
    let run_tp = |tokens: Vec<u32>| -> Vec<Event> {
        let [[sums, others], [control, told]] = loopback_links();
        let (r1, fd) = (recipe.clone(), d_tp.to_path_buf());
        let f = std::thread::spawn(move || {
            let mut e = open(Some([others, told]), &r1, Some(&ssd_cfg(&fd)));
            e.follow().unwrap();
        });
        let mut lead = open(Some([sums, control]), &recipe, Some(&ssd_cfg(&d_tp)));
        let evs = run_one(&mut lead, tokens);
        lead.dismiss().unwrap();
        f.join().unwrap();
        evs
    };
    let _ = run_tp(p1);
    restored(&run_tp(p2));
}
