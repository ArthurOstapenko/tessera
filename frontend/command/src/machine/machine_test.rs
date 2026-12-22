use crate::machine::{peers_count, sync_v2_machine_with, v2_ask, v2_machine};
use crate::size::Specs;
use crate::source_test::{open_dir, rank_pair, recipe_dir, ws};
use serde_json::json;
use tessera_engine::{Settings, progress::Progress};
use tessera_recipe::Recipe;
use tessera_serve::ranks::Ranks;

#[test]
fn flags_size_machine() {
    let peers = ["--peers a:1,b:2", "--ranks 4", "--ranks 0"].map(|f| peers_count(&ws(f)));
    assert_eq!(peers, [Some(2), Some(4), None]);
    let ask = |flags: &str| v2_ask(&Default::default(), &ws(flags));
    let a = ask("--slots 2 --kv-dtype fp8").unwrap();
    assert!(a.slots == Some(2) && a.kv_dtype.as_deref() == Some("fp8"));
    // A hand-set pool may use any slot count.
    let a = ask("--slots 32 --kv-cache-tokens 16384").unwrap();
    assert_eq!(a.slots, None);
    assert!(ask("--slots 0").is_err());
}

#[test]
fn syncs_v2_memory() {
    let doc = json!({"schema": "2.0.1", "kind": "model", "model": {"id": "ds-sync-test", "native_max_model_len": 262144}, "variants": [{"name": "k4", "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}}]});
    let kv = |gb: u64, slots: u64| json!({"for": {"nodes": 2, "memory_gb": gb}, "serve": {"slots": slots, "kv_cache_tokens": slots << 18, "max_model_len": 262144, "kv_dtype": "nvfp4"}});
    let ov = json!({"schema": "2.0.1", "kind": "overlays", "model_id": "ds-sync-test", "overlays": {"cuda": {"scoped": [kv(128, 16), kv(96, 8)]}}});
    let files = [("model.json", doc), ("overlays.json", ov)];
    let src = open_dir(&recipe_dir("v2-multinode-sync", &files));
    let bundle = &src.v2.as_ref().unwrap().bundle;
    let [s0, s1] = [128u64, 96].map(|g| Specs {
        name: "GB10".into(),
        backend: "cuda".into(),
        arch: "sm_121".into(),
        integrated: true,
        memory: g << 30,
        free: Some(50 << 30),
        host: [g << 30, 50 << 30],
        ..Default::default()
    });
    let flag = |r: &Recipe, k: &str| {
        let mut flags = r.flags().into_iter();
        flags.find(|(f, _)| f == k).and_then(|(_, v)| v)
    };
    // Without sync, rank 0 and rank 1 diverge on slots.
    let [r0, r1] = [&s0, &s1].map(|s| {
        let m = v2_machine(s, Some(2), None, Some(bundle)).unwrap();
        src.resolve_v2_on(&[], m).unwrap().unwrap()
    });
    assert_eq!(flag(&r0, "--slots").as_deref(), Some("16"));
    assert_eq!(flag(&r1, "--slots").as_deref(), Some("8"));
    let kv = "--kv-cache-tokens";
    assert_ne!(flag(&r0, kv), flag(&r1, kv));
    // With cluster sync, both ranks converge to identical settings.
    let ([mut rk0, mut rk1], peers) = rank_pair();
    let flags = ws(&format!("--peers {peers}"));
    let at = |rank: &mut Ranks, specs: &Specs| {
        let (set, p) = (Settings::default(), Progress::default());
        sync_v2_machine_with(rank, "ds-sync-test", &flags, bundle, specs, &set, &p).unwrap()
    };
    let (m0, m1) = std::thread::scope(|sc| {
        let other = sc.spawn(|| at(&mut rk1, &s1));
        (at(&mut rk0, &s0), other.join().unwrap())
    });
    assert!(m0 == m1 && m0.host_memory_bytes == 96 << 30);
    let agreed = src.resolve_v2_on(&flags, m0).unwrap().unwrap();
    assert_eq!(flag(&agreed, "--slots").as_deref(), Some("8"));
    assert_eq!(flag(&agreed, kv).as_deref(), Some("2097152"));
}
