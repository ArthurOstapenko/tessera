use crate::machine::{peers_count, sync_v2_machine_with, v2_ask, v2_machine};
use crate::size::Specs;
use crate::source_test::{open_dir, rank_pair, recipe_dir, ws};
use serde_json::json;
use tessera_engine::{Memory::*, Settings, progress::Progress};
use tessera_recipe::Recipe;
use tessera_serve::ranks::Ranks;

#[test]
fn flags_size_machine() {
    let peers = ["--peers a:1,b:2", "--ranks 4", "--ranks 0"].map(|f| peers_count(&ws(f)));
    assert_eq!(peers, [Some(2), Some(4), None]);
    let ask = |flags: &str| v2_ask(&Default::default(), &ws(flags));
    let a = ask("--max-model-len 8192").unwrap();
    assert!(a.allow_below_floor.is_none() && a.min_context == Some(8192));
    let a = ask("--kv-cache-tokens 16384 --slots 2 --kv-dtype fp8").unwrap();
    assert!(a.min_context == Some(8192) && a.slots == Some(2));
    assert_eq!(a.kv_dtype.as_deref(), Some("fp8"));
    for bad in ["--max-model-len 0", "--kv-cache-tokens 0", "--slots 0"] {
        assert!(ask(bad).is_err(), "{bad}");
    }
    let mut sp = Specs::default();
    (sp.backend, sp.memory) = ("cuda".into(), 24 << 30);
    (sp.free, sp.host) = (Some(20 << 30), [128 << 30, 100 << 30]);
    for (memory, room) in [
        (Bytes(14 << 30), 14),
        (Bytes(19_500 << 20), 19),
        (Bytes(32 << 30), 19),
        (Device, 19),
        (Off, 19),
    ] {
        let m = v2_machine(&sp, None, None, None, memory).unwrap();
        let got = [m.device_memory_bytes, m.room_bytes].map(|b| b >> 30);
        assert_eq!((got, m.reserve_bytes), ([24, room], Some(0)), "{memory:?}");
    }
}

#[test]
fn syncs_v2_memory() {
    let doc = json!({"schema": "2.0.0", "kind": "model", "model": {"id": "ds-sync-test", "native_max_model_len": 262144, "min_context": 131072, "target_context": 262144, "max_slots": 16}, "kv": {"ladder": ["nvfp4"], "bytes_per_token": {"nvfp4": 4096}}, "variants": [{"name": "k4", "default": true, "min_kv": "nvfp4", "weights": {"hf": "a/b@0123456789abcdef0123456789abcdef01234567"}, "size": {"device_bytes": 160u64 << 30}}]});
    let ov = json!({"schema": "2.0.0", "kind": "overlays", "model": "ds-sync-test", "overlays": {"cuda": {"scoped": [{"for": {"nodes": 2}, "size": {"device_bytes": 80u64 << 30}}]}}});
    let files = [("model.json", doc), ("overlays.json", ov)];
    let src = open_dir(&recipe_dir("v2-multinode-sync", &files));
    let bundle = &src.v2.as_ref().unwrap().bundle;
    let [s0, s1] = [112u64, 94].map(|g| Specs {
        name: "GB10".into(),
        backend: "cuda".into(),
        arch: "sm_121".into(),
        integrated: true,
        memory: 128 << 30,
        free: Some(g << 30),
        host: [128 << 30, g << 30],
        ..Default::default()
    });
    let flag = |r: &Recipe, k: &str| {
        let mut flags = r.flags().into_iter();
        flags.find(|(f, _)| f == k).and_then(|(_, v)| v)
    };
    // Without sync, rank 0 and rank 1 diverge on slots.
    let [r0, r1] = [&s0, &s1].map(|s| {
        let m = v2_machine(s, Some(2), None, Some(bundle), Device).unwrap();
        src.resolve_v2_on(&[], m).unwrap().unwrap()
    });
    assert_eq!(flag(&r0, "--slots").as_deref(), Some("16"));
    assert_eq!(flag(&r1, "--slots").as_deref(), Some("8"));
    let kv = "--kv-cache-tokens";
    assert_ne!(flag(&r0, kv), flag(&r1, kv));
    // With cluster sync, both ranks converge to identical settings.
    let ([mut rk0, mut rk1], peers) = rank_pair();
    let flags = ws(&format!("--peers {peers}"));
    let at = |rank: &mut Ranks, specs: &Specs, set: &Settings| {
        let p = Progress::default();
        sync_v2_machine_with(rank, "ds-sync-test", &flags, bundle, specs, set, &p).unwrap()
    };
    let mut sync = |memory| {
        let set0 = Settings {
            memory,
            ..Default::default()
        };
        std::thread::scope(|sc| {
            let other = sc.spawn(|| at(&mut rk1, &s1, &Settings::default()));
            (at(&mut rk0, &s0, &set0), other.join().unwrap())
        })
    };
    let (a0, a1) = sync(Bytes(108 << 30));
    assert!(a0 == a1 && a0.room_bytes == 92 << 30 && a0.reserve_bytes == Some(0));
    assert_eq!(a0.host_room_bytes, 94 << 30);
    // Rank 0 cap becomes cluster minimum without double reserve.
    let (c0, c1) = sync(Bytes(89 << 30));
    assert!(c0 == c1 && c0.room_bytes == 89 << 30 && c0.reserve_bytes == Some(0));
    let [y0, y1] = [c0, c1].map(|m| src.resolve_v2_on(&flags, m).unwrap().unwrap());
    assert_eq!(flag(&y0, "--slots").as_deref(), Some("8"));
    for k in ["--slots", kv, "--max-model-len", "--kv-dtype"] {
        assert_eq!(flag(&y0, k), flag(&y1, k), "{k}");
    }
}
