use crate::machine::free_bytes;
use crate::size::{
    PlanResult, Specs, base_room, check_plan, finish_preflight, room, start_preflight,
};
use crate::source::Stop;
use crate::source_test::rank_pair;
use tessera_engine::{Memory::*, Settings, progress::Progress, sizer::Sizes};
use tessera_serve::ranks::{RankConfig, Ranks};

const G: u64 = 1_000_000_000;

#[test]
fn reads_free_memory() {
    let mut ms = Specs::default();
    (ms.backend, ms.integrated, ms.memory) = ("metal".into(), true, 24 << 30);
    (ms.free, ms.host) = (Some(20 << 30), [32 << 30, 12 << 30]);
    assert!(free_bytes(&ms) == Some(20 << 30) && room(&ms) == 20 << 30);
    ms.backend = "cuda".into();
    assert_eq!(free_bytes(&ms), Some(12 << 30));
}

/// Failures and mismatches reach both ranks.
#[test]
fn preflight_ranks_agree() {
    let ([mut rk0, mut rk1], _) = rank_pair();
    let cfg = RankConfig {
        slots: 8,
        max_model_len: 131_072,
        kv_cache_tokens: Some(4_194_304),
        kv_dtype: None,
    };
    let bad = RankConfig {
        kv_cache_tokens: Some(4_000_000),
        ..cfg.clone()
    };
    let one = |rank: &mut Ranks, c: &RankConfig, plan| -> Result<(), Stop> {
        let p = Progress::default();
        let met = start_preflight(rank, "flat", &Settings::default(), &p)?;
        finish_preflight(met, c, plan)
    };
    let mut both = |c1: &RankConfig, plan| {
        std::thread::scope(|sc| {
            let other = sc.spawn(|| one(&mut rk1, c1, plan));
            (one(&mut rk0, &cfg, Ok(())), other.join().unwrap())
        })
    };
    assert!(matches!(both(&cfg, Ok(())), (Ok(()), Ok(()))));
    let failed = Err(Stop::Failed("bad header".into()));
    let kv = "kv_cache_tokens";
    for (c1, plan, w0, w1) in [
        (&cfg, failed, "rank 1", "bad header"),
        (&bad, Ok(()), kv, kv),
    ] {
        let (e0, e1) = both(c1, plan);
        assert!(e0.unwrap_err().to_string().contains(w0), "{w0}");
        assert!(e1.unwrap_err().to_string().contains(w1), "{w1}");
    }
}

#[test]
fn checks_installed_memory() {
    let mem = 24u64 << 30;
    let sp = |free| Specs {
        backend: "cuda".into(),
        memory: mem,
        free: Some(free),
        max_buffer: Some(8 * G),
        ..Default::default()
    };
    let db = tessera_engine::device_budget(Device, mem, false).unwrap();
    for (free, memory, want) in [
        (mem, Device, db),
        (db - 1, Device, db - 1),
        (mem, Bytes(20 << 30), 20 << 30),
        (mem, Off, mem),
    ] {
        assert_eq!(base_room(&sp(free), memory), want, "{memory:?}");
    }
    // Weights, KV, scratch, largest weight and available memory in GB.
    let check = |[weights, kept, scratch, largest, avail]: [u64; 5], installed| {
        let sizes = Sizes {
            weights: weights * G,
            kept: kept * G,
            scratch: scratch * G,
            largest: largest * G,
            ..Default::default()
        };
        let plan = PlanResult {
            sizes,
            copy: 0,
            need: sizes.need(false),
            avail: avail * G,
            installed,
        };
        check_plan(&plan, &sp(mem)).map_err(|e| e.to_string())
    };
    let full = Some(24 * G);
    assert_eq!(check([10, 5, 1, 1, 20], full), Ok(None));
    let tight = check([20, 4, 4, 1, 12], full).unwrap().unwrap();
    assert!(tight.contains("needs about 28.00 GB and 12.00 GB is available"));
    let big = check([20, 5, 0, 1, 30], full).unwrap_err();
    assert!(big.contains("need 25.00 GB but this machine has 24.00 GB"));
    let wide = check([10, 5, 1, 9, 20], full).unwrap_err();
    assert!(wide.contains("max buffer"));
    // Unknown installed memory sets no limit.
    assert_eq!(check([20, 5, 0, 1, 30], None), Ok(None));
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
