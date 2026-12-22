use crate::machine::free_bytes;
use crate::size::{
    PlanResult, Specs, base_room, check_fit, check_room, finish_preflight, kv_page_rows,
    plan_clamped, room, start_preflight,
};
use crate::source::Stop;
use crate::source_test::rank_pair;
use tessera_engine::{Memory::*, Settings, progress::Progress, sizer::Sizes};
use tessera_serve::ranks::{RankConfig, Ranks};

const G: u64 = 1_000_000_000;

fn sizes(weights: u64, kept: u64) -> Sizes {
    Sizes {
        weights,
        kept,
        ..Default::default()
    }
}

#[test]
fn checks_room() {
    let f = 6 << 30;
    assert!(check_room(f, f).is_ok() && check_fit(f, f, 4 << 30, Some(5 << 30)).is_ok());
    let e1 = check_room(15_910_108_672, f).unwrap_err().to_string();
    let e2 = check_fit(f, f, f, Some(5 << 30)).unwrap_err().to_string();
    assert!(e1.contains("15.91 GB") && check_fit(f, f, f, None).is_ok());
    assert!(e2.contains("max buffer"));
    let mut ms = Specs::default();
    (ms.backend, ms.integrated, ms.memory) = ("metal".into(), true, 24 << 30);
    (ms.free, ms.host) = (Some(20 << 30), [32 << 30, 12 << 30]);
    assert!(free_bytes(&ms) == Some(20 << 30) && room(&ms) == 20 << 30);
    ms.backend = "cuda".into();
    assert_eq!(free_bytes(&ms), Some(12 << 30));
}

/// Sized and unsized ranks agree. Failures and mismatches reach both.
#[test]
fn preflight_ranks_agree() {
    let ([mut rk0, mut rk1], _) = rank_pair();
    let cfg = RankConfig {
        slots: 8,
        max_model_len: 131_072,
        kv_cache_tokens: Some(5_152_768),
        kv_dtype: None,
    };
    let bad = RankConfig {
        kv_cache_tokens: Some(4_000_000),
        ..cfg.clone()
    };
    let local = |c: &RankConfig, cap: u64| -> Result<Option<PlanResult>, Stop> {
        let (kv, len) = (c.kv_cache_tokens, c.max_model_len);
        let size = |kv: Option<usize>| Ok(sizes(84_790_000_000, kv.unwrap() as u64 * 5_628));
        let r = plan_clamped(kv, len, cap, 0, false, true, size)?;
        check_fit(r.need, r.avail, 0, None).map(|()| Some(r))
    };
    let one = |rank: &mut Ranks, c: &RankConfig, plan| -> Result<Option<usize>, Stop> {
        let p = Progress::default();
        let met = start_preflight(rank, "flat", &Settings::default(), &p)?;
        finish_preflight(met, c, plan, &p)
    };
    let mut both = |c1: &RankConfig, plan| {
        std::thread::scope(|sc| {
            let other = sc.spawn(|| one(&mut rk1, c1, plan));
            (one(&mut rk0, &cfg, Ok(None)), other.join().unwrap())
        })
    };
    let (r0, r1) = both(&cfg, local(&cfg, 113_490_000_000));
    assert!(r0.unwrap() == Some(5_099_456) && r1.unwrap() == Some(5_099_456));
    let failed = Err(Stop::Failed("bad header".into()));
    let kv = "kv_cache_tokens";
    for (c1, plan, w0, w1) in [
        (&cfg, local(&cfg, 80 * G), "rank 1", "recipe needs"),
        (&cfg, failed, "rank 1", "bad header"),
        (&bad, local(&bad, 120 * G), kv, kv),
    ] {
        let (e0, e1) = both(c1, plan);
        assert!(e0.unwrap_err().to_string().contains(w0), "{w0}");
        assert!(e1.unwrap_err().to_string().contains(w1), "{w1}");
    }
}

#[test]
fn clamps_kv_budget() {
    let mem = 24u64 << 30;
    let sp = |free| Specs {
        backend: "cuda".into(),
        memory: mem,
        free: Some(free),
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
    // Weights, other kept bytes, and bytes for each token.
    let plan = |kv, len, [weights, kept, each]: [u64; 3], cap, elastic| {
        let size = |kv: Option<usize>| Ok(sizes(weights, kept + kv.unwrap_or(0) as u64 * each));
        let r = plan_clamped(kv, len, cap, 0, false, elastic, size).unwrap();
        let fit = check_fit(r.need, r.avail, 0, None);
        match r.clamped {
            Some(to) => assert!(to.is_multiple_of(kv_page_rows()) && r.need <= r.avail),
            None if r.need <= r.avail => {}
            None => assert!(fit.unwrap_err().to_string().contains("recipe needs")),
        }
        r.clamped
    };
    let (flat, split) = ([84_790_000_000, 0, 5_628], [70 * G, 25 * G, 2_000]);
    let (wide, small) = ([100 * G, 0, 100_000], [0, 0, 1_000]);
    for (kv, len, model, cap, want) in [
        (5_152_768, 131_072, flat, 113_490_000_000, Some(5_099_456)),
        (10_000_000, 131_072, split, 114 * G, Some(9_333_184)),
        (262_144, 131_072, wide, 113_107_200_000, Some(131_072)),
        (262_144, 131_072, wide, 110 * G, None),
        (8_192, 4_097, small, 4_160_000, Some(4_160)),
        (8_192, 4_097, small, 4_150_000, None),
        (4_100, 4_097, small, 4_160_000, None),
    ] {
        assert_eq!(plan(Some(kv), len, model, cap, true), want, "{kv} {cap}");
    }
    let fixed = plan(Some(5_152_768), 131_072, flat, 113_490_000_000, false);
    assert_eq!(fixed, None);
    let room = base_room(&sp(mem), Device);
    assert_eq!(plan(None, 4096, [db + 1, 0, 0], room, true), None);
    let paged = |kv: Option<usize>| Ok(sizes(0, (kv.unwrap() as u64).div_ceil(128) * 128));
    let step = plan_clamped(Some(1024), 512, 1000, 0, false, true, paged).unwrap();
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
