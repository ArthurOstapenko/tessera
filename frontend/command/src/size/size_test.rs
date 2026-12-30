use crate::machine::free_bytes;
use crate::size::{
    ClampBudget, PlanResult, Specs, base_room, check_plan_mode, finish_preflight, kv_page_rows,
    plan_clamped, room, start_preflight,
};
use crate::source::Stop;
use crate::source_test::rank_pair;
use tessera_engine::{Memory::*, Settings, progress::Progress, sizer::Sizes};
use tessera_serve::ranks::{RankConfig, Ranks};

const G: u64 = 1_000_000_000;

fn mk_plan(sizes: Sizes, avail: u64, installed: Option<u64>, clamped: Option<usize>) -> PlanResult {
    PlanResult {
        sizes,
        copy: 0,
        need: sizes.need(false),
        avail,
        installed,
        clamped,
    }
}

#[test]
fn reads_free_boot() {
    let mut ms = Specs::default();
    (ms.backend, ms.integrated, ms.memory) = ("metal".into(), true, 24 << 30);
    (ms.free, ms.host) = (Some(20 << 30), [32 << 30, 12 << 30]);
    assert!(free_bytes(&ms) == Some(20 << 30) && room(&ms) == 20 << 30);
    ms.backend = "cuda".into();
    assert_eq!(free_bytes(&ms), Some(12 << 30));
    let mut dry = Sizes::default();
    (dry.weights, dry.kept, dry.scratch, dry.ple) = (9, 3, 1, 2);
    for (int, dev, host, want) in [
        (false, Some(15), 40, Some((2, 12))),
        (false, Some(2), 40, None),
        (false, None, 40, None),
        (true, Some(15), 40, Some((2, 12))),
        (true, None, 18, Some((3, 13))),
        (true, None, 4, None),
    ] {
        assert_eq!(crate::size::calibrate(dry, int, dev, host), want);
    }
}

/// Failures, mismatches, and opt-in KV clamps sync across ranks.
#[test]
fn preflight_ranks_agree() {
    let ([mut rk0, mut rk1], _) = rank_pair();
    let cfg = RankConfig {
        slots: 8,
        max_model_len: 131_072,
        kv_cache_tokens: Some(4_194_304),
        kv_dtype: None,
        steering: false,
        clamp_kv: false,
    };
    let mut opt = cfg.clone();
    opt.clamp_kv = true;
    let mut bad = cfg.clone();
    bad.kv_cache_tokens = Some(4_000_000);
    let plan = |c| Ok(Some(mk_plan(Sizes::default(), 100 * G, None, c)));
    let one = |rank: &mut Ranks, c: &RankConfig, res| -> Result<Option<usize>, Stop> {
        let p = Progress::default();
        let met = start_preflight(rank, "flat", &Settings::default(), &p)?;
        finish_preflight(met, c, res, &p)
    };
    let mut both = |c0: &RankConfig, c1: &RankConfig, r1| {
        std::thread::scope(|sc| {
            let other = sc.spawn(|| one(&mut rk1, c1, r1));
            (one(&mut rk0, c0, plan(None)), other.join().unwrap())
        })
    };
    assert!(matches!(both(&cfg, &cfg, plan(None)), (Ok(None), Ok(None))));
    assert!(matches!(
        both(&opt, &opt, plan(Some(2_097_152))),
        (Ok(Some(2_097_152)), Ok(Some(2_097_152)))
    ));
    let failed = Err(Stop::Failed("bad header".into()));
    let kv = "kv_cache_tokens";
    for (c1, r1, w0, w1) in [
        (&cfg, failed, "rank 1", "bad header"),
        (&bad, plan(None), kv, kv),
        (&opt, plan(None), "clamp_kv", "clamp_kv"),
    ] {
        let (e0, e1) = both(&cfg, c1, r1);
        assert!(e0.unwrap_err().to_string().contains(w0), "{w0}");
        assert!(e1.unwrap_err().to_string().contains(w1), "{w1}");
    }
}

#[test]
fn checks_clamp_kv() {
    let mem = 24u64 << 30;
    let sp = |free| {
        let mut s = Specs::default();
        (s.backend, s.memory, s.free, s.max_buffer) = ("cuda".into(), mem, Some(free), Some(8 * G));
        s
    };
    let db = tessera_engine::device_budget(Device, mem, false).unwrap();
    for (f, m, w) in [
        (mem, Device, db),
        (db - 1, Device, db - 1),
        (mem, Bytes(20 << 30), 20 << 30),
        (mem, Off, mem),
    ] {
        assert_eq!(base_room(&sp(f), m), w, "{m:?}");
    }
    let check = |[w, k, s, l, a]: [u64; 5], installed, strict| {
        let mut sz = Sizes::default();
        (sz.weights, sz.kept, sz.scratch, sz.largest) = (w * G, k * G, s * G, l * G);
        check_plan_mode(&mk_plan(sz, a * G, installed, None), &sp(mem), strict)
            .map_err(|e| e.to_string())
    };
    let full = Some(24 * G);
    assert_eq!(check([10, 5, 1, 1, 20], full, false), Ok(None));
    assert_eq!(check([20, 5, 0, 1, 30], None, false), Ok(None));
    let warn = check([20, 4, 4, 1, 12], full, false).unwrap().unwrap();
    assert!(warn.contains("needs about 28.00 GB and 12.00 GB is available"));
    for (args, strict, want) in [
        ([20, 4, 4, 1, 12], true, "12.00 GB is available"),
        ([20, 5, 0, 1, 30], false, "24.00 GB"),
        ([10, 5, 1, 9, 20], false, "max buffer"),
    ] {
        assert!(
            check(args, full, strict).unwrap_err().contains(want),
            "{want}"
        );
    }
    let mut kb = Sizes::default();
    (kb.weights, kb.kept, kb.largest, kb.max_buffer) = (4 * G, 10 * G, 2 * G, 10 * G);
    let e = check_plan_mode(&mk_plan(kb, 20 * G, full, None), &sp(mem), false).unwrap_err();
    assert!(e.to_string().contains("max buffer"), "{e}");
    let (page, u_mem) = (kv_page_rows(), 128u64 << 30);
    let u_db = tessera_engine::device_budget(Device, u_mem, true).unwrap();
    assert_eq!(u_mem - u_db, 2u64 << 30);
    let run = |req: Option<usize>, base: u64, fixed: u64, elastic: bool| {
        let budget = ClampBudget {
            requested: req,
            slots: 8,
            max_model_len: 131_072,
            base,
            attic: 0,
            installed: u_mem,
            integrated: true,
            elastic,
        };
        plan_clamped(&budget, |kv| {
            let mut sz = Sizes::default();
            let k = fixed + (kv.unwrap_or(8 * 131_072) as u64) * 32_768;
            (sz.weights, sz.kept, sz.scratch) = (80 << 30, k, 2 << 30);
            Ok(sz)
        })
        .unwrap()
    };
    assert_eq!(run(Some(2_097_152), u_db, 0, false).clamped, None);
    let fit = run(Some(2_097_152), u_db, 0, true);
    let to = fit.clamped.unwrap();
    assert!((131_072..2_097_152).contains(&to) && to % page == 0 && fit.need <= u_db);
    let imp = run(None, 96 << 30, 0, true).clamped;
    assert!(imp.is_some_and(|t| (131_072..8 * 131_072).contains(&t)));
    assert_eq!(
        run(Some(2_097_152), 100 << 30, 8 << 30, true).clamped,
        Some(327_680)
    );
    assert_eq!(run(Some(2_097_152), 84 << 30, 0, true).clamped, None);
    assert_eq!(check_plan_mode(&fit, &sp(mem), false).unwrap(), None);
}
