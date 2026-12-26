//! Householder thread schedules, including the split-Q path.
mod hardware;
mod hh;

use hh::{cuda_plat, delta_io, hh_graph};
use tessera_attention as _;
use tessera_cuda_delta as _;
use tessera_graph::{DType::Bf16 as Bf, DimName::Rows};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_kernels as _;
use tessera_lower::{
    Backend, COMMIT, Compute, Device, PEEK, Pins, Settings, Shape, Step, form::BF16_FORM, lower,
    module::bare_bounds,
};
use tessera_rule_cases::testing::cuda::{step_entry, step_text};
use tessera_rule_cases::testing::{bits, diff_cos, gpu_runs, retyped, to_f32, tuned};
use tessera_run::{Run, open};

const SPLIT: &str = "cuda_delta_hh_wy:wy_threads=384";
const SMALL: &str = "cuda_delta_hh_dec:cdh_threads=32";
const NARROW: &str = "cuda_delta_hh_dec:cdh_n16_threads=32";

fn check(s: &Step, entry: &str, grid: (usize, usize), threads: usize, name: &str) {
    assert_eq!(step_entry(s), entry);
    assert_eq!(s.kernel.needs().group_threads, threads);
    assert_eq!(s.kernel.launches(s)[0].shape, Shape::grid(grid, threads));
    assert!(step_text(s).contains(&format!("#define {name} {threads}\n")));
}

#[test]
fn cuda_hh_thread_knobs() {
    let d = Device::guess(&Settings::default())
        .on(cuda_plat("sm_120", 99))
        .with_compute(Compute::Bf16);
    let g = hh_graph(1, [24, 24, 128, 64], 3);
    let plan = |r, dev: &Device| lower(&g, 0, &[(Rows, r)], dev).unwrap();
    for (spec, min, max) in [(SPLIT, 256, 384), (SMALL, 32, 128), (NARROW, 32, 64)] {
        let (name, _) = spec.split_once('=').unwrap();
        for v in [min - 1, max + 1] {
            assert!(d.knobs.clone().parse(&format!("{name}={v}")).is_err());
        }
    }
    let v16 = tuned(&d, &["cuda_delta_hh_wy:rec_v_tile=2"]);
    let split = tuned(&v16, &[SPLIT]);
    let p = plan(2048, &split);
    let base = plan(2048, &v16);
    check(
        &p.steps[1],
        "cuda_delta_hh_wy_prep_t384",
        (116, 24),
        384,
        "WY_THREADS",
    );
    check(
        &p.steps[2],
        "cuda_delta_hh_wy_v16_t384_v2",
        (4, 24),
        384,
        "WY_THREADS",
    );
    for i in [1, 2] {
        let s = &p.steps[i];
        assert_eq!(s.kernel.load(0).unwrap().group, 384);
        assert_ne!(s.kernel.load_key(), base.steps[i].kernel.load_key());
        assert!(step_text(s).contains("#define CDH_WY_GROUPS 1\n"));
    }
    let v8 = plan(2048, &tuned(&d, &[SPLIT, "cuda_delta_hh_wy:rec_v_tile=1"]));
    assert_eq!(
        v8.steps[2].kernel.load_key(),
        plan(2048, &d).steps[2].kernel.load_key()
    );
    for (plan, held) in [(&v8, 99.0), (&base, 104.0), (&p, 122.0)] {
        assert_eq!(plan.steps[2].kernel.load(0).unwrap().trip.held, held);
    }
    check(
        &v8.steps[2],
        "cuda_delta_hh_wy_v8_v2",
        (8, 24),
        256,
        "WY_THREADS",
    );
    for dev in [
        split.clone().with_compute(Compute::Exact),
        split.on(cuda_plat("sm_75", 64)),
    ] {
        let p = plan(2048, &dev);
        assert_eq!(p.steps.len(), 1);
        check(
            &p.steps[0],
            "cuda_delta_hh_128",
            (48, 1),
            128,
            "CDH_THREADS",
        );
    }
    let wide = tuned(&d, &["cuda_delta_hh_dec:dec_narrow=0"]);
    let small = tuned(&wide, &[SMALL]);
    for (r, mode, blocks) in [(1, "one128", 96), (8, "dec128", 96), (128, "128", 192)] {
        let p = plan(r, &small);
        check(
            &p.steps[0],
            &format!("cuda_delta_hh_{mode}_t32"),
            (blocks, 1),
            32,
            "CDH_THREADS",
        );
        assert_ne!(
            p.steps[0].kernel.load_key(),
            plan(r, &wide).steps[0].kernel.load_key()
        );
    }
    let src = step_text(&plan(4, &d).steps[0]);
    for def in [
        "CDH_DEC_GROUPS 2",
        "CDH_C128_GROUPS 3",
        "CDH_C64_GROUPS 4",
        "CDH_N16_GROUPS 6",
    ] {
        assert!(src.contains(&format!("#define {def}\n")), "{def}");
    }
    let mid = tuned(&wide, &["cuda_delta_hh_dec:cdh_threads=49"]);
    check(
        &plan(4, &mid).steps[0],
        "cuda_delta_hh_dec128_t64",
        (48, 1),
        64,
        "CDH_THREADS",
    );
    let narrow = tuned(
        &d.on(cuda_plat("sm_121", 99)),
        &[NARROW, "cuda_delta_hh_co:enabled=0"],
    );
    check(
        &plan(4, &narrow).steps[0],
        "cuda_delta_hh_dec128_n16_t32",
        (192, 1),
        32,
        "CDH_N16_THREADS",
    );
}

fn co_dev(d: &Device, xs: &[&str]) -> Device {
    let ks: Vec<_> = xs.iter().map(|s| format!("cuda_delta_hh_co:{s}")).collect();
    let refs: Vec<&str> = ks.iter().map(String::as_str).collect();
    tuned(d, &refs)
}

#[test]
fn cuda_hh_co_lowering() {
    let cu = include_str!("../src/delta_hh_co.cu");
    assert!(tessera_lower::knob_faults().is_empty() && bare_bounds(cu, Backend::Cuda) == 0);
    let sm121 = Device::guess(&Settings::default())
        .on(cuda_plat("sm_121", 48))
        .with_compute(Compute::Bf16);
    for bad in ["warps=1", "warps=5", "evict=3", "groups=0", "groups=13"] {
        assert!(
            sm121
                .knobs
                .clone()
                .parse(&format!("cuda_delta_hh_co:{bad}"))
                .is_err()
        );
    }
    let g = hh_graph(16, [20, 20, 128, 64], 3);
    let plan = |r, d: &Device| lower(&g, 0, &[(Rows, r)], d).unwrap();
    // Default sm_121: active-slot grid, 4 warps, fast_exp/evict/lds4/hh3.
    for (r, want_grid) in [(1u64, 40usize), (4, 160), (8, 320), (64, 640)] {
        let p = plan(r, &sm121);
        let s = &p.steps[0];
        assert_eq!(step_entry(s), "cuda_delta_hh_co128");
        assert_eq!(
            s.kernel.launches(s)[0].shape,
            Shape::grid((want_grid, 1), 128)
        );
        assert_eq!(s.kernel.needs().group_bytes, 3584);
        let txt = step_text(s);
        for def in [
            "CDH_CO_FAST_EXP 1",
            "CDH_CO_EVICT 2",
            "CDH_CO_LDS4 1",
            "CDH_CO_HH 3",
        ] {
            assert!(txt.contains(&format!("#define {def}\n")), "{def}");
        }
    }
    // Prefill >= 256 still uses WY pipeline.
    assert_eq!(
        step_entry(&plan(256, &sm121).steps[0]),
        "cuda_delta_hh_wy_scan_v2"
    );
    // Peeks -> Commits twin specializes entry and shrinks SMEM.
    let pk = lower(&g, 0, &[(Rows, 8), (PEEK, 1)], &sm121).unwrap();
    let s = &pk.steps[0];
    let cm = s.kernel.commit().expect("commit twin");
    assert_eq!(cm.needs().group_bytes, 2560);
    assert_ne!(cm.load_key(), s.kernel.load_key());
    assert!(matches!(
        cm.source(),
        tessera_lower::Source::Fixed {
            entry: "cuda_delta_hh_co128_commit",
            ..
        }
    ));
    // Warps=2, BF16, dynamic hh=5, width=48 fallback, sm_120 default off.
    let w2 = co_dev(&sm121, &["warps=2", "groups=8", "evict=1", "lds4=0"]);
    let sw2 = &plan(8, &w2).steps[0];
    assert_eq!(step_entry(sw2), "cuda_delta_hh_co128_w2");
    assert_eq!(sw2.kernel.needs().group_bytes, 2816);
    assert_eq!(sw2.kernel.launches(sw2)[0].shape, Shape::grid((320, 1), 64));
    let f = BF16_FORM;
    let dbf = sm121.clone().pinned(Pins::all(f).activations(f).outputs(f));
    let gbf = retyped(g.clone(), Bf, Bf);
    let sbf = &lower(&gbf, 0, &[(Rows, 8), (PEEK, 1)], &dbf).unwrap().steps[0];
    assert_eq!(step_entry(sbf), "cuda_delta_hh_co128_bf16");
    assert!(step_text(sbf).contains("#define CDH_CO_IO_MASK 63\n"));
    let cbf = sbf.kernel.commit().expect("bf16 commit");
    assert!(matches!(
        cbf.source(),
        tessera_lower::Source::Fixed {
            entry: "cuda_delta_hh_co128_commit_bf16",
            ..
        }
    ));
    let g5 = hh_graph(4, [4, 2, 128, 32], 5);
    let s5 = &lower(&g5, 0, &[(Rows, 4)], &sm121).unwrap().steps[0];
    assert_eq!(s5.kernel.needs().group_bytes, 4096);
    assert!(!step_text(s5).contains("#define CDH_CO_HH 5\n"));
    let g48 = hh_graph(2, [4, 2, 128, 48], 3);
    assert_eq!(
        step_entry(&lower(&g48, 0, &[(Rows, 4)], &sm121).unwrap().steps[0]),
        "cuda_delta_hh_dec128_n16"
    );
    let sm120 = sm121.clone().on(cuda_plat("sm_120", 99));
    assert_eq!(
        step_entry(&plan(4, &sm120).steps[0]),
        "cuda_delta_hh_dec128_n16"
    );
}

#[test]
fn cuda_hh_co_parity() {
    let Some(settings) = gpu_runs(Backend::Cuda).filter(hardware::visible) else {
        return;
    };
    let base = Device::guess(&settings);
    let f = BF16_FORM;
    let bp = Pins::all(f).activations(f).outputs(f);
    let (s16, p16): ([u32; 16], [u32; 16]) = (
        [0, 0, 1, 9, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 0, 1],
        [0, 0, 0, 1, 1, 1, 0, 1, 2, 2, 3, 3, 2, 2, 0, 4],
    );
    for warps in [4usize, 2] {
        let kn = if warps == 2 {
            [
                "enabled=1",
                "warps=2",
                "groups=8",
                "evict=2",
                "fast_exp=1",
                "lds4=1",
            ]
        } else {
            [
                "enabled=1",
                "warps=4",
                "groups=4",
                "evict=2",
                "fast_exp=1",
                "lds4=1",
            ]
        };
        for (hh, width, seqs) in [(3u32, 64usize, 16u64), (2, 32, 4), (5, 32, 48)] {
            for bf in [false, true] {
                let gr = hh_graph(seqs, [4, 2, 128, width as u64], hh);
                let (g, d0) = if bf {
                    (retyped(gr.clone(), Bf, Bf), base.clone().pinned(bp.clone()))
                } else {
                    (gr.clone(), base.clone())
                };
                let dev = co_dev(&d0, &kn);
                let dm = [4, 2, 128, width, hh as usize];
                let (tol, mc) = if bf { (2e-2, 0.99) } else { (2e-3, 0.999) };
                let mut st = Store::default();
                let mut run = open(lower(&g, 0, &[(Rows, 40)], &dev).unwrap(), &settings).unwrap();
                let mut chk = |sp: [&[u32]; 2], rows: u64, seed: u64| {
                    let p = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
                    run.replan(&p).unwrap();
                    let (di, ri) = delta_io(dm, sp, bf, seed);
                    let got = run.run(&di.each_ref().map(Tensor::view)).unwrap().remove(0);
                    let want = run_kept(&gr, &[], &mut st, 0, &ri).unwrap().remove(0);
                    let (d, c) = diff_cos(&to_f32(&got), want.floats().unwrap());
                    assert!(
                        d < tol && c >= mc,
                        "w={warps} hh={hh} dv={width} bf={bf} r={rows}: {d:.3e} {c:.6}"
                    );
                };
                chk([&[0], &[0]], 1, 800);
                chk([&[0], &[5]], 1, 801);
                chk([&s16.map(|s| s.min(seqs as u32 - 1)), &p16], 16, 802);
                let (s40, p40): (Vec<u32>, Vec<u32>) = (0..40u32)
                    .map(|i| (i % 3, if i == 32 { 10 } else { i / 3 }))
                    .unzip();
                chk([&s40, &p40], 40, 803);
            }
        }
    }
    // Peek + Commit round-trip parity on Mistral 5 Flash TP=2 geometry.
    let gr = hh_graph(16, [20, 20, 128, 64], 3);
    let g = retyped(gr.clone(), Bf, Bf);
    let dev = co_dev(
        &base.clone().pinned(bp),
        &["enabled=1", "warps=4", "evict=2", "fast_exp=1", "lds4=1"],
    );
    let pp = lower(&g, 0, &[(Rows, 8), (PEEK, 1)], &dev).unwrap();
    let cm = pp.commit();
    let mut run = open(pp, &settings).unwrap();
    let mut st = Store::default();
    let dm = [20, 20, 128, 64, 3];
    let (sl, po) = ([0u32, 0, 1, 1, 2, 2, 3, 3], [0u32, 1, 0, 1, 0, 1, 0, 1]);
    let (di, ri) = delta_io(dm, [&sl, &po], true, 900);
    run.feed(&di.each_ref().map(Tensor::view)).unwrap();
    let fwd = run.plan().forward();
    run.submit(fwd).unwrap();
    let pk_out = run.read(run.plan().outputs[0].slot).unwrap();
    let want_pk = run_kept(&gr, &[], &mut st.clone(), 0, &ri)
        .unwrap()
        .remove(0);
    let (d, c) = diff_cos(&to_f32(&pk_out), want_pk.floats().unwrap());
    assert!(d < 2e-2 && c >= 0.99, "peek: {d:.3e} {c:.6}");
    run.bind(COMMIT, 6);
    run.submit(cm).unwrap();
    let sub = ri.each_ref().map(|t| {
        let mut sh = t.shape.to_vec();
        let bytes = t.bytes();
        let stride = bytes.len() / sh[0];
        sh[0] = 6;
        Tensor::from_bytes(sh, t.dtype(), &bytes[..6 * stride])
    });
    let _ = run_kept(&gr, &[], &mut st, 0, &sub).unwrap();
    run.replan(&lower(&g, 0, &[(Rows, 4)], &dev).unwrap())
        .unwrap();
    let (sl2, po2) = ([0u32, 1, 2, 3], [2u32, 2, 2, 0]);
    let (di2, ri2) = delta_io(dm, [&sl2, &po2], true, 901);
    let out2 = run
        .run(&di2.each_ref().map(Tensor::view))
        .unwrap()
        .remove(0);
    let want2 = run_kept(&gr, &[], &mut st, 0, &ri2).unwrap().remove(0);
    let (d2, c2) = diff_cos(&to_f32(&out2), want2.floats().unwrap());
    assert!(d2 < 2e-2 && c2 >= 0.99, "after commit: {d2:.3e} {c2:.6}");
}

#[test]
fn cuda_hh_thread_parity() {
    let Some(settings) = gpu_runs(Backend::Cuda).filter(hardware::visible) else {
        return;
    };
    let d = Device::guess(&settings).with_compute(Compute::Bf16);
    if d.platform.bf16_tile().is_none() {
        return;
    }
    for bf in [false, true] {
        let mut g = hh_graph(2, [4, 2, 128, 48], 3);
        let mut dev = d.clone();
        if bf {
            g = retyped(g, Bf, Bf);
            let f = BF16_FORM;
            dev = dev.pinned(Pins::all(f).activations(f).outputs(f));
        }
        let plan = |r, d: &Device| lower(&g, 0, &[(Rows, r)], d).unwrap();
        for narrow in [
            "cuda_delta_hh_dec:dec_narrow=0",
            "cuda_delta_hh_dec:dec_narrow=1",
        ] {
            let base = tuned(&dev, &[narrow, "cuda_delta_hh_co:enabled=0"]);
            let test = tuned(&base, &[SPLIT, SMALL, NARROW]);
            let mut a = open(plan(257, &base), &settings).unwrap();
            let mut b = open(plan(257, &test), &settings).unwrap();
            for (seed, n) in [257, 8, 1, 33, 256, 4].into_iter().enumerate() {
                let slots: Vec<u32> = (0..n).map(|i| i % 2).collect();
                let pos: Vec<u32> = (0..n)
                    .map(|i| {
                        if n == 256 || (seed == 0 && i < 2) {
                            0
                        } else if i == 48 {
                            24
                        } else if i == 66 {
                            0
                        } else {
                            i / 2 + 1
                        }
                    })
                    .collect();
                let (io, _) = delta_io([4, 2, 128, 48, 3], [&slots, &pos], bf, 300 + seed as u64);
                let views = io.each_ref().map(Tensor::view);
                let run = |r: &mut dyn Run, d| {
                    r.replan(&plan(u64::from(n), d)).unwrap();
                    to_f32(&r.run(&views).unwrap().remove(0))
                };
                let x = run(a.as_mut(), &base);
                let y = run(b.as_mut(), &test);
                assert!(
                    x.iter().all(|v| v.is_finite()) && bits(&x) == bits(&y),
                    "{narrow} bf={bf} rows={n}"
                );
            }
        }
    }
}
