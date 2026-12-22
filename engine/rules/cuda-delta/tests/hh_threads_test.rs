//! Householder thread schedules, including the split-Q path.
mod hardware;
mod hh;

use hh::{cuda_plat, delta_io, hh_graph};
use tessera_attention as _;
use tessera_cuda_delta as _;
use tessera_graph::{DType::Bf16 as Bf, DimName::Rows};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_lower::{
    Backend, Compute, Device, Pins, Settings, Shape, Step, form::BF16_FORM, lower,
};
use tessera_rule_cases::testing::cuda::{step_entry, step_text};
use tessera_rule_cases::testing::{bits, gpu_runs, retyped, to_f32, tuned};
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
    let narrow = tuned(&d.on(cuda_plat("sm_121", 99)), &[NARROW]);
    check(
        &plan(4, &narrow).steps[0],
        "cuda_delta_hh_dec128_n16_t32",
        (192, 1),
        32,
        "CDH_N16_THREADS",
    );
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
            let base = tuned(&dev, &[narrow]);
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
