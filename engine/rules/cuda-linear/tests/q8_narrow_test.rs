//! Lowering and CUDA parity for narrow Q8_0 epilogue and down+inject.

mod common;

use common::{HcDiCase, pin_projs, proj_graph, proj_graph_batch, rand_tensor, run_hc_di_cuda};
use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_graph::{DType, DimName::Rows};
use tessera_interp::run;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Compute, Device, Pins, Platform, Settings, lower};
use tessera_rule_cases::testing::{
    cuda::{assert_close, cuda_settings, step_text},
    names,
    picked::act_in,
};
use tessera_testkit::{Noise, graphs::named_down_inject};

fn sm120_plat() -> Platform {
    let mut p = Platform::preset("cuda", "sm_120").unwrap();
    p.units = 188;
    p
}

fn sm121_plat() -> Platform {
    Platform::preset("cuda", "sm_121").unwrap()
}

#[test]
fn q8_narrow_parity() {
    let q8 = named("q8_0").unwrap();
    let plat = sm120_plat();
    let mut rng = Noise(0x5138_4E41);
    for (m, n, k, bf16, epi) in [
        (1u64, 256u64, 8192u64, true, 1u8),
        (8, 256, 8192, true, 1),
        (12, 256, 8192, true, 1),
        (4, 64, 2304, false, 1),
        (2, 64, 2048, true, 2),
    ] {
        let mk_g =
            |b| proj_graph_batch(&[n], k, None, epi, if b { DType::Bf16 } else { DType::F32 });
        let g = mk_g(bf16);
        let act = if bf16 { BF16_FORM } else { F32_FORM };
        let pins = pin_projs(1, act, q8);
        let mut dev = Device::guess(&Settings::default())
            .on(plat.clone())
            .pinned(pins.clone())
            .with_compute(if bf16 { Compute::Bf16 } else { Compute::Exact });
        if m > 4 {
            dev.knobs.set("q8_narrow:max_rows", m).unwrap();
        }
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let ns = names(&plan);
        assert!(ns.contains(&"cuda_q8_narrow"), "m={m} n={n} k={k} {ns:?}");
        assert_eq!(plan.inputs[0].form.name(), act.name());
        let st = plan
            .steps
            .iter()
            .find(|s| s.rule == "cuda_q8_narrow")
            .unwrap();
        assert_eq!(step_text(st).contains("#define X_BF16 1"), bf16);

        let Some(s) = cuda_settings() else { continue };
        let mut dev = Device::guess(&s).pinned(pins).with_compute(if bf16 {
            Compute::Bf16
        } else {
            Compute::Exact
        });
        if m > 4 {
            dev.knobs.set("q8_narrow:max_rows", m).unwrap();
        }
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let w = rand_tensor(&mut rng, vec![n as usize, k as usize], 0.25, q8);
        let x_f32 = rand_tensor(&mut rng, vec![m as usize, k as usize], 0.5, act);
        let x_gpu = act_in(vec![m as usize, k as usize], x_f32.floats().unwrap(), bf16);
        let want = run(
            &mk_g(false),
            std::slice::from_ref(&w),
            0,
            std::slice::from_ref(&x_f32),
        )
        .unwrap();
        let mut rt = tessera_run::open(plan, &s).unwrap();
        for i in 0..rt.plan().steps.len() {
            assert_eq!(rt.step_attrs(i).unwrap().local_bytes, 0, "q8n spill {i}");
        }
        rt.load(0, w.view()).unwrap();
        let got = rt.run(&[x_gpu.view()]).unwrap();
        let tol = if bf16 { 5e-2 } else { 2e-3 };
        let wf = want[0].view().to_f32().unwrap();
        let gf = got[0].view().to_f32().unwrap();
        assert_close(&wf, &gf, 0.9999, tol, &format!("q8n m={m} k={k} e={epi}"));
    }
    // Rows above default max_rows (4) fall back unless overridden.
    let g16 = proj_graph_batch(&[256], 8192, None, 1, DType::Bf16);
    let dev16 = Device::guess(&Settings::default())
        .on(plat.clone())
        .pinned(pin_projs(1, BF16_FORM, q8))
        .with_compute(Compute::Bf16);
    assert!(names(&lower(&g16, 0, &[(Rows, 4)], &dev16).unwrap()).contains(&"cuda_q8_narrow"));
    assert!(!names(&lower(&g16, 0, &[(Rows, 8)], &dev16).unwrap()).contains(&"cuda_q8_narrow"));
    let mut dev16_hi = dev16.clone();
    dev16_hi.knobs.set("q8_narrow:max_rows", 128).unwrap();
    assert!(names(&lower(&g16, 0, &[(Rows, 16)], &dev16_hi).unwrap()).contains(&"cuda_q8_narrow"));
    let mut dev_off = dev16;
    dev_off.knobs.set("q8_narrow:max_rows", 0).unwrap();
    assert!(!names(&lower(&g16, 0, &[(Rows, 1)], &dev_off).unwrap()).contains(&"cuda_q8_narrow"));
    let dev_gb = Device::guess(&Settings::default())
        .on(sm121_plat())
        .pinned(pin_projs(1, BF16_FORM, q8))
        .with_compute(Compute::Bf16);
    assert!(names(&lower(&g16, 0, &[(Rows, 4)], &dev_gb).unwrap()).contains(&"cuda_q8_narrow"));
    assert!(!names(&lower(&g16, 0, &[(Rows, 8)], &dev_gb).unwrap()).contains(&"cuda_q8_narrow"));
    // Bare matmul without epilogue must not match cuda_q8_narrow.
    let g0 = proj_graph(&[256], 8192, 0);
    let dev = Device::guess(&Settings::default())
        .on(plat)
        .pinned(pin_projs(1, BF16_FORM, q8))
        .with_compute(Compute::Bf16);
    let ns = names(&lower(&g0, 0, &[(Rows, 1)], &dev).unwrap());
    assert!(!ns.contains(&"cuda_q8_narrow"), "{ns:?}");
}

#[test]
fn hc_di_q8_parity() {
    let q8 = named("q8_0").unwrap();
    let plat = sm120_plat();
    let mut rng = Noise(0x4843_5138);
    for (m, inject_first, bf16_io, hidden, rank, inject) in [
        (1u64, false, true, 2048u64, 256u64, 4u64),
        (1, true, false, 576, 32, 4),
        (2, true, true, 2048, 256, 4),
        (4, false, true, 2048, 256, 4),
        (7, true, true, 512, 64, 4),
        (8, true, true, 2048, 256, 4),
        (11, true, false, 576, 32, 4),
        (12, false, true, 512, 64, 4),
    ] {
        let mk_g = |bf16| named_down_inject([hidden, rank, inject], inject_first, bf16, 32);
        let g = mk_g(bf16_io);
        let act = if bf16_io { BF16_FORM } else { F32_FORM };
        let mut pins = Pins::all(act);
        pins.weights = BF16_FORM;
        let pins = pins.pin("down", q8);
        let compute = if bf16_io {
            Compute::Bf16
        } else {
            Compute::Exact
        };
        let mut dev = Device::guess(&Settings::default())
            .on(plat.clone())
            .pinned(pins.clone())
            .with_compute(compute);
        if m > 4 {
            dev.knobs.set("q8_narrow:max_rows", m).unwrap();
        }
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let ns = names(&plan);
        assert!(ns.contains(&"cuda_hc_down_inject_q8"), "m={m} {ns:?}");
        if matches!(m, 1 | 4 | 8) && hidden == 2048 {
            for p in [plat.clone(), sm121_plat()] {
                let d = Device::guess(&Settings::default())
                    .on(p)
                    .pinned(pins.clone())
                    .with_compute(Compute::Bf16);
                let gns = names(&lower(&g, 0, &[(Rows, m)], &d).unwrap());
                assert_eq!(
                    gns.contains(&"cuda_hc_down_inject_q8"),
                    m <= 4,
                    "m={m} {gns:?}"
                );
            }
        }
        let case = HcDiCase {
            rule: "cuda_hc_down_inject_q8",
            down_form: q8,
            m,
            dims: [hidden, rank, inject],
            inject_first,
            bf16_io,
            compute,
            check_spills: true,
        };
        let _ = run_hc_di_cuda(&mut rng, &case);
    }
}
