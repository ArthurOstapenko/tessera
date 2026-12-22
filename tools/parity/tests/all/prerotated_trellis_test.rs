//! Offline lowering and live CPU parity for DFlash `PreRotated` trellis.

use tessera_graph::DimName::{Context, Picks, Rows, Seqs};
use tessera_graph::{Graph, PathSeg};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, Weight, named};
use tessera_lower::{
    Backend, Compute, Device, Pick, Pins, Plan, Platform, Settings, Source, Step, Wants, lower,
    lower_upto,
};
use tessera_models::dflash;
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::Norm;

fn dflash_cfg(shared: bool) -> dflash::Config {
    let spec = dflash::TargetSpec {
        hidden: 256,
        vocab: 256,
        layers: 2,
        tied: false,
    };
    let mut c = dflash::Config::toy(&spec, 4, 0, 1, 64);
    (c.stack.heads, c.stack.head_dim, c.kv_heads, c.stack.ffn) = (2, 128, 2, 256);
    c.shared_tap_gauge = shared;
    c
}

fn step_is_pr(s: &Step) -> (bool, bool) {
    match s.kernel.source() {
        Source::Fixed { text, entry } => {
            let pr = [Backend::Cuda, Backend::Rocm]
                .into_iter()
                .map(|b| text.0[b as usize])
                .find(|t| !t.is_empty())
                .is_some_and(|t| t.contains("#define DTR_PRE_ROT 1"));
            (entry.ends_with("_pr"), pr)
        }
        Source::Made(body) => (body.entry.ends_with("_pr"), false),
    }
}

fn dflash_pins(g: &Graph, form: &'static dyn Load, act: &'static dyn Load) -> Pins {
    let base = Pins::all(act).activations(act).kept(act);
    g.weights.iter().fold(base, |pins, w| {
        let dot = PathSeg::dotted(&w.path);
        if dot.ends_with("suh") || dot.ends_with("svh") {
            pins.pin(&dot, F32_FORM)
        } else if dot == "w" || dot.ends_with(".w") {
            let ds: Vec<_> =
                w.ty.shape
                    .0
                    .iter()
                    .map(|e| e.value(&g.dims, &|_| None))
                    .collect();
            let ok = matches!(ds.as_slice(), [Some(n), Some(k)] if n % 128 == 0 && k % 128 == 0);
            pins.pin(&dot, if ok { form } else { F32_FORM })
        } else {
            pins
        }
    })
}

fn fc_steps<'a>(g: &Graph, p: &'a Plan) -> Vec<&'a Step> {
    let is_fc = |r: &tessera_lower::Slot| {
        let hit = p
            .weights
            .iter()
            .find(|w| (w.slot.buffer, w.slot.offset) == (r.buffer, r.offset));
        hit.is_some_and(|w| PathSeg::dotted(&g.weights[w.weight as usize].path).starts_with("fc."))
    };
    p.steps
        .iter()
        .filter(|s| s.reads.iter().any(is_fc))
        .collect()
}

fn check_dflash_lowering() {
    let g_pre = dflash::stepper_rotated::<Norm>(&dflash_cfg(true));
    let g_rot = dflash::stepper_rotated::<Norm>(&dflash_cfg(false));
    let cases = [(0, 4u64), (2, 4), (0, 64), (2, 64)];
    let form = named("trellis_k4_pmcgx").unwrap();
    let sz_w = |e, r| {
        (
            [(Seqs, 1), (Rows, r), (Context, 64), (Picks, 1)],
            [Wants::ALL, Wants::NONE][usize::from(e == 2)],
        )
    };
    for (kind, arch) in [("cuda", "sm_120"), ("cuda", "sm_121"), ("rocm", "gfx1151")] {
        let mk = |g| {
            let plat = Platform::preset(kind, arch).expect("preset");
            Device::guess(&Settings::default())
                .on(plat)
                .pinned(dflash_pins(g, form, BF16_FORM))
                .with_compute(Compute::Bf16)
        };
        let (d_pre, d_rot) = (mk(&g_pre), mk(&g_rot));
        for (entry, rows) in cases {
            let (sz, w) = sz_w(entry, rows);
            let p = lower_upto(&g_pre, entry, w, &sz, &[], &d_pre).unwrap();
            let fc = fc_steps(&g_pre, &p);
            assert!(!fc.is_empty(), "{arch} e{entry} R={rows}");
            assert!(
                fc.iter()
                    .all(|s| !matches!(s.rule, "hadamard" | "hadamard_scale" | "map"))
            );
            if rows == 4 {
                assert!(fc.iter().any(|s| step_is_pr(s) == (true, true)));
            } else if kind == "rocm" {
                assert!(
                    fc.iter()
                        .any(|s| s.kernel.name() == "rocm_trellis_prep_pr" && step_is_pr(s).1)
                );
            } else {
                let pr = |s: &&Step| {
                    matches!(s.kernel.name(), "trellis_prep_pr" | "trellis_prep_f16_pr")
                        && step_is_pr(s).1
                };
                let pm = |s: &&Step| s.rule == "trellis_mma" && !s.kernel.name().contains("prep");
                assert!(fc.iter().any(pr) && fc.iter().any(pm));
            }
            let p_rot = lower_upto(&g_rot, entry, w, &sz, &[], &d_rot).unwrap();
            assert!(p_rot.steps.iter().all(|s| step_is_pr(s) == (false, false)));
        }
    }

    let mut cfg = tessera_run_device::testing::host();
    cfg.backend = Pick::Cpu;
    let f_cpu = named("trellis_k4_pmul1x_f16").unwrap();
    let d_cpu = Device::guess(&cfg).pinned(dflash_pins(&g_pre, f_cpu, F32_FORM));
    for (entry, rows) in cases {
        let (sz, w) = sz_w(entry, rows);
        let p = lower_upto(&g_pre, entry, w, &sz, &[], &d_cpu).unwrap();
        let fc = fc_steps(&g_pre, &p);
        assert_eq!((fc.len(), fc[0].rule), (1, "cpu_trellis_a8"));
    }
}

fn check_dflash_parity() {
    let dc = dflash_cfg(true);
    let g = dflash::stepper_rotated::<Norm>(&dc);
    let (b, h, tw) = (
        dc.block_size as usize,
        dc.stack.hidden as usize,
        dc.tap_width() as usize,
    );
    let mut cfg = tessera_run_device::testing::host();
    cfg.backend = Pick::Cpu;
    let form = named("trellis_k4_pmul1x_f16").unwrap();
    let d = Device::guess(&cfg).pinned(Pins::all(F32_FORM).kept(F32_FORM).pin("fc.w", form));
    let fc = g
        .weights
        .iter()
        .position(|w| PathSeg::dotted(&w.path) == "fc.w")
        .unwrap();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ 777;
    let head = [tw as u32, h as u32, 0u32, (1.0f32 / tw as f32).to_bits()];
    let mut pk: Vec<u8> = head.into_iter().flat_map(u32::to_le_bytes).collect();
    pk.extend((0..(h * tw / 32) * 16).map(|_| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as u8
    }));
    let mut ws = tessera_testkit::weights(&g, &mut Noise(99));
    ws[fc] = Tensor::f32(vec![h, tw], form.unpack_all(&pk));
    let w_dev: Vec<Weight> = ws
        .iter()
        .enumerate()
        .map(|(i, t)| {
            if i == fc {
                Weight::Packed(form, pk.clone())
            } else {
                Weight::Floats(t.clone())
            }
        })
        .collect();

    let sz = [(Seqs, 1), (Rows, b as u64), (Context, 64), (Picks, 1)];
    let u = |v: Vec<u32>| Tensor::u32(vec![v.len()], v);
    let feeds = |bp: Vec<u32>, taps: Option<Tensor>, kp: Vec<u32>| {
        let klen = kp.len();
        let mut out = vec![u(vec![5, 0, 0, 0]), u(bp.clone()), u(vec![0; b]), u(bp)];
        out.extend(taps);
        out.extend([u(kp), u(vec![0; klen])]);
        out
    };
    let load = |r: &mut dyn tessera_run::Run| {
        for w in r
            .plan()
            .weights
            .iter()
            .map(|w| w.weight)
            .collect::<Vec<_>>()
        {
            r.load_weight(w, &w_dev[w as usize]).unwrap();
        }
    };
    let check = |lbl: &str, got: &[Tensor], want: &[Tensor]| {
        let (gf, wf) = (got[1].floats().unwrap(), want[1].floats().unwrap());
        let (err, norm) = gf
            .iter()
            .zip(wf)
            .fold((0.0f64, 0.0f64), |(e, n), (&a, &x)| {
                let d = f64::from(a) - f64::from(x);
                (e + d * d, n + f64::from(x) * f64::from(x))
            });
        assert!(norm > 0.0, "zero reference norm");
        let (cos, l2) = (cosine_f32(gf, wf), (err / norm).sqrt() as f32);
        assert!(cos > 0.999 && l2 < 0.02, "{lbl}: cos={cos} rel_l2={l2}");
    };
    let taps: Vec<f32> = (0..b * tw)
        .map(|i| (i as f32 * 0.03).sin() * 1e-4)
        .collect();
    let runners = |p: Plan| {
        [
            tessera_run::open(p.clone(), &cfg).unwrap(),
            tessera_run_device::testing::lockstep(p, &cfg).unwrap(),
        ]
    };

    // Entry 0 live CPU parity (JIT + lockstep).
    let plan0 = lower(&g, 0, &sz, &d).unwrap();
    assert!(plan0.steps.iter().any(|s| s.rule == "cpu_trellis_a8"));
    let bp0: Vec<u32> = (b as u32..2 * b as u32).collect();
    let t0 = Some(Tensor::f32(vec![b, tw], taps.clone()));
    let f0 = feeds(bp0.clone(), t0, (0..2 * b as u32).collect());
    let want0 = run_kept(&g, &ws, &mut Store::default(), 0, &f0).unwrap();
    let v0: Vec<_> = f0.iter().map(Tensor::view).collect();
    for mut r in runners(plan0) {
        load(&mut *r);
        check("dflash e0", &r.run(&v0).unwrap(), &want0);
    }

    // Entry 2 live CPU parity (verified via Entry 1).
    let plan2 = lower_upto(&g, 2, Wants::NONE, &sz, &[], &d).unwrap();
    assert!(plan2.steps.iter().any(|s| s.rule == "cpu_trellis_a8"));
    let plan1 = lower(&g, 1, &sz, &d).unwrap();
    let f2 = [
        Tensor::f32(vec![b, tw], taps),
        u((0..b as u32).collect()),
        u(vec![0; b]),
    ];
    let f1 = feeds(bp0.clone(), None, bp0);
    let v2: Vec<_> = f2.iter().map(Tensor::view).collect();
    let v1: Vec<_> = f1.iter().map(Tensor::view).collect();
    for mut r in runners(plan2) {
        load(&mut *r);
        let _ = r.run(&v2).unwrap();
        r.replan(&plan1).unwrap();
        load(&mut *r);
        check("dflash e2->1", &r.run(&v1).unwrap(), &want0);
    }
}

#[test]
fn prerotated_dflash() {
    check_dflash_lowering();
    check_dflash_parity();
}
