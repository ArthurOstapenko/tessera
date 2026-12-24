//! ROCm lowering and live parity for fused DFlash bridge.

use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName::*, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM as BF, F32_FORM as F3, Load, named};
use tessera_lower::module::{bare_bounds, faults};
use tessera_lower::{Compute, Device, Pins, Plan, Settings, Source, knob_faults, lower};
use tessera_rocm_dflash::{ENTRIES, RULE};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, weights_with, x_pair};
use tessera_trace::{EntryKind, Linear, Model, Norm, Port, Role, Tensor, Vector};

fn with_cfg(mut d: Device, base: &'static dyn Load, qn: &str, spec: &str) -> Device {
    let mut pins = Pins::all(base).activations(base).outputs(base);
    if !qn.is_empty() {
        pins = pins.pin("head", named(qn).unwrap());
    }
    if !spec.is_empty() {
        d.knobs.parse(spec).unwrap();
    }
    d.pinned(pins).with_compute(Compute::Bf16)
}

fn rocm_src(plan: &Plan, name: &str) -> (&'static str, &'static str) {
    for step in &plan.steps {
        if step.kernel.name() == name
            && let Source::Fixed { text, entry, .. } = step.kernel.source()
        {
            return (text[Backend::Rocm], entry);
        }
    }
    panic!("missing step {name}");
}

fn run_gpu(plan: Plan, wts: &[IT], ins: &[IT], cfg: &Settings) -> Vec<f32> {
    let mut r = open(plan, cfg).unwrap();
    for (i, w) in wts.iter().enumerate() {
        r.load(i as u32, w.view()).unwrap();
    }
    let vs: Vec<_> = ins.iter().map(IT::view).collect();
    r.run(&vs).unwrap()[0].view().to_f32().unwrap()
}

fn view(t: &Tensor, d: &[u64]) -> Tensor {
    t.reshape(d.iter().copied().map(DimExpr::from).collect::<Vec<_>>())
}

fn splice_ax1(a: &Tensor, b: &Tensor) -> Tensor {
    let (ap, bp) = (a.permute(&[0, 2, 1]), b.permute(&[0, 2, 1]));
    ap.concat(&bp).permute(&[0, 2, 1])
}

fn full_bridge([blk, cand, rank, hid, vocab]: [u64; 5], dt: DType) -> Graph {
    let tail = blk - 1;
    let model = Model::new(vec![Dim::fixed(Vocab, vocab), Dim::fixed(Hidden, hid)]);
    let ty =
        |d: &[u64], t| TensorType::new(d.iter().copied().map(DimExpr::from).collect::<Vec<_>>(), t);
    let port = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    let wt = |k: &str, d: &[u64]| model.weight(&[PathSeg::Field(k.into())], ty(d, dt));
    let span =
        |t: &Tensor, w: u64, at: u64| view(&view(t, &[1, blk, w]).slice(1, at, tail), &[tail, w]);
    let tile = |t: &Tensor, w: u64| view(&span(t, w, 1), &[tail, 1, w]).expand(1, cand);
    let [hidden, toks, cands] = model.entry(
        EntryKind::Forward,
        [
            port(ty(&[blk, hid], dt)),
            port(ty(&[blk], DType::U32)),
            port(ty(&[tail * cand], DType::U32)),
        ],
    );
    let (codebook, lm_head) = (wt("cb", &[vocab, rank]), wt("head", &[vocab, hid]));
    let [wg, ws, wv] = ["gw", "sw", "vw"].map(|k| Linear::of(wt(k, &[rank, rank])));
    let w_down = Linear::of(wt("rw", &[rank, hid]));
    let w_up = Linear::of(wt("lw", &[hid, rank]));
    let bias = Vector::of(wt("b", &[rank]));
    let norm_w = Norm::of(wt("nw", &[hid]));
    let mix =
        |q: &Tensor, s: &Tensor, v: &Tensor| q.add(s).add_vector(&bias).act(Act::Sigmoid).mul(v);
    let unit = hidden.rms(1e-5);
    let rms = view(&hidden.mul(&unit).mean(1), &[blk, 1]);
    let anchor = view(&codebook.gather(&toks), &[1, blk, rank]).slice(1, 0u64, 1u64);
    let proj = view(&unit.matmul(&w_down).rms(1e-6), &[1, blk, rank]);
    let codes = view(
        &splice_ax1(&anchor.scale(0.5), &proj.slice(1, 1u64, tail)),
        &[blk, rank],
    );
    let (q_p, s_p, v_p) = (codes.matmul(&wg), codes.matmul(&ws), codes.matmul(&wv));
    let delta = mix(
        &span(&q_p, rank, 1),
        &span(&s_p, rank, 0),
        &span(&v_p, rank, 0),
    )
    .matmul(&w_up);
    let hid3 = view(&hidden, &[1, blk, hid]);
    let scaled_d = span(&rms, 1, 1).expand(1, hid).mul(&delta);
    let upd = view(&hid3.slice(1, 1u64, tail), &[tail, hid]).add(&scaled_d);
    let bridged = view(
        &splice_ax1(&hid3.slice(1, 0u64, 1u64), &view(&upd, &[1, tail, hid])),
        &[blk, hid],
    );
    let p_anc = view(&codebook.gather(&toks), &[1, blk, rank]).slice(1, 0u64, 1u64);
    let p_hist = view(&codebook.gather(&cands), &[1, tail, cand * rank]).slice(1, 0u64, tail - 1);
    let p_wide = view(&p_anc.expand(1, cand), &[1, 1, cand * rank]);
    let pred = view(&splice_ax1(&p_wide, &p_hist), &[tail, cand, rank]).scale(0.5);
    let pred_s = pred.matmul(&ws);
    let r_delta = mix(&tile(&q_p, rank), &pred_s, &pred.matmul(&wv)).matmul(&w_up);
    let r_scaled = tile(&rms, 1).expand(2, hid).mul(&r_delta);
    let refined = tile(&bridged, hid).add(&r_scaled).rms_norm(&norm_w, 1e-5);
    let scores = refined.matmul_rows(&view(&lm_head.gather(&cands), &[tail, cand, hid]));
    model.finish([(Role::Logits, &scores.add(&pred.matmul_rows(&pred_s)))])
}

#[test]
fn rocm_dflash_bridge_lowering() {
    assert!(faults().is_empty() && knob_faults().is_empty());
    assert_eq!(
        bare_bounds(include_str!("../src/dflash_bridge.cu"), Backend::Rocm),
        0
    );
    let dims = [12, 12, 128, 256, 32];
    let gs = [DType::F32, DType::Bf16].map(|d| full_bridge(dims, d));
    let fs: [&'static dyn Load; 2] = [F3, BF];
    let (dot, gdot) = ("rocm_dflash_dot", "rocm_dflash_gather_dot");
    let (dot_tc, gdot_tc) = ("rocm_dflash_dot_tc", "rocm_dflash_gdot_tc");
    let no_tc = "rocm_dflash_bridge:dot_tc=0";
    let on = |a, f, q, s| {
        let p = Platform::preset("rocm", a).unwrap();
        with_cfg(Device::default().on(p), f, q, s)
    };
    for arch in ["gfx1151", "gfx1201", "gfx942"] {
        for i in 0..2 {
            let dev = on(arch, fs[i], "", "");
            let plan = lower(&gs[i], 0, &[], &dev).unwrap();
            let off = ENTRIES.iter().fold(dev, |d, &e| d.without(e));
            let base = lower(&gs[i], 0, &[], &off).unwrap();
            for name in ENTRIES {
                let hit = plan
                    .steps
                    .iter()
                    .any(|s| s.rule == RULE && s.kernel.name() == name);
                assert!(hit, "{arch}: {name}");
            }
            assert!(plan.steps.len() + 15 < base.steps.len());
        }
    }
    let cases = [
        (0, "", "", dot, gdot),
        (1, "", "", dot_tc, gdot_tc),
        (1, "", no_tc, dot, gdot),
        (1, "int4_g32", "", dot_tc, gdot_tc),
        (1, "int4_g32", no_tc, dot, gdot),
        (1, "fp8_g128", "", dot_tc, gdot),
    ];
    for arch in ["gfx1151", "gfx1201"] {
        for (i, qn, spec, wd, wg) in cases {
            let plan = lower(&gs[i], 0, &[], &on(arch, fs[i], qn, spec)).unwrap();
            let no_g = plan
                .steps
                .iter()
                .all(|s| !s.kernel.name().contains("gather_x4"));
            assert!(no_g && (rocm_src(&plan, dot).1, rocm_src(&plan, gdot).1) == (wd, wg));
        }
    }
    let d64 = on("gfx942", BF, "", "rocm_dflash_bridge:rn_warps=32");
    let (src64, e64) = rocm_src(&lower(&gs[1], 0, &[], &d64).unwrap(), gdot);
    assert!(e64 == gdot && src64.contains("#define TESSERA_LANES 64"));

    let mut rng = Noise(918273);
    let wts = weights_with(&gs[0], &mut rng, |_| (0.0, 0.15));
    let (x_f3, x_bf) = x_pair(12, 256, true, &mut rng);
    let bt_v: Vec<u32> = (0..12).map(|i| if i == 4 { 99 } else { i * 2 }).collect();
    let ca_v: Vec<u32> = (0..132).map(|i| if i == 7 { 88 } else { i % 32 }).collect();
    let (bt, ca) = (IT::u32(vec![12], bt_v), IT::u32(vec![132], ca_v));
    let ins_all = [[x_f3, bt.clone(), ca.clone()], [x_bf, bt, ca]];
    assert_eq!(PathSeg::dotted(&gs[0].weights[1].path), "head");
    for cfg in runs() {
        if cfg.gpu() != Some(Backend::Rocm) {
            continue;
        }
        for (i, qn, spec, wd, wg) in cases {
            let dev = with_cfg(Device::guess(&cfg), fs[i], qn, spec);
            let plan = lower(&gs[i], 0, &[], &dev).unwrap();
            if dev.platform.limits.lanes == 32 {
                assert_eq!((rocm_src(&plan, dot).1, rocm_src(&plan, gdot).1), (wd, wg));
            }
            let got = run_gpu(plan, &wts, &ins_all[i], &cfg);
            let mut wr = wts.clone();
            if !qn.is_empty() {
                let raw = named(qn).unwrap().roundtrip(wr[1].floats().unwrap());
                wr[1] = IT::f32(wr[1].shape.to_vec(), raw);
            }
            let ref_out = run(&gs[0], &wr, 0, &ins_all[0]).unwrap();
            let want = ref_out[0].floats().unwrap();
            let (tol, cos0) = [(1e-3, 0.9999), (0.15, 0.995)][i];
            let (diff, cos) = (max_abs_diff(&got, want), cosine_f32(&got, want));
            assert!(got.iter().all(|v| v.is_finite()) && diff <= tol && cos >= cos0);
        }
    }
}
