//! Parity and dispatch tests for MXFP8 MLA v512 kernels.

use tessera_rules as _;

use tessera_graph::DimName::{Context, HeadDim, Heads, Rows, Seqs, TopK};
use tessera_graph::{DType, Dim, DimExpr, Graph, Mask, PathSeg, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, INT4_FORM};
use tessera_lower::{Backend, Device, Pins, Source, View, lower};
use tessera_rule_cases::testing::cuda::cuda_sized;
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

fn mla_graph(h: u64, ctx: u64, w: u64, pk: u64, sinks: bool, wht: bool) -> Graph {
    let mut dims = vec![
        Dim::bounded(Seqs, 2),
        Dim::bounded(Rows, 256),
        Dim::bounded(Context, ctx),
        Dim::fixed(Heads, h),
        Dim::fixed(HeadDim, w),
    ];
    let (ids, one) = (TensorType::new([Rows], DType::U32), DimExpr::Const(1));
    let kv_ty = TensorType::new(vec![Rows.into(), one.clone(), HeadDim.into()], DType::F32);
    let p = |role, ty| Port { role, ty };
    let mut ports = vec![
        p(
            Role::Tokens,
            TensorType::new([Rows, Heads, HeadDim], DType::F32),
        ),
        p(Role::Tokens, kv_ty),
        p(Role::Slots, ids.clone()),
        p(Role::Positions, ids),
    ];
    if pk > 0 {
        dims.push(Dim::fixed(TopK, pk));
        ports.push(p(Role::Tokens, TensorType::new([Rows, TopK], DType::U32)));
    }
    let m = Model::new(dims);
    let ins = m.entry_many(EntryKind::Step, &ports);
    let kd = vec![Seqs.into(), Context.into(), one, HeadDim.into()];
    let k = ins[1].append(&m.kept(TensorType::new(kd, DType::F32)), [&ins[2], &ins[3]]);
    let q = if !wht {
        ins[0].clone()
    } else if w == 512 {
        ins[0].hadamard(128)
    } else {
        ins[0]
            .slice(2, 0u64, 512u64)
            .hadamard(128)
            .concat(&ins[0].slice(2, 512u64, w - 512))
    };
    let (qkv, sp, pks) = ([&q, &k, &k], [&ins[2], &ins[3]], (pk > 0).then(|| &ins[4]));
    let mut out = if sinks {
        let s = m.weight(
            &[PathSeg::Field("sinks".into())],
            TensorType::new([Heads], DType::F32),
        );
        m.attend_rows_sinks(Mask::Causal, 0.125, qkv, sp, pks, &s)
    } else {
        m.attend_rows(Mask::Causal, 0.125, qkv, sp, pks)
    };
    if w > 512 {
        out = out.slice(2, 0u64, 512u64);
    }
    if wht {
        out = out.hadamard(128);
    }
    m.finish([(Role::Logits, &out)])
}

fn entry(plan: &tessera_lower::Plan) -> Option<&'static str> {
    plan.steps.iter().find_map(|s| match s.kernel.source() {
        Source::Fixed { entry, .. } => entry.strip_prefix("tessera_mla_attend_"),
        _ => None,
    })
}

fn mla_ins(n: usize, h: usize, w: usize, qa: f32, ka: f32, rng: &mut Noise) -> [Tensor; 4] {
    let mut mk = |s: Vec<usize>, a| {
        let v: Vec<f32> = (0..s.iter().product()).map(|_| rng.draw() * a).collect();
        Tensor::f32(s, v)
    };
    let (sl, po) = (
        Tensor::u32(vec![n], vec![0; n]),
        Tensor::u32(vec![n], (0..n as u32).collect()),
    );
    [mk(vec![n, h, w], qa), mk(vec![n, 1, w], ka), sl, po]
}

fn plan_mla(
    g: &Graph,
    mut dev: Device,
    (ctx, rows, fl, fp8, sp): (u64, u64, &str, bool, usize),
) -> tessera_lower::Plan {
    let kv = [FP8_FORM, INT4_FORM][usize::from(fl.contains('i'))];
    let mut pins = Pins::default();
    if fl.contains('b') {
        pins = Pins {
            weights: F32_FORM,
            ..Pins::all(BF16_FORM)
        };
    }
    let rule = ["fast_mla_attend", "fast_mla_attend_64"][usize::from(fl.contains('w'))];
    dev = dev.pinned(pins.kept(kv));
    if fl.contains('w') {
        dev = dev.favoring(rule);
    }
    let ks = [
        (fl.contains('w'), "multirow_fp8_row_keys=0"),
        (fl.contains('m'), "multirow_i4_min_rows=16"),
        (fl.contains('m'), "multirow_i4_min_keys=64"),
        (fl.contains('d'), "multirow_i4_min_rows=4"),
        (fl.contains('d'), "multirow_i4_min_keys=1"),
        (fp8, "fp8_q=1"),
        (sp > 0, &format!("splits={sp}")),
    ];
    for (on, k) in ks {
        if on {
            dev.knobs.parse(&format!("{rule}:{k}")).unwrap();
        }
    }
    lower(g, 0, &[(Seqs, 1), (Context, ctx), (Rows, rows)], &dev).unwrap()
}

fn run_pair(r: &mut dyn Run, br: &mut dyn Run, ins: &[Tensor]) -> (Vec<f32>, Vec<f32>) {
    let vs: Vec<View> = ins.iter().map(Tensor::view).collect();
    let f = |o: Vec<Tensor>| o[0].floats().unwrap().to_vec();
    (f(r.run(&vs).unwrap()), f(br.run(&vs).unwrap()))
}

const PARITY_CASES: &[(u64, u64, u64, usize, &str, &str, &str)] = &[
    (16, 576, 16, 1, "i", "int4_v512", "512_int4"),
    (16, 576, 33, 2, "i", "int4_v512", "512_int4"),
    (32, 576, 16, 1, "i", "int4_32_v512", "32_512_int4"),
    (16, 576, 16, 1, "is", "int4_v512", "512_int4"),
    (16, 576, 33, 2, "is", "int4_v512", "512_int4"),
    (32, 576, 16, 1, "is", "int4_32_v512", "32_512_int4"),
    (24, 576, 33, 2, "isb", "int4_32_v512", "32_512_int4"),
    (32, 576, 64, 2, "isb", "int4_32_v512", "32_512_int4"),
    (16, 512, 16, 1, "is", "nope_int4_v512", "nope_int4"),
    (32, 512, 33, 2, "is", "nope_int4_32_v512", "nope_int4"),
    (32, 576, 33, 2, "fsb", "fp8_v512", "512_fp8"),
    (32, 512, 16, 1, "fs", "nope_fp8_v512", "nope_fp8"),
    (64, 576, 33, 2, "fws", "64_fp8_v512", "64_512_fp8"),
    (32, 576, 128, 1, "fws", "64_fp8_v512", "64_512_fp8"),
    (64, 512, 16, 1, "fws", "64_nope_fp8_v512", "64_nope_fp8"),
    (64, 576, 33, 2, "iws", "64_int4_v512", "64_512_int4"),
    (64, 576, 33, 1, "iwsb", "64_int4_v512", "64_512_int4"),
    (64, 512, 16, 1, "iws", "64_nope_int4_v512", "64_nope_int4"),
    (24, 576, 16, 1, "iwsbm", "64_int4_v512", "64_512_int4"),
    (24, 576, 33, 2, "iwsm", "64_int4_v512", "64_512_int4"),
    (16, 512, 16, 1, "iwsm", "64_nope_int4_v512", "64_nope_int4"),
    (64, 512, 32, 1, "iwbt", "64_nope_int4_v512", "64_nope_int4"),
    (64, 512, 32, 2, "iwbt", "64_nope_int4_v512", "64_nope_int4"),
    (32, 512, 32, 1, "iwbdt", "64_nope_int4_v512", "64_nope_int4"),
    (64, 512, 32, 1, "iwbpt", "64_nope_int4_v512", "64_nope_int4"),
    (64, 512, 32, 1, "iwbht", "64_nope_int4_v512", "64_nope_int4"),
    (64, 576, 32, 2, "iwbht", "64_int4_v512", "64_512_int4"),
];

fn parity_dev(dev: Device) -> Device {
    let mut dev = dev.favoring("fast_mla_attend");
    dev.knobs
        .parse("fast_mla_attend:i4_wide_min_heads=17")
        .unwrap();
    dev
}

fn case_graph(h: u64, w: u64, fl: &str) -> (Graph, u64, usize) {
    let pk = u64::from(fl.contains('p')) * 160;
    let steps = if fl.contains('t') { 5 } else { 1 };
    (
        mla_graph(h, 192, w, pk, fl.contains('s'), fl.contains('h')),
        pk,
        steps,
    )
}

#[test]
fn mla_int4_dispatch() {
    let mut pre = cuda_sized("sm_90", "", 48, 273e9, Some(false));
    let (g, a) = (
        mla_graph(32, 192, 576, 0, false, false),
        (192, 16, "i", true, 0),
    );
    let chk = |g: &Graph, p, a| entry(&plan_mla(g, Device::default().on(p), a));
    assert_eq!(chk(&g, pre.clone(), a), Some("int4_v512"));
    pre.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    assert_eq!(chk(&g, pre.clone(), a), Some("int4_32_v512"));
    let mut gb = cuda_sized("sm_121", "", 48, 273e9, Some(false));
    gb.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    let g24 = mla_graph(24, 512, 576, 0, false, false);
    assert_eq!(chk(&g24, gb.clone(), a), Some("int4_32_v512"));
    let got = chk(&g24, gb.clone(), (512, 64, "iw", true, 0));
    assert_eq!(got, Some("64_int4_v512"));
    for (w, f, want) in [
        (576, false, "64_512_int4"),
        (576, true, "64_int4_v512"),
        (512, true, "64_nope_int4_v512"),
    ] {
        for wht in [false, true] {
            if !wht || f {
                let gw = mla_graph(64, 192, w, 0, false, wht);
                assert_eq!(chk(&gw, pre.clone(), (192, 16, "iw", f, 0)), Some(want));
            }
        }
    }
    let mut sm120 = cuda_sized("sm_120", "", 188, 1792e9, Some(false));
    sm120.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    for plat in [gb, sm120] {
        let dev = parity_dev(Device::default().on(plat));
        for &(h, w, r, sp, fl, mx8, base) in PARITY_CASES {
            let (g, _, _) = case_graph(h, w, fl);
            let p = plan_mla(&g, dev.clone(), (192, r, fl, true, sp));
            let bp = plan_mla(&g, dev.clone(), (192, r, fl, false, sp));
            assert_eq!(
                (entry(&p), entry(&bp)),
                (Some(mx8), Some(base)),
                "{h} {w} {r} {fl}"
            );
        }
    }
}

#[test]
fn mla_int4_parity() {
    let Some(set) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g0 = mla_graph(16, 128, 576, 0, false, false);
    let p0 = plan_mla(&g0, Device::guess(&set), (128, 16, "i", false, 0));
    let plat = open(p0, &set).unwrap().platform();
    if plat.row.as_ref().and_then(|r| r.mxfp8_tile).is_none() {
        return;
    }
    let dev = parity_dev(Device::guess(&set).on(plat));
    let plan = |g: &Graph, a| plan_mla(g, dev.clone(), a);
    let mut rng = Noise(20261130);
    for rows in [1u64, 12] {
        let g = mla_graph(32, 192, 576, 0, false, false);
        let p = plan(&g, (192, rows, "i", true, 0));
        assert_eq!(entry(&p), Some("32_512_int4"));
    }
    for &(h, w, r, sp, fl, mx8, base) in PARITY_CASES {
        let (g, pk, steps) = case_graph(h, w, fl);
        let p = plan(&g, (192, r, fl, true, sp));
        let bp = plan(&g, (192, r, fl, false, sp));
        assert_eq!((entry(&p), entry(&bp)), (Some(mx8), Some(base)));
        let (n, nh, nw) = (r as usize, h as usize, w as usize);
        let mut d = vec![0.25f32; nh];
        (d[0], d[1], d[2], d[3], d[nh - 1]) =
            (f32::NEG_INFINITY, -1.5, 2.0, 10.0, f32::NEG_INFINITY);
        let s = fl.contains('s').then(|| Tensor::f32(vec![nh], d));
        let wts = s.as_slice();
        let (mut run, mut brun) = (open(p, &set).unwrap(), open(bp, &set).unwrap());
        let mut store = Store::default();
        for s in wts {
            run.load(0, s.view()).unwrap();
            brun.load(0, s.view()).unwrap();
        }
        for st in 0..steps {
            let pos: Vec<u32> = (0..n as u32).map(|i| st as u32 * n as u32 + i).collect();
            let mut ins = mla_ins(n, nh, nw, 0.4, 0.4, &mut rng).to_vec();
            ins[3] = Tensor::u32(vec![n], pos.clone());
            if pk > 0 {
                let k = pk as usize;
                let mut idv = vec![999u32; n * k];
                let hole = |j: usize| (32..64).contains(&j) || (96..112).contains(&j);
                for (ri, &pv) in pos.iter().enumerate() {
                    for j in 0..k {
                        if !hole(j) && (j as u32) <= pv {
                            idv[ri * k + j] = (pv - j as u32) % (pv + 1);
                        }
                    }
                }
                ins.push(Tensor::u32(vec![n, k], idv));
            }
            let (gf, bf) = run_pair(run.as_mut(), brun.as_mut(), &ins);
            let wf = run_kept(&g, wts, &mut store, 0, &ins).unwrap()[0]
                .floats()
                .unwrap()
                .to_vec();
            if steps == 1 || st + 1 == steps {
                let (cos_wf, cos_bf, mad) = (
                    cosine_f32(&gf, &wf),
                    cosine_f32(&gf, &bf),
                    max_abs_diff(&gf, &bf),
                );
                assert!(
                    gf.iter().all(|v| v.is_finite())
                        && cos_wf > 0.990
                        && cos_bf > 0.999
                        && mad < 0.03,
                    "{mx8} {fl} st={st} cos_wf={cos_wf:.6} cos_bf={cos_bf:.6} mad={mad:.6}"
                );
            }
        }
    }
    // Check high-magnitude (1024) and tiny (1e-4) K/V range.
    for &(h, want) in &[(16u64, "int4_v512"), (32u64, "int4_32_v512")] {
        let g = mla_graph(h, 64, 576, 0, false, false);
        let p = plan(&g, (64, 16, "i", true, 1));
        let bp = plan(&g, (64, 16, "i", false, 1));
        assert_eq!(entry(&p), Some(want));
        let (mut run, mut brun) = (open(p, &set).unwrap(), open(bp, &set).unwrap());
        let mut hi = mla_ins(16, h as usize, 576, 0.0, 0.0, &mut rng);
        let kv = (0..16 * 576)
            .map(|i| if i % 576 < 512 { 1024.0 } else { 0.0 })
            .collect();
        hi[1] = Tensor::f32(vec![16, 1, 576], kv);
        let (gh, bh) = run_pair(run.as_mut(), brun.as_mut(), &hi);
        assert!(max_abs_diff(&gh, &bh) / 1024.0 < 0.035);
        for &(ka, qa) in &[(1024.0f32, 0.4 / 1024.0), (1e-4f32, 0.4f32)] {
            let ins = mla_ins(16, h as usize, 576, qa, ka, &mut rng);
            let (go, bo) = run_pair(run.as_mut(), brun.as_mut(), &ins);
            assert!(cosine_f32(&go, &bo) > 0.999);
        }
    }
}
