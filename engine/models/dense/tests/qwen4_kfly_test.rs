//! Qwen4 KFly melding parity, fusion, and adapter tests.

use std::collections::HashMap;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{Context, Hidden, Rows, Seqs, Vocab};
use tessera_graph::{Bf16, DType, Dim, PathSeg, TensorType, verify};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, named};
use tessera_lower::{Compute, Device, Limits, Pins, Platform, Settings, lower};
use tessera_models_core::Stack;
use tessera_models_dense::dflash::{self, TargetSpec};
use tessera_models_dense::qwen4_exp::{Config, KflyMeldConfig, KflyMeldMode, Moe, stepper};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff, weights};
use tessera_trace::{EntryKind, Model, Norm, Port, Role};

fn qwen4_kfly_cfg(with_kfly: bool, next_mix: bool) -> Config {
    let mut c = Config::tiny();
    c.stack = Stack::sized([64, 256, 2, 4, 64, 128], 2, 16);
    c.kv_heads = 2;
    c.rotary = 16;
    c.hc_rank = 32;
    c.shared_ffn = 128;
    c.ple = None;
    c.stack.taps = if next_mix { vec![3001, 3002] } else { vec![2] };
    if with_kfly {
        c.kfly_meld = Some(KflyMeldConfig {
            mode: KflyMeldMode::L3BijectiveK2,
            tap_layers: if next_mix { vec![0, 1] } else { vec![1] },
            head_lock: true,
            next_mix,
        });
    }
    c
}

fn walsh_matrix(n: usize) -> Vec<f32> {
    let s = (n as f64).sqrt().recip();
    (0..n * n)
        .map(|k| if ((k / n) & (k % n)).count_ones().is_multiple_of(2) { s } else { -s } as f32)
        .collect()
}

fn block_matmul(x: &[f32], mat: &[f32], blk: usize) -> Vec<f32> {
    x.chunks_exact(blk)
        .flat_map(|ch| {
            (0..blk).map(move |c| {
                ch.iter()
                    .enumerate()
                    .map(|(r, &v)| v * mat[r * blk + c])
                    .sum()
            })
        })
        .collect()
}

fn check_meld_parity(next_mix: bool, seed: u64) {
    let mut cfg_p = qwen4_kfly_cfg(false, next_mix);
    cfg_p.stack.taps.push(2002);
    let cfg_m = qwen4_kfly_cfg(true, next_mix);
    let (g_p, g_m) = (stepper::<Moe>(&cfg_p), stepper::<Moe>(&cfg_m));
    verify(&g_p).expect("plain verify");
    verify(&g_m).expect("meld verify");

    let w_p = weights(&g_p, &mut Noise(seed));
    let by_name: HashMap<String, &Tensor> = g_p
        .weights
        .iter()
        .enumerate()
        .map(|(i, w)| (PathSeg::dotted(&w.path), &w_p[i]))
        .collect();
    let (n_exp, hid) = (cfg_p.experts as usize, cfg_p.stack.hidden as usize);
    let n_taps = if next_mix { 2 } else { 1 };
    let head_s: Vec<f32> = (0..hid)
        .map(|i| if i.is_multiple_of(3) { -1.0 } else { 1.0 })
        .collect();
    let h128 = walsh_matrix(128);
    let taps_w: Vec<_> = (0..n_taps)
        .map(|salt| {
            let in_s: Vec<f32> = (0..hid)
                .map(|i| {
                    if (i + salt).is_multiple_of(5) {
                        -1.0
                    } else {
                        1.0
                    }
                })
                .collect();
            let sw: Vec<f32> = (0..n_exp)
                .map(|e| {
                    if (e + salt).is_multiple_of(2) {
                        0.0
                    } else {
                        1.0
                    }
                })
                .collect();
            let sg: Vec<f32> = (0..n_exp)
                .flat_map(|e| {
                    let b = if (e + salt).is_multiple_of(2) {
                        1.0f32
                    } else {
                        -1.0f32
                    };
                    (0..hid).map(move |d| if (d + salt).is_multiple_of(7) { -b } else { b })
                })
                .collect();
            (in_s, sw, sg)
        })
        .collect();

    let w_m: Vec<Tensor> = g_m
        .weights
        .iter()
        .map(|w| match PathSeg::dotted(&w.path).as_str() {
            "head" => {
                let orig = by_name["head"];
                let sh = orig.shape.to_vec();
                let mut v = orig.floats().unwrap().to_vec();
                for r in 0..sh[0] {
                    for c in 0..hid {
                        v[r * hid + c] *= head_s[c];
                    }
                }
                Tensor::f32(sh, v)
            }
            "kfly.h128" => Tensor::f32(vec![128, 128], h128.clone()),
            "kfly.head_signs" => Tensor::f32(vec![hid], head_s.clone()),
            s if s.starts_with("kfly.tap.") => {
                let p: Vec<&str> = s.split('.').collect();
                let ti: usize = p[2].parse().unwrap();
                match p[3] {
                    "in_signs" => Tensor::f32(vec![hid], taps_w[ti].0.clone()),
                    "swap_table" => Tensor::f32(vec![n_exp, 1], taps_w[ti].1.clone()),
                    _ => Tensor::f32(vec![n_exp, hid], taps_w[ti].2.clone()),
                }
            }
            other => by_name[other].clone(),
        })
        .collect();

    let ins = [
        Tensor::u32(vec![4], vec![3, 17, 29, 41]),
        Tensor::u32(vec![4], vec![0, 1, 2, 3]),
        Tensor::u32(vec![4], vec![0, 0, 0, 0]),
    ];
    let out_p = run_kept(&g_p, &w_p, &mut Store::default(), 0, &ins).expect("plain");
    let out_m = run_kept(&g_m, &w_m, &mut Store::default(), 0, &ins).expect("meld");
    assert!(max_abs_diff(out_p[1].floats().unwrap(), out_m[1].floats().unwrap()) < 1e-5);

    let (tp, tm, half, w_row) = (
        out_p[2].floats().unwrap(),
        out_m[2].floats().unwrap(),
        hid / 2,
        n_taps * hid + 1,
    );
    let mut max_td = 0.0f32;
    for row in 0..4 {
        let e = tp[row * w_row + n_taps * hid].round() as usize;
        for (ti, (in_s, sw_t, sg_t)) in taps_w.iter().enumerate() {
            let base = row * w_row + ti * hid;
            let sc: Vec<f32> = tp[base..base + hid]
                .iter()
                .zip(in_s)
                .map(|(a, b)| a * b)
                .collect();
            let xh = block_matmul(&sc, &h128, 128);
            for d in 0..hid {
                let sw = if d < half { xh[d + half] } else { xh[d - half] };
                let exp_v = (xh[d] + (sw - xh[d]) * sw_t[e]) * sg_t[e * hid + d];
                max_td = max_td.max((tm[row * n_taps * hid + ti * hid + d] - exp_v).abs());
            }
        }
    }
    assert!(max_td < 1e-4, "melded tap mismatch: {max_td}");
}

#[test]
fn qwen4_kfly_taps_parity() {
    check_meld_parity(false, 42);
    check_meld_parity(true, 77);
}

#[test]
fn qwen4_kfly_cuda_fusion() {
    let mut gpu = Platform::assumed(Limits::assumed());
    gpu.backend = "cuda".into();
    let dev = Device::stored(gpu, &Settings::default())
        .unwrap()
        .pinned(Pins::default().kept(FP8_FORM).activations(BF16_FORM));
    let sizes = [(Seqs, 1u64), (Rows, 16u64), (Context, 64u64)];
    let cnt =
        |p: &tessera_lower::Plan, n: &str| p.steps.iter().filter(|s| s.kernel.name() == n).count();
    for (next_mix, want_melds) in [(false, 1), (true, 2)] {
        let p_s = lower(
            &stepper::<Moe>(&qwen4_kfly_cfg(false, next_mix)),
            0,
            &sizes,
            &dev,
        )
        .unwrap();
        let p_m = lower(
            &stepper::<Moe>(&qwen4_kfly_cfg(true, next_mix)),
            0,
            &sizes,
            &dev,
        )
        .unwrap();
        assert_eq!(cnt(&p_m, "cuda_moe_route"), cnt(&p_s, "cuda_moe_route"));
        assert_eq!(cnt(&p_m, "cuda_kfly_meld"), want_melds);
        assert_eq!(cnt(&p_m, "cuda_topk_small"), cnt(&p_s, "cuda_topk_small"));
    }
}

#[test]
fn dflash_kfly_adapter() {
    let spec = TargetSpec {
        vocab: 64,
        hidden: 128,
        layers: 4,
        tied: false,
    };
    for norm_up in [false, true] {
        let mut c = dflash::Config::toy(&spec, 4, 0, 1, 16);
        c.kfly_tap_ffn = Some(128);
        c.kfly_ad_norm_up = norm_up;
        let g = dflash::stepper::<Norm>(&c);
        verify(&g).expect("dflash kfly_tap_adapter verify");
        assert!(
            g.weights
                .iter()
                .any(|w| PathSeg::dotted(&w.path) == "kfly_ad.tap.0.gate")
        );
    }
}

#[test]
fn dflash_bridge_int4_head() {
    let int4 = named("int4_g32").unwrap();
    let spec = TargetSpec {
        vocab: 248_320,
        hidden: 2048,
        layers: 4,
        tied: false,
    };
    let pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM)
        .pin("head", int4);
    for arch in ["sm_120", "sm_121"] {
        let dev = Device::default()
            .on(Platform::preset("cuda", arch).unwrap())
            .pinned(pins.clone())
            .with_compute(tessera_lower::Compute::Bf16);
        for block in [8u64, 12, 16] {
            for top_k in [4u64, 8, 16] {
                let mut c = dflash::Config::toy(&spec, block, 0, 1, 64);
                c.bridge = Some(dflash::BridgeConfig {
                    code_size: 256,
                    rank: 256,
                    top_k,
                    eps: 1e-6,
                });
                let g = dflash::stepper::<Norm>(&c);
                let plan = lower(
                    &g,
                    0,
                    &[
                        (tessera_graph::DimName::Picks, 1),
                        (Rows, block),
                        (Seqs, 1),
                        (Context, 64),
                    ],
                    &dev,
                )
                .unwrap();
                assert!(
                    plan.steps
                        .iter()
                        .any(|s| s.kernel.name() == "cuda_dflash_gather_dot"),
                    "{arch} B={block} K={top_k}: missing fused cuda_dflash_gather_dot"
                );
                assert!(
                    plan.steps
                        .iter()
                        .all(|s| !s.kernel.name().contains("gather_x4_int4_g32")),
                    "{arch} B={block} K={top_k}: unexpected int4_g32 gather fallback"
                );
            }
        }
    }

    // Real CUDA parity across k=32, k=96 (non-128), and k=2048.
    let cudas: Vec<_> = runs()
        .into_iter()
        .filter(|s| s.gpu() == Some(Backend::Cuda))
        .collect();
    if cudas.is_empty() {
        return;
    }
    let mut rng = Noise(271828);
    let gd = |pn: u64, k: u64, h: u64, v: u64, dt: DType| {
        let de =
            |d: &[u64]| -> Vec<tessera_graph::DimExpr> { d.iter().map(|&x| x.into()).collect() };
        let pt = |d: &[u64], t| Port {
            role: Role::Tokens,
            ty: TensorType::new(de(d), t),
        };
        let m = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, h)]);
        let [x, c] = m.entry(
            EntryKind::Forward,
            [pt(&[pn, k, h], dt), pt(&[pn * k], DType::U32)],
        );
        let head = m.weight(
            &[PathSeg::Field("head".into())],
            TensorType::new(de(&[v, h]), dt),
        );
        let w = head.gather(&c).reshape(de(&[pn, k, h]));
        m.finish([(Role::Logits, &x.matmul_rows(&w))])
    };
    for (pn, k, h, v) in [(6u64, 4u64, 32u64, 12u64), (4, 8, 96, 16), (2, 4, 2048, 24)] {
        let mut cv: Vec<u32> = (0..(pn * k) as u32).map(|i| i % v as u32).collect();
        cv[3] = v as u32 + 55;
        let cd = Tensor::u32(vec![(pn * k) as usize], cv);
        let rw: Vec<f32> = (0..(v * h) as usize).map(|_| rng.draw() * 0.5).collect();
        let rx: Vec<f32> = (0..(pn * k * h) as usize)
            .map(|_| rng.draw() * 0.5)
            .collect();
        let (ws, xs) = (
            vec![v as usize, h as usize],
            vec![pn as usize, k as usize, h as usize],
        );
        let xf = Tensor::f32(xs.clone(), rx.clone());
        let want = run(
            &gd(pn, k, h, v, DType::F32),
            &[Tensor::f32(ws.clone(), int4.roundtrip(&rw))],
            0,
            &[xf.clone(), cd.clone()],
        )
        .unwrap()[0]
            .floats()
            .unwrap()
            .to_vec();
        let w_in = Tensor::f32(ws, rw);
        let xb: Vec<u8> = rx
            .iter()
            .flat_map(|&val| Bf16::from(val).0.to_le_bytes())
            .collect();
        let xbf = Tensor::from_bytes(xs, DType::Bf16, &xb);
        for (dt, act, rt, ut) in [
            (DType::F32, F32_FORM as &'static dyn Load, 1e-4f32, 1e-5f32),
            (DType::Bf16, BF16_FORM, 8e-2f32, 4e-2f32),
        ] {
            let g = gd(pn, k, h, v, dt);
            let p_i4 = Pins::all(act)
                .activations(act)
                .outputs(act)
                .pin("head", int4);
            let x_in = if dt == DType::Bf16 {
                xbf.clone()
            } else {
                xf.clone()
            };
            for cfg in &cudas {
                let d = Device::guess(cfg)
                    .pinned(p_i4.clone())
                    .with_compute(Compute::Bf16);
                let fp = lower(&g, 0, &[], &d).unwrap();
                let up = lower(&g, 0, &[], &d.clone().without("cuda_dflash_gather_dot")).unwrap();
                assert_eq!(
                    (fp.steps.len(), fp.steps[0].kernel.name()),
                    (1, "cuda_dflash_gather_dot")
                );
                let eval = |p| {
                    let mut r = open(p, cfg).unwrap();
                    r.load(0, w_in.view()).unwrap();
                    r.run(&[x_in.view(), cd.view()]).unwrap()[0]
                        .view()
                        .to_f32()
                        .unwrap()
                };
                let (got, base) = (eval(fp), eval(up));
                let (dr, du) = (max_abs_diff(&got, &want), max_abs_diff(&got, &base));
                assert!(
                    got.iter().all(|val| val.is_finite()) && dr <= rt && du <= ut,
                    "int4_g32 gather_dot {dt:?} h={h}: dr={dr} (<= {rt}), du={du} (<= {ut})"
                );
            }
        }
    }
}
