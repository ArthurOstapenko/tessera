//! Lowering and CUDA parity tests for int8 group matmuls.

use std::slice::from_ref;
use tessera_cuda_int8 as _;
use tessera_cuda_linear as _;
use tessera_cuda_mx4 as _;
use tessera_device_linear as _;
use tessera_graph::{DType, Dim, DimName::Rows, Graph, Op};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{ActDtype, BF16_FORM, named};
use tessera_lower::{Compute, Device, Limits, Pins, Platform, Settings, Shape, lower};
use tessera_rule_cases::testing::cuda::{cuda_settings, find_step, gpu_out, opt_bf16_x};
use tessera_rule_cases::testing::cuda::{step_entry, step_text};
use tessera_rule_cases::testing::has_step;
use tessera_testkit::{Noise, graphs::linear, max_abs_diff};

fn graph(k: usize, n: usize, bf16: bool) -> Graph {
    let g = linear(&[Dim::bounded(Rows, 4096)], k as u64, n as u64);
    opt_bf16_x(g, bf16)
}

fn served(n: &str, g: usize, r: usize, k: usize) -> bool {
    (r <= 8 && k.is_multiple_of(g)) || (r > 8 && n != "int8_g128" && k.is_multiple_of(g))
}

fn check(set: &Settings, rng: &mut Noise, k: usize, n: usize, name: &str, g: usize, a8: bool) {
    let form = named(name).unwrap();
    let wv: Vec<f32> = (0..n * k).map(|_| rng.draw() * 0.05).collect();
    let w = Tensor::f32(vec![n, k], form.roundtrip(&wv));
    let cases: &[(usize, bool)] = if a8 {
        &[
            (24, false),
            (48, true),
            (64, true),
            (100, true),
            (200, false),
            (400, false),
        ]
    } else {
        &[
            (1, false),
            (3, true),
            (8, false),
            (12, true),
            (24, false),
            (48, true),
            (64, true),
            (70, false),
            (130, true),
        ]
    };
    for &(r, bf16) in cases {
        // At 200 rows, blocks of x jump in scale.
        let step = |i: usize| [1.0, 1e-9, 0.0, 1e-3][i % k / 128 % 4];
        let xr: Vec<f32> = (0..r * k)
            .map(|i| rng.draw() * if r == 200 { step(i) } else { 1.0 })
            .collect();
        let x = Tensor::f32(vec![r, k], BF16_FORM.roundtrip(&xr));
        let want = run(&graph(k, n, false), from_ref(&w), 0, from_ref(&x)).unwrap();
        let mut pins = Pins::default().pin("w", form);
        if a8 {
            pins.act_dtypes.dense = ActDtype::Int8;
        }
        if bf16 {
            pins = pins.activations(BF16_FORM).outputs(BF16_FORM);
        }
        let ours = served(name, g, r, k);
        // Other rules keep f32 x exact.
        let compute = if ours { Compute::Bf16 } else { Compute::Exact };
        let dev = Device::guess(set).pinned(pins).with_compute(compute);
        let plan = lower(&graph(k, n, bf16), 0, &[(Rows, r as u64)], &dev).unwrap();
        let hit = plan.steps.iter().any(|s| s.rule == "cuda_int8_g");
        let narrow = ours && r <= 8 && n < 16 * dev.platform.units as usize;
        assert!(hit == ours || narrow, "{name} r={r}");
        if a8 {
            assert!(has_step(&plan, "cuda_int8_g_prep_a8"));
        }
        let xin = match bf16 {
            true => Tensor::from_bytes(vec![r, k], DType::Bf16, &BF16_FORM.pack(&xr)),
            false => x,
        };
        let got = gpu_out(plan, set, &[&w], &[xin]);
        let ref_v = want[0].floats().unwrap();
        let diff = max_abs_diff(ref_v, &got);
        let limit = if a8 {
            0.12
        } else {
            [2e-3, 0.05][bf16 as usize]
        };
        assert!(diff <= limit, "{name} a8={a8} r={r} diff={diff:.4}");
    }
}

#[test]
fn int8_g_parity() {
    let forms = ["int8_g16", "q8_0", "int8_g64", "int8_g128"];
    let mut lim = Limits::assumed();
    (lim.group_bytes, lim.dynamic_group_bytes) = (48 << 10, 99 << 10);
    let mut plat = Platform::host(lim);
    (plat.backend, plat.arch, plat.name) = ("cuda".into(), "sm_121a".into(), "NVIDIA GB10".into());
    (plat.units, plat.bandwidth) = (48, 273e9);
    for (fi, name) in forms.into_iter().enumerate() {
        let pins = Pins::default().pin("w", named(name).unwrap());
        let dev = Device::default()
            .on(plat.clone())
            .pinned(pins)
            .with_compute(Compute::Bf16);
        for r in [1u64, 3, 5, 8, 64, 2048] {
            let p = lower(&graph(2048, 512, false), 0, &[(Rows, r)], &dev).unwrap();
            let hit = p.steps.iter().any(|s| s.rule == "cuda_int8_g");
            let ok = served(name, 16 << fi, r as usize, 2048);
            assert_eq!(hit, ok, "{name} r={r}");
        }
    }
    let mut p121 = plat.clone();
    p121.arch = "sm_121".into();
    let q8_dev = |cs: Option<u64>| {
        let pins = Pins::default().pin("w", named("q8_0").unwrap());
        let mut dev = Device::default()
            .on(p121.clone())
            .pinned(pins)
            .with_compute(Compute::Bf16);
        if let Some(v) = cs {
            dev.knobs.set("cuda_int8_g:small_stream", v).unwrap();
        }
        dev
    };
    for (k, cs, want) in [
        (2048usize, None, Some("#define I8G_SM_CS 2")),
        (896, None, Some("#define I8G_SM_CS 1")),
        (736, None, None),
        (2048, Some(0), None),
    ] {
        let p = lower(&graph(k, 512, false), 0, &[(Rows, 12)], &q8_dev(cs)).unwrap();
        let src = step_text(find_step(&p, "cuda_int8_g"));
        match want {
            Some(def) => assert!(src.contains(def), "k={k} cs={cs:?}"),
            None => assert!(
                !src.contains("#define I8G_SM_CS 1") && !src.contains("#define I8G_SM_CS 2"),
                "k={k} cs={cs:?}"
            ),
        }
    }
    let cases: &[(u64, usize, &str, &str)] = &[
        (1, 3072, "tessera_i8g_mv_r1", "#define I8G_MV_STREAM 1"),
        (7, 3072, "tessera_i8g_sm16", "#define I8G_SM_WARPS 2"),
        (7, 7168, "tessera_i8g_sm16", "#define I8G_SM_WARPS 4"),
        (48, 7168, "tessera_i8g_sm48", "#define I8G_SW 8"),
        (12, 7168, "tessera_i8g_sm16", "#define I8G_PREFETCH 2"),
        (12, 7168, "tessera_i8g_sm16", "#define I8G_EARLY 1"),
        (64, 7168, "tessera_i8g_sm64", "#define I8G_SM_BLK 2"),
        (64, 3072, "tessera_i8g_sm64_sk", "#define I8G_SM_CS 1"),
        (512, 3072, "tessera_i8g_mm", "#define I8G_SW 4"),
        (512, 3072, "tessera_i8g_mm", "#define I8G_MM_BLK 2"),
    ];
    for &(r, n, entry, def) in cases {
        let p = lower(&graph(3072, n, false), 0, &[(Rows, r)], &q8_dev(None)).unwrap();
        let step = find_step(&p, "cuda_int8_g");
        let src = step_text(step);
        assert_eq!(step_entry(step), entry, "r={r} n={n}");
        assert!(src.contains(def), "r={r} n={n} missing {def}");
        if entry == "tessera_i8g_mm" {
            assert_eq!(step.kernel.needs().dynamic_shared, 43_008);
        }
    }
    check_a8_lower(&p121);
    check_picks(&p121);
    let Some(set) = cuda_settings() else {
        return;
    };
    let mut rng = Noise(0);
    for (k, n) in [(2048, 3072), (1152, 132)] {
        for (fi, name) in forms.into_iter().enumerate() {
            check(&set, &mut rng, k, n, name, 16 << fi, false);
        }
    }
    check(&set, &mut rng, 736, 704, "q8_0", 32, false);
    check(&set, &mut rng, 2432, 7168, "q8_0", 32, false);
}

#[test]
fn int8_a8_parity() {
    let Some(set) = cuda_settings() else {
        return;
    };
    let mut rng = Noise(1);
    for (name, g, k, n) in [
        ("q8_0", 32, 2048, 256),
        ("q8_0", 32, 2048, 512),
        ("q8_0", 32, 2048, 3072),
        ("q8_0", 32, 736, 704),
        ("q8_0", 32, 2432, 7168),
        ("q8_0", 32, 512, 7172),
        ("int8_g64", 64, 2048, 3072),
        ("int8_g64", 64, 1152, 132),
    ] {
        check(&set, &mut rng, k, n, name, g, true);
    }
}

/// Tile, splits, width, and discard per shape on Blackwell chips.
fn check_picks(plat: &Platform) {
    let mut pins = Pins::default();
    pins.act_dtypes.dense = ActDtype::Int8;
    let pins = pins.activations(BF16_FORM).outputs(BF16_FORM);
    // Group 64 cannot stream, so its splits differ.
    let whole = [
        (true, [64, 1024, 4096], "sm64_sk", [16 * 6, 1, 256], true),
        (false, [64, 1024, 4096], "sm64_sk", [16 * 8, 1, 256], false),
        (false, [128, 1024, 4096], "sm64_sk", [16 * 8, 2, 256], false),
        (false, [512, 1024, 4096], "sm64_sk", [16 * 2, 8, 256], true),
        (false, [256, 4096, 1024], "sm64", [64, 4, 256], false),
    ];
    let streamed = [
        (true, [12, 256, 8192], "sm16_sk", [8 * 6, 1, 128], true),
        (true, [12, 2048, 2048], "sm16_sk", [32 * 3, 1, 256], true),
        (true, [12, 8192, 2048], "sm16", [128, 1, 256], false),
        (true, [48, 256, 8192], "sm48_sk", [8 * 6, 1, 128], true),
        (true, [64, 2048, 4096], "sm64_sk", [32 * 3, 1, 256], true),
        (true, [64, 512, 2048], "sm64_sk", [16 * 3, 1, 128], true),
        (true, [128, 256, 8192], "sm64_sk", [8 * 6, 2, 128], true),
        (true, [128, 512, 2048], "sm64_sk", [16 * 3, 2, 128], true),
        (true, [192, 256, 8192], "sm64_sk", [4 * 8, 3, 256], true),
        (true, [512, 256, 8192], "ahead_sk", [2 * 6, 4, 256], true),
        (true, [128, 2048, 2048], "ahead_sk", [16 * 3, 1, 256], true),
        (true, [100, 3072, 2048], "ahead_sk", [24 * 2, 1, 256], true),
        (true, [512, 2048, 2048], "ahead", [16, 4, 256], false),
        (false, [12, 256, 8192], "sm16_sk", [8 * 16, 1, 128], false),
        (false, [12, 2048, 2048], "sm16_sk", [32 * 8, 1, 256], false),
        (false, [12, 248320, 2048], "sm16", [3880, 1, 256], false),
        (false, [64, 2048, 4096], "sm64_sk", [32 * 4, 1, 256], true),
        (false, [128, 640, 2048], "sm64_sk", [20 * 4, 2, 128], true),
        (false, [256, 2048, 2048], "sm64", [32, 4, 256], false),
        (false, [256, 3072, 2048], "ahead_sk", [24 * 3, 2, 256], true),
        (false, [1024, 2048, 2048], "ahead", [16, 8, 256], false),
        (false, [72, 8192, 2048], "ahead_sk", [64 * 2, 1, 256], true),
        (
            false,
            [2048, 256, 8192],
            "ahead_sk",
            [2 * 5, 16, 256],
            false,
        ),
        (false, [4096, 256, 8192], "ahead_sk", [2 * 2, 32, 256], true),
    ];
    let cases = (streamed.into_iter().map(|c| ("q8_0", c)))
        .chain(whole.into_iter().map(|c| ("int8_g64", c)));
    for (form, (spark, [m, n, k], tile, [across, down, threads], drops)) in cases {
        let mut p = plat.clone();
        if !spark {
            (p.arch, p.units) = ("sm_120".into(), 188);
        }
        let dev = Device::default()
            .on(p)
            .pinned(pins.clone().pin("w", named(form).unwrap()))
            .with_compute(Compute::Bf16);
        let p = lower(&graph(k, n, true), 0, &[(Rows, m as u64)], &dev).unwrap();
        let step = find_step(&p, "cuda_int8_g");
        let at = format!("spark={spark} {form} {m}x{n}x{k}");
        let src = step_text(step);
        assert_eq!(src.contains("#define I8G_DISCARD 1"), drops, "{at}");
        assert_eq!(step_entry(step), format!("tessera_i8g_{tile}"), "{at}");
        let grid = Shape::grid((across, down), threads);
        assert_eq!(step.kernel.shape(), Some(grid), "{at}");
    }
}

fn check_a8_lower(plat: &Platform) {
    let pin = |name: &str, x_bf16: bool, y_bf16: bool| {
        let mut p = Pins::default().pin("w", named(name).unwrap());
        if x_bf16 {
            p = p.activations(BF16_FORM);
        }
        if y_bf16 {
            p = p.outputs(BF16_FORM);
        }
        p.act_dtypes.dense = ActDtype::Int8;
        p
    };
    // A8 lowering matrix.
    for (name, [m, n, k], [xb, yb, ex, sm120], [wr, wa], es, blk) in [
        (
            "q8_0",
            [12usize, 512, 2048],
            [1u8, 1, 0, 0],
            [1u8, 0],
            "",
            0u8,
        ),
        ("q8_0", [24, 2048, 2048], [1, 1, 0, 0], [1, 1], "sm32_sk", 3),
        ("q8_0", [24, 2048, 736], [1, 1, 0, 0], [1, 1], "sm32_sk", 2),
        ("q8_0", [48, 2048, 2048], [1, 1, 0, 0], [1, 1], "sm64_sk", 2),
        (
            "q8_0",
            [512, 512, 2048],
            [1, 1, 0, 0],
            [1, 1],
            "ahead_sk",
            0,
        ),
        ("q8_0", [512, 512, 2176], [1, 1, 0, 0], [1, 1], "mm", 0),
        ("int8_g64", [64, 512, 2048], [1, 1, 0, 0], [1, 1], "", 0),
        ("int8_g16", [512, 512, 2048], [1, 1, 0, 0], [1, 0], "", 0),
        ("int8_g128", [512, 512, 2048], [1, 1, 0, 0], [0, 0], "", 0),
        ("q8_0", [1024, 256, 8192], [1, 1, 0, 0], [1, 0], "", 0),
        ("q8_0", [1024, 256, 1024], [1, 1, 0, 0], [1, 0], "mm", 0),
        ("q8_0", [64, 16, 1024], [1, 1, 0, 0], [1, 0], "sm64_sk", 0),
        (
            "q8_0",
            [1024, 256, 8192],
            [1, 1, 0, 1],
            [1, 1],
            "ahead_sk",
            0,
        ),
        ("q8_0", [1024, 8192, 256], [1, 1, 0, 0], [1, 0], "", 0),
        ("q8_0", [512, 512, 2048], [1, 0, 0, 0], [1, 0], "", 0),
        ("q8_0", [1024, 256, 8192], [0, 0, 1, 0], [0, 0], "", 0),
        ("q8_0", [1024, 256, 1024], [0, 0, 1, 0], [0, 0], "", 0),
        ("q8_0", [1024, 8192, 256], [0, 0, 1, 0], [0, 0], "", 0),
        ("q8_0", [512, 512, 2048], [0, 0, 1, 0], [1, 1], "", 0),
    ] {
        let mut p = plat.clone();
        if sm120 != 0 {
            p.arch = "sm_120".into();
        }
        let dev = Device::default()
            .on(p)
            .pinned(pin(name, xb != 0, yb != 0))
            .with_compute([Compute::Bf16, Compute::Exact][ex as usize]);
        let p = lower(&graph(k, n, xb != 0), 0, &[(Rows, m as u64)], &dev).unwrap();
        let has_rule = p.steps.iter().any(|s| s.rule == "cuda_int8_g");
        let has_a8 = has_step(&p, "cuda_int8_g_prep_a8");
        assert_eq!((has_rule, has_a8), (wr != 0, wa != 0), "{name} {m}x{n}x{k}");
        if wa != 0 || !es.is_empty() {
            let s = find_step(&p, "cuda_int8_g");
            let (entry, src) = (step_entry(s), step_text(s));
            assert_eq!(src.contains("#define I8G_A8 1"), wa != 0);
            assert!(entry.ends_with(es), "{name} {m}x{n}x{k}: {entry}");
            if entry == "tessera_i8g_mm" && sm120 == 0 {
                let want_mm2 = wa == 0 && m.div_ceil(128) * n.div_ceil(128) > plat.units;
                assert_eq!(
                    src.contains("#define I8G_MM_BLK 2"),
                    want_mm2,
                    "{name} {m}x{n}x{k}"
                );
                if want_mm2 {
                    assert!(s.kernel.needs().dynamic_shared <= 49_152);
                }
            }
            if blk != 0 {
                assert!(src.contains(&format!("#define I8G_SM_BLK {blk}")));
            }
        }
    }
    let mut g = graph(2048, 512, true);
    g.weights.push(g.weights[0].clone());
    let find = |f: fn(&Op) -> bool| g.nodes.iter().find(|u| f(&u.op)).unwrap().clone();
    let (mut w1, mut mm1) = (
        find(|o| matches!(o, Op::Weight(_))),
        find(|o| matches!(o, Op::Matmul)),
    );
    w1.op = Op::Weight(1);
    mm1.args[1] = tessera_graph::NodeId(g.nodes.len() as u32);
    g.nodes.push(w1);
    let mut out1 = g.entries[0].outputs[0].clone();
    out1.node = tessera_graph::NodeId(g.nodes.len() as u32);
    g.nodes.push(mm1);
    g.entries[0].outputs.push(out1);
    let dev = Device::default()
        .on(plat.clone())
        .pinned(pin("q8_0", true, true))
        .with_compute(Compute::Bf16);
    let p = lower(&g, 0, &[(Rows, 512)], &dev).unwrap();
    let count = |n| p.steps.iter().filter(|s| s.kernel.name() == n).count();
    assert_eq!((count("cuda_int8_g_prep_a8"), count("cuda_int8_g")), (1, 2));
}

/// 4-op HyperConn strips into L2 chunks with hoisted unpack.
#[test]
fn hc_l2_strip() {
    use tessera_cuda_kernels as _;
    use tessera_run::open;
    use tessera_testkit::{cosine_f32, graphs::hc_strip_graph};
    let (h, rk, pni) = (2048u64, 256u64, "cuda_hc_post_norm_inject");
    let (i8k, umk) = ("cuda_int8_g", "cuda_hc_up_mix");
    let (k, q8) = (4 * h as usize, named("q8_0").unwrap());
    let g = hc_strip_graph(h, rk);
    let mut pins = Pins::default().activations(BF16_FORM).outputs(BF16_FORM);
    pins = pins.pin("w_inj", BF16_FORM).pin("w_dn", q8).pin("w_up", q8);
    pins.act_dtypes.dense = ActDtype::Int8;
    let mut lim = Limits::assumed();
    (lim.group_bytes, lim.dynamic_group_bytes) = (48 << 10, 99 << 10);
    let mut plat = Platform::host(lim);
    (plat.backend, plat.arch, plat.name) = ("cuda".into(), "sm_121".into(), "NVIDIA GB10".into());
    (plat.units, plat.bandwidth) = (48, 273e9);
    let dev = Device::default().on(plat).pinned(pins.clone());
    let dev = dev.with_compute(Compute::Bf16);
    let low = |r, d: &Device| lower(&g, 0, &[(Rows, r)], d).unwrap();
    let cnt = |p: &tessera_lower::Plan, n| p.steps.iter().filter(|s| s.kernel.name() == n).count();
    let quad = |p: &_| [pni, i8k, "cuda_hc_up_mix_unpack", umk].map(|n| cnt(p, n));
    let ent = |p, k| step_entry(find_step(p, k));
    let has = |p, k, ds: &[&str]| ds.iter().all(|d| step_text(find_step(p, k)).contains(d));
    let ps = low(4096, &dev);
    assert_eq!(quad(&ps), [8, 8, 1, 8]);
    assert_eq!(cnt(&ps, "cuda_int8_g_prep_a8"), 0);
    let pd = ["HCP_SKIP_HN 1", "HCP_WRITE_INV_RMS 1", "HCP_CUDA_NT_HYP 0"];
    assert!(has(&ps, pni, &pd) && has(&ps, pni, &["HCP_NORM_THREADS 256"]));
    assert_eq!(ent(&ps, i8k), "tessera_i8g_ahead_part");
    assert_eq!(ent(&ps, umk), "cuda_hc_up_mix_tile_rn");
    assert!(has(&ps, i8k, &["I8G_AHEAD_PART 1", "I8G_DISCARD 1"]));
    let ud = ["HCM_RECOMPUTE_HN 1", "HCM_HN_CACHE 0", "HCM_UNPACK 0"];
    assert!(has(&ps, umk, &ud));
    for r in [1920, 1792] {
        assert_eq!(quad(&low(r, &dev)), [3, 3, 1, 3]);
    }
    let mut d0 = dev.clone();
    d0.knobs.set("l2_strip:budget_mib", 0).unwrap();
    let pb = low(4096, &d0.clone().without(umk));
    assert!(!has(&pb, pni, &["HCP_SKIP_HN 1"]) && !has(&pb, pni, &["HCP_WRITE_INV_RMS 1"]));
    let pf = low(4096, &d0);
    assert_eq!(quad(&pf), [1, 1, 1, 1]);
    assert_eq!(ent(&pf, i8k), "tessera_i8g_ahead");
    assert_eq!(ent(&pf, umk), "cuda_hc_up_mix_tile_rn");
    assert!(has(&pf, pni, &["HCP_WRITE_INV_RMS 1"]));
    let Some(s) = cuda_settings() else { return };
    let ldev = Device::guess(&s).pinned(pins).with_compute(Compute::Bf16);
    if !ldev.platform.arch.starts_with("sm_121") {
        return;
    }
    let mut l0 = ldev.clone();
    l0.knobs.set("l2_strip:budget_mib", 0).unwrap();
    let lp = [&ldev, &l0, &l0.clone().without(umk)].map(|d| low(4096, d));
    assert_eq!((cnt(&lp[0], pni), cnt(&lp[1], pni)), (8, 1));
    let mut rng = Noise(2026_0401);
    let draw = |n, sc: f32, r: &mut Noise| (0..n).map(|_| r.draw() * sc).collect::<Vec<_>>();
    let bf = |sh: &[usize], sc, r: &mut _| {
        let b = BF16_FORM.pack(&draw(sh.iter().product(), sc, r));
        Tensor::from_bytes(sh.into(), DType::Bf16, &b)
    };
    let q8t = |m, n, r: &mut Noise| Tensor::f32(vec![m, n], q8.roundtrip(&draw(m * n, 0.05, r)));
    let (ru, hu) = (rk as usize, h as usize);
    let w0 = bf(&[4, k], 0.05, &mut rng);
    let (w1, w2) = (q8t(ru, k, &mut rng), q8t(k, ru, &mut rng));
    let ws = [w0, w1, w2];
    let ins = [
        bf(&[4096, 4, hu], 0.5, &mut rng),
        bf(&[4096, hu], 0.5, &mut rng),
        bf(&[4096, 4], 0.5, &mut rng),
        bf(&[k], 0.25, &mut rng),
    ];
    let iv: Vec<_> = ins.iter().map(Tensor::view).collect();
    let run_p = |plan| {
        let mut rt = open(plan, &s).unwrap();
        for (i, w) in ws.iter().enumerate() {
            rt.load(i as u32, w.view()).unwrap();
        }
        rt.run(&iv).unwrap()
    };
    let [os, of, ob] = lp.map(run_p);
    let ok = |x: &[f32], y: &[f32], t| max_abs_diff(x, y) <= t && cosine_f32(x, y) >= 0.9999;
    for (idx, tol) in [(0usize, 0.0f32), (2, 0.0), (1, 0.05)] {
        let [a, b, c] = [&os[idx], &of[idx], &ob[idx]].map(|t| t.view().to_f32().unwrap());
        let fin = a.iter().all(|v| v.is_finite());
        assert!(fin && ok(&a, &b, tol) && ok(&b, &c, tol), "out {idx}");
    }
}
