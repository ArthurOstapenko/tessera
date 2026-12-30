//! Lowering and parity tests for wide BF16 `tensor_mm_metal`.

mod common;

use common::*;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Backend, Compute, Device, Pins, Plan, Platform, lower};
use tessera_metal_linear as _;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::Graph;

const TMM: &str = "tensor_mm_metal";

fn low(g: &Graph, m: u64, d: &Device) -> Plan {
    lower(g, 0, &[(Rows, m)], d).unwrap()
}

fn bf16_dev(p: Platform) -> Device {
    Device::guess(&host())
        .on(p)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16)
}

fn check_out(got: &Tensor, want: &Tensor, rf: &Tensor, tag: &str) {
    let g = got.floats().unwrap();
    let r = rf.floats().unwrap();
    let scale = r.iter().fold(1.0f32, |a, v| a.max(v.abs()));
    let mad = max_abs_diff(g, r);
    assert_cos(g, want.floats().unwrap(), 0.9995, tag);
    assert!(mad <= 0.03 * scale, "{tag}: mad={mad:.3e} s={scale:.3e}");
}

#[test]
fn g17d_head_lowering() {
    let mut m5 = m5_max();
    m5.limits.msl_bfloat = true;
    let g17d = Platform {
        arch: "applegpu_g17d".into(),
        name: "Apple M5 Ultra".into(),
        units: 80,
        bandwidth: 1228e9,
        ..m5.clone()
    };
    let (dev, g) = (bf16_dev(g17d), dense(5120, 129_280, 0));
    let tk = |kv: &str| tuned(&dev, &[format!("{TMM}:{kv}")]);

    // Below min_rows=29 on g17d head stays off tensor_mm_metal.
    for (m, r) in [
        (1, "tiled_metal"),
        (6, "lanes_metal"),
        (12, "tiled_metal"),
        (16, "fewrow_metal"),
        (24, "fewrow_metal"),
    ] {
        assert_eq!(rules(&low(&g, m, &dev)), [r]);
    }

    // Split-K triggers on narrow-N g17d and disables with sk_goal=0.
    let g_sk = dense(5120, 384, 0);
    let p_sk = low(&g_sk, 48, &dev);
    let sk_e = ["tmm_cast_bf16", "tmm_bf16_64x64_sk", "bm_reduce_f1"];
    assert_eq!(
        (entries(&p_sk), grid(&p_sk.steps[1])),
        (sk_e.to_vec(), (6, 16, 128))
    );
    assert!(!entries(&low(&g_sk, 48, &tk("sk_goal=0"))).contains(&sk_e[1]));

    // Large-N tile picking, pad-M, f32x, and tile_mode overrides.
    let (c, cp) = ("tmm_cast_bf16", "tmm_cast_bf16_pad");
    for (m, e, gr) in [
        (32, [c, "tmm_bf16_32x64"], (2020, 1, 64)),
        (40, [cp, "tmm_bf16_32x64_pad"], (4040, 1, 64)),
        (48, [c, "tmm_bf16_64x128"], (1010, 1, 128)),
        (56, [c, "tmm_bf16_64x128"], (1010, 1, 128)),
        (64, [c, "tmm_bf16_64x128"], (1010, 1, 128)),
    ] {
        let p = low(&g, m, &dev);
        assert_eq!(
            (entries(&p), grid(p.steps.last().unwrap())),
            (e.to_vec(), gr)
        );
    }
    assert_eq!(entries(&low(&g, 48, &tk("f32x=0"))), [c, "tmm_bf16_64x128"]);
    assert_eq!(entries(&low(&g, 48, &tk("f32x=1"))), ["tmm_f32x_64x64"]);
    for m in [40, 48, 56] {
        let e3 = if m == 40 {
            "tmm_bf16_32x64_pad"
        } else {
            "tmm_bf16_32x64"
        };
        for (kv, e, gr) in [
            ("tile_mode=1", "tmm_bf16_64x64", (2020, 1, 128)),
            ("tile_mode=2", "tmm_bf16_64x128", (1010, 1, 128)),
            ("tile_mode=3", e3, (4040, 1, 64)),
        ] {
            let p = low(&g, m, &tk(kv));
            let last = p.steps.last().unwrap();
            assert_eq!((last.kernel.source().entry(), grid(last)), (e, gr));
        }
        assert_eq!(rules(&low(&g, m, &tk("min_rows=64"))), ["tiled_metal"]);
    }
    // Non-g17d Metal 4 keeps default min_rows=64.
    assert!(!rules(&low(&g, 48, &bf16_dev(m5))).contains(&TMM));
}

#[test]
fn tmm_head_bf16_parity() {
    let Some(s) = gpu_runs(Backend::Metal) else {
        return;
    };
    let base = Device::guess(&s)
        .favoring(TMM)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    if !base.platform.limits.tensor_ops || !base.platform.limits.msl_bfloat {
        return;
    }
    let cfg = |tm, fx| {
        let ks = [
            format!("{TMM}:min_rows=1"),
            format!("{TMM}:sk_goal=0"),
            format!("{TMM}:tile_mode={tm}"),
            format!("{TMM}:f32x={fx}"),
        ];
        tuned(&base, &ks)
    };
    let mut rng = Noise(0x7a41_4856);
    for (n, k, post) in [
        (256, 256, 0),
        (300, 264, 0),
        (256, 512, 1),
        (300, 512, 3),
        (256, 256, 8),
    ] {
        let g = dense(k, n, post);
        let w = [rounded(
            BF16_FORM,
            &rng.tensor(vec![n as usize, k as usize]),
        )];
        for m in [12, 16, 24, 32, 40, 48, 56, 64] {
            let mut ins = vec![rng.tensor(vec![m, k as usize])];
            if post >= 3 {
                ins.push(rng.tensor(vec![m, n as usize]));
            }
            let want = run(&g, &w, 0, &ins).unwrap().remove(0);
            let mut ibf = ins.clone();
            ibf[0] = rounded(BF16_FORM, &ins[0]);
            let wbf = run(&g, &w, 0, &ibf).unwrap().remove(0);
            for (tm, fx) in [(1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)] {
                let plan = low(&g, m as u64, &cfg(tm, fx));
                assert!(rules(&plan).contains(&TMM));
                let got = run_floats(plan, &s, &w, &ins);
                let rf = if fx == 0 { &wbf } else { &want };
                let tag = format!("{m}x{n}x{k} p={post} tm={tm} fx={fx}");
                check_out(&got, &want, rf, &tag);
            }
        }
    }
    // Wide-N padded T32x64 parity with odd N and M=12, 40.
    let g_w = dense(128, 8196, 0);
    let w_w = [rounded(BF16_FORM, &rng.tensor(vec![8196, 128]))];
    let dev = cfg(3, 0);
    for m in [12, 40, 48] {
        let ins = vec![rng.tensor(vec![m, 128])];
        let want = run(&g_w, &w_w, 0, &ins).unwrap().remove(0);
        let plan = low(&g_w, m as u64, &dev);
        let e = if m == 48 {
            ["tmm_cast_bf16", "tmm_bf16_32x64"]
        } else {
            ["tmm_cast_bf16_pad", "tmm_bf16_32x64_pad"]
        };
        assert_eq!(entries(&plan), e);
        let tag = format!("tmm wide {m}");
        check_out(&run_floats(plan, &s, &w_w, &ins), &want, &want, &tag);
    }
}
