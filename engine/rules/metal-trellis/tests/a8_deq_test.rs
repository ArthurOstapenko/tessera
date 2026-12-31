//! Dense A8 dequant-once and wide-K (`kb=52`) lowering and bit-exact parity.

use tessera_codegen::trellis::INPUT_SIDE;
use tessera_graph::DimName::Rows;
use tessera_kernels as _;
use tessera_lower::form::{ActDtype::Int8, Weight, named};
use tessera_lower::{Backend::Metal, Compute::Bf16, Device, Pins, lower};
use tessera_metal_trellis as _;
use tessera_rule_cases::testing::{gpu_runs, int8, mock_platform, run_on, trellis::*, tuned};
use tessera_run_device::testing::host;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{TurnPost::Signs, TurnedLinear, turned_linear};

const R: &str = "trellis_metal";

#[test]
fn a8_deq_parity() {
    let lin = |k, n, max_rows| {
        turned_linear(&TurnedLinear {
            k,
            n,
            max_rows,
            post: Signs,
        })
    };
    let mut p = mock_platform("metal", "applegpu_g17d", "applegpu_g17d");
    p.limits.tensor_ops = true;
    let g_lo = lin(6656, 2304, 4096);
    let on = ["trellis_metal:a8_deq_min_rows=512"];
    let blk = [
        "trellis_metal:a8_deq_min_rows=128",
        "trellis_metal:a8_scale=1",
    ];
    let wd = ["tm_a8_prep", "tm_dequant_i8", "tm_densetx_deq128_a8"];
    for f in ["trellis_k4_pmul1x_f16", "trellis_k3_pmul1x_f16"] {
        let mut dev = Device::guess(&host()).on(p.clone()).favoring(R);
        dev = dev.pinned(Pins::default().pin("w", named(f).unwrap()));
        dev.pins.act_dtypes.dense = Int8;
        let on_d = tuned(&dev, &on);
        for m in [512u64, 2048] {
            let pl = lower(&g_lo, 0, &[(Rows, m)], &on_d).unwrap();
            assert_eq!(entries(&pl, |r| r == R), wd);
            let gb: Vec<_> = pl
                .steps
                .iter()
                .filter(|s| s.rule == R)
                .map(|s| s.kernel.needs().group_bytes)
                .collect();
            assert_eq!((gb[1], gb[2]), (5_120, 8_704));
        }
        let lo = lower(&g_lo, 0, &[(Rows, 256)], &on_d).unwrap();
        assert!(!entries(&lo, |r| r == R).contains(&wd[1]));
        let bp = lower(&g_lo, 0, &[(Rows, 512)], &tuned(&dev, &blk)).unwrap();
        assert_eq!(
            entries(&bp, |r| r == R),
            ["tm_a8_prep_blk", "tm_densetx_a8_blk"]
        );
    }
    if let Some(target) = gpu_runs(Metal)
        && let Some(live) = probe_platform(&target)
        && live.limits.tensor_ops
    {
        let mut rng = Noise(0xA8DE);
        let t8 = ["tm_a8_prep_tok8", "tm_dequant_i8", "tm_densetx_deq128_a8"];
        let k4w = ["tm_a8_prep", "tm_densetx16_a8tok_k4"];
        let k3w = ["tm_a8_prep", "tm_densetx16_a8tok_k3"];
        for (tag, [k, n, m, deq], want_e) in [
            ("k4_pmul1x", [6656, 128, 16, 0], &k4w[..]),
            ("k3_pmul1x", [6656, 128, 16, 0], &k3w[..]),
            ("k4_pmul1x", [512, 256, 130, 128], &t8[..]),
            ("k4_pmul1x", [512, 512, 130, 128], &t8[..]),
            ("k4_pmul1x", [512, 256, 200, 128], &t8[..]),
            ("k4_pmul1x", [512, 128, 256, 128], &t8[..]),
            ("k3_pmul1x", [512, 256, 130, 128], &t8[..]),
            ("k3_pmul1x", [512, 256, 200, 128], &t8[..]),
            ("k4_pmul1x", [6656, 128, 130, 128], &wd[..]),
        ] {
            let fname = format!("trellis_{tag}_f16");
            let load = named(&fname).unwrap();
            let kn = [format!("trellis_metal:a8_deq_min_rows={deq}")];
            let mut dev = tuned(&pinned(&live, Bf16, &fname), &kn)
                .without(load.suffixed("trellis_turned"))
                .without(load.suffixed("trellis_metal"));
            dev.pins.act_dtypes.dense = Int8;
            let plan = low(&lin(k as u64, n as u64, 256), m as u64, &dev);
            assert_eq!(entries(&plan, |r| r == R), want_e);
            let bytes = pack_form([1, k, n], &fname, None, INPUT_SIDE, &mut rng);
            let [su, sv, xt] = [vec![k], vec![n], vec![m, k]].map(|s| fill_f32(s, 1.0, &mut rng));
            let w0 = Weight::Packed(load, bytes.clone());
            let ws = [w0, Weight::Floats(su.clone()), Weight::Floats(sv.clone())];
            let got = run_on(plan, &target, &ws, std::slice::from_ref(&xt))
                .floats()
                .unwrap()
                .to_vec();
            let [suh, svh, x] = [su, sv, xt].map(|t| t.floats().unwrap().to_vec());
            assert!(got == int8::int8_turned(&x, [&suh, &load.unpack_all(&bytes), &svh], k));
        }
    }
}
