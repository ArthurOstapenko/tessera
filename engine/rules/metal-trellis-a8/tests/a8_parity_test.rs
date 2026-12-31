//! A8 prefill against a host int8 reference, and its gate.

use tessera_graph::{Dim, DimName::Rows};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{ActDtype, Weight, named};
use tessera_lower::{Backend, Compute, Device, Pins, lower};
use tessera_mem::trellis::INPUT_SIDE;
use tessera_metal_linear as _;
use tessera_metal_trellis_a8::dense_entry;
use tessera_rule_cases::testing::{gpu_runs, int8::int8_turned, trellis::*, tuned};
use tessera_testkit::Noise;
use tessera_testkit::graphs::turned;

/// Dense pmul1x-f16 and mul1-f16 A8 prefill, bit-exact.
#[test]
fn a8_turned_parity() {
    let Some(target) = gpu_runs(Backend::Metal) else {
        return;
    };
    let live = probe_platform(&target).unwrap();
    let (g, mut rng) = (turned(&[Dim::bounded(Rows, 256)]), Noise(0xA8A8));
    for (tag, k2, book, span, m, bm) in [
        ("k3_pmul1x", 6u32, 3u32, 512usize, 70usize, 64usize),
        ("k2p5_pmul1x", 5, 3, 128, 130, 32),
        ("k4_pmul1x", 8, 3, 512, 200, 128),
        ("k4p5_pmul1x", 9, 3, 512, 130, 128),
        ("k4p5_pmul1x", 9, 3, 128, 130, 32),
        ("k5_mul1", 10, 5, 512, 70, 64),
        ("k5_mul1", 10, 5, 512, 195, 128),
        ("k5_mul1", 10, 5, 128, 130, 32),
        ("k6_mul1", 12, 5, 512, 16, 16),
        ("k6_mul1", 12, 5, 512, 130, 128),
        ("k6_mul1", 12, 5, 512, 200, 128),
        ("k6_mul1", 12, 5, 128, 130, 32),
        ("k4_mul1", 8, 5, 512, 70, 64),
    ] {
        let fname = format!("trellis_{tag}_f16");
        let load = named(&fname).unwrap();
        let sc = usize::from(span < 512);
        let want_e = dense_entry(bm, book, k2, 1 + sc as u32);
        let a8 = |p: &_| entries(p, |_| true).contains(&want_e);
        let knobs = [format!("trellis_metal:a8_scale={sc}")];
        let (mut plat, mut no_tx) = (live.clone(), live.clone());
        (plat.limits.tensor_ops, no_tx.limits.tensor_ops) = (true, false);
        let [on, gated, off] = [&plat, &live, &no_tx].map(|p| {
            let mut d = tuned(&pinned(p, Compute::Bf16, &fname), &knobs)
                .without(load.suffixed("trellis_turned"))
                .without(load.suffixed("trellis_metal"));
            d.pins.act_dtypes.dense = ActDtype::Int8;
            d
        });
        assert!(!a8(&low(&g, m as u64, &off)), "{fname}");
        assert_eq!(a8(&low(&g, m as u64, &gated)), live.limits.tensor_ops);
        let plan = low(&g, m as u64, &on);
        assert!(a8(&plan), "{fname} want={want_e}");
        let bytes = pack_form([1, 512, 128], &fname, None, INPUT_SIDE, &mut rng);
        let ts = [vec![512], vec![128], vec![m, 512]].map(|s| fill_f32(s, 1.0, &mut rng));
        let got = run_turned(plan, &target, Weight::Packed(load, bytes.clone()), &ts);
        let [suh, svh, x] = ts.map(|t| t.floats().unwrap().to_vec());
        let want = int8_turned(&x, [&suh, &load.unpack_all(&bytes), &svh], span);
        assert!(got == want, "{fname} m={m} sc={sc}");
    }
    // Split-K overlapped A8 parity for k4 and k3 across M=16..128.
    let sk = [
        "trellis_metal:a8_split_rows=128",
        "trellis_metal:tx_tile_goal=1",
    ];
    for (tag, m, want_mm) in [
        ("k4_pmul1x", 40usize, "tm_densetx48_a8tok_k4"),
        ("k3_pmul1x", 40, "tm_densetx48_a8tok_k3"),
        ("k4_pmul1x", 96, "tm_densetx48_a8tok_k4"),
        ("k3_pmul1x", 96, "tm_densetx48_a8tok_k3"),
        ("k4_pmul1x", 128, "tm_densetx_a8tok_k4"),
        ("k4_pmul1x", 16, "tm_densetx16_a8tok_k4"),
    ] {
        let fname = format!("trellis_{tag}_f16");
        let load = named(&fname).unwrap();
        let mut dev = tuned(&pinned(&live, Compute::Bf16, &fname), &sk)
            .without(load.suffixed("trellis_turned"))
            .without(load.suffixed("trellis_metal"));
        dev.pins.act_dtypes.dense = ActDtype::Int8;
        let plan = low(&g, m as u64, &dev);
        assert_eq!(
            entries(&plan, |r| r == "trellis_metal"),
            ["tm_a8_prep_tok8", want_mm, "tm_reduce"]
        );
        let bytes = pack_form([1, 512, 128], &fname, None, INPUT_SIDE, &mut rng);
        let ts = [vec![512], vec![128], vec![m, 512]].map(|s| fill_f32(s, 1.0, &mut rng));
        let got = run_turned(plan, &target, Weight::Packed(load, bytes.clone()), &ts);
        let [suh, svh, x] = ts.map(|t| t.floats().unwrap().to_vec());
        let want = int8_turned(&x, [&suh, &load.unpack_all(&bytes), &svh], 512);
        let max_d = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 1e-4, "{fname} sk m={m}: max_d={max_d:e}");
    }
}

/// Picked MoE pmul1x-f16 and mul1-f16 A8 prefill, bit-exact.
#[test]
fn a8_picked_parity() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    if !Device::guess(&settings).platform.limits.tensor_ops {
        return;
    }
    let mut rng = Noise(0xA891);
    for (tag, k, n, c, rows, sc, want_tx) in [
        ("k2p5_pmul1x", 512, 128, 4, 200, 0, "tm_picktx_a8tok_k2p5"),
        ("k2p5_pmul1x", 512, 128, 4, 200, 1, "tm_picktx32_a8blk_k2p5"),
        ("k3_pmul1x", 2048, 128, 4, 140, 0, "tm_picktx_a8tok_k3"),
        ("k4_pmul1x", 4096, 128, 2, 100, 0, "tm_picktx_a8tok_k4"),
        (
            "k2p5_pmul1x",
            512,
            128,
            2,
            260,
            0,
            "tm_picktx128_a8tok_k2p5",
        ),
        (
            "k2p5_pmul1x",
            512,
            128,
            1,
            230,
            0,
            "tm_picktx128_a8tok_k2p5",
        ),
        ("k3_pmul1x", 2048, 128, 2, 260, 0, "tm_picktx128_a8tok_k3"),
        ("k4_pmul1x", 512, 128, 1, 230, 0, "tm_picktx128_a8tok_k4"),
        ("k4p5_pmul1x", 512, 128, 4, 200, 0, "tm_picktx_a8tok_k4p5"),
        (
            "k4p5_pmul1x",
            512,
            128,
            2,
            260,
            0,
            "tm_picktx128_a8tok_k4p5",
        ),
        ("k4p5_pmul1x", 512, 128, 4, 200, 1, "tm_picktx32_a8blk_k4p5"),
        ("k5_mul1", 512, 128, 4, 200, 0, "tm_picktx_a8tok_m1f_k5"),
        ("k5_mul1", 512, 128, 2, 260, 0, "tm_picktx128_a8tok_m1f_k5"),
        ("k5_mul1", 512, 128, 4, 200, 1, "tm_picktx32_a8blk_m1f_k5"),
        ("k6_mul1", 512, 128, 4, 200, 0, "tm_picktx_a8tok_m1f_k6"),
        ("k6_mul1", 2048, 128, 2, 260, 0, "tm_picktx128_a8tok_m1f_k6"),
        ("k6_mul1", 512, 128, 4, 200, 1, "tm_picktx32_a8blk_m1f_k6"),
        ("k3_mul1", 512, 128, 4, 200, 0, "tm_picktx_a8_m1f_tok"),
    ] {
        let fname = format!("trellis_{tag}_f16");
        let mut case = PickedCase::plain([c, 1, k, n], &fname);
        case.side = INPUT_SIDE;
        let (g, fix) = (case.graph(), case.fixture(&mut rng));
        let ids: Vec<u32> = (0..rows).map(|i| ((i * 3 + 1) % c) as u32).collect();
        let inputs = case.inputs(rows, Some(ids.clone()), &mut rng);
        let mut dev = Device::guess(&settings)
            .pinned(Pins::default().pin("w", fix.form))
            .without(fix.form.suffixed("picked_metal_pf_t"));
        dev.pins.act_dtypes.moe = ActDtype::Int8;
        let kb = format!("picked_trellis_metal:a8_scale={sc}");
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &tuned(&dev, &[&kb])).unwrap();
        assert_eq!(entries(&plan, |r| r == "picked_trellis_metal")[2], want_tx);
        let got = fix.run(plan, &settings, &inputs);
        let [wa, suv, svv] =
            [&fix.ref_w[0], &fix.ref_w[1], &fix.ref_w[2]].map(|t| t.floats().unwrap());
        let (xv, sp, mut want) = (
            inputs[0].floats().unwrap(),
            if sc == 1 { 128 } else { k },
            Vec::new(),
        );
        for (r, &e) in ids.iter().enumerate() {
            let e = e as usize;
            want.extend(int8_turned(
                &xv[r * k..(r + 1) * k],
                [
                    &suv[e * k..(e + 1) * k],
                    &wa[e * n * k..(e + 1) * n * k],
                    &svv[e * n..(e + 1) * n],
                ],
                sp,
            ));
        }
        assert_eq!(got, want, "{fname} k={k} sc={sc}");
    }
}
