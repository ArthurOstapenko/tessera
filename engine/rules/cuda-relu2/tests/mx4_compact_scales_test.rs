//! Lowering and 0-ULP GPU parity tests for compact UE8M0 scales.

use tessera_cuda_ds41 as _;
use tessera_cuda_int8 as _;
use tessera_cuda_mx4 as _;
use tessera_cuda_relu2 as _;
use tessera_cuda_trellis_relu2 as _;
use tessera_hca as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_graph::DimName::Rows;
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, Pins, named};
use tessera_lower::{Arg, Compute, Device, Plan, Shape, Weight, lower};
use tessera_rule_cases::testing::cuda::mx_dev;
use tessera_rule_cases::testing::mx4::{cuda_env, has_entry, moe_down_graph};
use tessera_run::open;
use tessera_testkit::Noise;

fn planar_pins(io: &'static dyn Load) -> Pins {
    let (mx4, mx4p) = (named("mxfp4").unwrap(), named("mxfp4p").unwrap());
    let mut p = Pins::all(mx4).activations(io).outputs(io);
    for k in ["gate", "up", "wd"] {
        p.named.push((k.into(), mx4p));
    }
    p
}

fn cs_args(plan: &Plan) -> usize {
    plan.steps
        .iter()
        .flat_map(|s| s.launches())
        .flat_map(|l| l.args)
        .filter(|a| matches!(a, Arg::Mx4Cs(_)))
        .count()
}

type ParityCase<'a> = ([usize; 5], bool, u8, &'a str, &'a [&'a str], &'a str);

#[rustfmt::skip]
const PARITY_CASES: [ParityCase<'static>; 15] = [
    ([1, 8, 6, 1024, 576], true, 0, "", &["ds41_pmx4_gu", "ds41_pmx4_dmix"], "gu+dmix_kpar_bf16"),
    ([1, 8, 6, 1024, 576], false, 0, "", &["ds41_pmx4_gu", "ds41_pmx4_dmix"], "gu+dmix_kpar_f32"),
    ([1, 4, 6, 5120, 576], true, 0, "cuda_ds41_pmx4:gu_nar_max_n=1024", &["ds41_pmx4_gu_nar", "ds41_pmx4_dmix"], "gu_nar+dmix_5120"),
    ([1, 4, 6, 5120, 1536], true, 0, "", &["ds41_pmx4_gu", "ds41_pmx4_dmix"], "gu+dmix_k1536"),
    ([4, 2, 1, 5120, 576], true, 0, "cuda_ds41_pmx4:group_min_rows=4;cuda_ds41_pmx4:dmix_min_rows=4;cuda_ds41_pmx4:gu_nar_max_n=1024;cuda_ds41_pmx4:grp_nar_rows=48", &["ds41_pmx4_grp_nar", "ds41_pmx4_dgrp"], "grp_nar+dgrp_bn128"),
    ([12, 2, 1, 5120, 576], true, 0, "cuda_ds41_pmx4:group_min_rows=4;cuda_ds41_pmx4:dmix_min_rows=4;cuda_ds41_pmx4:bf16_tc_min_rows=8;cuda_ds41_pmx4:grp_nar_rows=0", &["ds41_pmx4_grp", "ds41_pmx4_dgrp"], "grp_bf16tc+dgrp_bf16tc"),
    ([6, 2, 1, 1024, 576], false, 0, "cuda_ds41_pmx4:group_min_rows=4;cuda_ds41_pmx4:dmix_min_rows=4;cuda_ds41_pmx4:bf16_tc=0;cuda_ds41_pmx4:dgrp_bn128=0", &["ds41_pmx4_grp", "ds41_pmx4_dgrp"], "grp_simt+dgrp_bn64_f32"),
    ([8, 2, 1, 1024, 1536], true, 0, "cuda_ds41_pmx4:group_min_rows=4;cuda_ds41_pmx4:dmix_min_rows=4", &["ds41_pmx4_grp", "ds41_pmx4_dgrp"], "grp+dgrp_k1536"),
    ([8, 2, 1, 1024, 704], true, 0, "cuda_ds41_pmx4:group_min_rows=4;cuda_ds41_pmx4:dmix_min_rows=4", &["ds41_pmx4_grp", "ds41_pmx4_dgrp"], "grp+dgrp_k704_inline"),
    ([8, 2, 1, 1024, 2176], true, 0, "cuda_ds41_pmx4:group_min_rows=4;cuda_ds41_pmx4:dmix_min_rows=4", &["ds41_pmx4_grp", "ds41_pmx4_dgrp"], "grp+dgrp_k2176_stream"),
    ([12, 2, 1, 1024, 576], true, 0, "cuda_ds41_pmx4:group_min_rows=4;cuda_ds41_pmx4:dmix_min_rows=4;cuda_ds41_pmx4:tc=1", &["ds41_pmx4_dgrp_tc"], "dgrp_tc_bf16"),
    ([1, 4, 6, 1024, 576], true, 1, "", &["ds41_pmx4_gu", "ds41_pmx4_dmix"], "raw_fallback_ptr0"),
    ([1, 4, 6, 5120, 1536], true, 2, "", &["ds41_pmx4_gu", "ds41_pmx4_dmix"], "extreme_nan_inf_k1536"),
    ([1, 4, 6, 1024, 576], true, 2, "", &["ds41_pmx4_gu", "ds41_pmx4_dmix"], "extreme_nan_inf_k576"),
    ([12, 2, 1, 1024, 576], true, 2, "cuda_ds41_pmx4:group_min_rows=4;cuda_ds41_pmx4:dmix_min_rows=4;cuda_ds41_pmx4:bf16_tc_min_rows=8", &["ds41_pmx4_grp", "ds41_pmx4_dgrp"], "extreme_nan_inf_tc"),
];

fn apply_knobs(dev: &mut Device, spec: &str) {
    for k in spec.split(';').filter(|s| !s.is_empty()) {
        dev.knobs.parse(k).unwrap();
    }
}

fn case_graph(rows: usize, ex: usize, tk: usize, hid: usize, ffn: usize) -> tessera_graph::Graph {
    moe_down_graph(
        rows.max(32) as u64,
        [ex as u64, tk as u64, hid as u64, ffn as u64],
        10.0,
    )
}

#[test]
fn pmx4_cs_lowering() {
    let mx4 = named("mxfp4").unwrap();
    for chip in ["sm_121", "sm_120"] {
        for ([rows, ex, tk, hid, ffn], bf16, _, knobs, want, label) in PARITY_CASES {
            let io = if bf16 { BF16_FORM } else { F32_FORM };
            let g = case_graph(rows, ex, tk, hid, ffn);
            let mut on = mx_dev(chip, mx4, Compute::Bf16).pinned(planar_pins(io));
            apply_knobs(&mut on, knobs);
            let (mut off, mut raw) = (on.clone(), mx_dev(chip, mx4, Compute::Bf16));
            off.knobs.parse("cuda_ds41_pmx4:compact_scales=0").unwrap();
            apply_knobs(&mut raw, knobs);
            let p_on = lower(&g, 0, &[(Rows, rows as u64)], &on).unwrap();
            assert!(
                want.iter().all(|e| has_entry(&p_on, e)) && cs_args(&p_on) >= 3,
                "{chip}/{label}"
            );
            assert_eq!(
                cs_args(&lower(&g, 0, &[(Rows, rows as u64)], &off).unwrap()),
                0
            );
            assert_eq!(
                cs_args(&lower(&g, 0, &[(Rows, rows as u64)], &raw).unwrap()),
                0
            );
        }
    }
}

#[test]
fn pmx4_nar_shape() {
    let dev =
        mx_dev("sm_121", named("mxfp4").unwrap(), Compute::Bf16).pinned(planar_pins(BF16_FORM));
    for (hid, want) in [
        (5120, Shape::grid((576, 6), 160)),
        (4096, Shape::grid((576, 6), 128)),
        (2048, Shape::grid((144, 6), 128)),
        (6144, Shape::grid((144, 6), 128)),
    ] {
        let p = lower(&case_graph(1, 4, 6, hid, 576), 0, &[(Rows, 1)], &dev).unwrap();
        let st = p
            .steps
            .iter()
            .find(|s| s.kernel.name() == "ds41_pmx4_gu_nar")
            .unwrap();
        assert_eq!(st.launches()[0].shape, want, "hid={hid}");
    }
}

fn edge_mx4(ex: usize, n: usize, k: usize, mode: u8, seed: u64) -> Weight {
    let (kb, mut rng, mut st) = (k / 32, Noise(seed), seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut out = vec![0u8; ex * n * kb * 17];
    let mut nxt = || {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (st >> 32) as u32
    };
    for e in 0..ex {
        for r in 0..n {
            let g = e * n + r;
            #[rustfmt::skip]
            let (base, span): (u8, u8) = match mode {
                1 => (0x60, 20),
                2 => match r % 12 { 0 => (0, 0), 1 if e == 0 => (0xFE, 0), 2 => (0xFF, 0), 3 => (0, 1), 4 => (0xFE, 1), 5 => (0xFC, 3), 6 => (0, 255), _ => (0x7D, 1) },
                _ => match g % 16 { 0 => (0, 0), 1 => (1, 0), 2 => (0x7E, 0), 3 => (0, 1), 4 => (0x7B, 2), 5 => (0, 3), 6 => (0x7A, 3), 7 => (0x78, 4), 8 => (0, 0x7F), _ => (0x7C + (g % 3) as u8, 1) },
            };
            let inf_el = (mode == 2 && r % 12 == 1 && e == 0)
                .then(|| (9 + ((r / 12) % 7), (r / 12) & 1 != 0));
            for b in 0..kb {
                let off = ((e * n + r) * kb + b) * 17;
                let d = match span {
                    0 => 0,
                    1 => ((nxt() ^ b as u32) & 1) as u8,
                    2 => ((nxt() + b as u32) % 3) as u8,
                    3 => ((nxt() + b as u32) & 3) as u8,
                    _ if b == 0 => 0,
                    s if b + 1 == kb => s,
                    _ => (nxt() % 5) as u8,
                };
                out[off] = base.saturating_add(d);
                if let Some((el, neg)) = inf_el {
                    if b == 0 {
                        out[off + 1 + el / 2] = (if neg { 0xFu8 } else { 0x7u8 }) << ((el & 1) * 4);
                    }
                    continue;
                }
                for q in 1..17 {
                    let lo = ((rng.draw() * 6.0).round() as i32).clamp(-7, 7) as u8 & 0xF;
                    let hi = ((rng.draw() * 6.0).round() as i32).clamp(-7, 7) as u8 & 0xF;
                    out[off + q] = lo | (hi << 4);
                }
            }
        }
    }
    Weight::Packed(named("mxfp4").unwrap(), out)
}

fn assert_zero_ulp(a: &[f32], b: &[f32], allow_nan: bool, label: &str) {
    assert_eq!(a.len(), b.len(), "{label}");
    let (mut ss, mut finite, mut inf, mut nan) = (0.0f64, 0, 0, 0);
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let (xb, yb) = (x.to_bits(), y.to_bits());
        let ok = xb == yb || (allow_nan && x.is_nan() && y.is_nan());
        assert!(ok, "{label}[{i}] ref={xb:#x} got={yb:#x}");
        if x.is_finite() {
            ss += f64::from(x) * f64::from(x);
            finite += 1;
        } else if x.is_infinite() {
            inf += 1;
        } else {
            nan += 1;
        }
    }
    let rms = (ss / finite.max(1) as f64).sqrt();
    let ok_counts = if allow_nan {
        inf > 0 && nan > 0
    } else {
        finite == a.len()
    };
    assert!(
        finite > 0 && rms > 0.0 && ok_counts,
        "{label} finite={finite} inf={inf} nan={nan} rms={rms}"
    );
}

#[test]
fn pmx4_cs_parity() {
    let Some((plat, s)) = cuda_env() else { return };
    for ([rows, ex, tk, hid, ffn], bf16, mode, knobs, want, label) in PARITY_CASES {
        let g = case_graph(rows, ex, tk, hid, ffn);
        let io = if bf16 { BF16_FORM } else { F32_FORM };
        let mut dev = Device::default()
            .on(plat.clone())
            .pinned(planar_pins(io))
            .with_compute(Compute::Bf16);
        apply_knobs(&mut dev, knobs);
        let mut off = dev.clone();
        off.knobs.parse("cuda_ds41_pmx4:compact_scales=0").unwrap();
        let (p_on, p_off) = (
            lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap(),
            lower(&g, 0, &[(Rows, rows as u64)], &off).unwrap(),
        );
        assert!(
            want.iter().all(|e| has_entry(&p_on, e)) && cs_args(&p_on) > 0 && cs_args(&p_off) == 0,
            "{label}"
        );
        let (mut r_on, mut r_off) = (open(p_on, &s).unwrap(), open(p_off, &s).unwrap());
        let gu_mode = if mode == 2 { 0 } else { mode };
        for (i, w) in [
            edge_mx4(ex, ffn, hid, gu_mode, 0x11),
            edge_mx4(ex, ffn, hid, gu_mode, 0x22),
            edge_mx4(ex, hid, ffn, mode, 0x33),
        ]
        .iter()
        .enumerate()
        {
            r_on.load_weight(i as u32, w).unwrap();
            r_off.load_weight(i as u32, w).unwrap();
        }
        let mut rng = Noise(0xC0DE_52B0 ^ rows as u64);
        let xr: Vec<f32> = (0..rows * hid).map(|_| rng.draw() * 0.5).collect();
        let ids: Vec<u32> = (0..rows * tk)
            .map(|i| {
                if tk == 1 {
                    (i % ex) as u32
                } else {
                    ((i + (i / tk) * 3) % ex) as u32
                }
            })
            .collect();
        let gs: Vec<f32> = (0..rows * tk)
            .map(|i| 0.25 + 0.1 * (i % 4) as f32)
            .collect();
        let ins = [
            Tensor::f32(
                vec![rows, hid],
                if bf16 { BF16_FORM.roundtrip(&xr) } else { xr },
            ),
            Tensor::u32(vec![rows, tk], ids),
            Tensor::f32(vec![rows, tk], gs),
        ];
        let v: Vec<_> = ins.iter().map(Tensor::view).collect();
        assert_zero_ulp(
            r_off.run(&v).unwrap()[0].floats().unwrap(),
            r_on.run(&v).unwrap()[0].floats().unwrap(),
            mode == 2,
            label,
        );
        if label == "gu+dmix_kpar_bf16" {
            let nw = edge_mx4(ex, ffn, hid, 0, 0x99);
            r_on.load_weight(0, &nw).unwrap();
            r_off.load_weight(0, &nw).unwrap();
            assert_zero_ulp(
                r_off.run(&v).unwrap()[0].floats().unwrap(),
                r_on.run(&v).unwrap()[0].floats().unwrap(),
                false,
                "reupload",
            );
        }
    }
}
