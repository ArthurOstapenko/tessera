//! Parity tests for fused MLA Q and KV prep.

#[allow(dead_code)]
mod common;

use tessera_attention as _;
use tessera_kernels as _;

use common::{close, kept_feeds, noise, run_step, run_step_w};
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::Graph;
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, INT4_FORM};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Device, Pins, lower};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, graphs};
use tessera_trace::Pairs;

/// Single MLA KV-prep + scatter followed by ragged attention readback.
fn kv_graph(latent: u64, rope: u64, pairs: Option<Pairs>) -> Graph {
    let m = graphs::MlaKv {
        seqs: 4,
        max_rows: 64,
        context: 64,
        heads: 2,
        latent,
        rope,
        pairs: pairs.unwrap_or(Pairs::Adjacent),
    };
    if pairs.is_some() {
        graphs::mla_kv(&m)
    } else {
        graphs::mla_kv_nope(&m)
    }
}

#[test]
fn kv_scatter_matches() {
    use Pairs::{Adjacent, Halves};
    let mut draws = Noise(71);
    let layouts: [&'static dyn Layout; 4] = [
        kept::DENSE,
        kept::INTERLEAVED,
        kept::named("paged").unwrap(),
        &kept::PAGED16,
    ];
    let launches: [&[(u32, u32, u32)]; 3] = [
        &[(0, 0, 1)],
        &[(0, 1, 8), (1, 0, 5), (2, 0, 7)],
        &[(0, 9, 1), (1, 5, 1), (3, 0, 3)],
    ];
    let cases = [
        (32u64, 16u64, Some(Adjacent), F32_FORM, 1e-4f32, false),
        (32, 16, Some(Halves), F32_FORM, 1e-4, true),
        (16, 6, Some(Adjacent), F32_FORM, 1e-4, false),
        (32, 16, Some(Adjacent), BF16_FORM, 2e-2, false),
        (32, 16, Some(Adjacent), FP8_FORM, 0.25, false),
        (512, 64, Some(Adjacent), F32_FORM, 1e-4, false),
        (512, 64, Some(Adjacent), INT4_FORM, 0.45, false),
        (1152, 16, Some(Adjacent), F32_FORM, 1e-4, false),
        (32, 16, None, F32_FORM, 1e-4, false),
        (32, 16, None, F32_FORM, 1e-4, true),
        (16, 6, None, F32_FORM, 1e-4, false),
        (512, 64, None, BF16_FORM, 2e-2, false),
        (512, 64, None, FP8_FORM, 0.25, false),
        (512, 64, None, INT4_FORM, 0.45, false),
    ];
    for (lat, rope, pairs, form, tol, force_plain) in cases {
        let g = kv_graph(lat, rope, pairs);
        let w = noise(vec![lat as usize], &mut draws);
        let pins = match form.name() {
            "f32" => Pins::default(),
            _ => Pins::default().activations(BF16_FORM).kept(form),
        };
        for &layout in &layouts {
            let (nm, dp) = (
                layout.name(),
                layout.name() != "dense" && layout.name() != "paged",
            );
            let wide_skip = if form.name() == "int4" {
                dp
            } else if pairs.is_none() {
                (lat > 32 && nm != "dense") || dp
            } else {
                lat > 32 && nm != "dense"
            };
            if (rope == 6 && nm != "dense" && nm != "paged16") || wide_skip {
                continue;
            }
            for settings in runs() {
                let (mut store, mut runner) = (Store::default(), None);
                for spec in launches {
                    let width = (lat + rope) as usize;
                    let (inputs, sizes) = kept_feeds(spec, &[&[2, width], &[width]], &mut draws);
                    let want =
                        run_kept(&g, std::slice::from_ref(&w), &mut store, 0, &inputs).unwrap();
                    let mut device = Device::guess(&settings).pinned(pins.clone());
                    device.kept = layout;
                    if force_plain {
                        device = device.without("mla_kv_scatter");
                    }
                    let plan = lower(&g, 0, &sizes, &device).unwrap();
                    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                    let expect = if force_plain || rope == 6 {
                        "mla_kv_scatter_plain"
                    } else {
                        "mla_kv_scatter"
                    };
                    assert!(names.contains(&expect), "{names:?}");
                    assert!(!names.contains(&"scatter"), "{names:?}");
                    if form.name() != "int4" {
                        assert!(
                            !names.contains(&"join") && !names.contains(&"strided"),
                            "{names:?}"
                        );
                    }
                    if pairs.is_none() {
                        let s = plan
                            .steps
                            .iter()
                            .find(|s| s.kernel.name() == expect)
                            .unwrap();
                        let tessera_lower::Source::Made(b) = s.kernel.source() else {
                            panic!()
                        };
                        let tag = if form.name() == "int4" {
                            "_n_wht_"
                        } else {
                            "_n_"
                        };
                        assert!(b.entry.contains(tag), "{}", b.entry);
                    }
                    assert!(plan.kept.iter().all(|k| k.1.form == form));
                    let got = run_step_w(&mut runner, plan, &settings, Some(&w), &inputs);
                    close(
                        &got,
                        &want[0],
                        tol,
                        &format!("{expect} {} {layout:?} {pairs:?}", form.name()),
                    );
                }
            }
        }
    }
}

/// Absorbed MLA Q-prep: permuted latent joined with sliced rotary part.
fn absorbed_q(heads: u64, latent: u64, nope: u64, rope: u64, pairs: Pairs) -> Graph {
    let max_rows = 32;
    graphs::absorbed_q(&graphs::AbsorbedQ {
        max_rows,
        heads,
        latent,
        nope,
        rope,
        pairs,
    })
}

/// Whole-sequence partial RoPE, either trailing or leading rotary slice.
fn partial_q(heads: u64, nope: u64, rope: u64, rope_first: bool, pairs: Pairs) -> Graph {
    let (seqs, context) = (4, 32);
    graphs::partial_q(&graphs::PartialQ {
        seqs,
        context,
        heads,
        nope,
        rope,
        rope_first,
        pairs,
    })
}

#[test]
fn join_rope_matches() {
    let mut draws = Noise(83);
    for (rows, pairs, form, tol) in [
        (1usize, Pairs::Adjacent, F32_FORM, 1e-4f32),
        (8, Pairs::Adjacent, F32_FORM, 1e-4),
        (8, Pairs::Halves, BF16_FORM, 2e-2),
        (8, Pairs::Adjacent, FP8_FORM, 0.25),
        (8, Pairs::Halves, FP8_FORM, 0.25),
    ] {
        let g = absorbed_q(4, 32, 16, 16, pairs);
        let inputs = [
            noise(vec![4, rows, 32], &mut draws),
            noise(vec![rows, 4, 32], &mut draws),
            Tensor::u32(vec![rows], (0..rows as u32).map(|i| i + 3).collect()),
        ];
        let want = run(&g, &[], 0, &inputs).unwrap();
        let pins = match form.name() {
            "f32" => Pins::default(),
            _ => Pins::default().activations(form),
        };
        for settings in runs() {
            let device = Device::guess(&settings).pinned(pins.clone());
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert_eq!(names, ["join_rope"], "rows={rows} {pairs:?}");
            let got = run_step(&mut None, plan, &settings, &inputs);
            close(&got, &want[0], tol, &format!("absorbed rows={rows}"));
        }
    }
    for (rope_first, pairs, rope) in [
        (false, Pairs::Adjacent, 16u64),
        (true, Pairs::Halves, 16),
        (true, Pairs::Adjacent, 6),
    ] {
        let g = partial_q(4, 24, rope, rope_first, pairs);
        let (seqs, ctx) = (2usize, 5usize);
        let inputs = [
            noise(vec![seqs, ctx, 4, (24 + rope) as usize], &mut draws),
            Tensor::u32(
                vec![seqs, ctx],
                (0..(seqs * ctx) as u32).map(|i| i % ctx as u32).collect(),
            ),
        ];
        let want = run(&g, &[], 0, &inputs).unwrap();
        for settings in runs() {
            let device = Device::guess(&settings);
            let plan = lower(
                &g,
                0,
                &[(Seqs, seqs as u64), (Context, ctx as u64)],
                &device,
            )
            .unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert_eq!(names, ["join_rope"], "rope_first={rope_first} rope={rope}");
            let tessera_lower::Source::Made(body) = plan.steps[0].kernel.source() else {
                panic!("expected Made source");
            };
            let flags: usize = body.entry.split('_').nth(3).unwrap().parse().unwrap();
            assert_eq!((flags & 16) != 0, rope >= 8, "{}", body.entry);
            let got = run_step(&mut None, plan, &settings, &inputs);
            close(
                &got,
                &want[0],
                1e-4,
                &format!("partial rope_first={rope_first}"),
            );
        }
    }
}
