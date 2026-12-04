use crate::repack::{self, MatrixDims, Repack};
use crate::{Bundle, Weights, repack_weights};
use tessera_engine::decoder::{Config, stepper};
use tessera_engine::form::{BF16_FORM, Load, named};
use tessera_engine::shared::Swiglu;
use tessera_engine::{Bf16, Norm, PathSeg, Pins, Stack, Tensor, Weight, WeightShare};
use tessera_testkit::{Noise, cosine_f32, weights};
use tessera_tokenize::hf::Hf;

fn pack_bytes(w: Weight, d: MatrixDims, s: Option<WeightShare>, to: &'static dyn Load) -> Vec<u8> {
    let Weight::Packed(_, b) = repack::repack_weight(w, Some(d), s, to).unwrap() else {
        panic!("expected packed weight");
    };
    b
}

fn col_slice(src: &[f32], rows: usize, cols: usize, start: usize, len: usize) -> Vec<f32> {
    (0..rows)
        .flat_map(|r| &src[r * cols + start..r * cols + start + len])
        .copied()
        .collect()
}

fn check_slices(wf: impl Fn() -> Weight, [r, c]: [usize; 2], v: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let (mx, i4, sh) = (
        named("mxfp8").unwrap(),
        named("int4_g32").unwrap(),
        (None, [r, c]),
    );
    let full = pack_bytes(wf(), sh, None, mx);
    assert_eq!(full, mx.pack(v));
    let (r0, rn, c0, cn) = (r / 4, r / 2, c / 4, c / 2);
    let rs = pack_bytes(wf(), sh, Some(WeightShare::axis(0, r0, rn)), mx);
    assert_eq!(rs, mx.pack(&v[r0 * c..(r0 + rn) * c]));
    let cs = pack_bytes(wf(), sh, Some(WeightShare::axis(1, c0, cn)), mx);
    assert_eq!(cs, mx.pack(&col_slice(v, r, c, c0, cn)));
    assert_eq!(pack_bytes(wf(), sh, None, i4), i4.pack(v));
    (full, rs)
}

fn toy_bundle(hidden: u64, ffn: u64) -> Bundle {
    let mut cfg = Config::toy(1, 32);
    cfg.stack = Stack::sized([32, hidden, 1, 4, hidden / 4, ffn], 1, 32);
    cfg.kv_heads = 4;
    cfg.tied = false;
    let graph = stepper::<Norm, Swiglu>(&cfg);
    let held = weights(&graph, &mut Noise(1))
        .into_iter()
        .map(|t| Weight::Packed(BF16_FORM, BF16_FORM.pack(t.floats().unwrap())))
        .collect();
    let tok = r#"{"model":{"type":"WordLevel","unk_token":"a","vocab":{"a":0}}}"#;
    Bundle {
        graph,
        weights: Weights::Held(held),
        pins: Some(Pins::all(BF16_FORM)),
        tokenizer: Hf::from_json(tok.as_bytes()).unwrap(),
        chat: None,
        stop: Vec::new(),
        config: None,
        ple: None,
        vision: None,
        audio: None,
    }
}

#[test]
fn repacks_forms() {
    let (mxfp8, int4) = (named("mxfp8").unwrap(), named("int4_g32").unwrap());
    let dims @ [rows, cols] = [32, 512];
    let f32s: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let s = if i % 2 == 0 { 1.0 } else { -1.0 };
            f32::from(Bf16::from(s * (((i * 37) % 1000) as f32 / 250.0)))
        })
        .collect();
    let bytes = BF16_FORM.pack(&f32s);
    let wb = || Weight::Packed(BF16_FORM, bytes.clone());
    let (full, r_slice) = check_slices(wb, dims, &f32s);
    let round = mxfp8.unpack_all(&full);
    let max_rel = f32s
        .iter()
        .zip(&round)
        .filter(|(x, _)| x.abs() > 1e-3)
        .map(|(x, y)| (x - y).abs() / x.abs())
        .fold(0.0f32, f32::max);
    assert!(cosine_f32(&f32s, &round) > 0.999 && max_rel < 0.08);
    let rs = Some(WeightShare::axis(0, 8, 16));
    let wf = Weight::Floats(Tensor::f32(vec![rows, cols], f32s.clone()));
    assert_eq!(pack_bytes(wf, (None, dims), rs, mxfp8), r_slice);
    assert!(Repack::into(int4).fits([32, 64]) && !Repack::into(int4).fits([32, 16]));

    // 3D `[experts, rows, cols]` MXFP8 repacking across EP/TP shares.
    let e3 = (Some(4), [8, cols]);
    let s3 = |a, f, c| {
        Some(WeightShare {
            axis: a,
            first: f,
            count: c,
            outer: Some((1, 2)),
        })
    };
    let tp1: Vec<f32> = (1..3)
        .flat_map(|e| &f32s[(e * 8 + 2) * cols..(e * 8 + 6) * cols])
        .copied()
        .collect();
    assert_eq!(pack_bytes(wb(), e3, None, mxfp8), full);
    assert_eq!(
        pack_bytes(wb(), e3, Some(WeightShare::axis(0, 1, 2)), mxfp8),
        r_slice
    );
    assert_eq!(pack_bytes(wb(), e3, s3(1, 2, 4), mxfp8), mxfp8.pack(&tp1));
    let sub = col_slice(&f32s[8 * cols..24 * cols], 16, cols, 256, 256);
    assert_eq!(
        pack_bytes(wb(), e3, s3(2, 256, 256), mxfp8),
        mxfp8.pack(&sub)
    );
}

#[test]
fn repacks_mxfp8_edges() {
    let (mxfp8, f16) = (named("mxfp8").unwrap(), named("f16").unwrap());
    let dims @ [rows, cols] = [16, 256];
    let vals: Vec<f32> = (0..rows * cols)
        .map(|i| (if i % 2 == 0 { 1.0 } else { -1.0 }) * (((i * 29) % 1000) as f32 / 128.0))
        .collect();
    let bytes = f16.pack(&vals);
    let f16s = f16.unpack_all(&bytes);
    check_slices(|| Weight::Packed(f16, bytes.clone()), dims, &f16s);

    // Exhaustive binary16 widening parity.
    for bits in 0u16..=u16::MAX {
        let (got, want) = (repack::widen_f16(bits), f16.unpack(&bits.to_le_bytes(), 0));
        assert!(
            want.is_nan() && got.is_nan() || got.to_bits() == want.to_bits(),
            "f16 {bits:#06x}"
        );
    }

    // Edge MXFP8 blocks: zeros, subnormals, ties, overflow, Inf, NaN.
    let mut mixed = std::array::from_fn(|i| ((i as f32) - 16.0) * 1.375);
    mixed[..8].copy_from_slice(&[
        448.0,
        -448.0,
        0.5 / 512.0,
        1.5 / 512.0,
        7.5 / 512.0,
        1.0 / 64.0,
        f32::NAN,
        -0.0,
    ]);
    let mut huge = [1.0e38f32; 32];
    huge[..3].copy_from_slice(&[-3.0e38, 0.0, f32::NAN]);
    let blocks = [
        [0.0; 32],
        [-0.0; 32],
        [f32::MAX; 32],
        [f32::INFINITY; 32],
        [f32::NAN; 32],
        mixed,
        huge,
    ];
    let flat: Vec<f32> = blocks.iter().flatten().copied().collect();
    let want = mxfp8.pack(&flat);
    let wf = Weight::Floats(Tensor::f32(vec![blocks.len(), 32], flat));
    assert_eq!(
        pack_bytes(wf, (None, [blocks.len(), 32]), None, mxfp8),
        want
    );
    let scalar: Vec<u8> = blocks
        .iter()
        .flat_map(|blk| {
            let mut dst = [0u8; 33];
            repack::pack_mxfp8_scalar(blk, &mut dst);
            dst
        })
        .collect();
    assert_eq!(scalar, want);
}

#[test]
fn repacks_head_and_body() {
    let f = |s: &str| PathSeg::Field(s.into());
    let head = [f("head")];
    for want in ["int4_g32", "bf16", "f16"] {
        let out = repack_weights(toy_bundle(256, 256), Some("mxfp8"), Some(want), 1).unwrap();
        let pins = out.pins.as_ref().unwrap();
        assert_eq!(pins.form(&head).name(), want);
        let Weights::Held(ws) = &out.weights else {
            panic!()
        };
        let (mut sh, mut sm) = (false, false);
        for (d, w) in out.graph.weights.iter().zip(ws) {
            if let Weight::Packed(form, _) = w {
                if d.path == head {
                    assert_eq!(form.name(), want);
                    sh = true;
                } else if pins.form(&d.path).name() == "mxfp8" {
                    assert_eq!(form.name(), "mxfp8");
                    sm = true;
                }
            }
        }
        assert!(sh && sm, "want={want}");
    }
    let body = repack_weights(toy_bundle(256, 256), Some("mxfp8"), None, 1).unwrap();
    assert_eq!(body.pins.as_ref().unwrap().form(&head).name(), "mxfp8");
    let q = [f("layers"), PathSeg::Index(0), f("q")];
    let dn = [f("layers"), PathSeg::Index(0), f("mlp"), f("down")];
    for (h, ffn, r, wq, wd) in [
        (320, 640, 1, "mxfp8", "mxfp8"),
        (320, 640, 2, "mxfp8", "mxfp8"),
        (320, 640, 4, "bf16", "mxfp8"),
        (320, 640, 8, "bf16", "bf16"),
        (128, 128, 1, "bf16", "bf16"),
    ] {
        let out = repack_weights(toy_bundle(h, ffn), Some("mxfp8"), None, r).unwrap();
        let pins = out.pins.as_ref().unwrap();
        assert_eq!((pins.form(&q).name(), pins.form(&dn).name()), (wq, wd));
    }
}
