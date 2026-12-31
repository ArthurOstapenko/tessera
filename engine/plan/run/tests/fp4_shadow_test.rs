//! CPU parity and runtime sizing for FP4 shadows.

use tessera_graph::{Bf16, F16};
use tessera_mem::block::{MXFP4, NVFP4};
use tessera_mem::form::Form;
use tessera_mem::mxfp4p::MXFP4P;
use tessera_mem::trellis::{INPUT_SIDE, drawn, drawn_mixed, rotated};
use tessera_run::sizer::Sizes;
use tessera_steps::form::{B128_F16_FORM, BF16_FORM, F16_FORM, F32_FORM, named};
use tessera_steps::fp4_shadow::{decode_weights, pack_cpu, shadow_req};
use tessera_steps::{Fp4ShadowArg, ShadowFormat, SignSide, Slot, pack_shape};

fn lcg(seed: &mut u64) -> impl FnMut() -> u32 + '_ {
    move || {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (*seed >> 32) as u32
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        assert!(x.is_finite() && y.is_finite());
        d += f64::from(x) * f64::from(y);
        na += f64::from(x * x);
        nb += f64::from(y * y);
    }
    (d / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

fn slot(buf: u32, form: &'static dyn tessera_steps::form::Load, axes: &[usize]) -> Slot {
    let len: usize = axes.iter().product();
    let (dims, shape) = pack_shape(axes, len);
    Slot {
        buffer: buf,
        offset: 0,
        len,
        form,
        dims,
        shape,
    }
}

fn scale_bytes(mode: u32, v: &[f32]) -> Vec<u8> {
    match mode {
        0 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        1 => v
            .iter()
            .flat_map(|&x| F16::from(x).0.to_le_bytes())
            .collect(),
        _ => B128_F16_FORM.pack(v),
    }
}

#[test]
fn cpu_pack_parity() {
    let mut seed = 0x51a0_0001u64;
    let (c, n, k) = (3usize, 128usize, 256usize);
    let sf = [F32_FORM, F16_FORM, B128_F16_FORM];
    let cases = [
        ("trellis_k2_pmul1x_f16", Some(8)),
        ("trellis_k2p5_pmul1x_f16", Some(10)),
        ("trellis_k3_pmul1x_f16", Some(12)),
        ("trellis_k4_pmul1x_f16", Some(16)),
        ("trellis_k4p5_pmul1x_f16", Some(18)),
        ("trellis_k4_mul1_f16", Some(16)),
        ("trellis_mix_pmul1x_f16", None),
    ];
    for (i, &(f, k4)) in cases.iter().enumerate() {
        let form = named(f).unwrap();
        let wb = match k4 {
            Some(q) => drawn(q, [c, n, k], INPUT_SIDE, &mut lcg(&mut seed)),
            None => drawn_mixed([n, k], INPUT_SIDE, &[2, 3, 4], &mut lcg(&mut seed)),
        };
        let (um, vm) = ((i % 3) as u32, ((i + 1) % 3) as u32);
        let u_vals: Vec<f32> = (0..(c + 1) * k)
            .map(|j| 0.5 + (j % 7) as f32 * 0.1)
            .collect();
        let v_vals: Vec<f32> = (0..(c + 1) * n)
            .map(|j| 0.7 + (j % 5) as f32 * 0.1)
            .collect();
        let (su_b, sv_b) = (scale_bytes(um, &u_vals), scale_bytes(vm, &v_vals));
        let (side, bf, sl) = [
            (SignSide::Input, true, k),
            (SignSide::Output, false, n),
            (SignSide::None, false, 0),
        ][i % 3];
        let sgb: Option<Vec<u8>> = (sl > 0).then(|| {
            (0..sl)
                .flat_map(|j| {
                    let v = if j % 2 == 0 { 1.0f32 } else { -1.0 };
                    if bf {
                        Bf16::from(v).0.to_le_bytes().to_vec()
                    } else {
                        v.to_le_bytes().to_vec()
                    }
                })
                .collect()
        });
        let req = shadow_req(Fp4ShadowArg {
            format: ShadowFormat::Mxfp4p,
            weight: slot(0, form, &[c, n, k]),
            su: Some(slot(1, sf[um as usize], &[c + 1, k])),
            sv: Some(slot(2, sf[vm as usize], &[c + 1, n])),
            signs: sgb
                .as_ref()
                .map(|_| slot(3, if bf { BF16_FORM } else { F32_FORM }, &[sl])),
            su_first: 1,
            sv_first: 1,
            sign_side: side,
        })
        .unwrap();
        let wref = decode_weights(&req, &wb, Some(&su_b), Some(&sv_b), sgb.as_deref()).unwrap();
        let packed = pack_cpu(&req, &wb, Some(&su_b), Some(&sv_b), sgb.as_deref()).unwrap();
        assert_eq!(packed, MXFP4P.pack_shape(&[c, n, k], &wref));
        let (kb, qe, eb) = (k / 32, n * (k / 2), n * (k / 32) * 17);
        let dq: Vec<f32> = (0..c)
            .flat_map(|e| {
                let (q, s) = packed[e * eb..(e + 1) * eb].split_at(qe);
                let blocks: Vec<u8> = (0..n * kb)
                    .flat_map(|b| {
                        std::iter::once(s[b]).chain(q[b * 16..b * 16 + 16].iter().copied())
                    })
                    .collect();
                MXFP4.unpack_all(&blocks)
            })
            .collect();
        assert!(cosine(&wref, &dq) >= 0.985);
    }

    let form = named("trellis_k4_pmul1x_f16").unwrap();
    let wb = drawn(16, [1, 256, 256], INPUT_SIDE, &mut lcg(&mut seed));
    for (rot, m) in [(true, 1u32), (true, 2), (false, 0)] {
        let (su_b, sv_b) = (scale_bytes(m, &[0.75; 256]), scale_bytes(m, &[0.85; 256]));
        let req = shadow_req(Fp4ShadowArg {
            format: ShadowFormat::Nvfp4,
            weight: slot(0, form, &[256, 256]),
            su: rot.then(|| slot(1, sf[m as usize], &[256])),
            sv: rot.then(|| slot(2, sf[m as usize], &[256])),
            signs: None,
            su_first: 0,
            sv_first: 0,
            sign_side: SignSide::None,
        })
        .unwrap();
        let packed = pack_cpu(
            &req,
            &wb,
            rot.then_some(su_b.as_slice()),
            rot.then_some(sv_b.as_slice()),
            None,
        )
        .unwrap();
        let raw = form.unpack_all(&wb);
        let ref_w = if rot {
            rotated(
                &raw,
                256,
                256,
                &sf[m as usize].unpack_all(&su_b),
                &sf[m as usize].unpack_all(&sv_b),
            )
        } else {
            raw
        };
        assert_eq!(packed, NVFP4.pack(&ref_w));
        assert!(cosine(&ref_w, &NVFP4.unpack_all(&packed)) >= 0.992);
        let a = Sizes {
            weights: 4096,
            shadow: packed.len() as u64,
            kept: 1024,
            scratch: 512,
            ple: 256,
            load_peak: 1000,
            ..Sizes::default()
        };
        let b = Sizes {
            shadow: 128,
            ..Sizes::default()
        };
        let sum = a + b;
        assert_eq!(sum.shadow, packed.len() as u64 + 128);
        assert_eq!(
            sum.need(false),
            4096 + packed.len() as u64 + 128 + 1024 + 512
        );
        assert_eq!(
            sum.need(true),
            4096 + packed.len() as u64 + 128 + 1024 + 512 + 256
        );
    }
    let (w, a) = (slot(0, form, &[128, 128]), slot(1, F32_FORM, &[128]));
    let ld = tessera_steps::Loaded {
        weight: 0,
        slot: w,
        share: None,
        part: None,
        bytes: None,
    };
    let plan = tessera_steps::Plan {
        buffers: vec![w.bytes(), a.bytes()],
        zones: vec![0; 2],
        inputs: vec![a],
        weights: vec![ld],
        ..Default::default()
    };
    let mut held = tessera_run::held::Held::default();
    held.bind(&plan, |z, n, _| Ok(tessera_mem::Buffer::host(z, n)))
        .unwrap();
    assert!(held.is_weight_slot(w) && !held.is_weight_slot(a));
    let g0 = (held.mx4_gen(), held.shadow_gen());
    held.upload_at(a, 0, &[0u8; 512]).unwrap();
    assert_eq!((held.mx4_gen(), held.shadow_gen()), g0);
    held.upload_at(w, 0, &vec![0u8; w.bytes()]).unwrap();
    assert_eq!((held.mx4_gen(), held.shadow_gen()), (g0.0, g0.1 + 1));
}
