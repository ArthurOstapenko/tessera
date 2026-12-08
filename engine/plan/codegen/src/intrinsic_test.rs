use crate::Dialect;
use crate::form::F32_FORM;
use crate::ir::{Body, Expr, Intrinsic, Param, Stmt};

/// One call of `i`, with a buffer as every argument.
fn call(i: Intrinsic) -> Body {
    let args = vec![Expr::var("x"); i.arity()];
    let stmt = match i {
        Intrinsic::Sum32 => Stmt::Assign {
            target: Expr::var("x"),
            op: None,
            value: Expr::Call(i, args),
        },
        _ => Stmt::Expr(Expr::Call(i, args)),
    };
    Body {
        entry: format!("{i:?}"),
        params: vec![Param::Buffer {
            name: "x".into(),
            form: F32_FORM,
            writes: true,
        }],
        stmts: vec![stmt],
        ret: None,
        helpers: Vec::new(),
        lanes: 32,
    }
}

/// Each `f_` name `text` calls.
fn device_names(text: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut word = String::new();
    for c in text.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            word.push(c);
            continue;
        }
        if c == '(' && word.starts_with("f_") {
            names.push(word.clone());
        }
        word.clear();
    }
    names
}

#[test]
fn metal_narrow_stores() {
    let rendered = call(Intrinsic::Bf16Pair).text().render(Dialect::Metal);
    assert!(rendered.contains("bfloat2((bfloat)lo, (bfloat)hi)"));
    assert!(rendered.contains("*(device bfloat4 *)p = bfloat4(v)"));
    assert!(rendered.contains("as_type<u16>((bfloat)x)"));
    assert!(rendered.contains("0xc407ffffu"));
    assert!(rendered.contains("select(norm, sub"));
}

#[test]
fn every_intrinsic_spelled() {
    // A layout replaces `kept_row` and `kept_tier` before any text.
    let spelled = Intrinsic::ALL
        .iter()
        .filter(|i| !matches!(i, Intrinsic::KeptRow | Intrinsic::KeptTier));
    for i in spelled.copied() {
        let text = call(i).text();
        for dialect in [Dialect::Metal, Dialect::Cuda] {
            let rendered = text.render(dialect);
            for name in device_names(&text.body) {
                let define = format!("#define {name}(");
                assert!(
                    rendered.contains(&define),
                    "{i:?}: no `{name}` in {dialect:?}"
                );
            }
        }
    }
    let e2m1 = call(Intrinsic::E2M1).text().render(Dialect::Metal);
    assert!(e2m1.contains("f_e2m1_lut[16]"));
    let e4m3 = call(Intrinsic::E4M3).text().render(Dialect::Metal);
    assert!(e4m3.contains("as_type<half>"));
    let round = call(Intrinsic::RoundF16).text().render(Dialect::Metal);
    assert!(round.contains("(float)(half)clamp"));
}

#[test]
fn zero4_initializes() {
    let body = Body {
        entry: "zero4".into(),
        params: vec![Param::Buffer {
            name: "out".into(),
            form: F32_FORM,
            writes: true,
        }],
        stmts: vec![
            Stmt::Let {
                name: "o".into(),
                init: Expr::Call(Intrinsic::Zero4, Vec::new()),
            },
            Stmt::Expr(Expr::Call(
                Intrinsic::Store4,
                vec![Expr::var("out"), Expr::Int(0), Expr::var("o")],
            )),
        ],
        ret: None,
        helpers: Vec::new(),
        lanes: 32,
    };
    let text = body.text();
    let cuda = text.render(Dialect::Cuda);
    let metal = text.render(Dialect::Metal);
    let wgsl = body.wgsl().unwrap().text;
    assert!(cuda.contains("#define f_make4(a, b, c, d) make_float4(a, b, c, d)"));
    assert!(metal.contains("#define f_make4(a, b, c, d) float4(a, b, c, d)"));
    for rendered in [&cuda, &metal] {
        assert!(
            rendered.contains("float4 o = f_make4(0.0f, 0.0f, 0.0f, 0.0f);"),
            "{rendered}"
        );
    }
    assert!(wgsl.contains("var o: vec4<f32> = vec4<f32>();"), "{wgsl}");
}

/// Xe2 gets native `half` and table text for OpenCL.
#[test]
fn opencl_native_intrinsics() {
    let e4m3 = call(Intrinsic::E4M3).text().render(Dialect::OpenCl);
    assert!(
        e4m3.contains("half norm = as_half((u16)(s | ((m << 7) + 0x2000u)));"),
        "{e4m3}"
    );
    assert!(e4m3.contains("half sub = as_half((u16)(s | 0x1800u)) * (half)m;"));
    assert!(e4m3.contains("#define f_e4m3(w, l) f_e4m3_bits(f_field(w, l, 8))"));
    assert!(!e4m3.contains("ex == 0u"));
    let e2m1 = call(Intrinsic::E2M1).text().render(Dialect::OpenCl);
    assert!(e2m1.contains("__constant float f_e2m1_lut[16]"), "{e2m1}");
    assert!(e2m1.contains("#define f_e2m1(w, l) f_e2m1_lut[f_field(w, l, 4)]"));
    let round = call(Intrinsic::RoundF16).text().render(Dialect::OpenCl);
    assert!(
        round.contains("return (float)convert_half_rte(clamp(x, -65504.0f, 65504.0f));"),
        "{round}"
    );
    let exp = call(Intrinsic::Exp).text().render(Dialect::OpenCl);
    assert!(exp.contains("#define f_exp(x) exp(x)"));
}

/// OpenCL half decode matches widen on all 256 bytes.
#[test]
fn opencl_e4m3_exact() {
    for byte in 0u8..=255 {
        let x = u32::from(byte);
        let ex = (x >> 3) & 15;
        let mn = x & 7;
        let mag = match ex == 0 {
            true => mn as f32 * 0.001953125,
            false => f32::from_bits(((ex + 120) << 23) | (mn << 20)),
        };
        let want = match x & 128 != 0 {
            true => -mag,
            false => mag,
        };
        let s = (x & 0x80) << 8;
        let m = x & 0x7f;
        let norm = f32::from(tessera_graph::F16((s | ((m << 7) + 0x2000)) as u16));
        let sub = f32::from(tessera_graph::F16((s | 0x1800) as u16)) * (m as f32);
        let got = if m < 8 { sub } else { norm };
        assert_eq!(got.to_bits(), want.to_bits(), "byte {byte:#x}");
        let refv = f32::from(tessera_graph::E4M3(byte));
        // GPUs decode 0x7F/0xFF to 480. Host NaNs.
        if !refv.is_nan() {
            assert_eq!(got, refv, "byte {byte:#x}");
        }
    }
}

#[test]
fn hip_fast_intrinsics() {
    let exp = call(Intrinsic::Exp).text().render(Dialect::Cuda);
    assert!(exp.contains("#define f_exp(x) __expf(x)"));
    assert!(exp.contains("#define f_exp(x) expf(x)"));
    let cos = call(Intrinsic::Cos).text().render(Dialect::Cuda);
    assert!(cos.contains("#define f_cos(x) cosf(x)"));
    assert!(cos.contains("#define f_cos(x) f_trig(x, 0)"));
    assert!(cos.contains("#define f_sin(x) f_trig(x, 1)"));
    let round = call(Intrinsic::RoundF16).text().render(Dialect::Cuda);
    assert!(round.contains("(float)(_Float16)fminf(fmaxf(x, -65504.0f), 65504.0f)"));
    let e4m3 = call(Intrinsic::E4M3).text().render(Dialect::Cuda);
    assert!(e4m3.contains("__builtin_bit_cast(_Float16, (u16)(s | ((m << 7) + 0x2000u)))"));
    let e2m1 = call(Intrinsic::E2M1).text().render(Dialect::Cuda);
    assert!(e2m1.contains("static constexpr float lut[16]"));
    let to_e4m3 = call(Intrinsic::ToE4M3).text().render(Dialect::Cuda);
    assert!(to_e4m3.contains("0xc407ffffu"));
    assert!(to_e4m3.contains("fmaf(f_bits(mag), 512.0f, 8388608.0f)"));

    // Verify branchless E4M3 decode across all 256 byte values.
    for byte in 0u8..=255 {
        let want = f32::from(tessera_graph::E4M3(byte));
        if want.is_nan() {
            continue;
        }
        let x = u32::from(byte);
        let s = (x & 0x80) << 8;
        let m = x & 0x7f;
        let norm = f32::from(tessera_graph::F16((s | ((m << 7) + 0x2000)) as u16));
        let sub = f32::from(tessera_graph::F16((s | 0x1800) as u16)) * (m as f32);
        let got = if m < 8 { sub } else { norm };
        assert_eq!(got.to_bits(), want.to_bits(), "e4m3 byte {byte:#x}");
    }
    // Verify branchless E4M3 encode across boundary values.
    for x in [
        0.0f32,
        -0.0,
        1e-6,
        0.0009765625,
        0.001953125,
        0.0078125,
        0.015625,
        0.0156249,
        1.0,
        -1.5,
        416.0,
        432.0,
        446.0,
        447.9,
        448.0,
        448.1,
        -500.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ] {
        let bits = x.to_bits();
        let sign = (bits >> 24) & 0x80;
        let mag = bits & 0x7fff_ffff;
        let norm = mag.wrapping_add(0xc407_ffff).wrapping_add((mag >> 20) & 1) >> 20;
        let sub = f32::from_bits(mag).mul_add(512.0, 8_388_608.0).to_bits() - 0x4b00_0000;
        let code = if mag < 0x3c80_0000 { sub } else { norm };
        let over = if mag > 0x7f80_0000 { 0x7f } else { 0x7e };
        let got = (sign | if mag >= 0x43e0_0000 { over } else { code }) as u8;
        let want = tessera_graph::E4M3::from(x).0;
        assert_eq!(got, want, "to_e4m3({x})");
    }
    assert!(
        call(Intrinsic::ToE2M1)
            .text()
            .render(Dialect::Cuda)
            .contains("f_e2m1_nib")
    );
}
