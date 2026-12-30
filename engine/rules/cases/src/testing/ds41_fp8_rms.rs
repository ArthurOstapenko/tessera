//! Packed E4M3 `metal_fp8_row_rms` lowering and Metal parity checks.

use super::metal::{apple, metal};
use tessera_graph::{Bf16, DType, DimName::Rows, E4M3, Graph};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Pins, Plan, Platform, lower};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, x_pair_of};

fn build_packed_rows(
    form: &dyn tessera_lower::form::Load,
    rows: usize,
    total_heads: usize,
    hdim: usize,
) -> (Vec<u8>, Tensor) {
    let rb = hdim + 2;
    let mut raw = vec![0u8; rows * total_heads * rb];
    for (h, chunk) in raw.chunks_exact_mut(rb).enumerate() {
        for (d, slot) in chunk[..hdim].iter_mut().enumerate() {
            *slot = E4M3::from(((h * 7 + d * 3) % 29) as f32 * 0.2 - 2.8).0;
        }
        let sc = Bf16::from(0.05 + (h % 11) as f32 * 0.03).0.to_le_bytes();
        chunk[hdim..].copy_from_slice(&sc);
    }
    let decoded = Tensor::f32(vec![rows, total_heads * hdim], form.unpack_all(&raw));
    (raw, decoded)
}

fn fp8_rms_graph(
    layers: u64,
    slot: u64,
    heads: u64,
    hdim: u64,
    own_lo: Option<u64>,
    per_head_w: bool,
) -> Graph {
    use tessera_graph::{
        Dim, DimExpr, Entry, EntryKind, Op, Output, Role, Row, Stage, TensorType, View::*,
    };
    use tessera_testkit::graphs::{push_input, push_node};
    let c = DimExpr::Const;
    let (r, tot, hd) = (DimExpr::from(Rows), layers * heads * hdim, heads * hdim);
    let ft = |s| TensorType::new(s, DType::F32);
    let (mut g, mut ins) = (Graph::new(vec![Dim::bounded(Rows, 4096)]), Vec::new());
    let ple = push_input(&mut g, &mut ins, ft(vec![r.clone(), c(tot)]), Role::Ple);
    let w_shape = if per_head_w {
        vec![c(heads), c(hdim)]
    } else {
        vec![c(hdim)]
    };
    let w = push_input(&mut g, &mut ins, ft(w_shape), Role::Tokens);
    let mut nd = |o, a, s| push_node(&mut g, o, a, ft(s));
    let slc = |ax, s, l| {
        Op::View(Slice {
            axis: ax,
            start: c(s),
            len: c(l),
        })
    };
    let (src, rd) = match own_lo {
        Some(lo) => (nd(slc(0, lo, 4), vec![ple], vec![c(4), c(tot)]), c(4)),
        None => (ple, r),
    };
    let sl = if layers > 1 {
        nd(slc(1, slot * hd, hd), vec![src], vec![rd.clone(), c(hd)])
    } else {
        src
    };
    let hsh = if heads == 1 && !per_head_w {
        vec![rd, c(hdim)]
    } else {
        vec![rd, c(heads), c(hdim)]
    };
    let rsh = if hsh.len() == 2 && layers == 1 {
        sl
    } else {
        nd(Op::View(Reshape(hsh.clone().into())), vec![sl], hsh.clone())
    };
    let rms_op = Op::Row(Row(vec![Stage::Rms { eps: f32::EPSILON }]));
    let rms = nd(rms_op, vec![rsh], hsh.clone());
    let out = nd(Op::Row(Row(vec![Stage::Mul])), vec![rms, w], hsh);
    let o = Output {
        role: Role::Logits,
        node: out,
    };
    let e = Entry {
        kind: EntryKind::Step,
        inputs: ins,
        outputs: vec![o],
    };
    g.entries.push(e);
    g
}

fn check_step(p: &Plan, want: &str) {
    let step = p
        .steps
        .iter()
        .find(|s| s.kernel.name() == "metal_fp8_row_rms")
        .unwrap_or_else(|| {
            let names: Vec<_> = p.steps.iter().map(|s| s.kernel.name()).collect();
            panic!("missing metal_fp8_row_rms in {names:?}");
        });
    assert_eq!((p.steps.len(), step.kernel.source().entry()), (1, want));
}

/// CPU-only lowering checks for `metal_fp8_row_rms`.
pub fn check_lowers() {
    let f96 = named("fp8_row96_bf16").unwrap();
    let f64 = named("fp8_row64_bf16").unwrap();
    let f128 = named("fp8_row128_bf16").unwrap();
    let f4 = named("fp8_row4_bf16").unwrap();
    let plats = [
        Platform::preset("metal", "applegpu_g15s").unwrap(),
        apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9),
    ];
    for plat in plats {
        let b = BF16_FORM;
        let p0 = Pins::all(b).activations(b).outputs(b);
        let pin = |f| Device::default().on(plat.clone()).pinned(p0.clone().ple(f));
        let (dev96, g96) = (pin(f96), fp8_rms_graph(4, 2, 16, 96, None, true));
        for rows in [1u64, 7, 8, 64, 4096] {
            let p = lower(&g96, 0, &[(Rows, rows)], &dev96).unwrap();
            assert_eq!(
                (p.inputs[0].form.name(), p.inputs[0].bytes()),
                ("fp8_row96_bf16", rows as usize * 6272)
            );
            check_step(&p, "metal_fp8_row96_rms");
        }
        // Axis-0 slice peeling.
        let p_own = lower(
            &fp8_rms_graph(4, 1, 16, 96, Some(4), true),
            0,
            &[(Rows, 8)],
            &dev96,
        )
        .unwrap();
        check_step(&p_own, "metal_fp8_row96_rms");

        // Shared weight on 2D and 3D shapes.
        let p_2d = lower(
            &fp8_rms_graph(1, 0, 1, 96, None, false),
            0,
            &[(Rows, 5)],
            &dev96,
        )
        .unwrap();
        check_step(&p_2d, "metal_fp8_row96_rms");
        let p_odd = lower(
            &fp8_rms_graph(2, 1, 3, 96, None, false),
            0,
            &[(Rows, 5)],
            &dev96,
        )
        .unwrap();
        check_step(&p_odd, "metal_fp8_row96_rms");

        // Generic paths: fp8_row4, fp8_row64, fp8_row128.
        for (form, dim) in [(f4, 4u64), (f64, 64), (f128, 128)] {
            let pg = lower(
                &fp8_rms_graph(2, 1, 4, dim, None, true),
                0,
                &[(Rows, 7)],
                &pin(form),
            )
            .unwrap();
            check_step(&pg, "metal_fp8_rms_generic");
        }

        // Mixed F32/BF16 weight and output pins.
        let f32_dev = Device::default().on(plat.clone()).pinned(
            Pins::all(F32_FORM)
                .activations(F32_FORM)
                .outputs(F32_FORM)
                .ple(f96),
        );
        check_step(
            &lower(&g96, 0, &[(Rows, 8)], &f32_dev).unwrap(),
            "metal_fp8_row96_rms",
        );

        // Knob disable falls back to widen + generic RMS.
        let mut off = dev96.clone();
        off.knobs.parse("metal_fp8_row_rms:enabled=0").unwrap();
        let p_off = lower(&g96, 0, &[(Rows, 8)], &off).unwrap();
        let has = |n| p_off.steps.iter().any(|s| s.kernel.name() == n);
        assert!(!has("metal_fp8_row_rms") && has("widen"));
    }
}

/// Metal GPU parity checks for `metal_fp8_row_rms`.
pub fn check_parity() {
    let Some(settings) = metal() else {
        return;
    };
    let base = Device::guess(&settings);
    let cases = [
        (4usize, 2usize, 16usize, 96usize, None, 1usize, true, true),
        (4, 2, 16, 96, None, 7, true, true),
        (4, 2, 16, 96, None, 8, true, true),
        (4, 2, 16, 96, None, 64, true, true),
        (4, 2, 16, 96, None, 8, false, true),
        (4, 1, 16, 96, Some(4u64), 8, true, true),
        (2, 1, 3, 96, None, 5, true, false),
        (1, 0, 1, 96, None, 5, false, false),
        (2, 1, 4, 4, None, 7, true, true),
        (2, 1, 4, 4, None, 7, false, true),
        (2, 1, 4, 64, None, 6, true, true),
    ];
    let (mut r1, mut r8) = (None, None);
    for (i, (l, sl, h, d, lo, r, bf16, per_head_w)) in cases.into_iter().enumerate() {
        let (ple, entry) = match d {
            96 => ("fp8_row96_bf16", "metal_fp8_row96_rms"),
            64 => ("fp8_row64_bf16", "metal_fp8_rms_generic"),
            _ => ("fp8_row4_bf16", "metal_fp8_rms_generic"),
        };
        let (pf, io) = (named(ple).unwrap(), if bf16 { BF16_FORM } else { F32_FORM });
        let dev = base
            .clone()
            .pinned(Pins::all(io).activations(io).outputs(io).ple(pf));
        let g = fp8_rms_graph(l as u64, sl as u64, h as u64, d as u64, lo, per_head_w);
        let pl = lower(&g, 0, &[(Rows, r as u64)], &dev).unwrap();
        check_step(&pl, entry);
        let (raw, ple_f32) = build_packed_rows(pf, r, l * h, d);
        assert_eq!(pl.inputs[0].bytes(), raw.len());
        let mut rng = Noise(0x51C0 ^ ((d as u64) << 8) ^ (sl as u64) ^ (h as u64));
        let w_shape = if per_head_w { vec![h, d] } else { vec![d] };
        let w_len: usize = w_shape.iter().product();
        let wv: Vec<_> = (0..w_len).map(|_| rng.draw() * 0.5 + 0.75).collect();
        let (wr, wd) = x_pair_of(w_shape, wv, bf16);
        let rf = run(&g, &[], 0, &[ple_f32, wr]).unwrap();
        let want = rf[0].view().to_f32().unwrap();
        let mut rt = open(pl.clone(), &settings).unwrap();
        rt.write_at(pl.inputs[0], 0, &raw).unwrap();
        rt.write(pl.inputs[1], wd.view()).unwrap();
        rt.submit(0..pl.steps.len()).unwrap();
        let got = rt
            .read(pl.outputs[0].slot)
            .unwrap()
            .view()
            .to_f32()
            .unwrap();
        let cos = cosine_f32(&want, &got);
        let max_d = want
            .iter()
            .zip(&got)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        let tol = if bf16 { 0.03 } else { 1e-4 };
        assert!(
            cos >= 0.9998 && max_d <= tol,
            "{entry} r={r} h={h} d={d}: cos={cos} max={max_d}"
        );
        if i == 0 {
            r1 = Some(got);
        } else if i == 2 {
            r8 = Some(got);
        }
    }
    assert_eq!(&r8.unwrap()[..16 * 96], &r1.unwrap()[..]);
}
