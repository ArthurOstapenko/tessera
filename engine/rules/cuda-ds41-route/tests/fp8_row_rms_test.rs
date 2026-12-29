//! Packed E4M3 `fp8_row_rms` lowering, CPU, and CUDA parity.

use tessera_cuda_ds41_route as _;
use tessera_kernels as _;

use tessera_graph::{Bf16, DType, DimName::Rows, E4M3, Graph};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins, named};
use tessera_lower::{Device, Plan, Settings, lower};
use tessera_rule_cases::testing::cuda::{find_step, gb10_dev};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, x_pair_of};

fn pack_fp8_rows(rows: usize, total_heads: usize, hdim: usize) -> Vec<u8> {
    let rb = hdim + 2;
    let mut raw = vec![0u8; rows * total_heads * rb];
    for h in 0..rows * total_heads {
        let o = h * rb;
        let sc = Bf16::from(0.05 + (h % 11) as f32 * 0.03).0.to_le_bytes();
        for d in 0..hdim {
            raw[o + d] = E4M3::from(((h * 7 + d * 3) % 29) as f32 * 0.2 - 2.8).0;
        }
        raw[o + hdim..o + rb].copy_from_slice(&sc);
    }
    raw
}

fn fp8_rms_graph(layers: u64, slot: u64, heads: u64, hdim: u64, own_lo: Option<u64>) -> Graph {
    use tessera_graph::{
        Dim, DimExpr, Entry, EntryKind, Op, Output, Role, Row, Stage, TensorType, View::*,
    };
    use tessera_testkit::graphs::{push_input, push_node};
    let c = DimExpr::Const;
    let (r, tot, hd) = (DimExpr::from(Rows), layers * heads * hdim, heads * hdim);
    let ft = |s| TensorType::new(s, DType::F32);
    let (mut g, mut ins) = (Graph::new(vec![Dim::bounded(Rows, 4096)]), Vec::new());
    let ple = push_input(&mut g, &mut ins, ft(vec![r.clone(), c(tot)]), Role::Ple);
    let w = push_input(&mut g, &mut ins, ft(vec![c(heads), c(hdim)]), Role::Tokens);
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
    let hsh = vec![rd, c(heads), c(hdim)];
    let rsh = nd(Op::View(Reshape(hsh.clone().into())), vec![sl], hsh.clone());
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
    let src = find_step(p, "cuda_fp8_row_rms").kernel.source();
    assert_eq!((p.steps.len(), src.entry()), (1, want));
}

fn exec_plan(s: &Settings, pl: Plan, raw: &[u8], w: &Tensor) -> Vec<f32> {
    let mut rt = open(pl.clone(), s).unwrap();
    rt.write_at(pl.inputs[0], 0, raw).unwrap();
    rt.write(pl.inputs[1], w.view()).unwrap();
    rt.submit(0..pl.steps.len()).unwrap();
    let out = rt.read(pl.outputs[0].slot).unwrap();
    out.view().to_f32().unwrap()
}

#[test]
fn fp8_row_rms_parity() {
    let (f96, f4) = (
        named("fp8_row96_bf16").unwrap(),
        named("fp8_row4_bf16").unwrap(),
    );
    let b = BF16_FORM;
    let p0 = Pins::all(b).activations(b).outputs(b);
    let pin = |f| gb10_dev(b).pinned(p0.clone().ple(f));
    let (dev96, g96) = (pin(f96), fp8_rms_graph(4, 2, 16, 96, None));
    for rows in [1u64, 7, 8, 64, 4096] {
        let p = lower(&g96, 0, &[(Rows, rows)], &dev96).unwrap();
        let got = (p.inputs[0].form.name(), p.inputs[0].bytes());
        assert_eq!(got, ("fp8_row96_bf16", rows as usize * 6272));
        check_step(&p, "tessera_fp8_row96_rms");
    }
    let p4 = lower(
        &fp8_rms_graph(4, 1, 16, 96, Some(4)),
        0,
        &[(Rows, 8)],
        &dev96,
    )
    .unwrap();
    check_step(&p4, "tessera_fp8_row96_rms");
    let pf = lower(&fp8_rms_graph(2, 1, 4, 4, None), 0, &[(Rows, 7)], &pin(f4)).unwrap();
    check_step(&pf, "tessera_fp8_row_rms_generic");
    let mut off = dev96.clone();
    off.knobs.parse("cuda_fp8_row_rms:enabled=0").unwrap();
    let p_off = lower(&g96, 0, &[(Rows, 8)], &off).unwrap();
    let has = |n| p_off.steps.iter().any(|s| s.kernel.name() == n);
    assert!(!has("cuda_fp8_row_rms") && has("widen"));
    // CPU packed Widen matches F32 within 1 ULP.
    let host_s = Settings::default();
    let hdev = Device::guess(&host_s).pinned(Pins::default().ple(f96));
    let du = |(a, b): (&f32, &f32)| (a.to_bits() as i32 - b.to_bits() as i32).unsigned_abs();
    for rows in [1usize, 7, 8, 64] {
        let pl = lower(&g96, 0, &[(Rows, rows as u64)], &hdev).unwrap();
        assert_eq!(
            (pl.inputs[0].form.name(), pl.inputs[0].bytes()),
            ("fp8_row96_bf16", rows * 6272)
        );
        let raw = pack_fp8_rows(rows, 64, 96);
        let ple_f32 = Tensor::f32(vec![rows, 6144], f96.unpack_all(&raw));
        let mut rng = Noise(0x51C0 ^ rows as u64);
        let w = Tensor::f32(
            vec![16, 96],
            (0..1536).map(|_| rng.draw() * 0.5 + 0.75).collect(),
        );
        let rf = run(&g96, &[], 0, &[ple_f32, w.clone()]).unwrap();
        let want = rf[0].view().to_f32().unwrap();
        let got = exec_plan(&host_s, pl, &raw, &w);
        let ulp = want.iter().zip(&got).map(du).max().unwrap_or(0);
        assert!(ulp <= 1, "rows={rows} max_ulp={ulp}");
    }
}

#[test]
fn fp8_rms_cuda_parity() {
    use tessera_run_device::testing::runs;
    let cases = [
        (4usize, 2usize, 16usize, 96usize, None, 1usize, true),
        (4, 2, 16, 96, None, 7, true),
        (4, 2, 16, 96, None, 8, true),
        (4, 2, 16, 96, None, 64, true),
        (4, 2, 16, 96, None, 8, false),
        (4, 1, 16, 96, Some(4u64), 8, true),
        (2, 1, 4, 4, None, 7, true),
        (2, 1, 4, 4, None, 7, false),
    ];
    for s in runs() {
        let base = Device::guess(&s);
        if base.platform.backend != "cuda" {
            continue;
        }
        let (mut r1, mut r8) = (None, None);
        for (i, (l, sl, h, d, lo, r, bf16)) in cases.into_iter().enumerate() {
            let (ple, entry) = if d == 96 {
                ("fp8_row96_bf16", "tessera_fp8_row96_rms")
            } else {
                ("fp8_row4_bf16", "tessera_fp8_row_rms_generic")
            };
            let (pf, io) = (named(ple).unwrap(), if bf16 { BF16_FORM } else { F32_FORM });
            let p = Pins::all(io).activations(io).outputs(io).ple(pf);
            let dev = base.clone().pinned(p);
            let g = fp8_rms_graph(l as u64, sl as u64, h as u64, d as u64, lo);
            let pl = lower(&g, 0, &[(Rows, r as u64)], &dev).unwrap();
            check_step(&pl, entry);
            let raw = pack_fp8_rows(r, l * h, d);
            assert_eq!(pl.inputs[0].bytes(), raw.len());
            let ple_f32 = Tensor::f32(vec![r, l * h * d], pf.unpack_all(&raw));
            let mut rng = Noise(0x51C0 ^ ((d as u64) << 8) ^ (sl as u64));
            let wv: Vec<_> = (0..h * d).map(|_| rng.draw() * 0.5 + 0.75).collect();
            let (wr, wd) = x_pair_of(vec![h, d], wv, bf16);
            let rf = run(&g, &[], 0, &[ple_f32, wr]).unwrap();
            let want = rf[0].view().to_f32().unwrap();
            let got = exec_plan(&s, pl, &raw, &wd);
            let cos = cosine_f32(&want, &got);
            let max_d = want
                .iter()
                .zip(&got)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            let tol = if bf16 { 0.03 } else { 1e-4 };
            assert!(
                cos >= 0.9998 && max_d <= tol,
                "{entry} r={r}: cos={cos} max={max_d}"
            );
            if i == 0 {
                r1 = Some(got);
            } else if i == 2 {
                r8 = Some(got);
            }
        }
        assert_eq!(&r8.unwrap()[..16 * 96], &r1.unwrap()[..]);
    }
}
