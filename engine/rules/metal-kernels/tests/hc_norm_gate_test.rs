//! Parity tests for fused Metal HyperConn post-norm and RMSNorm+gate kernels.

use tessera_kernels as _;
use tessera_metal_kernels as _;

use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName, EntryKind, Graph, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Pins, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Model, Norm, Port, Vector, Weights};

const HC: DimName = DimName::named("Hc");
const GRP: DimName = DimName::named("Grp");
const GRP_W: DimName = DimName::named("GrpW");
const HEADS_D: DimName = DimName::named("HeadsD");
const HDIM: DimName = DimName::named("HDim");

#[derive(Weights)]
struct GateNormW {
    #[shape(HEADS_D)]
    d: Vector,
    #[shape(Hidden)]
    norm: Vector,
}

#[derive(Weights)]
struct GainW {
    #[shape(HC * Hidden)]
    gain: Vector,
}

#[derive(Weights)]
struct NormW {
    #[shape(Hidden)]
    w: Norm,
}

fn port(ty: TensorType) -> Port {
    Port {
        role: Role::Logits,
        ty,
    }
}

fn fill(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * 0.5).collect())
}

fn hc_graph(hc: u64, hidden: u64, gated: bool, with_norm: bool) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(HC, hc),
        Dim::fixed(Hidden, hidden),
    ]);
    let gw = with_norm.then(|| tessera_trace::declare::<GainW>(&m));
    let h_ty = TensorType::new([Rows, HC, Hidden], DType::F32);
    let y_ty = TensorType::new([Rows, Hidden], DType::F32);
    let i_ty = TensorType::new([Rows, HC], DType::F32);
    let g_ty = TensorType::new(vec![DimExpr::from(Rows), DimExpr::Const(1)], DType::F32);
    let (hyper, y_eff, inj) = if gated {
        let [hyper, y, inj, y2, gate] = m.entry(
            EntryKind::Forward,
            [
                port(h_ty),
                port(y_ty.clone()),
                port(i_ty),
                port(y_ty),
                port(g_ty),
            ],
        );
        let g = gate.act(Act::Sigmoid).expand(1, Hidden);
        (hyper, y.add(&y2.mul(&g)), inj)
    } else {
        let [hyper, y, inj] = m.entry(EntryKind::Forward, [port(h_ty), port(y_ty), port(i_ty)]);
        (hyper, y, inj)
    };
    let y_ex = y_eff
        .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
        .expand(1, HC);
    let i_ex = inj
        .reshape(vec![Rows.into(), HC.into(), 1u64.into()])
        .expand(2, Hidden);
    let post = hyper.add(&y_ex.mul(&i_ex));
    if let Some(gw) = gw {
        let r = post.rms(1e-6).reshape(vec![Rows.into(), HC * Hidden]);
        let hn = r.add(&r.mul_vector(&gw.gain));
        m.finish([(Role::Logits, &hn), (Role::Logits, &post)])
    } else {
        m.finish([(Role::Logits, &post)])
    }
}

fn norm_gate_graph(width: u64, silu: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 512), Dim::fixed(Hidden, width)]);
    let nw: NormW = tessera_trace::declare(&m);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let [x, z] = m.entry(EntryKind::Forward, [port(ty.clone()), port(ty)]);
    let act = if silu { Act::Silu } else { Act::Sigmoid };
    let out = x.rms_norm(&nw.w, 1e-6).mul(&z.act(act));
    m.finish([(Role::Logits, &out)])
}

#[test]
fn hc_post_norm_parity() {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| Device::guess(s).platform.backend == "metal")
    else {
        return;
    };
    let mut rng = Noise(0x4c90_1234);
    for &(rows, hc, hidden, gated, with_norm, bf16_gain) in &[
        (2usize, 4usize, 2048usize, false, true, false),
        (2, 4, 2048, true, true, true),
        (3, 4, 131, true, true, false),
        (2, 4, 2048, true, false, false),
        (3, 4, 131, true, false, false),
    ] {
        let g = hc_graph(hc as u64, hidden as u64, gated, with_norm);
        let form = if bf16_gain { BF16_FORM } else { F32_FORM };
        let dev = Device::guess(&settings).pinned(Pins::all(form));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let want_entry = match (with_norm, gated) {
            (true, true) => "mhcp_post_norm_gated",
            (true, false) => "mhcp_post_norm_plain",
            (false, true) => "mhcp_post_gated",
            _ => unreachable!(),
        };
        let entries: Vec<_> = plan
            .steps
            .iter()
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { entry, .. } => Some(entry),
                Source::Made(_) => None,
            })
            .collect();
        assert_eq!(
            entries,
            [want_entry],
            "{rows}x{hc}x{hidden} g={gated} n={with_norm}"
        );

        let mut ins = vec![
            fill(vec![rows, hc, hidden], &mut rng),
            fill(vec![rows, hidden], &mut rng),
            fill(vec![rows, hc], &mut rng),
        ];
        if gated {
            ins.push(fill(vec![rows, hidden], &mut rng));
            ins.push(fill(vec![rows, 1], &mut rng));
        }
        let weights = if with_norm {
            let w = fill(vec![hc * hidden], &mut rng);
            vec![Tensor::f32(
                w.shape.clone(),
                form.roundtrip(w.floats().unwrap()),
            )]
        } else {
            vec![]
        };
        let want = run(&g, &weights, 0, &ins).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        if let Some(w) = weights.first() {
            runner.load(0, w.view()).unwrap();
        }
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap();
        for (idx, (g_t, w_t)) in got.iter().zip(&want).enumerate() {
            let off = max_abs_diff(g_t.floats().unwrap(), w_t.floats().unwrap());
            assert!(off < 5e-4, "out[{idx}] {rows}x{hc}x{hidden}: off {off:e}");
        }
    }
}

fn gate_norm_graph(groups: u64, width: u64, heads: u64, head_dim: u64, has_d: bool) -> Graph {
    let total = groups * width;
    let m = Model::new(vec![
        Dim::bounded(Rows, 256),
        Dim::fixed(Hidden, total),
        Dim::fixed(GRP, groups),
        Dim::fixed(GRP_W, width),
        Dim::fixed(HEADS_D, heads),
        Dim::fixed(HDIM, head_dim),
    ]);
    let w: GateNormW = tessera_trace::declare(&m);
    let ty_h = TensorType::new([Rows, HEADS_D, HDIM], DType::F32);
    let ty_f = TensorType::new([Rows, Hidden], DType::F32);
    let out = if has_d {
        let [scan, x, gate] = m.entry(
            EntryKind::Forward,
            [port(ty_h.clone()), port(ty_h), port(ty_f)],
        );
        let d_exp =
            w.d.stored()
                .reshape(vec![HEADS_D.into(), 1u64.into()])
                .expand(1, HDIM);
        scan.add(&x.mul(&d_exp))
            .reshape(vec![Rows.into(), Hidden.into()])
            .mul(&gate.act(Act::Silu))
            .reshape(vec![Rows.into(), GRP.into(), GRP_W.into()])
            .rms(1e-5)
            .reshape(vec![Rows.into(), Hidden.into()])
            .mul_vector(&w.norm)
    } else {
        let [scan, gate] = m.entry(EntryKind::Forward, [port(ty_f.clone()), port(ty_f)]);
        scan.mul(&gate.act(Act::Silu))
            .reshape(vec![Rows.into(), GRP.into(), GRP_W.into()])
            .rms(1e-5)
            .reshape(vec![Rows.into(), Hidden.into()])
            .mul_vector(&w.norm)
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn gate_norm_parity() {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| Device::guess(s).platform.backend == "metal")
    else {
        return;
    };
    let mut rng = Noise(0x6a7e_9001);
    for &(rows, groups, width, heads, head_dim, has_d, bf16, want_entry) in &[
        (
            1usize,
            8usize,
            512usize,
            64usize,
            64usize,
            true,
            true,
            "mng_post_w1",
        ),
        (4, 8, 512, 64, 64, true, false, "mng_post_w1"),
        (40, 8, 512, 64, 64, true, true, "mng_post_w4"),
        (4, 4, 256, 16, 64, false, true, "mng_post_w1"),
        (80, 4, 384, 24, 64, true, false, "mng_post_w4"),
    ] {
        let total = groups * width;
        let g = gate_norm_graph(
            groups as u64,
            width as u64,
            heads as u64,
            head_dim as u64,
            has_d,
        );
        let form = if bf16 { BF16_FORM } else { F32_FORM };
        let dev = Device::guess(&settings).pinned(Pins::all(form));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let entries: Vec<_> = plan
            .steps
            .iter()
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { entry, .. } => Some(entry),
                Source::Made(_) => None,
            })
            .collect();
        assert_eq!(entries, [want_entry], "{rows}x{groups}x{width} d={has_d}");
        let d_raw = fill(vec![heads], &mut rng);
        let d_w = Tensor::f32(d_raw.shape.clone(), form.roundtrip(d_raw.floats().unwrap()));
        let n_raw = fill(vec![total], &mut rng);
        let n_w = Tensor::f32(n_raw.shape.clone(), form.roundtrip(n_raw.floats().unwrap()));
        let ins = if has_d {
            vec![
                fill(vec![rows, heads, head_dim], &mut rng),
                fill(vec![rows, heads, head_dim], &mut rng),
                fill(vec![rows, total], &mut rng),
            ]
        } else {
            vec![
                fill(vec![rows, total], &mut rng),
                fill(vec![rows, total], &mut rng),
            ]
        };
        let want = run(&g, &[d_w.clone(), n_w.clone()], 0, &ins).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        if has_d {
            runner.load(0, d_w.view()).unwrap();
        }
        runner.load(1, n_w.view()).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 5e-4, "{rows}x{groups}x{width} d={has_d}: off {off:e}");
    }
}

#[test]
fn norm_gate_parity() {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| Device::guess(s).platform.backend == "metal")
    else {
        return;
    };
    let mut rng = Noise(0x9a7e_5678);
    for &(rows, width, silu, bf16_w, want_entry) in &[
        (32usize, 128usize, true, false, "mng_w1"),
        (32, 128, false, true, "mng_w1"),
        (300, 128, true, true, "mng_w4"),
        (16, 256, true, false, "mng_w1"),
        (300, 256, false, false, "mng_w4"),
    ] {
        let g = norm_gate_graph(width as u64, silu);
        let form = if bf16_w { BF16_FORM } else { F32_FORM };
        let dev = Device::guess(&settings).pinned(Pins::all(form));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let entries: Vec<_> = plan
            .steps
            .iter()
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { entry, .. } => Some(entry),
                Source::Made(_) => None,
            })
            .collect();
        assert_eq!(entries, [want_entry], "{rows}x{width} silu={silu}");
        let w_raw = fill(vec![width], &mut rng);
        let w = Tensor::f32(w_raw.shape.clone(), form.roundtrip(w_raw.floats().unwrap()));
        let x = fill(vec![rows, width], &mut rng);
        let z = fill(vec![rows, width], &mut rng);
        let want = run(&g, std::slice::from_ref(&w), 0, &[x.clone(), z.clone()]).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w.view()).unwrap();
        let got = runner.run(&[x.view(), z.view()]).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 5e-4, "{rows}x{width} silu={silu}: off {off:e}");
    }
}
