//! Parity tests for fused AdaLN and gated residual.

use tessera_fused as _;
use tessera_graph::DimName::{Context, Hidden, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, Port, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Device, Pins, lower};
use tessera_rule_cases::testing::{gap, names};
use tessera_rules as _;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Model, Role, Tensor as Trace};

const EPS: f32 = 1e-6;

fn join(a: &Trace, b: &Trace) -> Trace {
    let swap = [0, 2, 1];
    a.permute(&swap).concat(&b.permute(&swap)).permute(&swap)
}

fn spread(v: &Trace, rows: DimExpr) -> Trace {
    let mut s = vec![Seqs.into(), 1u64.into()];
    s.push(Hidden.into());
    v.reshape(s).expand(1, rows)
}

fn tok(dims: Vec<DimExpr>) -> Port {
    let (role, ty) = (Role::Tokens, TensorType::new(dims, DType::F32));
    Port { role, ty }
}

fn fill(shape: Vec<usize>, form: &'static dyn Stored, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    let raw: Vec<f32> = (0..n).map(|_| rng.draw() * 0.5).collect();
    if form.name() == "f32" {
        Tensor::f32(shape, raw)
    } else {
        Tensor::f32(shape, form.unpack_all(&form.pack(&raw)))
    }
}

fn single_adaln_graph(seqs: u64, rows: u64, width: u64, has_shift: bool) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Rows, rows),
        Dim::fixed(Hidden, width),
    ]);
    let ports = [
        tok(vec![Seqs.into(), Rows.into(), Hidden.into()]),
        tok(vec![Seqs.into(), (3 * width).into()]),
    ];
    let [x, mods] = m.entry(EntryKind::Forward, ports).map(|t| t.scale(1.0));
    let n = x.center().rms(EPS);
    let sc = spread(&mods.slice(1, width, width), Rows.into());
    let mut out = n.mul(&sc).add(&n);
    if has_shift {
        let sh = spread(&mods.slice(1, 0u64, width), Rows.into());
        out = out.add(&sh);
    }
    m.finish([(Role::Logits, &out)])
}

fn seg_block_graph(seqs: u64, c_rows: u64, i_rows: u64, width: u64, segs: usize) -> Graph {
    let cond = if segs == 3 { 12u64 } else { 0u64 };
    let total = c_rows + i_rows + cond;
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Context, c_rows),
        Dim::fixed(Rows, i_rows),
        Dim::fixed(Hidden, width),
    ]);
    let xs_ty = || tok(vec![Seqs.into(), total.into(), Hidden.into()]);
    let md_ty = || tok(vec![Seqs.into(), (3 * width).into()]);
    let ports = [xs_ty(), xs_ty(), xs_ty(), md_ty(), md_ty(), md_ty()];
    let [xs, a, b, m0, m1, m2] = m.entry(EntryKind::Forward, ports).map(|t| t.scale(1.0));
    let adaln = |x: &Trace, md: &Trace, r: DimExpr| {
        let n = x.center().rms(EPS);
        let sc = spread(&md.slice(1, width, width), r.clone());
        let sh = spread(&md.slice(1, 0u64, width), r);
        n.mul(&sc).add(&n).add(&sh)
    };
    let n0 = adaln(&xs.slice(1, 0u64, Context), &m0, Context.into());
    let n1 = adaln(&xs.slice(1, Context, Rows), &m1, Rows.into());
    let mut norm = join(&n0, &n1);
    if segs == 3 {
        let n2 = adaln(&xs.slice(1, Context + Rows, cond), &m2, cond.into());
        norm = join(&norm, &n2);
    }
    let y = a.add(&b);
    let gate = |from: DimExpr, r: DimExpr, md: &Trace| {
        let g = spread(&md.slice(1, 2 * width, width), r.clone());
        let yp = y.slice(1, from.clone(), r.clone());
        norm.slice(1, from, r).add(&yp.mul(&g))
    };
    let g0 = gate(0u64.into(), Context.into(), &m0);
    let g1 = gate(Context.into(), Rows.into(), &m1);
    let mut out = join(&g0, &g1);
    if segs == 3 {
        out = join(&out, &gate(Context + Rows, cond.into(), &m2));
    }
    m.finish([(Role::Logits, &out)])
}

#[test]
fn adaln_single_parity() {
    let mut rng = Noise(3030);
    for (seqs, rows, width, shift) in [(1, 32, 256, true), (2, 17, 128, false), (1, 15, 30, true)] {
        let g = single_adaln_graph(seqs as u64, rows as u64, width as u64, shift);
        for form in [F32_FORM, BF16_FORM] {
            let shapes = [vec![seqs, rows, width], vec![seqs, 3 * width]];
            let ins = shapes.map(|sh| fill(sh, form, &mut rng));
            let want = run(&g, &[], 0, &ins).unwrap();
            let pins = Pins::all(F32_FORM).activations(form);
            for s in runs() {
                let dev = Device::guess(&s).pinned(pins.clone());
                let plan = lower(&g, 0, &[], &dev).unwrap();
                let ns = names(&plan);
                assert!(ns.contains(&"adaln"), "expected adaln in {ns:?}");
                let diff = gap(plan, &s, &[], &ins, &want);
                let tol = if form.name() == "f32" { 2e-4 } else { 3e-2 };
                assert!(diff < tol, "single shift={shift} w={width} diff={diff}");
            }
        }
    }
}

#[test]
fn seg_adaln_gated_parity() {
    let mut rng = Noise(4040);
    for (seqs, c_r, i_r, width, segs) in
        [(1, 16, 48, 256, 2), (2, 8, 24, 128, 3), (1, 5, 11, 30, 2)]
    {
        let total = c_r + i_r + if segs == 3 { 12 } else { 0 };
        let g = seg_block_graph(seqs as u64, c_r as u64, i_r as u64, width as u64, segs);
        for form in [F32_FORM, BF16_FORM] {
            let (xs, md) = (vec![seqs, total, width], vec![seqs, 3 * width]);
            let shapes = [xs.clone(), xs.clone(), xs, md.clone(), md.clone(), md];
            let ins = shapes.map(|sh| fill(sh, form, &mut rng));
            let want = run(&g, &[], 0, &ins).unwrap();
            let pins = Pins::all(F32_FORM).activations(form);
            for s in runs() {
                let dev = Device::guess(&s).pinned(pins.clone());
                let plan = lower(&g, 0, &[], &dev).unwrap();
                let ns = names(&plan);
                assert!(
                    ns.contains(&"seg_adaln")
                        && ns.contains(&"seg_gated_resid")
                        && !ns.contains(&"strided")
                        && !ns.contains(&"join"),
                    "expected seg_adaln + seg_gated_resid without strided/join, got {ns:?}"
                );
                let diff = gap(plan, &s, &[], &ins, &want);
                let tol = if form.name() == "f32" { 2e-4 } else { 4e-2 };
                assert!(diff < tol, "segs={segs} w={width} diff={diff}");
            }
        }
    }
}

#[test]
fn unaligned_mod_slice_parity() {
    let mut rng = Noise(5050);
    let (seqs, rows, width, stride) = (2usize, 9usize, 16u64, 50usize);
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs as u64),
        Dim::fixed(Rows, rows as u64),
        Dim::fixed(Hidden, width),
    ]);
    let x_ty = || tok(vec![Seqs.into(), Rows.into(), Hidden.into()]);
    let ports = [
        x_ty(),
        x_ty(),
        tok(vec![Seqs.into(), (stride as u64).into()]),
    ];
    let [x, y, mods] = m.entry(EntryKind::Forward, ports).map(|t| t.scale(1.0));
    let n = x.center().rms(EPS);
    let sc = spread(&mods.slice(1, 2u64, width), Rows.into());
    let sh = spread(&mods.slice(1, 18u64, width), Rows.into());
    let g = spread(&mods.slice(1, 34u64, width), Rows.into());
    let ad = n.mul(&sc).add(&n).add(&sh);
    let out = ad.add(&y.mul(&g));
    let g = m.finish([(Role::Logits, &out)]);
    let xs = vec![seqs, rows, width as usize];
    for form in [F32_FORM, BF16_FORM] {
        let shapes = [xs.clone(), xs.clone(), vec![seqs, stride]];
        let ins = shapes.map(|sh| fill(sh, form, &mut rng));
        let want = run(&g, &[], 0, &ins).unwrap();
        let pins = Pins::all(F32_FORM).activations(form);
        for s in runs() {
            let dev = Device::guess(&s).pinned(pins.clone());
            let plan = lower(&g, 0, &[], &dev).unwrap();
            let ns = names(&plan);
            assert!(
                ns.contains(&"adaln") && ns.contains(&"gated_resid"),
                "expected scalar fused fallback in {ns:?}"
            );
            let diff = gap(plan, &s, &[], &ins, &want);
            let tol = if form.name() == "f32" { 2e-4 } else { 4e-2 };
            assert!(diff < tol, "unaligned slice diff={diff}");
        }
    }
}

#[test]
fn adaln_suffix_row_rejected() {
    let mut rng = Noise(6060);
    let (seqs, rows, width) = (2usize, 2usize, 16usize);
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs as u64),
        Dim::fixed(Rows, rows as u64),
        Dim::fixed(Hidden, width as u64),
    ]);
    let x_ty = || tok(vec![Seqs.into(), Rows.into(), Hidden.into()]);
    let ports = [x_ty(), x_ty(), tok(vec![Rows.into(), Hidden.into()])];
    let [x, y, row_vec] = m.entry(EntryKind::Forward, ports).map(|t| t.scale(1.0));
    let n = x.center().rms(EPS);
    let ad = n.mul(&row_vec).add(&n);
    let out = ad.add(&y.mul(&row_vec));
    let g = m.finish([(Role::Logits, &out)]);
    let xs = vec![seqs, rows, width];
    let ins = [xs.clone(), xs, vec![rows, width]].map(|sh| fill(sh, F32_FORM, &mut rng));
    let want = run(&g, &[], 0, &ins).unwrap();
    for s in runs() {
        let plan = lower(&g, 0, &[], &Device::guess(&s)).unwrap();
        let ns = names(&plan);
        assert!(
            !ns.contains(&"adaln") && !ns.contains(&"gated_resid"),
            "2D per-row suffix broadcast must not lower to per-seq adaln/gated_resid: {ns:?}"
        );
        let diff = gap(plan, &s, &[], &ins, &want);
        assert!(diff < 2e-4, "suffix row broadcast diff={diff}");
    }
}
