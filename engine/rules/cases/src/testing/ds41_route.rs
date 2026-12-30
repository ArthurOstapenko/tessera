//! Graph builder and parity helpers for DeepSeek-V4.1 sqrt-softplus router tests.

use tessera_graph::DimName::{Experts, Rows, TopK};
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, Port, Role, Row, Select,
    Stage, TensorType, View,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins};
use tessera_lower::{Device, Limits, LowerPlatform, Settings, lower};
use tessera_run::open;
use tessera_testkit::graphs::{push_input, push_node};
use tessera_testkit::{Noise, max_abs_diff};

/// Tiny graph builder for DeepSeek-V4.1 router tests.
pub struct B(pub Graph, Vec<Port>);

impl B {
    pub fn new(dims: Vec<Dim>) -> Self {
        Self(Graph::new(dims), Vec::new())
    }
    pub fn port(&mut self, sh: &[DimExpr], dt: DType) -> NodeId {
        let ty = TensorType::new(sh.to_vec(), dt);
        push_input(&mut self.0, &mut self.1, ty, Role::Tokens)
    }
    pub fn n(&mut self, op: Op, args: Vec<NodeId>, sh: &[DimExpr], dt: DType) -> NodeId {
        push_node(&mut self.0, op, args, TensorType::new(sh.to_vec(), dt))
    }
    pub fn f(&mut self, op: Op, args: Vec<NodeId>, sh: &[DimExpr]) -> NodeId {
        self.n(op, args, sh, DType::F32)
    }
    pub fn rs(&mut self, s: Vec<Stage>, a: Vec<NodeId>, sh: &[DimExpr]) -> NodeId {
        self.f(Op::Row(Row(s)), a, sh)
    }
    pub fn r(&mut self, s: Stage, a: Vec<NodeId>, sh: &[DimExpr]) -> NodeId {
        self.rs(vec![s], a, sh)
    }
    pub fn finish(mut self, outs: &[(Role, NodeId)]) -> Graph {
        let outputs = outs
            .iter()
            .map(|&(role, node)| Output { role, node })
            .collect();
        self.0.entries.push(Entry {
            kind: EntryKind::Step,
            inputs: self.1,
            outputs,
        });
        self.0
    }
}

/// Builds the sqrt-softplus router subgraph inside `b`.
pub fn route_core(
    b: &mut B,
    raw: NodeId,
    bt: NodeId,
    vl: Option<(NodeId, NodeId)>,
    gd: Option<(NodeId, NodeId, u32, u64)>,
    (fused, norm, temp): (bool, bool, f32),
) -> (NodeId, NodeId) {
    let (re, rk) = ([Rows.into(), Experts.into()], [Rows.into(), TopK.into()]);
    let r1 = [Rows.into(), 1u64.into()];
    let mut st = Vec::new();
    if (temp - 1.0).abs() > f32::EPSILON {
        st.push(Stage::Scale(1.0 / temp));
    }
    let (s_up, s_dn) = (f32::from_bits(227u32 << 23), f32::from_bits(77u32 << 23));
    st.extend([
        Stage::Act(Act::Softplus),
        Stage::Scale(s_up),
        Stage::Act(Act::SignedSqrt),
        Stage::Scale(s_dn),
    ]);
    let sc = b.rs(st, vec![raw], &re);
    let exp = Op::View(View::Expand {
        axis: 1,
        to: Experts.into(),
    });
    let biased = if let Some((bv, mk)) = vl {
        let tm = b.f(exp.clone(), vec![mk], &re);
        let inv = b.rs(vec![Stage::Scale(-1.0), Stage::Shift(1.0)], vec![mk], &r1);
        let vm = b.f(exp.clone(), vec![inv], &re);
        if fused {
            let p1 = b.rs(vec![Stage::Add, Stage::Mul], vec![sc, bv, vm], &re);
            let s = vec![Stage::Add, Stage::Mul, Stage::Add];
            b.rs(s, vec![sc, bt, tm, p1], &re)
        } else {
            let a0 = b.r(Stage::Add, vec![sc, bt], &re);
            let a1 = b.r(Stage::Add, vec![sc, bv], &re);
            let p0 = b.r(Stage::Mul, vec![a0, tm], &re);
            let p1 = b.r(Stage::Mul, vec![a1, vm], &re);
            b.r(Stage::Add, vec![p0, p1], &re)
        }
    } else {
        b.r(Stage::Add, vec![sc, bt], &re)
    };
    let biased = if let Some((g, tok, bos_id, tok_off)) = gd {
        let tr = if tok_off > 0 {
            DimExpr::Const(64 + tok_off)
        } else {
            Rows.into()
        };
        let (t0, t1) = ([tr.clone()], [tr, 1u64.into()]);
        let tf = b.f(Op::Cast(DType::F32), vec![tok], &t0);
        let d = if bos_id == 0 {
            tf
        } else {
            let s = b.r(Stage::Shift(-(bos_id as f32)), vec![tf], &t0);
            b.r(Stage::Mul, vec![s, s], &t0)
        };
        let cl = b.r(Stage::Min(1.0), vec![d], &t0);
        let mut nb = b.f(Op::View(View::Reshape(t1.to_vec().into())), vec![cl], &t1);
        if tok_off > 0 {
            let sl = View::Slice {
                axis: 0,
                start: DimExpr::Const(tok_off),
                len: Rows.into(),
            };
            nb = b.f(Op::View(sl), vec![nb], &r1);
        }
        let nbe = b.f(exp, vec![nb], &re);
        let pen = b.r(Stage::Mul, vec![nbe, g], &re);
        b.r(Stage::Add, vec![biased, pen], &re)
    } else {
        biased
    };
    let topk = Op::Select(Select::TopK { k: TopK.into() });
    let ids = b.n(topk, vec![biased], &rk, DType::U32);
    let pk = b.f(Op::Select(Select::Take), vec![sc, ids], &rk);
    let pk = if norm {
        b.r(Stage::UnitSum, vec![pk], &rk)
    } else {
        pk
    };
    (b.r(Stage::Scale(1.5), vec![pk], &rk), ids)
}

/// Builds a standalone sqrt-softplus router graph.
pub fn route_graph(
    (e, k): (u64, u64),
    (vl, fused, norm): (bool, bool, bool),
    temp: f32,
    bos: Option<(u32, u64)>,
) -> Graph {
    let dims = vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Experts, e),
        Dim::fixed(TopK, k),
    ];
    let mut b = B::new(dims);
    let (re, ev) = ([Rows.into(), Experts.into()], [Experts.into()]);
    let r1 = [Rows.into(), 1u64.into()];
    let off = bos.map_or(0, |(_, o)| o);
    let tr = if off > 0 {
        DimExpr::Const(64 + off)
    } else {
        Rows.into()
    };
    let t0 = [tr];
    let (raw, bt) = (b.port(&re, DType::F32), b.port(&ev, DType::F32));
    let vl_in = vl.then(|| (b.port(&ev, DType::F32), b.port(&r1, DType::F32)));
    let gd_in = bos.map(|(id, o)| (b.port(&ev, DType::F32), b.port(&t0, DType::U32), id, o));
    let (gates, ids) = route_core(&mut b, raw, bt, vl_in, gd_in, (fused, norm, temp));
    b.finish(&[(Role::Logits, gates), (Role::Tokens, ids)])
}

fn fill(rng: &mut Noise, n: usize, s: f32, bias: f32, bf16: bool) -> Vec<f32> {
    let v: Vec<f32> = (0..n).map(|_| rng.draw() * s + bias).collect();
    if bf16 { BF16_FORM.roundtrip(&v) } else { v }
}

/// Builds a device pinned to `f32` or `bf16` router IO.
pub fn dev(plat: LowerPlatform, bf16: bool) -> Device {
    let io = if bf16 { BF16_FORM } else { F32_FORM };
    Device::default()
        .on(plat)
        .pinned(Pins::default().activations(io).outputs(io))
}

/// Builds the router inputs for one parity case.
fn route_inputs(
    rng: &mut Noise,
    e: usize,
    rows: usize,
    vl: bool,
    bos: Option<u32>,
    bf16: bool,
    tie: bool,
) -> Vec<Tensor> {
    let off = u64::from(bos == Some(5)) * 3;
    let mut rv = if tie && rows == 1 {
        BF16_FORM.roundtrip(&vec![1.0f32; rows * e])
    } else {
        let mut v = fill(rng, rows * e, 6.0, -2.0, bf16);
        v[0] = -40.0;
        if tie {
            v[..e].fill(1.0);
        }
        v
    };
    if tie && bf16 {
        rv = BF16_FORM.roundtrip(&rv);
    }
    let mut bt = if tie {
        vec![0.25f32; e]
    } else {
        fill(rng, e, 0.5, 0.0, bf16)
    };
    if bos.is_some() && !tie {
        bt[355.min(e - 1)] = 50.0;
    }
    let mut ins = vec![Tensor::f32(vec![rows, e], rv), Tensor::f32(vec![e], bt)];
    if vl {
        let mk: Vec<f32> = (0..rows).map(|r| ((r >> 1) & 1) as f32).collect();
        let mut bv = if tie {
            vec![0.25f32; e]
        } else {
            fill(rng, e, 0.5, 0.0, bf16)
        };
        if bos.is_some() && !tie {
            bv[355.min(e - 1)] = 50.0;
        }
        ins.extend([Tensor::f32(vec![e], bv), Tensor::f32(vec![rows, 1], mk)]);
    }
    if let Some(bos_id) = bos {
        let mut gd = vec![0.0f32; e];
        if !tie {
            gd[355.min(e - 1)] = -1.0e9;
        }
        let ntok = if off > 0 { 64 + off as usize } else { rows };
        let f =
            |r: usize| bos_id + u32::from(!r.is_multiple_of(2)) * (1 + u32::from(r > 1) * r as u32);
        let toks: Vec<u32> = (0..ntok).map(f).collect();
        ins.extend([Tensor::f32(vec![e], gd), Tensor::u32(vec![ntok], toks)]);
    }
    ins
}

fn metal_plat() -> LowerPlatform {
    let mut p = LowerPlatform::host(Limits::assumed());
    (p.backend, p.arch, p.units, p.bandwidth) = ("metal".into(), "applegpu_g15s".into(), 80, 800e9);
    p.limits.msl_bfloat = true;
    p
}

/// Verifies `rule` wins across the standard router lowering matrix.
pub fn check_route_lowers(p: LowerPlatform, rule: &str) {
    let cases = [
        (384, 6, true, true, 1.0, 1, None),
        (384, 6, true, true, 1.0, 3, Some(0)),
        (384, 6, true, true, 1.0, 48, Some(0)),
        (384, 6, false, true, 1.0, 3, Some(5)),
        (128, 3, false, true, 1.0, 5, None),
        (384, 6, true, false, 0.7, 2, None),
    ];
    for bf16 in [false, true] {
        let dev = dev(p.clone(), bf16);
        for (e, k, vl, norm, temp, rows, bos) in cases {
            let b = bos.map(|id| (id, u64::from(rows == 3 && !vl) * 3));
            let g = route_graph((e, k), (vl, false, norm), temp, b);
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert_eq!(names, [rule], "e={e} vl={vl} bf16={bf16} bos={bos:?}");
        }
    }
}

/// Verifies a Metal router rule lowers on mock GPU.
pub fn check_metal_route_lowers(rule: &str) {
    check_route_lowers(metal_plat(), rule);
}

/// One parity case for a fused router rule.
pub struct Case {
    pub e: usize,
    pub k: usize,
    pub vl: bool,
    pub norm: bool,
    pub temp: f32,
    pub rows: usize,
    pub bos: Option<u32>,
    pub bf16: bool,
    pub tie: bool,
}

/// Runs each case through `rule` and compares with the interpreter.
pub fn check_route_parity(settings: &Settings, rule: &str, cases: &[Case]) {
    let g0 = route_graph((384, 6), (true, false, true), 1.0, None);
    let p0 = lower(&g0, 0, &[(Rows, 3)], &Device::guess(settings)).unwrap();
    let plat = open(p0, settings).unwrap().platform();
    let mut rng = Noise(0x524F_5554);
    for c in cases {
        let off = u64::from(c.bos == Some(5)) * 3;
        let b = c.bos.map(|id| (id, off));
        let g = route_graph((c.e as u64, c.k as u64), (c.vl, false, c.norm), c.temp, b);
        let dev = dev(plat.clone().into(), c.bf16);
        let plan = lower(&g, 0, &[(Rows, c.rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        let ins = route_inputs(&mut rng, c.e, c.rows, c.vl, c.bos, c.bf16, c.tie);
        let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
        let want = if c.bf16 {
            let base = dev.without(rule);
            let bp = lower(&g, 0, &[(Rows, c.rows as u64)], &base).unwrap();
            open(bp, settings).unwrap().run(&vs).unwrap()
        } else {
            run(&g, &[], 0, &ins).unwrap()
        };
        let got = open(plan, settings).unwrap().run(&vs).unwrap();
        let (gi, wi) = (got[1].view(), want[1].view());
        assert_eq!(gi.as_u32().unwrap(), wi.as_u32().unwrap());
        if c.tie {
            let exp: Vec<u32> = (0..c.k as u32).collect();
            assert_eq!(&gi.as_u32().unwrap()[..c.k], &exp[..]);
        }
        let tol = if c.bf16 { 2e-2 } else { 1e-5 };
        let d = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(
            !d.is_nan() && d < tol,
            "e={} vl={} bf16={} rows={} tie={} err={d}",
            c.e,
            c.vl,
            c.bf16,
            c.rows,
            c.tie
        );
    }
}

/// Runs the Metal parity matrix for a fused router rule.
pub fn check_metal_route_parity(settings: &Settings, rule: &str) {
    let cases = [
        (true, true, 1.0f32, 1usize, None, false),
        (true, true, 1.0, 6, Some(0u32), false),
        (true, true, 1.0, 7, Some(0u32), false),
        (false, true, 1.0, 64, Some(5u32), false),
        (true, true, 1.0, 64, None, false),
        (false, true, 1.0, 6, Some(5u32), false),
        (true, false, 0.7, 7, None, false),
        (true, true, 1.0, 1, None, true),
    ];
    let mut all = Vec::new();
    for bf16 in [false, true] {
        for (vl, norm, temp, rows, bos, tie) in cases {
            all.push(Case {
                e: 384,
                k: 6,
                vl,
                norm,
                temp,
                rows,
                bos,
                bf16,
                tie,
            });
        }
    }
    check_route_parity(settings, rule, &all);
}
