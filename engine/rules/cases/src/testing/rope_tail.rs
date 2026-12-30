//! Shared partial-RoPE tail graph builder and Metal checks.

use tessera_graph::DimName::{HeadDim, Heads, Rows};
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Op, Output, PathSeg, Port, Role,
    Row, Stage, TensorType, View,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Pins, Plan, Platform, Settings, lower};
use tessera_run::open;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Model, Norm};

fn add(g: &mut Graph, op: Op, args: Vec<NodeId>, shape: Vec<DimExpr>) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    let ty = TensorType::new(shape, DType::F32);
    g.nodes.push(Node {
        op,
        args,
        ty,
        numerics: None,
    });
    id
}

/// Builds a partial-RoPE tail graph for lowering and parity tests.
pub fn rope_graph(
    heads: Option<u64>,
    nope: u64,
    rope: u64,
    inv: bool,
    shared: bool,
    expand_slice: Option<u64>,
) -> Graph {
    let (half, dim, sg) = (rope / 2, nope + rope, if inv { 1.0f32 } else { -1.0f32 });
    let mut dims = vec![Dim::bounded(Rows, 64), Dim::fixed(HeadDim, dim)];
    if let Some(h) = heads {
        dims.push(Dim::fixed(Heads, h));
    }
    let (mut g, mut ins) = (Graph::new(dims), Vec::new());
    let mut port = |sh: Vec<DimExpr>| {
        let p = ins.len() as u32;
        ins.push(Port {
            role: Role::Tokens,
            ty: TensorType::new(sh.clone(), DType::F32),
        });
        add(&mut g, Op::Input { entry: 0, port: p }, vec![], sh)
    };
    let x_sh = match heads {
        Some(_) => vec![Rows.into(), Heads.into(), HeadDim.into()],
        None => vec![Rows.into(), HeadDim.into()],
    };
    let cs_rows: DimExpr = match expand_slice {
        Some(off) => DimExpr::Add(Box::new(Rows.into()), Box::new(off.into())),
        None => Rows.into(),
    };
    let cs_in = vec![cs_rows.clone(), half.into()];
    let (x0, cos, sin) = (port(x_sh.clone()), port(cs_in.clone()), port(cs_in));
    let x = add(
        &mut g,
        Op::Row(Row(vec![Stage::Scale(1.0)])),
        vec![x0],
        x_sh.clone(),
    );
    let perm = Op::View(View::Permute(vec![1, 0, 2]));
    let use_expand = heads.is_some() && expand_slice.is_some();
    let (xw, pre, ax) = match (heads, use_expand) {
        (Some(_), true) => (x, vec![Rows.into(), Heads.into()], 2),
        (Some(_), false) => {
            let sh = vec![Heads.into(), Rows.into(), HeadDim.into()];
            (
                add(&mut g, perm.clone(), vec![x], sh),
                vec![Heads.into(), Rows.into()],
                2,
            )
        }
        (None, _) => (x, vec![Rows.into()], 1),
    };
    let cat = |t: &[DimExpr]| {
        pre.iter()
            .cloned()
            .chain(t.iter().cloned())
            .collect::<Vec<_>>()
    };
    let sl = |axis, start: u64, len: u64| {
        Op::View(View::Slice {
            axis,
            start: start.into(),
            len: len.into(),
        })
    };
    let rsh = |sh: &Vec<DimExpr>| Op::View(View::Reshape(sh.clone().into()));
    let (last, p_sh) = (pre.len() as u32 + 1, cat(&[half.into(), 2u64.into()]));
    let (h_sh, r_sh) = (cat(&[half.into(), 1u64.into()]), cat(&[rope.into()]));
    let rsl = add(&mut g, sl(ax, nope, rope), vec![xw], r_sh.clone());
    let pairs = add(&mut g, rsh(&p_sh), vec![rsl], p_sh.clone());
    let ev = add(&mut g, sl(last, 0, 1), vec![pairs], h_sh.clone());
    let od = add(&mut g, sl(last, 1, 1), vec![pairs], h_sh.clone());
    let mut wrap_cs = |src| {
        let mut t = if use_expand {
            let s1 = vec![cs_rows.clone(), 1u64.into(), half.into()];
            let e1 = add(&mut g, rsh(&s1), vec![src], s1);
            let s2 = vec![cs_rows.clone(), Heads.into(), half.into()];
            let e2 = add(
                &mut g,
                Op::View(View::Expand {
                    axis: 1,
                    to: Heads.into(),
                }),
                vec![e1],
                s2,
            );
            let s3 = vec![cs_rows.clone(), Heads.into(), half.into(), 1u64.into()];
            add(&mut g, rsh(&s3), vec![e2], s3)
        } else {
            let cs_sh = vec![cs_rows.clone(), half.into(), 1u64.into()];
            add(&mut g, rsh(&cs_sh), vec![src], cs_sh)
        };
        if let Some(off) = expand_slice {
            let sl_sh = if use_expand {
                vec![Rows.into(), Heads.into(), half.into(), 1u64.into()]
            } else {
                vec![Rows.into(), half.into(), 1u64.into()]
            };
            t = add(
                &mut g,
                Op::View(View::Slice {
                    axis: 0,
                    start: off.into(),
                    len: Rows.into(),
                }),
                vec![t],
                sl_sh,
            );
        }
        t
    };
    let (cv, sv) = (wrap_cs(cos), wrap_cs(sin));
    let mut rot_pair = |a, b, sc| {
        let p0 = add(
            &mut g,
            Op::Row(Row(vec![Stage::Mul])),
            vec![a, cv],
            h_sh.clone(),
        );
        let p1 = add(
            &mut g,
            Op::Row(Row(vec![Stage::Mul, Stage::Scale(sc)])),
            vec![b, sv],
            h_sh.clone(),
        );
        add(
            &mut g,
            Op::Row(Row(vec![Stage::Add])),
            vec![p0, p1],
            h_sh.clone(),
        )
    };
    let (re, ro) = (rot_pair(ev, od, sg), rot_pair(od, ev, -sg));
    let rr = add(&mut g, Op::View(View::Concat), vec![re, ro], p_sh);
    let rot = add(&mut g, rsh(&r_sh), vec![rr], r_sh);
    let nsl = add(&mut g, sl(ax, 0, nope), vec![xw], cat(&[nope.into()]));
    let jn = add(
        &mut g,
        Op::View(View::Concat),
        vec![nsl, rot],
        cat(&[HeadDim.into()]),
    );
    let out = if heads.is_some() && !use_expand {
        add(&mut g, perm, vec![jn], x_sh)
    } else {
        jn
    };
    let mut outputs = vec![Output {
        role: Role::Logits,
        node: out,
    }];
    if shared {
        outputs.push(Output {
            role: Role::Logits,
            node: x,
        });
    }
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ins,
        outputs,
    });
    g
}

fn assert_tail_plan(plan: &Plan, shared: bool, tag: &str) {
    let want = if shared {
        "metal_rope_tail_copy"
    } else {
        "metal_rope_tail_inplace"
    };
    let steps: Vec<_> = plan
        .steps
        .iter()
        .map(|s| (s.rule, s.kernel.name(), s.site.clone()))
        .collect();
    let tail: Vec<_> = plan
        .steps
        .iter()
        .filter(|s| s.rule == "metal_rope_tail")
        .collect();
    assert_eq!(tail.len(), 1, "{tag}: {steps:?}");
    assert_eq!(tail[0].kernel.name(), want, "{tag}: {steps:?}");
    assert!(
        plan.steps
            .iter()
            .all(|s| s.rule == "metal_rope_tail"
                || (s.rule == "map" && s.site.as_deref() == Some("n3"))),
        "{tag}: {steps:?}"
    );
}

fn rope_tail_forms() -> [(Option<u64>, u64, u64, Option<u64>); 4] {
    [
        (Some(64), 448, 64, None),
        (Some(32), 64, 64, None),
        (Some(32), 64, 64, Some(3)),
        (None, 448, 64, None),
    ]
}

/// Builds `(x, cos, sin)` inputs for `rope_graph`.
pub fn build_inputs(
    rng: &mut Noise,
    heads: Option<u64>,
    (nope, rope, sl): (u64, u64, Option<u64>),
    rows: usize,
    bf16: bool,
) -> [Tensor; 3] {
    let (dim, half) = ((nope + rope) as usize, (rope / 2) as usize);
    let total = rows * heads.unwrap_or(1) as usize * dim;
    let raw: Vec<f32> = (0..total).map(|_| rng.draw()).collect();
    let vals = if bf16 { BF16_FORM.roundtrip(&raw) } else { raw };
    let x_shape = match heads {
        Some(h) => vec![rows, h as usize, dim],
        None => vec![rows, dim],
    };
    let cs_rows = rows + sl.unwrap_or(0) as usize;
    let angles: Vec<f32> = (0..cs_rows * half).map(|_| rng.draw() * 3.0).collect();
    let (c_vals, s_vals): (Vec<f32>, Vec<f32>) =
        angles.into_iter().map(|a| (a.cos(), a.sin())).unzip();
    [
        Tensor::f32(x_shape, vals),
        Tensor::f32(vec![cs_rows, half], c_vals),
        Tensor::f32(vec![cs_rows, half], s_vals),
    ]
}

fn check_parity_case(
    settings: &Settings,
    rng: &mut Noise,
    (heads, nope, rope, sl): (Option<u64>, u64, u64, Option<u64>),
    (inv, shared, bf16): (bool, bool, bool),
    rows: usize,
) {
    let io = if bf16 { BF16_FORM } else { F32_FORM };
    let g = rope_graph(heads, nope, rope, inv, shared, sl);
    let dev = Device::guess(settings).pinned(Pins::default().activations(io).outputs(io));
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
    let tag =
        format!("rows={rows} heads={heads:?} inv={inv} shared={shared} bf16={bf16} sl={sl:?}");
    assert_tail_plan(&plan, shared, &tag);
    let ins = build_inputs(rng, heads, (nope, rope, sl), rows, bf16);
    let expected = run(&g, &[], 0, &ins).unwrap();
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let actual = open(plan, settings).unwrap().run(&views).unwrap();
    let limit = if bf16 { 2e-2 } else { 1e-5 };
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(&expected) {
        let diff = max_abs_diff(a.floats().unwrap(), e.floats().unwrap());
        assert!(diff < limit, "{tag} diff={diff}");
    }
}

fn rms_rope_graph(nope: u64, rope: u64, inv: bool, sl: Option<u64>) -> Graph {
    let (dim, half) = (nope + rope, rope / 2);
    let m = Model::new(vec![Dim::bounded(Rows, 128)]);
    let pt = |ds: Vec<DimExpr>| Port {
        role: Role::Tokens,
        ty: TensorType::new(ds, DType::F32),
    };
    let cs_r = match sl {
        Some(o) => Rows + o,
        None => Rows.into(),
    };
    let [x, c_in, s_in] = m.entry(
        EntryKind::Forward,
        [
            pt(vec![Rows.into(), dim.into()]),
            pt(vec![cs_r.clone(), half.into()]),
            pt(vec![cs_r, half.into()]),
        ],
    );
    let w = Norm::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![dim.into()], DType::F32),
    ));
    let (c, s) = match sl {
        Some(o) => (c_in.slice(0, o, Rows), s_in.slice(0, o, Rows)),
        None => (c_in, s_in),
    };
    let h = x.rms_norm(&w, 1e-6);
    let pairs = h
        .slice(1, nope, rope)
        .reshape(vec![Rows.into(), half.into(), 2u64.into()]);
    let (ev, od) = (pairs.slice(2, 0u64, 1u64), pairs.slice(2, 1u64, 1u64));
    let cs_sh = vec![Rows.into(), half.into(), 1u64.into()];
    let (c, s) = (c.reshape(cs_sh.clone()), s.reshape(cs_sh));
    let (sc, sn) = (if inv { 1.0 } else { -1.0 }, if inv { -1.0 } else { 1.0 });
    let re = ev.mul(&c).add(&od.mul(&s).scale(sc));
    let ro = od.mul(&c).add(&ev.mul(&s).scale(sn));
    let out = h
        .slice(1, 0u64, nope)
        .concat(&re.concat(&ro).reshape(vec![Rows.into(), rope.into()]));
    m.finish([(Role::Logits, &out)])
}

/// CPU-only lowering checks for `metal_rope_tail`.
pub fn check_lowers() {
    let plat = Platform::preset("metal", "applegpu_g15s").unwrap();
    let f32_dev = Device::default().on(plat.clone());
    let bf16_dev = Device::default()
        .on(plat)
        .pinned(Pins::default().activations(BF16_FORM).outputs(BF16_FORM));
    for (heads, nope, rope, sl) in rope_tail_forms() {
        for inv in [false, true] {
            for shared in [false, true] {
                let g = rope_graph(heads, nope, rope, inv, shared, sl);
                for rows in [1u64, 7, 64] {
                    for (tag, dev) in [("f32", &f32_dev), ("bf16", &bf16_dev)] {
                        let plan = lower(&g, 0, &[(Rows, rows)], dev).unwrap();
                        let label = format!(
                            "rows={rows} heads={heads:?} inv={inv} shared={shared} sl={sl:?} {tag}"
                        );
                        assert_tail_plan(&plan, shared, &label);
                    }
                }
            }
        }
    }
    let mut off_dev = f32_dev.clone();
    off_dev.knobs.parse("metal_rope_tail:rms_fuse=0").unwrap();
    for inv in [false, true] {
        for sl in [None, Some(3u64)] {
            let g = rms_rope_graph(448, 64, inv, sl);
            for dev in [&f32_dev, &bf16_dev] {
                let p = lower(&g, 0, &[(Rows, 5)], dev).unwrap();
                let st: Vec<_> = p.steps.iter().map(|s| (s.rule, s.kernel.name())).collect();
                assert_eq!(p.steps.len(), 1, "inv={inv} sl={sl:?}: {st:?}");
                assert_eq!(p.steps[0].kernel.name(), "metal_rms_rope_tail", "{st:?}");
            }
            let po = lower(&g, 0, &[(Rows, 5)], &off_dev).unwrap();
            assert!(
                po.steps
                    .iter()
                    .all(|s| s.kernel.name() != "metal_rms_rope_tail")
            );
        }
    }
}

/// Metal GPU parity checks for `metal_rope_tail`.
pub fn check_parity(settings: &Settings) {
    let mut rng = Noise(0x524F_5045);
    for form in rope_tail_forms() {
        for inv in [false, true] {
            for shared in [false, true] {
                for rows in [1usize, 7, 64] {
                    for bf16 in [false, true] {
                        check_parity_case(settings, &mut rng, form, (inv, shared, bf16), rows);
                    }
                }
            }
        }
    }
    for inv in [false, true] {
        for sl in [None, Some(3u64)] {
            let g = rms_rope_graph(448, 64, inv, sl);
            let wv: Vec<f32> = (0..512).map(|_| rng.draw() * 0.5 + 1.0).collect();
            for bf16 in [false, true] {
                let io = if bf16 { BF16_FORM } else { F32_FORM };
                let dev = Device::guess(settings).pinned(Pins::all(io).activations(io).outputs(io));
                let plan = lower(&g, 0, &[(Rows, 5)], &dev).unwrap();
                assert_eq!(plan.steps[0].kernel.name(), "metal_rms_rope_tail");
                let wt = Tensor::f32(
                    vec![512],
                    if bf16 {
                        BF16_FORM.roundtrip(&wv)
                    } else {
                        wv.clone()
                    },
                );
                let ins = build_inputs(&mut rng, None, (448, 64, sl), 5, bf16);
                let want = run(&g, std::slice::from_ref(&wt), 0, &ins).unwrap();
                let mut rt = open(plan, settings).unwrap();
                rt.load(0, wt.view()).unwrap();
                let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
                let got = rt.run(&vs).unwrap();
                let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
                assert!(
                    diff < if bf16 { 3e-2 } else { 1e-4 },
                    "rms_rope bf16={bf16} diff={diff}"
                );
            }
        }
    }
}
