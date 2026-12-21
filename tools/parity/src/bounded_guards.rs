//! Bounded-KV graph rewrite guard and preset tests.

use crate::bounded::frame;
use tessera_engine::testing::host_settings;
use tessera_engine::{BoundedKvMode, Engine, Graph, Op, Recipe, Role};
use tessera_graph::{
    Composite, Conv, DType, DimExpr, Mask, Node, NodeId, Pairs, PathSeg, Row as GraphRow, Select,
    Shape, Stage, TensorType, View, Weight as GraphWeight, verify,
};

/// Inserts `node` at `at`, shifting later node references.
fn insert_node(g: &mut Graph, at: usize, node: Node) -> NodeId {
    let bump = |id: &mut NodeId| {
        if id.0 as usize >= at {
            id.0 += 1;
        }
    };
    g.nodes.insert(at, node);
    for n in &mut g.nodes[at + 1..] {
        for a in &mut n.args {
            bump(a);
        }
    }
    for e in &mut g.entries {
        for o in &mut e.outputs {
            bump(&mut o.node);
        }
    }
    for r in &mut g.regions {
        if r.start.0 as usize > at {
            r.start.0 += 1;
        }
        if r.end.0 as usize > at {
            r.end.0 += 1;
        }
        for o in &mut r.outputs {
            bump(o);
        }
    }
    for k in 0..g.regions.len() {
        let (s, e) = (g.regions[k].start, g.regions[k].end);
        g.regions[k].inputs = g.reads(s, e);
    }
    NodeId(at as u32)
}

fn is_pos_input(g: &Graph, id: NodeId) -> bool {
    matches!(
        g.node(id).op,
        Op::Input { entry, port }
            if matches!(
                g.entries[entry as usize].inputs[port as usize].role,
                Role::Positions | Role::RopePositions | Role::Mrope
            )
    )
}

fn find_concat(g: &Graph, mut cur: NodeId) -> Option<usize> {
    while !matches!(g.node(cur).op, Op::View(View::Concat)) {
        match g.node(cur).op {
            Op::View(_) | Op::Cast(_) | Op::Row(_) => cur = g.node(cur).args[0],
            _ => return None,
        }
    }
    Some(cur.0 as usize)
}

fn reject_both(g: Graph) {
    verify(&g).unwrap();
    assert!(open_bounded_host(g.clone(), BoundedKvMode::Streaming).is_err());
    assert!(open_bounded_host(g, BoundedKvMode::Merge).is_err());
}

fn id_reshape(g: &mut Graph, at: usize, src: NodeId) -> NodeId {
    let ty = g.node(src).ty.clone();
    insert_node(
        g,
        at,
        Node {
            op: Op::View(View::Reshape(ty.shape.clone())),
            args: vec![src],
            ty,
            numerics: None,
        },
    )
}

fn retarget_append_zero(g: &mut Graph, app: usize) -> NodeId {
    let slots2 = id_reshape(g, app, g.nodes[app].args[1]);
    let app_n = &mut g.nodes[app + 1];
    app_n.op = Op::Append(0);
    app_n.args[1] = slots2;
    app_n.args[0]
}

/// Checks rewrite guards: Inkling2, hybrid/table RoPE, and shared writers.
pub fn bounded_check_rewrite_guards(
    mla_base: &Graph,
    table_rope_graphs: &[Graph],
    inkling: &Graph,
) {
    let open = |g: Graph, mode: BoundedKvMode| {
        Engine::open_bounded(g, 2048, &Recipe::default(), &host_settings(), frame(mode))
    };
    for mode in [BoundedKvMode::Streaming, BoundedKvMode::Merge] {
        let eng = open(inkling.clone(), mode).unwrap();
        let bp = eng.bounded_plan().unwrap();
        assert_eq!(bp.layers.len(), 8);
    }
    let attends: Vec<usize> = mla_base
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| matches!(n.op, Op::Attend(_)).then_some(i))
        .collect();
    assert_eq!(attends.len(), 2);
    let k0 = mla_base.nodes[attends[0]].args[1];
    let rewire = |replace_k: bool, replace_v: bool| {
        let mut g = mla_base.clone();
        if replace_k {
            g.nodes[attends[1]].args[1] = k0;
        }
        if replace_v {
            g.nodes[attends[1]].args[2] = k0;
        }
        for r in &mut g.regions {
            if r.start.0 <= k0.0 && k0.0 < r.end.0 && !r.outputs.contains(&k0) {
                r.outputs.push(k0);
            }
        }
        for k in 0..g.regions.len() {
            let (s, e) = (g.regions[k].start, g.regions[k].end);
            g.regions[k].inputs = g.reads(s, e);
        }
        verify(&g).unwrap();
        g
    };
    assert!(open(rewire(true, false), BoundedKvMode::Merge).is_err());
    assert!(open(rewire(false, true), BoundedKvMode::Merge).is_err());
    let eng = open(rewire(true, true), BoundedKvMode::Merge).unwrap();
    let bp = eng.bounded_plan().unwrap();
    assert_eq!((bp.layers.len(), bp.layers[0].readers), (1, 2));
    // Distinct writer to kept 0 with mismatched theta.
    {
        let mut g = mla_base.clone();
        let app2 = g.nodes[attends[1]].args[1].0 as usize;
        let mut stack = vec![retarget_append_zero(&mut g, app2)];
        let mut changed = false;
        while let Some(id) = stack.pop() {
            match &mut g.nodes[id.0 as usize].op {
                Op::Row(r) => {
                    for st in &mut r.0 {
                        if let Stage::Rope { theta, .. } = st {
                            *theta = 1234.0;
                            changed = true;
                        }
                    }
                    stack.extend_from_slice(&g.nodes[id.0 as usize].args);
                }
                Op::View(_) | Op::Cast(_) => stack.extend_from_slice(&g.nodes[id.0 as usize].args),
                _ => {}
            }
        }
        assert!(changed);
        verify(&g).unwrap();
        assert!(open(g, BoundedKvMode::Merge).is_err());
    }
    for g in table_rope_graphs {
        assert!(open(g.clone(), BoundedKvMode::Merge).is_err());
    }
    // Hybrid Stage::Rope left branch with table RoPE right.
    {
        let mut g = table_rope_graphs[0].clone();
        let pos = g
            .nodes
            .iter()
            .position(|n| {
                matches!(
                    n.op,
                    Op::Input { entry: 0, port }
                        if g.entries[0].inputs[port as usize].role == Role::Positions
                )
            })
            .map(|i| NodeId(i as u32))
            .unwrap();
        let att0 = g
            .nodes
            .iter()
            .position(|n| matches!(n.op, Op::Attend(_)))
            .unwrap();
        let mut cur = g.node(g.nodes[att0].args[1]).args[0];
        let concat_idx = loop {
            match g.node(cur).op {
                Op::View(View::Concat) => break cur.0 as usize,
                Op::View(_) | Op::Cast(_) | Op::Row(_) => cur = g.node(cur).args[0],
                _ => panic!("expected Concat on scaled MLA K path"),
            }
        };
        let left = g.nodes[concat_idx].args[0];
        let left_ty = g.node(left).ty.clone();
        let rope_id = insert_node(
            &mut g,
            concat_idx,
            Node {
                op: Op::Row(GraphRow(vec![Stage::Rope {
                    theta: 10_000.0,
                    pairs: Pairs::Adjacent,
                    turned: None,
                }])),
                args: vec![left, pos],
                ty: left_ty,
                numerics: None,
            },
        );
        g.nodes[concat_idx + 1].args[0] = rope_id;
        verify(&g).unwrap();
        assert!(open(g.clone(), BoundedKvMode::Streaming).is_err());
        assert!(open(g, BoundedKvMode::Merge).is_err());
    }
    check_pos_guards(mla_base, &table_rope_graphs[0]);
    check_r4_guards(mla_base, &table_rope_graphs[0]);
    check_r5_guards(mla_base);
    check_step_writers(mla_base);
}

fn open_bounded_host(g: Graph, mode: BoundedKvMode) -> Result<Engine, tessera_engine::Error> {
    Engine::open_bounded(g, 2048, &Recipe::default(), &host_settings(), frame(mode))
}

fn replace_uses(g: &mut Graph, from: NodeId, to: NodeId, after: usize) {
    for n in &mut g.nodes[after..] {
        for a in &mut n.args {
            if *a == from {
                *a = to;
            }
        }
    }
    for e in &mut g.entries {
        for o in &mut e.outputs {
            if o.node == from {
                o.node = to;
            }
        }
    }
    for r in &mut g.regions {
        for o in &mut r.outputs {
            if *o == from {
                *o = to;
            }
        }
    }
    for k in 0..g.regions.len() {
        let (s, e) = (g.regions[k].start, g.regions[k].end);
        g.regions[k].inputs = g.reads(s, e);
    }
}

/// Checks M1 reduction-wrapped table RoPE and M2 dual-rotation guards.
fn check_pos_guards(mla_base: &Graph, scaled_mla: &Graph) {
    // M1(a): Reshape + Max on Gather results.
    {
        let mut g = scaled_mla.clone();
        let gathers: Vec<usize> = g
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| {
                (matches!(n.op, Op::Select(Select::Gather)) && is_pos_input(&g, n.args[1]))
                    .then_some(i)
            })
            .collect();
        assert!(!gathers.is_empty());
        for idx in gathers.into_iter().rev() {
            let gid = NodeId(idx as u32);
            let ty = g.node(gid).ty.clone();
            let mut s1 = ty.shape.0.clone();
            let axis = s1.len() as u32;
            s1.push(DimExpr::Const(1));
            let ty1 = TensorType::new(Shape(s1.clone()), ty.dtype);
            let r_id = insert_node(
                &mut g,
                idx + 1,
                Node {
                    op: Op::View(View::Reshape(Shape(s1))),
                    args: vec![gid],
                    ty: ty1,
                    numerics: None,
                },
            );
            let m_id = insert_node(
                &mut g,
                idx + 2,
                Node {
                    op: Op::Max(axis),
                    args: vec![r_id],
                    ty,
                    numerics: None,
                },
            );
            replace_uses(&mut g, gid, m_id, idx + 3);
        }
        verify(&g).unwrap();
        assert!(open_bounded_host(g.clone(), BoundedKvMode::Streaming).is_err());
        assert!(open_bounded_host(g, BoundedKvMode::Merge).is_err());
    }
    // M1(b): Cast, Reshape, Max, Cast on Gather index.
    {
        let mut g = scaled_mla.clone();
        let pos_id = g
            .nodes
            .iter()
            .find_map(|n| {
                (matches!(n.op, Op::Select(Select::Gather)) && is_pos_input(&g, n.args[1]))
                    .then(|| n.args[1])
            })
            .unwrap();
        let at = pos_id.0 as usize + 1;
        let ty = g.node(pos_id).ty.clone();
        let f32_ty = TensorType::new(ty.shape.clone(), DType::F32);
        let mut s1 = ty.shape.0.clone();
        let axis = s1.len() as u32;
        s1.push(DimExpr::Const(1));
        let f32_1 = TensorType::new(Shape(s1.clone()), DType::F32);
        let c1 = insert_node(
            &mut g,
            at,
            Node {
                op: Op::Cast(DType::F32),
                args: vec![pos_id],
                ty: f32_ty.clone(),
                numerics: None,
            },
        );
        let r1 = insert_node(
            &mut g,
            at + 1,
            Node {
                op: Op::View(View::Reshape(Shape(s1))),
                args: vec![c1],
                ty: f32_1,
                numerics: None,
            },
        );
        let m1 = insert_node(
            &mut g,
            at + 2,
            Node {
                op: Op::Max(axis),
                args: vec![r1],
                ty: f32_ty,
                numerics: None,
            },
        );
        let c2 = insert_node(
            &mut g,
            at + 3,
            Node {
                op: Op::Cast(DType::U32),
                args: vec![m1],
                ty,
                numerics: None,
            },
        );
        for n in &mut g.nodes[at + 4..] {
            if matches!(n.op, Op::Select(Select::Gather)) && n.args[1] == pos_id {
                n.args[1] = c2;
            }
        }
        for k in 0..g.regions.len() {
            let (s, e) = (g.regions[k].start, g.regions[k].end);
            g.regions[k].inputs = g.reads(s, e);
        }
        verify(&g).unwrap();
        assert!(open_bounded_host(g.clone(), BoundedKvMode::Streaming).is_err());
        assert!(open_bounded_host(g, BoundedKvMode::Merge).is_err());
    }
    // M2: Zero-turned Rope on left Q/K Concat branch.
    {
        let mut g = mla_base.clone();
        let pos = g
            .nodes
            .iter()
            .enumerate()
            .find_map(|(i, _)| is_pos_input(&g, NodeId(i as u32)).then_some(NodeId(i as u32)))
            .unwrap();
        let mut concats = Vec::new();
        for n in &g.nodes {
            if !matches!(n.op, Op::Attend(_)) {
                continue;
            }
            for start in [n.args[0], g.node(n.args[1]).args[0]] {
                if let Some(ci) = find_concat(&g, start)
                    && !concats.contains(&ci)
                {
                    concats.push(ci);
                }
            }
        }
        assert!(!concats.is_empty());
        concats.sort_unstable();
        for ci in concats.into_iter().rev() {
            let left = g.nodes[ci].args[0];
            let left_ty = g.node(left).ty.clone();
            let rope_id = insert_node(
                &mut g,
                ci,
                Node {
                    op: Op::Row(GraphRow(vec![Stage::Rope {
                        theta: 10_000.0,
                        pairs: Pairs::Adjacent,
                        turned: Some(0),
                    }])),
                    args: vec![left, pos],
                    ty: left_ty,
                    numerics: None,
                },
            );
            g.nodes[ci + 1].args[0] = rope_id;
        }
        reject_both(g);
    }
}

/// Checks cross-region tables, stateless Conv, and view layouts.
fn check_r4_guards(mla_base: &Graph, scaled_mla: &Graph) {
    // M1(a): Layer 1 exports Gather tables to layer 2.
    {
        let mut g = scaled_mla.clone();
        let pos = (0..g.nodes.len())
            .find_map(|i| is_pos_input(&g, NodeId(i as u32)).then_some(NodeId(i as u32)))
            .unwrap();
        let gathers: Vec<NodeId> = g
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| {
                (matches!(n.op, Op::Select(Select::Gather)) && is_pos_input(&g, n.args[1]))
                    .then_some(NodeId(i as u32))
            })
            .collect();
        assert_eq!(gathers.len(), 4);
        replace_uses(&mut g, gathers[2], gathers[0], gathers[2].0 as usize + 1);
        replace_uses(&mut g, gathers[3], gathers[1], gathers[3].0 as usize + 1);
        for &exp in &gathers[..2] {
            for r in &mut g.regions {
                if r.start <= exp && exp < r.end && !r.outputs.contains(&exp) {
                    r.outputs.push(exp);
                }
            }
        }
        let att0 = g
            .nodes
            .iter()
            .position(|n| matches!(n.op, Op::Attend(_)))
            .unwrap();
        let mut concats: Vec<usize> =
            [g.nodes[att0].args[0], g.node(g.nodes[att0].args[1]).args[0]]
                .into_iter()
                .map(|s| find_concat(&g, s).unwrap())
                .collect();
        concats.sort_unstable();
        for ci in concats.into_iter().rev() {
            let right = g.nodes[ci].args[1];
            let rank = g.node(right).ty.rank();
            let mut raw = g.node(right).args[0];
            while !(g.node(raw).ty.rank() == rank
                && matches!(g.node(raw).op, Op::View(View::Slice { .. })))
            {
                raw = g.node(raw).args[0];
            }
            let r_ty = g.node(raw).ty.clone();
            let rope_id = insert_node(
                &mut g,
                ci,
                Node {
                    op: Op::Row(GraphRow(vec![Stage::Rope {
                        theta: 10_000.0,
                        pairs: Pairs::Adjacent,
                        turned: None,
                    }])),
                    args: vec![raw, pos],
                    ty: r_ty,
                    numerics: None,
                },
            );
            g.nodes[ci + 1].args[1] = rope_id;
        }
        reject_both(g);
    }
    // M1(b): Wrap Gather tables in a 1-tap stateless Conv.
    {
        let mut g = scaled_mla.clone();
        let gathers: Vec<usize> = g
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| {
                (matches!(n.op, Op::Select(Select::Gather)) && is_pos_input(&g, n.args[1]))
                    .then_some(i)
            })
            .collect();
        assert!(!gathers.is_empty());
        for idx in gathers.into_iter().rev() {
            let gid = NodeId(idx as u32);
            let ty = g.node(gid).ty.clone();
            let c = ty.shape.0[1].clone();
            let w_ty = TensorType::new(Shape(vec![c.clone(), DimExpr::Const(1)]), ty.dtype);
            let w_idx = g.weights.len() as u32;
            g.weights.push(GraphWeight {
                path: vec![PathSeg::Field(format!("id_conv_{idx}"))],
                ty: w_ty.clone(),
            });
            let s3 = Shape(vec![DimExpr::Const(1), ty.shape.0[0].clone(), c]);
            let ty3 = TensorType::new(s3.clone(), ty.dtype);
            let w_id = insert_node(
                &mut g,
                idx + 1,
                Node {
                    op: Op::Weight(w_idx),
                    args: vec![],
                    ty: w_ty,
                    numerics: None,
                },
            );
            let r1 = insert_node(
                &mut g,
                idx + 2,
                Node {
                    op: Op::View(View::Reshape(s3)),
                    args: vec![gid],
                    ty: ty3.clone(),
                    numerics: None,
                },
            );
            let cv = insert_node(
                &mut g,
                idx + 3,
                Node {
                    op: Op::Conv(Conv {
                        dilation: 1,
                        state: None,
                        tree: false,
                    }),
                    args: vec![r1, w_id],
                    ty: ty3,
                    numerics: None,
                },
            );
            let r2 = insert_node(
                &mut g,
                idx + 4,
                Node {
                    op: Op::View(View::Reshape(ty.shape.clone())),
                    args: vec![cv],
                    ty,
                    numerics: None,
                },
            );
            replace_uses(&mut g, gid, r2, idx + 5);
        }
        reject_both(g);
    }
    // M2: Coordinate-changing views around MLA K Concat.
    {
        let mut g = mla_base.clone();
        let k_ins: Vec<usize> = g
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::Attend(_)))
            .map(|n| g.node(n.args[1]).args[0].0 as usize)
            .collect();
        assert_eq!(k_ins.len(), 2);
        for ki in k_ins.into_iter().rev() {
            let cc = g.nodes[ki].args[0];
            assert_eq!(g.node(cc).op, Op::View(View::Concat));
            let (lat, rot) = (g.node(cc).args[0], g.node(cc).args[1]);
            let dt = g.node(lat).ty.dtype;
            let rows_d = g.node(lat).ty.shape.0[0].clone();
            let mk_s = |a: u64, b: u64| Shape(vec![rows_d.clone(), a.into(), b.into()]);
            let (s28, s82, s81, s83, s38) =
                (mk_s(2, 8), mk_s(8, 2), mk_s(8, 1), mk_s(8, 3), mk_s(3, 8));
            let n1 = insert_node(
                &mut g,
                ki,
                Node {
                    op: Op::View(View::Reshape(s28.clone())),
                    args: vec![lat],
                    ty: TensorType::new(s28, dt),
                    numerics: None,
                },
            );
            let n2 = insert_node(
                &mut g,
                ki + 1,
                Node {
                    op: Op::View(View::Permute(vec![0, 2, 1])),
                    args: vec![n1],
                    ty: TensorType::new(s82, dt),
                    numerics: None,
                },
            );
            let n3 = insert_node(
                &mut g,
                ki + 2,
                Node {
                    op: Op::View(View::Reshape(s81.clone())),
                    args: vec![rot],
                    ty: TensorType::new(s81, dt),
                    numerics: None,
                },
            );
            let n4 = insert_node(
                &mut g,
                ki + 3,
                Node {
                    op: Op::View(View::Concat),
                    args: vec![n2, n3],
                    ty: TensorType::new(s83, dt),
                    numerics: None,
                },
            );
            let n5 = insert_node(
                &mut g,
                ki + 4,
                Node {
                    op: Op::View(View::Permute(vec![0, 2, 1])),
                    args: vec![n4],
                    ty: TensorType::new(s38, dt),
                    numerics: None,
                },
            );
            g.nodes[ki + 5].args[0] = n5;
        }
        reject_both(g);
    }
}

fn find_rope_row(g: &Graph, mut cur: NodeId) -> usize {
    loop {
        match &g.node(cur).op {
            Op::Row(r) if r.0.iter().any(|s| matches!(s, Stage::Rope { .. })) => {
                return cur.0 as usize;
            }
            Op::View(View::Concat) => cur = g.node(cur).args[1],
            Op::View(_) | Op::Cast(_) | Op::Row(_) => cur = g.node(cur).args[0],
            _ => panic!("expected Stage::Rope on path"),
        }
    }
}

fn set_rope_pos(g: &mut Graph, row_idx: usize, pos: NodeId) {
    let mut arg_idx = 1usize;
    let Op::Row(row) = g.nodes[row_idx].op.clone() else {
        panic!("expected Row");
    };
    for st in &row.0 {
        if matches!(st, Stage::Rope { .. }) {
            g.nodes[row_idx].args[arg_idx] = pos;
        }
        arg_idx += st.operands();
    }
}

/// Checks R5 path-exact RoPE, mixed consumers, and position-port guards.
fn check_r5_guards(mla_base: &Graph) {
    let attends: Vec<usize> = mla_base
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| matches!(n.op, Op::Attend(_)).then_some(i))
        .collect();
    assert_eq!(attends.len(), 2);

    // M1: Shared rotary node hidden behind non-preserving reshape.
    {
        let mut g = mla_base.clone();
        let ci = find_concat(&g, g.node(g.nodes[attends[0]].args[1]).args[0]).unwrap();
        let rot = g.nodes[ci].args[1];
        let dt = g.node(rot).ty.dtype;
        let rows_d = g.node(rot).ty.shape.0[0].clone();
        let s16 = Shape(vec![rows_d.clone(), 16u64.into()]);
        let s28 = Shape(vec![rows_d, 2u64.into(), 8u64.into()]);
        let c1 = insert_node(
            &mut g,
            ci,
            Node {
                op: Op::View(View::Concat),
                args: vec![rot, rot],
                ty: TensorType::new(s16.clone(), dt),
                numerics: None,
            },
        );
        let r1 = insert_node(
            &mut g,
            ci + 1,
            Node {
                op: Op::View(View::Reshape(s28.clone())),
                args: vec![c1],
                ty: TensorType::new(s28, dt),
                numerics: None,
            },
        );
        let r2 = insert_node(
            &mut g,
            ci + 2,
            Node {
                op: Op::View(View::Reshape(s16.clone())),
                args: vec![r1],
                ty: TensorType::new(s16, dt),
                numerics: None,
            },
        );
        g.nodes[ci + 3].args[0] = r2;
        reject_both(g);
    }

    // M2: Unbounded Back(64) layer sharing bounded rotary result.
    {
        let mut base = mla_base.clone();
        if let Op::Attend(a) = &mut base.nodes[attends[1]].op {
            a.mask = Mask::Back(64);
        }
        verify(&base).unwrap();
        for mode in [BoundedKvMode::Streaming, BoundedKvMode::Merge] {
            let eng = open_bounded_host(base.clone(), mode).unwrap();
            assert_eq!(eng.bounded_plan().unwrap().layers.len(), 1);
        }
        let c0 = find_concat(&base, base.node(base.nodes[attends[0]].args[1]).args[0]).unwrap();
        let c1 = find_concat(&base, base.node(base.nodes[attends[1]].args[1]).args[0]).unwrap();
        let rot0 = base.nodes[c0].args[1];
        base.nodes[c1].args[1] = rot0;
        for r in &mut base.regions {
            if r.start <= rot0 && rot0 < r.end && !r.outputs.contains(&rot0) {
                r.outputs.push(rot0);
            }
        }
        for k in 0..base.regions.len() {
            let (s, e) = (base.regions[k].start, base.regions[k].end);
            base.regions[k].inputs = base.reads(s, e);
        }
        reject_both(base);
    }

    // M3: Stage::Rope consuming Role::Slots instead of Role::Positions.
    for (patch_q, patch_k) in [(true, false), (false, true), (true, true)] {
        let mut g = mla_base.clone();
        let slots = g
            .nodes
            .iter()
            .position(|n| {
                matches!(
                    n.op,
                    Op::Input { entry: 0, port }
                        if g.entries[0].inputs[port as usize].role == Role::Slots
                )
            })
            .map(|i| NodeId(i as u32))
            .unwrap();
        if patch_q {
            let qr = find_rope_row(&g, g.nodes[attends[0]].args[0]);
            set_rope_pos(&mut g, qr, slots);
        }
        if patch_k {
            let kr = find_rope_row(&g, g.node(g.nodes[attends[0]].args[1]).args[0]);
            set_rope_pos(&mut g, kr, slots);
        }
        for k in 0..g.regions.len() {
            let (s, e) = (g.regions[k].start, g.regions[k].end);
            g.regions[k].inputs = g.reads(s, e);
        }
        reject_both(g);
    }
}

fn dup_step(base: &Graph) -> Graph {
    let mut g = base.clone();
    let shift = g.nodes.len() as u32;
    let new_entry = g.entries.len() as u32;
    let mut e1 = g.entries[0].clone();
    for o in &mut e1.outputs {
        o.node.0 += shift;
    }
    g.entries.push(e1);
    for n in &base.nodes {
        let mut node = n.clone();
        if let Op::Input { entry: 0, port } = node.op {
            node.op = Op::Input {
                entry: new_entry,
                port,
            };
        }
        for a in &mut node.args {
            a.0 += shift;
        }
        g.nodes.push(node);
    }
    for r in &base.regions {
        let mut reg = r.clone();
        reg.start.0 += shift;
        reg.end.0 += shift;
        for o in &mut reg.outputs {
            o.0 += shift;
        }
        for i in &mut reg.inputs {
            i.0 += shift;
        }
        g.regions.push(reg);
    }
    verify(&g).unwrap();
    g
}

/// Checks M3 cross-entry writers and aliased append equality.
fn check_step_writers(mla_base: &Graph) {
    // M3(b): Compatible duplicated two-Step MLA graph passes.
    let dup = dup_step(mla_base);
    let eng = open_bounded_host(dup.clone(), BoundedKvMode::Merge).unwrap();
    let bp = eng.bounded_plan().unwrap();
    assert_eq!((bp.layers.len(), bp.layers[0].readers), (2, 2));

    // M3(a): Step 2 adds conflicting Append(0), same theta.
    {
        let mut g = dup;
        let attends: Vec<usize> = g
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| matches!(n.op, Op::Attend(_)).then_some(i))
            .collect();
        assert_eq!(attends.len(), 4);
        let app = g.nodes[attends[3]].args[1].0 as usize;
        retarget_append_zero(&mut g, app);
        verify(&g).unwrap();
        assert!(open_bounded_host(g.clone(), BoundedKvMode::Streaming).is_err());
        assert!(open_bounded_host(g, BoundedKvMode::Merge).is_err());
    }

    // M3(c): First reader uses two distinct Append(0) nodes.
    {
        let mut g = mla_base.clone();
        let att0 = g
            .nodes
            .iter()
            .position(|n| matches!(n.op, Op::Attend(_)))
            .unwrap();
        let k_app = g.nodes[att0].args[1];
        let (k_in, slots, pos) = (
            g.node(k_app).args[0],
            g.node(k_app).args[1],
            g.node(k_app).args[2],
        );
        let app_ty = g.node(k_app).ty.clone();
        let slots2 = id_reshape(&mut g, att0, slots);
        let v_app = insert_node(
            &mut g,
            att0 + 1,
            Node {
                op: Op::Append(0),
                args: vec![k_in, slots2, pos],
                ty: app_ty,
                numerics: None,
            },
        );
        g.nodes[att0 + 2].args[2] = v_app;
        verify(&g).unwrap();
        assert!(open_bounded_host(g.clone(), BoundedKvMode::Streaming).is_err());
        assert!(open_bounded_host(g, BoundedKvMode::Merge).is_err());
    }

    // M3(d): Conflicting Append(0) read by Mask::Back(64) Attend.
    {
        let mut g = mla_base.clone();
        let attends: Vec<usize> = g
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| matches!(n.op, Op::Attend(_)).then_some(i))
            .collect();
        if let Op::Attend(a) = &mut g.nodes[attends[1]].op {
            a.mask = Mask::Back(64);
        }
        let app = g.nodes[attends[1]].args[1].0 as usize;
        retarget_append_zero(&mut g, app);
        verify(&g).unwrap();
        assert!(open_bounded_host(g.clone(), BoundedKvMode::Streaming).is_err());
        assert!(open_bounded_host(g, BoundedKvMode::Merge).is_err());
    }

    // M3(e): Non-global Mask::Back(64) Attend reading shared Append(0).
    {
        let mut g = mla_base.clone();
        let attends: Vec<usize> = g
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| matches!(n.op, Op::Attend(_)).then_some(i))
            .collect();
        let k0 = g.nodes[attends[0]].args[1];
        g.nodes[attends[1]].args[1] = k0;
        g.nodes[attends[1]].args[2] = k0;
        if let Op::Attend(a) = &mut g.nodes[attends[1]].op {
            a.mask = Mask::Back(64);
        }
        for r in &mut g.regions {
            if r.start <= k0 && k0 < r.end && !r.outputs.contains(&k0) {
                r.outputs.push(k0);
            }
        }
        for k in 0..g.regions.len() {
            let (s, e) = (g.regions[k].start, g.regions[k].end);
            g.regions[k].inputs = g.reads(s, e);
        }
        verify(&g).unwrap();
        assert!(open_bounded_host(g.clone(), BoundedKvMode::Streaming).is_err());
        assert!(open_bounded_host(g, BoundedKvMode::Merge).is_err());
    }
}

/// Checks bounded-KV rewrite across all small Step presets.
pub fn bounded_check_presets(presets: &[(&str, Graph)]) {
    let mut saw_ernie_cleared = false;
    for mode in [BoundedKvMode::Streaming, BoundedKvMode::Merge] {
        let (mut active, mut inactive, mut errs) = (0usize, Vec::new(), Vec::new());
        for (name, g) in presets {
            match open_bounded_host(g.clone(), mode) {
                Ok(eng) if eng.bounded_plan().is_some() => active += 1,
                Ok(_) => inactive.push(*name),
                Err(e) => errs.push(format!("{name} ({mode:?}): {e}")),
            }
            if mode == BoundedKvMode::Merge && *name == "ernie55" {
                let mut cleared = g.clone();
                cleared.regions.retain(|r| {
                    r.kind == Composite::Attention
                        && (r.start.0..r.end.0)
                            .any(|u| matches!(g.nodes[u as usize].op, Op::Attend(_)))
                });
                verify(&cleared).unwrap();
                for em in [BoundedKvMode::Streaming, BoundedKvMode::Merge] {
                    let eng = open_bounded_host(cleared.clone(), em).unwrap();
                    assert_eq!(eng.bounded_plan().unwrap().layers.len(), 1);
                }
                saw_ernie_cleared = true;
            }
        }
        assert!(
            errs.is_empty(),
            "mode={mode:?} total={} active={active} inactive={inactive:?} errs={errs:#?}",
            presets.len()
        );
        assert!(
            presets.len() >= 23 && active + inactive.len() == presets.len(),
            "mode={mode:?} presets={} active={active} inactive={inactive:?}",
            presets.len()
        );
        assert_eq!(inactive, ["ds41"]);
    }
    assert!(saw_ernie_cleared, "missing ernie55 preset");
}
