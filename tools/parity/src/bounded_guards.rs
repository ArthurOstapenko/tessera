//! Bounded-KV graph rewrite guard and preset tests.

use crate::bounded::frame;
use tessera_engine::testing::host_settings;
use tessera_engine::{BoundedKvMode, Engine, Graph, Op, Recipe, Role};
use tessera_graph::{
    Composite, Conv, DType, DimExpr, DimName, Mask, Node, NodeId, Pairs, PathSeg, Region,
    Row as GraphRow, Select, Shape, Stage, TensorType, View, Weight as GraphWeight, name_region,
    verify,
};

/// Recomputes every region's inputs.
fn reinput(g: &mut Graph) {
    for k in 0..g.regions.len() {
        let (s, e) = (g.regions[k].start, g.regions[k].end);
        g.regions[k].inputs = g.reads(s, e);
    }
}

/// Inserts a node at `at`, shifting later node references.
fn insert_node(g: &mut Graph, at: usize, op: Op, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    let bump = |id: &mut NodeId| {
        if id.0 as usize >= at {
            id.0 += 1;
        }
    };
    let numerics = None;
    g.nodes.insert(
        at,
        Node {
            op,
            args,
            ty,
            numerics,
        },
    );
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
    reinput(g);
    NodeId(at as u32)
}

/// Makes `id` an output of each region around `id`.
fn export(g: &mut Graph, id: NodeId) {
    for r in &mut g.regions {
        if r.start <= id && id < r.end && !r.outputs.contains(&id) {
            r.outputs.push(id);
        }
    }
}

fn attend_ids(g: &Graph) -> Vec<usize> {
    let attend = |(i, n): (usize, &Node)| matches!(n.op, Op::Attend(_)).then_some(i);
    g.nodes.iter().enumerate().filter_map(attend).collect()
}

/// The entry 0 input with `role`.
fn input(g: &Graph, role: Role) -> NodeId {
    let found = g.nodes.iter().position(|n| {
        matches!(n.op, Op::Input { entry: 0, port } if g.entries[0].inputs[port as usize].role == role)
    });
    NodeId(found.unwrap() as u32)
}

/// A one-stage RoPE row at theta 10000.
fn rope(turned: Option<u32>) -> Op {
    let (theta, pairs) = (10_000.0, Pairs::Adjacent);
    Op::Row(GraphRow(vec![Stage::Rope {
        theta,
        pairs,
        turned,
    }]))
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

/// Gathers whose index is a position input.
fn pos_gathers(g: &Graph) -> Vec<usize> {
    let gather = |(i, n): (usize, &Node)| {
        (matches!(n.op, Op::Select(Select::Gather)) && is_pos_input(g, n.args[1])).then_some(i)
    };
    g.nodes.iter().enumerate().filter_map(gather).collect()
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
    let op = Op::View(View::Reshape(ty.shape.clone()));
    insert_node(g, at, op, vec![src], ty)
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
    let open = open_bounded_host;
    for mode in [BoundedKvMode::Streaming, BoundedKvMode::Merge] {
        let eng = open(inkling.clone(), mode).unwrap();
        let bp = eng.bounded_plan().unwrap();
        assert_eq!(bp.layers.len(), 8);
    }
    let attends = attend_ids(mla_base);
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
        export(&mut g, k0);
        reinput(&mut g);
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
        let pos = input(&g, Role::Positions);
        let att0 = attend_ids(&g)[0];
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
        let rope_id = insert_node(&mut g, concat_idx, rope(None), vec![left, pos], left_ty);
        g.nodes[concat_idx + 1].args[0] = rope_id;
        reject_both(g);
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
    reinput(g);
}

/// `ty` with a trailing axis of 1, and that axis.
fn unit_axis(ty: &TensorType, dtype: DType) -> (Shape, TensorType, u32) {
    let mut s1 = ty.shape.0.clone();
    let axis = s1.len() as u32;
    s1.push(DimExpr::Const(1));
    let ty1 = TensorType::new(Shape(s1.clone()), dtype);
    (Shape(s1), ty1, axis)
}

/// Checks M1 reduction-wrapped table RoPE and M2 dual-rotation guards.
fn check_pos_guards(mla_base: &Graph, scaled_mla: &Graph) {
    // M1(a): Reshape + Max on Gather results.
    {
        let mut g = scaled_mla.clone();
        let gathers = pos_gathers(&g);
        assert!(!gathers.is_empty());
        for idx in gathers.into_iter().rev() {
            let gid = NodeId(idx as u32);
            let ty = g.node(gid).ty.clone();
            let (s1, ty1, axis) = unit_axis(&ty, ty.dtype);
            let r_id = insert_node(&mut g, idx + 1, Op::View(View::Reshape(s1)), vec![gid], ty1);
            let m_id = insert_node(&mut g, idx + 2, Op::Max(axis), vec![r_id], ty);
            replace_uses(&mut g, gid, m_id, idx + 3);
        }
        reject_both(g);
    }
    // M1(b): Cast, Reshape, Max, Cast on Gather index.
    {
        let mut g = scaled_mla.clone();
        let pos_id = g.nodes[pos_gathers(&g)[0]].args[1];
        let at = pos_id.0 as usize + 1;
        let ty = g.node(pos_id).ty.clone();
        let f32_ty = TensorType::new(ty.shape.clone(), DType::F32);
        let (s1, f32_1, axis) = unit_axis(&ty, DType::F32);
        let c1 = insert_node(
            &mut g,
            at,
            Op::Cast(DType::F32),
            vec![pos_id],
            f32_ty.clone(),
        );
        let r1 = insert_node(&mut g, at + 1, Op::View(View::Reshape(s1)), vec![c1], f32_1);
        let m1 = insert_node(&mut g, at + 2, Op::Max(axis), vec![r1], f32_ty);
        let c2 = insert_node(&mut g, at + 3, Op::Cast(DType::U32), vec![m1], ty);
        for n in &mut g.nodes[at + 4..] {
            if matches!(n.op, Op::Select(Select::Gather)) && n.args[1] == pos_id {
                n.args[1] = c2;
            }
        }
        reinput(&mut g);
        reject_both(g);
    }
    // M2: Zero-turned Rope on left Q/K Concat branch.
    {
        let mut g = mla_base.clone();
        let pos = (0..g.nodes.len() as u32)
            .map(NodeId)
            .find(|&id| is_pos_input(&g, id))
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
            let rope_id = insert_node(&mut g, ci, rope(Some(0)), vec![left, pos], left_ty);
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
        let pos = (0..g.nodes.len() as u32)
            .map(NodeId)
            .find(|&id| is_pos_input(&g, id))
            .unwrap();
        let gathers: Vec<NodeId> = pos_gathers(&g)
            .into_iter()
            .map(|i| NodeId(i as u32))
            .collect();
        assert_eq!(gathers.len(), 4);
        replace_uses(&mut g, gathers[2], gathers[0], gathers[2].0 as usize + 1);
        replace_uses(&mut g, gathers[3], gathers[1], gathers[3].0 as usize + 1);
        for &exp in &gathers[..2] {
            export(&mut g, exp);
        }
        let att0 = attend_ids(&g)[0];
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
            let rope_id = insert_node(&mut g, ci, rope(None), vec![raw, pos], r_ty);
            g.nodes[ci + 1].args[1] = rope_id;
        }
        reject_both(g);
    }
    // M1(b): Wrap Gather tables in a 1-tap stateless Conv.
    {
        let mut g = scaled_mla.clone();
        let gathers = pos_gathers(&g);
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
            let w_id = insert_node(&mut g, idx + 1, Op::Weight(w_idx), vec![], w_ty);
            let r1 = insert_node(
                &mut g,
                idx + 2,
                Op::View(View::Reshape(s3)),
                vec![gid],
                ty3.clone(),
            );
            let conv = Op::Conv(Conv {
                dilation: 1,
                state: None,
                tree: false,
            });
            let cv = insert_node(&mut g, idx + 3, conv, vec![r1, w_id], ty3);
            let back = Op::View(View::Reshape(ty.shape.clone()));
            let r2 = insert_node(&mut g, idx + 4, back, vec![cv], ty);
            replace_uses(&mut g, gid, r2, idx + 5);
        }
        reject_both(g);
    }
    // M2: Coordinate-changing views around MLA K Concat.
    {
        let mut g = mla_base.clone();
        let k_ins: Vec<usize> = attend_ids(&g)
            .into_iter()
            .map(|a| g.node(g.nodes[a].args[1]).args[0].0 as usize)
            .collect();
        assert_eq!(k_ins.len(), 2);
        for ki in k_ins.into_iter().rev() {
            let cc = g.nodes[ki].args[0];
            assert_eq!(g.node(cc).op, Op::View(View::Concat));
            let (lat, rot) = (g.node(cc).args[0], g.node(cc).args[1]);
            let dt = g.node(lat).ty.dtype;
            let rows_d = g.node(lat).ty.shape.0[0].clone();
            let mk_s = |a: u64, b: u64| Shape(vec![rows_d.clone(), a.into(), b.into()]);
            let ty = |s: &Shape| TensorType::new(s.clone(), dt);
            let (s28, s82, s81, s83, s38) =
                (mk_s(2, 8), mk_s(8, 2), mk_s(8, 1), mk_s(8, 3), mk_s(3, 8));
            let swap = || Op::View(View::Permute(vec![0, 2, 1]));
            let n1 = insert_node(
                &mut g,
                ki,
                Op::View(View::Reshape(s28.clone())),
                vec![lat],
                ty(&s28),
            );
            let n2 = insert_node(&mut g, ki + 1, swap(), vec![n1], ty(&s82));
            let n3 = insert_node(
                &mut g,
                ki + 2,
                Op::View(View::Reshape(s81.clone())),
                vec![rot],
                ty(&s81),
            );
            let n4 = insert_node(
                &mut g,
                ki + 3,
                Op::View(View::Concat),
                vec![n2, n3],
                ty(&s83),
            );
            let n5 = insert_node(&mut g, ki + 4, swap(), vec![n4], ty(&s38));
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

/// Sets a `Mask::Back(64)` on the attend at `at`.
fn back64(g: &mut Graph, at: usize) {
    if let Op::Attend(a) = &mut g.nodes[at].op {
        a.mask = Mask::Back(64);
    }
}

/// Checks R5 path-exact RoPE, mixed consumers, and position-port guards.
fn check_r5_guards(mla_base: &Graph) {
    let attends = attend_ids(mla_base);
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
        let ty = |s: &Shape| TensorType::new(s.clone(), dt);
        let c1 = insert_node(&mut g, ci, Op::View(View::Concat), vec![rot, rot], ty(&s16));
        let r1 = insert_node(
            &mut g,
            ci + 1,
            Op::View(View::Reshape(s28.clone())),
            vec![c1],
            ty(&s28),
        );
        let r2 = insert_node(
            &mut g,
            ci + 2,
            Op::View(View::Reshape(s16.clone())),
            vec![r1],
            ty(&s16),
        );
        g.nodes[ci + 3].args[0] = r2;
        reject_both(g);
    }

    // M2: Unbounded Back(64) layer sharing bounded rotary result.
    {
        let mut base = mla_base.clone();
        back64(&mut base, attends[1]);
        verify(&base).unwrap();
        for mode in [BoundedKvMode::Streaming, BoundedKvMode::Merge] {
            let eng = open_bounded_host(base.clone(), mode).unwrap();
            assert_eq!(eng.bounded_plan().unwrap().layers.len(), 1);
        }
        let c0 = find_concat(&base, base.node(base.nodes[attends[0]].args[1]).args[0]).unwrap();
        let c1 = find_concat(&base, base.node(base.nodes[attends[1]].args[1]).args[0]).unwrap();
        let rot0 = base.nodes[c0].args[1];
        base.nodes[c1].args[1] = rot0;
        export(&mut base, rot0);
        reinput(&mut base);
        reject_both(base);
    }

    // M3: Stage::Rope consuming Role::Slots instead of Role::Positions.
    for (patch_q, patch_k) in [(true, false), (false, true), (true, true)] {
        let mut g = mla_base.clone();
        let slots = input(&g, Role::Slots);
        if patch_q {
            let qr = find_rope_row(&g, g.nodes[attends[0]].args[0]);
            set_rope_pos(&mut g, qr, slots);
        }
        if patch_k {
            let kr = find_rope_row(&g, g.node(g.nodes[attends[0]].args[1]).args[0]);
            set_rope_pos(&mut g, kr, slots);
        }
        reinput(&mut g);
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
        let attends = attend_ids(&g);
        assert_eq!(attends.len(), 4);
        let app = g.nodes[attends[3]].args[1].0 as usize;
        retarget_append_zero(&mut g, app);
        reject_both(g);
    }

    // M3(c): First reader uses two distinct Append(0) nodes.
    {
        let mut g = mla_base.clone();
        let att0 = attend_ids(&g)[0];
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
            Op::Append(0),
            vec![k_in, slots2, pos],
            app_ty,
        );
        g.nodes[att0 + 2].args[2] = v_app;
        reject_both(g);
    }

    // M3(d): Conflicting Append(0) read by Mask::Back(64) Attend.
    {
        let mut g = mla_base.clone();
        let attends = attend_ids(&g);
        back64(&mut g, attends[1]);
        let app = g.nodes[attends[1]].args[1].0 as usize;
        retarget_append_zero(&mut g, app);
        reject_both(g);
    }

    // M3(e): Non-global Mask::Back(64) Attend reading shared Append(0).
    {
        let mut g = mla_base.clone();
        let attends = attend_ids(&g);
        let k0 = g.nodes[attends[0]].args[1];
        g.nodes[attends[1]].args[1] = k0;
        g.nodes[attends[1]].args[2] = k0;
        back64(&mut g, attends[1]);
        export(&mut g, k0);
        reinput(&mut g);
        reject_both(g);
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

/// Inserts `node` at `at` and shifts later node indices.
fn insert_node_at(g: &mut Graph, at: u32, node: Node) {
    let bump = |id: &mut NodeId| {
        if id.0 >= at {
            id.0 += 1;
        }
    };
    g.nodes.insert(at as usize, node);
    for n in &mut g.nodes {
        n.args.iter_mut().for_each(bump);
    }
    for e in &mut g.entries {
        for o in &mut e.outputs {
            bump(&mut o.node);
        }
    }
    for r in &mut g.regions {
        bump(&mut r.start);
        bump(&mut r.end);
        r.outputs.iter_mut().for_each(bump);
    }
    for k in 0..g.regions.len() {
        let (s, e) = (g.regions[k].start, g.regions[k].end);
        g.regions[k].inputs = g.reads(s, e);
    }
}

/// Opens `g` in both modes and checks QSA pruning.
fn open_pruned_qsa(g: &Graph, orig_kept: usize) -> [Graph; 2] {
    [BoundedKvMode::Streaming, BoundedKvMode::Merge].map(|mode| {
        let eng = open_bounded_host(g.clone(), mode).unwrap();
        let plan = eng.bounded_plan().unwrap();
        assert_eq!(plan.layers.len(), 1);
        assert!(plan.qsa_bypassed >= 1);
        let out = eng.probe().graph().clone();
        assert!(!out.nodes.iter().any(|n| matches!(n.op, Op::Qsa(_))));
        assert!(out.kept.len() < orig_kept);
        verify(&out).unwrap();
        out
    })
}

/// Names `r` with sequential port and output labels.
fn label_named(g: &Graph, r: &mut Region, name: &str) {
    let in_names: Vec<String> = (0..r.inputs.len()).map(|i| format!("i{i}")).collect();
    let out_names: Vec<String> = (0..r.outputs.len()).map(|i| format!("o{i}")).collect();
    let ports: Vec<(&str, NodeId)> = in_names
        .iter()
        .map(String::as_str)
        .zip(r.inputs.iter().copied())
        .collect();
    let outs: Vec<&str> = out_names.iter().map(String::as_str).collect();
    name_region(g, r, name, &ports, &outs, &[], &[]).unwrap();
}

/// Checks QSA pruning keeps regions valid after the rewrite.
pub fn bounded_check_qsa_prune(base: &Graph, mut plain: Graph) {
    let orig_kept = base.kept.len();

    let layer_idx = base
        .regions
        .iter()
        .position(|r| r.kind == Composite::Layer)
        .unwrap();
    let layer0 = base.regions[layer_idx].clone();
    let mrope_app = NodeId(layer0.start.0 - 1);
    assert!(matches!(base.node(mrope_app).op, Op::Append(_)));
    let readers: Vec<&Op> = base
        .nodes
        .iter()
        .filter(|n| n.args.contains(&mrope_app))
        .map(|n| &n.op)
        .collect();
    assert!(!readers.is_empty() && readers.iter().all(|op| matches!(op, Op::Qsa(_))));

    // Control: unmodified graph opens cleanly in both modes.
    let ctrl = open_pruned_qsa(base, orig_kept);

    // M1 repro: Layer exports pruned QSA Append.
    let mut m1 = base.clone();
    let r = &mut m1.regions[layer_idx];
    r.start = mrope_app;
    r.outputs.push(mrope_app);
    let (s, e) = (r.start, r.end);
    m1.regions[layer_idx].inputs = m1.reads(s, e);
    verify(&m1).unwrap();
    open_pruned_qsa(&m1, orig_kept);

    // Invalidated Composite::Named region wrapping pruned QSA Append.
    let mut named_g = base.clone();
    let mut nreg = Region {
        kind: Composite::Named,
        start: mrope_app,
        end: layer0.end,
        inputs: named_g.reads(mrope_app, layer0.end),
        outputs: [mrope_app]
            .into_iter()
            .chain(layer0.outputs.iter().copied())
            .collect(),
        named: None,
    };
    label_named(&named_g, &mut nreg, "qsa_mrope");
    named_g.regions.push(nreg);
    verify(&named_g).unwrap();
    for out in open_pruned_qsa(&named_g, orig_kept) {
        assert!(
            !out.regions
                .iter()
                .any(|r| r.named.as_ref().is_some_and(|n| n.name == "qsa_mrope"))
        );
    }

    // Nested region collapsing to identical span after pruning.
    let mut nested = base.clone();
    nested.regions.push(Region {
        kind: Composite::Model,
        start: mrope_app,
        end: layer0.end,
        inputs: nested.reads(mrope_app, layer0.end),
        outputs: [mrope_app]
            .into_iter()
            .chain(layer0.outputs.iter().copied())
            .collect(),
        named: None,
    });
    verify(&nested).unwrap();
    for (out, base_out) in open_pruned_qsa(&nested, orig_kept).iter().zip(&ctrl) {
        assert_eq!(out.regions.len(), base_out.regions.len());
    }

    // Surviving region body whose sole output is pruned.
    let mut empty_out = base.clone();
    let val_id = (0..mrope_app.0)
        .map(NodeId)
        .find(|&id| {
            let ty = &empty_out.node(id).ty;
            ty.rank() == 2 && ty.dtype.is_float() && ty.shape.0[0] == DimName::Rows.into()
        })
        .unwrap();
    let val_ty = empty_out.node(val_id).ty.clone();
    let extra_k = empty_out.kept.len() as u32;
    let kept_ty = TensorType::new(
        Shape(vec![
            DimName::Seqs.into(),
            DimName::Context.into(),
            val_ty.shape.0[1].clone(),
        ]),
        val_ty.dtype,
    );
    empty_out.kept.push(kept_ty.clone());
    let mut live_app = empty_out.node(mrope_app).clone();
    live_app.op = Op::Append(extra_k);
    live_app.args[0] = val_id;
    live_app.ty = kept_ty;
    insert_node_at(&mut empty_out, mrope_app.0, live_app);
    let shifted_mrope = NodeId(mrope_app.0 + 1);
    let end = NodeId(shifted_mrope.0 + 1);
    empty_out.regions.push(Region {
        kind: Composite::Attention,
        start: mrope_app,
        end,
        inputs: empty_out.reads(mrope_app, end),
        outputs: vec![shifted_mrope],
        named: None,
    });
    verify(&empty_out).unwrap();
    for (out, base_out) in open_pruned_qsa(&empty_out, empty_out.kept.len())
        .iter()
        .zip(&ctrl)
    {
        assert_eq!(out.regions.len(), base_out.regions.len());
    }

    // Step 5 rewire invalidates a surviving Named region cleanly.
    let att_idx = plain
        .regions
        .iter()
        .position(|r| r.kind == Composite::Attention)
        .unwrap();
    let mut att_reg = plain.regions[att_idx].clone();
    label_named(&plain, &mut att_reg, "plain_att");
    plain.regions[att_idx] = att_reg;
    verify(&plain).unwrap();
    let eng = open_bounded_host(plain, BoundedKvMode::Merge).unwrap();
    let out = eng.probe().graph().clone();
    verify(&out).unwrap();
    assert!(
        !out.regions
            .iter()
            .any(|r| r.named.as_ref().is_some_and(|n| n.name == "plain_att"))
    );
}
