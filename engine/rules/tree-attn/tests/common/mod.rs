//! Graphs, inputs and runs that the tree attention tests share.

use tessera_graph::DType::{self, F32, U32};
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{Dim, DimExpr, EntryKind::Step, Graph, Mask, Port, Role, Shape, TensorType};
use tessera_interp::Tensor;
use tessera_lower::{Device, Plan, Settings, lower};
use tessera_run::open;
use tessera_trace::{Kept, Model};

pub fn pt(role: Role, dims: Vec<DimExpr>, dtype: DType) -> Port {
    let ty = TensorType::new(Shape(dims), dtype);
    Port { role, ty }
}

pub fn r1() -> Vec<DimExpr> {
    vec![Rows.into()]
}

pub fn r2(b: u64) -> Vec<DimExpr> {
    vec![Rows.into(), b.into()]
}

pub fn r3(a: u64, b: u64) -> Vec<DimExpr> {
    vec![Rows.into(), a.into(), b.into()]
}

pub fn kv4(h: u64, d: u64) -> Vec<DimExpr> {
    vec![Seqs.into(), Context.into(), h.into(), d.into()]
}

pub fn det(len: usize, mut s: u64) -> Vec<f32> {
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as i32 - (1 << 23)) as f32) * (0.5 / (1u32 << 23) as f32)
        })
        .collect()
}

pub fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0f32, |acc, (&x, &y)| {
        assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
        acc.max((x - y).abs())
    })
}

/// The floats of the first output.
pub fn fl(outs: &[Tensor]) -> &[f32] {
    outs[0].floats().unwrap()
}

/// Slots, positions and `meta` for rows after `pre`.
pub fn after(pre: usize, meta: Vec<u32>) -> [Vec<u32>; 3] {
    let n = meta.len() / 3;
    [vec![0; n], (pre as u32..(pre + n) as u32).collect(), meta]
}

/// `after` for `n` chain rows from position 0.
pub fn chain(n: usize) -> [Vec<u32>; 3] {
    after(0, (0..n as u32).flat_map(|i| [i + 1, 0, 0]).collect())
}

/// `sinks`: 0 none, 1 per head, 2 per row.
pub fn attn_inputs(
    [h, kvh, d]: [usize; 3],
    kv: u64,
    [slots, pos, meta]: [Vec<u32>; 3],
    sinks: usize,
    seed: u64,
) -> Vec<Tensor> {
    let r = pos.len();
    let mut xs = vec![Tensor::f32(vec![r, h, d], det(r * h * d, seed))];
    for i in 1..=kv {
        xs.push(Tensor::f32(vec![r, kvh, d], det(r * kvh * d, seed + i)));
    }
    xs.push(Tensor::u32(vec![r], slots));
    xs.push(Tensor::u32(vec![r], pos));
    xs.push(Tensor::u32(vec![r, 3], meta));
    if sinks > 0 {
        let shape = if sinks == 2 { vec![r, h] } else { vec![h] };
        let vals = det(shape.iter().product(), seed + 3);
        xs.push(Tensor::f32(shape, vals));
    }
    xs
}

pub fn run_seq(
    settings: &Settings,
    plans: &[&Plan],
    ins: &[&[Tensor]],
    paged: bool,
) -> Vec<Vec<Tensor>> {
    let mut runner = open(plans[0].clone(), settings).unwrap();
    let mut outs = Vec::with_capacity(plans.len());
    for (i, (&plan, &x)) in plans.iter().zip(ins).enumerate() {
        if i > 0 {
            runner.replan(plan).unwrap();
        }
        if paged {
            for t in plan.table.into_iter().chain(plan.index_table) {
                let p = Tensor::u32(vec![t.len], (0..t.len as u32).collect());
                runner.write(t, p.view()).unwrap();
            }
        }
        let vs: Vec<_> = x.iter().map(Tensor::view).collect();
        outs.push(runner.run(&vs).unwrap());
    }
    outs
}

/// The entry 0 plan for `rows` rows over `ctx`.
pub fn lp(g: &Graph, rows: usize, ctx: usize, dev: &Device) -> Plan {
    lower(g, 0, &[(Rows, rows as u64), (Context, ctx as u64)], dev).unwrap()
}

/// Plans for `pre` prefix rows, then `m` more.
pub fn lp2(g: &Graph, pre: usize, m: usize, dev: &Device) -> [Plan; 2] {
    [lp(g, pre, pre, dev), lp(g, m, pre + m, dev)]
}

pub fn model_dims(seqs: u64, ctx_max: u64) -> Model {
    Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, ctx_max),
        Dim::bounded(Rows, ctx_max),
    ])
}

/// Adds the entry that compacts `kept`, then finishes the graph.
pub fn compact_entry(m: &Model, kept: &Kept) -> Graph {
    let ports = [Role::Slots, Role::Positions, Role::Positions].map(|k| pt(k, r1(), U32));
    let [slots, src, dst] = m.entry(Step, ports);
    m.finish([(Role::Logits, &m.compact_kept(kept, &slots, &src, &dst))])
}

/// Tree GQA at entry 0, key compaction at entry 1.
pub fn gqa_graph(
    seqs: u64,
    ctx: u64,
    [h, kvh, d]: [u64; 3],
    mask: Mask,
    picks: Option<u64>,
    sinks: usize,
) -> Graph {
    let m = model_dims(seqs, ctx);
    let kt = TensorType::new(Shape(kv4(kvh, d)), F32);
    let (kk, vk) = (m.kept(kt.clone()), m.kept(kt));
    let mut ports = vec![
        pt(Role::Tokens, r3(h, d), F32),
        pt(Role::Tokens, r3(kvh, d), F32),
        pt(Role::Tokens, r3(kvh, d), F32),
        pt(Role::Slots, r1(), U32),
        pt(Role::Positions, r1(), U32),
        pt(Role::Allowed, r2(3), U32),
    ];
    let sk = (sinks > 0).then(|| {
        let dims = if sinks == 2 { r2(h) } else { vec![h.into()] };
        ports.push(pt(Role::Tokens, dims, F32));
        ports.len() - 1
    });
    let pk = picks.map(|pk| {
        ports.push(pt(Role::Keys, r2(pk), U32));
        ports.len() - 1
    });
    let ins = m.entry_many(Step, &ports);
    let by = [&ins[3], &ins[4]];
    let (ka, va) = (ins[1].append(&kk, by), ins[2].append(&vk, by));
    let opt = [pk.map(|i| &ins[i]), sk.map(|i| &ins[i])];
    let scale = (d as f32).sqrt().recip();
    let att = m.attend_tree_rows(mask, scale, [&ins[0], &ka, &va], by, opt, &ins[5]);
    let _ = m.finish([(Role::Logits, &att)]);
    compact_entry(&m, &kk)
}
