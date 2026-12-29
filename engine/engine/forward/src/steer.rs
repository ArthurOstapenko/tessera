//! Decoder writer discovery, steering and read-only capture.

use crate::bounded_kv::{cfg_err, named_intact, node_owners};
use std::collections::BTreeMap;
use tessera_engine_hooks::steering::{Mode, Scope, SteeringPlan};
use tessera_graph::{
    Composite, DType, DimExpr, DimName, EntryKind, Graph, Node, NodeId, Op, Output, PathSeg, Port,
    Region, Role, Row, Shape, Stage, TensorType, VerifyError, Weight, verify,
};
use tessera_interp::Tensor;

pub fn text_port(
    g: &Graph,
    port: &Port,
    rows: &[tessera_engine_hooks::Row],
) -> Result<Tensor, VerifyError> {
    // Fresh sequences have no compacted frames or bias.
    Ok(match port.role {
        Role::FramePositions => {
            Tensor::u32(vec![rows.len()], rows.iter().map(|r| r.position).collect())
        }
        Role::SlotBias => {
            let mut shape = Vec::new();
            let mut bytes = size_of::<f32>();
            for d in &port.ty.shape.0 {
                let n = d
                    .value(&g.dims, &|name| g.dim_max(name))
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| cfg_err("invalid slot bias dimension".into()))?;
                bytes = bytes
                    .checked_mul(n)
                    .filter(|&b| b <= isize::MAX as usize)
                    .ok_or_else(|| cfg_err("slot bias size overflow".into()))?;
                shape.push(n);
            }
            Tensor::zeros(shape, DType::F32)
        }
        _ => tessera_engine_hooks::visual::fill_port(g, port, &[], rows, rows.len(), None),
    })
}

struct Writers {
    hidden: usize,
    attention: Option<NodeId>,
    feed: Option<NodeId>,
    moe: bool,
    shared: Option<NodeId>,
}

fn width(g: &Graph, id: NodeId) -> Option<usize> {
    let t = &g.node(id).ty;
    let [DimExpr::Dim(DimName::Rows), h] = t.shape.0.as_slice() else {
        return None;
    };
    (t.dtype == DType::F32).then_some(h.value(&g.dims, &|_| None)? as usize)
}

fn add(n: &Node) -> bool {
    matches!(&n.op, Op::Row(Row(s)) if matches!(s.as_slice(), [Stage::Add]))
}

// Only the non-routed side of a routed sum qualifies.
fn shared(g: &Graph, region: &Region, root: NodeId) -> Option<NodeId> {
    let mut routed = vec![false; (region.end.0 - region.start.0) as usize];
    let index = |id: NodeId| (id.0 - region.start.0) as usize;
    for n in region.start.0..region.end.0 {
        let node = g.node(NodeId(n));
        routed[index(NodeId(n))] = matches!(node.op, Op::Mix(_))
            || node
                .args
                .iter()
                .any(|&a| a >= region.start && routed[index(a)]);
    }
    let mut id = root;
    loop {
        let node = g.node(id);
        if add(node) {
            let [a, b] = *node.args.as_slice() else {
                return None;
            };
            if a < region.start || b < region.start {
                return None;
            }
            let side = match (routed[index(a)], routed[index(b)]) {
                (true, false) => b,
                (false, true) => a,
                _ => return None,
            };
            return (width(g, side) == width(g, root)).then_some(side);
        }
        let mut next = node
            .args
            .iter()
            .filter(|&&a| a >= region.start && routed[index(a)]);
        id = *next.next()?;
        if next.next().is_some() {
            return None;
        }
    }
}

// Some mixers expose only their residual add.
fn mixer(g: &Graph, layer: &Region, before: NodeId, hidden: usize) -> Option<NodeId> {
    (layer.start.0..before.0).rev().find_map(|i| {
        let n = g.node(NodeId(i));
        if !add(n) || width(g, NodeId(i)) != Some(hidden) {
            return None;
        }
        let [left, right] = *n.args.as_slice() else {
            return None;
        };
        match (left < layer.start, right < layer.start) {
            (true, false) => Some(right),
            (false, true) => Some(left),
            _ => None,
        }
    })
}

fn layer_writers(
    g: &Graph,
    layer: Option<&Region>,
    blocks: &[&Region],
) -> Result<Writers, VerifyError> {
    let (mut attention, ffn) = match blocks {
        [] => (None, None),
        [a] if a.kind == Composite::Attention => (Some(a.outputs[0]), None),
        [f] => (None, Some(*f)),
        [a, f] if a.kind == Composite::Attention && f.kind != Composite::Attention => {
            (Some(a.outputs[0]), Some(*f))
        }
        _ => return Err(cfg_err("ambiguous decoder writer blocks".into())),
    };
    let first = blocks.first().copied().or(layer).expect("layer or block");
    let hidden =
        width(g, first.outputs[0]).ok_or_else(|| cfg_err("expected a row writer".into()))?;
    if attention.is_none()
        && let Some(layer) = layer
    {
        attention = mixer(g, layer, ffn.map_or(layer.end, |f| f.start), hidden);
    }
    let feed = ffn.map(|f| f.outputs[0]);
    if attention.is_none() && feed.is_none() {
        return Err(cfg_err("missing decoder layer writer".into()));
    }
    if attention
        .into_iter()
        .chain(feed)
        .any(|id| width(g, id) != Some(hidden))
    {
        return Err(cfg_err("inconsistent layer writer widths".into()));
    }
    let moe = ffn.filter(|f| f.kind == Composite::Moe);
    Ok(Writers {
        hidden,
        attention,
        feed,
        moe: moe.is_some(),
        shared: moe.and_then(|r| shared(g, r, r.outputs[0])),
    })
}

fn writers(g: &Graph, entry: usize, owners: &[Option<u32>]) -> Result<Vec<Writers>, VerifyError> {
    let (mut layers, mut blocks): (Vec<_>, Vec<_>) = g
        .regions
        .iter()
        .filter(|r| {
            (r.kind == Composite::Layer || r.kind.block())
                && r.outputs
                    .first()
                    .is_some_and(|id| owners[id.0 as usize] == Some(entry as u32))
        })
        .partition(|r| r.kind == Composite::Layer);
    blocks.sort_by_key(|r| r.start);
    if layers.is_empty() {
        // Some traces only group the attention and feed-forward blocks.
        return blocks
            .chunk_by(|a, b| a.kind == Composite::Attention && b.kind != Composite::Attention)
            .map(|pair| layer_writers(g, None, pair))
            .collect();
    }
    layers.sort_by_key(|r| r.start);
    let mut remaining = blocks.as_slice();
    let mut out = Vec::with_capacity(layers.len());
    for layer in layers {
        let n = remaining.partition_point(|b| b.start < layer.end);
        let (inside, rest) = remaining.split_at(n);
        if inside
            .iter()
            .any(|b| b.start < layer.start || b.end > layer.end)
        {
            return Err(cfg_err("writer outside decoder layer".into()));
        }
        out.push(layer_writers(g, Some(layer), inside)?);
        remaining = rest;
    }
    if !remaining.is_empty() {
        return Err(cfg_err("writer outside decoder layer".into()));
    }
    Ok(out)
}

fn discover(g: &Graph) -> Result<Vec<(usize, Vec<Writers>)>, VerifyError> {
    let owners = node_owners(g);
    let mut all = Vec::new();
    for (entry, e) in g.entries.iter().enumerate() {
        if e.kind != EntryKind::Step
            || !e
                .inputs
                .iter()
                .any(|p| matches!(p.role, Role::Tokens | Role::Ple))
        {
            continue;
        }
        let sites = writers(g, entry, &owners)?;
        if sites.is_empty() {
            return Err(cfg_err(format!(
                "missing decoder writers for entry {entry}"
            )));
        }
        all.push((entry, sites));
    }
    if all.is_empty() {
        return Err(cfg_err("missing decoder step entry".into()));
    }
    Ok(all)
}

pub fn dimensions(g: &Graph) -> Result<(usize, usize), VerifyError> {
    let entries = discover(g)?;
    let sites = &entries[0].1;
    let hidden = sites[0].hidden;
    if entries
        .iter()
        .any(|(_, v)| v.len() != sites.len() || v.iter().any(|w| w.hidden != hidden))
    {
        return Err(cfg_err("inconsistent decoder writer dimensions".into()));
    }
    Ok((hidden, sites.len()))
}

pub fn capture(g: &mut Graph) -> Result<(usize, Sums), VerifyError> {
    let (entry, sites) = discover(g)?.remove(0);
    let hidden = sites[0].hidden;
    let (indices, ids): (Vec<_>, Vec<_>) = sites
        .iter()
        .flat_map(|w| [w.attention, w.feed])
        .enumerate()
        .filter_map(|(i, id)| Some((i, id?)))
        .unzip();
    let mut regions = std::mem::take(&mut g.regions);
    for r in &mut regions {
        for &id in &ids {
            if r.start <= id && id < r.end && !r.outputs.contains(&id) {
                r.outputs.push(id)
            }
        }
    }
    regions.retain(|r| named_intact(g, r));
    g.regions = regions;
    g.entries[entry].outputs = ids
        .into_iter()
        .map(|node| Output {
            node,
            role: Role::Taps,
        })
        .collect();
    verify(g)?;
    Ok((entry, Sums::new(hidden, sites.len(), indices)))
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Site {
    Directions,
    Both,
    Full,
    Shared,
}

fn push(nodes: &mut Vec<Node>, op: Op, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    let id = NodeId(nodes.len() as u32);
    let numerics = op.reduces().then(Default::default);
    nodes.push(Node {
        op,
        args,
        ty,
        numerics,
    });
    id
}

#[derive(Default)]
struct Tables {
    prefix: Vec<Node>,
    data: Vec<Tensor>,
    weights: BTreeMap<(usize, Site), NodeId>,
}

impl Tables {
    fn weight(
        &mut self,
        g: &mut Graph,
        key: (usize, Site),
        shape: [usize; 2],
        values: Vec<f32>,
    ) -> NodeId {
        let index = g.weights.len() as u32;
        let ty = TensorType::new(
            Shape(shape.map(|v| DimExpr::Const(v as u64)).into()),
            DType::F32,
        );
        let path = vec![PathSeg::Field("steering".into()), PathSeg::Index(index)];
        g.weights.push(Weight {
            path,
            ty: ty.clone(),
        });
        self.data.push(Tensor::f32(shape.to_vec(), values));
        let id = push(&mut self.prefix, Op::Weight(index), Vec::new(), ty);
        self.weights.insert(key, id);
        id
    }

    fn layer(
        &mut self,
        g: &mut Graph,
        plan: &SteeringPlan,
        l: usize,
        site: Site,
    ) -> Option<[NodeId; 2]> {
        let ps = plan.profiles();
        let h = ps[0].hidden_size;
        let dir_key = (l, Site::Directions);
        let key = (l, site);
        let mut params = vec![0.; ps.len() * 2];
        let mut any = false;
        for (s, p) in ps.iter().enumerate() {
            if let Ok(i) = p.layers.binary_search(&(l as u32))
                && (site == Site::Both || (site == Site::Full) == (p.scope == Scope::Full))
            {
                params[s * 2] = p.alphas[i];
                params[s * 2 + 1] = if p.mode == Mode::Add { 1. } else { 0. };
                any = true;
            }
        }
        if !any {
            return None;
        }
        let dirs = if let Some(&id) = self.weights.get(&dir_key) {
            id
        } else {
            let mut data = vec![0.; h * ps.len()];
            for (s, p) in ps.iter().enumerate() {
                if let Ok(i) = p.layers.binary_search(&(l as u32)) {
                    data[s * h..(s + 1) * h].copy_from_slice(&p.directions[i * h..(i + 1) * h]);
                }
            }
            self.weight(g, dir_key, [ps.len(), h], data)
        };
        let par = if let Some(&id) = self.weights.get(&key) {
            id
        } else {
            self.weight(g, key, [ps.len(), 2], params)
        };
        Some([dirs, par])
    }
}

pub fn rewrite(g: &mut Graph, plan: &SteeringPlan) -> Result<Vec<Tensor>, VerifyError> {
    if !plan.enabled() {
        return Ok(Vec::new());
    }
    let mut tables = Tables::default();
    let mut after = BTreeMap::new();
    for (entry, sites) in discover(g)? {
        let inputs = &mut g.entries[entry].inputs;
        let ty = TensorType::new(
            Shape(vec![DimExpr::Dim(DimName::Rows), DimExpr::Const(2)]),
            DType::U32,
        );
        let port = inputs.len() as u32;
        inputs.push(Port {
            role: Role::Steer,
            ty: ty.clone(),
        });
        let control = push(
            &mut tables.prefix,
            Op::Input {
                entry: entry as u32,
                port,
            },
            Vec::new(),
            ty,
        );
        for (l, w) in sites.into_iter().enumerate() {
            let mut insert = |id, site| {
                if let Some([d, p]) = tables.layer(g, plan, l, site) {
                    after.insert(id, [control, d, p]);
                }
            };
            if let Some(id) = w.attention {
                insert(id, Site::Both);
            }
            let Some(feed) = w.feed else { continue };
            if w.moe {
                insert(feed, Site::Full);
                if let Some(s) = w.shared {
                    insert(s, Site::Shared)
                }
            } else {
                insert(feed, Site::Both)
            }
        }
    }
    let mut nodes = tables.prefix;
    let mut remap = Vec::with_capacity(g.nodes.len());
    let mut boundary = Vec::with_capacity(g.nodes.len() + 1);
    for (i, mut node) in std::mem::take(&mut g.nodes).into_iter().enumerate() {
        let mut id = NodeId(nodes.len() as u32);
        boundary.push(id);
        for a in &mut node.args {
            *a = remap[a.0 as usize]
        }
        nodes.push(node);
        if let Some(&[c, d, p]) = after.get(&NodeId(i as u32)) {
            let ty = nodes[id.0 as usize].ty.clone();
            id = push(
                &mut nodes,
                Op::Row(Row(vec![Stage::Steer])),
                vec![id, c, d, p],
                ty,
            );
        }
        remap.push(id);
    }
    boundary.push(NodeId(nodes.len() as u32));
    g.nodes = nodes;
    let update = |id: &mut NodeId| *id = remap[id.0 as usize];
    for e in &mut g.entries {
        for o in &mut e.outputs {
            update(&mut o.node)
        }
    }
    let mut regions = std::mem::take(&mut g.regions);
    regions.retain_mut(|r| {
        r.start = boundary[r.start.0 as usize];
        r.end = boundary[r.end.0 as usize];
        r.outputs.iter_mut().for_each(update);
        r.inputs = g.reads(r.start, r.end);
        named_intact(g, r)
    });
    g.regions = regions;
    verify(g)?;
    Ok(tables.data)
}

pub struct Sums {
    pub values: Vec<f64>,
    pub count: [f64; 2],
    hidden: usize,
    writers: usize,
    // Absent writer slots remain zero.
    indices: Vec<usize>,
}

impl Sums {
    fn new(hidden: usize, layers: usize, indices: Vec<usize>) -> Self {
        Self {
            values: vec![0.; 4 * layers * hidden],
            count: [0.; 2],
            hidden,
            writers: 2 * layers,
            indices,
        }
    }

    pub fn add(
        &mut self,
        outputs: &[Tensor],
        label: usize,
        range: std::ops::Range<usize>,
    ) -> Result<(), String> {
        let h = self.hidden;
        if label > 1
            || range.is_empty()
            || outputs.len() != self.indices.len()
            || outputs.iter().any(|t| {
                t.dtype() != DType::F32
                    || !t.len().is_multiple_of(h)
                    || t.len() / h < range.end
                    || (t.shape.len() != 1 && t.rows().1 != h)
            })
        {
            return Err("invalid residual output shape or answer range".into());
        }
        for (&i, t) in self.indices.iter().zip(outputs) {
            let start = (label * self.writers + i) * h;
            let dst = &mut self.values[start..start + h];
            let data = t.floats().map_err(|e| e.to_string())?;
            for row in data[range.start * h..range.end * h].chunks_exact(h) {
                for (s, &x) in dst.iter_mut().zip(row) {
                    *s += f64::from(x)
                }
            }
        }
        self.count[label] += range.len() as f64;
        Ok(())
    }
}

#[cfg(test)]
mod steer_test;
