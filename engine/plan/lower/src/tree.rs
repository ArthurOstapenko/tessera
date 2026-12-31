//! An entry as trees: values with one reader join it.

mod build;
mod mla;
mod own;
mod pair;
mod pin;
mod turn;

use crate::Extent;
use crate::Share;
use crate::form::{Load, Pins};
use crate::kernels::MapStage;
use crate::recipe::{Compute, Knobs};
use crate::rule::Rule;
use crate::select::Home;
use crate::sites::Pattern;
pub(crate) use own::{SwaRing, kept_flags, sliding_ring_window};
pub use pin::{yoco_tail, yoco_tap_back};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use tessera_codegen::kept::Layout;
use tessera_graph::{DType, DimName, Graph, NodeId, Op, Parts, Placement, Region, Stage, View};

/// Default max rows per launch for a sliding-window graph.
pub const RING_CHUNK: usize = 2048;

/// True when `term` mutates persistent slot state across launches.
pub(super) fn is_append(term: &Term) -> bool {
    matches!(term, Term::Op(op) if op.keeps() || matches!(op, Op::Qsa(q) if q.block_cache.is_some()))
}

/// Entry outputs a launch reads, and whether logits screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Wants(pub u32, pub bool);

/// A node of the view. Arguments come before their readers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct T(pub u32);

/// A view node's computation.
#[derive(Clone, Debug, PartialEq)]
pub enum Term {
    /// A weight or an input, there before any launch.
    Leaf(Home),
    /// One stage of a row.
    Stage(Stage),
    /// Any other op, unchanged from the graph.
    Op(Op),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub term: Term,
    pub args: Vec<T>,
    /// Each axis at the plan's largest size.
    pub shape: Vec<usize>,
    /// Each axis, with runtime dimensions kept symbolic.
    pub extents: Vec<Extent>,
    /// How its elements are stored.
    pub form: &'static dyn Load,
    /// The graph node it came from.
    pub from: NodeId,
}

impl Node {
    pub(crate) fn new(
        term: Term,
        args: Vec<T>,
        (shape, extents): (Vec<usize>, Vec<Extent>),
        form: &'static dyn Load,
        from: NodeId,
    ) -> Self {
        Self {
            term,
            args,
            shape,
            extents,
            form,
            from,
        }
    }
}

/// A dimension's size among `sizes`.
pub(crate) fn lookup(sizes: &[(DimName, u64)], name: DimName) -> Option<u64> {
    sizes.iter().find(|(n, _)| *n == name).map(|(_, v)| *v)
}

/// The nodes an entry needs, with their sizes and readers.
pub struct Tree<'a> {
    pub g: &'a Graph,
    nodes: Vec<Node>,
    input_scales: Arc<BTreeMap<String, f32>>,
    /// Per node: product of `node.shape`.
    elements: Vec<usize>,
    /// Per node: how many arguments and outputs name it.
    readers: Vec<u32>,
    /// CSR consumer index (`use_off`, `use_dst`).
    use_off: Vec<u32>,
    use_dst: Vec<T>,
    /// Per node: whether the node is an entry output.
    is_output: Vec<bool>,
    /// Per node: whether the value must have its own buffer.
    roots: Vec<bool>,
    /// The entry's outputs, with each one's graph shape.
    pub outputs: Vec<(T, Vec<usize>)>,
    /// Pinned storage form for each entry output slot.
    pub(crate) output_forms: Vec<&'static dyn Load>,
    /// Whether each output finishes early before trailing layers.
    pub(crate) early_outputs: Vec<bool>,
    /// Gather stages whose wire stays f32 for masked top-k.
    f32_wires: Vec<T>,
    /// Elements, shape and storage form of each input port.
    pub ports: Vec<(usize, Vec<usize>, &'static dyn Load)>,
    /// The sizes this tree was viewed at.
    pub(crate) sizes: Vec<(DimName, u64)>,
    /// Where kept rows lie.
    pub kept: &'static dyn Layout,
    /// Pinned storage form for kept KV caches.
    pub kept_form: &'static dyn Load,
    /// Per-kept resolved storage forms across all entries.
    pub(crate) kept_forms: Vec<&'static dyn Load>,
    /// Shared paged KV row capacity across all slots.
    pub kept_rows: Option<usize>,
    /// Current physical paged KV rows when growing dynamically.
    pub kept_alloc_rows: Option<usize>,
    /// Split `(kv_vram_rows, index_vram_rows)` for sparse MLA models.
    pub index_rows: Option<(usize, usize)>,
    /// Operand precision for matrix-unit kernels.
    pub compute: Compute,
    /// Quantized matmul activation preferences (`dense` and `moe`).
    pub act_dtypes: tessera_kernel_registry::form::ActDtypes,
    /// Boot-time FP4 prefill shadow mode for trellis weights.
    pub prefill_shadow: tessera_kernel_registry::form::PrefillShadow,
    /// Spot precision per graph node, when any spot sets one.
    pub(crate) computes: Vec<Option<Compute>>,
    /// Kernel shape values the recipe set.
    pub knobs: Knobs,
    /// Shared memory limit per thread group on the platform.
    pub group_bytes: usize,
    /// Whether the platform supports MSL `bfloat` and Metal 4 `mpp::tensor_ops`.
    pub msl_bfloat: bool,
    pub tensor_ops: bool,
    pub(crate) is_cuda: bool,
    pub(crate) favored: Option<String>,
    pub(crate) barred: Vec<String>,
    pub(crate) scoped: Vec<crate::recipe::Scoped>,
    pub(crate) labels: Vec<String>,
    /// The platform's architecture name, such as `sm_100`.
    pub chip: String,
    /// Streaming multiprocessors or compute units on the platform.
    pub units: usize,
    /// Threads per SIMD group on the platform.
    pub lanes: usize,
    /// Lanes a tile kernel can run with on the platform.
    pub tile_lanes: usize,
    /// Model config JSON for runtime rules.
    pub config: Option<String>,
    /// How split axes divide, and which part this plan is.
    pub(crate) parts: Parts,
    pub(crate) rank: u32,
    /// Per node: the part of a split weight loaded here.
    shares: Vec<Option<Share>>,
    /// Per graph node: the tree node holding its value.
    at: Vec<Option<T>>,
    /// Per node: a region output a region rule claims.
    ends: Vec<bool>,
    /// Graph region indices anchored at each tree node.
    regions_at: HashMap<T, Vec<usize>>,
    /// First append node for each kept tensor.
    kept_appends: Vec<Option<T>>,
    /// Whether each kept tensor feeds only picked attention.
    sparse_kept: Vec<bool>,
    /// Sliding-window persistent and working ring geometry per kept tensor.
    kept_rings: Vec<Option<SwaRing>>,
    /// Each screened weight's BF16 rows leaf and INT4 records leaf.
    screens: Vec<(T, T)>,
    /// Sole logits matmul node lowered to screened bounds.
    screen_node: Option<T>,
    /// Per node: Bent/Semi-Bent sign-flip flag for KV Hadamard.
    kv_rad: Vec<bool>,
}

/// Rows that lower to `Map`. Other stages lower unfused.
macro_rules! map_stages {
    ($(
        $(#[$m:meta])*
        $name:ident
        $(($tb:ident: $tty:ty = $ts:expr))?
        $({$($(#[$fm:meta])* $f:ident: $fty:ty = $fs:expr),* $(,)?})?
        $(as $method:ident)?
        => $lower:tt {$($col:tt)*}
    )*) => {
        pub(crate) fn map_stage(s: &Stage) -> Option<MapStage> {
            $(map_arm!($lower, s, $name [$(($tb))? $({$($f),*})?]);)*
            None
        }
    };
}

macro_rules! map_arm {
    (Map, $s:ident, $name:ident [$($bind:tt)*]) => {
        if let Stage::$name $($bind)* = *$s {
            return Some(MapStage::$name $($bind)*);
        }
    };
    ($lower:tt, $($skip:tt)*) => {};
}

tessera_graph::stages!(map_stages);

impl<'a> Tree<'a> {
    /// How this launch treats recurrent state.
    pub fn keeping(&self) -> crate::Keeping {
        match self.size(crate::PEEK) {
            Some(_) => crate::Keeping::Peeks,
            None => crate::Keeping::Stores,
        }
    }

    /// Matrix-unit precision at `t`, with spot overrides.
    pub fn compute_at(&self, t: T) -> Compute {
        let from = self.node(t).from.0 as usize;
        self.computes
            .get(from)
            .copied()
            .flatten()
            .unwrap_or(self.compute)
    }

    /// The same tree, with matrix-unit precision `compute`.
    pub(crate) fn with_compute(mut self, compute: Compute) -> Self {
        self.compute = compute;
        self
    }

    pub(crate) fn add(&mut self, node: Node, share: Option<Share>) -> T {
        self.elements.push(node.shape.iter().product());
        self.nodes.push(node);
        self.shares.push(share);
        self.kv_rad.push(false);
        T(self.nodes.len() as u32 - 1)
    }

    /// Whether node `t` uses Bent/Semi-Bent KV sign flips.
    pub fn is_kv_rad(&self, t: T) -> bool {
        self.kv_rad.get(t.0 as usize).copied().unwrap_or(false)
    }

    /// Whether `t` reuses its input buffer without copying.
    pub(crate) fn alias(&self, t: T) -> bool {
        let n = self.node(t);
        match &n.term {
            Term::Op(Op::View(View::Reshape(_))) => true,
            Term::Op(Op::View(View::Permute(order))) => {
                let src = self.node(n.args[0]);
                if src.form.name() != n.form.name() {
                    return false;
                }
                let mut prev = None;
                for &ax in order {
                    if src.shape[ax as usize] > 1 {
                        if prev.is_some_and(|p| ax <= p) {
                            return false;
                        }
                        prev = Some(ax);
                    }
                }
                true
            }
            _ => false,
        }
    }

    /// Number of TP ranks in this lowering (`>= 1`).
    pub fn ranks(&self) -> usize {
        self.parts.ranks()
    }

    /// Whether every rank owns an equal share.
    pub fn even_parts(&self) -> bool {
        self.parts.0.windows(2).all(|w| w[0] == w[1])
    }

    /// This rank's part of a split weight.
    pub fn share(&self, t: T) -> Option<Share> {
        self.shares[t.0 as usize]
    }

    /// `(ranks, rank, count)` for an overlapping expert window.
    pub fn overlap_info(&self, whole: usize, extra: u32, tp: u32) -> Option<(usize, usize, usize)> {
        let rank = self.rank as usize;
        if tp > 1 {
            let (ep, _, ep_rank) = self.parts.group(tp, rank)?;
            let (_, count) = Parts::even(ep).overlap_part(whole, extra, ep_rank)?;
            return Some((ep, ep_rank, count));
        }
        let (_, count) = self.parts.overlap_part(whole, extra, rank)?;
        Some((self.parts.ranks(), rank, count))
    }

    /// Global `(first, whole)` along `t`'s last axis.
    pub fn row_share(&self, t: T) -> (usize, usize) {
        let node = self.node(t);
        let width = *node.shape.last().unwrap_or(&0);
        let g = self.g.node(node.from);
        let last = g.ty.rank().saturating_sub(1) as u32;
        let Placement::Split { axis, groups } = g.ty.placement else {
            return (0, width);
        };
        if axis != last || self.parts.ranks() <= 1 {
            return (0, width);
        }
        let Some(whole) = self.eval(&g.ty.shape.0[last as usize]).map(|v| v as usize) else {
            return (0, width);
        };
        let first = self.split_part(whole, groups).map_or(0, |(f, _)| f);
        (first, whole)
    }

    /// Per-rank column widths for an uneven `AllGather`, empty when uniform.
    pub(crate) fn gather_widths(&self, src: T, t: T, cols: usize) -> Vec<usize> {
        let widths = || -> Option<Vec<usize>> {
            let (n, src_node) = (self.node(t), self.node(src));
            let g_id = match src_node.from != n.from {
                true => src_node.from,
                false => *self.g.node(n.from).args.first()?,
            };
            let g_src = self.g.node(g_id);
            let last = g_src.ty.rank().saturating_sub(1) as u32;
            let counts = match g_src.ty.placement {
                Placement::Split { axis, groups } if axis == last => {
                    self.parts.split_counts(cols, groups)?
                }
                _ => return None,
            };
            let my_w = src_node.shape.last().copied().unwrap_or(0);
            let valid = counts.len() == self.parts.ranks()
                && counts.iter().sum::<usize>() == cols
                && counts.get(self.rank as usize) == Some(&my_w);
            (valid && counts.iter().any(|&w| w != my_w)).then_some(counts)
        };
        let multi = self.parts.ranks() > 1 && cols > 0;
        multi.then(widths).flatten().unwrap_or_default()
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn node(&self, t: T) -> &Node {
        &self.nodes[t.0 as usize]
    }

    /// Nodes that read `t`, in order.
    pub fn readers_of(&self, t: T) -> Vec<T> {
        let mut found = self.users(t).to_vec();
        found.dedup();
        found
    }

    pub fn elements(&self, t: T) -> usize {
        self.elements[t.0 as usize]
    }
    pub fn bytes(&self, t: T) -> usize {
        self.node(t).form.bytes(self.elements(t))
    }
    /// Wire dtype for collectives, f32 for masked top-k gathers.
    pub fn wire(&self, t: T) -> Option<DType> {
        let wire = self.g.node(self.node(t).from).numerics?.wire?;
        Some(if self.f32_wires.contains(&t) {
            DType::F32
        } else {
            wire
        })
    }
    /// The INT4 records beside screened BF16 rows `t`.
    pub fn screen(&self, t: T) -> Option<T> {
        self.screens.iter().find(|s| s.0 == t).map(|s| s.1)
    }

    /// Sole logits matmul node lowered to screened bounds.
    pub fn screen_node(&self) -> Option<T> {
        self.screen_node
    }

    pub fn leaf(&self, t: T) -> bool {
        matches!(self.node(t).term, Term::Leaf(_))
    }
    /// Whether `t` is a weight, or a view of one.
    pub fn weighed(&self, mut t: T) -> bool {
        loop {
            let node = self.node(t);
            match &node.term {
                Term::Leaf(Home::Weight(_) | Home::Part(..)) => return true,
                Term::Op(Op::View(_)) => t = node.args[0],
                _ => return false,
            }
        }
    }
    /// Checkpoint calibration of a direct matrix input.
    pub fn input_scale(&self, t: T) -> Option<f32> {
        let Term::Leaf(Home::Weight(w)) = self.node(t).term else {
            return None;
        };
        let p = tessera_graph::PathSeg::dotted(&self.g.weights[w as usize].path);
        self.input_scales.get(&p).copied()
    }
    /// Bytes of every weight the tree reads.
    pub fn weight_bytes(&self, pins: &Pins) -> usize {
        (0..self.len() as u32)
            .map(T)
            .filter(|t| self.leaf(*t) && self.weighed(*t))
            .map(|t| self.weight_span(t, pins))
            .sum()
    }
    /// A weight's bytes, at its exact span when mixed.
    pub fn weight_span(&self, t: T, pins: &Pins) -> usize {
        let n = self.node(t);
        if !pins.mixed.is_empty()
            && let Term::Leaf(Home::Weight(w)) = n.term
        {
            let p = tessera_graph::PathSeg::dotted(&self.g.weights[w as usize].path);
            if let Some(b) = pins.mixed_bytes(&p, self.share(t), &n.shape) {
                return b;
            }
        }
        self.bytes(t)
    }
    /// Whether `t` mutates kept rows or fixed state.
    pub fn appends(&self, t: T) -> bool {
        is_append(&self.node(t).term)
    }
    pub fn output(&self, t: T) -> bool {
        self.is_output[t.0 as usize]
    }
    /// Direct consumer nodes of `t`, in ascending order.
    pub fn users(&self, t: T) -> &[T] {
        let i = t.0 as usize;
        &self.use_dst[self.use_off[i] as usize..self.use_off[i + 1] as usize]
    }
    /// Whether the value must have a buffer of its own.
    pub fn root(&self, t: T) -> bool {
        self.roots[t.0 as usize]
    }
    /// `t`'s arguments if it is an unshared `term`.
    pub fn inner(&self, t: T, term: &Term) -> Option<&[T]> {
        let node = self.node(t);
        (node.term == *term && !self.root(t)).then_some(&node.args[..])
    }
    /// Strips unshared reshape views above `t`.
    pub fn strip_reshapes(&self, mut t: T) -> T {
        while !self.root(t) && matches!(self.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
            t = self.node(t).args[0];
        }
        t
    }
    /// Whether `t` writes fixed kept state, not appended rows.
    pub(crate) fn kept_state(&self, t: T) -> bool {
        matches!(
            &self.node(t).term,
            Term::Op(Op::GroupIndex(_) | Op::Qsa(_) | Op::Compact(_) | Op::CacheComp(_))
        )
    }
    /// Whether a region rule claims `t` as an output.
    pub fn end(&self, t: T) -> bool {
        self.ends[t.0 as usize]
    }
    /// The pattern `P` at `t`, if the node shows it.
    pub fn site<P: Pattern>(&self, t: T) -> Option<P> {
        P::find(self, t)
    }
    /// Whether `t` is an elementwise stage only its reader needs.
    pub(crate) fn joins(&self, t: T) -> bool {
        let map = matches!(&self.node(t).term, Term::Stage(s) if map_stage(s).is_some());
        map && !self.root(t) && !self.closes_turn(t)
    }
    /// Map stage read twice by one square.
    pub fn joins_square(&self, t: T) -> bool {
        let map = matches!(&self.node(t).term, Term::Stage(s) if map_stage(s).is_some());
        map && !self.leaf(t)
            && !self.appends(t)
            && !self.is_output[t.0 as usize]
            && self.readers[t.0 as usize] == 2
            && !self.closes_turn(t)
    }
    /// Region outputs a rule in `rules` covers become roots.
    pub(crate) fn end_regions(&mut self, rules: &[&Rule]) {
        let mut ends = Vec::new();
        for region in &self.g.regions {
            let Some(t) = self.anchor(region) else {
                continue;
            };
            if rules.iter().any(|r| r.propose.at(self, t).is_some()) {
                ends.extend(region.outputs.iter().filter_map(|o| self.of(*o)));
            }
        }
        for t in ends {
            self.ends[t.0 as usize] = true;
            self.roots[t.0 as usize] = true;
        }
    }
    /// Where a cover of `region` sits: its last output.
    pub fn anchor(&self, region: &Region) -> Option<T> {
        self.of(*region.outputs.iter().max()?)
    }
    /// Graph region indices anchored at `t`.
    pub fn regions_at(&self, t: T) -> &[usize] {
        if self.regions_at.is_empty() {
            return &[];
        }
        self.regions_at.get(&t).map_or(&[], Vec::as_slice)
    }
    /// The tree node holding graph node `id`'s value.
    pub fn of(&self, id: NodeId) -> Option<T> {
        self.at.get(id.0 as usize).copied().flatten()
    }
    /// A dimension's size in this view.
    pub fn size(&self, name: DimName) -> Option<u64> {
        lookup(&self.sizes, name)
    }

    /// This rank's `(first, count)` of `whole` along a split axis.
    pub(crate) fn split_part(&self, whole: usize, groups: u32) -> Option<(usize, usize)> {
        self.parts.split_part(whole, groups, self.rank as usize)
    }

    /// Tree nodes a cover computes, with extra writes.
    pub(crate) fn inside_with(&self, t: T, reads: &[T], writes: &[T]) -> Vec<T> {
        let mut nodes = Vec::new();
        let mut stack = Vec::with_capacity(1 + writes.len());
        stack.push(t);
        stack.extend(writes.iter().copied().filter(|&w| w != t));
        while let Some(n) = stack.pop() {
            if !nodes.contains(&n) {
                nodes.push(n);
                let inside = |a: &&T| !reads.contains(a) && !self.leaf(**a);
                stack.extend(self.node(n).args.iter().filter(inside));
            }
        }
        nodes.sort_unstable();
        nodes
    }

    /// Tree nodes a cover at `t` computes, given its reads.
    pub fn inside(&self, t: T, reads: &[T]) -> Vec<T> {
        self.inside_with(t, reads, &[])
    }

    /// The graph nodes those came from.
    pub fn covered(&self, t: T, reads: &[T]) -> Vec<NodeId> {
        self.covered_with(t, reads, &[])
    }

    /// The graph nodes a cover computes, including extra writes.
    pub(crate) fn covered_with(&self, t: T, reads: &[T], writes: &[T]) -> Vec<NodeId> {
        let nodes = self.inside_with(t, reads, writes);
        let mut from: Vec<NodeId> = nodes.iter().map(|n| self.node(*n).from).collect();
        from.sort_unstable();
        from.dedup();
        from
    }

    /// Evaluates a dimension expression at this tree's concrete sizes.
    pub fn eval(&self, expr: &tessera_graph::DimExpr) -> Option<u64> {
        expr.value(&self.g.dims, &|name| self.size(name))
    }

    /// Whether this lowering favors `rule`.
    pub fn favors(&self, rule: &str) -> bool {
        self.favored.as_deref() == Some(rule)
    }

    /// Whether this lowering bars `kernel`.
    pub fn bars(&self, kernel: &str) -> bool {
        self.barred.iter().any(|b| b == kernel)
    }
}
