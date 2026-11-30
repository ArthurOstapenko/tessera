//! The fused depth attention residual site and kernel.

use crate::mean::{peel_mix_concat, strip_reshapes};
use tessera_graph::{Op, Order, Stage, View, same_text};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, plain, writable};
use tessera_lower::module::Module;
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Kernel, Knobs, Launch, Load, Needs, Shape, Source, Step, T, Term,
    Tree, define_prefix, knob, load_key, prefixed,
};

tessera_lower::kernel_base!();

/// One depth per lane in the score reduction.
const MAX_PREV: usize = 31;
const WIDE: usize = 4;
const LANES: usize = 32;

// CUDA allows 1024 threads and 32 resident groups.
knob!("attn_res", "warps", 1, 32);
// CUDA allows 255 registers per thread, 4 per trip.
knob!("attn_res", "trips", 1, 63);
knob!("attn_res", "reg_cache", 1, MAX_PREV as u64);
knob!("attn_res", "min_groups", 1, 32);

/// Each knob, the define it sets, and its default.
const KNOBS: [(&str, &str, usize); 4] = [
    ("warps", "AR_WARPS", 9),
    ("trips", "AR_TRIPS", 2),
    ("reg_cache", "AR_REG_CACHE", 3),
    // Zero keeps the kernel's own bound for each arch.
    ("min_groups", "AR_MIN_GROUPS", 0),
];

/// One backend's parts, for one and three queries.
#[derive(Debug)]
pub struct Port {
    pub module: &'static Module,
    /// The module text the backend compiles.
    pub text: fn(&'static Module) -> &'static str,
    pub names: [&'static str; 2],
    pub entries: [&'static str; 2],
    /// The knobs this backend reads into its text and key.
    pub knobs: &'static [&'static str],
    /// Shared bytes for each query beside the reduction.
    pub query_bytes: usize,
    /// Takes group bytes and group threads.
    pub needs: fn(usize, usize) -> Needs,
}

/// Values of the `KNOBS` entries a backend reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Tune([Option<usize>; 4]);

impl Tune {
    fn of(knobs: &Knobs, port: &Port) -> Self {
        let mut values = [None; 4];
        for (at, (name, _, default)) in KNOBS.iter().enumerate() {
            if port.knobs.contains(name) {
                values[at] = Some(knobs.get("attn_res", name).unwrap_or(*default));
            }
        }
        Tune(values)
    }

    fn threads(self) -> usize {
        self.warps() * LANES
    }

    fn warps(self) -> usize {
        let at = KNOBS.iter().position(|k| k.0 == "warps");
        at.and_then(|at| self.0[at])
            .expect("each backend reads warps")
    }

    /// One `#define` for each knob the backend reads.
    fn defines(self) -> String {
        let mut defs = Vec::new();
        for (value, (_, define, _)) in self.0.iter().zip(KNOBS) {
            if let Some(v) = value {
                defs.push((define, v.to_string()));
            }
        }
        define_prefix(defs.iter().map(|(k, v)| (*k, v.as_str()))).expect("valid define")
    }
}

/// Fused depth attention residual on one backend.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.port.names[self.pick()],
    sizes = [self.spec.outer.most(), self.spec.queries, self.spec.prev, self.spec.width],
    work = self.spec.work(),
    guess = GUESS * 0.5,
    order = Order::PerConfig,
    accepts = attn_res_accepts,
    emits = attn_res_emits,
    needs = (self.port.needs)(self.group_bytes(), self.tune.threads()),
    source = attn_res_source(self),
    launches = attn_res_launches,
    load = attn_res_load,
    load_key = load_key((self.spec.load_key(), self.port.names, self.tune)),
)]
struct AttnRes {
    spec: AttnResSpec,
    port: &'static Port,
    tune: Tune,
}

impl AttnRes {
    fn pick(&self) -> usize {
        usize::from(self.spec.queries == 3)
    }

    /// The `red` and `rms_red` arrays, plus the port's query bytes.
    fn group_bytes(&self) -> usize {
        let queries = self.spec.queries;
        let warps = self.tune.warps();
        4 * (warps * LANES * queries + warps) + self.port.query_bytes * queries
    }
}

fn attn_res_source(k: &AttnRes) -> Source {
    let module = k.port.module;
    let backend = module.backend().expect("a backend crate");
    let text = prefixed(&k.tune.defines(), (k.port.text)(module));
    Source::only(backend, text, k.port.entries[k.pick()])
}

fn attn_res_accepts(k: &AttnRes, input: usize, form: &dyn Stored) -> bool {
    k.spec.accepts(input, form)
}

fn attn_res_emits(_: &AttnRes, form: &dyn Stored) -> bool {
    form.name() == F32_FORM.name()
}

fn attn_res_launches(k: &AttnRes, step: &Step) -> Vec<Launch> {
    k.spec.launches(step, k.tune.threads())
}

fn attn_res_load(k: &AttnRes, _: usize) -> Option<Load> {
    k.spec.load(k.tune.threads(), k.group_bytes() as f64)
}

/// Proposes the fused kernel with `port`'s files.
pub fn propose(tree: &Tree, at: T, port: &'static Port) -> Option<Vec<Draft>> {
    let tune = Tune::of(&tree.knobs, port);
    let site = match_attn_res(tree, at, MAX_PREV, WIDE)?;
    Some(site.drafts(|spec| AttnRes { spec, port, tune }))
}

/// Whether each name in `knobs` is in `KNOBS`.
pub const fn known(knobs: &[&str]) -> bool {
    let mut i = 0;
    while i < knobs.len() {
        let mut found = false;
        let mut j = 0;
        while j < KNOBS.len() {
            found |= same_text(knobs[i], KNOBS[j].0);
            j += 1;
        }
        if !found {
            return false;
        }
        i += 1;
    }
    true
}

/// Registers an `attn_res` kernel file, its port and its rule.
#[macro_export]
macro_rules! attn_res_port {
    (gpu $dev:ident::$backend:ident, $rule:ident, $name:literal, $knobs:expr $(,)?) => {
        $crate::attn_res_port! {
            file = "attn_res.cu",
            text = $dev::module_text,
            rule = $dev::$rule,
            name = $name,
            entries = ["attn_res_n1", "attn_res_n3"],
            knobs = $knobs,
            query_bytes = 128,
            needs = |bytes, threads| {
                $dev::needs($dev::Backend::$backend, bytes, threads)
            },
        }
    };
    (
        file = $file:literal,
        text = $text:expr,
        rule = $($rule:ident)::+,
        name = $name:literal,
        entries = $entries:expr,
        knobs = $knobs:expr,
        query_bytes = $query_bytes:expr,
        needs = $needs:expr $(,)?
    ) => {
        $crate::__lower::kernel_module!(ATTN_RES = $file);

        const KNOBS: &[&str] = &$knobs;
        const _: () = assert!($crate::attn_res::known(KNOBS), "unknown attn_res knob");

        static PORT: $crate::attn_res::Port = $crate::attn_res::Port {
            module: &ATTN_RES,
            text: $text,
            names: [$name, concat!($name, "_n3")],
            entries: $entries,
            knobs: KNOBS,
            query_bytes: $query_bytes,
            needs: $needs,
        };

        fn fused(
            tree: &$crate::__lower::Tree,
            at: $crate::__lower::T,
        ) -> Option<Vec<$crate::__lower::Draft>> {
            $crate::attn_res::propose(tree, at, &PORT)
        }

        $($rule)::+!($name, fused);
    };
}

/// Backend-agnostic parameters for a fused depth-attention residual kernel.
#[derive(Clone, Copy, Debug)]
struct AttnResSpec {
    pub outer: Extent,
    pub queries: usize,
    pub prev: usize,
    pub width: usize,
    pub eps: f32,
    pub scale: f32,
    pub rms_last: bool,
    pub q_bf16: bool,
}

impl AttnResSpec {
    pub fn work(self) -> usize {
        self.outer.most() * self.queries * (self.prev + 1) * self.width
    }

    pub fn load_key(self) -> u64 {
        tessera_lower::load_key((
            self.outer.most(),
            self.queries,
            self.prev,
            self.width,
            self.rms_last,
            self.q_bf16,
        ))
    }

    pub fn accepts(self, input: usize, form: &dyn Stored) -> bool {
        match input {
            2 if self.q_bf16 => form.name() == BF16_FORM.name(),
            _ => form.name() == F32_FORM.name(),
        }
    }

    pub fn launches(self, step: &Step, threads: usize) -> Vec<Launch> {
        let shape = Shape::Grid {
            across: self.outer.most(),
            down: 1,
            threads,
        };
        let flags = usize::from(self.rms_last) | (usize::from(self.q_bf16) << 1);
        vec![Launch {
            args: vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.out(),
                Arg::size(self.outer),
                Arg::count(self.prev),
                Arg::count(self.width),
                Arg::value(&self.eps),
                Arg::value(&self.scale),
                Arg::count(flags),
            ],
            shape,
        }]
    }

    pub fn load(self, threads: usize, group_bytes: f64) -> Option<Load> {
        let outer = self.outer.most();
        let q_elem = if self.q_bf16 { 2 } else { 4 };
        Some(Load {
            threads: outer * threads,
            group: threads,
            trips: (self.prev + 1) as f64,
            reads: vec![
                (4 * outer * self.prev * self.width) as f64,
                (4 * outer * self.width) as f64,
                (q_elem * self.queries * self.width) as f64,
            ],
            written: (4 * outer * self.queries * self.width) as f64,
            flight: 64.0,
            group_bytes,
            ..Load::default()
        })
    }
}

/// Matched depth-attention residual site feeding `Op::Mix`.
struct AttnResSite {
    pub outer: Extent,
    pub queries: usize,
    pub prev: usize,
    pub width: usize,
    pub joined: T,
    pub last: T,
    pub partial: Option<(T, f32)>,
    pub query: T,
    pub scale: f32,
    pub q_bf16: bool,
}

impl AttnResSite {
    /// Builds optional fused-RMS and unfused drafts for `build`.
    fn drafts<K: Kernel + 'static>(&self, build: impl Fn(AttnResSpec) -> K) -> Vec<Draft> {
        let out_len = self.outer.most() * self.queries * self.width;
        let mut drafts = Vec::new();
        if let Some((partial, eps)) = self.partial {
            let spec = AttnResSpec {
                outer: self.outer,
                queries: self.queries,
                prev: self.prev,
                width: self.width,
                eps,
                scale: self.scale,
                rms_last: true,
                q_bf16: self.q_bf16,
            };
            drafts.push(
                Draft::new(build(spec), [self.joined, partial, self.query], out_len).choice(0),
            );
        }
        let spec = AttnResSpec {
            outer: self.outer,
            queries: self.queries,
            prev: self.prev,
            width: self.width,
            eps: 0.0,
            scale: self.scale,
            rms_last: false,
            q_bf16: self.q_bf16,
        };
        drafts
            .push(Draft::new(build(spec), [self.joined, self.last, self.query], out_len).choice(1));
        drafts
    }
}

fn peel_score_transpose(
    tree: &Tree,
    at: T,
    outer_len: usize,
    depth: usize,
    queries: usize,
) -> Option<T> {
    if !tree.root(at)
        && let Term::Op(Op::View(View::Permute(order))) = &tree.node(at).term
    {
        let src = tree.node(at).args[0];
        let shape = &tree.node(src).shape;
        let rank = shape.len();
        if rank < 2
            || order.len() != rank
            || !(0..rank - 2).all(|i| order[i] == i as u32)
            || order[rank - 2] != (rank - 1) as u32
            || order[rank - 1] != (rank - 2) as u32
            || shape[rank - 2] != depth
            || shape[rank - 1] != queries
            || shape[..rank - 2].iter().product::<usize>() != outer_len
        {
            return None;
        }
        return Some(strip_reshapes(tree, src));
    }
    if queries == 1
        && tree.node(at).shape.last() == Some(&depth)
        && tree.elements(at) == outer_len * depth
    {
        return Some(strip_reshapes(tree, at));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn match_scores(
    tree: &Tree,
    w_id: T,
    joined: T,
    last: T,
    outer_len: usize,
    prev: usize,
    inner: usize,
    queries: usize,
) -> Option<(T, f32, bool)> {
    let mut cur = strip_reshapes(tree, w_id);
    if queries == 1
        && !tree.root(cur)
        && let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(cur).term
    {
        if tree.eval(start) != Some(0) || tree.node(cur).shape[*axis as usize] != 1 {
            return None;
        }
        cur = strip_reshapes(tree, tree.node(cur).args[0]);
    }
    if tree.root(cur) || tree.node(cur).term != Term::Stage(Stage::Softmax) {
        return None;
    }
    cur = tree.node(cur).args[0];
    let scale = match tree.node(cur).term {
        Term::Stage(Stage::Scale(s)) if !tree.root(cur) => s,
        _ => return None,
    };
    cur = peel_score_transpose(tree, tree.node(cur).args[0], outer_len, prev + 1, queries)?;
    if tree.root(cur) || tree.node(cur).term != Term::Op(Op::View(View::Concat)) {
        return None;
    }
    let c0 = tree.node(cur).args[0];
    let c1 = tree.node(cur).args[1];
    if tree.node(c0).shape.last() != Some(&(prev * queries))
        || tree.node(c1).shape.last() != Some(&queries)
    {
        return None;
    }
    let s_prev = strip_reshapes(tree, c0);
    let s_last = strip_reshapes(tree, c1);
    if tree.root(s_prev)
        || tree.root(s_last)
        || tree.node(s_prev).term != Term::Op(Op::Matmul)
        || tree.node(s_last).term != Term::Op(Op::Matmul)
    {
        return None;
    }
    if tree.elements(s_prev) != outer_len * prev * queries
        || tree.elements(s_last) != outer_len * queries
    {
        return None;
    }
    let query = tree.node(s_prev).args[1];
    if tree.node(s_last).args[1] != query
        || strip_reshapes(tree, tree.node(s_prev).args[0]) != joined
        || strip_reshapes(tree, tree.node(s_last).args[0]) != last
        || tree.elements(query) != queries * inner
    {
        return None;
    }
    let q_bf16 = match plain(tree.node(query).form).name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    Some((query, scale, q_bf16))
}

fn build_site(
    tree: &Tree,
    outer: Extent,
    dims: [usize; 3],
    inputs: (T, T),
    score: (T, f32, bool),
) -> AttnResSite {
    let [queries, prev, width] = dims;
    let (joined, last) = inputs;
    let (query, scale, q_bf16) = score;
    let partial = match tree.node(last).term {
        Term::Stage(Stage::Rms { eps })
            if plain(tree.node(tree.node(last).args[0]).form).name() == "f32" =>
        {
            Some((tree.node(last).args[0], eps))
        }
        _ => None,
    };
    AttnResSite {
        outer,
        queries,
        prev,
        width,
        joined,
        last,
        partial,
        query,
        scale,
        q_bf16,
    }
}

/// Matches a fused `attn_res` depth-attention residual site at `at`.
fn match_attn_res(tree: &Tree, at: T, max_prev: usize, wide: usize) -> Option<AttnResSite> {
    let node = tree.node(at);
    let Term::Op(Op::Mix(axis)) = node.term else {
        return None;
    };
    let wt = *node.args.get(1)?;
    let axis = axis as usize;
    let x = tree.node(node.args[0]);
    let Extent::Fixed(count) = x.extents[axis] else {
        return None;
    };
    let inner: usize = x.shape[axis + 1..].iter().product();
    let x_form = plain(x.form);
    if !inner.is_multiple_of(wide)
        || x_form.name() != "f32"
        || plain(tree.node(wt).form).name() != "f32"
        || writable(node.form).name() != "f32"
    {
        return None;
    }
    if axis >= 1
        && !tree.root(node.args[0])
        && let Term::Op(Op::View(View::Expand { axis: exp_axis, .. })) =
            tree.node(node.args[0]).term
        && exp_axis as usize == axis - 1
    {
        let queries = x.shape[axis - 1];
        let rows_ext = match &x.extents[..axis - 1] {
            [one] => *one,
            _ => Extent::Fixed(x.shape[..axis - 1].iter().product()),
        };
        let rows_len: usize = x.shape[..axis - 1].iter().product();
        let src = strip_reshapes(tree, tree.node(node.args[0]).args[0]);
        if queries == 3
            && tree.elements(src) == rows_len * count * inner
            && let Some((a_id, b_id, count_a, count_b)) =
                peel_mix_concat(tree, src, rows_len, count, inner, x_form)
            && count_b == 1
            && (1..=max_prev).contains(&count_a)
            && let Some(score) = match_scores(tree, wt, a_id, b_id, rows_len, count_a, inner, 3)
        {
            return Some(build_site(
                tree,
                rows_ext,
                [3, count_a, inner],
                (a_id, b_id),
                score,
            ));
        }
        return None;
    }
    let outer = match &x.extents[..axis] {
        [one] => *one,
        _ => Extent::Fixed(x.shape[..axis].iter().product()),
    };
    let outer_len: usize = x.shape[..axis].iter().product();
    let (a_id, b_id, count_a, count_b) =
        peel_mix_concat(tree, node.args[0], outer_len, count, inner, x_form)?;
    if count_b != 1 || !(1..=max_prev).contains(&count_a) {
        return None;
    }
    let score = match_scores(tree, wt, a_id, b_id, outer_len, count_a, inner, 1)?;
    Some(build_site(
        tree,
        outer,
        [1, count_a, inner],
        (a_id, b_id),
        score,
    ))
}
