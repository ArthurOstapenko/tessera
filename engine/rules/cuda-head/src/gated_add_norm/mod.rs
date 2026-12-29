//! Fused CUDA gated-shared residual combine and optional RMS norm.

use tessera_device::cuda_rule;
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_linear::io::cuda_needs;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree, load_key,
    sites,
};

const SRC: &str = include_str!("kernel.cu");
const VEC: usize = 4;

tessera_device::device_module!(
    gan_source,
    gan_source_with = Cuda("gated_add_norm.kernel", SRC)
);

tessera_lower::knob_table! {
    kernel "cuda_gated_add_norm" as GanTune;
    warps = 8, knob 4..=16;
    warps = 16, rows 1..=48;
    warps = 16, rows 1..=96, chip "sm_121";
    min_blocks, knob 1..=8, unset;
    vec = 8, knob 4..=8;
    cache_slots = 4, knob 1..=8;
    stream = 1, knob 0..=1;
}

const F_X_BF16: u32 = 1 << 0;
const F_R_BF16: u32 = 1 << 1;
const F_D_BF16: u32 = 1 << 2;
const F_G_BF16: u32 = 1 << 3;
const F_W_BF16: u32 = 1 << 4;
const F_OUT_BF16: u32 = 1 << 5;
const F_SUM_BF16: u32 = 1 << 6;
const F_HAS_ROUTED: u32 = 1 << 7;
const F_GATE_SIGMOID: u32 = 1 << 8;
const F_WEIGHTED: u32 = 1 << 9;
const F_PLUS_ONE: u32 = 1 << 10;
const F_SAVE_SUM: u32 = 1 << 11;

fn is_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "bf16" => Some(true),
        "f32" => Some(false),
        _ => None,
    }
}

fn form_of(bf16: bool) -> &'static dyn Stored {
    if bf16 { BF16_FORM } else { F32_FORM }
}

fn bytes_of(bf16: bool) -> usize {
    if bf16 { 2 } else { 4 }
}

/// Fused CUDA gated-shared residual combine and optional RMS norm.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kname(),
    sizes = [self.rows, self.width],
    work = self.rows * self.width,
    accepts = self.accepts_at(input, form),
    emits = form.name() == form_of(self.out_bf16).name(),
    emits_at = self.emits_slot(output, form),
    needs = self.needs_of(),
    order = Order::PerConfig,
    source = self.source_of(),
    launches = self.build_launches(step),
    load = self.load_of(),
    load_key = load_key((
        (self.rows, self.width, self.eps.to_bits(), self.has_norm),
        (self.warps, self.min_blocks, self.vec, self.slots, self.full_cache, self.stream),
        self.flags(),
    )),
    pdl,
    unproven,
)]
struct GatedAddNorm {
    rows: usize,
    width: usize,
    eps: f32,
    warps: usize,
    min_blocks: usize,
    vec: usize,
    slots: usize,
    full_cache: bool,
    stream: bool,
    has_norm: bool,
    has_routed: bool,
    gate_sigmoid: bool,
    weighted: bool,
    plus_one: bool,
    save_sum: bool,
    x_bf16: bool,
    r_bf16: bool,
    d_bf16: bool,
    g_bf16: bool,
    w_bf16: bool,
    out_bf16: bool,
    sum_bf16: bool,
}

impl GatedAddNorm {
    fn kname(&self) -> &'static str {
        match (self.has_norm, self.save_sum) {
            (true, true) => "cuda_gated_add_norm_save",
            (true, false) => "cuda_gated_add_norm",
            (false, _) => "cuda_gated_add",
        }
    }

    fn flags(&self) -> u32 {
        let mut f = 0u32;
        for (cond, bit) in [
            (self.x_bf16, F_X_BF16),
            (self.r_bf16, F_R_BF16),
            (self.d_bf16, F_D_BF16),
            (self.g_bf16, F_G_BF16),
            (self.w_bf16, F_W_BF16),
            (self.out_bf16, F_OUT_BF16),
            (self.sum_bf16, F_SUM_BF16),
            (self.has_routed, F_HAS_ROUTED),
            (self.gate_sigmoid, F_GATE_SIGMOID),
            (self.weighted, F_WEIGHTED),
            (self.plus_one, F_PLUS_ONE),
            (self.save_sum, F_SAVE_SUM),
        ] {
            if cond {
                f |= bit;
            }
        }
        f
    }

    fn threads(&self) -> usize {
        self.warps * 32
    }

    fn smem_bytes(&self) -> usize {
        if self.has_norm {
            (self.warps + 1) * 4
        } else {
            0
        }
    }

    fn needs_of(&self) -> Needs {
        Needs {
            group_threads: self.threads(),
            ..cuda_needs(self.smem_bytes())
        }
    }

    fn source_of(&self) -> Source {
        let entry = if self.has_norm {
            "cuda_gated_add_norm_k"
        } else {
            "cuda_gated_add_k"
        };
        let defs = [
            ("GAN_WARPS", self.warps),
            ("GAN_MIN_BLK", self.min_blocks),
            ("GAN_VEC", self.vec),
            ("GAN_SLOTS", self.slots),
            ("GAN_FULL_CACHE", usize::from(self.full_cache)),
            ("GAN_STREAM", usize::from(self.stream)),
        ];
        gan_source_with(entry, defs)
    }

    fn accepts_at(&self, input: usize, form: &dyn Stored) -> bool {
        let routed_idx = usize::from(self.has_routed);
        let shared_idx = 1 + routed_idx;
        let gate_idx = shared_idx + 1;
        let weight_idx = gate_idx + 1;
        let want = if input == 0 {
            self.x_bf16
        } else if self.has_routed && input == 1 {
            self.r_bf16
        } else if input == shared_idx {
            self.d_bf16
        } else if input == gate_idx {
            self.g_bf16
        } else if self.has_norm && self.weighted && input == weight_idx {
            self.w_bf16
        } else {
            return false;
        };
        form.name() == form_of(want).name()
    }

    fn emits_slot(&self, output: usize, form: &dyn Stored) -> bool {
        match output {
            0 => form.name() == form_of(self.out_bf16).name(),
            1 if self.has_norm && self.save_sum => form.name() == form_of(self.sum_bf16).name(),
            _ => false,
        }
    }

    fn build_launches(&self, step: &Step) -> Vec<Launch> {
        let shared_idx = 1 + usize::from(self.has_routed);
        let gate_idx = shared_idx + 1;
        let routed = if self.has_routed {
            step.read(1)
        } else {
            step.read(0)
        };
        let flags = self.flags();
        if self.has_norm {
            let weight = if self.weighted {
                step.read(gate_idx + 1)
            } else {
                step.read(0)
            };
            let sum_out = if self.save_sum {
                step.out_at(1)
            } else {
                step.out()
            };
            let args = vec![
                step.read(0),
                routed,
                step.read(shared_idx),
                step.read(gate_idx),
                weight,
                step.out(),
                sum_out,
                Arg::count(self.rows),
                Arg::count(self.width),
                Arg::value(&self.eps),
                Arg::value(&flags),
            ];
            let shape = Shape::Grid {
                across: self.rows,
                down: 1,
                threads: self.threads(),
            };
            vec![Launch { args, shape }]
        } else {
            let args = vec![
                step.read(0),
                routed,
                step.read(shared_idx),
                step.read(gate_idx),
                step.out(),
                Arg::count(self.rows),
                Arg::count(self.width),
                Arg::value(&flags),
            ];
            let shape = Shape::Grid {
                across: (self.width / self.vec).div_ceil(self.threads()),
                down: self.rows,
                threads: self.threads(),
            };
            vec![Launch { args, shape }]
        }
    }

    fn load_of(&self) -> Option<Load> {
        let elems = self.rows * self.width;
        let threads = self.threads();
        let mut reads = vec![
            (elems * bytes_of(self.x_bf16)) as f64,
            (elems * bytes_of(self.d_bf16)) as f64,
            (self.rows * bytes_of(self.g_bf16)) as f64,
        ];
        if self.has_routed {
            reads.push((elems * bytes_of(self.r_bf16)) as f64);
        }
        if self.has_norm && self.weighted {
            reads.push((self.width * bytes_of(self.w_bf16)) as f64);
        }
        let mut written = (elems * bytes_of(self.out_bf16)) as f64;
        if self.has_norm && self.save_sum {
            written += (elems * bytes_of(self.sum_bf16)) as f64;
        }
        let trips_per_row = (self.width / self.vec).div_ceil(threads);
        let cached = trips_per_row <= self.slots;
        let groups = if self.has_norm {
            self.rows
        } else {
            self.rows * trips_per_row
        };
        let trips = if self.has_norm && !cached {
            trips_per_row as f64
        } else {
            1.0
        };
        let flight = (bytes_of(self.x_bf16)
            + bytes_of(self.d_bf16)
            + if self.has_routed {
                bytes_of(self.r_bf16)
            } else {
                0
            }) as f64
            * (self.vec as f64 * 2.0);
        Some(Load {
            threads: groups * threads,
            group: threads,
            trips,
            trip: Ops::default(),
            reads,
            written,
            flight,
            group_bytes: self.smem_bytes() as f64,
        })
    }
}

struct GateCombine {
    x: T,
    routed: Option<T>,
    shared: T,
    scale: T,
    gate_sigmoid: bool,
}

fn match_expanded_gate(tree: &Tree, t: T, rows: usize, width: usize) -> Option<(T, bool)> {
    let n = tree.node(t);
    if tree.root(t) {
        return None;
    }
    let Term::Op(Op::View(View::Expand { axis, .. })) = &n.term else {
        return None;
    };
    let rank = n.shape.len();
    if rank < 2 || *axis as usize + 1 != rank || n.shape.last() != Some(&width) {
        return None;
    }
    let src = *n.args.first()?;
    if tree.elements(src) != rows {
        return None;
    }
    let sn = tree.node(src);
    if !tree.root(src) && sn.term == Term::Stage(Stage::Act(Act::Sigmoid)) {
        let raw = *sn.args.first()?;
        if tree.elements(raw) == rows {
            return Some((raw, true));
        }
    }
    Some((src, false))
}

fn match_scaled_shared(tree: &Tree, t: T, rows: usize, width: usize) -> Option<(T, T, bool)> {
    let len = rows * width;
    if tree.root(t) {
        return None;
    }
    let n = tree.node(t);
    if n.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let [a, b] = n.args.as_slice() else {
        return None;
    };
    for &(shared, gate) in &[(*a, *b), (*b, *a)] {
        if tree.elements(shared) == len
            && let Some((scale, sig)) = match_expanded_gate(tree, gate, rows, width)
        {
            return Some((shared, scale, sig));
        }
    }
    None
}

fn match_combine(tree: &Tree, sum: T, rows: usize, width: usize) -> Option<GateCombine> {
    let len = rows * width;
    let n = tree.node(sum);
    if n.term != Term::Stage(Stage::Add) {
        return None;
    }
    let [a, b] = n.args.as_slice() else {
        return None;
    };
    if tree.elements(*a) != len || tree.elements(*b) != len {
        return None;
    }
    for &(x, rhs) in &[(*a, *b), (*b, *a)] {
        if let Some((shared, scale, gate_sigmoid)) = match_scaled_shared(tree, rhs, rows, width) {
            return Some(GateCombine {
                x,
                routed: None,
                shared,
                scale,
                gate_sigmoid,
            });
        }
        if !tree.root(rhs)
            && tree.node(rhs).term == Term::Stage(Stage::Add)
            && let [u, v] = tree.node(rhs).args.as_slice()
            && tree.elements(*u) == len
            && tree.elements(*v) == len
        {
            for &(routed, scaled) in &[(*u, *v), (*v, *u)] {
                if let Some((shared, scale, gate_sigmoid)) =
                    match_scaled_shared(tree, scaled, rows, width)
                {
                    return Some(GateCombine {
                        x,
                        routed: Some(routed),
                        shared,
                        scale,
                        gate_sigmoid,
                    });
                }
            }
        }
    }
    None
}

fn match_norm_head(tree: &Tree, at: T) -> Option<(T, Option<T>, f32, bool, usize, usize)> {
    let n = tree.node(at);
    let len = tree.elements(at);
    let width = *n.shape.last()?;
    if width == 0 || !width.is_multiple_of(VEC) || len == 0 || !len.is_multiple_of(width) {
        return None;
    }
    // Zero-centered `r + r * w` where `r = rms(sum, eps)`.
    if n.term == Term::Stage(Stage::Add)
        && let [a, b] = n.args.as_slice()
    {
        for &(r, m) in &[(*a, *b), (*b, *a)] {
            if let Term::Stage(Stage::Rms { eps }) = tree.node(r).term
                && let [sum] = tree.node(r).args.as_slice()
                && !tree.root(m)
                && tree.node(m).term == Term::Stage(Stage::Mul)
                && let [u, v] = tree.node(m).args.as_slice()
                && tree.elements(*sum) == len
                && tree.node(*sum).shape.last() == Some(&width)
            {
                let w = if *u == r && tree.elements(*v) == width {
                    Some(*v)
                } else if *v == r && tree.elements(*u) == width {
                    Some(*u)
                } else {
                    None
                };
                if let Some(gain) = w
                    && !tree.outputs.iter().any(|(o, _)| *o == r)
                    && tree.readers_of(r).into_iter().all(|id| id == at || id == m)
                {
                    return Some((*sum, Some(gain), eps, true, len / width, width));
                }
            }
        }
    }
    // Plain weighted `rms(sum, eps) * w` constructed as Mul(Rms, w).
    if n.term == Term::Stage(Stage::Mul)
        && let [a, b] = n.args.as_slice()
    {
        for &(r, w) in &[(*a, *b), (*b, *a)] {
            if !tree.root(r)
                && let Term::Stage(Stage::Rms { eps }) = tree.node(r).term
                && let [sum] = tree.node(r).args.as_slice()
                && tree.elements(*sum) == len
                && tree.node(*sum).shape.last() == Some(&width)
                && tree.elements(w) == width
            {
                return Some((*sum, Some(w), eps, false, len / width, width));
            }
        }
    }
    // Plain weighted `rms_norm(sum, w, eps)` or unweighted `rms(sum, eps)`.
    let site: sites::Stage = tree.site(at)?;
    let (eps, weighted) = site.rms()?;
    if site.len != len || site.width != width {
        return None;
    }
    let gain = weighted.then(|| site.operand.map(|(o, _)| o)).flatten();
    if weighted && gain.is_none() {
        return None;
    }
    Some((site.x, gain, eps, false, len / width, width))
}

fn make_draft(
    tree: &Tree,
    at: T,
    sum: T,
    comb: GateCombine,
    norm: Option<(Option<T>, f32, bool)>,
    rows: usize,
    width: usize,
) -> Option<Draft> {
    let x_bf16 = is_bf16(tree.node(comb.x).form)?;
    let r_bf16 = match comb.routed {
        Some(r) => is_bf16(tree.node(r).form)?,
        None => false,
    };
    let d_bf16 = is_bf16(tree.node(comb.shared).form)?;
    let g_bf16 = is_bf16(tree.node(comb.scale).form)?;
    let out_bf16 = is_bf16(writable(tree.node(at).form))?;
    let (has_norm, weight, eps, plus_one, save_sum, sum_bf16) = match norm {
        Some((w, eps, plus_one)) => {
            let save = tree.root(sum);
            let sbf = if save {
                is_bf16(writable(tree.node(sum).form))?
            } else {
                false
            };
            (true, w, eps, plus_one, save, sbf)
        }
        None => (false, None, 0.0, false, false, false),
    };
    let w_bf16 = match weight {
        Some(w) => is_bf16(tree.node(w).form)?,
        None => false,
    };
    let mut reads = Vec::with_capacity(5);
    reads.push(comb.x);
    if let Some(r) = comb.routed {
        reads.push(r);
    }
    reads.push(comb.shared);
    reads.push(comb.scale);
    if let Some(w) = weight {
        reads.push(w);
    }
    let tune = GanTune::at(&tree.knobs, tessera_lower::plan_target(tree, rows));
    let vec = if tune.vec() >= 8 && width.is_multiple_of(8) {
        8
    } else {
        4
    };
    let warps = if !has_norm || width < 4096 {
        tune.warps().min(8)
    } else {
        tune.warps()
    }
    .next_power_of_two()
    .clamp(4, 16);
    let trips = (width / vec).div_ceil(warps * 32);
    let max_slots = tune.cache_slots();
    let slots = trips.min(max_slots).max(1);
    let full_cache = has_norm && trips <= max_slots;
    let default_blk = if !has_norm {
        4
    } else if warps >= 16 {
        if slots == 1 { 3 } else { 2 }
    } else if slots * vec <= 16 {
        4
    } else {
        3
    };
    let min_blocks = tune.min_blocks().unwrap_or(default_blk);
    let kernel = GatedAddNorm {
        rows,
        width,
        eps,
        warps,
        min_blocks,
        vec,
        slots,
        full_cache,
        stream: tune.stream() != 0,
        has_norm,
        has_routed: comb.routed.is_some(),
        gate_sigmoid: comb.gate_sigmoid,
        weighted: weight.is_some(),
        plus_one,
        save_sum,
        x_bf16,
        r_bf16,
        d_bf16,
        g_bf16,
        w_bf16,
        out_bf16,
        sum_bf16,
    };
    let len = rows * width;
    let mut draft = Draft::new(kernel, reads, len);
    if has_norm && save_sum {
        draft = draft.also(sum, len);
    }
    Some(draft)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some((sum, weight, eps, plus_one, rows, width)) = match_norm_head(tree, at)
        && let Some(comb) = match_combine(tree, sum, rows, width)
        && let Some(draft) = make_draft(
            tree,
            at,
            sum,
            comb,
            Some((weight, eps, plus_one)),
            rows,
            width,
        )
    {
        return Some(vec![draft]);
    }
    let n = tree.node(at);
    let len = tree.elements(at);
    let width = *n.shape.last()?;
    if width == 0 || !width.is_multiple_of(VEC) || len == 0 || !len.is_multiple_of(width) {
        return None;
    }
    let rows = len / width;
    // Let cuda_gated_add_norm fuse when RMS consumes at.
    let feeds_rms = tree
        .readers_of(at)
        .into_iter()
        .any(|u| matches!(tree.node(u).term, Term::Stage(Stage::Rms { .. })));
    if feeds_rms {
        return None;
    }
    let comb = match_combine(tree, at, rows, width)?;
    if comb.routed.is_none() && !comb.gate_sigmoid {
        return None;
    }
    Some(vec![make_draft(tree, at, at, comb, None, rows, width)?])
}

cuda_rule!("cuda_gated_add_norm", propose);
