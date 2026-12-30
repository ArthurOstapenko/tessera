//! Dense Metal split-K reduction, input turn-in, and gated MLP fusion.

use crate::dense::{
    TrellisMetal, TrellisTune, dense_tx_split_goal, split_k, tx_split_k, tx_split_k_scaled,
    uses_inline,
};
use crate::fast_tx::{k4_sg_entry, use_k4_sg};
use crate::site::{GatedAct, MetalSite, find_gated, find_site, io};
use crate::trellis_metal::{EPI_BIAS, GUESS, fixed};
use crate::trellis_tensor::{DB32_SMEM, TX_THREADS, dense_tx_bm, source as tx_source, use_tx_deq};
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_linear::trellis_form::elem;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, Tree};

/// Deterministic split-K reduction, output rotation, and epilogue on Metal.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_reduce",
    sizes = [self.shape[0], self.shape[1], self.splits],
    work = self.shape[0] * self.shape[1] * self.splits,
    guess = GUESS,
    accepts = reduce_accepts,
    emits = form.name() == io(self.y_bf16),
    needs = Needs::metal(reduce_tile(self.shape[0], self.shape[1], self.goal).1, 0),
    order = Order::PerConfig,
    source = fixed("tm_reduce"),
    launches = reduce_launches,
    load = reduce_load,
    load_key = tessera_lower::load_key((
        self.shape, self.splits, self.goal, self.turned, self.scaled, self.epi, self.y_bf16,
        self.bias_bf16,
    )),
)]
pub(crate) struct MetalReduce {
    pub(crate) shape: [usize; 2],
    pub(crate) splits: usize,
    pub(crate) goal: usize,
    pub(crate) turned: bool,
    pub(crate) scaled: bool,
    pub(crate) epi: u32,
    pub(crate) y_bf16: bool,
    pub(crate) bias_bf16: bool,
}

pub(crate) fn reduce_tile(m: usize, n: usize, goal: usize) -> (usize, usize) {
    let down_want = goal.div_ceil((n / BLOCK).max(1)).max(1);
    let rpt = (m / down_want).clamp(1, 64);
    (rpt, rpt.min(8) * 32)
}

fn reduce_accepts(r: &MetalReduce, input: usize, form: &dyn Stored) -> bool {
    let bias = (r.epi & EPI_BIAS) != 0 && input == 1 + usize::from(r.scaled);
    form.name() == io(bias && r.bias_bf16)
}

fn reduce_load(r: &MetalReduce, _: usize) -> Option<Load> {
    let [m, n] = r.shape;
    let (rpt, th) = reduce_tile(m, n, r.goal);
    let mut reads = vec![(4 * r.splits * m * n) as f64];
    if r.scaled {
        reads.push((4 * n) as f64);
    }
    if (r.epi & EPI_BIAS) != 0 {
        reads.push((elem(r.bias_bf16) * n) as f64);
    }
    Some(Load {
        threads: (n / BLOCK) * m.div_ceil(rpt) * th,
        group: th,
        trips: r.splits as f64,
        reads,
        written: (elem(r.y_bf16) * m * n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn reduce_launches(r: &MetalReduce, step: &Step) -> Vec<Launch> {
    let [m, n] = r.shape;
    let (rpt, threads) = reduce_tile(m, n, r.goal);
    let svh = if r.scaled { step.read(1) } else { step.read(0) };
    let bias = if (r.epi & EPI_BIAS) != 0 {
        step.read(1 + usize::from(r.scaled))
    } else {
        step.read(0)
    };
    let mask = usize::from(r.turned)
        | (usize::from(r.scaled) << 1)
        | ((r.epi as usize) << 2)
        | (usize::from(r.y_bf16) << 5)
        | (usize::from(r.bias_bf16) << 6)
        | (rpt << 8);
    let mut args = vec![step.read(0), svh, step.out()];
    args.extend([m, n, r.splits, mask].map(Arg::count));
    args.push(bias);
    let shape = Shape::grid((n / BLOCK, m.div_ceil(rpt)), threads);
    vec![Launch { args, shape }]
}

/// Hoisted half4 input transform for decode and prefill.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = turn_in_label(self).0,
    sizes = [self.shape[0], self.shape[1]],
    work = self.shape[0] * self.shape[1],
    guess = GUESS,
    accepts = turn_in_accepts(self, input, form),
    emits = tessera_linear::f32_only,
    needs = Needs::metal(turn_in_threads(self.shape[0], self.swiz), 0),
    order = Order::PerConfig,
    source = fixed(turn_in_label(self).1),
    launches = turn_in_launches,
    load = turn_in_load,
    shared,
    load_key = tessera_lower::load_key((
        self.shape,
        self.turned,
        self.swiz,
        self.pad,
        self.x_bf16,
        self.gated.map(|(u, a)| (u, a.code(), a.cap_bits())),
    )),
)]
pub(crate) struct MetalTurnIn {
    pub(crate) shape: [usize; 2],
    pub(crate) turned: bool,
    pub(crate) swiz: bool,
    pub(crate) pad: usize,
    pub(crate) x_bf16: bool,
    pub(crate) gated: Option<(bool, GatedAct)>,
}

fn turn_in_label(t: &MetalTurnIn) -> (&'static str, &'static str) {
    match t.gated {
        Some((_, GatedAct::ClampedSilu(_))) => ("trellis_turn_in_swiglu", "tm_turn_in_swiglu"),
        Some(_) => ("trellis_turn_in_geglu", "tm_turn_in_geglu"),
        None if t.swiz => ("trellis_turn_in_swiz", "tm_turn_in_swiz"),
        None => ("trellis_turn_in", "tm_turn_in_pf"),
    }
}

fn turn_in_accepts(t: &MetalTurnIn, input: usize, form: &dyn Stored) -> bool {
    let bf16 = match (input, t.gated) {
        (0, _) => t.x_bf16,
        (1, Some((u, _))) => u,
        _ => false,
    };
    form.name() == io(bf16)
}

fn turn_in_threads(m: usize, swiz: bool) -> usize {
    if swiz {
        (m * 32).clamp(32, THREADS)
    } else {
        THREADS
    }
}

fn turn_in_rows(t: &MetalTurnIn) -> usize {
    t.shape[0].next_multiple_of(t.pad.max(1))
}

fn turn_in_load(t: &MetalTurnIn, _: usize) -> Option<Load> {
    let [m, k] = t.shape;
    let m_out = turn_in_rows(t);
    let th = turn_in_threads(m, t.swiz);
    let mut reads = vec![(elem(t.x_bf16) * m * k) as f64];
    if let Some((u_bf16, _)) = t.gated {
        reads.push((elem(u_bf16) * m * k) as f64);
    }
    if t.turned {
        reads.push((4 * k) as f64);
    }
    Some(Load {
        threads: (k / BLOCK) * m_out.div_ceil(8) * th,
        group: th,
        trips: 1.0,
        reads,
        written: (2 * m_out * k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn turn_in_launches(t: &MetalTurnIn, step: &Step) -> Vec<Launch> {
    let [m, k] = t.shape;
    let th = turn_in_threads(m, t.swiz);
    let shape = Shape::grid((k / BLOCK, turn_in_rows(t).div_ceil(8)), th);
    if let Some((u_bf16, act)) = t.gated {
        let suh = if t.turned { step.read(2) } else { step.read(0) };
        let flags = usize::from(t.turned)
            | (usize::from(t.pad > 0) << 1)
            | (usize::from(t.x_bf16) << 2)
            | (usize::from(u_bf16) << 3)
            | ((act.code() as usize) << 4);
        let mut args = vec![step.read(0), step.read(1), suh, step.out()];
        args.extend([m, k, flags].map(Arg::count));
        if matches!(act, GatedAct::ClampedSilu(_)) {
            let cap = act.cap();
            args.push(Arg::value(&cap));
        }
        return vec![Launch { args, shape }];
    }
    let suh = if t.turned { step.read(1) } else { step.read(0) };
    let flags =
        usize::from(t.turned) | (usize::from(t.pad > 0) << 1) | (usize::from(t.x_bf16) << 2);
    let mut args = vec![step.read(0), suh, step.out()];
    args.extend([m, k, flags].map(Arg::count));
    vec![Launch { args, shape }]
}

/// Hoisted dual half4 input transform for gate and up.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_turn_in_pf2",
    sizes = [self.shape[0], self.shape[1]],
    work = 2 * self.shape[0] * self.shape[1],
    guess = GUESS,
    accepts = input == 0 && form.name() == io(self.x_bf16) || input > 0 && form.name() == "f32",
    emits = tessera_linear::f32_only,
    needs = Needs::metal(THREADS, 0),
    order = Order::PerConfig,
    source = fixed("tm_turn_in_pf2"),
    launches = turn_in2_launches,
    load = turn_in2_load,
    shared,
    load_key = tessera_lower::load_key((self.shape, self.turned, self.pad, self.x_bf16)),
)]
struct MetalTurnIn2 {
    shape: [usize; 2],
    turned: bool,
    pad: usize,
    x_bf16: bool,
}

impl MetalTurnIn2 {
    fn m_out(self) -> usize {
        self.shape[0].next_multiple_of(self.pad.max(1))
    }
}

fn turn_in2_load(t: &MetalTurnIn2, _: usize) -> Option<Load> {
    let [m, k] = t.shape;
    let m_out = t.m_out();
    let mut reads = vec![(elem(t.x_bf16) * m * k) as f64];
    if t.turned {
        reads.push((4 * k) as f64);
        reads.push((4 * k) as f64);
    }
    Some(Load {
        threads: (k / BLOCK) * m_out.div_ceil(8) * THREADS,
        group: THREADS,
        trips: 1.0,
        reads,
        written: (4 * m_out * k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn turn_in2_launches(t: &MetalTurnIn2, step: &Step) -> Vec<Launch> {
    let [m, k] = t.shape;
    let m_out = t.m_out();
    let (su0, su1) = if t.turned {
        (step.read(1), step.read(2))
    } else {
        (step.read(0), step.read(0))
    };
    let flags = usize::from(t.turned) | (usize::from(t.x_bf16) << 2);
    let mut args = vec![step.read(0), su0, su1, step.out()];
    args.extend([m, m_out, k, flags].map(Arg::count));
    let shape = Shape::grid((k / BLOCK, m_out.div_ceil(8)), THREADS);
    vec![Launch { args, shape }]
}

/// Fused dual gate+up single-simdgroup 16KB dense k4 partial matmul.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("trellis_metal_gu_sg"),
    sizes = [self.shape[0], self.shape[1], self.shape[2], self.splits],
    work = 2 * self.shape[0] * self.shape[1] * self.shape[2],
    guess = GUESS,
    accepts = if input == 0 { form.name() == "f32" } else { form.name() == self.form.name() },
    emits = tessera_linear::f32_only,
    needs = Needs {
        tensor_ops: true,
        ..Needs::metal(TX_THREADS, DB32_SMEM)
    },
    order = Order::PerConfig,
    source = tx_source(k4_sg_entry(self.bm, true)),
    launches = gu_sg_launches,
    load = gu_sg_load,
    load_key = tessera_lower::load_key((self.shape, self.splits, self.bm, self.u_xh_off, self.form.name())),
)]
struct TrellisMetalGuSg {
    shape: [usize; 3],
    splits: usize,
    bm: usize,
    u_xh_off: usize,
    form: &'static dyn Stored,
}

fn gu_sg_load(t: &TrellisMetalGuSg, _: usize) -> Option<Load> {
    let [m, n, k] = t.shape;
    let down = m.div_ceil(t.bm);
    let groups = 2 * (n / BLOCK) * t.splits * down;
    let w_bytes = t.form.bytes(n * k) as f64;
    let x_bytes = (2 * (1 + usize::from(t.u_xh_off > 0)) * down * t.bm * k) as f64;
    let mut load = Load {
        threads: groups * TX_THREADS,
        group: TX_THREADS,
        trips: (k / BLOCK).div_ceil(t.splits) as f64,
        reads: vec![x_bytes, w_bytes, w_bytes],
        written: (4 * 2 * t.splits * m * n) as f64,
        flight: 2048.0,
        ..Load::default()
    };
    load.trip.tensor_flops =
        2.0 * (2 * down * t.bm * n * k) as f64 / (load.threads as f64 * load.trips);
    Some(load)
}

fn gu_sg_launches(t: &TrellisMetalGuSg, step: &Step) -> Vec<Launch> {
    let [m, n, k] = t.shape;
    let shape = Shape::grid((2 * (n / BLOCK) * t.splits, m.div_ceil(t.bm)), TX_THREADS);
    let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
    args.extend([m, n, k, t.splits, t.u_xh_off].map(Arg::count));
    vec![Launch { args, shape }]
}

/// Fused dual dense split-K reduce, gated activation, and optional turn-in.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.emit_half { "trellis_reduce_gated_turn" } else { "trellis_reduce_gated" },
    sizes = [self.shape[0], self.shape[1], self.g_ks, self.u_ks],
    work = self.shape[0] * self.shape[1] * (self.g_ks + self.u_ks),
    guess = GUESS,
    accepts = form.name() == "f32",
    emits = tessera_linear::f32_only,
    needs = Needs::metal(reduce_tile(self.m_out(), self.shape[1], self.goal).1, 0),
    order = Order::PerConfig,
    source = fixed("tm_reduce_gated"),
    launches = red_gated_launches,
    load = red_gated_load,
    load_key = tessera_lower::load_key((
        self.shape,
        [self.pad, self.g_ks, self.u_ks, self.goal],
        [
            self.g_turn,
            self.g_scale,
            self.u_turn,
            self.u_scale,
            self.d_turn,
            self.emit_half,
            self.single_part,
        ],
        [self.act.code(), self.act.cap_bits()],
    )),
)]
struct MetalReduceGated {
    shape: [usize; 2],
    pad: usize,
    g_ks: usize,
    u_ks: usize,
    goal: usize,
    g_turn: bool,
    g_scale: bool,
    u_turn: bool,
    u_scale: bool,
    d_turn: bool,
    emit_half: bool,
    single_part: bool,
    act: GatedAct,
}

impl MetalReduceGated {
    fn m_out(self) -> usize {
        self.shape[0].next_multiple_of(self.pad.max(1))
    }
}

fn red_gated_load(r: &MetalReduceGated, _: usize) -> Option<Load> {
    let [m, k] = r.shape;
    let m_out = r.m_out();
    let (rpt, th) = reduce_tile(m_out, k, r.goal);
    let mut reads = if r.single_part {
        vec![(4 * (r.g_ks + r.u_ks) * m * k) as f64]
    } else {
        vec![(4 * r.g_ks * m * k) as f64, (4 * r.u_ks * m * k) as f64]
    };
    for on in [r.g_scale, r.u_scale, r.emit_half && r.d_turn] {
        if on {
            reads.push((4 * k) as f64);
        }
    }
    let written = if r.emit_half {
        (2 * m_out * k) as f64
    } else {
        (4 * m * k) as f64
    };
    Some(Load {
        threads: (k / BLOCK) * m_out.div_ceil(rpt) * th,
        group: th,
        trips: r.g_ks.max(r.u_ks) as f64,
        reads,
        written,
        flight: 512.0,
        ..Load::default()
    })
}

fn red_gated_launches(r: &MetalReduceGated, step: &Step) -> Vec<Launch> {
    let [m, k] = r.shape;
    let m_out = r.m_out();
    let (rpt, threads) = reduce_tile(m_out, k, r.goal);
    let (g_part, u_part, mut next) = if r.single_part {
        (step.read(0), Arg::at(step.reads[0], r.g_ks * m * k), 1usize)
    } else {
        (step.read(0), step.read(1), 2usize)
    };
    let mut take = |on| {
        if on {
            let a = step.read(next);
            next += 1;
            a
        } else {
            step.read(0)
        }
    };
    let g_svh = take(r.g_scale);
    let u_svh = take(r.u_scale);
    let d_suh = take(r.emit_half && r.d_turn);
    let flags = usize::from(r.g_turn)
        | (usize::from(r.g_scale) << 1)
        | (usize::from(r.u_turn) << 2)
        | (usize::from(r.u_scale) << 3)
        | (usize::from(r.d_turn) << 4)
        | (usize::from(r.emit_half) << 5)
        | ((r.act.code() as usize) << 8)
        | (rpt << 12);
    let cap = r.act.cap();
    let mut args = vec![g_part, u_part, g_svh, u_svh, d_suh, step.out()];
    args.extend([m, m_out, k, r.g_ks, r.u_ks, flags].map(Arg::count));
    args.push(Arg::value(&cap));
    let shape = Shape::grid((k / BLOCK, m_out.div_ceil(rpt)), threads);
    vec![Launch { args, shape }]
}

fn emit_gu_turns(
    way: &mut Vec<Draft>,
    [g_s, u_s]: [MetalSite; 2],
    [g_k, u_k]: [TrellisMetal; 2],
    [g_pad, u_pad]: [usize; 2],
) -> [usize; 2] {
    let [m, _, h_k] = g_s.shape;
    let reads = |s: MetalSite| -> Vec<Read> {
        [Some(s.xw[0]), s.turn[0]]
            .into_iter()
            .flatten()
            .map(Read::Node)
            .collect()
    };
    let len = |pad: usize| (m.next_multiple_of(pad.max(1)) * h_k) / 2;
    let t0 = way.len();
    way.push(Draft::new(
        g_k.turn_in(false, g_pad, None),
        reads(g_s),
        len(g_pad),
    ));
    let t1 = if g_s.turn[0] == u_s.turn[0] && g_pad == u_pad {
        t0
    } else {
        let i = way.len();
        way.push(Draft::new(
            u_k.turn_in(false, u_pad, None),
            reads(u_s),
            len(u_pad),
        ));
        i
    };
    [t0, t1]
}

fn push_choice(out: &mut Vec<Draft>, way: Vec<Draft>, choice: usize) {
    out.extend(way.into_iter().map(|d| d.choice(choice)));
}

/// Fuses split-K `gate` and `up` reductions into `down`'s input transform.
pub(crate) fn try_swiglu_sk(tree: &Tree, down: MetalSite) -> Option<Vec<Draft>> {
    let [m, n, k] = down.shape;
    let tune = TrellisTune::at(&tree.knobs, tessera_lower::plan_target(tree, m));
    if tune.swiglu_chain() == 0 || down.epi != 0 || down.x_bf16 || down.y_bf16 {
        return None;
    }
    let ([g_t, u_t], [g_bf16, u_bf16], act) = find_gated(tree, down.xw[0])?;
    if g_bf16 || u_bf16 || tree.root(g_t) || tree.root(u_t) {
        return None;
    }
    let at = tree.compute_at(down.xw[0]);
    if tree.compute_at(g_t) != at || tree.compute_at(u_t) != at {
        return None;
    }
    let g_s = find_site(tree, g_t)?.ok()?;
    let u_s = find_site(tree, u_t)?.ok()?;
    if g_s.epi != 0
        || u_s.epi != 0
        || g_s.bias.is_some()
        || u_s.bias.is_some()
        || g_s.y_bf16
        || u_s.y_bf16
        || g_s.shape[0] != m
        || g_s.shape[1] != k
        || u_s.shape != g_s.shape
        || u_s.xw[0] != g_s.xw[0]
    {
        return None;
    }
    let dense_a8 = tree.act_dtypes.dense == tessera_lower::form::ActDtype::Int8
        && (tune.a8_min_rows() == 0 || m >= tune.a8_min_rows());
    let has_a8 = |s: &MetalSite| {
        let on = [usize::from(dense_a8), tune.a8_scale()];
        tessera_metal_trellis_a8::mode(
            on,
            [s.bits, s.book],
            s.turn[0].is_some() && !s.x_bf16,
            s.shape[2],
        ) != 0
    };
    if has_a8(&g_s) || has_a8(&u_s) || has_a8(&down) {
        return None;
    }
    if use_tx_deq(m, g_s.book, g_s.bits, tune, 0)
        || use_tx_deq(m, u_s.book, u_s.bits, tune, 0)
        || use_tx_deq(m, down.book, down.bits, tune, 0)
    {
        return None;
    }
    let h_k = g_s.shape[2];
    let g_k4_sg = use_k4_sg(m, g_s.book, g_s.bits, tune, 0, false);
    let u_k4_sg = use_k4_sg(m, u_s.book, u_s.bits, tune, 0, false);
    let d_k4_sg = use_k4_sg(m, down.book, down.bits, tune, 0, false);
    let g_bm = dense_tx_bm(m, k, g_s.book, g_s.bits, tune, 0);
    let u_bm = dense_tx_bm(m, k, u_s.book, u_s.bits, tune, 0);
    let d_bm = dense_tx_bm(m, n, down.book, down.bits, tune, 0);
    let tx_goal = dense_tx_split_goal(tune, tree);
    let g_tx_ks = tx_split_k(tune, tx_goal, m, k, h_k, g_bm);
    let u_tx_ks = tx_split_k(tune, tx_goal, m, k, h_k, u_bm);
    let d_tx_ks = tx_split_k(tune, tx_goal, m, n, k, d_bm);
    let g_sk = split_k(tune, tree, m, k, h_k);
    let u_sk = split_k(tune, tree, m, k, h_k);
    let d_sk = split_k(tune, tree, m, n, k);

    let g_k_sc = TrellisMetal::new(&g_s, tune, g_sk);
    let u_k_sc = TrellisMetal::new(&u_s, tune, u_sk);
    let d_k_sc = TrellisMetal::new(&down, tune, d_sk);

    let mk_red = |g_ks, u_ks, goal, emit_half, pad, single_part| {
        let mut r = if single_part {
            vec![Read::Draft(0)]
        } else {
            vec![Read::Draft(0), Read::Draft(1)]
        };
        let k_red = MetalReduceGated {
            shape: [m, k],
            pad,
            g_ks,
            u_ks,
            goal,
            g_turn: g_s.turn[0].is_some(),
            g_scale: g_s.turn[1].is_some(),
            u_turn: u_s.turn[0].is_some(),
            u_scale: u_s.turn[1].is_some(),
            d_turn: down.turn[0].is_some(),
            emit_half,
            single_part,
            act,
        };
        if let Some(sv) = g_s.turn[1] {
            r.push(Read::Node(sv));
        }
        if let Some(sv) = u_s.turn[1] {
            r.push(Read::Node(sv));
        }
        if emit_half && let Some(su) = down.turn[0] {
            r.push(Read::Node(su));
        }
        let words = if emit_half {
            (k_red.m_out() * k) / 2
        } else {
            m * k
        };
        (k_red, r, words)
    };

    let d_tail: Vec<Read> = [down.turn[1], down.bias]
        .into_iter()
        .flatten()
        .map(Read::Node)
        .collect();
    let mut out = Vec::new();
    let mut choice = 0usize;

    // Scalar/MMA gate+up split-K path.
    let sc_inline_ok =
        m > 8 || (uses_inline(&g_k_sc) && uses_inline(&u_k_sc) && uses_inline(&d_k_sc));
    if g_sk > 1 && u_sk > 1 && sc_inline_ok {
        let emit_gu_sc = |way: &mut Vec<Draft>| -> [usize; 2] {
            if m > tune.mid_rows() {
                let [t0, t1] = emit_gu_turns(way, [g_s, u_s], [g_k_sc, u_k_sc], [0, 0]);
                let gi = way.len();
                way.push(Draft::new(
                    g_k_sc.partial(true),
                    [Read::Draft(t0), Read::Node(g_s.xw[1])],
                    g_sk * m * k,
                ));
                let ui = way.len();
                way.push(Draft::new(
                    u_k_sc.partial(true),
                    [Read::Draft(t1), Read::Node(u_s.xw[1])],
                    u_sk * m * k,
                ));
                [gi, ui]
            } else {
                let gp: Vec<Read> = [Some(g_s.xw[0]), Some(g_s.xw[1]), g_s.turn[0]]
                    .into_iter()
                    .flatten()
                    .map(Read::Node)
                    .collect();
                let up: Vec<Read> = [Some(u_s.xw[0]), Some(u_s.xw[1]), u_s.turn[0]]
                    .into_iter()
                    .flatten()
                    .map(Read::Node)
                    .collect();
                let gi = way.len();
                way.push(Draft::new(g_k_sc.partial_inline(), gp, g_sk * m * k));
                let ui = way.len();
                way.push(Draft::new(u_k_sc.partial_inline(), up, u_sk * m * k));
                [gi, ui]
            }
        };

        // Choice: scalar/MMA down.
        let mut way = Vec::new();
        let [gi, ui] = emit_gu_sc(&mut way);
        let half_down = m > tune.mid_rows();
        let (k_red, mut r_red, red_w) =
            mk_red(g_sk, u_sk, tune.pf_split_goal(), half_down, 0, false);
        (r_red[0], r_red[1]) = (Read::Draft(gi), Read::Draft(ui));
        let ri = way.len();
        way.push(Draft::new(k_red, r_red, red_w));
        let mut d_k = d_k_sc;
        d_k.tx_split = d_tx_ks > 1;
        if half_down {
            if d_sk > 1 {
                let di = way.len();
                way.push(Draft::new(
                    d_k.partial(true),
                    [Read::Draft(ri), Read::Node(down.xw[1])],
                    d_sk * m * n,
                ));
                let rr: Vec<Read> = std::iter::once(Read::Draft(di))
                    .chain(d_tail.iter().copied())
                    .collect();
                way.push(Draft::new(d_k.reduce(), rr, m * n));
            } else {
                let dr: Vec<Read> = [Read::Draft(ri), Read::Node(down.xw[1])]
                    .into_iter()
                    .chain(d_tail.iter().copied())
                    .collect();
                way.push(Draft::new(d_k.after_turn(true), dr, m * n));
            }
        } else if d_sk > 1 {
            let mut dr = vec![Read::Draft(ri), Read::Node(down.xw[1])];
            if let Some(su) = down.turn[0] {
                dr.push(Read::Node(su));
            }
            let di = way.len();
            way.push(Draft::new(d_k.partial_inline(), dr, d_sk * m * n));
            let rr: Vec<Read> = std::iter::once(Read::Draft(di))
                .chain(d_tail.iter().copied())
                .collect();
            way.push(Draft::new(d_k.reduce(), rr, m * n));
        } else {
            let mut dr = vec![Read::Draft(ri), Read::Node(down.xw[1])];
            if let Some(su) = down.turn[0] {
                dr.push(Read::Node(su));
            }
            dr.extend(d_tail.iter().copied());
            way.push(Draft::new(d_k, dr, m * n));
        }
        push_choice(&mut out, way, choice);
        choice += 1;

        // Hybrid choice: scalar gate+up feeding tensor-op down.
        if d_bm > 0 && i32::try_from(d_bm * k).is_ok() {
            let mut way = Vec::new();
            let [gi, ui] = emit_gu_sc(&mut way);
            let (k_red, mut r_red, red_w) = mk_red(g_sk, u_sk, tx_goal, true, d_bm, false);
            (r_red[0], r_red[1]) = (Read::Draft(gi), Read::Draft(ui));
            let ri = way.len();
            way.push(Draft::new(k_red, r_red, red_w));
            emit_tx_down(
                &mut way,
                d_k_sc,
                down,
                [d_bm, d_tx_ks, tx_goal],
                d_k4_sg,
                ri,
                &d_tail,
            );
            push_choice(&mut out, way, choice);
            choice += 1;
        }
    }

    // Tensor-op gate+up split-K path.
    if g_bm > 0
        && u_bm > 0
        && d_bm > 0
        && g_tx_ks > 1
        && u_tx_ks > 1
        && i32::try_from(g_bm * h_k).is_ok()
        && i32::try_from(u_bm * h_k).is_ok()
        && i32::try_from(d_bm * k).is_ok()
    {
        let fuse_gu = tune.swiglu_gu_fuse() != 0
            && g_k4_sg
            && u_k4_sg
            && g_bm == u_bm
            && g_s.turn[0].is_some() == u_s.turn[0].is_some();
        if fuse_gu {
            let mut way = Vec::new();
            let gu_ks = tx_split_k_scaled(tune, tx_goal, m, k, h_k, g_bm, 2);
            let m_pad = m.next_multiple_of(g_bm);
            let u_xh_off = if g_s.turn[0] == u_s.turn[0] {
                let reads: Vec<Read> = [Some(g_s.xw[0]), g_s.turn[0]]
                    .into_iter()
                    .flatten()
                    .map(Read::Node)
                    .collect();
                way.push(Draft::new(
                    g_k_sc.turn_in(false, g_bm, None),
                    reads,
                    (m_pad * h_k) / 2,
                ));
                0usize
            } else {
                let mut reads = vec![Read::Node(g_s.xw[0])];
                if let Some(su0) = g_s.turn[0] {
                    reads.push(Read::Node(su0));
                }
                if let Some(su1) = u_s.turn[0] {
                    reads.push(Read::Node(su1));
                }
                let t2 = MetalTurnIn2 {
                    shape: [m, h_k],
                    turned: g_s.turn[0].is_some(),
                    pad: g_bm,
                    x_bf16: g_s.x_bf16,
                };
                way.push(Draft::new(t2, reads, m_pad * h_k));
                m_pad * h_k
            };
            let gu_mm = TrellisMetalGuSg {
                shape: [m, k, h_k],
                splits: gu_ks,
                bm: g_bm,
                u_xh_off,
                form: g_s.form,
            };
            let gui = way.len();
            way.push(Draft::new(
                gu_mm,
                [Read::Draft(0), Read::Node(g_s.xw[1]), Read::Node(u_s.xw[1])],
                2 * gu_ks * m * k,
            ));
            let (k_red, mut r_red, red_w) = mk_red(gu_ks, gu_ks, tx_goal, true, d_bm, true);
            r_red[0] = Read::Draft(gui);
            let ri = way.len();
            way.push(Draft::new(k_red, r_red, red_w));
            emit_tx_down(
                &mut way,
                d_k_sc,
                down,
                [d_bm, d_tx_ks, tx_goal],
                d_k4_sg,
                ri,
                &d_tail,
            );
            push_choice(&mut out, way, choice);
        } else {
            let mut way = Vec::new();
            let [t0, t1] = emit_gu_turns(&mut way, [g_s, u_s], [g_k_sc, u_k_sc], [g_bm, u_bm]);
            let g_mm = TrellisMetal {
                tx: g_bm,
                splits: g_tx_ks,
                tx_split: true,
                k4_sg: g_k4_sg,
                ..g_k_sc.partial(true)
            };
            let u_mm = TrellisMetal {
                tx: u_bm,
                splits: u_tx_ks,
                tx_split: true,
                k4_sg: u_k4_sg,
                ..u_k_sc.partial(true)
            };
            let gi = way.len();
            way.push(Draft::new(
                g_mm,
                [Read::Draft(t0), Read::Node(g_s.xw[1])],
                g_tx_ks * m * k,
            ));
            let ui = way.len();
            way.push(Draft::new(
                u_mm,
                [Read::Draft(t1), Read::Node(u_s.xw[1])],
                u_tx_ks * m * k,
            ));
            let (k_red, mut r_red, red_w) = mk_red(g_tx_ks, u_tx_ks, tx_goal, true, d_bm, false);
            (r_red[0], r_red[1]) = (Read::Draft(gi), Read::Draft(ui));
            let ri = way.len();
            way.push(Draft::new(k_red, r_red, red_w));
            emit_tx_down(
                &mut way,
                d_k_sc,
                down,
                [d_bm, d_tx_ks, tx_goal],
                d_k4_sg,
                ri,
                &d_tail,
            );
            push_choice(&mut out, way, choice);
        }
    }

    (!out.is_empty()).then_some(out)
}

fn emit_tx_down(
    way: &mut Vec<Draft>,
    d_k: TrellisMetal,
    down: MetalSite,
    [d_bm, d_tx_ks, goal]: [usize; 3],
    k4_sg: bool,
    ri: usize,
    d_tail: &[Read],
) {
    let [m, n, _] = down.shape;
    if d_tx_ks > 1 {
        let tx_mm = TrellisMetal {
            tx: d_bm,
            splits: d_tx_ks,
            tx_split: true,
            k4_sg,
            ..d_k.partial(true)
        };
        let tx_red = TrellisMetal {
            splits: d_tx_ks,
            pf_split_goal: goal,
            ..d_k
        }
        .reduce();
        let di = way.len();
        way.push(Draft::new(
            tx_mm,
            [Read::Draft(ri), Read::Node(down.xw[1])],
            d_tx_ks * m * n,
        ));
        let rr: Vec<Read> = std::iter::once(Read::Draft(di))
            .chain(d_tail.iter().copied())
            .collect();
        way.push(Draft::new(tx_red, rr, m * n));
    } else {
        let tx_mm = TrellisMetal {
            tx: d_bm,
            splits: 1,
            tx_split: false,
            k4_sg,
            ..d_k.after_turn(true)
        };
        let dr: Vec<Read> = [Read::Draft(ri), Read::Node(down.xw[1])]
            .into_iter()
            .chain(d_tail.iter().copied())
            .collect();
        way.push(Draft::new(tx_mm, dr, m * n));
    }
}
