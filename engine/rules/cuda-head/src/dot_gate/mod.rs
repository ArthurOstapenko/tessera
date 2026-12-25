//! CUDA fused dot-mean gate multiply and optional grouped RMSNorm.

use tessera_device::{Backend, bf16_mask, cuda_rule, form_bf16, needs};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Term, Tree,
    load_key, plan_target,
};

const SRC: &str = include_str!("kernel.cu");
const THREADS: usize = 256;
const SMEM: usize = 2 * (THREADS / 32) * 4;

tessera_device::device_module!(dg_text, dg_source_with = Cuda("dot_gate.kernel", SRC, &[]));

tessera_lower::knob_table! {
    kernel "cuda_dot_gate" as DotGateTune;
    enabled = 1, knob 0..=1;
}

/// Fused dot-mean signed-sqrt sigmoid gate multiply and optional norm.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.has_norm { "cuda_dot_gate_norm" } else { "cuda_dot_gate_mul" },
    sizes = [self.rows.most(), self.hc, self.hidden],
    work = self.rows.most() * self.hc * self.hidden,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, SMEM, THREADS),
    accepts = dg_accepts,
    emits = dg_emits_at(self, 0, form),
    emits_at = dg_emits_at,
    source = dg_source(self),
    launches = dg_launches,
    load = dg_load,
    load_key = load_key((
        self.rows,
        self.hc,
        self.hidden,
        self.flags,
        self.has_norm,
        self.save_gv,
    )),
    pdl,
)]
struct DotGate {
    rows: Extent,
    hc: usize,
    hidden: usize,
    scale: f32,
    eps: f32,
    /// Bits: 0=k, 1=q, 2=v, 3=gain, 4=gv, 5=out bf16.
    flags: u8,
    has_norm: bool,
    save_gv: bool,
}

impl DotGate {
    fn bit(self, i: u8) -> bool {
        ((self.flags >> i) & 1) != 0
    }

    fn fast_bf16(self) -> bool {
        let base = self.bit(0) && self.bit(1) && self.bit(2) && self.bit(4);
        let norm_ok = !self.has_norm || (self.bit(3) && self.bit(5));
        base && norm_ok && self.hidden.is_multiple_of(8)
    }
}

fn dg_source(k: &DotGate) -> Source {
    let entry = match (k.fast_bf16(), k.has_norm, k.save_gv) {
        (true, false, _) => "cuda_dot_gate_mul_bf16",
        (false, false, _) => "cuda_dot_gate_mul_gen",
        (true, true, false) => "cuda_dot_gate_norm_bf16",
        (false, true, false) => "cuda_dot_gate_norm_gen",
        (true, true, true) => "cuda_dot_gate_norm_save_bf16",
        (false, true, true) => "cuda_dot_gate_norm_save_gen",
    };
    dg_source_with(entry, [])
}

fn dg_accepts(k: &DotGate, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.bit(0)),
        1 => form_bf16(form) == Some(k.bit(1)),
        2 => form_bf16(form) == Some(k.bit(2)),
        3 if k.has_norm => form_bf16(form) == Some(k.bit(3)),
        _ => false,
    }
}

fn dg_emits_at(k: &DotGate, output: usize, form: &dyn Stored) -> bool {
    match (output, k.has_norm, k.save_gv) {
        (0, false, _) => form_bf16(form) == Some(k.bit(4)),
        (0, true, _) => form_bf16(form) == Some(k.bit(5)),
        (1, true, true) => form_bf16(form) == Some(k.bit(4)),
        _ => false,
    }
}

fn dg_launches(k: &DotGate, step: &Step) -> Vec<Launch> {
    let gain = if k.has_norm {
        step.read(3)
    } else {
        step.read(0)
    };
    let gv = if k.save_gv {
        step.out_at(1)
    } else {
        step.out()
    };
    let grid = k.rows.most().max(1) * k.hc;
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            gain,
            step.out(),
            gv,
            Arg::value(&k.scale),
            Arg::value(&k.eps),
            Arg::size(k.rows),
            Arg::count(k.hc),
            Arg::count(k.hidden),
            Arg::count(usize::from(k.flags)),
        ],
        shape: Shape::grid((grid, 1), THREADS),
    }]
}

fn dg_load(k: &DotGate, _: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let eb = |bit| if k.bit(bit) { 2usize } else { 4 };
    let slice = rows * k.hc * k.hidden;
    let mut reads = vec![
        (slice * eb(0)) as f64,
        (slice * eb(1)) as f64,
        (rows * k.hidden * eb(2)) as f64,
    ];
    if k.has_norm {
        reads.push((k.hc * k.hidden * eb(3)) as f64);
    }
    let mut written = if k.has_norm {
        (slice * eb(5)) as f64
    } else {
        (slice * eb(4)) as f64
    };
    if k.save_gv {
        written += (slice * eb(4)) as f64;
    }
    Some(Load {
        threads: rows * k.hc * THREADS,
        group: THREADS,
        trips: k.hidden.div_ceil(THREADS * 8) as f64,
        trip: Ops {
            loads: 3.0,
            stores: if k.save_gv { 2.0 } else { 1.0 },
            float: 24.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads,
        written,
        flight: 256.0,
        group_bytes: SMEM as f64,
    })
}

fn peel_row_bcast(tree: &Tree, mut t: T, full_w: usize) -> Option<T> {
    if tree.node(t).shape.last() != Some(&full_w) {
        return None;
    }
    while !tree.leaf(t) {
        let n = tree.node(t);
        match n.term {
            Term::Op(Op::View(View::Expand { axis, .. })) => {
                if (axis as usize) + 1 >= n.shape.len() || n.shape.last() != Some(&full_w) {
                    return None;
                }
                t = n.args[0];
            }
            Term::Op(Op::View(View::Reshape(_))) => {
                if n.shape.last() != Some(&full_w) {
                    return None;
                }
                t = n.args[0];
            }
            _ => break,
        }
    }
    (tree.elements(t) == full_w).then_some(t)
}

fn unwrap_axis_expand(tree: &Tree, t: T, want_ax: u32, want_sh: &[usize]) -> Option<T> {
    let n = tree.node(t);
    let Term::Op(Op::View(View::Expand { axis, .. })) = n.term else {
        return None;
    };
    if tree.root(t) || axis != want_ax || n.shape != want_sh {
        return None;
    }
    let src = n.args[0];
    let s = &tree.node(src).shape;
    let ax = want_ax as usize;
    let fits = s.len() == want_sh.len()
        && s[ax] == 1
        && (0..s.len()).all(|i| i == ax || s[i] == want_sh[i]);
    fits.then(|| tree.strip_reshapes(src))
}

struct GateSite {
    k: T,
    q: T,
    v: T,
    rows: Extent,
    hc: usize,
    hidden: usize,
    scale: f32,
    k_bf: bool,
    q_bf: bool,
    v_bf: bool,
    gv_bf: bool,
}

fn match_gate(tree: &Tree, gv: T) -> Option<GateSite> {
    let gn = tree.node(gv);
    if gn.term != Term::Stage(Stage::Mul) || gn.args.len() != 2 || gn.shape.len() < 2 {
        return None;
    }
    let gv_bf = form_bf16(writable(gn.form))?;
    let rank = gn.shape.len();
    let (hc, hidden) = (gn.shape[rank - 2], gn.shape[rank - 1]);
    if hc == 0 || hidden == 0 {
        return None;
    }
    let lead = &gn.extents[..rank - 2];
    if lead.is_empty() {
        return None;
    }
    let (rt_ext, fixed) = lead.iter().try_fold((None, 1usize), |(rt, fx), &e| {
        if e.runtime() {
            rt.is_none().then_some((Some(e), fx))
        } else {
            fx.checked_mul(e.most()).map(|n| (rt, n))
        }
    })?;
    let rows = match rt_ext {
        Some(r) => r.times(fixed),
        None => Extent::Fixed(fixed),
    };
    let row_cnt = rows.most();
    if row_cnt == 0
        || row_cnt
            .checked_mul(hc)
            .is_none_or(|g| g > i32::MAX as usize)
        || u32::try_from(row_cnt).is_err()
        || u32::try_from(hc).is_err()
        || u32::try_from(hidden).is_err()
        || row_cnt
            .checked_mul(hc)?
            .checked_mul(hidden)?
            .checked_mul(4)
            .is_none()
    {
        return None;
    }
    let hc_ax = (rank - 2) as u32;
    let hid_ax = (rank - 1) as u32;
    let [a, b] = [gn.args[0], gn.args[1]];
    for (v_exp, g_exp) in [(a, b), (b, a)] {
        let Some(val) = unwrap_axis_expand(tree, v_exp, hc_ax, &gn.shape) else {
            continue;
        };
        if tree.elements(val) != row_cnt * hidden {
            continue;
        }
        let Some(sig) = unwrap_axis_expand(tree, g_exp, hid_ax, &gn.shape) else {
            continue;
        };
        if tree.elements(sig) != row_cnt * hc {
            continue;
        }
        let Some(&[ss]) = tree.inner(sig, &Term::Stage(Stage::Act(Act::Sigmoid))) else {
            continue;
        };
        let Some(&[sc_id]) = tree.inner(ss, &Term::Stage(Stage::Act(Act::SignedSqrt))) else {
            continue;
        };
        let (mean_id, scale) = match tree.node(sc_id).term {
            Term::Stage(Stage::Scale(s)) if !tree.root(sc_id) => (tree.node(sc_id).args[0], s),
            _ => (sc_id, 1.0),
        };
        let Some(&[prod]) = tree.inner(mean_id, &Term::Op(Op::Mean(hid_ax))) else {
            continue;
        };
        let Some(&[k, q]) = tree.inner(prod, &Term::Stage(Stage::Mul)) else {
            continue;
        };
        if tree.node(k).shape != gn.shape || tree.node(q).shape != gn.shape {
            continue;
        }
        let (Some(k_bf), Some(q_bf), Some(v_bf)) = (
            form_bf16(tree.node(k).form),
            form_bf16(tree.node(q).form),
            form_bf16(tree.node(val).form),
        ) else {
            continue;
        };
        return Some(GateSite {
            k,
            q,
            v: val,
            rows,
            hc,
            hidden,
            scale,
            k_bf,
            q_bf,
            v_bf,
            gv_bf,
        });
    }
    None
}

fn match_norm(tree: &Tree, at: T) -> Option<(T, T, T, f32, bool, bool)> {
    let end = tree.node(at);
    if end.term != Term::Stage(Stage::Add) || end.args.len() != 2 {
        return None;
    }
    let out_bf = form_bf16(writable(end.form))?;
    let full_w = *end.shape.last()?;
    let [a, b] = [end.args[0], end.args[1]];
    for (r, m) in [(a, b), (b, a)] {
        let r_base = match &tree.node(r).term {
            Term::Op(Op::View(View::Reshape(_))) => *tree.node(r).args.first()?,
            _ => r,
        };
        let Term::Stage(Stage::Rms { eps }) = tree.node(r_base).term else {
            continue;
        };
        if !eps.is_finite() || eps < 0.0 {
            continue;
        }
        let &[gv] = tree.node(r_base).args.as_slice() else {
            continue;
        };
        let mn = tree.node(m);
        if tree.root(m) || mn.term != Term::Stage(Stage::Mul) {
            continue;
        }
        let &[u, v] = mn.args.as_slice() else {
            continue;
        };
        let gain_raw = if u == r {
            v
        } else if v == r {
            u
        } else {
            continue;
        };
        let Some(gain) = peel_row_bcast(tree, gain_raw, full_w) else {
            continue;
        };
        let gain_bf = form_bf16(tree.node(gain).form)?;
        return Some((gv, r_base, gain, eps, gain_bf, out_bf));
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some((gv, r_base, gain, eps, gain_bf, out_bf)) = match_norm(tree, at) {
        let s = match_gate(tree, gv)?;
        let full_w = s.hc.checked_mul(s.hidden)?;
        if tree.node(at).shape.last() != Some(&full_w)
            || tree.elements(at) != s.rows.most() * full_w
        {
            return None;
        }
        let tune = DotGateTune::at(&tree.knobs, plan_target(tree, s.rows.most()));
        if tune.enabled() == 0 {
            return None;
        }
        let save_gv = !tree.users(gv).iter().all(|&u| u == r_base);
        if save_gv {
            if tree.outputs.iter().any(|&(o, _)| o == gv) {
                return None;
            }
            if ((gv.0 + 1)..at.0)
                .map(T)
                .any(|u| u != r_base && tree.node(u).args.contains(&gv))
            {
                return None;
            }
        }
        let flags = bf16_mask(&[s.k_bf, s.q_bf, s.v_bf, gain_bf, s.gv_bf, out_bf]);
        let kernel = DotGate {
            rows: s.rows,
            hc: s.hc,
            hidden: s.hidden,
            scale: s.scale,
            eps,
            flags,
            has_norm: true,
            save_gv,
        };
        let total = s.rows.most() * full_w;
        let reads = vec![
            Read::Node(s.k),
            Read::Node(s.q),
            Read::Node(s.v),
            Read::Node(gain),
        ];
        let mut draft = Draft::new(kernel, reads, total);
        if save_gv {
            draft = draft.also(gv, total);
        }
        return Some(vec![draft]);
    }
    let s = match_gate(tree, at)?;
    let tune = DotGateTune::at(&tree.knobs, plan_target(tree, s.rows.most()));
    if tune.enabled() == 0 {
        return None;
    }
    let flags = bf16_mask(&[s.k_bf, s.q_bf, s.v_bf, false, s.gv_bf, false]);
    let kernel = DotGate {
        rows: s.rows,
        hc: s.hc,
        hidden: s.hidden,
        scale: s.scale,
        eps: 0.0,
        flags,
        has_norm: false,
        save_gv: false,
    };
    let total = s.rows.most() * s.hc * s.hidden;
    Some(vec![Draft::new(kernel, [s.k, s.q, s.v], total)])
}

cuda_rule!("cuda_dot_gate", propose);
