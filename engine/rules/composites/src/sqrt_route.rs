//! Shared matcher for sqrt-softplus MoE router graphs.

use tessera_graph::{Act, DType, DimExpr, Op, Order, Select, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Backend, ByBackend, Draft, Extent, Kernel, Lanes, Launch, Load, Needs, Read, Shape,
    Source, Step, T, Term, Tree, load_key, sites,
};

const MAX_WIDTH: usize = 512;
const MAX_K: usize = 32;

const F_RAW_BF16: u32 = 1 << 0;
const F_SC_BF16: u32 = 1 << 1;
const F_BT_BF16: u32 = 1 << 2;
const F_BV_BF16: u32 = 1 << 3;
const F_MK_BF16: u32 = 1 << 4;
const F_ADD_BF16: u32 = 1 << 5;
const F_MUL_BF16: u32 = 1 << 6;
const F_BIAS_BF16: u32 = 1 << 7;
const F_UNIT_BF16: u32 = 1 << 8;
const F_OUT_BF16: u32 = 1 << 9;
const F_HAS_VL: u32 = 1 << 10;
const F_NORM: u32 = 1 << 11;
const F_WRITE_IDS: u32 = 1 << 12;
const F_VLM_BF16: u32 = 1 << 13;
const F_HAS_GUARD: u32 = 1 << 14;
const F_GUARD_TOK: u32 = 1 << 15;
const F_GNB_BF16: u32 = 1 << 16;
const F_GD_BF16: u32 = 1 << 17;
const F_GMUL_BF16: u32 = 1 << 18;
const F_GADD_BF16: u32 = 1 << 19;

fn bit(on: bool, mask: u32) -> u32 {
    if on { mask } else { 0 }
}

fn plain_io(form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "bf16")
}

fn is_bf16(tree: &Tree, t: T) -> Option<bool> {
    let f = tree.node(t).form;
    plain_io(f).then(|| f.name() == "bf16")
}

use crate::rope_tail::lead_extent;

/// Peels an optional finite non-root `Stage::Scale` off `t`.
pub fn peel_scale(tree: &Tree, t: T) -> (T, f32) {
    match tree.node(t).term {
        Term::Stage(Stage::Scale(v)) if !tree.root(t) && v.is_finite() => (tree.node(t).args[0], v),
        _ => (t, 1.0),
    }
}

fn match_scores(tree: &Tree, scores: T) -> Option<(T, f32, f32, f32)> {
    let sn = tree.node(scores);
    let Term::Stage(Stage::Scale(dn)) = sn.term else {
        return None;
    };
    if !(dn.is_finite() && dn > 0.0) {
        return None;
    }
    let &[s2] = tree.inner(sn.args[0], &Term::Stage(Stage::Act(Act::SignedSqrt)))? else {
        return None;
    };
    let s2n = tree.node(s2);
    if tree.root(s2) {
        return None;
    }
    let Term::Stage(Stage::Scale(up)) = s2n.term else {
        return None;
    };
    if !(up.is_finite() && up > 0.0) {
        return None;
    }
    let &[s4] = tree.inner(s2n.args[0], &Term::Stage(Stage::Act(Act::Softplus)))? else {
        return None;
    };
    let (raw, inv_temp) = peel_scale(tree, s4);
    Some((raw, inv_temp, up, dn))
}

fn match_bias_add(tree: &Tree, add: T, scores: T, width: usize) -> Option<(T, bool)> {
    let &[l, r] = tree.inner(add, &Term::Stage(Stage::Add))? else {
        return None;
    };
    let add_bf = is_bf16(tree, add)?;
    [(l, r), (r, l)].into_iter().find_map(|(s, b)| {
        let ok =
            s == scores && tree.elements(b) == width && tree.node(b).shape.last() == Some(&width);
        ok.then_some((b, add_bf))
    })
}

fn peel_expand(tree: &Tree, t: T, last_ax: u32) -> Option<T> {
    (!tree.root(t))
        .then(|| peel_guard_expand(tree, t, last_ax))
        .flatten()
}

fn peel_inv_mask(tree: &Tree, t: T) -> Option<(T, bool)> {
    if tree.root(t) {
        return None;
    }
    let n = tree.node(t);
    let Term::Stage(Stage::Shift(v)) = n.term else {
        return None;
    };
    if v != 1.0 {
        return None;
    }
    let vlm_bf = is_bf16(tree, t)?;
    let sc = n.args[0];
    if tree.root(sc) {
        return None;
    }
    let scn = tree.node(sc);
    match scn.term {
        Term::Stage(Stage::Scale(-1.0)) => Some((scn.args[0], vlm_bf)),
        _ => None,
    }
}

struct BiasMatch {
    bias_t: T,
    bias_v: Option<T>,
    mask: Option<T>,
    add_bf: bool,
    mul_bf: bool,
    bias_bf: bool,
    vlm_bf: bool,
    readers: usize,
}

fn match_term(
    tree: &Tree,
    mul: T,
    scores: T,
    width: usize,
    last_ax: u32,
) -> Option<(T, T, bool, bool, T)> {
    let &[l, r] = tree.inner(mul, &Term::Stage(Stage::Mul))? else {
        return None;
    };
    let mul_bf = is_bf16(tree, mul)?;
    [(l, r), (r, l)].into_iter().find_map(|(a, m)| {
        let (b, add_bf) = match_bias_add(tree, a, scores, width)?;
        let exp = peel_expand(tree, m, last_ax)?;
        Some((b, exp, add_bf, mul_bf, a))
    })
}

fn match_biased(tree: &Tree, biased: T, scores: T, rows: usize, width: usize) -> Option<BiasMatch> {
    let last_ax = tree.node(biased).shape.len().checked_sub(1)? as u32;
    if let Some((bias_t, add_bf)) = match_bias_add(tree, biased, scores, width) {
        return Some(BiasMatch {
            bias_t,
            bias_v: None,
            mask: None,
            add_bf,
            mul_bf: false,
            bias_bf: false,
            vlm_bf: false,
            readers: 2,
        });
    }
    let &[l, r] = tree.inner(biased, &Term::Stage(Stage::Add))? else {
        return None;
    };
    let bias_bf = is_bf16(tree, biased)?;
    let (bt, mt, add_a, mul_a, na) = match_term(tree, l, scores, width, last_ax)?;
    let (bv, mv, add_b, mul_b, nb) = match_term(tree, r, scores, width, last_ax)?;
    if na == nb || add_a != add_b || mul_a != mul_b {
        return None;
    }
    let (bias_t, bias_v, mask, vlm_bf) = if let Some((m0, vb)) = peel_inv_mask(tree, mv)
        && m0 == mt
    {
        (bt, bv, mt, vb)
    } else if let Some((m0, vb)) = peel_inv_mask(tree, mt)
        && m0 == mv
    {
        (bv, bt, mv, vb)
    } else {
        return None;
    };
    if tree.elements(mask) != rows {
        return None;
    }
    Some(BiasMatch {
        bias_t,
        bias_v: Some(bias_v),
        mask: Some(mask),
        add_bf: add_a,
        mul_bf: mul_a,
        bias_bf,
        vlm_bf,
        readers: 3,
    })
}

struct GuardMatch {
    inner: T,
    guard: T,
    src: T,
    bos: u32,
    tok_off: usize,
    from_tok: bool,
    gd_bf: bool,
    src_bf: bool,
    mul_bf: bool,
    add_bf: bool,
}

fn only_inner(tree: &Tree, t: T) -> bool {
    !tree.outputs.iter().any(|&(o, _)| o == t) && tree.readers_of(t).len() == 1
}

fn peel_guard_expand(tree: &Tree, t: T, last_ax: u32) -> Option<T> {
    let n = tree.node(t);
    match &n.term {
        Term::Op(Op::View(View::Expand { axis, .. })) if *axis == last_ax => Some(n.args[0]),
        _ => None,
    }
}

fn peel_bos_tok(tree: &Tree, nb: T, rows: usize) -> Option<(T, u32, usize)> {
    if !only_inner(tree, nb) {
        return None;
    }
    let (inner, tok_off) = match &tree.node(nb).term {
        Term::Op(Op::View(View::Slice {
            axis: 0,
            start: DimExpr::Const(off),
            ..
        })) => {
            let arg = tree.node(nb).args[0];
            if !only_inner(tree, arg) {
                return None;
            }
            (arg, *off as usize)
        }
        _ => (nb, 0usize),
    };
    let cur = match &tree.node(inner).term {
        Term::Op(Op::View(View::Reshape(_))) => {
            let arg = tree.node(inner).args[0];
            if !only_inner(tree, arg) {
                return None;
            }
            arg
        }
        _ => inner,
    };
    let n = tree.node(cur);
    let Term::Stage(Stage::Min(hi)) = n.term else {
        return None;
    };
    if hi != 1.0 {
        return None;
    }
    let d = n.args[0];
    if !only_inner(tree, d) {
        return None;
    }
    let dn = tree.node(d);
    let (tok, bos) = match dn.term {
        Term::Op(Op::Cast(DType::F32)) => (dn.args[0], 0u32),
        Term::Stage(Stage::Mul) if dn.args.len() == 2 && dn.args[0] == dn.args[1] => {
            let sh_id = dn.args[0];
            if !only_inner(tree, sh_id) {
                return None;
            }
            let sn = tree.node(sh_id);
            let Term::Stage(Stage::Shift(sh)) = sn.term else {
                return None;
            };
            let pos = -sh;
            if !(pos.is_finite() && pos >= 0.0 && pos.fract() == 0.0 && pos <= 16_777_216.0) {
                return None;
            }
            let c_id = sn.args[0];
            if !only_inner(tree, c_id) {
                return None;
            }
            let cn = tree.node(c_id);
            if cn.term != Term::Op(Op::Cast(DType::F32)) {
                return None;
            }
            (cn.args[0], pos as u32)
        }
        _ => return None,
    };
    let ok = tree.node(tok).form.name() == "u32"
        && tok_off
            .checked_add(rows)
            .is_some_and(|end| end <= tree.elements(tok));
    ok.then_some((tok, bos, tok_off))
}

fn match_guard(tree: &Tree, biased: T, rows: usize, width: usize) -> Option<GuardMatch> {
    let last_ax = tree.node(biased).shape.len().checked_sub(1)? as u32;
    let &[l, r] = tree.inner(biased, &Term::Stage(Stage::Add))? else {
        return None;
    };
    let add_bf = is_bf16(tree, biased)?;
    for (inner, side) in [(l, r), (r, l)] {
        let Some(&[ml, mr]) = tree.inner(side, &Term::Stage(Stage::Mul)) else {
            continue;
        };
        let Some(mul_bf) = is_bf16(tree, side) else {
            continue;
        };
        for (exp, guard) in [(ml, mr), (mr, ml)] {
            if tree.elements(guard) != width || tree.node(guard).shape.last() != Some(&width) {
                continue;
            }
            let Some(gd_bf) = is_bf16(tree, guard) else {
                continue;
            };
            let Some(nb) = peel_guard_expand(tree, exp, last_ax) else {
                continue;
            };
            if tree.elements(nb) != rows {
                continue;
            }
            let (src, bos, tok_off, from_tok, src_bf) = match peel_bos_tok(tree, nb, rows) {
                Some((tok, bos, off)) => (tok, bos, off, true, false),
                None => {
                    let Some(bf) = is_bf16(tree, nb) else {
                        continue;
                    };
                    (nb, 0, 0, false, bf)
                }
            };
            return Some(GuardMatch {
                inner,
                guard,
                src,
                bos,
                tok_off,
                from_tok,
                gd_bf,
                src_bf,
                mul_bf,
                add_bf,
            });
        }
    }
    None
}

/// The matched sqrt-softplus router graph.
pub struct SqrtRoute {
    pub rows: Extent,
    pub width: usize,
    k: usize,
    flags: u32,
    bos_token: u32,
    tok_off: usize,
    inv_temp: f32,
    sqrt_up: f32,
    sqrt_dn: f32,
    route_scale: f32,
    reads: Vec<Read>,
    ids: T,
    write_ids: bool,
}

impl SqrtRoute {
    /// Builds a `Draft` for CUDA or Metal from this match.
    pub fn into_draft(
        self,
        metal: bool,
        name: &'static str,
        src: &'static str,
        entry: &'static str,
    ) -> Draft {
        let len = self.rows.most() * self.k;
        let kernel = Ds41Route {
            rows: self.rows,
            width: self.width,
            k: self.k,
            flags: self.flags,
            bos_token: self.bos_token,
            tok_off: self.tok_off,
            inv_temp: self.inv_temp,
            sqrt_up: self.sqrt_up,
            sqrt_dn: self.sqrt_dn,
            route_scale: self.route_scale,
            metal,
            name,
            src,
            entry,
        };
        let mut draft = Draft::new(kernel, self.reads, len);
        if self.write_ids {
            draft = draft.also(self.ids, len);
        }
        draft
    }
}

/// Matches a sqrt-softplus router at `at`, else `None`.
pub fn match_sqrt_route(tree: &Tree, at: T) -> Option<SqrtRoute> {
    let end = tree.node(at);
    let (unit_id, route_scale, has_scale) = match end.term {
        Term::Stage(Stage::Scale(s)) if s.is_finite() => {
            let inner = end.args[0];
            if tree.root(inner) {
                return None;
            }
            (inner, s, true)
        }
        Term::Stage(Stage::UnitSum) => (at, 1.0f32, false),
        _ => return None,
    };
    let out_form = writable(end.form);
    if !plain_io(out_form) {
        return None;
    }
    let out_bf = out_form.name() == "bf16";
    let (take_id, norm, unit_bf) = if tree.node(unit_id).term == Term::Stage(Stage::UnitSum) {
        let ubf = has_scale && is_bf16(tree, unit_id)?;
        (tree.node(unit_id).args[0], true, ubf)
    } else {
        (unit_id, false, false)
    };
    let &[scores, ids] = tree.inner(take_id, &Term::Op(Op::Select(Select::Take)))? else {
        return None;
    };
    let sc_bf = is_bf16(tree, scores)?;
    let tk_bf = is_bf16(tree, take_id)?;
    if tk_bf && !sc_bf {
        return None;
    }
    let top: sites::Top = tree.site(ids)?;
    let (width, k) = (top.width, top.k);
    if top.rows == 0 || width == 0 || width > MAX_WIDTH || k == 0 || k > MAX_K.min(width) {
        return None;
    }
    if top.first != 0 || top.whole != width {
        return None;
    }
    let rank = tree.node(top.x).shape.len();
    let rows = lead_extent(&tree.node(top.x).extents[..rank.checked_sub(1)?])?;
    if rows.most() != top.rows || tree.elements(scores) != top.rows * width {
        return None;
    }
    let (raw, inv_temp, sqrt_up, sqrt_dn) = match_scores(tree, scores)?;
    let raw_bf = is_bf16(tree, raw)?;
    if tree.elements(raw) != top.rows * width {
        return None;
    }
    let (bm, gm) = match match_biased(tree, top.x, scores, top.rows, width) {
        Some(bm) => (bm, None),
        None => {
            let gm = match_guard(tree, top.x, top.rows, width)?;
            let bm = match_biased(tree, gm.inner, scores, top.rows, width)?;
            (bm, Some(gm))
        }
    };
    let is_out = tree.outputs.iter().any(|&(o, _)| o == scores);
    if is_out || tree.readers_of(scores).len() != bm.readers {
        return None;
    }
    let bt_bf = is_bf16(tree, bm.bias_t)?;
    let (bv_bf, mk_bf, has_vl) = match (bm.bias_v, bm.mask) {
        (Some(bv), Some(mk)) => (is_bf16(tree, bv)?, is_bf16(tree, mk)?, true),
        _ => (false, false, false),
    };
    let write_ids = tree.root(ids);
    let mut flags = bit(raw_bf, F_RAW_BF16)
        | bit(sc_bf, F_SC_BF16)
        | bit(bt_bf, F_BT_BF16)
        | bit(bv_bf, F_BV_BF16)
        | bit(mk_bf, F_MK_BF16)
        | bit(bm.add_bf, F_ADD_BF16)
        | bit(bm.mul_bf, F_MUL_BF16)
        | bit(bm.bias_bf, F_BIAS_BF16)
        | bit(unit_bf, F_UNIT_BF16)
        | bit(out_bf, F_OUT_BF16)
        | bit(has_vl, F_HAS_VL)
        | bit(norm, F_NORM)
        | bit(write_ids, F_WRITE_IDS)
        | bit(bm.vlm_bf, F_VLM_BF16);
    let mut reads = vec![Read::Node(raw), Read::Node(bm.bias_t)];
    if let (Some(bv), Some(mk)) = (bm.bias_v, bm.mask) {
        reads.push(Read::Node(bv));
        reads.push(Read::Node(mk));
    }
    let (bos_token, tok_off) = if let Some(gm) = gm {
        flags |= F_HAS_GUARD
            | bit(gm.from_tok, F_GUARD_TOK)
            | bit(gm.src_bf, F_GNB_BF16)
            | bit(gm.gd_bf, F_GD_BF16)
            | bit(gm.mul_bf, F_GMUL_BF16)
            | bit(gm.add_bf, F_GADD_BF16);
        reads.push(Read::Node(gm.guard));
        reads.push(Read::Node(gm.src));
        (gm.bos, gm.tok_off)
    } else {
        (0, 0)
    };
    Some(SqrtRoute {
        rows,
        width,
        k,
        flags,
        bos_token,
        tok_off,
        inv_temp,
        sqrt_up,
        sqrt_dn,
        route_scale,
        reads,
        ids,
        write_ids,
    })
}

const MAX_WARPS: usize = 16;
const SMEM: usize = MAX_WARPS * MAX_K * 12;

fn io_match(bf16: bool, form: &dyn Stored) -> bool {
    form.name() == if bf16 { "bf16" } else { "f32" }
}

/// Fused router kernel shared by the CUDA and Metal rules.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.name,
    sizes = [self.rows.most(), self.width, self.k],
    work = self.rows.most() * self.width * self.k,
    accepts = self.route_accepts(input, form),
    emits = self.route_emits(form),
    needs = self.route_needs(),
    order = Order::PerConfig,
    source = self.route_source(),
    launches = self.route_launches(step),
    load = self.route_load(len),
    load_key = load_key((self.metal, self.rows, self.width, self.k, self.flags)),
    side_route = true,
    unproven,
    pdl,
)]
struct Ds41Route {
    rows: Extent,
    width: usize,
    k: usize,
    flags: u32,
    bos_token: u32,
    tok_off: usize,
    inv_temp: f32,
    sqrt_up: f32,
    sqrt_dn: f32,
    route_scale: f32,
    metal: bool,
    name: &'static str,
    src: &'static str,
    entry: &'static str,
}

impl Ds41Route {
    fn wide(&self) -> bool {
        self.rows.most() <= 32 && self.width > 32
    }

    fn rows_per_cta(&self) -> usize {
        if self.rows.most() <= 32 { 1 } else { 4 }
    }

    fn warps(&self) -> usize {
        if self.wide() {
            match self.width {
                ..=128 => 4,
                129..=256 => 8,
                257..=384 => 12,
                _ => 16,
            }
        } else {
            self.rows_per_cta()
        }
    }

    fn threads(&self) -> usize {
        if self.metal {
            (self.width.div_ceil(32) * 32).min(512)
        } else {
            self.warps() * 32
        }
    }

    fn smem(&self) -> usize {
        if self.metal {
            SMEM
        } else if self.wide() {
            self.warps() * 32 * 12
        } else {
            0
        }
    }

    fn has(&self, mask: u32) -> bool {
        (self.flags & mask) != 0
    }

    fn route_source(&self) -> Source {
        if self.metal {
            Source::metal(self.src, self.entry)
        } else {
            Source::Fixed {
                text: ByBackend::from_fn(|_| self.src),
                entry: self.entry,
            }
        }
    }

    fn route_needs(&self) -> Needs {
        if self.metal {
            Needs::metal(self.threads(), self.smem())
        } else {
            Needs {
                lanes: Lanes::OneOf(&[32]),
                group_bytes: self.smem(),
                group_threads: self.threads(),
                compiler: true,
                lacks: Backend::Cuda.others(),
                ..Needs::default()
            }
        }
    }

    fn route_accepts(&self, input: usize, form: &dyn Stored) -> bool {
        let vl = self.has(F_HAS_VL);
        let g0 = if vl { 4 } else { 2 };
        match input {
            0 => io_match(self.has(F_RAW_BF16), form),
            1 => io_match(self.has(F_BT_BF16), form),
            2 if vl => io_match(self.has(F_BV_BF16), form),
            3 if vl => io_match(self.has(F_MK_BF16), form),
            i if self.has(F_HAS_GUARD) && i == g0 => io_match(self.has(F_GD_BF16), form),
            i if self.has(F_HAS_GUARD) && i == g0 + 1 => {
                if self.has(F_GUARD_TOK) {
                    form.name() == "u32"
                } else {
                    io_match(self.has(F_GNB_BF16), form)
                }
            }
            _ => false,
        }
    }

    fn route_emits(&self, form: &dyn Stored) -> bool {
        io_match(self.has(F_OUT_BF16), form)
    }

    fn route_launches(&self, step: &Step) -> Vec<Launch> {
        let vl = self.has(F_HAS_VL);
        let g0 = if vl { 4 } else { 2 };
        let bias_v = if vl { step.read(2) } else { step.read(0) };
        let mask = if vl { step.read(3) } else { step.read(0) };
        let gd = if self.has(F_HAS_GUARD) {
            step.read(g0)
        } else {
            step.read(0)
        };
        let gsrc = if self.has(F_HAS_GUARD) {
            step.read(g0 + 1)
        } else {
            step.read(0)
        };
        let out_ids = if self.has(F_WRITE_IDS) {
            step.out_at(1)
        } else {
            step.out()
        };
        let rows = self.rows.most().max(1);
        let grid = if self.metal {
            rows
        } else {
            rows.div_ceil(self.rows_per_cta())
        };
        vec![Launch {
            args: vec![
                step.read(0),
                step.read(1),
                bias_v,
                mask,
                gd,
                gsrc,
                step.out(),
                out_ids,
                Arg::value(&self.inv_temp),
                Arg::value(&self.sqrt_up),
                Arg::value(&self.sqrt_dn),
                Arg::value(&self.route_scale),
                Arg::size(self.rows),
                Arg::count(self.width),
                Arg::count(self.k),
                Arg::count(self.flags as usize),
                Arg::count(self.bos_token as usize),
                Arg::count(self.tok_off),
            ],
            shape: Shape::grid((grid, 1), self.threads()),
        }]
    }

    fn route_load(&self, _: usize) -> Option<Load> {
        let rows = self.rows.most().max(1);
        let b = |m| if self.has(m) { 2usize } else { 4 };
        let mut reads = vec![
            (rows * self.width * b(F_RAW_BF16)) as f64,
            (self.width * b(F_BT_BF16)) as f64,
        ];
        if self.has(F_HAS_VL) {
            reads.push((self.width * b(F_BV_BF16)) as f64);
            reads.push((rows * b(F_MK_BF16)) as f64);
        }
        if self.has(F_HAS_GUARD) {
            reads.push((self.width * b(F_GD_BF16)) as f64);
            let src_b = if self.has(F_GUARD_TOK) {
                4
            } else {
                b(F_GNB_BF16)
            };
            reads.push((rows * src_b) as f64);
        }
        let id_b = if self.has(F_WRITE_IDS) { 4 } else { 0 };
        let (threads, trips) = if self.metal || self.wide() {
            (rows * self.threads(), (self.k + 1) as f64)
        } else {
            (rows * 32, (self.width.div_ceil(32) + self.k) as f64)
        };
        Some(Load {
            threads,
            group: self.threads(),
            trips,
            reads,
            written: (rows * self.k * (b(F_OUT_BF16) + id_b)) as f64,
            flight: 256.0,
            group_bytes: self.smem() as f64,
            ..Load::default()
        })
    }
}
