//! Shared site matching and multi-output group helpers for `bf16_multi`.

use tessera_graph::{Act, Op, Stage};
use tessera_linear::gemv_epilogue;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Ops, Read, Shape, Step, T, Term, Tree, load_key,
};

pub(crate) const MAX_OUTS: usize = 6;

pub(crate) fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == BF16_FORM.name() => Some(true),
        n if n == F32_FORM.name() => Some(false),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct MultiGroup {
    pub(crate) count: u8,
    pub(crate) y_mask: u32,
    pub(crate) ns: [usize; MAX_OUTS],
    pub(crate) modes: [u32; MAX_OUTS],
    pub(crate) a: [f32; MAX_OUTS],
    pub(crate) b: [f32; MAX_OUTS],
}

impl MultiGroup {
    pub(crate) fn swiglu(n: usize, y_mask: u32) -> Self {
        Self {
            count: 2,
            y_mask,
            ns: [n, 0, 0, 0, 0, 0],
            modes: [0; MAX_OUTS],
            a: [1.0; MAX_OUTS],
            b: [1.0; MAX_OUTS],
        }
    }

    pub(crate) fn from_sites(group: &[Site]) -> (Self, Vec<Read>) {
        let mut g = Self {
            count: group.len() as u8,
            y_mask: 0,
            ns: [0; MAX_OUTS],
            modes: [0; MAX_OUTS],
            a: [1.0; MAX_OUTS],
            b: [1.0; MAX_OUTS],
        };
        let mut reads = Vec::with_capacity(1 + group.len());
        reads.push(Read::Node(group[0].x));
        for (i, s) in group.iter().enumerate() {
            (g.ns[i], g.modes[i], g.a[i], g.b[i]) = (s.n, s.mode, s.a, s.b);
            g.y_mask |= u32::from(s.y_bf16) << i;
            reads.push(Read::Node(s.w));
        }
        (g, reads)
    }

    pub(crate) fn with_epi_round(mut self, group: &[Site]) -> Self {
        for (m, s) in self.modes.iter_mut().zip(group) {
            *m |= s.epi_round;
        }
        self
    }

    pub(crate) fn count(self) -> usize {
        self.count as usize
    }

    pub(crate) fn total_n(self) -> usize {
        self.ns[..self.count()].iter().sum()
    }

    pub(crate) fn y_bf16(self, idx: usize) -> bool {
        ((self.y_mask >> idx) & 1) != 0
    }

    pub(crate) fn emits_at(self, output: usize, form: &dyn Stored) -> bool {
        output >= self.count() || plain_bf16(form) == Some(self.y_bf16(output))
    }

    pub(crate) fn written(self, rows: usize) -> usize {
        (0..self.count())
            .map(|i| rows * self.ns[i] * if self.y_bf16(i) { 2 } else { 4 })
            .sum()
    }

    pub(crate) fn tile_ends(self, bn: usize) -> [usize; MAX_OUTS] {
        let (mut ends, mut acc) = ([0usize; MAX_OUTS], 0usize);
        for (end, &n) in ends.iter_mut().zip(&self.ns).take(self.count()) {
            acc += n.div_ceil(bn);
            *end = acc;
        }
        ends
    }

    pub(crate) fn total_tiles(self, bn: usize) -> usize {
        self.tile_ends(bn)[self.count() - 1]
    }
}

pub(crate) fn checked_group_n(
    group: &[Site],
    k: usize,
    max_n: usize,
    max_k: usize,
) -> Option<usize> {
    let total_n = group.iter().try_fold(0usize, |a, s| a.checked_add(s.n))?;
    let ok = total_n > 0
        && total_n <= max_n
        && k <= max_k
        && group
            .iter()
            .all(|s| s.n.checked_mul(k).and_then(|v| v.checked_mul(2)).is_some());
    ok.then_some(total_n)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct MultiPf {
    pub(crate) rows: usize,
    pub(crate) g: MultiGroup,
    pub(crate) tile: u8,
    pub(crate) x_bf16: bool,
    pub(crate) k: usize,
    pub(crate) group_m: usize,
    pub(crate) use_nt: bool,
    pub(crate) waves: Option<usize>,
}

impl MultiPf {
    pub(crate) fn from_sites(
        group: &[Site],
        tile: u8,
        group_m: usize,
        nt_mib: usize,
        waves: Option<usize>,
    ) -> (Self, Vec<Read>) {
        let rows = group[0].rows;
        let out_bytes: usize = group
            .iter()
            .map(|s| {
                rows.saturating_mul(s.n)
                    .saturating_mul(if s.y_bf16 { 2 } else { 4 })
            })
            .sum();
        let (g, reads) = MultiGroup::from_sites(group);
        let cfg = Self {
            rows,
            g,
            tile,
            x_bf16: group[0].x_bf16,
            k: group[0].k,
            group_m,
            use_nt: nt_mib > 0 && out_bytes >= nt_mib << 20,
            waves,
        };
        (cfg, reads)
    }

    pub(crate) fn shape(self, bm: usize, bn: usize, threads: usize) -> Shape {
        Shape::grid((self.g.total_tiles(bn), self.rows.div_ceil(bm)), threads)
    }

    pub(crate) fn load_key(self) -> u64 {
        let g = self.g;
        load_key((
            (self.rows, g.count, g.ns, self.k, self.x_bf16, g.y_mask),
            (g.modes, self.tile, self.group_m, self.use_nt, self.waves),
        ))
    }

    pub(crate) fn launch(self, step: &Step, bm: usize, bn: usize, threads: usize) -> Vec<Launch> {
        let count = self.g.count();
        let ends = self.g.tile_ends(bn);
        let mut args = vec![
            step.read(0),
            Arg::count(count),
            Arg::count(self.rows),
            Arg::count(self.k),
            Arg::count(self.group_m),
            Arg::count(usize::from(self.use_nt)),
            Arg::count(self.g.y_mask as usize),
        ];
        args.extend((0..MAX_OUTS).map(|i| step.read(1 + i.min(count - 1))));
        args.extend((0..MAX_OUTS).map(|i| step.out_at(i.min(count - 1))));
        args.extend(ends.into_iter().map(Arg::count));
        args.extend(self.g.ns.into_iter().map(Arg::count));
        args.extend(self.g.modes.iter().map(Arg::value));
        args.extend(self.g.a.iter().map(Arg::value));
        args.extend(self.g.b.iter().map(Arg::value));
        let shape = Shape::grid((ends[count - 1], self.rows.div_ceil(bm)), threads);
        vec![Launch { args, shape }]
    }

    pub(crate) fn load(
        self,
        tile: (usize, usize, usize, usize),
        w_bytes: f64,
        smem: usize,
    ) -> Option<Load> {
        let (bm, bn, threads, bk) = tile;
        let x_elem = if self.x_bf16 { 2 } else { 4 };
        Some(Load {
            threads: self.g.total_tiles(bn) * self.rows.div_ceil(bm) * threads,
            group: threads,
            trips: self.k.div_ceil(bk).max(1) as f64,
            reads: vec![w_bytes, (x_elem * self.rows * self.k) as f64],
            written: self.g.written(self.rows) as f64,
            flight: 1024.0,
            group_bytes: smem as f64,
            trip: Ops {
                fresh: 1.0,
                ..Ops::default()
            },
        })
    }
}

pub(crate) fn multi_draft<K: Kernel + 'static>(
    kernel: K,
    reads: Vec<Read>,
    group: &[Site],
) -> Draft {
    let rows = group[0].rows;
    let mut draft = Draft::new(kernel, reads, rows * group[0].n);
    for s in &group[1..] {
        draft = draft.also(s.out, rows * s.n);
    }
    draft
}

pub(crate) fn bf16_accepts(x_bf16: bool, count: usize, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        plain_bf16(form) == Some(x_bf16)
    } else {
        input <= count && form.name() == BF16_FORM.name()
    }
}

pub(crate) struct Site {
    pub(crate) out: T,
    pub(crate) mat: T,
    pub(crate) x: T,
    pub(crate) w: T,
    pub(crate) rows: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
    pub(crate) mode: u32,
    pub(crate) epi_round: u32,
    pub(crate) a: f32,
    pub(crate) b: f32,
}

fn sole_reader(tree: &Tree, t: T) -> Option<T> {
    if tree.root(t) || tree.outputs.iter().any(|(o, _)| *o == t) {
        return None;
    }
    tree.users(t).first().copied()
}

pub(crate) fn match_site(
    tree: &Tree,
    at: T,
    want_x: Option<T>,
    w_form: &str,
    k_align: usize,
    max_rows: usize,
    f32_io: bool,
) -> Option<Site> {
    let y_bf16 = plain_bf16(tree.node(at).form)?;
    if f32_io && y_bf16 {
        return None;
    }
    let (mat, mode, a, b) = gemv_epilogue(tree, at)?;
    let mnode = tree.node(mat);
    if mnode.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (mnode.args[0], mnode.args[1]);
    if want_x.is_some_and(|wx| wx != x) {
        return None;
    }
    if !tree.leaf(w) || tree.node(w).form.name() != w_form {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(x).form)?;
    if f32_io && x_bf16 {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let rows = tree.elements(x).checked_div(k)?;
    if n == 0
        || k == 0
        || !k.is_multiple_of(k_align)
        || rows == 0
        || rows > max_rows
        || rows.checked_mul(k) != Some(tree.elements(x))
        || rows.checked_mul(n) != Some(tree.elements(at))
    {
        return None;
    }
    let mut epi_round = 0u32;
    let mut cur = at;
    while cur != mat {
        let prev = tree.node(cur).args[0];
        if sole_reader(tree, prev) != Some(cur) {
            return None;
        }
        if plain_bf16(tree.node(prev).form)? {
            epi_round |= match tree.node(prev).term {
                _ if prev == mat => 4,
                Term::Stage(Stage::Scale(_)) => 8,
                _ => 16,
            };
        }
        cur = prev;
    }
    Some(Site {
        out: at,
        mat,
        x,
        w,
        rows,
        n,
        k,
        x_bf16,
        y_bf16,
        mode,
        epi_round,
        a,
        b,
    })
}

pub(crate) fn find_group_for(
    tree: &Tree,
    at: T,
    w_form: &str,
    k_align: usize,
    max_rows: usize,
    f32_io: bool,
) -> Option<Vec<Site>> {
    let first = match_site(tree, at, None, w_form, k_align, max_rows, f32_io)?;
    let want_c = tree.compute_at(first.mat);
    let mut group = Vec::with_capacity(MAX_OUTS);
    let (x_id, rows, k, x_bf16) = (first.x, first.rows, first.k, first.x_bf16);
    group.push(first);
    let floor = (x_id.0 + 1).max(at.0.saturating_sub(256));
    for i in (floor..at.0).rev() {
        let t = T(i);
        let Some(s) = match_site(tree, t, Some(x_id), w_form, k_align, max_rows, f32_io) else {
            continue;
        };
        if s.rows != rows
            || s.k != k
            || s.x_bf16 != x_bf16
            || group.iter().any(|g| g.mat == s.mat)
            || tree.compute_at(s.mat) != want_c
            || tree.outputs.iter().any(|(o, _)| *o == t)
            || ((t.0 + 1)..at.0)
                .map(T)
                .any(|u| tree.node(u).args.contains(&t))
        {
            continue;
        }
        group.push(s);
        if group.len() == MAX_OUTS {
            break;
        }
    }
    let min_outs = if rows == 1 { 2 } else { 1 };
    (group.len() >= min_outs).then_some(group)
}

pub(crate) struct SwigluSite {
    pub(crate) g_mat: T,
    pub(crate) x: T,
    pub(crate) wg: T,
    pub(crate) wu: T,
    pub(crate) rows: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) x_bf16: bool,
    pub(crate) y_mask: u32,
    pub(crate) smlp_ok: bool,
}

pub(crate) fn match_swiglu_site(
    tree: &Tree,
    at: T,
    max_n: usize,
    max_k: usize,
) -> Option<SwigluSite> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let y_bf16 = plain_bf16(node.form)?;
    let [a, b] = node.args[..] else {
        return None;
    };
    for (cand, other) in [(a, b), (b, a)] {
        if cand == other
            || tree.root(cand)
            || tree.root(other)
            || tree.outputs.iter().any(|(o, _)| *o == cand || *o == other)
        {
            continue;
        }
        let cn = tree.node(cand);
        if cn.term != Term::Stage(Stage::Act(Act::Silu)) {
            continue;
        }
        let g_mat = cn.args[0];
        if tree.root(g_mat)
            || tree.outputs.iter().any(|(o, _)| *o == g_mat)
            || tree.node(g_mat).term != Term::Op(Op::Matmul)
            || tree.node(other).term != Term::Op(Op::Matmul)
            || tree.compute_at(g_mat) != tree.compute_at(other)
        {
            continue;
        }
        let ([gx, wg], [ux, wu]) = (&tree.node(g_mat).args[..], &tree.node(other).args[..]) else {
            continue;
        };
        let (gx, wg, ux, wu) = (*gx, *wg, *ux, *wu);
        if gx != ux
            || !tree.leaf(wg)
            || !tree.leaf(wu)
            || tree.node(wg).form.name() != BF16_FORM.name()
            || tree.node(wu).form.name() != BF16_FORM.name()
        {
            continue;
        }
        let (Some(x_bf16), Some(g_bf16), Some(s_bf16), Some(u_bf16)) = (
            plain_bf16(tree.node(gx).form),
            plain_bf16(tree.node(g_mat).form),
            plain_bf16(cn.form),
            plain_bf16(tree.node(other).form),
        ) else {
            continue;
        };
        let (&[gn, gk], &[un, uk]) = (&tree.node(wg).shape[..], &tree.node(wu).shape[..]) else {
            continue;
        };
        let Some(rows) = tree.elements(gx).checked_div(gk) else {
            continue;
        };
        if gn != un
            || gk != uk
            || gn == 0
            || gk == 0
            || gn > max_n
            || gk > max_k
            || gn.checked_mul(gk).and_then(|v| v.checked_mul(2)).is_none()
            || !gk.is_multiple_of(8)
            || rows == 0
            || rows.checked_mul(gk) != Some(tree.elements(gx))
            || rows.checked_mul(gn) != Some(tree.elements(at))
        {
            continue;
        }
        let smlp_ok = !x_bf16 && !y_bf16 && !g_bf16 && !s_bf16 && !u_bf16 && gk.is_multiple_of(32);
        let y_mask = u32::from(y_bf16)
            | (u32::from(g_bf16) << 1)
            | (u32::from(u_bf16) << 2)
            | (u32::from(s_bf16) << 3);
        return Some(SwigluSite {
            g_mat,
            x: gx,
            wg,
            wu,
            rows,
            n: gn,
            k: gk,
            x_bf16,
            y_mask,
            smlp_ok,
        });
    }
    None
}
