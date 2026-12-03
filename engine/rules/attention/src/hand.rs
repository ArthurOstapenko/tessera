//! Ragged recurrence kernels that a backend writes by hand.

use tessera_device::f32_only;
use tessera_graph::{Act, Op, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Backend, Draft, Extent, Keeping, Kernel, KernelRef, Launch, Load, Needs, Read, Shape,
    Source, Step, T, Term, Tree, load_key, sites,
};

/// Conv threads per group for prefill, then for decode.
const CONV_THREADS: [usize; 2] = [256, 64];
/// Rows one prefill conv group scans.
const CONV_ROWS: usize = 16;

/// One backend's delta rule kernels and their group shapes.
#[derive(Debug)]
pub struct DeltaKernels {
    pub name: &'static str,
    pub source: fn(&'static str) -> Source,
    pub lacks: &'static [Backend],
    pub guess: f64,
    /// Decode, then chunk entries for 128 and 64 keys.
    pub entries: [&'static str; 3],
    /// Threads and value columns per group: decode, then chunks.
    pub groups: [[usize; 2]; 2],
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kernels.name,
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = self.kernels.guess,
    accepts = delta_accepts,
    emits = f32_only,
    needs = delta_needs(self),
    order = Order::PerConfig,
    source = (self.kernels.source)(self.entry),
    launches = delta_launches,
    commit = delta_commit,
    no_spare,
)]
struct HandDelta {
    site: sites::Delta,
    keeping: Keeping,
    entry: &'static str,
    dec_f4: bool,
    kernels: &'static DeltaKernels,
}

fn delta_accepts(_: &HandDelta, input: usize, form: &dyn Stored) -> bool {
    match input {
        5 | 6 => !form.narrow(),
        _ => form.name() == "f32",
    }
}

fn delta_group(k: &HandDelta) -> [usize; 2] {
    k.kernels.groups[usize::from(!k.dec_f4)]
}

fn delta_needs(k: &HandDelta) -> Needs {
    let chunk = if k.dec_f4 { 16 } else { 8 };
    Needs {
        lanes: 32,
        group_bytes: (chunk * k.site.key_width * 2 + 65) * 4,
        group_threads: delta_group(k)[0],
        compiler: true,
        lacks: k.kernels.lacks,
        ..Needs::default()
    }
}

fn delta_launches(k: &HandDelta, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    let [threads, cols] = delta_group(k);
    let mut args: Vec<Arg> = (0..8).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        k.keeping.keep(step),
        Arg::value(&d.scale),
        Arg::count(d.seqs),
        Arg::count(d.heads),
        Arg::count(d.kv_heads),
        Arg::count(d.width),
        Arg::size(k.keeping.rows(d.rows)),
        Arg::count(usize::from(k.keeping != Keeping::Peeks)),
    ]);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: d.seqs * d.heads * d.width.div_ceil(cols),
            down: 1,
            threads,
        },
    }]
}

fn delta_commit(k: &HandDelta) -> Option<KernelRef> {
    k.keeping.twin(|keeping| HandDelta { keeping, ..*k })
}

/// The delta rule at `at` on f32 rows, with `kernels`.
pub fn propose_delta(kernels: &'static DeltaKernels, tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Delta = tree.site(at)?;
    if site.vector_decay {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;
    let dec_f4 = site.rows.most() <= 16 && site.key_width == 128 && site.width.is_multiple_of(16);
    let entry = match (site.key_width, dec_f4) {
        (128, true) => kernels.entries[0],
        (128, false) => kernels.entries[1],
        (64, _) => kernels.entries[2],
        _ => return None,
    };
    if !site.width.is_multiple_of(8) || site.width == 0 || site.kv_heads == 0 {
        return None;
    }
    if tree.node(at).form.name() != "f32" {
        return None;
    }
    for r in site.reads {
        if tree.node(r).form.name() != "f32" {
            return None;
        }
    }
    let len = site.out();
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let kernel = HandDelta {
        site,
        keeping: tree.keeping(),
        entry,
        dec_f4,
        kernels,
    };
    Some(vec![Draft::new(kernel, reads, len)])
}

/// One backend's causal conv kernels over ragged rows.
#[derive(Debug)]
pub struct ConvKernels {
    pub name: &'static str,
    pub source: fn(&'static str) -> Source,
    pub lacks: &'static [Backend],
    pub guess: f64,
    pub group_bytes: usize,
    /// The entry for taps and dilation, if one fits.
    pub entry: fn(usize, usize) -> Option<&'static str>,
    /// Whether a following SiLU fuses as post mode 3.
    pub silu: bool,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kernels.name,
    source = (self.kernels.source)(self.entry),
    order = Order::PerConfig,
    sizes = [self.seqs, self.rows.most(), self.width, self.taps, self.dilation],
    work = self.rows.most() * self.width * self.taps * 2,
    guess = self.kernels.guess,
    emits = f32_only,
    accepts = conv_accepts,
    needs = conv_needs(self),
    launches = conv_launches,
    load = conv_load,
    load_key = load_key((
        self.seqs,
        self.rows,
        self.width,
        self.taps,
        self.dilation,
        self.w_bf16,
        match self.keeping {
            Keeping::Stores => 0u8,
            Keeping::Peeks => 1,
            Keeping::Commits => 2,
        },
        self.post_mode,
        self.kernels.name,
    )),
    commit = conv_commit,
    no_spare,
)]
pub(crate) struct HandConv {
    pub(crate) seqs: usize,
    pub(crate) rows: Extent,
    pub(crate) width: usize,
    pub(crate) taps: usize,
    pub(crate) dilation: usize,
    pub(crate) w_bf16: bool,
    pub(crate) keeping: Keeping,
    pub(crate) entry: &'static str,
    pub(crate) post_mode: u32,
    pub(crate) post_scale: f32,
    pub(crate) kernels: &'static ConvKernels,
}

fn conv_accepts(k: &HandConv, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == if k.w_bf16 { "bf16" } else { "f32" },
        2 | 3 => !form.narrow(),
        _ => form.name() == "f32",
    }
}

fn conv_threads(k: &HandConv) -> usize {
    CONV_THREADS[usize::from(k.rows.most() <= 16)]
}

fn conv_needs(k: &HandConv) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: k.kernels.group_bytes,
        group_threads: conv_threads(k),
        compiler: true,
        lacks: k.kernels.lacks,
        ..Needs::default()
    }
}

fn conv_launches(k: &HandConv, step: &Step) -> Vec<Launch> {
    let threads = conv_threads(k);
    let make = |mode: usize, down: usize| Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(5),
            step.read(4),
            step.out(),
            k.keeping.keep(step),
            Arg::count(k.seqs),
            Arg::count(k.width),
            Arg::count(k.taps),
            Arg::count(k.dilation),
            Arg::size(k.keeping.rows(k.rows)),
            Arg::count(mode),
            Arg::count(usize::from(k.w_bf16)),
            Arg::count(k.post_mode as usize),
            Arg::value(&k.post_scale),
            Arg::count(usize::from(k.keeping != Keeping::Peeks)),
        ],
        shape: Shape::Grid {
            across: (k.width / 4).div_ceil(threads),
            down,
            threads,
        },
    };
    if k.rows.most() <= 16 {
        return vec![make(2, k.seqs)];
    }
    let scan = make(0, k.rows.most().div_ceil(CONV_ROWS));
    match k.keeping {
        Keeping::Commits => vec![make(1, k.seqs)],
        Keeping::Peeks => vec![scan],
        Keeping::Stores => vec![scan, make(1, k.seqs)],
    }
}

fn conv_load(k: &HandConv, _len: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let row_bytes = (4 * rows * k.width) as f64;
    let hist = (k.taps.saturating_sub(1) * k.dilation).max(1);
    let state_bytes = (4 * k.seqs * hist * k.width) as f64;
    let vec_w = (k.width / 4).max(1);
    let group = conv_threads(k);
    if rows > 16 && k.keeping == Keeping::Commits {
        let mut load = Load {
            threads: k.seqs * vec_w,
            group,
            trips: hist as f64,
            reads: vec![state_bytes, (8 * rows) as f64],
            written: state_bytes,
            flight: 16.0,
            ..Load::default()
        };
        load.trip.loads = 1.0;
        load.trip.stores = 1.0;
        load.trip.width = 16.0;
        return Some(load);
    }
    let w_bytes = (if k.w_bf16 { 2 } else { 4 } * k.width * k.taps) as f64;
    let mut reads = vec![row_bytes, w_bytes, state_bytes];
    if k.post_mode == 2 {
        reads.push(row_bytes);
    }
    let is_scan = rows > 16;
    let writes_state = k.keeping != Keeping::Peeks;
    if is_scan && writes_state {
        // Stores emits scan and commit launches.
        reads.push(state_bytes);
        reads.push((8 * rows) as f64);
    }
    let threads = if is_scan {
        rows.div_ceil(CONV_ROWS) * vec_w
    } else {
        k.seqs * vec_w
    };
    let trips = if is_scan {
        let scan_trips = CONV_ROWS.min(rows) as f64;
        if writes_state {
            scan_trips + hist as f64
        } else {
            scan_trips
        }
    } else {
        (rows / k.seqs.max(1)).max(1) as f64
    };
    let mut load = Load {
        threads,
        group,
        trips,
        reads,
        written: if writes_state {
            row_bytes + state_bytes
        } else {
            row_bytes
        },
        flight: 64.0,
        ..Load::default()
    };
    if is_scan && writes_state {
        let scan_tt = (threads * CONV_ROWS.min(rows)) as f64;
        let commit_tt = (k.seqs * vec_w * hist) as f64;
        let total_tt = threads as f64 * trips;
        load.trip.loads = (scan_tt * (1 + k.taps) as f64 + commit_tt) / total_tt;
        load.trip.stores = (scan_tt + commit_tt) / total_tt;
        load.trip.float = (scan_tt * (8 * k.taps) as f64) / total_tt;
    } else {
        load.trip.loads = (1 + k.taps) as f64;
        load.trip.stores = 1.0;
        load.trip.float = (8 * k.taps) as f64;
    }
    load.trip.width = 16.0;
    Some(load)
}

fn conv_commit(k: &HandConv) -> Option<KernelRef> {
    k.keeping.twin(|keeping| HandConv { keeping, ..*k })
}

/// Matches `Scale(scale, Add(x, Conv(x, ...)))` where the add is unshared.
fn match_sconv(tree: &Tree, at: T) -> Option<(T, f32)> {
    let node = tree.node(at);
    if node.form.name() != "f32" {
        return None;
    }
    let Term::Stage(Stage::Scale(scale)) = node.term else {
        return None;
    };
    let add_id = node.args[0];
    let &[a, b] = tree.inner(add_id, &Term::Stage(Stage::Add))? else {
        return None;
    };
    if tree.node(add_id).form.name() != "f32" {
        return None;
    }
    for (x, conv_id) in [(a, b), (b, a)] {
        let cn = tree.node(conv_id);
        if matches!(cn.term, Term::Op(Op::Conv(c)) if c.state.is_some())
            && cn.args.first().copied() == Some(x)
        {
            return Some((conv_id, scale));
        }
    }
    None
}

/// The conv, post mode, scale and residual ending at `at`.
fn conv_post(kernels: &ConvKernels, tree: &Tree, at: T) -> Option<(T, u32, f32, Option<T>)> {
    let node = tree.node(at);
    if kernels.silu
        && node.term == Term::Stage(Stage::Act(Act::Silu))
        && node.form.name() == "f32"
        && let [conv] = node.args[..]
        && matches!(tree.node(conv).term, Term::Op(Op::Conv(_)))
    {
        return Some((conv, 3, 1.0, None));
    }
    if node.term == Term::Stage(Stage::Add) && node.form.name() == "f32" && node.args.len() == 2 {
        let [a, b] = [node.args[0], node.args[1]];
        for (res, s) in [(a, b), (b, a)] {
            if !tree.root(s)
                && tree.node(res).form.name() == "f32"
                && tree.elements(res) == tree.elements(at)
                && let Some((cid, sc)) = match_sconv(tree, s)
                && res != cid
            {
                return Some((cid, 2, sc, Some(res)));
            }
        }
        return None;
    }
    if let Some((cid, sc)) = match_sconv(tree, at) {
        return Some((cid, 1, sc, None));
    }
    matches!(node.term, Term::Op(Op::Conv(_))).then_some((at, 0, 1.0, None))
}

/// The stateful f32 conv ending at `at`, with `kernels`.
pub fn propose_conv(kernels: &'static ConvKernels, tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (conv_id, post_mode, post_scale, res_id) = conv_post(kernels, tree, at)?;
    let node = tree.node(conv_id);
    let Term::Op(Op::Conv(c)) = node.term else {
        return None;
    };
    let idx = c.state?;
    let [x, w, slots, positions] = node.args[..] else {
        return None;
    };
    let w_bf16 = match tree.node(w).form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    if node.form.name() != "f32" || tree.node(x).form.name() != "f32" {
        return None;
    }
    let rows = tree.node(x).extents[0];
    let width = *node.shape.last()?;
    let &[_, taps] = &tree.node(w).shape[..] else {
        return None;
    };
    let dilation = c.dilation as usize;
    if width == 0 || !width.is_multiple_of(4) || taps < 2 {
        return None;
    }
    let entry = (kernels.entry)(taps, dilation)?;
    let seqs = *tree.fixed_kept(idx)?.first()?;
    let conv = HandConv {
        seqs,
        rows,
        width,
        taps,
        dilation,
        w_bf16,
        keeping: tree.keeping(),
        entry,
        post_mode,
        post_scale,
        kernels,
    };
    let reads = [
        Read::Node(x),
        Read::Node(w),
        Read::Node(slots),
        Read::Node(positions),
        Read::Node(res_id.unwrap_or(x)),
        Read::Kept(idx),
    ];
    Some(vec![Draft::new(conv, reads, rows.most() * width)])
}
