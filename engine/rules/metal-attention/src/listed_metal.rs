//! Native Metal grouped-query attention over listed keys.

use crate::indexer_metal::{k_fmt_idx, kept_params, plain_fmt};
use crate::mla_metal::{MetalMlaCastQ, MetalMlaReduce};
use tessera_attention::listed;
use tessera_graph::{Op, Order};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::kept::Layout;
use tessera_lower::sites::qsa_unique_ids;
use tessera_lower::{
    Arg, Draft, Extent, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term, Tree,
};

tessera_lower::knob_table! {
    kernel "listed_metal";
    splits, knob 1..=65_535, unset;
    split_goal, knob 1..=4_294_967_295, dynamic;
    share = 1, knob 0..=1;
    share_min_rows = 16, knob 2..=u32::MAX as u64;
}

const THREADS: usize = 256;
const TX8_THREADS: usize = 128;
const GRID_DOWN: usize = 65_535;
const TILE: usize = 8;
const TX_TILE: usize = 32;
const GROUP: usize = 8;
const TX_GROUP: usize = 16;
const PREP_SMEM: usize = 16_496;
const SOURCE: &str = concat!(
    include_str!("kv.metal"),
    include_str!("mla_metal.metal"),
    include_str!("listed_metal.metal")
);
const SOURCE_M4: &str = concat!(
    "// tessera:safe_math\n// tessera:metal4\n",
    include_str!("kv.metal"),
    include_str!("mla_metal.metal"),
    include_str!("listed_metal.metal")
);
/// Low default guess so Metal prefers native listed attention.
const GUESS: f64 = 1.0e-12;

macro_rules! lm_entries {
    ($p:literal, $($f:literal),+) => {
        [
            (64, [$(concat!($p, "64_", $f)),+]),
            (128, [$(concat!($p, "128_", $f)),+]),
            (192, [$(concat!($p, "192_", $f)),+]),
            (256, [$(concat!($p, "256_", $f)),+]),
        ]
    };
}

const KV_FORMS: [&str; 4] = ["f32", "bf16", "f16", "fp8"];
const ENTRIES: [(usize, [&str; 4]); 4] = lm_entries!("lm_", "f32", "bf16", "f16", "fp8");
const TX_ENTRIES: [(usize, [&str; 3]); 4] = lm_entries!("lm_tx_", "bf16", "f16", "fp8");
const TX8_ENTRIES: [(usize, [&str; 3]); 4] = lm_entries!("lm_tx8_", "bf16", "f16", "fp8");
const S2_ENTRIES: [(usize, [&str; 3]); 4] = lm_entries!("lm_s2_", "bf16", "f16", "fp8");

fn entry<const N: usize>(
    table: &[(usize, [&'static str; N]); 4],
    width: usize,
    kv_form: &dyn Stored,
    off: usize,
) -> Option<&'static str> {
    let fi = KV_FORMS[off..].iter().position(|f| *f == kv_form.name())?;
    Some(table.iter().find(|(w, _)| *w == width)?.1[fi])
}

/// Bytes of `LmSmem<width>` in listed_metal.metal.
fn smem(width: usize) -> usize {
    let floats = 2 * TILE * (width + 4) + GROUP * GROUP * TILE + GROUP * TILE + 3 * GROUP;
    (4 * (floats + TILE + 1)).next_multiple_of(16)
}

/// Bytes of `LmTxSmem<width, gh, stage_q>` in listed_metal.metal.
fn tx_smem(width: usize, gh: usize, stage_q: bool) -> usize {
    let q_bytes = 2 * if stage_q { gh * (width + 8) } else { 8 };
    (2 * TX_TILE * (width + 8) + q_bytes + 6 * gh * TX_TILE + 12 * gh + 4 * (TX_TILE + 2))
        .next_multiple_of(16)
}

#[derive(Clone, Copy, Debug)]
struct Spec {
    rows: usize,
    /// Live rows, read at launch.
    rows_ext: Extent,
    keys: Extent,
    context: usize,
    heads: usize,
    kv_heads: usize,
    width: usize,
    picks: usize,
    scale: f32,
    window: (usize, usize),
    splits: usize,
    group_heads: usize,
    tile: usize,
    threads: usize,
    smem: usize,
    kept: &'static dyn Layout,
    /// K and V append through the index pool's page table.
    index_pool: bool,
    q_form: &'static dyn Stored,
    kv_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
    entry: &'static str,
    tensor: bool,
    /// Two-row shared-KV prep layout `(entries_off, group_cap)`.
    share: Option<(usize, usize)>,
}

impl Spec {
    fn groups(&self) -> usize {
        if self.share.is_some() {
            self.rows.div_ceil(2) * self.kv_heads
        } else {
            self.rows * self.kv_heads * (self.heads / self.kv_heads).div_ceil(self.group_heads)
        }
    }

    /// Picks walked per group (4/3 approximates adjacent-row QSA block-union overlap).
    fn seen(&self) -> usize {
        let base = self.picks.max(1);
        if self.share.is_some() {
            base.saturating_mul(4)
                .div_ceil(3)
                .min(self.keys.most().max(1))
                .max(base)
        } else {
            base
        }
    }

    fn step_len(&self, out_len: usize) -> usize {
        if self.splits == 1 {
            out_len
        } else {
            self.rows * self.heads * self.splits * (self.width + 2)
        }
    }

    fn set_splits(&mut self, tree: &Tree) {
        self.splits = split_keys(tree, self.rows, self.groups(), self.seen(), self.tile);
    }

    /// Partials are f32. One split writes the output form.
    fn written(&self) -> &'static dyn Stored {
        if self.splits > 1 {
            F32_FORM
        } else {
            self.out_form
        }
    }
}

fn attend_needs(tensor: bool, threads: usize, group_bytes: usize) -> Needs {
    Needs {
        tile: !tensor,
        msl_bfloat: true,
        tensor_ops: tensor,
        ..Needs::metal(threads, group_bytes)
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "listed_metal",
    source = Source::metal(if self.0.tensor { SOURCE_M4 } else { SOURCE }, self.0.entry),
    launches = listed_launches,
    load = listed_load,
    order = Order::PerConfig,
    needs = attend_needs(self.0.tensor, self.0.threads, self.0.smem),
    accepts = [self.0.q_form, self.0.kv_form, self.0.kv_form]
        .get(input)
        .map_or(!form.narrow(), |w| form.name() == w.name()),
    emits = form.name() == self.0.written().name(),
    guess = GUESS,
    work = self.0.picks.max(1) * self.0.rows * self.0.heads * self.0.width,
    sizes = [self.0.rows, self.0.heads, self.0.kv_heads, self.0.width, self.0.keys.most(), self.0.picks, self.0.splits, if self.0.share.is_some() { 2 } else { self.0.group_heads }],
)]
struct MetalListed(Spec);

fn listed_load(k: &MetalListed, _: usize) -> Option<Load> {
    let (s, lists) = (&k.0, k.0.rows * k.0.heads);
    let (groups, seen) = (s.groups(), s.seen());
    let m_heads = if s.share.is_some() {
        TX_GROUP
    } else {
        s.group_heads
    };
    let parts = if s.splits > 1 {
        s.splits * (s.width + 2)
    } else {
        s.width
    };
    let tile_flops = (4 * m_heads * s.tile * s.width) as f64 / s.threads as f64;
    let mut trip = Ops::default();
    if s.tensor {
        trip.tensor_flops = tile_flops;
    } else {
        trip.tile_flops = tile_flops;
        trip.shared =
            (2 * s.tile * s.width + (s.threads / 32) * m_heads * s.tile) as f64 / s.threads as f64;
    }
    Some(Load {
        reads: vec![
            2.0 * s.kv_form.bytes(groups * seen * s.width) as f64,
            s.q_form.bytes(lists * s.width) as f64,
        ],
        written: s.written().bytes(lists * parts) as f64,
        threads: groups * s.splits * s.threads,
        trips: seen.div_ceil(s.tile * s.splits) as f64,
        trip,
        group: s.threads,
        group_bytes: if s.tensor { 0.0 } else { s.smem as f64 },
        flight: 512.0,
    })
}

fn listed_launches(k: &MetalListed, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let (kept_mode, kept_param, page_shift, page_mask) =
        kept_params(s.kept, s.context).expect("verified layout");
    let page_table = step
        .kept_for(s.kept, s.index_pool)
        .unwrap_or_else(|| step.read(3));
    let q_fmt = plain_fmt(s.q_form).expect("verified q_form");
    let out_fmt = if s.splits == 1 {
        plain_fmt(s.out_form).expect("verified out_form")
    } else {
        0
    };
    let flags = kept_mode | (1 << 2) | (q_fmt << 4) | (out_fmt << 6);
    let n_reads = if s.share.is_some() { 5 } else { 6 };
    let mut args: Vec<Arg> = (0..n_reads).map(|i| step.read(i)).collect();
    args.extend([
        page_table,
        step.out(),
        Arg::value(&s.scale),
        Arg::size(s.rows_ext),
    ]);
    if let Some((e_off, g_cap)) = s.share {
        args.extend([s.heads, s.kv_heads, s.picks, s.splits, e_off, g_cap].map(Arg::count));
    } else {
        let [before, after] = [s.window.0, s.window.1].map(|w| w.min(u32::MAX as usize));
        args.push(Arg::size(s.keys));
        args.extend([s.heads, s.kv_heads, s.picks, before, after, s.splits].map(Arg::count));
    }
    args.extend([kept_param, page_shift, page_mask, flags].map(Arg::count));
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: s.groups(),
            down: s.splits,
            threads: s.threads,
        },
    }]
}

/// Builds 4-token block unions across row pairs.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "listed_metal_prep",
    source = Source::metal(SOURCE_M4, "lm_prep_r2"),
    launches = prep_launches,
    load = prep_load,
    order = Order::PerConfig,
    needs = attend_needs(true, THREADS, PREP_SMEM),
    accepts = !form.narrow(),
    emits = form.name() == "f32",
    guess = GUESS,
    work = self.rows * self.picks,
    sizes = [self.rows, self.picks, self.group_cap],
)]
struct MetalListedPrep {
    rows: usize,
    rows_ext: Extent,
    keys: Extent,
    picks: usize,
    window: (usize, usize),
    entries_off: usize,
    group_cap: usize,
}

fn prep_load(k: &MetalListedPrep, _: usize) -> Option<Load> {
    let groups = k.rows.div_ceil(2);
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: k.picks.div_ceil(THREADS).max(1) as f64,
        reads: vec![(4 * k.rows * k.picks) as f64],
        written: (8 * groups * (k.picks / 2).max(1)) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn prep_launches(k: &MetalListedPrep, step: &Step) -> Vec<Launch> {
    let [before, after] = [k.window.0, k.window.1].map(|w| w.min(u32::MAX as usize));
    let mut args: Vec<Arg> = (0..3).map(|i| step.read(i)).collect();
    args.extend([step.out(), Arg::size(k.rows_ext), Arg::size(k.keys)]);
    args.extend([k.picks, before, after, k.entries_off, k.group_cap].map(Arg::count));
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: k.rows.div_ceil(2),
            down: 1,
            threads: THREADS,
        },
    }]
}

fn split_keys(tree: &Tree, rows: usize, groups: usize, seen: usize, tile: usize) -> usize {
    let tune = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, rows));
    // Splits take the grid's short axis.
    let tiles = seen.div_ceil(tile);
    if let Some(s) = tune.splits() {
        return s.clamp(1, tiles.min(GRID_DOWN));
    }
    // Keep splits coarse enough that combine stays cheap.
    let min_tiles = if tile >= TX_TILE { 2 } else { 8 };
    let goal = tune.split_goal(|| if tile >= TX_TILE { 256 } else { 512 });
    let splits = goal
        .div_ceil(groups.max(1))
        .clamp(1, (tiles / min_tiles).clamp(1, GRID_DOWN));
    // Even shares give every split some tiles.
    tiles.div_ceil(tiles.div_ceil(splits))
}

fn push_reduce(drafts: &mut Vec<Draft>, spec: Spec, from: usize, out_len: usize, choice: usize) {
    let reduce = MetalMlaReduce {
        lists: spec.rows * spec.heads,
        splits: spec.splits,
        out_width: spec.width,
        out_form: spec.out_form,
    };
    drafts.push(Draft::new(reduce, [Read::Draft(from)], out_len).choice(choice));
}

fn emit_choice(
    drafts: &mut Vec<Draft>,
    spec: Spec,
    mut r: [Read; 6],
    q: T,
    out_len: usize,
    choice: usize,
    cast_q: bool,
) {
    let body_draft = if cast_q {
        let n = spec.rows * spec.heads * spec.width;
        drafts.push(Draft::new(MetalMlaCastQ { n }, [q], n / 2).choice(choice));
        r[0] = Read::Draft(0);
        1
    } else {
        0
    };
    drafts.push(Draft::new(MetalListed(spec), r, spec.step_len(out_len)).choice(choice));
    if spec.splits > 1 {
        push_reduce(drafts, spec, body_draft, out_len, choice);
    }
}

fn max_qsa_blks(tree: &Tree, ids: T, picks: usize, keys_most: usize) -> usize {
    let cap = picks.min(keys_most.div_ceil(4));
    match tree.node(ids).term {
        Term::Op(Op::Qsa(q)) if q.compress >= 4 && (q.compress as usize).is_multiple_of(4) => {
            let c = q.compress as usize;
            ((q.budget as usize) / c)
                .saturating_add(1)
                .saturating_mul(c / 4)
                .min(cap)
        }
        _ => cap,
    }
}

fn emit_share(
    tree: &Tree,
    drafts: &mut Vec<Draft>,
    spec: Spec,
    [q, k, v, ids, slots, positions]: [T; 6],
    out_len: usize,
    choice: usize,
) {
    let Some(s_entry) = entry(&S2_ENTRIES, spec.width, spec.kv_form, 1) else {
        return;
    };
    let max_blks = max_qsa_blks(tree, ids, spec.picks, spec.keys.most());
    let max_groups = spec.rows.div_ceil(2);
    let entries_off = max_groups.next_multiple_of(4);
    let Some((group_cap, prep_words)) = 2usize.checked_mul(max_blks).and_then(|cap| {
        let words = max_groups.checked_mul(cap)?.checked_mul(2)?;
        Some((cap, entries_off.checked_add(words)?))
    }) else {
        return;
    };
    let max_u32 = u32::MAX as usize;
    let oob = [entries_off, group_cap, max_groups * spec.kv_heads]
        .into_iter()
        .any(|v| v > max_u32);
    if max_blks == 0 || spec.keys.most().div_ceil(4) > (1usize << 31) || oob {
        return;
    }
    let prep = MetalListedPrep {
        rows: spec.rows,
        rows_ext: spec.rows_ext,
        keys: spec.keys,
        picks: spec.picks,
        window: spec.window,
        entries_off,
        group_cap,
    };
    let mut sh = Spec {
        group_heads: GROUP,
        tile: TX_TILE,
        threads: THREADS,
        smem: tx_smem(spec.width, TX_GROUP, true),
        entry: s_entry,
        tensor: true,
        share: Some((entries_off, group_cap)),
        ..spec
    };
    sh.set_splits(tree);
    drafts.push(Draft::new(prep, [ids, slots, positions], prep_words).choice(choice));
    use Read::{Draft as D, Node as N};
    let s_reads = [N(q), N(k), N(v), D(0), N(slots)];
    drafts.push(Draft::new(MetalListed(sh), s_reads, sh.step_len(out_len)).choice(choice));
    if sh.splits > 1 {
        push_reduce(drafts, sh, 1, out_len, choice);
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (s, [q, k, v, ids, slots, positions, ..]) = listed::site(tree, at)?;
    let Term::Op(Op::Attend(a)) = &tree.node(at).term else {
        return None;
    };
    let ok_heads = s.heads > 0 && s.kv_heads > 0 && s.heads.is_multiple_of(s.kv_heads);
    if !s.ragged
        || !s.from_list
        || s.sink_mode != 0
        || s.rel_win != 0
        || a.slot_bias
        || a.packed()
        || !ok_heads
        || s.width == 0
        || s.v_form.name() != s.k_form.name()
        || s.picks > u32::MAX as usize - (TX_TILE - 1)
    {
        return None;
    }
    let fixed = |t: T, n: usize| {
        let e = &tree.node(t).extents;
        e[e.len().saturating_sub(n)..].iter().all(|x| !x.runtime())
    };
    if !(fixed(q, 2) && fixed(k, 2) && fixed(v, 2) && fixed(ids, 1)) {
        return None;
    }
    let sparse = |t: T| match tree.node(t).term {
        Term::Op(Op::Append(i)) => Some(tree.is_sparse_kept(i)),
        _ => None,
    };
    let (Some(k_sparse), Some(v_sparse)) = (sparse(k), sparse(v)) else {
        return None;
    };
    if k_sparse != v_sparse {
        return None;
    }
    plain_fmt(s.q_form)?;
    plain_fmt(s.out_form)?;
    k_fmt_idx(s.k_form)?;
    kept_params(s.kept, s.context)?;
    let mut spec = Spec {
        rows: s.len / (s.heads * s.width),
        rows_ext: tree.node(q).extents[0],
        keys: s.keys,
        context: s.context,
        heads: s.heads,
        kv_heads: s.kv_heads,
        width: s.width,
        picks: s.picks,
        scale: s.scale,
        window: s.window,
        splits: 1,
        group_heads: GROUP,
        tile: TILE,
        threads: THREADS,
        smem: smem(s.width),
        kept: s.kept,
        index_pool: !k_sparse,
        q_form: s.q_form,
        kv_form: s.k_form,
        out_form: s.out_form,
        entry: entry(&ENTRIES, s.width, s.k_form, 0)?,
        tensor: false,
        share: None,
    };
    spec.set_splits(tree);
    let raw = [q, k, v, ids, slots, positions];
    let reads = raw.map(Read::Node);
    let mut drafts = Vec::new();
    emit_choice(&mut drafts, spec, reads, q, s.len, 0, false);

    let gqa = s.heads / s.kv_heads;
    if gqa <= GROUP {
        if let Some(te) = entry(&TX8_ENTRIES, s.width, s.k_form, 1) {
            let mut tx = Spec {
                group_heads: GROUP,
                tile: TX_TILE,
                threads: TX8_THREADS,
                smem: tx_smem(s.width, GROUP, true),
                entry: te,
                tensor: true,
                ..spec
            };
            tx.set_splits(tree);
            emit_choice(&mut drafts, tx, reads, q, s.len, 1, false);
        }
        let tune = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, spec.rows));
        if tune.share() > 0
            && spec.rows >= tune.share_min_rows()
            && qsa_unique_ids(tree, ids, slots, positions)
        {
            emit_share(tree, &mut drafts, spec, raw, s.len, 2);
        }
    } else if let Some(te) = entry(&TX_ENTRIES, s.width, s.k_form, 1)
        && matches!(s.q_form.name(), "f32" | "bf16")
    {
        let cast_q = s.q_form.name() == "f32" && (spec.rows >= 8 || spec.seen() >= 1024);
        let mut tx = Spec {
            group_heads: TX_GROUP,
            tile: TX_TILE,
            threads: THREADS,
            smem: tx_smem(s.width, TX_GROUP, false),
            q_form: if cast_q { BF16_FORM } else { s.q_form },
            entry: te,
            tensor: true,
            ..spec
        };
        tx.set_splits(tree);
        emit_choice(&mut drafts, tx, reads, q, s.len, 1, cast_q);
    }
    Some(drafts)
}

tessera_lower::rule!(
    "listed_metal",
    propose,
    lacks = tessera_lower::Backend::Metal.others()
);
