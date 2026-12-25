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
/// Rows that share K/V, and keys in one shared block.
const SHARE: usize = 4;
/// Bytes of `LmPrepSmem` in listed_metal.metal.
const PREP_SMEM: usize = 16_464;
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
    /// Most K/V blocks one group of rows shares.
    share: Option<usize>,
}

impl Spec {
    fn groups(&self) -> usize {
        if self.share.is_some() {
            self.rows.div_ceil(SHARE) * self.kv_heads
        } else {
            self.rows * self.kv_heads * (self.heads / self.kv_heads).div_ceil(self.group_heads)
        }
    }

    /// Keys walked per group. Four rows' QSA blocks overlap.
    fn seen(&self) -> usize {
        let picks = self.picks.max(1);
        let union = picks.saturating_mul(3).div_ceil(2);
        match self.share {
            Some(_) => union.min(self.keys.most()).max(picks),
            None => picks,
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

    fn out_fmt(&self) -> usize {
        match self.splits {
            1 => plain_fmt(self.out_form).expect("verified out_form"),
            _ => 0,
        }
    }

    /// The page table, or a stand-in for unpaged layouts.
    fn pages(&self, step: &Step) -> Arg {
        step.kept_for(self.kept, self.index_pool)
            .unwrap_or_else(|| step.read(0))
    }

    /// Scalars for picks and kept rows, around `own` counts.
    fn scalars(&self, own: &[usize]) -> Vec<Arg> {
        let (mode, param, shift, mask) =
            kept_params(self.kept, self.context).expect("verified layout");
        let [before, after] = [self.window.0, self.window.1].map(|w| w.min(u32::MAX as usize));
        let q_fmt = plain_fmt(self.q_form).expect("verified q_form");
        let flags = mode | (1 << 2) | (q_fmt << 4) | (self.out_fmt() << 6);
        let lead = [self.heads, self.kv_heads, self.picks, before, after];
        let counts = [&lead[..], own, &[param, shift, mask, flags]].concat();
        let sizes = [Arg::size(self.rows_ext), Arg::size(self.keys)];
        sizes
            .into_iter()
            .chain(counts.into_iter().map(Arg::count))
            .collect()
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
    accepts = match input {
        0 if self.0.share.is_none() => form.name() == self.0.q_form.name(),
        1 | 2 => form.name() == self.0.kv_form.name(),
        _ => !form.narrow(),
    },
    emits = form.name() == self.0.written().name(),
    guess = GUESS,
    work = self.0.picks.max(1) * self.0.rows * self.0.heads * self.0.width,
    sizes = [self.0.rows, self.0.heads, self.0.kv_heads, self.0.width, self.0.keys.most(), self.0.picks, self.0.splits, self.0.group_heads],
)]
struct MetalListed(Spec);

fn listed_load(k: &MetalListed, _: usize) -> Option<Load> {
    let (s, lists) = (&k.0, k.0.rows * k.0.heads);
    let (groups, seen) = (s.groups(), s.seen());
    let parts = if s.splits > 1 {
        s.splits * (s.width + 2)
    } else {
        s.width
    };
    let tile_flops = (4 * s.group_heads * s.tile * s.width) as f64 / s.threads as f64;
    let mut trip = Ops::default();
    if s.tensor {
        trip.tensor_flops = tile_flops;
    } else {
        trip.tile_flops = tile_flops;
        trip.shared = (2 * s.tile * s.width + (s.threads / 32) * s.group_heads * s.tile) as f64
            / s.threads as f64;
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
    let mut args: Vec<Arg> = (0..step.reads.len()).map(|i| step.read(i)).collect();
    if let Some(group_cap) = s.share {
        args.extend([step.out(), Arg::value(&s.scale), Arg::size(s.rows_ext)]);
        let counts = [
            s.heads,
            s.kv_heads,
            s.picks,
            s.splits,
            group_cap,
            s.out_fmt(),
        ];
        args.extend(counts.map(Arg::count));
    } else {
        args.extend([s.pages(step), step.out(), Arg::value(&s.scale)]);
        args.extend(s.scalars(&[s.splits]));
    }
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: s.groups(),
            down: s.splits,
            threads: s.threads,
        },
    }]
}

/// Unions four rows' blocks and stores their Q as bf16.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "listed_metal_prep",
    source = Source::metal(SOURCE_M4, "lm_prep"),
    launches = prep_launches,
    load = prep_load,
    order = Order::PerConfig,
    needs = attend_needs(true, THREADS, PREP_SMEM),
    accepts = if input == 3 { form.name() == self.0.q_form.name() } else { !form.narrow() },
    emits = form.name() == "f32",
    guess = GUESS,
    work = self.0.rows * self.0.picks,
    sizes = [self.0.rows, self.0.picks, self.0.heads, self.0.width],
)]
struct MetalListedPrep(Spec);

fn prep_load(k: &MetalListedPrep, _: usize) -> Option<Load> {
    let (s, groups) = (&k.0, k.0.rows.div_ceil(SHARE));
    let q_len = s.rows * s.heads * s.width;
    Some(Load {
        threads: 2 * groups * THREADS,
        group: THREADS,
        trips: s.picks.div_ceil(THREADS).max(1) as f64,
        reads: vec![(4 * s.rows * s.picks) as f64, s.q_form.bytes(q_len) as f64],
        written: (2 * groups * s.seen() + BF16_FORM.bytes(q_len)) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn prep_launches(k: &MetalListedPrep, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let mut args: Vec<Arg> = (0..step.reads.len()).map(|i| step.read(i)).collect();
    args.extend([s.pages(step), step.out()]);
    args.extend(s.scalars(&[s.width, s.share.expect("prep serves shared K/V")]));
    let shape = Shape::Grid {
        across: s.rows.div_ceil(SHARE),
        down: 2,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}

fn split_keys(tree: &Tree, rows: usize, groups: usize, seen: usize, tile: usize) -> usize {
    let tune = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, rows));
    // Splits take the grid's short axis.
    let tiles = seen.div_ceil(tile);
    if let Some(s) = tune.splits() {
        return s.clamp(1, tiles.min(GRID_DOWN));
    }
    // Keep splits coarse enough that combine stays cheap.
    let min_tiles = (64 / tile).max(1);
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

/// Prep, attention and reduce of four-row groups sharing K/V.
fn share_drafts(tree: &Tree, spec: Spec, raw: [T; 6], out_len: usize) -> Option<Vec<Draft>> {
    let [q, k, v, ids, slots, positions] = raw;
    let (keys, groups) = (spec.keys.most(), spec.rows.div_ceil(SHARE));
    let group_cap = SHARE * max_qsa_blks(tree, ids, spec.picks, keys);
    let wide = |n: usize| n > u32::MAX as usize;
    // A block's keys must sit in consecutive kept rows.
    let whole = kept_params(spec.kept, spec.context)?.0 == 0
        || spec.kept.run(spec.context).is_multiple_of(SHARE);
    if group_cap == 0 || !whole || wide(group_cap) || wide(groups * spec.kv_heads) || wide(2 * keys)
    {
        return None;
    }
    let mut spec = Spec {
        group_heads: SHARE * GROUP,
        tile: spec.width / 2,
        threads: spec.width / 2,
        smem: 38 * spec.width + 512,
        entry: entry(&S2_ENTRIES, spec.width, spec.kv_form, 1)?,
        tensor: true,
        share: Some(group_cap),
        ..spec
    };
    spec.set_splits(tree);
    // Block counts, then blocks, then Q as bf16.
    let q_words = spec.kv_heads * SHARE * GROUP * spec.width / 2;
    let words = groups.checked_mul(2 * group_cap + q_words)?;
    let prep = MetalListedPrep(spec);
    let attend = MetalListed(Spec {
        q_form: BF16_FORM,
        ..spec
    });
    let mut drafts = vec![
        Draft::new(
            prep,
            [ids, slots, positions, q],
            groups.next_multiple_of(2) + words,
        )
        .choice(2),
        Draft::new(
            attend,
            [Read::Draft(0), Read::Node(k), Read::Node(v)],
            spec.step_len(out_len),
        )
        .choice(2),
    ];
    if spec.splits > 1 {
        push_reduce(&mut drafts, spec, 1, out_len, 2);
    }
    Some(drafts)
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
            drafts.extend(share_drafts(tree, spec, raw, s.len).unwrap_or_default());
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
