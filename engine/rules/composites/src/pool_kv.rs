//! Shared `Op::PoolKv` kernel descriptor and matcher for CUDA and Metal.

use tessera_graph::{Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Backend, ByBackend, Draft, Extent, Keeping, Kernel, KernelRef, Lanes, Launch, Load, Needs,
    Ops, Read, Shape, Source, Step, T, Term, Tree, load_key,
};

const THREADS: usize = 128;
const METAL_SMEM: usize = 2304;

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

/// Matched `Op::PoolKv` site shared by CUDA and Metal rules.
pub struct PoolMatch {
    pub ragged: bool,
    pub keeping: Keeping,
    pub seqs: usize,
    pub rows: Extent,
    pub ratio: usize,
    pub dim: usize,
    pub eps: f32,
    pub val_bf16: bool,
    pub norm_bf16: bool,
    pub out_bf16: bool,
    pub reads: Vec<Read>,
    pub out_len: usize,
}

/// Shared native `Op::PoolKv` kernel for CUDA and Metal.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name,
    sizes = [self.seqs, self.rows.most(), self.dim],
    work = self.rows.most() * self.dim,
    accepts = p_accepts,
    emits = p_emits,
    needs = p_needs(self),
    order = Order::PerConfig,
    source = p_source(self),
    launches = p_launches,
    commit = p_commit,
    load = p_load,
    load_key = load_key((
        self.metal,
        self.seqs,
        self.rows,
        self.ratio,
        self.dim,
        self.ragged,
        self.keeping as u8,
        self.val_bf16,
        self.norm_bf16,
        self.out_bf16,
    )),
    unproven,
)]
struct Ds41Pool {
    ragged: bool,
    keeping: Keeping,
    seqs: usize,
    rows: Extent,
    ratio: usize,
    dim: usize,
    eps: f32,
    val_bf16: bool,
    norm_bf16: bool,
    out_bf16: bool,
    metal: bool,
    name: &'static str,
    src: &'static str,
    entries: [&'static str; 3],
}

fn p_entry(k: &Ds41Pool) -> &'static str {
    if !k.ragged {
        k.entries[0]
    } else if k.rows.most() > 1 {
        k.entries[1]
    } else {
        k.entries[2]
    }
}

fn p_source(k: &Ds41Pool) -> Source {
    let entry = p_entry(k);
    if k.metal {
        Source::metal(k.src, entry)
    } else {
        Source::Fixed {
            text: ByBackend::from_fn(|_| k.src),
            entry,
        }
    }
}

fn p_needs(k: &Ds41Pool) -> Needs {
    if k.metal {
        Needs::metal(THREADS, METAL_SMEM)
    } else {
        Needs {
            lanes: Lanes::OneOf(&[32]),
            group_bytes: 0,
            group_threads: THREADS,
            compiler: true,
            lacks: Backend::Cuda.others(),
            ..Needs::default()
        }
    }
}

fn p_accepts(k: &Ds41Pool, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 1 => plain_bf16(form) == Some(k.val_bf16),
        2 => plain_bf16(form) == Some(k.norm_bf16),
        3 | 4 => k.ragged && form.name() == "u32",
        5 => k.ragged && form.name() == "f32",
        _ => false,
    }
}

fn p_emits(k: &Ds41Pool, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.out_bf16)
}

fn p_commit(k: &Ds41Pool) -> Option<KernelRef> {
    k.ragged
        .then(|| k.keeping.twin(|keeping| Ds41Pool { keeping, ..*k }))
        .flatten()
}

fn ragged_args(k: &Ds41Pool, step: &Step, flag: Option<usize>) -> Vec<Arg> {
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        k.keeping.keep(step),
        step.out(),
    ];
    if let Some(c) = flag {
        args.push(Arg::count(c));
    }
    args.extend([
        Arg::count(k.seqs),
        Arg::size(k.keeping.rows(k.rows)),
        Arg::count(k.ratio),
        Arg::count(k.dim),
        Arg::value(&k.eps),
        Arg::count(usize::from(k.val_bf16)),
        Arg::count(usize::from(k.norm_bf16)),
        Arg::count(usize::from(k.out_bf16)),
    ]);
    args
}

fn p_launches(k: &Ds41Pool, step: &Step) -> Vec<Launch> {
    if !k.ragged {
        return vec![Launch {
            args: vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.out(),
                Arg::count(k.seqs),
                Arg::size(k.rows),
                Arg::count(k.ratio),
                Arg::count(k.dim),
                Arg::value(&k.eps),
                Arg::count(usize::from(k.val_bf16)),
                Arg::count(usize::from(k.norm_bf16)),
                Arg::count(usize::from(k.out_bf16)),
            ],
            shape: Shape::grid(((k.seqs * k.rows.most()).max(1), 1), THREADS),
        }];
    }
    if k.rows.most() > 1 {
        vec![
            Launch {
                args: ragged_args(k, step, Some(0)),
                shape: Shape::grid((k.rows.most().max(1), 1), THREADS),
            },
            Launch {
                args: ragged_args(k, step, Some(1)),
                shape: Shape::grid((k.seqs.max(1), 1), THREADS),
            },
        ]
    } else {
        vec![Launch {
            args: ragged_args(k, step, None),
            shape: Shape::grid((k.seqs.max(1), 1), THREADS),
        }]
    }
}

fn p_load(k: &Ds41Pool, _: usize) -> Option<Load> {
    if k.metal {
        let d_per_t = k.dim.div_ceil(THREADS);
        let trip = Ops {
            float: (d_per_t * k.ratio * 6) as f64,
            special: (d_per_t * k.ratio * 2) as f64,
            loads: (d_per_t * 2) as f64,
            fresh: 1.0,
            ..Ops::default()
        };
        let val_b = if k.val_bf16 { 2 } else { 4 };
        let out_b = if k.out_bf16 { 2 } else { 4 };
        let elems = k.rows.most() * k.dim;
        let groups = if k.ragged {
            k.rows.most().max(k.seqs).max(1)
        } else {
            (k.seqs * k.rows.most()).max(1)
        };
        return Some(Load {
            threads: groups * THREADS,
            group: THREADS,
            trips: 1.0,
            trip,
            reads: vec![(elems * 2 * val_b) as f64],
            written: (elems * out_b) as f64,
            ..Default::default()
        });
    }
    let bytes = (k.rows.most() * k.dim * 4 * 2) as f64;
    Some(Load {
        threads: k.rows.most().max(k.seqs).max(1) * THREADS,
        group: THREADS,
        trips: 1.0,
        trip: Ops::default(),
        reads: vec![bytes],
        written: bytes,
        ..Default::default()
    })
}

fn form_bf16(form: &dyn Stored, msg: &str) -> Result<bool, String> {
    plain_bf16(form).ok_or_else(|| msg.into())
}

/// Matches an `Op::PoolKv` node and extracts shared kernel parameters.
pub fn match_pool_kv(tree: &Tree, at: T) -> Option<Result<PoolMatch, String>> {
    let node = tree.node(at);
    let Term::Op(Op::PoolKv(cfg)) = &node.term else {
        return None;
    };
    let &[kv, gate, norm] = &node.args[..3] else {
        return None;
    };
    let val_bf16 = match form_bf16(tree.node(kv).form, "ds41 pool kv form must be f32 or bf16") {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    if plain_bf16(tree.node(gate).form) != Some(val_bf16) {
        return Some(Err("ds41 pool gate form must match kv".into()));
    }
    let norm_bf16 = match form_bf16(
        tree.node(norm).form,
        "ds41 pool norm form must be f32 or bf16",
    ) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let out_bf16 = match form_bf16(node.form, "ds41 pool out form must be f32 or bf16") {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let kvn = tree.node(kv);
    let mut reads = vec![Read::Node(kv), Read::Node(gate), Read::Node(norm)];
    let (seqs, rows, dim, out_len, keeping) = match cfg.state {
        Some(st) => {
            let &[r, d] = &kvn.shape[..] else {
                return None;
            };
            reads.extend([
                Read::Node(node.args[3]),
                Read::Node(node.args[4]),
                Read::Kept(st),
            ]);
            (
                tree.fixed_kept(st)?[0],
                kvn.extents[0],
                d,
                r * d,
                tree.keeping(),
            )
        }
        None => {
            let &[s, c, d] = &kvn.shape[..] else {
                return None;
            };
            if kvn.extents[0].runtime() {
                return None;
            }
            (s, kvn.extents[1], d, s * c * d, Keeping::Stores)
        }
    };
    Some(Ok(PoolMatch {
        ragged: cfg.state.is_some(),
        keeping,
        seqs,
        rows,
        ratio: cfg.ratio as usize,
        dim,
        eps: cfg.eps,
        val_bf16,
        norm_bf16,
        out_bf16,
        reads,
        out_len,
    }))
}

/// Builds a `Draft` for `Ds41Pool` from a `PoolMatch`.
pub fn pool_draft(
    m: PoolMatch,
    metal: bool,
    name: &'static str,
    src: &'static str,
    entries: [&'static str; 3],
) -> Draft {
    let step = Ds41Pool {
        ragged: m.ragged,
        keeping: m.keeping,
        seqs: m.seqs,
        rows: m.rows,
        ratio: m.ratio,
        dim: m.dim,
        eps: m.eps,
        val_bf16: m.val_bf16,
        norm_bf16: m.norm_bf16,
        out_bf16: m.out_bf16,
        metal,
        name,
        src,
        entries,
    };
    Draft::new(step, m.reads, m.out_len)
}
