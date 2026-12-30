//! F32 to BF16 activation casts for Metal 4 tensor-op matmuls.

use tessera_graph::Order;
use tessera_lower::{Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step};

const THREADS: usize = 128;

/// The entries, source and load model of one rule's cast.
pub(crate) struct CastSpec {
    /// The entry without and with zero-padded rows.
    pub(crate) entries: [&'static str; 2],
    pub(crate) source: &'static str,
    /// Passes of four elements per thread.
    pub(crate) passes: usize,
    pub(crate) fresh: bool,
    /// The launch takes `m`, `pad_m` and `k`, not element counts.
    pub(crate) dims: bool,
}

// Shared steps key on debug text: leave the source out.
impl std::fmt::Debug for CastSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.entries[1])
    }
}

/// Casts F32 activations to packed BF16 rows, zero-padded to `pad_m`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.entry(),
    sizes = [self.m, self.pad_m, self.k],
    work = self.pad_m * self.k,
    guess = GUESS,
    accepts = form.name() == "f32",
    emits = tessera_linear::f32_only,
    needs = Needs { msl_bfloat: true, tensor_ops: true, ..Needs::metal(THREADS, 0) },
    order = Order::PerConfig,
    source = Source::metal(self.spec.source, self.entry()),
    launches = cast_launches,
    load = cast_load,
    load_key = match self.shares {
        Some(shares) => tessera_lower::load_key((self.m, self.pad_m, self.k, shares)),
        None => tessera_lower::load_key((self.m, self.pad_m, self.k)),
    },
    shared,
)]
pub(crate) struct CastBf16 {
    spec: &'static CastSpec,
    m: usize,
    pad_m: usize,
    k: usize,
    /// Consumers that split the cast cost, if any.
    shares: Option<usize>,
}

impl CastBf16 {
    fn entry(&self) -> &'static str {
        self.spec.entries[usize::from(self.pad_m > self.m)]
    }
}

fn cast_groups(c: &CastBf16) -> usize {
    (c.pad_m * c.k).div_ceil(THREADS * c.spec.passes * 4).max(1)
}

fn cast_load(c: &CastBf16, _: usize) -> Option<Load> {
    let shares = match c.shares {
        Some(shares) => shares.max(1),
        None => 1,
    };
    let share = shares as f64;
    let mut load = Load {
        threads: (cast_groups(c) * THREADS).div_ceil(shares),
        group: THREADS,
        trips: c.spec.passes as f64 / share,
        reads: vec![(4 * c.m * c.k) as f64 / share],
        written: (2 * c.pad_m * c.k) as f64 / share,
        flight: 512.0,
        ..Load::default()
    };
    if c.spec.fresh {
        load.trip.fresh = 1.0;
    }
    Some(load)
}

fn cast_launches(c: &CastBf16, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid((cast_groups(c), 1), THREADS);
    let mut args = vec![step.read(0), step.out()];
    if c.spec.dims {
        args.extend([c.m, c.pad_m, c.k].map(Arg::count));
    } else {
        args.push(Arg::count(c.m * c.k));
        if c.pad_m > c.m {
            args.push(Arg::count(c.pad_m * c.k));
        }
    }
    vec![Launch { args, shape }]
}

/// Casts `m` rows of `x`, padded with zeros to `pad_m`.
pub(crate) fn cast_bf16_draft(
    spec: &'static CastSpec,
    [m, pad_m, k]: [usize; 3],
    shares: Option<usize>,
    x: Read,
) -> Draft {
    let cast = CastBf16 {
        spec,
        m,
        pad_m,
        k,
        shares,
    };
    Draft::new(cast, [x], (pad_m * k).div_ceil(2))
}
