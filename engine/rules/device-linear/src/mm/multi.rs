//! Multi-output streaming MXFP8 matmul sharing one input activation.

use super::{check_mm, linear_source_with};
use crate::{io_defs, needs};
use tessera_device::Backend;
use tessera_graph::{Order, Stage};
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree};

/// Two or three sibling MXFP8 projections launched on one grid.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_mm_mxfp8_multi",
    sizes = [self.m, self.total_n(), self.k],
    work = self.m * self.total_n() * self.k,
    accepts = multi_accepts,
    emits = multi_emits,
    emits_at = multi_emits_at,
    needs = Needs { bf16_tile: true, ..needs(Backend::Cuda, 4 * 32 * 17 * 4, 128) },
    order = Order::PerConfig,
    source = multi_source,
    load = multi_load,
    load_key = tessera_lower::load_key((
        self.count,
        self.m,
        self.ns,
        self.k,
        self.ks,
        self.tier,
        self.x_bf16,
        self.y_bf16,
        self.min_blocks,
    )),
    launches = multi_launches,
    unproven,
)]
struct FastMmMulti {
    count: u8,
    m: usize,
    ns: [usize; 3],
    k: usize,
    ks: usize,
    tier: u8,
    x_bf16: bool,
    y_bf16: bool,
    min_blocks: Option<u32>,
    form: &'static dyn Stored,
}

impl FastMmMulti {
    fn total_n(self) -> usize {
        self.ns[..self.count as usize].iter().sum()
    }

    fn entry(self) -> &'static str {
        match (self.tier, self.count, self.ks > 1) {
            (0, 2, false) => "tessera_mm_mxfp8_r8_m2",
            (0, 3, false) => "tessera_mm_mxfp8_r8_m3",
            (1, 2, false) => "tessera_mm_mxfp8_r16_m2",
            (1, 3, false) => "tessera_mm_mxfp8_r16_m3",
            (2, 2, false) => "tessera_mm_mxfp8_r32_m2",
            (2, 3, false) => "tessera_mm_mxfp8_r32_m3",
            (0, 2, true) => "tessera_mm_mxfp8_r8_m2_sk",
            (0, 3, true) => "tessera_mm_mxfp8_r8_m3_sk",
            (1, 2, true) => "tessera_mm_mxfp8_r16_m2_sk",
            (1, 3, true) => "tessera_mm_mxfp8_r16_m3_sk",
            (2, 2, true) => "tessera_mm_mxfp8_r32_m2_sk",
            (2, 3, true) => "tessera_mm_mxfp8_r32_m3_sk",
            _ => unreachable!("multi supports 2 or 3 outputs"),
        }
    }
}

fn multi_accepts(k: &FastMmMulti, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        x_accepts(k.x_bf16, form)
    } else {
        form.name() == k.form.name()
    }
}

fn multi_emits(k: &FastMmMulti, form: &dyn Stored) -> bool {
    x_accepts(k.y_bf16, form)
}

fn multi_emits_at(k: &FastMmMulti, output: usize, form: &dyn Stored) -> bool {
    if output < k.count as usize {
        x_accepts(k.y_bf16, form)
    } else {
        true
    }
}

fn multi_source(k: &FastMmMulti) -> Source {
    let def = match (k.tier, k.ks > 1) {
        (0, false) => "MM_MX_R8_BLK",
        (1, false) => "MM_MX_R16_BLK",
        (_, false) => "MM_MX_R32_BLK",
        (0, true) => "MM_MX_R8_SK_BLK",
        (1, true) => "MM_MX_R16_SK_BLK",
        (_, true) => "MM_MX_R32_SK_BLK",
    };
    linear_source_with(
        k.entry(),
        io_defs(
            k.min_blocks.map(|v| (def, v as usize)),
            k.x_bf16,
            k.y_bf16,
            false,
        ),
    )
}

fn multi_load(k: &FastMmMulti, _: usize) -> Option<Load> {
    let total_n = k.total_n();
    let gx = (total_n / 16) * k.ks;
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let mut reads = Vec::with_capacity(1 + k.count as usize);
    reads.push((x_elem * k.m * k.k) as f64);
    for &n in &k.ns[..k.count as usize] {
        reads.push(k.form.bytes(n * k.k) as f64);
    }
    let mut load = Load {
        threads: gx * 128,
        group: 128,
        trips: k.k as f64 / (256.0 * k.ks as f64),
        reads,
        written: (y_elem * k.m * total_n) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    let rows = match k.tier {
        0 => 8,
        1 => 16,
        _ => 32,
    };
    load.trip.fresh = 1.0;
    load.trip.bf16_flops = (2 * 2 * 16 * rows * 256 / 128) as f64;
    if k.tier == 2 {
        load.trip.loads = 34.25;
        load.trip.width = 292.0 / 34.25;
    } else if k.tier == 1 {
        load.trip.loads = 18.25;
        load.trip.width = 164.0 / 18.25;
    } else {
        load.trip.loads = 10.25;
        load.trip.width = 100.0 / 10.25;
    }
    load.trip.e4m3 = 32.0;
    Some(load)
}

fn multi_launches(k: &FastMmMulti, step: &Step) -> Vec<Launch> {
    let c = k.count as usize;
    let mut args = Vec::with_capacity(1 + 2 * c + 5 + c);
    args.push(step.read(0));
    for i in 0..c {
        args.push(step.read(1 + i));
    }
    for i in 0..c {
        args.push(step.out_at(i));
    }
    args.push(Arg::count(k.m));
    for i in 0..c {
        args.push(Arg::count(k.ns[i]));
    }
    args.push(Arg::count(k.k));
    if k.ks > 1 {
        args.push(Arg::count(k.ks));
        args.push(step.out_at(c));
        args.push(step.out_at(c + 1));
    }
    let shape = Shape::Grid {
        across: (k.total_n() / 16) * k.ks,
        down: 1,
        threads: 128,
    };
    vec![Launch { args, shape }]
}

fn has_fused_reader(tree: &Tree, t: T) -> bool {
    if tree.root(t) {
        return false;
    }
    ((t.0 + 1)..tree.len() as u32).map(T).any(|u| {
        tree.node(u).args.contains(&t)
            && matches!(
                tree.node(u).term,
                Term::Stage(Stage::Add | Stage::Mul | Stage::Act(_))
            )
    })
}

pub(super) fn propose_mm_multi(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if has_fused_reader(tree, at) {
        return None;
    }
    let first = check_mm(tree, at, false)?.ok()?;
    if first.form.name() != "mxfp8"
        || first.x_mx8
        || first.m < 2
        || first.m > 32
        || !first.n.is_multiple_of(16)
        || !first.k.is_multiple_of(256)
    {
        return None;
    }
    let want_c = tree.compute_at(at);
    let mut earlier = Vec::new();
    for i in (first.x.0 + 1)..at.0 {
        let t = T(i);
        if tree.compute_at(t) != want_c
            || tree.outputs.iter().any(|(o, _)| *o == t)
            || has_fused_reader(tree, t)
        {
            continue;
        }
        let Some(Ok(s)) = check_mm(tree, t, false) else {
            continue;
        };
        if s.x == first.x
            && s.m == first.m
            && s.k == first.k
            && s.x_bf16 == first.x_bf16
            && s.form.name() == "mxfp8"
            && !s.x_mx8
            && s.n.is_multiple_of(16)
        {
            let early_read = ((t.0 + 1)..at.0)
                .map(T)
                .any(|u| tree.node(u).args.contains(&t));
            if !early_read {
                earlier.push((t, s.w, s.n));
            }
        }
    }
    if earlier.is_empty() {
        return None;
    }
    let mut group = Vec::with_capacity(3);
    group.push((at, first.w, first.n));
    for &sib in earlier.iter().rev().take(2) {
        group.push(sib);
    }
    let take = group.len();
    let total_nb: usize = group.iter().map(|&(_, _, n)| n / 16).sum();
    if total_nb < 96 {
        return None;
    }
    let tier = if first.m <= 8 {
        0u8
    } else if first.m <= 16 {
        1u8
    } else {
        2u8
    };
    let min_blocks = tree
        .knobs
        .get(
            "fast_mm_mxfp8",
            if tier > 0 {
                "wide_min_blocks"
            } else {
                "min_blocks"
            },
        )
        .map(|v| v as u32);
    let mut ns = [0usize; 3];
    let mut reads = Vec::with_capacity(1 + take);
    reads.push(first.x);
    for (idx, &(_, w, n)) in group.iter().enumerate() {
        ns[idx] = n;
        reads.push(w);
    }
    let chunks = first.k / 256;
    let max_nb = if tier > 0 { 112 } else { 128 };
    let ks = if chunks <= 1 || total_nb >= max_nb {
        1
    } else {
        let mut d = 240usize.div_ceil(total_nb).min(3).min(chunks);
        while d > 1 && !chunks.is_multiple_of(d) {
            d -= 1;
        }
        d.max(1)
    };
    let kernel = FastMmMulti {
        count: take as u8,
        m: first.m,
        ns,
        k: first.k,
        ks,
        tier,
        x_bf16: first.x_bf16,
        y_bf16: false,
        min_blocks,
        form: first.form,
    };
    let mut draft = Draft::new(kernel, reads, first.m * ns[0]);
    for &(t, _, n) in &group[1..] {
        draft = draft.also(t, first.m * n);
    }
    if ks > 1 {
        draft = draft
            .scratch(ks * first.m * total_nb * 16)
            .counters(total_nb);
    }
    Some(vec![draft])
}
