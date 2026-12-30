//! Fused Metal HyperConn up-mix and down+inject kernels.

use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Backend, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T,
    Tree, load_key, plan_target, prefixed,
};

const HC_STREAMS: usize = 4;
const THREADS: usize = 128;
const SIMDS: usize = 4;
const DI_THREADS: usize = 256;
const DI_SIMDS: usize = 8;
const RM: usize = 4;
const NAX_BN: usize = 64;
const LACKS: &[Backend] = Backend::Metal.others();

tessera_lower::knob_table! {
    kernel "metal_hc_up_mix" as UpTune;
    nax_min_rows = 24, knob 1..=4096;
    wide_min_rows = 128, knob 64..=4096;
}

crate::metal_module! {
    kernel = "hc_mix_metal",
    file = "hc_mix_metal.metal",
    rule = "metal_hc_up_mix",
    check = propose_up_mix,
    define = threads: MHCM_THREADS = 128,
}

fn is_f32(f: &dyn Stored) -> bool {
    f.name() == F32_FORM.name()
}
fn is_bf16(f: &dyn Stored) -> bool {
    f.name() == BF16_FORM.name()
}
fn weight_q8(f: &dyn Stored) -> Option<bool> {
    match f.name() {
        "bf16" => Some(false),
        "q8_0" => Some(true),
        _ => None,
    }
}
fn w_bytes(n: usize, k: usize, q8: bool) -> usize {
    if q8 { n * (k / 32) * 34 } else { 2 * n * k }
}
fn m4_source(tune: base::Tune, entry: &'static str) -> Source {
    let Source::Fixed { text, .. } = PORT.source(tune, entry) else {
        unreachable!()
    };
    Source::only(
        Backend::Metal,
        prefixed("// tessera:metal4\n", text[Backend::Metal]),
        entry,
    )
}
fn row_entry(kind: u8, rows: usize) -> &'static str {
    let i = match rows {
        1 => 0,
        2 => 1,
        r if r.is_multiple_of(RM) => 2,
        _ => 3,
    };
    match (kind, i) {
        (0, 0) => "mhcm_up_mix_m1",
        (0, 1) => "mhcm_up_mix_m2",
        (0, 2) => "mhcm_up_mix_m4",
        (0, _) => "mhcm_up_mix_gen",
        (1, 0) => "mhcm_up_q8_m1",
        (1, 1) => "mhcm_up_q8_m2",
        (1, 2) => "mhcm_up_q8_m4",
        (1, _) => "mhcm_up_q8_gen",
        (_, 0) => "mhcm_down_inj_m1",
        (_, 1) => "mhcm_down_inj_m2",
        (_, 2) => "mhcm_down_inj_m4",
        _ => "mhcm_down_inj_gen",
    }
}

/// Sizes and q8 flag for `x` by `w`.
fn gemv_sizes(tree: &Tree, x: T, w: T, out: T) -> Option<([usize; 3], bool)> {
    if !tree.leaf(w) || !is_f32(tree.node(x).form) {
        return None;
    }
    let q8 = weight_q8(tree.node(w).form)?;
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let xe = tree.elements(x);
    if n == 0
        || k == 0
        || !k.is_multiple_of(if q8 { 32 } else { 8 })
        || tree.node(x).shape.last() != Some(&k)
        || xe == 0
        || !xe.is_multiple_of(k)
    {
        return None;
    }
    let rows = xe / k;
    (rows > 0 && u32::try_from(rows).is_ok() && tree.elements(out) == rows * n)
        .then_some(([rows, n, k], q8))
}

/// Fused Metal 4-stream HyperConn up-projection and collapse (GEMV or NAX).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.nax() { "metal_hc_up_mix_nax" } else { "metal_hc_up_mix" },
    order = Order::PerConfig,
    guess = GUESS * if self.nax() { 0.15 } else { 0.2 },
    needs = self.needs(),
    sizes = [self.rows, self.width, self.rank],
    work = self.rows * HC_STREAMS * self.width * self.rank,
    accepts = self.accepts(input, form),
    emits = is_f32(form),
    source = self.source(),
    launches = UpMixMetal::emit_launch,
    load = UpMixMetal::estimate_load,
    load_key = load_key((self.rows, self.width, self.rank, self.mode, self.raw_w, self.tune)),
)]
struct UpMixMetal {
    rows: usize,
    width: usize,
    rank: usize,
    mode: u8,
    raw_w: bool,
    tune: base::Tune,
}

impl UpMixMetal {
    fn nax(&self) -> bool {
        self.mode >= 2
    }
    fn needs(&self) -> Needs {
        if !self.nax() {
            return Needs::metal(THREADS, 0);
        }
        Needs {
            msl_bfloat: true,
            tensor_ops: true,
            ..Needs::metal(if self.mode == 3 { 256 } else { 64 }, 0)
        }
    }
    fn source(&self) -> Source {
        let e = ["mhcm_up_nax_16x64", "mhcm_up_nax_64x64"][usize::from(self.mode == 3)];
        match self.nax() {
            true => m4_source(self.tune, e),
            false => PORT.source(self.tune, row_entry(self.mode, self.rows)),
        }
    }
    fn accepts(&self, i: usize, f: &dyn Stored) -> bool {
        match i {
            0 | 2 => is_f32(f),
            1 if self.nax() => (self.raw_w && is_f32(f)) || (!self.raw_w && is_bf16(f)),
            1 => weight_q8(f) == Some(self.mode == 1),
            _ => false,
        }
    }
    fn emit_launch(&self, step: &Step) -> Vec<Launch> {
        let args = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::count(self.rows),
            Arg::count(self.width),
            Arg::count(self.rank),
        ];
        let shape = if self.nax() {
            let (bm, th) = if self.mode == 3 { (64, 256) } else { (16, 64) };
            Shape::grid(
                (self.rows.div_ceil(bm) * self.width.div_ceil(NAX_BN), 1),
                th,
            )
        } else {
            Shape::grid(
                (self.width.div_ceil(SIMDS), self.rows.div_ceil(RM)),
                THREADS,
            )
        };
        vec![Launch { args, shape }]
    }
    fn estimate_load(&self, _: usize) -> Option<Load> {
        if self.nax() {
            let (bm, th, xb, scale) = match self.mode == 3 {
                true => (64, 256, 2, 0.62),
                false => (16, 64, 4, 0.62 * 1.44),
            };
            let (gm, gn) = (self.rows.div_ceil(bm), self.width.div_ceil(NAX_BN));
            let mut reads = vec![
                (xb * self.rows * self.rank) as f64,
                (4 * self.rows * HC_STREAMS * self.width) as f64,
            ];
            let reuse = if 2 * self.width >= self.rows {
                gm
            } else {
                8.min(gm)
            };
            let passes = gm.div_ceil(reuse.max(1));
            reads.extend((0..passes).map(|_| (2 * HC_STREAMS * self.width * self.rank) as f64));
            let mut load = Load {
                threads: gm * gn * th,
                group: th,
                trips: (HC_STREAMS * self.rank.div_ceil(64)) as f64,
                reads,
                written: (4 * self.rows * self.width) as f64,
                flight: 512.0,
                ..Load::default()
            };
            load.trip.tensor_flops = scale * (2 * bm * NAX_BN * 64 / th) as f64;
            if self.mode == 3 {
                load.trip.loads = ((xb * bm + 2 * NAX_BN) * 64) as f64 / (16 * th) as f64;
                load.trip.width = 16.0;
                load.trip.fresh = 1.0;
            }
            load.trip.held = (bm * NAX_BN / th) as f64;
            return Some(load);
        }
        let down = self.rows.div_ceil(RM);
        let wb = w_bytes(HC_STREAMS * self.width, self.rank, self.mode == 1);
        Some(Load {
            threads: self.width.div_ceil(SIMDS) * down * THREADS,
            group: THREADS,
            trips: (HC_STREAMS * self.rank.div_ceil(256)) as f64,
            reads: vec![
                (4 * self.rows * self.rank) as f64,
                (down.div_ceil(16) * wb) as f64,
                (4 * self.rows * HC_STREAMS * self.width) as f64,
            ],
            written: (4 * self.rows * self.width) as f64,
            flight: 512.0,
            ..Load::default()
        })
    }
}

/// Prepares packed BF16 inputs for Metal 4 NAX up-mix.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.q8 { "mhcm_deq_q8_bf16" } else { "mhcm_cast_bf16" },
    order = Order::PerConfig,
    guess = GUESS,
    needs = Needs { msl_bfloat: true, tensor_ops: true, ..Needs::metal(DI_THREADS, 0) },
    sizes = [self.count],
    work = self.count * if self.q8 { 32 } else { 1 },
    accepts = if self.q8 { form.name() == "q8_0" } else { is_f32(form) },
    emits = is_f32(form),
    source = m4_source(self.tune, if self.q8 { "mhcm_deq_q8_bf16" } else { "mhcm_cast_bf16" }),
    launches = UpMixPrep::emit_launch,
    load = UpMixPrep::estimate_load,
    load_key = load_key((self.count, self.q8, self.tune)),
    shared,
)]
struct UpMixPrep {
    count: usize,
    q8: bool,
    tune: base::Tune,
}

impl UpMixPrep {
    fn groups(&self) -> usize {
        self.count.div_ceil(if self.q8 { 512 } else { 4096 }).max(1)
    }
    fn emit_launch(&self, step: &Step) -> Vec<Launch> {
        vec![Launch {
            args: vec![step.read(0), step.out(), Arg::count(self.count)],
            shape: Shape::grid((self.groups(), 1), DI_THREADS),
        }]
    }
    fn estimate_load(&self, _: usize) -> Option<Load> {
        let (rd, wr) = if self.q8 {
            (self.count * 34, self.count * 64)
        } else {
            (self.count * 4, self.count * 2)
        };
        let mut load = Load {
            threads: self.groups() * DI_THREADS,
            group: DI_THREADS,
            trips: if self.q8 { 16.0 } else { 4.0 },
            reads: vec![rd as f64],
            written: wr as f64,
            flight: 512.0,
            ..Load::default()
        };
        load.trip.fresh = 1.0;
        Some(load)
    }
}

tessera_composites::want! {
    /// The gated mean of HyperConn streams.
    const UP_MIX = "metal_hc_up_mix" reads "hc_up_mix" {
        inputs: ["down", "up", "x"],
        outputs: ["mix"],
        values: [],
        bodies: [0x0dc2_72b6_2fbf_eb5a, 0x8425_74fb_4c54_a4d4],
    }
}

fn propose_up_mix(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let tessera_composites::Named {
        inputs: [down, w, hn],
        outputs: [mix],
        compute,
        ..
    } = tessera_composites::Named::<3, 1, 0, 0, 0>::find(tree, at, &UP_MIX)?;
    let &hidden = tree.node(mix).shape.last()?;
    let ([rows, n, k], q8) = gemv_sizes(tree, down, w, hn)?;
    if !is_f32(tree.node(mix).form)
        || !is_f32(tree.node(hn).form)
        || n != HC_STREAMS * hidden
        || tree.elements(mix) != rows * hidden
    {
        return None;
    }
    u32::try_from(hidden).ok()?;
    u32::try_from(k).ok()?;
    let target = plan_target(tree, rows);
    let tune = port.tune(&tree.knobs, &target);
    let up_tune = UpTune::at(&tree.knobs, target);
    let wide = rows >= up_tune.wide_min_rows()
        && hidden >= NAX_BN
        && rows.div_ceil(64) * hidden.div_ceil(NAX_BN) >= (tree.units / 2).max(64);
    let bm = if wide { 64 } else { 16 };
    let nax_ok = rows >= up_tune.nax_min_rows()
        && compute == Some(Compute::Bf16)
        && tree.tensor_ops
        && tree.msl_bfloat
        && u32::try_from(rows.saturating_mul(k)).is_ok()
        && u32::try_from(n.saturating_mul(k)).is_ok()
        && i32::try_from(bm.max(NAX_BN).saturating_mul(k)).is_ok()
        && i32::try_from(bm.saturating_mul(n)).is_ok();
    let mk = |mode, raw_w| UpMixMetal {
        rows,
        width: hidden,
        rank: k,
        mode,
        raw_w,
        tune,
    };
    if nax_ok {
        let prep = |count, q8| UpMixPrep { count, q8, tune };
        let mut drafts = Vec::new();
        let x_read = if wide {
            drafts.push(Draft::new(
                prep(rows * k, false),
                [Read::Node(down)],
                (rows * k).div_ceil(2),
            ));
            Read::Draft(0)
        } else {
            Read::Node(down)
        };
        let w_read = if q8 {
            let wi = drafts.len();
            drafts.push(Draft::new(
                prep((n * k) / 32, true),
                [Read::Node(w)],
                (n * k) / 2,
            ));
            Read::Draft(wi)
        } else {
            Read::Node(w)
        };
        let nax = mk(if wide { 3 } else { 2 }, q8);
        drafts.push(Draft::new(
            nax,
            [x_read, w_read, Read::Node(hn)],
            rows * hidden,
        ));
        return Some(drafts);
    }
    Some(vec![Draft::new(
        mk(u8::from(q8), false),
        [down, w, hn],
        rows * hidden,
    )])
}

/// Fused HyperConn down (`scale+silu`) and inject (`scale+sigmoid+scale`) GEMV.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_hc_down_inject",
    sizes = [self.rows, self.k, self.n_dn, self.n_inj],
    work = self.rows * (self.n_dn + self.n_inj) * self.k,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    accepts = di_accepts,
    emits = is_f32(form),
    emits_at = is_f32(form),
    needs = Needs::metal(DI_THREADS, di_smem(self.rows)),
    source = PORT.source(self.tune, di_entry(self.rows)),
    launches = di_launches,
    load = di_load,
    load_key = load_key((self.rows, self.k, self.n_dn, self.n_inj, self.dn_q8, self.inj_q8, self.down_first, self.tune)),
)]
struct MetalHcDownInject {
    rows: usize,
    k: usize,
    n_dn: usize,
    n_inj: usize,
    s1_dn: f32,
    s1_inj: f32,
    s2_inj: f32,
    dn_q8: bool,
    inj_q8: bool,
    down_first: bool,
    tune: base::Tune,
}

fn di_cols(rows: usize) -> usize {
    if rows >= 16 { 2 } else { 1 }
}
fn di_entry(rows: usize) -> &'static str {
    if rows >= 16 {
        "mhcm_down_inj_2c4"
    } else {
        row_entry(2, rows)
    }
}
fn di_smem(rows: usize) -> usize {
    di_cols(rows) * (if rows <= 2 { rows } else { RM }) * DI_SIMDS * 4
}
fn di_accepts(k: &MetalHcDownInject, i: usize, f: &dyn Stored) -> bool {
    match i {
        0 => is_f32(f),
        1 => weight_q8(f) == Some(k.dn_q8),
        2 => weight_q8(f) == Some(k.inj_q8),
        _ => false,
    }
}
fn di_launches(k: &MetalHcDownInject, step: &Step) -> Vec<Launch> {
    let i = usize::from(k.down_first);
    let qm = u32::from(k.dn_q8) | (u32::from(k.inj_q8) << 1);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out_at(i),
        step.out_at(1 - i),
        Arg::count(k.rows),
        Arg::count(k.k),
        Arg::count(k.n_dn),
        Arg::count(k.n_inj),
        Arg::value(&k.s1_dn),
        Arg::value(&k.s1_inj),
        Arg::value(&k.s2_inj),
        Arg::value(&qm),
    ];
    let gx = (k.n_dn + k.n_inj).div_ceil(di_cols(k.rows));
    vec![Launch {
        args,
        shape: Shape::grid((gx, k.rows.div_ceil(RM)), DI_THREADS),
    }]
}
fn di_load(k: &MetalHcDownInject, _: usize) -> Option<Load> {
    let (cols, c, down) = (k.n_dn + k.n_inj, di_cols(k.rows), k.rows.div_ceil(RM));
    let cg = cols.div_ceil(c);
    Some(Load {
        threads: cg * down * DI_THREADS,
        group: DI_THREADS,
        trips: k.k.div_ceil(DI_THREADS * 8) as f64,
        reads: vec![
            (cg.div_ceil(16) * 4 * k.rows * k.k) as f64,
            (down.div_ceil(16) * w_bytes(k.n_dn, k.k, k.dn_q8)) as f64,
            (down.div_ceil(16) * w_bytes(k.n_inj, k.k, k.inj_q8)) as f64,
        ],
        written: (4 * k.rows * cols) as f64,
        flight: 512.0,
        group_bytes: di_smem(k.rows) as f64,
        ..Load::default()
    })
}

tessera_composites::want! {
    /// HyperConn down rows and inject gates of one input.
    const DOWN_INJECT = "metal_hc_down_inject" reads "hc_down_inject" {
        inputs: ["x", "down", "inject"],
        outputs: ["down", "inject"],
        values: ["down_scale", "inject_scale", "inject_gain"],
        bodies: [0x475b_f638_685d_629b],
    }
}

fn propose_down_inject(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let tessera_composites::Named {
        inputs: [x, w_dn, w_inj],
        outputs: [down, inject],
        values: [s1_dn, s1_inj, s2_inj],
        counts: [],
        taps: [],
        ..
    } = tessera_composites::Named::find(tree, at, &DOWN_INJECT)?;
    let ([rows, n_dn, k], dn_q8) = gemv_sizes(tree, x, w_dn, down)?;
    let ([_, n_inj, k_inj], inj_q8) = gemv_sizes(tree, x, w_inj, inject)?;
    if k != k_inj
        || !is_f32(tree.node(down).form)
        || !is_f32(tree.node(inject).form)
        || u32::try_from(k).is_err()
    {
        return None;
    }
    u32::try_from(n_dn.checked_add(n_inj)?).ok()?;
    let down_first = down == at;
    let (main, partner, aux) = if down_first {
        (rows * n_dn, inject, rows * n_inj)
    } else {
        (rows * n_inj, down, rows * n_dn)
    };
    let kernel = MetalHcDownInject {
        rows,
        k,
        n_dn,
        n_inj,
        s1_dn,
        s1_inj,
        s2_inj,
        dn_q8,
        inj_q8,
        down_first,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![
        Draft::new(kernel, [x, w_dn, w_inj], main).also(partner, aux),
    ])
}

fn why(_: &Tree, _: T) -> Option<String> {
    None
}
tessera_lower::rule!(
    "metal_hc_down_inject",
    propose_down_inject,
    why = why,
    lacks = LACKS
);
pub(crate) mod mhc;
