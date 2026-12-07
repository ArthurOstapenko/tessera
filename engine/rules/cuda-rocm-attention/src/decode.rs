//! GQA-shared split-K decode attention with sinks and bias.

use crate::{GateSpec, peel_gate_arm, unwrap_gated};
use tessera_device::{Backend, cuda_prefixed, cuda_rule, f32_only, needs, rocm_rule};
use tessera_graph::{DimName, Op, Order};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, kv_read};
use tessera_lower::kept::{Dense, Layout};
use tessera_lower::{
    Arg, Compute, Draft, Extent, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T,
    Term, Tree, load_key, sites,
};

const KERNEL: &str = include_str!("decode.cu");
const WARPS: usize = 4;
const THREADS: usize = WARPS * 32;
const REL_DIM: usize = 16;
const GRP_THREADS: usize = 128;
const GRP_BQ: usize = 64;
const GRP_BR: usize = 8;
const LONG_VERIFY_SEEN: usize = 512;
const TC_BK: usize = 32;
const TC_VERIFY_SMEM: usize = 24_704;

fn tc_verify_ok(m: &RaggedMeta) -> bool {
    m.width == 128 && m.kv_form.name() == "fp8" && m.heads / m.kv_heads <= 32
}

fn tc_row_step(gqa: usize) -> usize {
    (32 / gqa.next_power_of_two()).clamp(1, 8)
}

/// Key rows per ROCm WMMA tile at head `width`.
pub(crate) fn rocm_bk(width: usize, rdna4: bool) -> usize {
    if !rdna4 && width >= 256 { 16 } else { 32 }
}

/// Plan-scoped knob lookup target for ragged attention rules.
pub use tessera_lower::plan_target as decode_target;

/// First row count that leaves decode for ragged prefill.
pub(crate) fn decode_row_cap(tree: &Tree, m: &RaggedMeta, cuda: bool, bf16: bool) -> usize {
    let target = decode_target(tree, m.rows.most());
    let (long_keys, grp_max_rows, max_rows, long_verify_seen) = if cuda {
        let tune = CudaTune::at(&tree.knobs, target);
        (
            tune.long_keys(),
            tune.grp_max_rows(),
            tune.max_rows(),
            tune.long_verify_seen(),
        )
    } else {
        let tune = RocmTune::at(&tree.knobs, target);
        (
            0,
            tune.grp_max_rows(),
            tune.max_rows(),
            tune.long_verify_seen(),
        )
    };
    if cuda && (m.keys.most() <= long_keys || slot_decode(tree, m)) {
        65
    } else if ((cuda && bf16 && tc_verify_ok(m)) || (!cuda && grp_entry(m).is_some()))
        && m.seen() > long_verify_seen
    {
        grp_max_rows
    } else {
        max_rows
    }
}

/// Whether scalar decode keeps long launches with few slot rows.
fn slot_decode(tree: &Tree, m: &RaggedMeta) -> bool {
    let tune = CudaTune::at(&tree.knobs, decode_target(tree, m.rows.most()));
    // Only where scalar decode alone can take the launch.
    let decodes = !m.x_bf16 && !m.y_bf16 && !uses_fast_gqa(m) && !tc_verify_ok(m);
    let entry = decode_entry(m.width, m.kv_form.name(), true).is_some();
    let dense = m.kept.page().is_none();
    // Wider heads keep the flash or listed route.
    let narrow = m.width <= 128;
    // At most 32 splits of `split_keys` keys each.
    let short = m.seen() <= 32 * tune.split_keys();
    let few = m.slot_rows() <= tune.slot_rows();
    decodes && entry && dense && narrow && short && few
}

/// WMMA verify entry for f32, bf16, fp8, or int4_g32 KV.
fn grp_entry(m: &RaggedMeta) -> Option<&'static str> {
    match (m.width, m.kv_form.name()) {
        (64, "f32") => Some("rocm_dec_grp_64_f32"),
        (64, "bf16") => Some("rocm_dec_grp_64_bf16"),
        (64, "fp8") => Some("rocm_dec_grp_64_fp8"),
        (64, "int4_g32") => Some("rocm_dec_grp_64_int4"),
        (128, "f32") => Some("rocm_dec_grp_128_f32"),
        (128, "bf16") => Some("rocm_dec_grp_128_bf16"),
        (128, "fp8") => Some("rocm_dec_grp_128_fp8"),
        (128, "int4_g32") => Some("rocm_dec_grp_128_int4"),
        (256, "f32") => Some("rocm_dec_grp_256_f32"),
        (256, "bf16") => Some("rocm_dec_grp_256_bf16"),
        (256, "fp8") => Some("rocm_dec_grp_256_fp8"),
        (256, "int4_g32") => Some("rocm_dec_grp_256_int4"),
        _ => None,
    }
}

tessera_registry::knob_table! {
    kernel "cuda_decode_sunk" as CudaTune;
    splits, knob 1..=32, dynamic;
    slot_rows = 1, knob 0..=64;
    max_rows = 16, knob 1..=65;
    grp_max_rows = 33, knob 1..=65;
    long_keys = 4096, knob 0..=65536;
    split_keys = 1024, knob 64..=8192;
    long_verify_seen = LONG_VERIFY_SEEN, knob 64..=8192;
    min_blocks, knob 1..=4, unset;
    tc_min_blocks, knob 1..=4, unset;
}

fn rocm_waves_cap(chip: &str) -> usize {
    if matches!(chip, "gfx1100" | "gfx1151") {
        3
    } else {
        2
    }
}

tessera_registry::knob_table! {
    kernel "rocm_decode_sunk" as RocmTune;
    splits, knob 1..=64, dynamic;
    max_rows = 16, knob 1..=65;
    grp_max_rows = 33, knob 1..=65;
    long_verify_seen = LONG_VERIFY_SEEN, knob 64..=8192;
    waves_per_eu, knob 1..=3, unset;
}

tessera_device::device_module!(
    pub cuda_decode_source,
    cuda_decode_source_with = Cuda("decode.kernel", KERNEL, crate::LOCAL)
);
tessera_device::device_module!(pub rocm_decode_source = Rocm("decode.kernel", KERNEL, crate::LOCAL));

fn decode_entry(width: usize, kv_form: &str, verify: bool) -> Option<&'static str> {
    match (verify, width, kv_form) {
        (false, 64, "f32") => Some("rocm_dec_sunk_64_f32"),
        (false, 64, "bf16") => Some("rocm_dec_sunk_64_bf16"),
        (false, 64, "fp8") => Some("rocm_dec_sunk_64_fp8"),
        (false, 64, "int4_g32") => Some("rocm_dec_sunk_64_int4"),
        (false, 128, "f32") => Some("rocm_dec_sunk_128_f32"),
        (false, 128, "bf16") => Some("rocm_dec_sunk_128_bf16"),
        (false, 128, "fp8") => Some("rocm_dec_sunk_128_fp8"),
        (false, 128, "int4_g32") => Some("rocm_dec_sunk_128_int4"),
        (false, 256, "f32") => Some("rocm_dec_sunk_256_f32"),
        (false, 256, "bf16") => Some("rocm_dec_sunk_256_bf16"),
        (false, 256, "fp8") => Some("rocm_dec_sunk_256_fp8"),
        (false, 256, "int4_g32") => Some("rocm_dec_sunk_256_int4"),
        (true, 64, "f32") => Some("rocm_dec_verify_64_f32"),
        (true, 64, "bf16") => Some("rocm_dec_verify_64_bf16"),
        (true, 64, "fp8") => Some("rocm_dec_verify_64_fp8"),
        (true, 64, "int4_g32") => Some("rocm_dec_verify_64_int4"),
        (true, 128, "f32") => Some("rocm_dec_verify_128_f32"),
        (true, 128, "bf16") => Some("rocm_dec_verify_128_bf16"),
        (true, 128, "fp8") => Some("rocm_dec_verify_128_fp8"),
        (true, 128, "int4_g32") => Some("rocm_dec_verify_128_int4"),
        (true, 256, "f32") => Some("rocm_dec_verify_256_f32"),
        (true, 256, "bf16") => Some("rocm_dec_verify_256_bf16"),
        (true, 256, "fp8") => Some("rocm_dec_verify_256_fp8"),
        (true, 256, "int4_g32") => Some("rocm_dec_verify_256_int4"),
        _ => None,
    }
}

pub(crate) fn kept_mode(
    layout: &'static dyn Layout,
    context: usize,
) -> Option<(usize, usize, usize, usize)> {
    if let Some(page) = layout.page() {
        if !page.is_power_of_two() {
            return None;
        }
        Some((
            2,
            context.div_ceil(page),
            page.trailing_zeros() as usize,
            page - 1,
        ))
    } else if layout.name() == "dense" {
        Some((0, context, 0, 0))
    } else if layout.name() == "ring" {
        Some((1, context, 0, 0))
    } else {
        None
    }
}

fn pick_splits(
    rows: usize,
    kv_heads: usize,
    seen: usize,
    cuda: bool,
    rdna4: bool,
    path: Path,
) -> usize {
    if seen < 256 {
        return 1;
    }
    let (goal, max_cap) = if cuda {
        (if seen >= 2048 { 192usize } else { 128usize }, 32usize)
    } else if rdna4 && path == Path::Single && seen >= 8192 {
        // Higher split target for single-row long decode on RDNA4.
        (256usize, 64usize)
    } else if path == Path::Single && seen >= 2048 {
        (128usize, 32usize)
    } else if seen >= 2048 {
        (128usize, 16usize)
    } else {
        (80usize, 16usize)
    };
    let cap = (seen / 64).clamp(1, max_cap);
    goal.div_ceil((rows * kv_heads).max(1)).clamp(1, cap)
}

/// Shared ragged attention metadata for ROCm decode and prefill.
#[derive(Clone, Copy, Debug)]
pub struct RaggedMeta {
    pub rows: Extent,
    pub keys: Extent,
    /// Slots the rows span, at most `rows`.
    pub segments: usize,
    pub context: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub width: usize,
    pub scale: f32,
    pub window: (usize, usize),
    pub sink_mode: usize,
    pub rel_win: usize,
    pub rel_mode: u32,
    pub kept: &'static dyn Layout,
    pub kv_form: &'static dyn Stored,
    pub x_bf16: bool,
    pub y_bf16: bool,
    pub picks: usize,
    pub is_index: bool,
    pub rdna4: bool,
}

impl RaggedMeta {
    /// Rows per slot, rounded up.
    pub(crate) fn slot_rows(&self) -> usize {
        self.rows.most().div_ceil(self.segments)
    }

    pub fn seen(&self) -> usize {
        let span = self
            .window
            .0
            .saturating_add(self.window.1)
            .saturating_add(1);
        let base = self.keys.most().min(span);
        let capped = if self.picks > 0 {
            base.min(self.picks)
        } else {
            base
        };
        capped.max(1)
    }

    pub fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        match input {
            0 => {
                form.name()
                    == if self.x_bf16 {
                        BF16_FORM.name()
                    } else {
                        F32_FORM.name()
                    }
            }
            1 | 2 => form.name() == self.kv_form.name(),
            3 | 4 => form.name() == "u32",
            5 => self.sink_mode == 0 || form.name() == F32_FORM.name(),
            6 => {
                if self.picks > 0 {
                    form.name() == "u32"
                } else {
                    self.rel_win == 0 || form.name() == F32_FORM.name()
                }
            }
            7 => match self.rel_mode {
                1 => form.name() == BF16_FORM.name(),
                2 => form.name() == F32_FORM.name(),
                _ => true,
            },
            _ => false,
        }
    }

    /// Buffer arguments `0..10` including optional page table and output.
    pub(crate) fn buffer_args(&self, step: &Step) -> Vec<Arg> {
        let page_table = step
            .kept_for(self.kept, self.is_index)
            .unwrap_or_else(|| step.read(3));
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(4),
            step.read(5),
            step.read(6),
            step.read(7),
            page_table,
            step.out(),
        ]
    }
}

/// Peels unshared `rel = r @ rel_proj` into attention.
fn peel_rel(tree: &Tree, lists: usize, rel_win: usize, rel: T) -> Option<(T, T, u32)> {
    if rel_win == 0 || tree.root(rel) {
        return None;
    }
    let m = tree.site::<sites::Matmul>(rel)?;
    if m.picked.is_some()
        || m.k != REL_DIM
        || m.n != rel_win
        || m.m != lists
        || tree.node(m.x).form.name() != F32_FORM.name()
    {
        return None;
    }
    let mode = match m.form.name() {
        "bf16" => 1,
        "f32" => 2,
        _ => return None,
    };
    Some((m.x, m.w, mode))
}

/// Parses a ragged unpicked `Op::Attend` node (f32 I/O).
pub(crate) fn parse_ragged(tree: &Tree, at: T) -> Option<Result<(RaggedMeta, [T; 8]), String>> {
    parse_ragged_with(tree, at, false, false)
}

/// Parses a ragged `Op::Attend` node with optional BF16 I/O.
pub(crate) fn parse_ragged_io(
    tree: &Tree,
    at: T,
    allow_bf16: bool,
) -> Option<Result<(RaggedMeta, [T; 8]), String>> {
    parse_ragged_with(tree, at, allow_bf16, false)
}

/// Resolves kept KV layout, context capacity, and index-pool flag.
pub(crate) fn kv_kept_layout(
    tree: &Tree,
    k: T,
    v: T,
    most: usize,
    plain_is_index: bool,
) -> Result<(&'static dyn Layout, usize, bool), String> {
    match (&tree.node(k).term, &tree.node(v).term) {
        (Term::Op(Op::Append(ki)), Term::Op(Op::Append(vi))) => {
            let Some((_, layout, ctx)) = tree.kept_layout(*ki) else {
                return Err("missing k kept layout".into());
            };
            let Some((_, vlayout, vctx)) = tree.kept_layout(*vi) else {
                return Err("missing v kept layout".into());
            };
            if vlayout != layout || vctx != ctx {
                return Err("mismatched k/v kept layout".into());
            }
            let k_sparse = tree.is_sparse_kept(*ki);
            let v_sparse = tree.is_sparse_kept(*vi);
            if k_sparse != v_sparse {
                return Err("mixed sparse/index k/v page pool".into());
            }
            Ok((layout, ctx, !k_sparse))
        }
        (Term::Op(Op::Append(_)), _) | (_, Term::Op(Op::Append(_))) => {
            Err("mixed kept and plain k/v".into())
        }
        _ => Ok((&Dense, most, plain_is_index)),
    }
}

pub fn parse_ragged_with(
    tree: &Tree,
    at: T,
    allow_bf16: bool,
    allow_picked: bool,
) -> Option<Result<(RaggedMeta, [T; 8]), String>> {
    let node = tree.node(at);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    if !a.ragged || (a.picked && (!allow_picked || a.rel_bias)) {
        return None;
    }
    let [q, k, v, slots, positions] = node.args[..5] else {
        return None;
    };
    let &[rows_n, heads, width] = &tree.node(q).shape[..] else {
        return None;
    };
    let &[_, most, kv_heads, kw] = &tree.node(k).shape[..] else {
        return None;
    };
    if kw != width || tree.node(v).shape.last() != Some(&width) {
        return Some(Err("mismatched q/k/v head width".into()));
    }
    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Some(Err("invalid gqa head counts".into()));
    }
    let qf = tree.node(q).form.name();
    let yf = node.form.name();
    let io_ok = |f: &str| f == "f32" || (allow_bf16 && f == "bf16");
    if !io_ok(qf) || !io_ok(yf) {
        return Some(Err("rocm attention requires f32 q and output".into()));
    }
    let x_bf16 = qf == "bf16";
    let y_bf16 = yf == "bf16";
    let k_form = kv_read(tree.node(k).form);
    let v_form = kv_read(tree.node(v).form);
    if k_form.name() != v_form.name() {
        return Some(Err("mismatched k/v forms".into()));
    }
    let (kept, context, is_index) = match kv_kept_layout(tree, k, v, most, false) {
        Ok(ok) => ok,
        Err(e) => return Some(Err(e)),
    };
    if kept_mode(kept, context).is_none() {
        return Some(Err(format!("unsupported kept layout {}", kept.name())));
    }
    let sinks = a.sinks_arg().map_or(q, |i| node.args[i]);
    let sink_mode = match a.sinks {
        false => 0,
        true => 1 + usize::from(tree.node(sinks).shape.len() > 1),
    };
    let (rel_a, rel_b, rel_win, rel_mode, picks) = if a.picked {
        let ids = node.args[a.ids_arg()?];
        let id_node = tree.node(ids);
        if id_node.form.name() != "u32" {
            return Some(Err("picked ids require u32".into()));
        }
        let &[id_rows, picks] = &id_node.shape[..] else {
            return None;
        };
        if id_rows != rows_n || picks == 0 {
            return None;
        }
        (ids, ids, 0, 0, picks)
    } else {
        let rel = a.rel_bias_arg().map_or(q, |i| node.args[i]);
        let rel_win = match a.rel_bias {
            false => 0,
            true => *tree.node(rel).shape.last()?,
        };
        let (ra, rb, rm) = match peel_rel(tree, rows_n * heads, rel_win, rel) {
            Some((ra, rb, mode)) => (ra, rb, mode),
            None => (rel, rel, 0),
        };
        (ra, rb, rel_win, rm, 0)
    };
    let rows = tree.node(q).extents[0];
    // Slots the rows span: one if the launch names none.
    let segments = tree
        .size(DimName::Segments)
        .map_or(1, |n| n as usize)
        .clamp(1, rows.most().max(1));
    let meta = RaggedMeta {
        rows,
        keys: tree.node(k).extents[1],
        segments,
        context,
        heads,
        kv_heads,
        width,
        scale: a.scale,
        window: a.mask.window(most),
        sink_mode,
        rel_win,
        rel_mode,
        kept,
        kv_form: k_form,
        x_bf16,
        y_bf16,
        picks,
        is_index,
        rdna4: tree.chip.starts_with("gfx12"),
    };
    Some(Ok((meta, [q, k, v, slots, positions, sinks, rel_a, rel_b])))
}

#[derive(Clone, Copy, Debug)]
struct DecodeSpec {
    m: RaggedMeta,
    splits: usize,
    entry: &'static str,
    cuda: bool,
    path: Path,
    bound: Option<usize>,
    gate: GateSpec,
}

/// Rows per block: one, four, or matrix-unit tiles.
#[derive(Clone, Copy, Debug, Hash, PartialEq)]
enum Path {
    Single,
    Verify,
    Grouped,
    VerifyTc,
}

impl DecodeSpec {
    fn row_groups(&self, rows: usize) -> usize {
        match self.path {
            Path::Single => rows,
            Path::Verify => rows.div_ceil(WARPS),
            Path::Grouped => rows.div_ceil(GRP_BR),
            Path::VerifyTc => rows.div_ceil(tc_row_step(self.m.heads / self.m.kv_heads)),
        }
    }

    fn threads(&self) -> usize {
        if self.path == Path::Grouped {
            GRP_THREADS
        } else {
            THREADS
        }
    }

    fn smem(&self) -> usize {
        let w = self.m.width;
        match self.path {
            Path::Single => 4 * (WARPS * w + 2 * WARPS),
            Path::Verify => 4 * (2 * WARPS * w + 2 * WARPS),
            Path::Grouped => {
                let bk = rocm_bk(w, self.m.rdna4);
                let stage = (2 * bk * (w + 8)).max(2 * w * bk).max(4 * 16 * bk * 4);
                2 * GRP_BQ * (w + 8) + stage
            }
            Path::VerifyTc => TC_VERIFY_SMEM,
        }
    }

    fn backend(&self) -> Backend {
        if self.cuda {
            Backend::Cuda
        } else {
            Backend::Rocm
        }
    }

    fn decode_source(&self) -> Source {
        if self.cuda {
            let name = if self.path == Path::VerifyTc {
                "DEC_TC_MIN_BLOCKS"
            } else {
                "DEC_CUDA_MIN_BLOCKS"
            };
            cuda_decode_source_with(self.entry, self.bound.map(|v| (name, v)))
        } else {
            let defs = self.bound.map(|v| ("DEC_ROCM_WAVES", v));
            Source::rocm(cuda_prefixed(rocm_decode_source(), defs), self.entry)
        }
    }

    fn merge_source(&self) -> Source {
        if self.cuda {
            Source::cuda(cuda_decode_source(), "rocm_dec_merge")
        } else {
            Source::rocm(rocm_decode_source(), "rocm_dec_merge")
        }
    }

    fn decode_name(&self) -> &'static str {
        match (self.cuda, self.splits == 1) {
            (true, true) => "cuda_decode_sunk",
            (true, false) => "cuda_decode_split",
            (false, true) => "rocm_decode_sunk",
            (false, false) => "rocm_decode_split",
        }
    }

    fn merge_name(&self) -> &'static str {
        if self.cuda {
            "cuda_decode_merge"
        } else {
            "rocm_decode_merge"
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.0.decode_name(),
    sizes = [self.0.m.rows.most(), self.0.m.keys.most(), self.0.m.heads, self.0.m.width, self.0.splits],
    work = self.0.m.rows.most() * self.0.m.heads * self.0.m.seen() * self.0.m.width,
    guess = GUESS * 0.5,
    accepts = self.0.m.accepts(input, form),
    emits = f32_only,
    needs = sunk_needs(&self.0),
    order = Order::PerConfig,
    source = self.0.decode_source(),
    launches = sunk_launches,
    load = sunk_load,
    load_key = load_key((
        self.0.m.rows,
        self.0.m.keys,
        self.0.m.heads,
        self.0.m.kv_heads,
        self.0.m.width,
        self.0.m.window,
        self.0.m.picks,
        self.0.splits,
        self.0.m.kv_form.name(),
        self.0.cuda,
        self.0.m.rdna4,
        (self.0.path, self.0.bound),
    )),
)]
struct DecodeSunk(DecodeSpec);

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.0.merge_name(),
    sizes = [self.0.m.rows.most() * self.0.m.heads, self.0.m.width, self.0.splits],
    work = self.0.m.rows.most() * self.0.m.heads * self.0.m.width * self.0.splits,
    guess = GUESS * 0.5,
    accepts = merge_accepts,
    emits = f32_only,
    needs = merge_needs(&self.0),
    order = Order::PerConfig,
    source = self.0.merge_source(),
    launches = merge_launches,
    load = merge_load,
    load_key = load_key((
        self.0.m.rows,
        self.0.m.heads,
        self.0.m.width,
        self.0.splits,
        self.0.cuda,
        self.0.gate.mode,
        self.0.gate.bf16,
    )),
)]
struct DecodeMerge(DecodeSpec);

fn merge_accepts(k: &DecodeMerge, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 if k.0.m.sink_mode == 0 => true,
        2 if k.0.gate.mode > 0 => {
            form.name()
                == if k.0.gate.bf16 {
                    BF16_FORM.name()
                } else {
                    F32_FORM.name()
                }
        }
        _ => form.name() == F32_FORM.name(),
    }
}

fn sunk_needs(s: &DecodeSpec) -> Needs {
    Needs {
        tile: s.path == Path::Grouped,
        fp16_tile: s.path == Path::VerifyTc,
        ..needs(s.backend(), s.smem(), s.threads())
    }
}

fn merge_needs(s: &DecodeSpec) -> Needs {
    needs(s.backend(), 0, s.m.width)
}

fn sunk_load(k: &DecodeSunk, _: usize) -> Option<Load> {
    let s = &k.0;
    let m = &s.m;
    let rows = m.rows.most().max(1);
    let rblocks = s.row_groups(rows);
    let seen = m.seen();
    let groups = rblocks * m.kv_heads * s.splits;
    let span = match s.path {
        Path::Grouped => rocm_bk(m.width, m.rdna4),
        Path::VerifyTc => TC_BK,
        Path::Single | Path::Verify => WARPS,
    };
    let q_bytes = (4 * rows * m.heads * m.width) as f64;
    let kv_bytes = (2 * m.kv_form.bytes(rblocks * seen * m.kv_heads * m.width)) as f64;
    let out_stride = if s.splits == 1 {
        m.width
    } else {
        s.splits * (m.width + 2)
    };
    let gqa = m.heads / m.kv_heads;
    let per_group_rows = rows.div_ceil(rblocks);
    let qk_pv_ops = (4 * per_group_rows * gqa * m.width * span) as f64 / s.threads() as f64;
    let mut load = Load {
        threads: groups * s.threads(),
        group: s.threads(),
        trips: seen.div_ceil(span * s.splits).max(1) as f64,
        reads: vec![kv_bytes, q_bytes],
        written: (4 * rows * m.heads * out_stride) as f64,
        flight: 1024.0,
        group_bytes: s.smem() as f64,
        ..Load::default()
    };
    match s.path {
        Path::Grouped | Path::VerifyTc => load.trip.bf16_flops = qk_pv_ops,
        Path::Single | Path::Verify => load.trip.float = qk_pv_ops * 0.5,
    }
    Some(load)
}

fn merge_load(k: &DecodeMerge, _: usize) -> Option<Load> {
    let s = &k.0;
    let m = &s.m;
    let lists = m.rows.most().max(1) * m.heads;
    let mut reads = vec![(4 * lists * s.splits * (m.width + 2)) as f64];
    if s.gate.mode > 0 {
        reads.push((if s.gate.bf16 { 2 } else { 4 } * lists * m.width) as f64);
    }
    Some(Load {
        threads: lists * m.width,
        group: m.width,
        trips: s.splits as f64,
        reads,
        written: (4 * lists * m.width) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

/// Launch args of the sunk decode and prefill kernels.
pub fn sunk_args(m: &RaggedMeta, step: &Step, splits: Option<usize>, sink_mode: usize) -> Vec<Arg> {
    let (kmode, kparam, pshift, pmask) = kept_mode(m.kept, m.context).expect("checked kept");
    let mut args = m.buffer_args(step);
    args.extend([
        Arg::value(&m.scale),
        Arg::size(m.rows),
        Arg::size(m.keys),
        Arg::count(m.heads),
        Arg::count(m.kv_heads),
    ]);
    args.extend(splits.map(Arg::count));
    args.extend([
        Arg::count(m.window.0.min(u32::MAX as usize)),
        Arg::count(m.window.1.min(u32::MAX as usize)),
        Arg::count(sink_mode),
        Arg::count(m.rel_win),
        Arg::count(m.rel_mode as usize),
        Arg::count(kmode),
        Arg::count(kparam),
        Arg::count(pshift),
        Arg::count(pmask),
    ]);
    args
}

fn sunk_launches(k: &DecodeSunk, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let m = &s.m;
    let sink = if s.splits > 1 { 0 } else { m.sink_mode };
    let mut args = sunk_args(m, step, Some(s.splits), sink);
    args.push(Arg::count(m.picks));
    let shape = Shape::Grid {
        across: s.row_groups(m.rows.most()) * m.kv_heads * s.splits,
        down: 1,
        threads: s.threads(),
    };
    vec![Launch { args, shape }]
}

fn merge_launches(k: &DecodeMerge, step: &Step) -> Vec<Launch> {
    let (m, g) = (&k.0.m, k.0.gate);
    let lists = m.rows.times(m.heads);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(if g.mode > 0 { 2 } else { 0 }),
        step.out(),
        Arg::size(lists),
        Arg::count(m.heads),
        Arg::count(m.width),
        Arg::count(k.0.splits),
        Arg::count(m.sink_mode),
        Arg::value(&g.mode),
        Arg::count(g.stride),
        Arg::count(g.off),
        Arg::count(usize::from(g.bf16)),
    ];
    let shape = Shape::Grid {
        across: lists.most(),
        down: 1,
        threads: m.width,
    };
    vec![Launch { args, shape }]
}

fn build_decode_drafts(
    tree: &Tree,
    m: RaggedMeta,
    reads: [T; 8],
    entry: &'static str,
    cuda: bool,
    path: Path,
    gate: Option<(T, GateSpec)>,
) -> Option<Vec<Draft>> {
    let rows_n = m.rows.most();
    let mut spec = DecodeSpec {
        m,
        splits: 1,
        entry,
        cuda,
        path,
        bound: None,
        gate: gate.map_or(GateSpec::NONE, |(_, g)| g),
    };
    let rblocks = spec.row_groups(rows_n);
    let target = decode_target(tree, rows_n);
    if cuda {
        let tune = CudaTune::at(&tree.knobs, target);
        spec.bound = if path == Path::VerifyTc {
            tune.tc_min_blocks()
        } else {
            tune.min_blocks()
        };
        // Launches only `slot_decode` admits split every `split_keys` keys.
        let wide =
            path == Path::Verify && rows_n >= tune.max_rows() && m.keys.most() > tune.long_keys();
        let least = match wide {
            true => m.seen().div_ceil(tune.split_keys()).min(32),
            false => 1,
        };
        spec.splits = tune
            .splits(|| pick_splits(rblocks, m.kv_heads, m.seen(), true, false, path).max(least));
    } else {
        let tune = RocmTune::at(&tree.knobs, target);
        spec.bound = tune
            .waves_per_eu()
            .map(|v| v.min(rocm_waves_cap(&tree.chip)));
        spec.splits =
            tune.splits(|| pick_splits(rblocks, m.kv_heads, m.seen(), false, m.rdna4, path));
    }
    let splits = spec.splits;
    let lists = rows_n * m.heads;
    let out_len = lists * m.width;
    if splits == 1 {
        gate.is_none()
            .then(|| vec![Draft::new(DecodeSunk(spec), reads, out_len)])
    } else {
        let parts = lists * splits * (m.width + 2);
        let mut merge = vec![Read::Draft(0), Read::Node(reads[5])];
        if let Some((g_t, _)) = gate {
            merge.push(Read::Node(g_t));
        }
        Some(vec![
            Draft::new(DecodeSunk(spec), reads, parts),
            Draft::new(DecodeMerge(spec), merge, out_len),
        ])
    }
}

fn uses_fast_gqa(m: &RaggedMeta) -> bool {
    let gqa = m.heads / m.kv_heads;
    m.picks == 0
        && m.rel_win == 0
        && m.sink_mode <= 1
        && m.width == 128
        && gqa >= 4
        && (gqa <= 16 || gqa.is_multiple_of(16))
}

fn check_decode_for(tree: &Tree, at: T, cuda: bool) -> Option<Result<Vec<Draft>, String>> {
    let (att_at, gate_arm) = match unwrap_gated(tree, at) {
        Some((a, g)) => (a, Some(g)),
        None => (at, None),
    };
    let decline = |msg: String| gate_arm.is_none().then_some(Err(msg));
    let (m, reads) = match parse_ragged_with(tree, att_at, false, true)? {
        Ok(ok) => ok,
        Err(e) => return decline(e),
    };
    let gate = match gate_arm {
        Some(arm) => Some(peel_gate_arm(tree, arm, m.rows.most() * m.heads, m.width)?),
        None => None,
    };
    let rows_n = m.rows.most();
    let max_rows = if m.picks > 0 {
        let target = decode_target(tree, rows_n);
        if cuda {
            CudaTune::at(&tree.knobs, target).max_rows()
        } else {
            RocmTune::at(&tree.knobs, target).max_rows()
        }
    } else {
        decode_row_cap(tree, &m, cuda, false)
    };
    if rows_n == 0 || rows_n >= max_rows {
        return decline(format!("rows {rows_n} outside 1..{max_rows}"));
    }
    if cuda && uses_fast_gqa(&m) {
        return decline("handled by fast_gqa_attend".into());
    }
    let grp = grp_entry(&m).filter(|_| !cuda && m.picks == 0 && rows_n > WARPS);
    let path = match (grp, m.picks == 0 && rows_n > WARPS) {
        (Some(_), _) => Path::Grouped,
        (None, true) => Path::Verify,
        (None, false) => Path::Single,
    };
    let Some(entry) = grp.or_else(|| decode_entry(m.width, m.kv_form.name(), path == Path::Verify))
    else {
        return decline(format!(
            "unsupported width {} or kv form {}",
            m.width,
            m.kv_form.name()
        ));
    };
    Some(Ok(build_decode_drafts(
        tree, m, reads, entry, cuda, path, gate,
    )?))
}

fn check_decode_verify_tc(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let (m, reads) = match parse_ragged(tree, at)? {
        Ok(ok) => ok,
        Err(e) => return Some(Err(e)),
    };
    if tree.compute_at(at) != Compute::Bf16 {
        return Some(Err("requires bf16 compute".into()));
    }
    let rows_n = m.rows.most();
    let max_rows = decode_row_cap(tree, &m, true, true);
    if rows_n <= 1 || rows_n >= max_rows {
        return Some(Err(format!("rows {rows_n} outside 2..{max_rows}")));
    }
    if !tc_verify_ok(&m) {
        return Some(Err("requires D=128 fp8 with gqa <= 32".into()));
    }
    if uses_fast_gqa(&m) {
        return Some(Err("handled by fast_gqa_attend".into()));
    }
    Some(Ok(build_decode_drafts(
        tree,
        m,
        reads,
        "cuda_dec_verify_tc_128_fp8",
        true,
        Path::VerifyTc,
        None,
    )?))
}

fn check_decode_cuda(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_decode_for(tree, at, true)
}

fn check_decode_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_decode_for(tree, at, false)
}

cuda_rule!("cuda_decode_sunk", check = check_decode_cuda);
cuda_rule!("cuda_decode_verify_tc", check = check_decode_verify_tc);
rocm_rule!("rocm_decode_sunk", check = check_decode_rocm);
