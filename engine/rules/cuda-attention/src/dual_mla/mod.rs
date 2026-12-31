//! CUDA Blackwell Tensor-Core rule for MLA `Op::DualAttend` (`no_sinks`).

use crate::stage::{kept_stride, page_shift};
use crate::{
    AttendKind, LOCAL, MLA_LATENT, MLA_WIDTH, SplitReduce, cuda_entry, io_match, plain_io, split_q,
    wave_splits,
};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{Op, Order, Stage, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, Draft, Extent, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
    load_key, plan_target,
};

const DUAL_KERNEL: &str = include_str!("dual_mla.cu");
const DUAL_THREADS: usize = 256;

tessera_device::device_module!(dual_mla_source = Cuda("dual_mla.cu", DUAL_KERNEL, LOCAL));

tessera_lower::knob_table! {
    kernel "fast_dual_mla" as DualMlaTune;
    splits, knob 1..=32, unset;
    split_cap = 32, knob 1..=32;
    split_cap = 24, chip "sm_121";
    split_wave = 96, knob 1..=512;
    split_wave = 376, rows 1..=32, chip "sm_120";
    split_wave = 256, chip "sm_89";
    split_min_keys = 128, knob 0..=4096;
    min_blocks, knob 1..=16, unset;
    reduce_min_blocks = 8, knob 1..=16;
    reduce_threads = 128, knob 32..=1024;
    fp8_db = 1, knob 0..=1;
    kv_l1 = 1, knob 0..=1;
    kv_l1 = 0, chip "sm_89";
}

/// Split-K Blackwell MLA dual-bank attention kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_dual_mla",
    sizes = [self.rows, self.heads, self.window + self.topk, self.splits],
    work = self.rows * self.heads * (self.window + self.topk) * MLA_WIDTH,
    accepts = dual_accepts,
    emits = dual_emits,
    needs = dual_needs(self),
    order = Order::PerConfig,
    source = dual_source(self),
    launches = dual_launches,
    load = dual_load,
    load_key = load_key((
        (self.rows, self.seqs, self.keys, self.heads, self.window, self.id_stride, self.topk, self.splits),
        (self.swa_mode, self.swa_stride, self.swa_kept.name(), self.swa_sparse),
        (self.comp_ctx, self.comp_kept.name(), self.comp_sparse, self.kv_form.name()),
        (self.entry, self.x_bf16, self.y_bf16, self.fp8_db, self.kv_l1, self.min_blocks, self.q_split, self.rot_q, self.rot_out),
    )),
    unproven,
    pdl,
)]
struct DualMlaStep {
    entry: &'static str,
    rows: usize,
    seqs: usize,
    keys: Extent,
    heads: usize,
    window: usize,
    id_stride: usize,
    topk: usize,
    splits: usize,
    scale: f32,
    swa_mode: u32,
    swa_stride: usize,
    swa_kept: &'static dyn Layout,
    swa_sparse: bool,
    comp_ctx: usize,
    comp_kept: &'static dyn Layout,
    comp_sparse: bool,
    kv_form: &'static dyn Stored,
    x_bf16: bool,
    y_bf16: bool,
    fp8_db: bool,
    kv_l1: bool,
    min_blocks: Option<u32>,
    q_split: Option<(bool, bool, usize, usize)>,
    rot_q: bool,
    rot_out: bool,
}

fn dual_source(k: &DualMlaStep) -> Source {
    let defs = k
        .min_blocks
        .map(|v| ("DUAL_MIN_BLOCKS", v as usize))
        .into_iter()
        .chain(Some(("DUAL_FP8_DB", usize::from(k.fp8_db))))
        .chain(k.kv_l1.then_some(("ATTN_CP_CA", 1)))
        .chain(k.rot_q.then_some(("MLA_ROT_Q", 1)))
        .chain((k.rot_out && k.splits == 1).then_some(("MLA_ROT_OUT", 1)));
    let io = io_defs(defs, k.x_bf16, k.y_bf16 && k.splits == 1, false);
    cuda_entry(k.entry, dual_mla_source(), io)
}

fn dual_accepts(k: &DualMlaStep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.x_bf16, form),
        1 | 2 => form.name() == k.kv_form.name(),
        3..=5 => form.name() == "u32",
        6 if k.q_split.is_some() => io_match(k.x_bf16, form),
        _ => false,
    }
}

fn dual_emits(k: &DualMlaStep, form: &dyn Stored) -> bool {
    if k.splits > 1 {
        form.name() == "f32"
    } else {
        io_match(k.y_bf16, form)
    }
}

fn dual_needs(k: &DualMlaStep) -> Needs {
    let smem = if k.entry == "tessera_dual_mla_fp8_v512" && k.fp8_db {
        47_984
    } else {
        47_104
    };
    Needs {
        fp16_tile: true,
        ..needs(Backend::Cuda, smem, DUAL_THREADS)
    }
}

fn dual_load(k: &DualMlaStep, _: usize) -> Option<Load> {
    let hgroups = k.heads.div_ceil(16);
    let groups = k.rows * hgroups * k.splits;
    let seen = (k.window + k.topk.min(k.keys.most())).max(1);
    let (q_elem, y_elem) = (if k.x_bf16 { 2 } else { 4 }, if k.y_bf16 { 2 } else { 4 });
    let q_bytes = (q_elem * k.rows * k.heads * MLA_WIDTH) as f64;
    let kv_bytes = (hgroups * k.kv_form.bytes(k.rows * seen * MLA_WIDTH)) as f64;
    let out_stride = if k.splits == 1 {
        MLA_LATENT
    } else {
        k.splits * (MLA_LATENT + 4)
    };
    let out_bytes = (y_elem * k.rows * k.heads * out_stride) as f64;
    Some(Load {
        threads: groups * DUAL_THREADS,
        group: DUAL_THREADS,
        trips: seen.div_ceil(32 * k.splits) as f64,
        reads: vec![kv_bytes, q_bytes],
        written: out_bytes,
        flight: 1024.0,
        ..Load::default()
    })
}

fn kept_arg(
    step: &Step,
    kept: &'static dyn Layout,
    sparse: bool,
    stride: usize,
    paged: bool,
) -> (Arg, usize, usize) {
    if !paged {
        return (step.read(3), stride, 0);
    }
    let pt = step.kept_for(kept, !sparse).unwrap_or_else(|| step.read(3));
    let param = kept_stride(kept, stride).map_or(stride, |(s, _)| s);
    (pt, param, page_shift(kept))
}

fn dual_launches(k: &DualMlaStep, step: &Step) -> Vec<Launch> {
    let hgroups = k.heads.div_ceil(16);
    let shape = Shape::Grid {
        across: k.splits,
        down: k.rows * hgroups,
        threads: DUAL_THREADS,
    };
    let (swa_pt, swa_param, swa_sh) = kept_arg(
        step,
        k.swa_kept,
        k.swa_sparse,
        k.swa_stride,
        k.swa_mode == 2,
    );
    let (comp_pt, comp_param, comp_sh) =
        kept_arg(step, k.comp_kept, k.comp_sparse, k.comp_ctx, true);
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.out(),
        Arg::value(&k.scale),
        Arg::count(k.rows),
        Arg::count(k.seqs),
        Arg::size(k.keys),
        Arg::count(k.heads),
        Arg::count(k.window),
        Arg::count(k.id_stride),
        Arg::count(k.topk),
        Arg::count(k.splits),
        Arg::count(k.swa_mode as usize),
        Arg::count(swa_param),
        Arg::count(swa_sh),
        swa_pt,
        Arg::count(comp_param),
        Arg::count(comp_sh),
        comp_pt,
        Arg::KeptHost(step.reads[2]),
    ];
    split_q::push_args(
        &mut args, k.rows, k.heads, MLA_WIDTH, k.q_split, false, step,
    );
    vec![Launch { args, shape }]
}

fn slice_dual(tree: &Tree, at: T) -> Option<(T, bool)> {
    const WHT128: Term = Term::Stage(Stage::Hadamard { block: 128 });
    let (sl, rot_out) = if tree.node(at).term == WHT128 {
        let inner = tree.node(at).args[0];
        if tree.root(inner) {
            return None;
        }
        (inner, true)
    } else {
        (at, false)
    };
    if tree.node(sl).shape.last() != Some(&MLA_LATENT) {
        return None;
    }
    let Term::Op(Op::View(View::Slice { axis: 2, start, .. })) = &tree.node(sl).term else {
        return None;
    };
    if start.value(&tree.g.dims, &|d| tree.size(d)) != Some(0) {
        return None;
    }
    let inner = tree.node(sl).args[0];
    (!tree.root(inner) && matches!(tree.node(inner).term, Term::Op(Op::DualAttend(_))))
        .then_some((inner, rot_out))
}

fn check_dual_mla(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let (da_t, rot_out) = slice_dual(tree, at)?;
    let node = tree.node(da_t);
    let Term::Op(Op::DualAttend(cfg)) = &node.term else {
        return None;
    };
    if !cfg.ragged || !cfg.no_sinks || cfg.ratio != 1 {
        return None;
    }
    let [q_raw, swa, comp, ids, slots, positions] = [
        node.args[0],
        node.args[1],
        node.args[2],
        node.args[3],
        node.args[4],
        node.args[5],
    ];
    let &[rows, heads, width] = &tree.node(q_raw).shape[..] else {
        return None;
    };
    if rows == 0 || width != MLA_WIDTH {
        return None;
    }
    let (q, q_split, rot_q) = split_q::peel(tree, q_raw, rows, heads, true);
    if !plain_io(tree.node(q).form) || !plain_io(tree.node(at).form) {
        return Some(Err("fast_dual_mla requires f32 or bf16 io".into()));
    }
    let sn = tree.node(swa);
    let &[seqs, _, 1, swa_w] = &sn.shape[..] else {
        return None;
    };
    let Term::Op(Op::Append(swa_i)) = sn.term else {
        return None;
    };
    let (_, swa_kept, swa_stride) = tree.kept_layout(swa_i)?;
    let swa_mode = match swa_kept.name() {
        "ring" | "dense" => 0,
        "interleaved" => 1,
        "paged" | "paged16" => 2,
        other => return Some(Err(format!("fast_dual_mla swa layout {other}"))),
    };
    let cn = tree.node(comp);
    let &[_, _, 1, comp_w] = &cn.shape[..] else {
        return None;
    };
    let Term::Op(Op::Append(comp_i)) = cn.term else {
        return None;
    };
    let (_, comp_kept, comp_ctx) = tree.kept_layout(comp_i)?;
    if !matches!(comp_kept.name(), "dense" | "paged" | "paged16") {
        return Some(Err(format!(
            "fast_dual_mla comp layout {}",
            comp_kept.name()
        )));
    }
    if swa_w != MLA_WIDTH || comp_w != MLA_WIDTH {
        return None;
    }
    let kv_form = sn.form;
    if cn.form.name() != kv_form.name() {
        return Some(Err("fast_dual_mla swa and comp kv forms differ".into()));
    }
    let entry = match kv_form.name() {
        "fp8" => "tessera_dual_mla_fp8_v512",
        "int4" => "tessera_dual_mla_int4_v512",
        "bf16" => "tessera_dual_mla_bf16_v512",
        other => return Some(Err(format!("fast_dual_mla unsupported kv form {other}"))),
    };
    let id_stride = *tree.node(ids).shape.last()?;
    let topk = if cfg.topk > 0 {
        (cfg.topk as usize).min(id_stride)
    } else {
        id_stride
    };
    let tune = DualMlaTune::at(&tree.knobs, plan_target(tree, rows));
    let hgroups = heads.div_ceil(16);
    let seen = (cfg.window as usize + topk.min(cn.extents[1].most())).max(1);
    let splits = if let Some(s) = tune.splits() {
        s.max(1)
    } else {
        wave_splits(
            rows * hgroups,
            seen,
            tune.split_wave(),
            tune.split_cap(),
            tune.split_min_keys(),
        )
    };
    let mut reads = vec![
        Read::Node(q),
        Read::Node(swa),
        Read::Node(comp),
        Read::Node(ids),
        Read::Node(slots),
        Read::Node(positions),
    ];
    split_q::push_read(&mut reads, q_split.map(|(r, ..)| r));
    let x_bf16 = tree.node(q).form.name() == "bf16";
    let y_bf16 = tree.node(at).form.name() == "bf16";
    let kernel = DualMlaStep {
        entry,
        rows,
        seqs,
        keys: cn.extents[1],
        heads,
        window: cfg.window as usize,
        id_stride,
        topk,
        splits,
        scale: cfg.scale,
        swa_mode,
        swa_stride,
        swa_kept,
        swa_sparse: tree.is_sparse_kept(swa_i),
        comp_ctx,
        comp_kept,
        comp_sparse: tree.is_sparse_kept(comp_i),
        kv_form,
        x_bf16,
        y_bf16,
        fp8_db: tune.fp8_db() != 0 && entry == "tessera_dual_mla_fp8_v512",
        kv_l1: tune.kv_l1() != 0,
        min_blocks: tune.min_blocks().map(|v| v as u32),
        q_split: q_split.map(|(_, ns, rs, rw, ro)| (ns, rs, rw, ro)),
        rot_q,
        rot_out,
    };
    let out_len = rows * heads * MLA_LATENT;
    if splits == 1 {
        return Some(Ok(vec![Draft::new(kernel, reads, out_len)]));
    }
    let part_len = rows * heads * splits * (MLA_LATENT + 4);
    let reduce = SplitReduce {
        kind: AttendKind::Mla,
        lists: rows * heads,
        splits,
        out_width: MLA_LATENT,
        threads: tune.reduce_threads(),
        min_blocks: Some(tune.reduce_min_blocks() as u32),
        y_bf16,
        rot_out,
    };
    Some(Ok(vec![
        Draft::new(kernel, reads, part_len),
        Draft::new(reduce, [Read::Draft(0)], out_len),
    ]))
}

cuda_rule!("fast_dual_mla", check = check_dual_mla);
