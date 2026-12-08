//! Native CUDA Gated DeltaNet and Mamba-2 SSM recurrence rules.

use crate::kit::{flag_bf16, flag_bytes, form_bf16, kernel_file, plan_target};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Needs, Ops, Read, Shape,
    Step, T, Tree, load_key, sites,
};

const DEC_MAX_ROWS: usize = 16;
const WY_MIN_ROWS: usize = 17;
const DEC128_SMEM: usize = 16_672;
const CHUNK128_SMEM: usize = 8_352;
const CHUNK64_SMEM: usize = 4_256;
const WY128_SMEM: usize = 99_872;

tessera_registry::knob_table! {
    kernel "cuda_delta_rows";
    dec_max_rows = DEC_MAX_ROWS, knob 0..=16;
    one_row = 1, knob 0..=1;
    wy_min_rows = WY_MIN_ROWS, knob 17..=65536;
}

tessera_registry::knob_table! {
    kernel "cuda_ssm_rows" as SsmTune;
    dec_max_rows = DEC_MAX_ROWS, knob 0..=16;
    one_row = 1, knob 0..=1;
}

kernel_file! {
    file = "delta.cu",
    rule = "cuda_delta",
    check = propose_f32,
    concrete {
        cdl_threads: CDL_THREADS = 128;
        cdl_dec_groups: CDL_DEC_GROUPS = 2, knob 1..=3;
        cdl_c128_groups: CDL_C128_GROUPS = 3, knob 1..=4;
        cdl_c64_groups: CDL_C64_GROUPS = 4, knob 1..=7;
        dwy_threads: DWY_THREADS = 512;
        dwy_groups: DWY_GROUPS = 1;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeltaMode {
    One128,
    Dec128,
    Chunk128,
    Chunk64,
    Wy128,
}

impl DeltaMode {
    fn entry(self, erase: bool, bf16: bool) -> &'static str {
        match (erase, bf16, self) {
            (true, _, Self::One128) => "cuda_delta_one128",
            (true, _, Self::Dec128) => "cuda_delta_dec128",
            (true, _, Self::Chunk128) => "cuda_delta_128",
            (true, _, Self::Chunk64) => "cuda_delta_64",
            (true, _, Self::Wy128) => "cuda_delta_wy128",
            (false, false, Self::One128) => "cuda_ssm_one128",
            (false, false, Self::Dec128) => "cuda_ssm_dec128",
            (false, false, Self::Chunk128) => "cuda_ssm_128",
            (false, false, Self::Chunk64) => "cuda_ssm_64",
            (false, true, Self::One128) => "cuda_ssm_one128_bf16",
            (false, true, Self::Dec128) => "cuda_ssm_dec128_bf16",
            (false, true, Self::Chunk128) => "cuda_ssm_128_bf16",
            (false, true, Self::Chunk64) => "cuda_ssm_64_bf16",
            (false, _, Self::Wy128) => unreachable!(),
        }
    }

    fn guess(self) -> f64 {
        match self {
            Self::Wy128 => GUESS * 0.125,
            _ => GUESS * 0.25,
        }
    }

    fn group(self) -> [usize; 2] {
        match self {
            Self::One128 | Self::Dec128 => [128, 64],
            Self::Chunk128 | Self::Chunk64 => [128, 32],
            Self::Wy128 => [512, 128],
        }
    }

    fn smem(self) -> usize {
        match self {
            Self::One128 => 0,
            Self::Dec128 => DEC128_SMEM,
            Self::Chunk128 => CHUNK128_SMEM,
            Self::Chunk64 => CHUNK64_SMEM,
            Self::Wy128 => WY128_SMEM,
        }
    }

    fn needs(self) -> Needs {
        match self {
            Self::One128 | Self::Dec128 => needs(Backend::Cuda, DEC128_SMEM, 128),
            Self::Chunk128 => needs(Backend::Cuda, CHUNK128_SMEM, 128),
            Self::Chunk64 => needs(Backend::Cuda, CHUNK64_SMEM, 128),
            Self::Wy128 => Needs {
                dynamic_shared: WY128_SMEM,
                bf16_tile: true,
                ..needs(Backend::Cuda, 0, 512)
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.erase { "cuda_delta_rows" } else { "cuda_ssm_rows" },
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * if self.erase { 4 } else { 3 },
    guess = self.mode.guess(),
    accepts = delta_accepts,
    emits = delta_emits,
    needs = self.mode.needs(),
    order = Order::PerConfig,
    source = PORT.source(self.tune, self.mode.entry(self.erase, self.io_flags != 0)),
    launches = delta_launches,
    commit = delta_commit,
    load = delta_load,
    load_key = delta_load_key(self),
    no_spare, pdl,
)]
struct CudaDelta {
    site: sites::Delta,
    keeping: Keeping,
    mode: DeltaMode,
    tune: base::Tune,
    erase: bool,
    io_flags: u8,
}

fn delta_load_key(k: &CudaDelta) -> u64 {
    let d = &k.site;
    load_key((
        k.erase,
        k.mode as u8,
        d.seqs,
        d.rows,
        d.heads,
        d.kv_heads,
        d.key_width,
        d.width,
        k.keeping as u8,
        k.io_flags,
    ))
}

fn delta_load(k: &CudaDelta, _: usize) -> Option<Load> {
    if k.erase {
        return None;
    }
    let d = &k.site;
    let [threads, cols] = k.mode.group();
    let vec = cols / 16;
    let v_tiles = d.width.div_ceil(cols);
    let rows_n = d.rows.most().max(1);
    let rows = rows_n as f64;
    let active = d.seqs.min(rows_n);
    let state_bytes = (active * d.heads * d.key_width * d.width * 4) as f64;
    let v_bytes = flag_bytes(k.io_flags, 2, rows_n * d.heads * d.width);
    let o_bytes = flag_bytes(k.io_flags, 5, rows_n * d.heads * d.width);
    let qkd_bytes = flag_bytes(k.io_flags, 0, rows_n * d.kv_heads * d.key_width)
        + flag_bytes(k.io_flags, 1, rows_n * d.kv_heads * d.key_width)
        + flag_bytes(k.io_flags, 3, rows_n * d.heads)
        + flag_bytes(k.io_flags, 4, rows_n * d.heads);
    let written = if k.keeping == Keeping::Peeks {
        o_bytes
    } else {
        state_bytes + o_bytes
    };
    let shared = if matches!(k.mode, DeltaMode::One128 | DeltaMode::Dec128) {
        2.0
    } else {
        4.0
    };
    Some(Load {
        threads: active * d.heads * v_tiles * threads,
        group: threads,
        trips: rows,
        trip: Ops {
            float: ((d.key_width / 8) * vec * 3) as f64,
            special: 1.0 / threads as f64,
            loads: 4.0,
            shared,
            held: 128.0,
            ..Ops::default()
        },
        reads: vec![state_bytes + v_bytes, qkd_bytes],
        written,
        flight: 32.0,
        group_bytes: k.mode.smem() as f64,
    })
}

fn delta_accepts(k: &CudaDelta, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => form_bf16(form) == Some(flag_bf16(k.io_flags, input as u8)),
        5 | 6 => !form.narrow(),
        _ => form.name() == "f32",
    }
}

fn delta_emits(k: &CudaDelta, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(flag_bf16(k.io_flags, 5))
}

fn delta_launches(k: &CudaDelta, step: &Step) -> Vec<Launch> {
    let site = &k.site;
    let [threads, cols] = k.mode.group();
    let rows = k.keeping.rows(site.rows);
    let store = usize::from(k.keeping != Keeping::Peeks) | (usize::from(k.io_flags) << 1);
    let blocks = site.seqs * site.heads * site.width.div_ceil(cols);
    let mut args = Vec::with_capacity(17);
    for idx in 0..8 {
        args.push(step.read(idx));
    }
    args.push(step.out());
    args.push(k.keeping.keep(step));
    args.push(Arg::value(&site.scale));
    for count in [site.seqs, site.heads, site.kv_heads, site.width] {
        args.push(Arg::count(count));
    }
    args.push(Arg::size(rows));
    args.push(Arg::count(store));
    vec![Launch {
        args,
        shape: Shape::grid((blocks, 1), threads),
    }]
}

fn delta_commit(k: &CudaDelta) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaDelta { keeping, ..*k })
}

fn check_site(
    tree: &Tree,
    at: T,
    site: sites::Delta,
    allow_bf16: bool,
) -> Option<(sites::Delta, Vec<Read>, u8)> {
    if site.vector_decay || site.width == 0 || !site.width.is_multiple_of(8) || site.kv_heads == 0 {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;
    let out_bf = form_bf16(writable(tree.node(at).form))?;
    let mut io_flags = u8::from(out_bf) << 5;
    for (i, r) in site.reads.into_iter().enumerate() {
        io_flags |= u8::from(form_bf16(tree.node(r).form)?) << i;
    }
    if !allow_bf16 && io_flags != 0 {
        return None;
    }
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    Some((site, reads, io_flags))
}

fn pick_mode(site: &sites::Delta, dec_max: usize, one_row: usize) -> Option<DeltaMode> {
    let one = one_row == 1 && site.rows.most() == 1 && dec_max >= 1;
    if dec_max > DEC_MAX_ROWS {
        return None;
    }
    match site.key_width {
        128 if one && site.width.is_multiple_of(16) => Some(DeltaMode::One128),
        128 if site.rows.most() <= dec_max && site.width.is_multiple_of(16) => {
            Some(DeltaMode::Dec128)
        }
        128 => Some(DeltaMode::Chunk128),
        64 => Some(DeltaMode::Chunk64),
        _ => None,
    }
}

fn propose_scan(tree: &Tree, at: T, port: &'static base::Port, erase: bool) -> Option<Vec<Draft>> {
    let site = if erase {
        tree.site(at)?
    } else {
        let s: sites::Ssm = tree.site(at)?;
        sites::Delta {
            scale: 1.0,
            reads: [s.reads[2], s.reads[1], s.reads[0], s.reads[3], s.reads[4]],
            state: s.state,
            seqs: s.seqs,
            rows: s.rows,
            heads: s.heads,
            kv_heads: s.groups,
            key_width: s.state_dim,
            width: s.head_dim,
            vector_decay: false,
        }
    };
    let (site, reads, io_flags) = check_site(tree, at, site, !erase)?;
    let plan = plan_target(tree, site.rows.most());
    let (dec_max, one_row) = if erase {
        let t = Tune::at(&tree.knobs, plan);
        (t.dec_max_rows(), t.one_row())
    } else {
        let t = SsmTune::at(&tree.knobs, plan);
        (t.dec_max_rows(), t.one_row())
    };
    let mode = pick_mode(&site, dec_max, one_row)?;
    let kernel = CudaDelta {
        site,
        keeping: tree.keeping(),
        mode,
        tune: port.tune(&tree.knobs, &plan),
        erase,
        io_flags,
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

fn propose_f32(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    propose_scan(tree, at, port, true).map(Ok)
}

fn propose_wy(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    let (site, reads, io_flags) = check_site(tree, at, tree.site(at)?, false)?;
    let plan = plan_target(tree, site.rows.most());
    let wy_min = Tune::at(&tree.knobs, plan).wy_min_rows();
    if site.key_width != 128 || !site.width.is_multiple_of(128) || site.rows.most() < wy_min {
        return None;
    }
    let kernel = CudaDelta {
        site,
        keeping: tree.keeping(),
        mode: DeltaMode::Wy128,
        tune: PORT.tune(&tree.knobs, &plan),
        erase: true,
        io_flags,
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

fn propose_ssm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_scan(tree, at, &PORT, false)
}

cuda_rule!("cuda_delta_wy", propose_wy);
cuda_rule!("cuda_ssm", propose_ssm);
