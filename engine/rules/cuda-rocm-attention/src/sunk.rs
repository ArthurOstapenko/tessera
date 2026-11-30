//! Native CUDA and ROCm ragged prefill attention.

use crate::decode::{RaggedMeta, decode_row_cap, parse_ragged, rocm_bk, sunk_args};
use tessera_device::{Backend, ROCM_LACKS, cuda_rule, f32_only, needs, rocm_rule};
use tessera_graph::Order;
use tessera_lower::{
    Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree, load_key,
};

const CUDA_KERNEL: &str = include_str!("sunk_cuda.cu");
const ROCM_KERNEL: &str = include_str!("sunk_rocm.cu");
const WARPS: usize = 4;
const BQ: usize = WARPS * 16;
const CUDA_BK: usize = 64;
const THREADS: usize = WARPS * 32;

tessera_device::device_module!(pub cuda_sunk_source = Cuda("sunk_cuda.kernel", CUDA_KERNEL));
tessera_device::device_module!(pub rocm_sunk_source = Rocm("sunk_rocm.kernel", ROCM_KERNEL, crate::LOCAL));

fn sunk_entry(cuda: bool, width: usize, kv_form: &str) -> Option<&'static str> {
    match (cuda, width, kv_form) {
        (true, 64, "f32") => Some("cuda_flash_sunk_64_f32"),
        (true, 64, "bf16") => Some("cuda_flash_sunk_64_bf16"),
        (true, 64, "fp8") => Some("cuda_flash_sunk_64_fp8"),
        (true, 128, "f32") => Some("cuda_flash_sunk_128_f32"),
        (true, 128, "bf16") => Some("cuda_flash_sunk_128_bf16"),
        (true, 128, "fp8") => Some("cuda_flash_sunk_128_fp8"),
        (false, 64, "f32") => Some("rocm_flash_sunk_64_f32"),
        (false, 64, "bf16") => Some("rocm_flash_sunk_64_bf16"),
        (false, 64, "fp8") => Some("rocm_flash_sunk_64_fp8"),
        (false, 128, "f32") => Some("rocm_flash_sunk_128_f32"),
        (false, 128, "bf16") => Some("rocm_flash_sunk_128_bf16"),
        (false, 128, "fp8") => Some("rocm_flash_sunk_128_fp8"),
        (false, 256, "f32") => Some("rocm_flash_sunk_256_f32"),
        (false, 256, "bf16") => Some("rocm_flash_sunk_256_bf16"),
        (false, 256, "fp8") => Some("rocm_flash_sunk_256_fp8"),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
struct SunkSpec {
    m: RaggedMeta,
    entry: &'static str,
    cuda: bool,
}

impl SunkSpec {
    fn smem(&self) -> usize {
        let meta = (BQ * 4) * 4;
        if self.cuda {
            let kv = 2 * CUDA_BK * self.m.width * 2;
            let rel = (BQ + CUDA_BK) * 16 * 2;
            let krow = CUDA_BK * 4;
            let scratch = 128;
            return kv + rel + meta + krow + scratch;
        }
        let bk = rocm_bk(self.m.width);
        let q = BQ * (self.m.width + 8) * 2;
        let k_stage = (bk * (self.m.width + 8) + (BQ + bk) * 16) * 2;
        let rb_stage = (WARPS * 16 * (16 + bk)) * 4;
        let v_stage = self.m.width * bk * 2;
        let stage = k_stage.max(rb_stage).max(v_stage);
        q + stage + meta
    }

    fn name(&self) -> &'static str {
        if self.cuda {
            "flash_sunk_cuda"
        } else {
            "flash_sunk_rocm"
        }
    }

    fn source(&self) -> Source {
        if self.cuda {
            Source::cuda(cuda_sunk_source(), self.entry)
        } else {
            Source::rocm(rocm_sunk_source(), self.entry)
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.0.name(),
    sizes = [self.0.m.rows.most(), self.0.m.keys.most(), self.0.m.heads, self.0.m.width],
    work = self.0.m.rows.most() * self.0.m.heads * self.0.m.seen() * self.0.m.width,
    guess = GUESS * 0.25,
    accepts = self.0.m.accepts(input, form),
    emits = f32_only,
    needs = pf_needs(&self.0),
    order = Order::PerConfig,
    source = self.0.source(),
    launches = pf_launches,
    load = pf_load,
    load_key = load_key((
        self.0.m.rows,
        self.0.m.keys,
        self.0.m.heads,
        self.0.m.kv_heads,
        self.0.m.width,
        self.0.m.window,
        self.0.m.kv_form.name(),
        self.0.cuda,
    )),
)]
struct FlashSunk(SunkSpec);

fn pf_needs(s: &SunkSpec) -> Needs {
    if s.cuda {
        return Needs {
            bf16_tile: true,
            ..needs(Backend::Cuda, s.smem(), THREADS)
        };
    }
    Needs {
        lanes: 32,
        group_bytes: s.smem(),
        group_threads: THREADS,
        tile: true,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn pf_load(k: &FlashSunk, len: usize) -> Option<Load> {
    let m = &k.0.m;
    let rows = m.rows.most().max(1);
    let blocks = rows.div_ceil(BQ);
    let groups = blocks * m.heads;
    let seen = m.seen();
    let q_bytes = (4 * len) as f64;
    let kv_bytes = (m.kv_form.bytes(seen * m.kv_heads * m.width) * blocks) as f64;
    let mut load = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: seen.div_ceil(if k.0.cuda { CUDA_BK } else { rocm_bk(m.width) }) as f64,
        reads: vec![q_bytes, kv_bytes, kv_bytes],
        written: (4 * len) as f64,
        flight: 1024.0,
        group_bytes: k.0.smem() as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn pf_launches(k: &FlashSunk, step: &Step) -> Vec<Launch> {
    let m = &k.0.m;
    let args = sunk_args(m, step, None, m.sink_mode);
    let shape = Shape::Grid {
        across: m.rows.most().div_ceil(BQ) * m.heads,
        down: 1,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}

fn check_sunk_for(tree: &Tree, at: T, cuda: bool) -> Option<Result<Vec<Draft>, String>> {
    let (m, reads) = match parse_ragged(tree, at)? {
        Ok(ok) => ok,
        Err(e) => return Some(Err(e)),
    };
    let rows_n = m.rows.most();
    let min_rows = decode_row_cap(&m, cuda, tree.compute_at(at) == Compute::Bf16);
    if rows_n < min_rows {
        return Some(Err(format!("rows {rows_n} below {min_rows}")));
    }
    let Some(entry) = sunk_entry(cuda, m.width, m.kv_form.name()) else {
        return Some(Err(format!(
            "unsupported width {} or kv form {}",
            m.width,
            m.kv_form.name()
        )));
    };
    let spec = SunkSpec { m, entry, cuda };
    Some(Ok(vec![Draft::new(
        FlashSunk(spec),
        reads,
        rows_n * m.heads * m.width,
    )]))
}

fn check_sunk_cuda(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_sunk_for(tree, at, true)
}

fn check_sunk_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_sunk_for(tree, at, false)
}

cuda_rule!("flash_sunk_cuda", check = check_sunk_cuda);
rocm_rule!("flash_sunk_rocm", check = check_sunk_rocm);
