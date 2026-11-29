//! Fused intra-workgroup depth attention residual kernels on CUDA and ROCm.

use std::sync::OnceLock;
use tessera_device::{Backend, cuda_rule, f32_only, flatten_for, needs, rocm_rule};
use tessera_graph::Order;
use tessera_kernels::mean::{AttnResSpec, match_attn_res};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, GUESS, Kernel, Launch, Load, Needs, Source, Step, T, Tree, load_key};

const MAX_PREV: usize = 31;
const WIDE: usize = 4;
const THREADS: usize = 288;
const ATTN_RES: &str = include_str!("attn_res.cu");

/// Flattened CUDA source for the fused CUDA `attn_res` kernels.
pub fn attn_res_cuda_source() -> &'static str {
    static SRC: OnceLock<&'static str> = OnceLock::new();
    SRC.get_or_init(|| flatten_for(Backend::Cuda, "attn_res.kernel", ATTN_RES))
}

/// Flattened HIP source for the fused ROCm `attn_res` kernels.
pub fn attn_res_rocm_source() -> &'static str {
    static SRC: OnceLock<&'static str> = OnceLock::new();
    SRC.get_or_init(|| flatten_for(Backend::Rocm, "attn_res.kernel", ATTN_RES))
}

fn smem_bytes(queries: usize) -> usize {
    if queries == 3 { 3876 } else { 1316 }
}

fn kernel_name(cuda: bool, queries: usize) -> &'static str {
    match (cuda, queries == 3) {
        (true, true) => "attn_res_cuda_n3",
        (true, false) => "attn_res_cuda",
        (false, true) => "attn_res_rocm_n3",
        (false, false) => "attn_res_rocm",
    }
}

/// Fused depth attention residual on 32-lane CUDA or ROCm.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = kernel_name(self.cuda, self.spec.queries),
    sizes = [self.spec.outer.most(), self.spec.queries, self.spec.prev, self.spec.width],
    work = self.spec.work(),
    guess = GUESS * 0.5,
    order = Order::PerConfig,
    accepts = attn_res_accepts,
    emits = f32_only,
    needs = attn_res_needs(self),
    source = attn_res_source(self),
    launches = attn_res_launches,
    load = attn_res_load,
    load_key = load_key((self.spec.load_key(), self.cuda)),
)]
struct AttnRes {
    spec: AttnResSpec,
    cuda: bool,
}

fn attn_res_accepts(k: &AttnRes, input: usize, form: &dyn Stored) -> bool {
    k.spec.accepts(input, form)
}

fn attn_res_needs(k: &AttnRes) -> Needs {
    let backend = if k.cuda { Backend::Cuda } else { Backend::Rocm };
    needs(backend, smem_bytes(k.spec.queries), THREADS)
}

fn attn_res_source(k: &AttnRes) -> Source {
    let entry = if k.spec.queries == 3 {
        "attn_res_rocm_n3"
    } else {
        "attn_res_rocm_n1"
    };
    if k.cuda {
        Source::cuda(attn_res_cuda_source(), entry)
    } else {
        Source::rocm(attn_res_rocm_source(), entry)
    }
}

fn attn_res_launches(k: &AttnRes, step: &Step) -> Vec<Launch> {
    k.spec.launches(step, THREADS)
}

fn attn_res_load(k: &AttnRes, _: usize) -> Option<Load> {
    k.spec.load(THREADS, smem_bytes(k.spec.queries) as f64)
}

fn propose_cuda(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    Some(match_attn_res(tree, at, MAX_PREV, WIDE)?.drafts(|spec| AttnRes { spec, cuda: true }))
}

fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    Some(match_attn_res(tree, at, MAX_PREV, WIDE)?.drafts(|spec| AttnRes { spec, cuda: false }))
}

cuda_rule!("attn_res_cuda", propose_cuda);
rocm_rule!("attn_res_rocm", propose_rocm);
