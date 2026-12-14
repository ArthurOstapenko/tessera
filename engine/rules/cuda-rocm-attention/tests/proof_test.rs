//! Plan and assembly records of fixed attention sites.
use std::fmt::Write;
use tessera_attention as _;
use tessera_cuda_rocm_attention as _;
use tessera_kernels as _;
mod common;
use common::{RaggedCase as Case, kept_graph_seqs as kept, ragged_graph, test_platform};
use tessera_gpukit::backend::Backend::{Cuda, Rocm};
use tessera_graph::{DimName::Context, DimName::Rows, Graph, Mask::Back, Mask::Causal};
use tessera_lower::form::{BF16_FORM, FP8_FORM};
use tessera_lower::{Compute, Device, Pins, Settings, lower};
use tessera_run::kernel_text;
use tessera_testkit::tools::{entry_asm, proof_backends, proof_sites};

const GPUS: [&str; 5] = ["sm_80", "sm_90", "sm_120", "gfx1151", "gfx1201"];

/// Rule, entry, launches and assembly of each step.
fn record(arch: &str, g: &Graph, sizes: [u64; 2], c: Compute, pins: &Pins) -> String {
    let cuda = arch.starts_with("sm_");
    let (backend, kib) = if cuda { (Cuda, 96) } else { (Rocm, 64) };
    let platform = test_platform(backend.name(), arch, kib << 10);
    let dev = Device::guess(&Settings::default()).on(platform);
    let dev = dev.with_compute(c).pinned(pins.clone());
    let plan = lower(g, 0, &[(Context, sizes[0]), (Rows, sizes[1])], &dev).unwrap();
    let asm = proof_backends().iter().any(|b| b == backend.name());
    let mut out = String::new();
    for (i, s) in plan.steps.iter().enumerate() {
        let entry = s.kernel.entry();
        writeln!(out, "{i} {} {} {entry}", s.rule, s.kernel.name()).unwrap();
        writeln!(out, "{:?}", s.launches()).unwrap();
        if asm {
            out += &entry_asm(backend.name(), arch, &kernel_text(s, backend, &[]), &entry);
        }
    }
    out
}

/// Site records: name, graph, sizes, compute, KV pins.
macro_rules! sites {
    ($gpu:ident; $($name:ident: $g:expr, $n:expr, $c:expr, $p:expr;)*) => {
        vec![$((format!("{}_{}", $gpu, stringify!($name)), record($gpu, &$g, $n, $c, &$p)),)*]
    };
}

/// Fixed sites on CUDA and ROCm targets, compared by `TESSERA_PROOF`.
#[test]
fn attention_sites() {
    let rag = |c, m, f| ragged_graph(Case(2, c, 24, 8, 128, m, 2, 1024, f), false, 512);
    let (ex, bf, f32) = (Compute::Exact, Compute::Bf16, Pins::default());
    let (fp8, bf16) = (f32.clone().kept(FP8_FORM), f32.clone().kept(BF16_FORM));
    proof_sites(&GPUS, |gpu| {
        sites! { gpu;
            decode: rag(128, Causal, true), [64, 1], ex, f32;
            split: rag(2048, Back(1023), true), [1024, 1], ex, f32;
            verify: kept(2, Back(63), 512, 16, 128, false), [512, 8], ex, f32;
            verify_tc: kept(2, Back(63), 512, 16, 128, false), [512, 8], bf, fp8;
            flash: rag(8192, Causal, false), [8192, 64], ex, f32;
            flash_bf16: kept(2, Back(127), 256, 256, 128, true), [256, 128], ex, bf16;
            flash_256: kept(2, Causal, 256, 256, 256, true), [256, 128], bf, fp8;
        }
    });
}
