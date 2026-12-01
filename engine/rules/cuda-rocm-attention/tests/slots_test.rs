//! Selection of CUDA decode for long batches of distinct slots.

use tessera_attention as _;
use tessera_cuda_rocm_attention as _;

mod common;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Context, Rows, Segments};
use tessera_graph::{DType, Graph, Mask, Op};
use tessera_lower::form::{BF16_FORM, FP8_FORM, Pins, Site};
use tessera_lower::{Compute, Device, Plan, Settings, Step, lower};

/// A GB10-like integrated GPU.
fn sm_121() -> Platform {
    Platform {
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        memory: 128 << 30,
        ..common::test_platform("cuda", "sm_121", 96 * 1024)
    }
}

/// Plans `g` with `rows` rows, `segments` slots, `ctx` keys.
fn plan(g: &Graph, ctx: u64, rows: u64, segments: u64, dev: &Device) -> Plan {
    let sizes = [(Context, ctx), (Rows, rows), (Segments, segments)];
    lower(g, 0, &sizes, dev).unwrap()
}

fn step<'a>(p: &'a Plan, rule: &str) -> Option<&'a Step> {
    p.steps.iter().find(|s| s.rule == rule)
}

/// Splits of the decode step `rule` chose.
fn splits(p: &Plan, rule: &str) -> usize {
    step(p, rule).unwrap().kernel.sizes()[4]
}

#[test]
fn cuda_slot_rows() {
    let dev = Device::guess(&Settings::default()).on(sm_121());
    let g = common::kept_graph_seqs(64, Mask::Causal, 8192, 64, 128, false);
    let (dec, flash) = ("cuda_decode_sunk", "flash_sunk_cuda");
    // One row per slot stays on decode past 4096 keys.
    let p = plan(&g, 8192, 64, 64, &dev);
    assert_eq!(splits(&p, dec), 8);
    assert!(step(&plan(&g, 8192, 64, 32, &dev), flash).is_some());
    let mut dev_two = dev.clone();
    dev_two.knobs.parse("cuda_decode_sunk:slot_rows=2").unwrap();
    assert!(step(&plan(&g, 8192, 64, 32, &dev_two), dec).is_some());
    // Paged pools and tensor-core verify shapes keep flash.
    let mut dev_paged = dev.clone();
    dev_paged.kept = tessera_lower::kept::named("paged").unwrap();
    assert!(step(&plan(&g, 8192, 64, 64, &dev_paged), flash).is_some());
    let dev_fp8 = dev.clone().pinned(Pins::default().kept(FP8_FORM));
    assert!(step(&plan(&g, 8192, 64, 64, &dev_fp8), flash).is_some());
    // Exact D=256 keeps listed attention.
    let g_256 = common::kept_graph_seqs(64, Mask::Causal, 8192, 64, 256, false);
    let p_256 = plan(&g_256, 8192, 64, 64, &dev);
    assert!(step(&p_256, dec).is_none());
    assert!(p_256.steps.iter().any(|s| s.rule.starts_with("listed")));
}

#[test]
fn cuda_slot_splits() {
    let dev = Device::guess(&Settings::default()).on(sm_121());
    let dec = "cuda_decode_sunk";
    // 32 splits of 1024 keys reach 32768 keys.
    let g = common::kept_graph_seqs(64, Mask::Causal, 65_536, 64, 128, false);
    assert_eq!(splits(&plan(&g, 32_768, 64, 64, &dev), dec), 32);
    let p_long = plan(&g, 65_536, 64, 64, &dev);
    assert!(step(&p_long, dec).is_none());
    assert!(step(&p_long, "flash_sunk_cuda").is_some());
    // Tensor-core verify keeps its own split count.
    let dev_tc = dev
        .clone()
        .pinned(Pins::default().kept(FP8_FORM))
        .with_compute(Compute::Bf16);
    let g_tc = common::kept_graph_seqs(64, Mask::Causal, 32_768, 32, 128, false);
    let p_tc = plan(&g_tc, 32_768, 32, 32, &dev_tc);
    assert_eq!(splits(&p_tc, "cuda_decode_verify_tc"), 6);
}

#[test]
fn cuda_slot_io() {
    // One row per slot past 4096 keys keeps BF16-I/O flash.
    let mut g = common::kept_graph_seqs(64, Mask::Causal, 8192, 64, 256, true);
    g.entries[0].inputs[0].ty.dtype = DType::Bf16;
    for node in &mut g.nodes {
        if matches!(node.op, Op::Input { port: 0, .. }) {
            node.ty.dtype = DType::Bf16;
        }
    }
    let pins = Pins::default()
        .kept(FP8_FORM)
        .site(Site::Attention, BF16_FORM)
        .outputs(BF16_FORM);
    let dev = Device::guess(&Settings::default())
        .on(sm_121())
        .with_compute(Compute::Bf16)
        .pinned(pins);
    let p = plan(&g, 8192, 32, 32, &dev);
    let hit = step(&p, "flash_sunk_cuda").unwrap();
    assert_eq!(&*hit.kernel.entry(), "cuda_flash_sunk_256_fp8_xbf16_ybf16");
}
