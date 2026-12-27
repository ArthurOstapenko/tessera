//! KDA composite lowering tests for GLM-5.3-Flash.

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Parts, PathSeg};
use tessera_graph_passes::{MoeShard, own_rows, shard, shard_mode};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{
    Cluster, Compute, Device, Pins, Platform, Recipe, Settings, Wants, ZoneKind, lower_upto,
};
use tessera_models::glm53f::{Config, Plain, Rotated, program, stepper};
use tessera_parity::{fused, fused_mxfp8, fused_rank, kda_gates_lower};
use tessera_trace::Graph;

const AB_KERNELS: &[&str] = &["cuda_kda_bfa", "cuda_kda_decay"];
const DECAY_KERNELS: &[&str] = &["cuda_kda_decay"];

fn lowering_config() -> Config {
    let mut c = Config::glm53f_small();
    c.stack.hidden = 128;
    c.stack.ffn = 128;
    c.dense_ffn = 128;
    c.stack.max_context = 64;
    c.kda.heads = 4;
    c.kda.head_dim = 32;
    c
}

fn check_rank(g: &Graph, sizes: &[(tessera_trace::DimName, u64)], rule: &str, want: &[&str]) {
    for rank in [0, 1] {
        let (kernels, declined) = fused_rank(g, sizes, rule, 2, rank);
        assert_eq!(kernels, want, "rank={rank}");
        assert!(declined.is_empty(), "rank={rank}");
    }
}

fn check_mxfp8(g: &Graph, layers: usize) {
    for rows in [1, 8, 16] {
        let sizes = [(Seqs, 1), (Rows, rows), (Context, 64)];
        assert_eq!(fused_mxfp8(g, &sizes, "cuda_kda_ab"), (2 * layers, vec![]));
    }
    let sizes = [(Seqs, 1), (Rows, 32), (Context, 64)];
    assert_eq!(fused_mxfp8(g, &sizes, "cuda_kda_decay"), (layers, vec![]));
}

#[test]
fn kda_stepper() {
    let c = lowering_config();
    let layers = c.kda_count() as usize;
    for g in [stepper::<Plain>(&c), stepper::<Rotated>(&c)] {
        kda_gates_lower(&g, &[1, 8, 16], &[32], 2 * layers, layers);
        check_mxfp8(&g, layers);
    }
}

#[test]
fn kda_program() {
    let c = lowering_config();
    let g = program::<Plain>(&c);
    let layers = c.kda_count() as usize;
    for (seqs, context) in [(1, 1), (1, 8), (2, 4), (2, 8)] {
        let sizes = [(Seqs, seqs), (Context, context)];
        assert_eq!(fused(&g, &sizes, "cuda_kda_ab"), (2 * layers, vec![]));
    }
    let sizes = [(Seqs, 2), (Context, 16)];
    assert_eq!(fused(&g, &sizes, "cuda_kda_decay"), (layers, vec![]));
}

#[test]
fn kda_tp2() {
    let c = lowering_config();
    let g = stepper::<Plain>(&c);
    let sharded = shard(&g, &Parts::even(2)).unwrap().graph.wired(DType::F32);
    for rows in [1, 8, 16] {
        let sizes = [(Seqs, 1), (Rows, rows), (Context, 64)];
        check_rank(&sharded, &sizes, "cuda_kda_ab", AB_KERNELS);
    }
    let sizes = [(Seqs, 1), (Rows, 32), (Context, 64)];
    check_rank(&sharded, &sizes, "cuda_kda_decay", DECAY_KERNELS);
}

#[test]
fn mhc_tp2_headless() {
    let g = stepper::<Plain>(&Config::glm53f(8, 8192));
    let sh = shard_mode(&g, &Parts::even(2), &|_, _, _, _| true, MoeShard::Tp)
        .unwrap()
        .graph
        .wired(DType::Bf16);
    let (owned, mx) = (own_rows(&sh).unwrap(), named("mxfp8").unwrap());
    let mut plat = Platform::preset("cuda", "sm_121").unwrap();
    plat.name = "NVIDIA GB10".into();
    let mut pins = Pins::all(mx).activations(BF16_FORM);
    for w in &g.weights {
        let (p, sh) = (PathSeg::dotted(&w.path), &w.ty.shape.0);
        let k = sh.last().and_then(|e| e.value(&g.dims, &|_| None));
        if sh.len() < 2 || !k.is_none_or(|n| n.is_multiple_of(mx.align() as u64)) {
            pins = pins.pin(&p, F32_FORM);
        } else if p.contains("_hc.") || p == "embed" || p == "head" {
            pins = pins.pin(&p, BF16_FORM);
        }
    }
    let recipe = Recipe {
        pins,
        compute: Compute::Bf16,
        ..Recipe::default()
    };
    let mut dev = Device::guess(&Settings::default())
        .on(plat)
        .with(&recipe)
        .zoned(Cluster::mesh(2, ZoneKind::Gpu))
        .ranked(vec![0, 1])
        .as_rank(0);
    for (k, v) in [
        ("ranks:own_rows", 256),
        ("ranks:split_rows", 2048),
        ("mhc_post_rms:enable,rows=1..255", 0),
    ] {
        dev.knobs.set(k, v).unwrap();
    }
    for rows in [1u64, 16, 32, 128, 256, 512, 2048, 4096, 8192] {
        let gr = if rows < 256 { &sh } else { &owned };
        let sizes = [(Seqs, 8), (Rows, rows), (Context, 8192)];
        for (wants, base_pr) in [(Wants::NONE, 88), (Wants::ALL, 89)] {
            let plan = lower_upto(gr, 0, wants, &sizes, &[], &dev).unwrap();
            let n = |k| plan.steps.iter().filter(|s| s.kernel.name() == k).count();
            let want = if rows < 256 { 0 } else { base_pr };
            assert_eq!(
                (n("cuda_mhc_post_rms_pre"), n("cuda_mhc_post_rms")),
                (0, want)
            );
        }
    }
}
