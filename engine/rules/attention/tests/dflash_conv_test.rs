//! Scoped knobs of fused DFlash2 grouped causal convolution.

#[allow(dead_code)]
mod common;

use tessera_attention as _;
use tessera_kernels as _;

use common::dev;
use tessera_graph::DimName::{Picks, Rows};
use tessera_lower::lower;
use tessera_testkit::graphs;

fn conv_graph(
    block: u64,
    groups: u64,
    group_size: u64,
    taps: u64,
    side: u64,
    silu: bool,
    with_rows: bool,
) -> tessera_graph::Graph {
    let (max_picks, max_rows) = (4, with_rows.then_some(128));
    graphs::dflash_conv(&graphs::DflashConv {
        max_picks,
        block,
        groups,
        group_size,
        taps,
        side,
        silu,
        max_rows,
    })
}

#[test]
fn dflash_conv_scope() {
    let id = |g: &tessera_graph::Graph, arch: &str, sz: &[_], spec: &str| {
        let mut d = dev("cuda", arch, 0, 0.0);
        if !spec.is_empty() {
            d.knobs.parse(spec).unwrap();
        }
        let p = lower(g, 0, sz, &d).unwrap();
        p.steps
            .iter()
            .find(|s| s.kernel.name() == "dflash_conv")
            .unwrap()
            .kernel
            .identity()
            .1
    };
    let check = |g, hit: &[_], miss: &[_], sp: &str| {
        assert_ne!(id(g, "sm_120", hit, ""), id(g, "sm_120", hit, sp));
        assert_eq!(id(g, "sm_121", hit, ""), id(g, "sm_121", hit, sp));
        assert_eq!(id(g, "sm_120", miss, ""), id(g, "sm_120", miss, sp));
    };
    let g_fb = conv_graph(8, 6, 4, 2, 0, false, false);
    check(
        &g_fb,
        &[(Picks, 2)],
        &[(Picks, 1)],
        "dflash_conv:vec=1,rows=16..16,chip=sm_120",
    );
    let g_rows = conv_graph(8, 6, 4, 2, 0, false, true);
    check(
        &g_rows,
        &[(Picks, 2), (Rows, 64)],
        &[(Picks, 2), (Rows, 16)],
        "dflash_conv:vec=1,rows=64..64,chip=sm_120",
    );
}
