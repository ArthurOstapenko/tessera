//! Scoped knobs of fused DFlash2 grouped causal convolution.

#[allow(dead_code)]
mod common;

use tessera_attention as _;
use tessera_kernels as _;

use common::dev;
use tessera_graph::DimName::{Picks, Rows};
use tessera_lower::lower;
use tessera_testkit::graphs;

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
    let spec = graphs::DflashConv {
        max_picks: 4,
        block: 8,
        groups: 6,
        group_size: 4,
        taps: 2,
        side: 0,
        silu: false,
        max_rows: None,
    };
    let g_fb = graphs::dflash_conv(&spec);
    check(
        &g_fb,
        &[(Picks, 2)],
        &[(Picks, 1)],
        "dflash_conv:vec=1,rows=16..16,chip=sm_120",
    );
    let g_rows = graphs::dflash_conv(&graphs::DflashConv {
        max_rows: Some(128),
        ..spec
    });
    check(
        &g_rows,
        &[(Picks, 2), (Rows, 64)],
        &[(Picks, 2), (Rows, 16)],
        "dflash_conv:vec=1,rows=64..64,chip=sm_120",
    );
}
