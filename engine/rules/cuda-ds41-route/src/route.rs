//! CUDA fused sqrt-softplus MoE router rule for DeepSeek-V4.1.

use tessera_composites::sqrt_route::match_sqrt_route;
use tessera_device::cuda_rule;
use tessera_lower::{Draft, T, Tree};

const ROUTE_SRC: &str = include_str!("route.cu");

tessera_device::device_module!(ds41_route_mod = Cuda("ds41_route.cu", ROUTE_SRC));

fn rt_entry(width: usize, wide: bool) -> &'static str {
    match (wide, width) {
        (true, ..=128) => "tessera_ds41_route_w128",
        (true, 129..=256) => "tessera_ds41_route_w256",
        (true, 257..=384) => "tessera_ds41_route_w384",
        (true, _) => "tessera_ds41_route_w512",
        (false, ..=128) => "tessera_ds41_route_128",
        (false, 129..=256) => "tessera_ds41_route_256",
        (false, 257..=384) => "tessera_ds41_route_384",
        (false, _) => "tessera_ds41_route_512",
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let m = match_sqrt_route(tree, at)?;
    let wide = m.rows.most() <= 32 && m.width > 32;
    let entry = rt_entry(m.width, wide);
    Some(vec![m.into_draft(
        false,
        "cuda_ds41_route",
        ds41_route_mod(),
        entry,
    )])
}

cuda_rule!("cuda_ds41_route", propose);
