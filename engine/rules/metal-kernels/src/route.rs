//! Fused MoE router and small-width top-k on Metal.

const NAMES: [&str; 2] = ["metal_moe_route", "metal_topk_small"];
const ENTRIES: [&str; 5] = [
    "metal_route_wave",
    "metal_route_wave_bf16",
    "metal_route_wave512",
    "metal_route_wide",
    "metal_route_wide_bf16",
];

tessera_lower::kernel_module! {
    file = "route.metal",
    base = tessera_kernels::route,
    rule = "metal_route",
    names = NAMES,
    entries = ENTRIES,
    standalone = false,
    wide_block = false,
    wide_lists = true,
}
