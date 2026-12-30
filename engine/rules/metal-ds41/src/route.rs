//! Metal fused sqrt-softplus MoE router rule for DeepSeek-V4.1.

use tessera_composites::sqrt_route::match_sqrt_route;
use tessera_lower::module::{Module, included_text};
use tessera_lower::{Backend, Draft, Needs, T, Tree};

const ROUTE_SRC: &str = include_str!("route.metal");
const LACKS: &[Backend] = Backend::Metal.others();

static ROUTE_MODULE: Module = Module {
    krate: "metal-ds41",
    file: "route.metal",
    rule: "metal_ds41_route",
    raw: ROUTE_SRC,
    flat: included_text,
    needs: Needs::NONE,
    defines: &[],
    entries: [&[], &[]],
};

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let m = match_sqrt_route(tree, at)?;
    Some(vec![m.into_draft(
        true,
        "metal_ds41_route",
        ROUTE_MODULE.text(),
        "metal_ds41_route",
    )])
}

tessera_lower::rule!("metal_ds41_route", propose, lacks = LACKS);
