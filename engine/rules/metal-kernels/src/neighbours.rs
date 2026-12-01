//! Tiled 3x3 convolution over gathered neighbours on Metal.

tessera_lower::kernel_module! {
    file = "neighbours.metal",
    base = tessera_kernels::neighbours,
    rule = "neighbours_metal",
    needs = [tile],
    name = "neighbours_metal",
    code = tessera_lower::form::metal_code,
    entries = ["nb_mma_aligned", "nb_mma_general"],
}
