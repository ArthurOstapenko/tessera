//! Coalesced argmax and small-k top-k on Metal.

use tessera_kernels::argmax::{Entry, Top};
use tessera_lower::UNPROVEN;

tessera_lower::kernel_module! {
    file = "argmax.metal",
    base = tessera_kernels::argmax,
    rule = "argmax_metal",
    row = Entry::sized("argmax_row_metal", "argmax_row_mtl", 256, 64),
    part = Entry::sized("argmax_part_metal", "argmax_part_mtl", 256, 64),
    fin = Entry::sized("argmax_fin_metal", "argmax_fin_mtl", 64, 16),
    top = Some(Top {
        small: Entry::sized("topk_small_metal", "topk_small_mtl", 128, 8_224),
        select: Entry::sized("topk_select_metal", "topk_select_mtl", 256, 2_124),
        max_k: 32,
        max_width: 2048,
        parts: 256,
    }),
    groups = 64,
    bf16 = false,
    guess = UNPROVEN,
}
