//! Wave32 vectorized argmax on ROCm, for f32 and bf16.

use tessera_kernels::argmax::Entry;
use tessera_lower::GUESS;

tessera_lower::kernel_module! {
    file = "argmax.cu",
    base = tessera_kernels::argmax,
    rule = "rocm_argmax",
    row = Entry::new("rocm_argmax_row", "rocm_argmax_row"),
    part = Entry::new("rocm_argmax_part", "rocm_argmax_part"),
    fin = Entry::new("rocm_argmax_fin", "rocm_argmax_fin"),
    top = None,
    groups = 80,
    bf16 = true,
    guess = GUESS * 0.25,
}
