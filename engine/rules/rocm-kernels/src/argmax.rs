//! Wave32 vectorized argmax on ROCm, for f32 and bf16.

use tessera_device::{Backend, module_text, needs, rocm_rule};
use tessera_kernels::argmax::{Entry, Port, check};
use tessera_lower::{Draft, GUESS, Source, T, Tree, kernel_module};

kernel_module!(pub(crate) ARGMAX = "argmax.cu");

static PORT: Port = Port {
    row: Entry::new("rocm_argmax_row", "rocm_argmax_row", 256, 64),
    part: Entry::new("rocm_argmax_part", "rocm_argmax_part", 256, 64),
    fin: Entry::new("rocm_argmax_fin", "rocm_argmax_fin", 256, 64),
    top: None,
    groups: 80,
    bf16: true,
    guess: GUESS * 0.25,
    needs: |e| needs(Backend::Rocm, e.group_bytes, e.threads),
    source: |entry| Source::rocm(module_text(&ARGMAX), entry),
};

fn argmax(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check(tree, at, &PORT)
}

rocm_rule!("rocm_argmax", check = argmax);
