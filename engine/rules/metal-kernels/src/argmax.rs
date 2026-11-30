//! Coalesced argmax and small-k top-k on Metal.

use tessera_kernels::argmax::{Entry, Port, Top, check};
use tessera_lower::{Backend, Draft, Needs, Source, T, Tree, UNPROVEN, kernel_module};

kernel_module!(ARGMAX = "argmax.metal");

static PORT: Port = Port {
    row: Entry::new("argmax_row_metal", "argmax_row_mtl", 256, 64),
    part: Entry::new("argmax_part_metal", "argmax_part_mtl", 256, 64),
    fin: Entry::new("argmax_fin_metal", "argmax_fin_mtl", 64, 16),
    top: Some(Top {
        small: Entry::new("topk_small_metal", "topk_small_mtl", 128, 8_224),
        select: Entry::new("topk_select_metal", "topk_select_mtl", 256, 2_124),
        max_k: 32,
        max_width: 2048,
        parts: 256,
    }),
    groups: 64,
    bf16: false,
    guess: UNPROVEN,
    needs: |e| Needs {
        lanes: 32,
        group_bytes: e.group_bytes,
        group_threads: e.threads,
        compiler: true,
        lacks: Backend::Metal.others(),
        ..Needs::default()
    },
    source: |entry| Source::metal(ARGMAX.text, entry),
};

fn argmax(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    check(tree, at, &PORT)?.ok()
}

tessera_lower::rule!("argmax_metal", argmax);
