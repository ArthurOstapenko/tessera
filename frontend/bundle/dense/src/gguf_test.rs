use crate::gguf::unweave;

/// The rows of `hf` in the order llama.cpp `permute` stores.
fn permute(hf: &[u32], width: usize, heads: usize) -> Vec<u32> {
    let rows = hf.len() / width;
    let dim = rows / heads;
    let mut out = Vec::with_capacity(hf.len());
    for new in 0..rows {
        let (head, at) = (new / dim, new % dim);
        let old = head * dim + (at % 2) * dim / 2 + at / 2;
        out.extend_from_slice(&hf[old * width..(old + 1) * width]);
    }
    out
}

/// `unweave` undoes the q and k row order of llama.cpp.
#[test]
fn unweave_undoes_permute() {
    let hf: Vec<u32> = (0..48).collect();
    for (width, heads) in [(1, 1), (1, 4), (2, 3), (4, 2)] {
        let stored = permute(&hf, width, heads);
        assert_ne!(stored, hf);
        assert_eq!(unweave(&stored, hf.len() / width, heads), hf);
    }
}
