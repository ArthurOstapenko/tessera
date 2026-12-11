//! CUDA and ROCm attention kernels. Linking this crate registers them.

mod conv;
mod decode;
mod fast_delta;
mod packed;
mod qsa_dense;
mod sunk;

pub use decode::{
    RaggedMeta, cuda_decode_source, decode_target, parse_ragged_with, rocm_decode_source, sunk_args,
};
pub use packed::{packed_cuda_source, packed_rocm_source};
pub use qsa_dense::cuda_qsa_dense_source;
pub use sunk::{cuda_sunk_source, qsa_dense_ok, qsa_unique_ids, rocm_sunk_source};

pub const ROCM_FLASH_CUH: &str = include_str!("rocm_flash.cuh");

const LOCAL: &[(&str, &str)] = &[
    tessera_cuda_head::ATTN_XPRE,
    ("rocm_flash.cuh", ROCM_FLASH_CUH),
    ("decode.cuh", include_str!("decode.cuh")),
    ("decode_grp.cuh", include_str!("decode_grp.cuh")),
    ("decode_tc.cuh", include_str!("decode_tc.cuh")),
];

#[derive(Clone, Copy, Debug)]
pub(crate) struct GateSpec {
    pub(crate) mode: u32,
    pub(crate) stride: usize,
    pub(crate) off: usize,
    pub(crate) bf16: bool,
}

impl GateSpec {
    pub(crate) const NONE: Self = Self {
        mode: 0,
        stride: 0,
        off: 0,
        bf16: false,
    };
}

pub(crate) fn unwrap_gated(
    tree: &tessera_lower::Tree,
    at: tessera_lower::T,
) -> Option<(tessera_lower::T, tessera_lower::T)> {
    use tessera_graph::{Op, Stage};
    use tessera_lower::{T, Term};
    let n = tree.node(at);
    if n.term != Term::Stage(Stage::Mul) || n.form.name() != "f32" || n.args.len() != 2 {
        return None;
    }
    let [a, b] = [n.args[0], n.args[1]];
    for (att, arm) in [(a, b), (b, a)] {
        if !tree.root(att)
            && matches!(tree.node(att).term, Term::Op(Op::Attend(_)))
            && tree.node(att).shape == n.shape
            && tree.node(arm).shape == n.shape
            && !tree.outputs.iter().any(|(o, _)| *o == att)
            && ((att.0 + 1)..tree.len() as u32)
                .filter(|&u| tree.node(T(u)).args.contains(&att))
                .count()
                == 1
        {
            return Some((att, arm));
        }
    }
    None
}

pub(crate) fn peel_gate_arm(
    tree: &tessera_lower::Tree,
    arm: tessera_lower::T,
    lists: usize,
    width: usize,
) -> Option<(tessera_lower::T, GateSpec)> {
    use tessera_graph::{Act, Op, Stage, View};
    use tessera_lower::Term;
    let an = tree.node(arm);
    let (mut t, mode) = if !tree.root(arm) && an.term == Term::Stage(Stage::Act(Act::Sigmoid)) {
        (an.args[0], 2u32)
    } else {
        (arm, 1u32)
    };
    while !tree.root(t) && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        t = tree.node(t).args[0];
    }
    let mut g = (t, width, 0usize);
    if !tree.root(t)
        && let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(t).term
    {
        let s = tree.node(t).args[0];
        let sh = &tree.node(s).shape;
        let last = sh.last().copied().unwrap_or(0);
        if (*axis as usize) + 1 == sh.len()
            && let Some(st) = tree.eval(start).and_then(|v| usize::try_from(v).ok())
            && st + width <= last
            && tree.elements(s) == lists * last
        {
            g = (s, last, st);
        }
    }
    let bf16 = match tree.node(g.0).form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    let (src, stride, off) = g;
    (tree.elements(src) == lists * stride).then_some((
        src,
        GateSpec {
            mode,
            stride,
            off,
            bf16,
        },
    ))
}
