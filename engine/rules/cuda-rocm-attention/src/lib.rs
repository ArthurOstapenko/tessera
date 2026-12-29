//! CUDA and ROCm attention kernels. Linking this crate registers them.

/// Entry `prefix_W_FORM` plus `suffix` for width and KV form.
macro_rules! dec_table {
    ($prefix:literal, $suffix:literal, $w:expr, $f:expr) => {
        dec_table!(@ $prefix, $suffix, $w, $f; 64 128 256)
    };
    (@ $prefix:literal, $suffix:literal, $w:expr, $f:expr; $($n:literal)*) => {
        match ($w, $f) {
            $(
                ($n, "f32") => Some(concat!($prefix, "_", $n, "_f32", $suffix)),
                ($n, "bf16") => Some(concat!($prefix, "_", $n, "_bf16", $suffix)),
                ($n, "fp8") => Some(concat!($prefix, "_", $n, "_fp8", $suffix)),
                ($n, "int4_g32") => Some(concat!($prefix, "_", $n, "_int4", $suffix)),
                ($n, "nvfp4_g16") => Some(concat!($prefix, "_", $n, "_nvfp4", $suffix)),
            )*
            _ => None,
        }
    };
}

/// Entry `base` marked for BF16 input `x` and output `y`.
macro_rules! xy_entry {
    (suffix $base:literal, $x:expr, $y:expr) => {
        xy_entry!(@ $x, $y, $base, concat!($base, "_xbf16"), concat!($base, "_ybf16"),
            concat!($base, "_xbf16_ybf16"))
    };
    (prefix $base:literal, $x:expr, $y:expr) => {
        xy_entry!(@ $x, $y, $base, concat!("bf16x_", $base), concat!("bf16y_", $base),
            concat!("bf16xy_", $base))
    };
    (@ $x:expr, $y:expr, $plain:expr, $xb:expr, $yb:expr, $xyb:expr) => {
        Some(match ($x, $y) {
            (false, false) => $plain,
            (true, false) => $xb,
            (false, true) => $yb,
            (true, true) => $xyb,
        })
    };
}

use tessera_device::Backend;
use tessera_lower::{Lanes, Needs};

mod decode;
mod listed;
mod packed;
mod qsa_dense;
mod sunk;
mod sunk_gqa;

pub(crate) use decode::{RaggedMeta, decode_target, parse_ragged_with, sunk_args};
pub use decode::{cuda_decode_source, rocm_decode_source};
pub use packed::{packed_cuda_source, packed_rocm_source};
pub use qsa_dense::cuda_qsa_dense_source;
pub(crate) use sunk::qsa_dense_ok;
pub use sunk::{cuda_sunk_source, rocm_sunk_source};
pub use sunk_gqa::cuda_sunk_gqa_source;

pub(crate) const ROCM_FLASH_CUH: &str = include_str!("rocm_flash.cuh");

/// Lanes these kernels are written for.
const LANES: usize = 32;
const LANE_COUNTS: Lanes = Lanes::OneOf(&[LANES]);

/// Needs of a compiled kernel in this crate.
fn needs(backend: Backend, group_bytes: usize, group_threads: usize) -> Needs {
    Needs {
        lanes: LANE_COUNTS,
        ..tessera_device::needs(backend, group_bytes, group_threads)
    }
}

const LOCAL: &[(&str, &str)] = &[
    ("rocm_flash.cuh", ROCM_FLASH_CUH),
    ("kv_rot.cuh", include_str!("kv_rot.cuh")),
    ("decode.cuh", include_str!("decode.cuh")),
    ("decode_grp.cuh", include_str!("decode_grp.cuh")),
    ("decode_tc.cuh", include_str!("decode_tc.cuh")),
    ("sunk_cuda.cuh", include_str!("sunk_cuda.cuh")),
];

/// Whether `form` is BF16 when `bf16` is set, else F32.
pub(crate) fn io_form(bf16: bool, form: &dyn tessera_lower::form::Load) -> bool {
    form.name() == if bf16 { "bf16" } else { "f32" }
}

/// The leading SM number of a CUDA chip name.
pub(crate) fn sm_number(chip: &str) -> Option<u32> {
    let rest = chip.strip_prefix("sm_")?;
    let end = rest.bytes().take_while(u8::is_ascii_digit).count();
    rest[..end].parse().ok()
}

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

pub(crate) fn wave_splits(
    groups: usize,
    seen: usize,
    wave: usize,
    min_keys: usize,
    cap: usize,
) -> usize {
    if seen < 256 {
        return 1;
    }
    let key_cap = (seen / min_keys.max(1)).clamp(1, cap);
    let groups = groups.max(1);
    let want = wave / groups;
    if want >= 1 && want <= key_cap {
        return want;
    }
    if want > key_cap {
        let half = (wave / 2) / groups;
        if half >= 1 && half <= key_cap {
            return half;
        }
        return key_cap;
    }
    1
}

fn single_user(tree: &tessera_lower::Tree, t: tessera_lower::T) -> bool {
    use tessera_lower::T;
    !tree.root(t)
        && !tree.outputs.iter().any(|(o, _)| *o == t)
        && ((t.0 + 1)..tree.len() as u32)
            .filter(|&u| tree.node(T(u)).args.contains(&t))
            .count()
            == 1
}

/// Unwraps a KV Hadamard stage wrapping an unshared Attend.
pub(crate) fn unwrap_rot(
    tree: &tessera_lower::Tree,
    at: tessera_lower::T,
) -> Option<(tessera_lower::T, u8)> {
    use tessera_graph::{Op, Stage};
    use tessera_lower::Term;
    let n = tree.node(at);
    let Term::Stage(Stage::Hadamard { block }) = n.term else {
        return None;
    };
    if !matches!(block, 128 | 256) || n.args.len() != 1 {
        return None;
    }
    let att = n.args[0];
    if !matches!(tree.node(att).term, Term::Op(Op::Attend(_)))
        || tree.node(att).shape != n.shape
        || !single_user(tree, att)
    {
        return None;
    }
    let rad = tree.is_kv_rad(at);
    let code = match (block, rad) {
        (128, false) => 1u8,
        (128, true) => 2u8,
        (256, false) => 3u8,
        (256, true) => 4u8,
        _ => return None,
    };
    Some((att, code))
}

/// Checks that `rot` is valid for head `width`.
pub(crate) fn rot_fits(rot: u8, width: usize) -> bool {
    rot == 0 || (width >= 128 && (rot <= 2 || width == 256))
}

/// Max waves per EU cap for ROCm decode on `chip`.
pub(crate) fn rocm_waves_cap(chip: &str) -> usize {
    if matches!(chip, "gfx1100" | "gfx1151") {
        3
    } else {
        2
    }
}

/// Entry name for single-row or verify decode attention.
pub(crate) fn decode_entry(width: usize, kv_form: &str, verify: bool) -> Option<&'static str> {
    if verify {
        dec_table!("rocm_dec_verify_v2", "", width, kv_form)
    } else {
        dec_table!("rocm_dec_sunk_v2", "", width, kv_form)
    }
}

/// Whether `m` defers to `fast_gqa_attend` on CUDA.
pub(crate) fn uses_fast_gqa(m: &RaggedMeta) -> bool {
    let gqa = m.heads / m.kv_heads;
    m.picks == 0
        && m.rel_win == 0
        && m.bias_stride.is_none()
        && m.sink_mode <= 1
        && m.width == 128
        && gqa >= 4
        && (gqa <= 16 || gqa.is_multiple_of(16))
}

pub(crate) fn unwrap_gated(
    tree: &tessera_lower::Tree,
    at: tessera_lower::T,
    allow_rot: bool,
) -> Option<(tessera_lower::T, tessera_lower::T, u8)> {
    use tessera_graph::{Op, Stage};
    use tessera_lower::Term;
    let n = tree.node(at);
    if n.term != Term::Stage(Stage::Mul) || n.form.name() != "f32" || n.args.len() != 2 {
        return None;
    }
    let [a, b] = [n.args[0], n.args[1]];
    for (src, arm) in [(a, b), (b, a)] {
        if tree.node(src).shape != n.shape
            || tree.node(arm).shape != n.shape
            || !single_user(tree, src)
        {
            continue;
        }
        if matches!(tree.node(src).term, Term::Op(Op::Attend(_))) {
            return Some((src, arm, 0));
        }
        if allow_rot && let Some((att, rot)) = unwrap_rot(tree, src) {
            return Some((att, arm, rot));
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
