//! RDNA 3/3.5 ROCm streaming decode GEMV rule.

use crate::epi::{gemv_launch, gemv_load_for, gemv_propose};
use crate::{THREADS, WARPS, f32_only, rocm_needs, rocm_rule, weight_x_accepts};
use std::sync::OnceLock;
use tessera_device::{Backend, flatten_for};
use tessera_graph::{Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Term, Tree};

const ROCM_GEMV: &str = include_str!("rocm.cu");

pub(crate) fn rocm_gemv_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "rocm_gemv.kernel", ROCM_GEMV))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RocmGemvKind {
    Bf16,
    Bf16Narrow,
    Int4,
    Mxfp8,
}

impl RocmGemvKind {
    fn entry(self) -> &'static str {
        match self {
            RocmGemvKind::Bf16 => "rocm_gemv_bf16",
            RocmGemvKind::Bf16Narrow => "rocm_gemv_bf16_narrow",
            RocmGemvKind::Int4 => "rocm_gemv_int4",
            RocmGemvKind::Mxfp8 => "rocm_gemv_mxfp8",
        }
    }

    fn name(self) -> &'static str {
        match self {
            RocmGemvKind::Bf16 | RocmGemvKind::Bf16Narrow => "rocm_gemv_bf16",
            RocmGemvKind::Int4 => "rocm_gemv_int4_g32",
            RocmGemvKind::Mxfp8 => "rocm_gemv_mxfp8",
        }
    }

    fn smem(self) -> usize {
        match self {
            RocmGemvKind::Bf16 => 0,
            RocmGemvKind::Bf16Narrow => WARPS * 4,
            RocmGemvKind::Int4 => 2 * 144 * 4,
            RocmGemvKind::Mxfp8 => (2 * 264 + 256) * 4,
        }
    }

    fn threads(self) -> usize {
        match self {
            RocmGemvKind::Bf16Narrow => THREADS,
            _ => 64,
        }
    }

    fn groups(self, n: usize) -> usize {
        match self {
            RocmGemvKind::Bf16Narrow => n,
            _ => n.div_ceil(16),
        }
    }

    fn trip(self) -> Ops {
        let base = Ops {
            loads: 1.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        };
        match self {
            RocmGemvKind::Bf16 | RocmGemvKind::Bf16Narrow => Ops {
                float: 8.0,
                int: 4.0,
                ..base
            },
            RocmGemvKind::Int4 => Ops {
                float: 32.0,
                int: 32.0,
                shared: 16.0,
                ..base
            },
            RocmGemvKind::Mxfp8 => Ops {
                float: 32.0,
                int: 16.0,
                shared: 16.0,
                e4m3: 32.0,
                ..base
            },
        }
    }
}

/// RDNA 3/3.5 streaming decode GEMV kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.name(),
    sizes = [1, self.n, self.k],
    work = self.n * self.k,
    accepts = gemv_accepts,
    emits = f32_only,
    needs = rocm_needs(self.kind.smem(), self.kind.threads(), false),
    order = Order::PerConfig,
    source = Source::rocm(rocm_gemv_source(), self.kind.entry()),
    launches = gemv_launches,
    shape = Shape::Grid { across: self.kind.groups(self.n), down: 1, threads: self.kind.threads() },
    load = gemv_load,
    unproven,
)]
struct RocmGemv {
    n: usize,
    k: usize,
    mode: u32,
    a: f32,
    b: f32,
    kind: RocmGemvKind,
    form: &'static dyn Stored,
}

fn gemv_accepts(k: &RocmGemv, input: usize, form: &dyn Stored) -> bool {
    weight_x_accepts(input, false, k.form, form)
}

fn gemv_load(k: &RocmGemv, _: usize) -> Option<Load> {
    let step = match k.kind {
        RocmGemvKind::Bf16 => 256.0,
        RocmGemvKind::Bf16Narrow => 2048.0,
        RocmGemvKind::Int4 | RocmGemvKind::Mxfp8 => 1024.0,
    };
    gemv_load_for(
        k.form,
        [k.n, k.k],
        [k.kind.groups(k.n), k.kind.threads()],
        (k.k as f64 / step).max(1.0),
        k.kind.trip(),
        [4, 4],
    )
}

fn gemv_launches(k: &RocmGemv, step: &Step) -> Vec<Launch> {
    let act = matches!(k.kind, RocmGemvKind::Bf16 | RocmGemvKind::Bf16Narrow)
        .then_some((k.mode, k.a, k.b));
    gemv_launch(k.shape().expect("a grid"), k.n, k.k, act, step)
}

fn check_gemv(
    tree: &Tree,
    mat: T,
    mode: u32,
    a: f32,
    b: f32,
) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if tree.elements(x) != k || n == 0 {
        return None;
    }
    if node.form.name() != "f32" || tree.node(x).form.name() != "f32" || !tree.leaf(w) {
        return Some(Err("rocm_gemv requires f32 io and leaf weight".into()));
    }
    let form = tree.node(w).form;
    let kind = match form.name() {
        "bf16" if k.is_multiple_of(8) && n <= 64 && k >= 1024 => RocmGemvKind::Bf16Narrow,
        "bf16" if k.is_multiple_of(8) => RocmGemvKind::Bf16,
        "bf16" => return Some(Err(format!("k={k} is not a multiple of 8 for bf16"))),
        "int4_g32" if mode == 0 && k.is_multiple_of(32) => RocmGemvKind::Int4,
        "int4_g32" if mode != 0 => return None,
        "int4_g32" => return Some(Err(format!("k={k} is not a multiple of 32 for int4_g32"))),
        "mxfp8" if mode == 0 && k.is_multiple_of(32) => RocmGemvKind::Mxfp8,
        "mxfp8" if mode != 0 => return None,
        "mxfp8" => return Some(Err(format!("k={k} is not a multiple of 32 for mxfp8"))),
        other => {
            return Some(Err(format!(
                "weight form {other} (supports bf16, int4_g32, mxfp8)"
            )));
        }
    };
    let kernel = RocmGemv {
        n,
        k,
        mode,
        a,
        b,
        kind,
        form,
    };
    Some(Ok(vec![Draft::new(kernel, [x, w], n)]))
}

fn propose_gemv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    gemv_propose(tree, at, check_gemv)
}

fn why_gemv(tree: &Tree, at: T) -> Option<String> {
    check_gemv(tree, at, 0, 1.0, 1.0)?.err()
}

rocm_rule!("rocm_gemv", propose_gemv, why = why_gemv);
