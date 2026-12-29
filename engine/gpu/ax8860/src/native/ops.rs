//! From-scratch AX8860P native kernel constructors for LLM ops.

use super::kernel_ir::{Dtype, EuOp, KernelDesc, MAX_CORES, QuantFormat, TensorSpec};

/// Preferred prefill tile height verified faster than `1024`.
pub(crate) const PREFILL_TILE_M: usize = 2048;

/// Choose the CONV tile height for `m` rows.
pub(crate) fn select_tile(m: usize) -> usize {
    if m >= PREFILL_TILE_M {
        PREFILL_TILE_M
    } else {
        m.max(1)
    }
}

fn desc(
    name: impl Into<String>,
    op: EuOp,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
) -> KernelDesc {
    KernelDesc {
        name: name.into(),
        core_count: MAX_CORES,
        ops: vec![op],
        inputs,
        outputs,
    }
}

/// Build a quantized linear kernel using CONV tiles.
pub(crate) fn linear_kernel(
    name: impl Into<String>,
    m: usize,
    n: usize,
    k: usize,
    quant: QuantFormat,
    act: Dtype,
    residual: bool,
) -> KernelDesc {
    let mut inputs = vec![TensorSpec::new("x", act, vec![m, k])];
    if residual {
        inputs.push(TensorSpec::new("res", act, vec![m, n]));
    }
    let op = EuOp::Linear {
        m,
        n,
        k,
        tile_m: select_tile(m),
        quant,
        act,
        residual,
    };
    desc(
        name,
        op,
        inputs,
        vec![TensorSpec::new("y", act, vec![m, n])],
    )
}

/// Build an RMSNorm kernel on TENG.
pub(crate) fn rmsnorm_kernel(
    name: impl Into<String>,
    rows: usize,
    dim: usize,
    eps: f32,
) -> KernelDesc {
    desc(
        name,
        EuOp::RmsNorm { rows, dim, eps },
        vec![
            TensorSpec::new("x", Dtype::Bf16, vec![rows, dim]),
            TensorSpec::new("weight", Dtype::Bf16, vec![dim]),
        ],
        vec![TensorSpec::new("y", Dtype::Bf16, vec![rows, dim])],
    )
}

/// Build a rotary embedding kernel with explicit `n_freqs`.
pub(crate) fn rope_kernel(
    name: impl Into<String>,
    rows: usize,
    heads: usize,
    head_dim: usize,
    n_freqs: usize,
    theta: f32,
) -> KernelDesc {
    let op = EuOp::Rope {
        rows,
        heads,
        head_dim,
        n_freqs,
        theta,
    };
    let inputs = vec![
        TensorSpec::new("x", Dtype::Bf16, vec![rows, heads, head_dim]),
        TensorSpec::new("cos", Dtype::F32, vec![rows, n_freqs]),
        TensorSpec::new("sin", Dtype::F32, vec![rows, n_freqs]),
    ];
    let outputs = vec![TensorSpec::new(
        "y",
        Dtype::Bf16,
        vec![rows, heads, head_dim],
    )];
    desc(name, op, inputs, outputs)
}

/// Build a fused SiLU-multiply activation kernel on TENG.
pub(crate) fn silu_mul_kernel(name: impl Into<String>, rows: usize, dim: usize) -> KernelDesc {
    desc(
        name,
        EuOp::SiluMul { rows, dim },
        vec![
            TensorSpec::new("gate", Dtype::Bf16, vec![rows, dim]),
            TensorSpec::new("up", Dtype::Bf16, vec![rows, dim]),
        ],
        vec![TensorSpec::new("y", Dtype::Bf16, vec![rows, dim])],
    )
}

/// Build a GDN recurrent step kernel with one-hot accept.
pub(crate) fn gdn_step_kernel(
    name: impl Into<String>,
    q_len: usize,
    n_heads: usize,
    head_dim: usize,
    quant: QuantFormat,
) -> KernelDesc {
    let op = EuOp::GdnStep {
        q_len,
        n_heads,
        head_dim,
        quant,
        one_hot_accept: true,
    };
    let inputs = vec![
        TensorSpec::new("x", Dtype::Bf16, vec![q_len, n_heads * head_dim]),
        TensorSpec::new("gdn_state", Dtype::F32, vec![n_heads, head_dim, head_dim]),
        TensorSpec::new("gdn_accept", Dtype::F32, vec![q_len]),
        TensorSpec::new("state_active", Dtype::F32, vec![1]),
    ];
    let outputs = vec![
        TensorSpec::new("y", Dtype::Bf16, vec![q_len, n_heads * head_dim]),
        TensorSpec::new(
            "gdn_state_fold",
            Dtype::F32,
            vec![n_heads, head_dim, head_dim],
        ),
    ];
    desc(name, op, inputs, outputs)
}

/// Build a QSA attention kernel with page-major tail.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qsa_attn_kernel(
    name: impl Into<String>,
    q_len: usize,
    n_layers: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    page_size: usize,
    pages: usize,
) -> KernelDesc {
    desc(
        name,
        EuOp::QsaAttn {
            q_len,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            page_size,
            tail_rows: 4,
        },
        vec![
            TensorSpec::new("q", Dtype::Bf16, vec![q_len, n_heads, head_dim]),
            TensorSpec::new("cache_location", Dtype::I32, vec![q_len, 2]),
            TensorSpec::new("kv_length", Dtype::I32, vec![1]),
            TensorSpec::new(
                "qsa_raw_tail",
                Dtype::Bf16,
                vec![pages, n_layers, 4, head_dim],
            ),
        ],
        vec![
            TensorSpec::new("y", Dtype::Bf16, vec![q_len, n_heads, head_dim]),
            TensorSpec::new("tail_out", Dtype::Bf16, vec![pages, n_layers, 4, head_dim]),
        ],
    )
}

/// Build an MoE top-k router kernel.
pub(crate) fn moe_router_kernel(
    name: impl Into<String>,
    rows: usize,
    hidden: usize,
    n_experts: usize,
    top_k: usize,
) -> KernelDesc {
    desc(
        name,
        EuOp::MoeRouter {
            rows,
            hidden,
            n_experts,
            top_k,
        },
        vec![TensorSpec::new("x", Dtype::Bf16, vec![rows, hidden])],
        vec![
            TensorSpec::new("indices", Dtype::I32, vec![rows, top_k]),
            TensorSpec::new("weights", Dtype::F32, vec![rows, top_k]),
        ],
    )
}

/// Geometry shared across one transformer layer plan.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LayerConfig {
    pub hidden: usize,
    pub ffn: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_freqs: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub page_size: usize,
    pub pages: usize,
    pub quant: QuantFormat,
    pub eps: f32,
}

/// Build one native layer plan with MoE FFN.
pub(crate) fn layer_kernels(
    prefix: &str,
    q_len: usize,
    is_qsa: bool,
    cfg: LayerConfig,
) -> Vec<KernelDesc> {
    let mut plan = Vec::with_capacity(6);
    plan.push(rmsnorm_kernel(
        format!("{prefix}_norm0"),
        q_len,
        cfg.hidden,
        cfg.eps,
    ));
    if is_qsa {
        plan.push(rope_kernel(
            format!("{prefix}_rope"),
            q_len,
            cfg.n_heads,
            cfg.head_dim,
            cfg.rope_freqs,
            10_000.0,
        ));
        plan.push(qsa_attn_kernel(
            format!("{prefix}_qsa"),
            q_len,
            1,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.page_size,
            cfg.pages,
        ));
    } else {
        plan.push(gdn_step_kernel(
            format!("{prefix}_gdn"),
            q_len,
            cfg.n_heads,
            cfg.head_dim,
            cfg.quant,
        ));
    }
    plan.push(rmsnorm_kernel(
        format!("{prefix}_norm1"),
        q_len,
        cfg.hidden,
        cfg.eps,
    ));
    plan.push(moe_router_kernel(
        format!("{prefix}_router"),
        q_len,
        cfg.hidden,
        cfg.n_experts,
        cfg.top_k,
    ));
    plan.push(linear_kernel(
        format!("{prefix}_ffn"),
        q_len,
        cfg.hidden,
        cfg.ffn,
        cfg.quant,
        Dtype::Bf16,
        true,
    ));
    plan
}
