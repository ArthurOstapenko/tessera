//! Hardware-native AX8860P (Neutron v7) kernel description IR.

/// Hardware CMM alignment required by Neutron v7 DMA engines.
pub(crate) const CMM_ALIGN: usize = 128;

/// Physical NPU core count on one AX8860P cluster.
pub(crate) const MAX_CORES: u8 = 4;

/// Element types supported by AX8860P execution units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    Bf16,
    Fp8E4m3,
    I32,
    U8,
}

impl Dtype {
    pub const fn byte_width(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::Bf16 => 2,
            Self::Fp8E4m3 | Self::U8 => 1,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::I32 => "i32",
            Self::U8 => "u8",
        }
    }
}

/// Weight quantization encodings for CONV tile matmuls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantFormat {
    S4,
    W4A8,
    Code2,
    Nf4Fp8Lut,
    Lm16Fp8Lut,
    NvFp4,
    Vq3,
}

impl QuantFormat {
    /// Nominal bits per weight including group scales.
    pub const fn bits_per_weight(self) -> f32 {
        match self {
            Self::Code2 => 2.0,
            Self::Vq3 => 2.67,
            Self::W4A8 | Self::S4 => 4.0,
            Self::Nf4Fp8Lut | Self::Lm16Fp8Lut => 4.25,
            Self::NvFp4 => 4.5,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::S4 => "s4",
            Self::W4A8 => "w4a8",
            Self::Code2 => "code2",
            Self::Nf4Fp8Lut => "nf4_fp8_lut",
            Self::Lm16Fp8Lut => "lm16_fp8_lut",
            Self::NvFp4 => "nvfp4",
            Self::Vq3 => "vq3",
        }
    }

    /// Approximate packed weight storage in bytes.
    pub fn packed_bytes(self, elements: usize) -> Result<usize, String> {
        let bits = (elements as f64) * f64::from(self.bits_per_weight());
        let bytes = (bits / 8.0).ceil();
        if !bytes.is_finite() || bytes > usize::MAX as f64 {
            return Err("weight byte size overflow".to_string());
        }
        Ok(bytes as usize)
    }
}

/// Named tensor binding for one AX8860P kernel IO slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub align: usize,
}

impl TensorSpec {
    pub fn new(name: impl Into<String>, dtype: Dtype, shape: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape,
            align: CMM_ALIGN,
        }
    }

    /// Exact logical size in bytes with overflow checking.
    pub fn bytes(&self) -> Result<usize, String> {
        if self.shape.is_empty() {
            return Err(format!("tensor '{}' has empty shape", self.name));
        }
        let mut elems = 1usize;
        for &dim in &self.shape {
            if dim == 0 {
                return Err(format!("tensor '{}' has zero dimension", self.name));
            }
            elems = elems
                .checked_mul(dim)
                .ok_or_else(|| format!("tensor '{}' shape overflow", self.name))?;
        }
        elems
            .checked_mul(self.dtype.byte_width())
            .ok_or_else(|| format!("tensor '{}' byte size overflow", self.name))
    }

    /// Logical byte size rounded up to `self.align`.
    pub fn aligned_bytes(&self) -> Result<usize, String> {
        let raw = self.bytes()?;
        align_up(raw, self.align)
    }
}

/// Align `value` up to a power-of-two `align`.
pub fn align_up(value: usize, align: usize) -> Result<usize, String> {
    let rem = value % align;
    if rem == 0 {
        return Ok(value);
    }
    value
        .checked_add(align - rem)
        .ok_or_else(|| "alignment overflow".to_string())
}

/// Execution-unit operation lowered by the Neutron v7 backend.
#[derive(Clone, Debug, PartialEq)]
pub enum EuOp {
    /// CONV quantized linear projection.
    Linear {
        m: usize,
        n: usize,
        k: usize,
        tile_m: usize,
        quant: QuantFormat,
        act: Dtype,
        residual: bool,
    },
    /// TENG RMS normalization.
    RmsNorm { rows: usize, dim: usize, eps: f32 },
    /// TENG rotary position embedding.
    Rope {
        rows: usize,
        heads: usize,
        head_dim: usize,
        n_freqs: usize,
        theta: f32,
    },
    /// TENG gated SiLU multiply.
    SiluMul { rows: usize, dim: usize },
    /// GDN recurrent step with one-hot accept.
    GdnStep {
        q_len: usize,
        n_heads: usize,
        head_dim: usize,
        quant: QuantFormat,
        one_hot_accept: bool,
    },
    /// Sparse QSA attention with page-major tail.
    QsaAttn {
        q_len: usize,
        n_layers: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        page_size: usize,
        tail_rows: usize,
    },
    /// MoE top-k expert router.
    MoeRouter {
        rows: usize,
        hidden: usize,
        n_experts: usize,
        top_k: usize,
    },
    /// SDMA copy or Huffman decode.
    SdmaCopy { bytes: usize, hfm_dec: bool },
}

impl EuOp {
    /// Approximate weight storage in bytes required by this op.
    pub fn weight_bytes(&self) -> Result<usize, String> {
        match *self {
            Self::Linear { n, k, quant, .. } => {
                let elems = n
                    .checked_mul(k)
                    .ok_or_else(|| "linear weight overflow".to_string())?;
                quant.packed_bytes(elems)
            }
            Self::RmsNorm { dim, .. } => dim
                .checked_mul(Dtype::Bf16.byte_width())
                .ok_or_else(|| "rmsnorm weight overflow".to_string()),
            Self::GdnStep {
                n_heads,
                head_dim,
                quant,
                ..
            } => {
                let elems = n_heads
                    .checked_mul(head_dim)
                    .and_then(|v| v.checked_mul(head_dim))
                    .ok_or_else(|| "gdn weight overflow".to_string())?;
                quant.packed_bytes(elems)
            }
            Self::MoeRouter {
                hidden, n_experts, ..
            } => hidden
                .checked_mul(n_experts)
                .and_then(|v| v.checked_mul(Dtype::Bf16.byte_width()))
                .ok_or_else(|| "router weight overflow".to_string()),
            Self::Rope { .. }
            | Self::SiluMul { .. }
            | Self::QsaAttn { .. }
            | Self::SdmaCopy { .. } => Ok(0),
        }
    }
}

/// Complete, model-agnostic specification of one AX8860P native kernel.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelDesc {
    pub name: String,
    pub core_count: u8,
    pub ops: Vec<EuOp>,
    pub inputs: Vec<TensorSpec>,
    pub outputs: Vec<TensorSpec>,
}

impl KernelDesc {
    /// Validate real AX8860P hardware constraints before compilation.
    pub fn validate(&self) -> Result<(), String> {
        if self.name.is_empty() {
            return Err("kernel name is empty".to_string());
        }
        if self.core_count == 0 || self.core_count > MAX_CORES {
            return Err(format!(
                "kernel '{}' core_count {} outside 1..={MAX_CORES}",
                self.name, self.core_count
            ));
        }
        if self.ops.is_empty() {
            return Err(format!("kernel '{}' has no ops", self.name));
        }
        if self.inputs.is_empty() || self.outputs.is_empty() {
            return Err(format!(
                "kernel '{}' must declare inputs and outputs",
                self.name
            ));
        }
        for spec in self.inputs.iter().chain(self.outputs.iter()) {
            let _ = spec.aligned_bytes()?;
        }
        for op in &self.ops {
            validate_op(&self.name, op)?;
        }
        Ok(())
    }

    /// Estimate aligned CMM footprint for IO buffers and packed weights.
    pub fn cmm_bytes(&self) -> Result<usize, String> {
        let mut total = 0usize;
        for spec in self.inputs.iter().chain(self.outputs.iter()) {
            total = total
                .checked_add(spec.aligned_bytes()?)
                .ok_or_else(|| "cmm footprint overflow".to_string())?;
        }
        for op in &self.ops {
            let wb = align_up(op.weight_bytes()?, CMM_ALIGN)?;
            total = total
                .checked_add(wb)
                .ok_or_else(|| "cmm footprint overflow".to_string())?;
        }
        Ok(total)
    }

    /// Deterministic text representation passed to the open Neutron v7 compiler.
    pub fn encode_text(&self) -> String {
        let mut out = format!("kernel {} cores={}\n", self.name, self.core_count);
        for spec in &self.inputs {
            out.push_str(&format!(
                "in {} {} {:?}\n",
                spec.name,
                spec.dtype.name(),
                spec.shape
            ));
        }
        for spec in &self.outputs {
            out.push_str(&format!(
                "out {} {} {:?}\n",
                spec.name,
                spec.dtype.name(),
                spec.shape
            ));
        }
        for op in &self.ops {
            out.push_str(&format!("op {op:?}\n"));
        }
        out
    }
}

fn validate_op(name: &str, op: &EuOp) -> Result<(), String> {
    match *op {
        EuOp::Linear {
            m, n, k, tile_m, ..
        } if m == 0 || n == 0 || k == 0 || tile_m == 0 => {
            Err(format!("kernel '{name}' linear has zero dimension"))
        }
        EuOp::Rope {
            head_dim, n_freqs, ..
        } if n_freqs == 0 || n_freqs * 2 > head_dim => Err(format!(
            "kernel '{name}' rope n_freqs={n_freqs} exceeds head_dim={head_dim}"
        )),
        EuOp::GdnStep { one_hot_accept, .. } if !one_hot_accept => Err(format!(
            "kernel '{name}' gdn_step requires one-hot gdn_accept"
        )),
        EuOp::MoeRouter {
            n_experts, top_k, ..
        } if top_k == 0 || top_k > n_experts => Err(format!(
            "kernel '{name}' moe_router top_k={top_k} > n_experts={n_experts}"
        )),
        EuOp::QsaAttn { page_size: 0, .. } => {
            Err(format!("kernel '{name}' qsa_attn page_size is zero"))
        }
        _ => Ok(()),
    }
}
