use npu_tinyc::compile::CodeTable;

use super::kernel_ir::{CMM_ALIGN, Dtype, EuOp, KernelDesc, QuantFormat, TensorSpec};
use super::ops::{
    LayerConfig, PREFILL_TILE_M, gdn_step_kernel, layer_kernels, linear_kernel, qsa_attn_kernel,
    rope_kernel, select_tile, silu_mul_kernel,
};
use super::{Compiler, TinycCompiler, compile_asm};

struct MockCompiler;

impl Compiler for MockCompiler {
    fn compile(&self, desc: &KernelDesc) -> Result<Vec<u8>, String> {
        desc.validate()?;
        Ok(desc.encode_text().into_bytes())
    }
}

#[test]
fn validates_hardware_constraints() {
    let ok = linear_kernel("mm", 2048, 4096, 2048, QuantFormat::Vq3, Dtype::Bf16, true);
    assert!(ok.validate().is_ok());
    assert_eq!(ok.cmm_bytes().unwrap() % CMM_ALIGN, 0);

    let mut bad_cores = ok.clone();
    bad_cores.core_count = 5;
    assert!(bad_cores.validate().is_err());

    let mut bad_rope = rope_kernel("r", 8, 16, 128, 64, 1e7);
    assert!(bad_rope.validate().is_ok());
    if let EuOp::Rope { n_freqs, .. } = &mut bad_rope.ops[0] {
        *n_freqs = 65;
    }
    assert!(bad_rope.validate().is_err());

    let bad_shape = TensorSpec::new("z", Dtype::F32, vec![usize::MAX, 2]);
    assert!(bad_shape.bytes().is_err());
    assert!(silu_mul_kernel("act", 8, 2048).validate().is_ok());
    assert_eq!(
        (select_tile(1), select_tile(1024), select_tile(4096)),
        (1, 1024, PREFILL_TILE_M)
    );
}

#[test]
fn checks_attention_contracts() {
    let mut gdn = gdn_step_kernel("g", 8, 32, 128, QuantFormat::NvFp4);
    assert!(gdn.validate().is_ok());
    if let EuOp::GdnStep { one_hot_accept, .. } = &mut gdn.ops[0] {
        *one_hot_accept = false;
    }
    assert!(gdn.validate().is_err());

    let qsa = qsa_attn_kernel("q", 8, 10, 16, 2, 128, 256, 4096);
    assert!(qsa.validate().is_ok());
    let tail = qsa
        .inputs
        .iter()
        .find(|t| t.name == "qsa_raw_tail")
        .unwrap();
    assert_eq!(tail.shape, vec![4096, 10, 4, 128]);
}

#[test]
fn compiles_layer_plan() {
    let cfg = LayerConfig {
        hidden: 2048,
        ffn: 6144,
        n_heads: 16,
        n_kv_heads: 2,
        head_dim: 128,
        rope_freqs: 32,
        n_experts: 64,
        top_k: 8,
        page_size: 256,
        pages: 4096,
        quant: QuantFormat::Vq3,
        eps: 1e-6,
    };
    let gdn_layer = layer_kernels("l0", 8, false, cfg);
    let qsa_layer = layer_kernels("l3", 4096, true, cfg);
    assert_eq!(gdn_layer.len(), 5);
    assert_eq!(qsa_layer.len(), 6);
    let compiler = MockCompiler;
    for k in gdn_layer.iter().chain(qsa_layer.iter()) {
        let blob = compiler.compile(k).unwrap();
        assert!(!blob.is_empty());
    }
}

#[test]
fn compiles_w4a8_linear() {
    let tinyc = TinycCompiler::default();
    let mm = linear_kernel("w4a8", 64, 4096, 2048, QuantFormat::W4A8, Dtype::U8, false);
    let asm = tinyc.emit_asm(&mm).unwrap();
    assert!(asm.starts_with(".axasm 1\n"));
    assert_eq!(compile_asm(&asm).unwrap(), tinyc.compile(&mm).unwrap());

    let c2_compiler = TinycCompiler {
        scale: 1.0,
        codes: Some(CodeTable([0x1234; 256])),
    };
    let c2 = linear_kernel("c2", 64, 4096, 2048, QuantFormat::Code2, Dtype::U8, false);
    assert!(c2_compiler.compile(&c2).unwrap().len() > 1024);

    let vq3 = linear_kernel("vq3", 64, 4096, 2048, QuantFormat::Vq3, Dtype::Bf16, false);
    assert!(tinyc.compile(&vq3).is_err());
    assert_eq!(Dtype::Fp8E4m3.byte_width(), 1);
    for q in [
        QuantFormat::S4,
        QuantFormat::Nf4Fp8Lut,
        QuantFormat::Lm16Fp8Lut,
    ] {
        assert!(!q.name().is_empty() && q.packed_bytes(4096).unwrap() > 0);
    }
    let copy = EuOp::SdmaCopy {
        bytes: 128,
        hfm_dec: false,
    };
    assert_eq!(copy.weight_bytes().unwrap(), 0);
}
