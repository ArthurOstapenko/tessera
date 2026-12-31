//! Native Neutron v7 kernel IR, op builders, and `ax-tinyc` compiler.

pub mod kernel_ir;
#[cfg_attr(not(test), allow(dead_code))]
pub mod ops;
#[cfg(test)]
mod ops_test;

use npu_tinyc::asm::{Module, parse, print, write_axmodel};
use npu_tinyc::compile::{CodeTable, Format, MatMul};

use self::kernel_ir::{EuOp, KernelDesc, QuantFormat};

/// Compiles a validated `KernelDesc` into Neutron v7 `.axmodel` bytes.
pub trait Compiler {
    fn compile(&self, desc: &KernelDesc) -> Result<Vec<u8>, String>;
}

/// Assemble `.axasm 1` text into `.axmodel` bytes in memory.
#[allow(dead_code)]
pub(crate) fn compile_asm(source: &str) -> Result<Vec<u8>, String> {
    let module = parse(source)?;
    write_axmodel(&module)
}

/// Direct library compiler calling `ax-tinyc` in memory.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct TinycCompiler {
    pub scale: f32,
    pub codes: Option<CodeTable>,
}

impl Default for TinycCompiler {
    fn default() -> Self {
        Self {
            scale: 1.0,
            codes: None,
        }
    }
}

#[allow(dead_code)]
impl TinycCompiler {
    /// Lower a `KernelDesc` into an `ax-tinyc` assembly `Module`.
    pub(crate) fn lower_module(&self, desc: &KernelDesc) -> Result<Module, String> {
        desc.validate()?;
        if desc.ops.len() != 1 {
            return Err(format!(
                "kernel '{}' has {} ops; ax-tinyc lowers single-op kernels",
                desc.name,
                desc.ops.len()
            ));
        }
        match desc.ops[0] {
            EuOp::Linear {
                m,
                n,
                k,
                quant: QuantFormat::W4A8,
                residual: false,
                ..
            } => {
                let job = MatMul {
                    cores: u32::from(desc.core_count),
                    batch: m as u32,
                    inputs: k as u32,
                    outputs: n as u32,
                    format: Format::S8 { scale: self.scale },
                    codes: None,
                };
                job.module()
                    .map_err(|e| format!("ax-tinyc failed for '{}': {e}", desc.name))
            }
            EuOp::Linear {
                m,
                n,
                k,
                quant: QuantFormat::Code2,
                residual: false,
                ..
            } => {
                let table = self.codes.ok_or_else(|| {
                    format!("kernel '{}' requires CodeTable for Code2", desc.name)
                })?;
                let job = MatMul {
                    cores: u32::from(desc.core_count),
                    batch: m as u32,
                    inputs: k as u32,
                    outputs: n as u32,
                    format: Format::S8 { scale: self.scale },
                    codes: Some(table),
                };
                job.module()
                    .map_err(|e| format!("ax-tinyc failed for '{}': {e}", desc.name))
            }
            ref other => Err(format!(
                "ax-tinyc does not yet lower {other:?} in '{}'",
                desc.name
            )),
        }
    }

    /// Lower a `KernelDesc` into `.axasm 1` assembly text.
    pub(crate) fn emit_asm(&self, desc: &KernelDesc) -> Result<String, String> {
        print(&self.lower_module(desc)?)
    }
}

impl Compiler for TinycCompiler {
    fn compile(&self, desc: &KernelDesc) -> Result<Vec<u8>, String> {
        let module = self.lower_module(desc)?;
        write_axmodel(&module)
            .map_err(|e| format!("ax-tinyc assemble failed for '{}': {e}", desc.name))
    }
}
