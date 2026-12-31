//! Multi-stage `.axasm 1` monokernel stitcher on `open-npu-tinyc`.

use npu_tinyc::asm::{
    Argument, Code, Copy as AsmCopy, Core, Module, PARAMS, Program, Statement, StreamCode, Symbol,
};
use npu_tinyc::compile::MatMul;
use npu_tinyc::isa::{Decoded, EuId, Inst};
use npu_tinyc::regs;

/// One matmul stage inside a fused AX8860P monokernel.
#[derive(Clone, Debug)]
pub struct StageSpec {
    pub name: String,
    pub input: String,
    pub weight: String,
    pub output: String,
    pub matmul: MatMul,
}

fn push_unique_arg(list: &mut Vec<Argument>, arg: Argument) -> Result<(), String> {
    if let Some(existing) = list.iter().find(|a| a.name == arg.name) {
        if existing.element != arg.element || existing.shape != arg.shape {
            return Err(format!(
                "argument '{}' shape/type mismatch across monokernel stages",
                arg.name
            ));
        }
        return Ok(());
    }
    list.push(arg);
    Ok(())
}

fn build_slot_map(
    stage_mod: &Module,
    stage: &StageSpec,
    unified: &Module,
) -> Result<(Vec<u32>, u32), String> {
    let mut names = Vec::new();
    for region in &stage_mod.shared {
        if region.kind == 2 {
            names.push((region.name.clone(), region.name.clone()));
        }
    }
    let stage_args = [
        ("a", stage.input.as_str()),
        ("w", stage.weight.as_str()),
        ("out", stage.output.as_str()),
    ];
    for (local, target) in stage_args {
        names.push((local.to_string(), target.to_string()));
        names.push((format!("{local}_offset"), format!("{target}_offset")));
    }
    names.push((PARAMS.to_string(), PARAMS.to_string()));
    for region in &stage_mod.shared {
        if region.kind != 2 {
            names.push((region.name.clone(), region.name.clone()));
        }
    }
    let mut map = Vec::with_capacity(names.len());
    let mut params_old_slot = 0u32;
    for (old_idx, (local, target)) in names.iter().enumerate() {
        let new_ptr = unified.pointer(target)?;
        if local == PARAMS {
            params_old_slot = old_idx as u32;
        }
        map.push(new_ptr);
    }
    Ok((map, params_old_slot))
}

/// Hardware 9-bit sync register limit on Neutron v7.
const MAX_SYNC_REG: u16 = 511;

fn max_sync_reg(m: &Module) -> Result<u16, String> {
    let mut max_reg = 0u16;
    for core in &m.cores {
        for sec in &core.code {
            for st in &sec.streams {
                for &inst in &st.insts {
                    if let Decoded::Sync(op) = inst.decode()? {
                        max_reg = max_reg.max(op.reg);
                    }
                }
            }
        }
    }
    Ok(max_reg)
}

fn remap_stream(
    stream: &StreamCode,
    prefix: &str,
    slot_map: &[u32],
    params_old_slot: u32,
    const_offset: u32,
    sync_base: u16,
) -> Result<StreamCode, String> {
    let mut insts = Vec::with_capacity(stream.insts.len() + 4);
    let mut last_loaded_params = false;
    let table_words = (slot_map.len() as u32) * 2;
    for &inst in &stream.insts {
        match inst.decode()? {
            Decoded::Ldm {
                base_gpr: 0,
                offset_4b,
                ..
            } if offset_4b < table_words && offset_4b.is_multiple_of(2) => {
                let old_slot = (offset_4b / 2) as usize;
                let new_slot = slot_map[old_slot];
                let patched = (inst.0 & 0xffff_ffff) | (u64::from(new_slot * 2) << 32);
                insts.push(Inst(patched));
                last_loaded_params = old_slot as u32 == params_old_slot;
            }
            Decoded::Mv { addr, .. }
                if last_loaded_params && addr == regs::system_dma::BASE_LO && const_offset > 0 =>
            {
                insts.push(inst);
                insts.push(Inst::ldi(
                    EuId::Dispatcher,
                    regs::system_dma::ADDRESS,
                    const_offset,
                ));
                last_loaded_params = false;
            }
            Decoded::Sync(op) if sync_base > 0 => {
                let next = op
                    .reg
                    .checked_add(sync_base)
                    .filter(|&r| r <= MAX_SYNC_REG)
                    .ok_or_else(|| "monokernel exhausted 9-bit sync register bank".to_string())?;
                let mask = !(0x1ffu64 << 32);
                insts.push(Inst((inst.0 & mask) | (u64::from(next) << 32)));
                last_loaded_params = false;
            }
            _ => {
                insts.push(inst);
                last_loaded_params = false;
            }
        }
    }
    Ok(StreamCode {
        label: format!("{prefix}_{}", stream.label),
        eu: stream.eu,
        slot: stream.slot,
        insts,
    })
}

fn prefix_symbol(sym: &Symbol, prefix: &str) -> Symbol {
    let p = |s: &str| format!("{prefix}_{s}");
    match sym {
        Symbol::Source(s) => Symbol::Source(p(s)),
        Symbol::PackedLenM1(s) => Symbol::PackedLenM1(p(s)),
        Symbol::RawLenM1(s) => Symbol::RawLenM1(p(s)),
        Symbol::PackedCrc(s) => Symbol::PackedCrc(p(s)),
        Symbol::RawCrc(s) => Symbol::RawCrc(p(s)),
        Symbol::Ocm(c) => Symbol::Ocm(AsmCopy {
            name: p(&c.name),
            place: c.place,
        }),
        Symbol::Line(c) => Symbol::Line(AsmCopy {
            name: p(&c.name),
            place: c.place,
        }),
        Symbol::LinesM1(s) => Symbol::LinesM1(p(s)),
        Symbol::Offset(s) => Symbol::Offset(p(s)),
    }
}

fn append_program(
    dst: &mut Program,
    src: &Program,
    prefix: &str,
    is_first: bool,
    is_last: bool,
) -> Result<(), String> {
    for stmt in &src.statements {
        let dec = stmt.inst.decode()?;
        if !is_first
            && matches!(
                dec,
                Decoded::Mv {
                    addr: regs::dispatcher::IDMA_SRC_BASE_LO
                        | regs::dispatcher::IDMA_SRC_BASE_HI
                        | regs::dispatcher::IDMA_DST_BASE,
                    ..
                }
            )
        {
            continue;
        }
        if !is_last && matches!(dec, Decoded::Interrupt | Decoded::Exit) {
            continue;
        }
        dst.statements.push(Statement {
            label: stmt.label.as_ref().map(|l| format!("{prefix}_{l}")),
            inst: stmt.inst,
            symbol: stmt.symbol.as_ref().map(|s| prefix_symbol(s, prefix)),
        });
    }
    Ok(())
}

fn append_constants(buf: &mut Vec<u8>, chunk: &[u8]) -> u32 {
    if buf.starts_with(chunk) {
        return 0;
    }
    let rem = buf.len() % 32;
    if rem != 0 {
        buf.resize(buf.len() + (32 - rem), 0);
    }
    let off = buf.len() as u32;
    buf.extend_from_slice(chunk);
    off
}

/// Stitch multiple `MatMul` stages into one `.axasm 1` monokernel.
pub fn stitch_monokernel(name: &str, stages: &[StageSpec]) -> Result<Module, String> {
    if stages.is_empty() {
        return Err("monokernel requires at least one stage".to_string());
    }
    let cores = stages[0].matmul.cores;
    let mut lowered = Vec::with_capacity(stages.len());
    for stage in stages {
        if stage.matmul.cores != cores {
            return Err("all monokernel stages must use the same core count".to_string());
        }
        lowered.push(stage.matmul.module()?);
    }

    let mut unified = Module {
        name: name.to_string(),
        ocm: lowered[0].ocm.clone(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        shared: lowered[0].shared.clone(),
        constants: Vec::new(),
        fixed: Vec::new(),
        pointers: None,
        cores: vec![Core::default(); cores as usize],
        link: None,
    };
    let mut const_offsets = Vec::with_capacity(stages.len());
    for (stage, m) in stages.iter().zip(lowered.iter()) {
        let mut a = m.inputs[0].clone();
        a.name = stage.input.clone();
        let mut w = m.inputs[1].clone();
        w.name = stage.weight.clone();
        let mut out = m.outputs[0].clone();
        out.name = stage.output.clone();
        if m.constants != lowered[0].constants {
            return Err(format!(
                "monokernel stage '{}' has distinct constants; equal scales/tables required",
                stage.name
            ));
        }
        if cores > 1 && unified.outputs.iter().any(|o| o.name == a.name) {
            return Err(format!(
                "monokernel stage '{}' reads prior output without cross-core barrier",
                stage.name
            ));
        }
        if !unified.outputs.iter().any(|o| o.name == a.name) {
            push_unique_arg(&mut unified.inputs, a)?;
        }
        push_unique_arg(&mut unified.inputs, w)?;
        push_unique_arg(&mut unified.outputs, out)?;
        const_offsets.push(append_constants(&mut unified.constants, &m.constants));
    }

    let n_stages = stages.len();
    let mut sync_base = 0u16;
    for (idx, ((stage, m), &c_off)) in stages
        .iter()
        .zip(lowered.iter())
        .zip(const_offsets.iter())
        .enumerate()
    {
        let prefix = format!("s{idx}");
        let (slot_map, params_old) = build_slot_map(m, stage, &unified)?;
        let stage_span = max_sync_reg(m)? + 1;
        let is_first = idx == 0;
        let is_last = idx + 1 == n_stages;
        for core_idx in 0..cores as usize {
            let src_core = &m.cores[core_idx];
            let dst_core = &mut unified.cores[core_idx];
            for sec in &src_core.code {
                let mut streams = Vec::with_capacity(sec.streams.len());
                for st in &sec.streams {
                    streams.push(remap_stream(
                        st, &prefix, &slot_map, params_old, c_off, sync_base,
                    )?);
                }
                dst_core.code.push(Code {
                    name: format!("{prefix}_{}", sec.name),
                    ocm: sec.ocm.clone(),
                    stored: sec.stored,
                    streams,
                });
            }
            for src_prog in &src_core.programs {
                let dst_prog = match dst_core
                    .programs
                    .iter_mut()
                    .find(|p| p.vnpu == src_prog.vnpu)
                {
                    Some(p) => p,
                    None => {
                        dst_core.programs.push(Program {
                            vnpu: src_prog.vnpu,
                            statements: Vec::new(),
                        });
                        dst_core.programs.last_mut().expect("pushed")
                    }
                };
                append_program(dst_prog, src_prog, &prefix, is_first, is_last)?;
            }
        }
        sync_base = sync_base
            .checked_add(stage_span)
            .ok_or_else(|| "monokernel sync register bank overflow".to_string())?;
    }
    Ok(unified)
}
