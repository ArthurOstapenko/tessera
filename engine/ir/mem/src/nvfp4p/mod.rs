//! Planar group-16 NVFP4 weights: header, codes, then scales.

use crate::block::NVFP4_G16;
use crate::form::{Form, Read, form};
use crate::mxfp8::{HEADER, planar_blocks, planar_count, planar_of, planar_share};
use tessera_graph::{DType, E4M3};

/// Elements sharing one E4M3 scale.
pub const BLOCK: usize = 16;
const CODE_BYTES: usize = 8;
const BLOCK_BYTES: usize = 9;

/// Planar NVFP4 form: header, E2M1 codes, then E4M3 scales.
pub struct Nvfp4p;

/// Registered `nvfp4p` storage form.
pub const NVFP4P: Nvfp4p = Nvfp4p;

form!("nvfp4p" => NVFP4P);

fn exact_e4m3(scale: E4M3, tensor_scale: f32) -> Result<u8, String> {
    let bs = scale.to_f32();
    if !bs.is_finite() || !tensor_scale.is_finite() {
        return Err("nvfp4 scale is not finite".into());
    }
    let combined = f64::from(bs) * f64::from(tensor_scale);
    let enc = E4M3::from(combined as f32);
    let dec = enc.to_f32();
    if !dec.is_finite() || f64::from(dec) != combined {
        return Err(format!(
            "nvfp4 block scale {bs} * tensor scale {tensor_scale} = {combined} is not exact in E4M3"
        ));
    }
    Ok(if combined == 0.0 { 0 } else { enc.0 })
}

/// Converts raw 9-byte NVFP4 blocks to planar `nvfp4p` without requantizing.
pub fn from_blocks(raw: &[u8], tensor_scale: Option<f32>) -> Result<Vec<u8>, String> {
    if !raw.len().is_multiple_of(BLOCK_BYTES) {
        return Err("nvfp4 block buffer length mismatch".into());
    }
    let blocks = raw.as_chunks::<BLOCK_BYTES>().0;
    let count = blocks.len() * BLOCK;
    let mut codes = Vec::with_capacity(blocks.len() * CODE_BYTES);
    let mut scales = Vec::with_capacity(blocks.len());
    for blk in blocks {
        let scale = match tensor_scale {
            Some(ts) => exact_e4m3(E4M3(blk[0]), ts)?,
            None => blk[0],
        };
        scales.push(scale);
        codes.extend_from_slice(&blk[1..]);
    }
    Ok(planar_of(count, &codes, &scales))
}

impl Form for Nvfp4p {
    crate::form::element!("nvfp4p", F32, Decode);
    fn narrow(&self) -> bool {
        true
    }
    fn block(&self) -> usize {
        BLOCK
    }
    fn bytes(&self, elements: usize) -> usize {
        HEADER + elements.div_ceil(BLOCK) * BLOCK_BYTES
    }
    fn checks_bytes(&self) -> bool {
        true
    }
    fn count(&self, bytes: &[u8]) -> Option<usize> {
        planar_count(bytes, BLOCK, BLOCK_BYTES)
    }
    fn fits_size(&self, elements: usize, bytes: usize) -> bool {
        elements.is_multiple_of(BLOCK) && self.bytes(elements) == bytes
    }
    fn fits(&self, elements: usize, bytes: &[u8]) -> bool {
        planar_count(bytes, BLOCK, BLOCK_BYTES) == Some(elements)
    }
    fn offset(&self, index: usize) -> usize {
        match index {
            0 => 0,
            _ => HEADER + (index / BLOCK) * BLOCK_BYTES,
        }
    }
    fn elements(&self, offset: usize) -> usize {
        offset.saturating_sub(HEADER) / BLOCK_BYTES * BLOCK
    }
    fn element_bytes(&self) -> f64 {
        BLOCK_BYTES as f64 / BLOCK as f64
    }
    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        NVFP4_G16.unpack(
            &planar_blocks(bytes, index, 1, BLOCK, CODE_BYTES),
            index % BLOCK,
        )
    }
    fn pack(&self, data: &[f32]) -> Vec<u8> {
        assert!(
            data.len().is_multiple_of(BLOCK),
            "nvfp4p packs whole blocks"
        );
        from_blocks(&NVFP4_G16.pack(data), None).expect("nvfp4_g16 blocks are exact")
    }
    fn dot(&self, x: &[f32], bytes: &[u8], at: usize) -> f32 {
        assert!(at.is_multiple_of(BLOCK), "nvfp4p dot starts on a block");
        NVFP4_G16.dot(x, &planar_blocks(bytes, at, x.len(), BLOCK, CODE_BYTES), 0)
    }
    fn share(&self, bytes: &[u8], shape: [usize; 3], slice: [usize; 2]) -> Option<Vec<u8>> {
        planar_share(bytes, shape, slice, BLOCK, CODE_BYTES)
    }
}
