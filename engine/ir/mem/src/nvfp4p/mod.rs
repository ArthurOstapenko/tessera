//! Planar group-16 NVFP4 weights: header, codes, then scales.

use crate::block::{NVFP4, NVFP4_G16};
use crate::form::{Form, Read, form};
use crate::mxfp8::{HEADER, planar_blocks, planar_count, planar_of, planar_share};
use tessera_graph::DType;

/// Elements sharing one E4M3 scale.
pub const BLOCK: usize = 16;
/// Byte offset of the f32 tensor scale.
const SCALE_OFFSET: usize = 32;
const CODE_BYTES: usize = 8;
const BLOCK_BYTES: usize = 9;

/// Planar NVFP4 form: header, E2M1 codes, then E4M3 scales.
pub struct Nvfp4p;

/// Registered `nvfp4p` storage form.
pub const NVFP4P: Nvfp4p = Nvfp4p;

form!("nvfp4p" => NVFP4P);

/// Positive finite f32 tensor scale from an `nvfp4p` header.
pub fn tensor_scale(bytes: &[u8]) -> Option<f32> {
    let raw: [u8; 4] = bytes.get(SCALE_OFFSET..SCALE_OFFSET + 4)?.try_into().ok()?;
    let scale = f32::from_le_bytes(raw);
    (scale.is_finite() && scale > 0.0).then_some(scale)
}

/// Converts raw 9-byte NVFP4 blocks to planar `nvfp4p` without requantizing.
pub fn from_blocks(raw: &[u8], tensor_scale: Option<f32>) -> Result<Vec<u8>, String> {
    if !raw.len().is_multiple_of(BLOCK_BYTES) {
        return Err("nvfp4 block buffer length mismatch".into());
    }
    let scale = tensor_scale.unwrap_or(1.0);
    if !scale.is_finite() || scale <= 0.0 {
        return Err("nvfp4 tensor scale must be positive and finite".into());
    }
    let blocks = raw.as_chunks::<BLOCK_BYTES>().0;
    let count = blocks.len() * BLOCK;
    let mut codes = Vec::with_capacity(blocks.len() * CODE_BYTES);
    let mut scales = Vec::with_capacity(blocks.len());
    for blk in blocks {
        scales.push(blk[0]);
        codes.extend_from_slice(&blk[1..]);
    }
    let mut out = planar_of(count, &codes, &scales);
    out[SCALE_OFFSET..SCALE_OFFSET + 4].copy_from_slice(&scale.to_le_bytes());
    Ok(out)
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
        tensor_scale(bytes)?;
        planar_count(bytes, BLOCK, BLOCK_BYTES)
    }
    fn fits_size(&self, elements: usize, bytes: usize) -> bool {
        elements.is_multiple_of(BLOCK) && self.bytes(elements) == bytes
    }
    fn fits(&self, elements: usize, bytes: &[u8]) -> bool {
        self.count(bytes) == Some(elements)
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
        let scale = tensor_scale(bytes).expect("valid nvfp4p tensor scale");
        let blk = planar_blocks(bytes, index, 1, BLOCK, CODE_BYTES);
        let mut with_head = [0u8; 4 + BLOCK_BYTES];
        with_head[..4].copy_from_slice(&scale.to_le_bytes());
        with_head[4..].copy_from_slice(&blk);
        NVFP4.unpack(&with_head, index % BLOCK)
    }
    fn pack(&self, data: &[f32]) -> Vec<u8> {
        assert!(
            data.len().is_multiple_of(BLOCK),
            "nvfp4p packs whole blocks"
        );
        let raw = NVFP4.pack(data);
        let scale = f32::from_le_bytes(raw[..4].try_into().expect("nvfp4 head"));
        from_blocks(&raw[4..], Some(scale)).expect("nvfp4 blocks are valid")
    }
    fn dot(&self, x: &[f32], bytes: &[u8], at: usize) -> f32 {
        assert!(at.is_multiple_of(BLOCK), "nvfp4p dot starts on a block");
        let scale = tensor_scale(bytes).expect("valid nvfp4p tensor scale");
        scale * NVFP4_G16.dot(x, &planar_blocks(bytes, at, x.len(), BLOCK, CODE_BYTES), 0)
    }
    fn share(&self, bytes: &[u8], shape: [usize; 3], slice: [usize; 2]) -> Option<Vec<u8>> {
        let scale = tensor_scale(bytes)?;
        let mut out = planar_share(bytes, shape, slice, BLOCK, CODE_BYTES)?;
        out[SCALE_OFFSET..SCALE_OFFSET + 4].copy_from_slice(&scale.to_le_bytes());
        Some(out)
    }
}
