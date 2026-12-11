//! bitsandbytes 4-bit codebooks and packed row decoders.

/// A float's BF16 bytes, little-endian.
fn bf16_le(x: f32) -> [u8; 2] {
    tessera_graph::Bf16::from(x).0.to_le_bytes()
}

/// Standard bitsandbytes 4-bit NF4 quantization codebook.
pub const NF4_MAP: [f32; 16] = [
    -1.0,
    -0.696_192_8,
    -0.525_073_05,
    -0.394_917_5,
    -0.284_441_38,
    -0.184_773_43,
    -0.091_050_04,
    0.0,
    0.079_580_3,
    0.160_930_2,
    0.246_112_3,
    0.337_915_24,
    0.440_709_83,
    0.562_617,
    0.722_956_84,
    1.0,
];

/// Standard bitsandbytes 4-bit FP4 quantization codebook.
pub const FP4_MAP: [f32; 16] = [
    0.0,
    0.005_208_333_5,
    0.666_666_7,
    1.0,
    0.333_333_34,
    0.5,
    0.166_666_67,
    0.25,
    0.0,
    -0.005_208_333_5,
    -0.666_666_7,
    -1.0,
    -0.333_333_34,
    -0.5,
    -0.166_666_67,
    -0.25,
];

/// Decodes one packed NF4 row into f32 using blockwise absmax.
pub fn decode_nf4_row(
    map: &[f32; 16],
    codes: &[u8],
    absmax: &[f32],
    code_nib0: usize,
    abs_elem0: usize,
    bs: usize,
    dst: &mut [f32],
) {
    for (c, out) in dst.iter_mut().enumerate() {
        let ci = code_nib0 + c;
        let byte = codes[ci / 2];
        let nib = if ci & 1 == 0 { byte >> 4 } else { byte & 0xf };
        *out = map[usize::from(nib)] * absmax[(abs_elem0 + c) / bs];
    }
}

/// Encodes one packed NF4 row to BF16 using blockwise absmax.
pub fn encode_nf4_bf16_row(
    map: &[f32; 16],
    codes: &[u8],
    absmax: &[f32],
    code_nib0: usize,
    abs_elem0: usize,
    bs: usize,
    dst: &mut [u8],
) {
    for (c, pair) in dst.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let ci = code_nib0 + c;
        let byte = codes[ci / 2];
        let nib = if ci & 1 == 0 { byte >> 4 } else { byte & 0xf };
        *pair = bf16_le(map[usize::from(nib)] * absmax[(abs_elem0 + c) / bs]);
    }
}
