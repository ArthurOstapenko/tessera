//! Batch tiling and byte-offset planning for AX8860P linear kernels.

/// Hardware CMM alignment required by Neutron v7 DMA engines.
pub const CMM_ALIGN: usize = 128;

/// One row slice lowered to an `ax-tinyc` batch launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchSlice {
    pub row_start: usize,
    pub rows: usize,
    pub x_byte_offset: usize,
    pub y_byte_offset: usize,
}

/// Partition `total_rows` into supported W4A8 hardware batches (`64` and `1`).
pub fn split_batches(
    total_rows: usize,
    k: usize,
    n: usize,
    elem_bytes: usize,
) -> Result<Vec<BatchSlice>, String> {
    if k == 0 || n == 0 || elem_bytes == 0 {
        return Err("batch tiling dimensions must be non-zero".to_string());
    }
    let x_stride = k
        .checked_mul(elem_bytes)
        .ok_or_else(|| "input row stride overflow".to_string())?;
    let y_stride = n
        .checked_mul(elem_bytes)
        .ok_or_else(|| "output row stride overflow".to_string())?;
    let mut slices = Vec::new();
    let mut pos = 0usize;
    while pos < total_rows {
        let rem = total_rows - pos;
        let rows = if rem >= 64 { 64 } else { 1 };
        let x_byte_offset = pos
            .checked_mul(x_stride)
            .ok_or_else(|| "input byte offset overflow".to_string())?;
        let y_byte_offset = pos
            .checked_mul(y_stride)
            .ok_or_else(|| "output byte offset overflow".to_string())?;
        slices.push(BatchSlice {
            row_start: pos,
            rows,
            x_byte_offset,
            y_byte_offset,
        });
        pos += rows;
    }
    Ok(slices)
}

/// Compute aligned CMM workspace bytes for one W4A8 projection.
pub fn w4a8_cmm_bytes(batch: usize, k: usize, n: usize, cores: u8) -> Result<usize, String> {
    let shmem = 6usize << 20;
    let gsm = if cores > 1 { 0x30 } else { 0 };
    let x = batch
        .checked_mul(k)
        .ok_or_else(|| "x byte overflow".to_string())?;
    let w = n
        .checked_mul(k / 2)
        .ok_or_else(|| "w byte overflow".to_string())?;
    let y = batch
        .checked_mul(n)
        .ok_or_else(|| "y byte overflow".to_string())?;
    let mut total = shmem
        .checked_next_multiple_of(CMM_ALIGN)
        .ok_or_else(|| "CMM alignment overflow".to_string())?;
    for part in [gsm, x, w, y] {
        let aligned = part
            .checked_next_multiple_of(CMM_ALIGN)
            .ok_or_else(|| "CMM alignment overflow".to_string())?;
        total = total
            .checked_add(aligned)
            .ok_or_else(|| "CMM total overflow".to_string())?;
    }
    Ok(total)
}
