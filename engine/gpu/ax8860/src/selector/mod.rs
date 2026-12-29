//! Host-side DFlash2 bilinear candidate path selector.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Table layout inside `dflash2-selector-f16.bin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CodebookOrder {
    PredFirst,
    SuccFirst,
}

/// Parses codebook table ordering from pack metadata.
pub(crate) fn parse_order(first: &str, second: &str) -> Result<CodebookOrder, String> {
    match (first, second) {
        ("predecessor", "successor") => Ok(CodebookOrder::PredFirst),
        ("successor", "predecessor") => Ok(CodebookOrder::SuccFirst),
        _ => Err(format!(
            "unsupported selector codebook order: [{first}, {second}]"
        )),
    }
}

/// Converts IEEE 754 binary16 bits to `f32`.
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let shift = mant.leading_zeros() - 21;
        let norm_mant = (mant << shift) & 0x03ff;
        let f_exp = 113 - shift;
        return f32::from_bits(sign | (f_exp << 23) | (norm_mant << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// Predecessor and successor F16 codebooks for greedy chain selection.
pub(crate) struct Selector {
    vocab: usize,
    rank: usize,
    order: CodebookOrder,
    data: Vec<u16>,
}

impl Selector {
    /// Number of token rows per codebook table.
    pub(crate) fn vocab(&self) -> usize {
        self.vocab
    }

    /// Projection rank per codebook row.
    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    /// Table order in the backing binary.
    pub(crate) fn order(&self) -> CodebookOrder {
        self.order
    }

    /// Parses raw little-endian F16 codebook bytes into a selector.
    #[cfg(test)]
    pub(crate) fn from_bytes(
        bytes: &[u8],
        rank: usize,
        order: CodebookOrder,
    ) -> Result<Self, String> {
        let vocab = validate_layout(bytes.len(), rank)?;
        let mut data = Vec::with_capacity(bytes.len() / 2);
        for chunk in bytes.as_chunks::<2>().0 {
            data.push(u16::from_le_bytes(*chunk));
        }
        Ok(Self {
            vocab,
            rank,
            order,
            data,
        })
    }

    /// Streams `byte_len` little-endian F16 bytes from a reader.
    pub(crate) fn from_reader<R: Read>(
        mut reader: R,
        byte_len: usize,
        rank: usize,
        order: CodebookOrder,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let vocab = validate_layout(byte_len, rank)?;
        let mut data = Vec::with_capacity(byte_len / 2);
        let mut buf = [0u8; 64 * 1024];
        let mut remaining = byte_len;
        while remaining > 0 {
            let take = remaining.min(buf.len());
            reader.read_exact(&mut buf[..take])?;
            for chunk in buf[..take].as_chunks::<2>().0 {
                data.push(u16::from_le_bytes(*chunk));
            }
            remaining -= take;
        }
        Ok(Self {
            vocab,
            rank,
            order,
            data,
        })
    }

    /// Loads codebooks from disk, failing loudly on size mismatch.
    pub(crate) fn from_file(
        path: &Path,
        offset: u64,
        expected_rows: Option<usize>,
        rank: usize,
        order: CodebookOrder,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if rank == 0 {
            return Err("selector rank must be positive".into());
        }
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if offset > file_len {
            return Err(format!("selector offset {offset} exceeds file length {file_len}").into());
        }
        let avail = file_len - offset;
        let row_pair_bytes = (rank as u64)
            .checked_mul(4)
            .ok_or("selector rank byte size overflow")?;
        let byte_len_u64 = match expected_rows {
            Some(rows) => {
                if rows == 0 {
                    return Err("selector expected_rows must be positive".into());
                }
                let need = (rows as u64)
                    .checked_mul(row_pair_bytes)
                    .ok_or("selector expected byte size overflow")?;
                if avail < need || (offset == 0 && avail != need) {
                    return Err(format!(
                        "selector file size mismatch for {}: got {avail} bytes, expected {need} (rows={rows}, rank={rank})",
                        path.display()
                    )
                    .into());
                }
                need
            }
            None => {
                if avail == 0 || !avail.is_multiple_of(row_pair_bytes) {
                    return Err(format!(
                        "selector file size {avail} for {} is not a positive multiple of {row_pair_bytes} (rank={rank})",
                        path.display()
                    )
                    .into());
                }
                avail
            }
        };
        let byte_len = usize::try_from(byte_len_u64)?;
        if offset > 0 {
            file.seek(SeekFrom::Start(offset))?;
        }
        Self::from_reader(file, byte_len, rank, order)
    }

    fn table_row(&self, table: usize, tok_id: u32) -> Option<&[u16]> {
        let row = tok_id as usize;
        if row >= self.vocab {
            return None;
        }
        let stride = self.vocab * self.rank;
        let start = table * stride + row * self.rank;
        Some(&self.data[start..start + self.rank])
    }

    fn pred_row(&self, tok_id: u32) -> Option<&[u16]> {
        let table = match self.order {
            CodebookOrder::PredFirst => 0,
            CodebookOrder::SuccFirst => 1,
        };
        self.table_row(table, tok_id)
    }

    fn succ_row(&self, tok_id: u32) -> Option<&[u16]> {
        let table = match self.order {
            CodebookOrder::PredFirst => 1,
            CodebookOrder::SuccFirst => 0,
        };
        self.table_row(table, tok_id)
    }

    /// Computes `(pred[prev] * proj) . succ[cand]` in `f32`.
    pub(crate) fn select_chain(
        &self,
        anchor_tok: u32,
        proj: &[f32],
        cands: &[i32],
        base_scores: &[f32],
        (n_slots, top_k): (usize, usize),
        fallback_tok: u32,
    ) -> Result<Vec<u32>, String> {
        if n_slots == 0 || top_k == 0 {
            return Err("selector n_slots and top_k must be positive".to_string());
        }
        let need_cands = n_slots
            .checked_mul(top_k)
            .ok_or_else(|| "selector candidate count overflow".to_string())?;
        if cands.len() != need_cands {
            return Err(format!(
                "candidate count mismatch: got {}, expected {need_cands}",
                cands.len()
            ));
        }
        if base_scores.len() != need_cands {
            return Err(format!(
                "base score count mismatch: got {}, expected {need_cands}",
                base_scores.len()
            ));
        }
        if !proj.len().is_multiple_of(self.rank) {
            return Err(format!(
                "selector proj length {} is not divisible by rank {}",
                proj.len(),
                self.rank
            ));
        }
        let proj_rows = proj.len() / self.rank;
        let proj_offset = if proj_rows == n_slots + 1 {
            1
        } else if proj_rows == n_slots {
            0
        } else {
            return Err(format!(
                "selector proj row count {proj_rows} does not match n_slots {n_slots} or {}",
                n_slots + 1
            ));
        };

        let mut out = Vec::with_capacity(n_slots);
        let mut lhs = vec![0.0f32; self.rank];
        let mut prev_tok = anchor_tok;

        for slot in 0..n_slots {
            let proj_base = (slot + proj_offset) * self.rank;
            let proj_row = &proj[proj_base..proj_base + self.rank];
            let has_pred = if let Some(pred) = self.pred_row(prev_tok) {
                for d in 0..self.rank {
                    lhs[d] = f16_to_f32(pred[d]) * proj_row[d];
                }
                true
            } else {
                false
            };

            let row_base = slot * top_k;
            let mut best_id = None;
            let mut best_score = f32::NEG_INFINITY;
            for j in 0..top_k {
                let raw_id = cands[row_base + j];
                let base = base_scores[row_base + j];
                if raw_id < 0 || !base.is_finite() {
                    continue;
                }
                let cand_id = raw_id as u32;
                let Some(succ) = self.succ_row(cand_id) else {
                    continue;
                };
                let score = if has_pred {
                    let mut pair = 0.0f32;
                    for d in 0..self.rank {
                        pair += lhs[d] * f16_to_f32(succ[d]);
                    }
                    if pair.is_finite() { base + pair } else { base }
                } else {
                    base
                };
                if score.is_finite() && score > best_score {
                    best_score = score;
                    best_id = Some(cand_id);
                }
            }
            let chosen = best_id.unwrap_or(fallback_tok);
            out.push(chosen);
            prev_tok = chosen;
        }
        Ok(out)
    }
}

/// Independent per-slot argmax fallback when no selector is loaded.
pub(crate) fn select_argmax(
    cands: &[i32],
    base_scores: Option<&[f32]>,
    n_slots: usize,
    top_k: usize,
    vocab: usize,
    fallback_tok: u32,
) -> Result<Vec<u32>, String> {
    if n_slots == 0 || top_k == 0 {
        return Err("argmax n_slots and top_k must be positive".to_string());
    }
    let need = n_slots
        .checked_mul(top_k)
        .ok_or_else(|| "argmax candidate count overflow".to_string())?;
    if cands.len() != need {
        return Err(format!(
            "candidate count mismatch: got {}, expected {need}",
            cands.len()
        ));
    }
    if let Some(scores) = base_scores
        && scores.len() != need
    {
        return Err(format!(
            "base score count mismatch: got {}, expected {need}",
            scores.len()
        ));
    }

    let mut out = Vec::with_capacity(n_slots);
    for slot in 0..n_slots {
        let base = slot * top_k;
        let mut best_id = None;
        if let Some(scores) = base_scores {
            let mut best_s = f32::NEG_INFINITY;
            for j in 0..top_k {
                let raw = cands[base + j];
                let s = scores[base + j];
                if raw >= 0 && (raw as usize) < vocab && s.is_finite() && s > best_s {
                    best_s = s;
                    best_id = Some(raw as u32);
                }
            }
        } else {
            let raw = cands[base];
            if raw >= 0 && (raw as usize) < vocab {
                best_id = Some(raw as u32);
            }
        }
        out.push(best_id.unwrap_or(fallback_tok));
    }
    Ok(out)
}

fn validate_layout(byte_len: usize, rank: usize) -> Result<usize, String> {
    if rank == 0 {
        return Err("selector rank must be positive".to_string());
    }
    let row_pair_bytes = rank
        .checked_mul(4)
        .ok_or_else(|| "selector rank byte size overflow".to_string())?;
    if byte_len == 0 || !byte_len.is_multiple_of(row_pair_bytes) {
        return Err(format!(
            "selector byte length {byte_len} is not a positive multiple of {row_pair_bytes} (rank={rank})"
        ));
    }
    Ok(byte_len / row_pair_bytes)
}

#[cfg(test)]
mod selector_test;
