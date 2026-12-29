//! AX8860P decode, verify8, and DFlash execution engine.

use super::gguf::*;
use crate::runner::CmmPool;

pub(super) struct StepSlots {
    pub(super) res_in: Option<(u64, usize)>,
    pub(super) ple_embd: Option<(u64, usize)>,
    pub(super) state_active: Option<(u64, usize)>,
    pub(super) positions: Option<(u64, usize)>,
    pub(super) prefix: Option<(u64, usize)>,
    pub(super) kv_length: Option<(u64, usize)>,
    pub(super) query_count: Option<(u64, usize)>,
    pub(super) valid_tokens: Option<(u64, usize)>,
    pub(super) q_cos: Option<(u64, usize)>,
    pub(super) q_sin: Option<(u64, usize)>,
    pub(super) gdn_state: Option<(u64, usize)>,
    pub(super) gdn_state_fold: Option<(u64, usize)>,
    pub(super) gdn_state_idx: Option<usize>,
    pub(super) gdn_state_fold_idx: Option<usize>,
    pub(super) gdn_accept: Option<(u64, usize)>,
    pub(super) gdn_conv: Option<(u64, usize)>,
    pub(super) ple_state: Option<(u64, usize)>,
    pub(super) gdn_state_sel: Option<(u64, usize)>,
    pub(super) gdn_conv_sel: Option<(u64, usize)>,
    pub(super) qsa_raw_tail: Option<(u64, usize)>,
    pub(super) qsa_tail_rows_out: Option<(u64, usize)>,
    pub(super) cos_block_base: Option<(u64, usize)>,
    pub(super) index_cos: Option<(u64, usize)>,
    pub(super) index_sin: Option<(u64, usize)>,
    pub(super) ple_tmp: Option<(u64, usize)>,
    pub(super) feat_out: Option<(u64, usize)>,
    pub(super) feat_rows_out: Option<(u64, usize)>,
    pub(super) ple_state_rows_out: Option<(u64, usize)>,
    pub(super) gdn_conv_rows: [Option<(u64, usize)>; 8],
    pub(super) gdn_rec_in: Option<(u64, usize)>,
    pub(super) gdn_rec_out: Option<(u64, usize)>,
    pub(super) gdn_rec_in_idx: Option<usize>,
    pub(super) gdn_rec_out_idx: Option<usize>,
    pub(super) cache_location: Option<(u64, usize)>,
}

pub(super) struct Engine {
    pub(super) ctx: tessera_gpukit::ax8860::Context,
    pub(super) dflash: bool,
    pub(super) state_active_zero: bool,
    pub(super) diag: bool,
    pub(super) dflash_trace: bool,
    pub(super) swap_gdn_rec: bool,
    pub(super) rope: Vec<u8>,
    pub(super) ple: Option<PleConfig>,
    pub(super) gguf_file: Option<std::fs::File>,
    pub(super) slots: StepSlots,
    pub(super) loop_model: tessera_gpukit::ax8860::Kernel,
    pub(super) loop_in: Vec<u64>,
    pub(super) loop_out: Vec<u64>,
    pub(super) head_model: tessera_gpukit::ax8860::Kernel,
    pub(super) head_in: Vec<u64>,
    pub(super) head_out: Vec<u64>,
    pub(super) dfl_model: Option<tessera_gpukit::ax8860::Kernel>,
    pub(super) dfl_in: Vec<u64>,
    pub(super) dfl_out: Vec<u64>,
    pub(super) dfl_selector: Option<crate::selector::Selector>,
    pub(super) ver_probe: Vec<(String, u64, usize)>,
    pub(super) _pool: CmmPool<'static>,
}

impl Engine {
    pub(super) fn reset_state(&self) -> Result<(), Box<dyn std::error::Error>> {
        use tessera_gpukit::device::Device;
        for (ptr, sz) in [
            self.slots.gdn_state,
            self.slots.gdn_state_fold,
            self.slots.gdn_accept,
            self.slots.gdn_conv,
            self.slots.ple_state,
            self.slots.gdn_state_sel,
            self.slots.gdn_conv_sel,
            self.slots.qsa_raw_tail,
            self.slots.qsa_tail_rows_out,
            self.slots.ple_tmp,
            self.slots.feat_out,
            self.slots.feat_rows_out,
            self.slots.ple_state_rows_out,
            self.slots.gdn_rec_in,
            self.slots.gdn_rec_out,
        ]
        .into_iter()
        .flatten()
        {
            self.ctx.zero(ptr, sz)?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        for slot in self.slots.gdn_conv_rows.into_iter().flatten() {
            self.ctx.zero(slot.0, slot.1)?;
            self.ctx.flush_cache(slot.0, slot.1)?;
        }
        if self.dfl_in.len() >= 9 {
            for &idx in &[7usize, 8usize] {
                let sz = 5 * 2 * 2048 * 128 * 2;
                let _ = self.ctx.zero(self.dfl_in[idx], sz);
                self.ctx.flush_cache(self.dfl_in[idx], sz)?;
            }
        }
        Ok(())
    }

    pub(super) fn commit_verify_state(
        &mut self,
        base_pos: i32,
        accepted: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use tessera_gpukit::device::Device;
        let n_acc = accepted.clamp(1, 8);
        let k = n_acc - 1;
        if let (Some((src, ssz)), Some((dst, dsz))) =
            (self.slots.gdn_conv_rows[k], self.slots.gdn_conv)
        {
            let len = ssz.min(dsz);
            self.ctx.invalidate_cache(src, len)?;
            if let (Some(sm), Some(dm)) = (self.ctx.mapped(src, len), self.ctx.mapped(dst, len)) {
                unsafe { std::ptr::copy_nonoverlapping(sm.as_ptr(), dm.as_ptr(), len) };
                self.ctx.flush_cache(dst, len)?;
            }
        }
        if let (Some((src, ssz)), Some((dst, dsz))) =
            (self.slots.ple_state_rows_out, self.slots.ple_state)
        {
            let stride = dsz;
            let off = k * stride;
            if off + stride <= ssz {
                self.ctx.invalidate_cache(src + off as u64, stride)?;
                if let (Some(sm), Some(dm)) =
                    (self.ctx.mapped(src, ssz), self.ctx.mapped(dst, stride))
                {
                    unsafe {
                        std::ptr::copy_nonoverlapping(sm.as_ptr().add(off), dm.as_ptr(), stride)
                    };
                    self.ctx.flush_cache(dst, stride)?;
                }
            }
        }
        if let (Some((src, ssz)), Some((dst, dsz))) =
            (self.slots.qsa_tail_rows_out, self.slots.qsa_raw_tail)
        {
            let row_bytes = 10 * 4 * 128 * 2;
            if ssz >= 8 * row_bytes && dsz >= 4096 * row_bytes {
                self.ctx.invalidate_cache(src, 8 * row_bytes)?;
                if let (Some(sm), Some(dm)) = (
                    self.ctx.mapped(src, 8 * row_bytes),
                    self.ctx.mapped(dst, dsz),
                ) {
                    let s = unsafe { std::slice::from_raw_parts(sm.as_ptr(), 8 * row_bytes) };
                    let d = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), dsz) };
                    for r in 0..n_acc {
                        let page = ((base_pos + r as i32).max(0) / 256) as usize % 4096;
                        let s_off = r * row_bytes;
                        let d_off = page * row_bytes;
                        d[d_off..d_off + row_bytes].copy_from_slice(&s[s_off..s_off + row_bytes]);
                        self.ctx.flush_cache(dst + d_off as u64, row_bytes)?;
                    }
                }
            }
        }
        // Swap gdn_state and gdn_state_fold pointers in O(1).
        if let (Some(si), Some(fi)) = (self.slots.gdn_state_idx, self.slots.gdn_state_fold_idx) {
            self.loop_in.swap(si, fi);
            std::mem::swap(&mut self.slots.gdn_state, &mut self.slots.gdn_state_fold);
        }
        if self.swap_gdn_rec
            && let (Some(ri), Some(ro)) = (self.slots.gdn_rec_in_idx, self.slots.gdn_rec_out_idx)
        {
            self.loop_in.swap(ri, ro);
            std::mem::swap(&mut self.slots.gdn_rec_in, &mut self.slots.gdn_rec_out);
        } else if let (Some((src, ssz)), Some((dst, dsz))) =
            (self.slots.gdn_rec_out, self.slots.gdn_rec_in)
        {
            let len = ssz.min(dsz);
            self.ctx.invalidate_cache(src, len)?;
            if let (Some(sm), Some(dm)) = (self.ctx.mapped(src, len), self.ctx.mapped(dst, len)) {
                unsafe { std::ptr::copy_nonoverlapping(sm.as_ptr(), dm.as_ptr(), len) };
                self.ctx.flush_cache(dst, len)?;
            }
        }
        Ok(())
    }

    pub(super) fn write_token_embds(&self, toks: &[u32]) -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::FileExt;
        use tessera_gpukit::device::Device;

        let Some(ref file) = self.gguf_file else {
            return Ok(());
        };
        let Some((ptr, sz)) = self.slots.res_in else {
            return Ok(());
        };
        let row_bytes = 4 * 2048 * 4;
        let max_rows = (sz / row_bytes).max(1);
        let n_rows = toks.len().min(max_rows);
        let write_len = (n_rows * row_bytes).min(sz);
        let mapped = self.ctx.mapped(ptr, write_len).ok_or("res_in unmapped")?;
        let dst = unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr(), write_len) };
        let mut bf16_row = [0u8; TOKEN_EMBD_ROW_BYTES as usize];
        for (r, &tok_id) in toks.iter().take(n_rows).enumerate() {
            let clamped = u64::from(tok_id).min(TOKEN_EMBD_VOCAB - 1);
            file.read_exact_at(
                &mut bf16_row,
                TOKEN_EMBD_OFFSET + clamped * TOKEN_EMBD_ROW_BYTES,
            )?;
            let row_base = r * row_bytes;
            for (i, pair) in bf16_row.as_chunks::<2>().0.iter().enumerate() {
                let f_bits = (u16::from_le_bytes(*pair) as u32) << 16;
                let fb = f_bits.to_le_bytes();
                for branch in 0..4usize {
                    let off = row_base + (branch * 2048 + i) * 4;
                    if off + 4 <= write_len {
                        dst[off..off + 4].copy_from_slice(&fb);
                    }
                }
            }
        }
        self.ctx.flush_cache(ptr, write_len)?;
        Ok(())
    }

    pub(super) fn write_ple_embds(
        &self,
        history: &[u32],
        q: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::FileExt;
        use tessera_gpukit::device::Device;

        let (Some(ple), Some(file), Some((ptr, sz))) =
            (&self.ple, &self.gguf_file, self.slots.ple_embd)
        else {
            return Ok(());
        };
        let row_out_bytes = ple.offsets.len() * ple.row_elems * 2;
        let write_len = (q * row_out_bytes).min(sz);
        let mapped = self.ctx.mapped(ptr, write_len).ok_or("ple_embd unmapped")?;
        let dst = unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr(), write_len) };
        let mut row_buf = [0u8; PLE_ROW_BYTES as usize];
        let mut cursor = 0usize;
        let base_len = history.len().saturating_sub(q);
        for slot in 0..q {
            let end = (base_len + slot + 1).min(history.len());
            let row_ids = ple.row_ids(&history[..end]);
            for rid in row_ids {
                file.read_exact_at(&mut row_buf, PLE_OFFSET + rid * PLE_ROW_BYTES)?;
                for block in 0..4usize {
                    let base = block * 34;
                    let scale = f16_to_f32(u16::from_le_bytes([row_buf[base], row_buf[base + 1]]));
                    for &qb in &row_buf[base + 2..base + 34] {
                        if cursor + 2 <= write_len {
                            let v = (qb as i8) as f32 * scale;
                            dst[cursor..cursor + 2].copy_from_slice(&f32_to_bf16_le(v));
                            cursor += 2;
                        }
                    }
                }
            }
        }
        self.ctx.flush_cache(ptr, write_len)?;
        Ok(())
    }

    pub(super) fn write_step_state(
        &self,
        pos: i32,
        kv_len: i32,
        toks: &[u32],
        history: &[u32],
        prev_accepted: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use tessera_gpukit::device::Device;
        self.write_token_embds(toks)?;
        let q: i32 = if self.dflash {
            toks.len().clamp(1, 8) as i32
        } else {
            1
        };
        self.write_ple_embds(history, q as usize)?;
        if pos < 0 || kv_len < 1 {
            return Err(format!("invalid state: pos={pos} kv_len={kv_len} q={q}").into());
        }
        if let Some((ptr, sz)) = self.slots.state_active {
            let active = if pos > 0 && !self.state_active_zero {
                1.0f32
            } else {
                0.0f32
            };
            let bytes = active.to_le_bytes();
            let take = bytes.len().min(sz);
            self.ctx.upload(ptr, &bytes[..take])?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.prefix {
            self.ctx.upload(ptr, &pos.to_le_bytes())?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.kv_length {
            let eff_kv = (pos + q).max(kv_len);
            self.ctx.upload(ptr, &eff_kv.to_le_bytes())?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.query_count {
            self.ctx.upload(ptr, &q.to_le_bytes())?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.valid_tokens {
            self.ctx.upload(ptr, &q.to_le_bytes())?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.gdn_accept {
            let mut bytes = [0u8; 32];
            if prev_accepted > 0 {
                let k = (prev_accepted - 1).min(7);
                bytes[k * 4..k * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
            }
            let take = bytes.len().min(sz);
            self.ctx.upload(ptr, &bytes[..take])?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.positions {
            let n_pos = if self.dflash { 8i32 } else { 1i32 };
            let mut bytes = Vec::with_capacity((n_pos as usize) * 4);
            for off in 0..n_pos {
                bytes.extend_from_slice(&(pos + off.min(q - 1)).to_le_bytes());
            }
            let take = bytes.len().min(sz);
            self.ctx.upload(ptr, &bytes[..take])?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.cache_location {
            let page = pos.max(0) / 256;
            let page_off = pos.max(0) % 256;
            let mut bytes = [0u8; 8];
            bytes[0..4].copy_from_slice(&page.to_le_bytes());
            bytes[4..8].copy_from_slice(&page_off.to_le_bytes());
            let take = bytes.len().min(sz);
            self.ctx.upload(ptr, &bytes[..take])?;
            self.ctx.flush_cache(ptr, sz)?;
        }
        if let Some((ptr, sz)) = self.slots.cos_block_base {
            let blk = pos.max(0) / 4;
            let bytes = blk.to_le_bytes();
            self.ctx.upload(ptr, &bytes)?;
            self.ctx.flush_cache(ptr, sz.min(64))?;
        }
        if self.rope.len() >= 2 * ROPE_HALF_BYTES {
            let blk = (pos.max(0) / 4) as usize;
            for (slot, is_sin) in [(self.slots.index_cos, false), (self.slots.index_sin, true)] {
                self.write_rope_rows(slot, 4, is_sin, |off| ((blk + off) * 4) % ROPE_POSITIONS)?;
            }
            let n_rope = if self.dflash { 8usize } else { 1usize };
            for (slot, is_sin) in [(self.slots.q_cos, false), (self.slots.q_sin, true)] {
                self.write_rope_rows(slot, n_rope, is_sin, |off| {
                    ((pos + (off as i32).min(q - 1)).max(0) as usize) % ROPE_POSITIONS
                })?;
            }
        }
        Ok(())
    }

    fn write_rope_rows(
        &self,
        slot: Option<(u64, usize)>,
        count: usize,
        is_sin: bool,
        row_at: impl Fn(usize) -> usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use tessera_gpukit::device::Device;
        let Some((ptr, sz)) = slot else {
            return Ok(());
        };
        let take = (count * 64).min(sz);
        if let Some(m) = self.ctx.mapped(ptr, take) {
            let dst = unsafe { std::slice::from_raw_parts_mut(m.as_ptr(), take) };
            let half = if is_sin { ROPE_HALF_BYTES } else { 0 };
            for off in 0..count {
                let base = off * 64;
                if base + 64 <= take {
                    let r_off = half + row_at(off) * ROPE_ROW_F32_BYTES;
                    dst[base..base + 64].copy_from_slice(&f32_row_bf16(
                        &self.rope[r_off..r_off + ROPE_ROW_F32_BYTES],
                    ));
                }
            }
            self.ctx.flush_cache(ptr, take)?;
        }
        Ok(())
    }

    pub(super) fn read_draft_score0(&self) -> f32 {
        use tessera_gpukit::device::Device;
        let Some(&ptr) = self.dfl_out.get(5) else {
            return 0.0;
        };
        let _ = self.ctx.invalidate_cache(ptr, 4);
        if let Some(m) = self.ctx.mapped(ptr, 4) {
            let s = unsafe { std::slice::from_raw_parts(m.as_ptr(), 4) };
            return f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        }
        0.0
    }

    pub(super) fn read_draft_tokens(&self, anchor_tok: u32, mask_id: u32) -> [u32; 7] {
        use tessera_gpukit::device::Device;
        let mut out = [mask_id; 7];
        let (Some(dfl), Some(&id_ptr), Some(id_sp)) = (
            self.dfl_model.as_ref(),
            self.dfl_out.get(4),
            self.dfl_model.as_ref().and_then(|m| m.outputs().get(4)),
        ) else {
            return out;
        };
        let n_slots = 7usize;
        let top_k = id_sp
            .shape
            .get(1)
            .copied()
            .filter(|&k| k > 0)
            .map_or(16usize, |k| k as usize);
        let count = n_slots * top_k;
        let sz = count * 4;
        if (id_sp.bytes as usize) < sz {
            return out;
        }
        let _ = self.ctx.invalidate_cache(id_ptr, sz);
        let Some(id_m) = self.ctx.mapped(id_ptr, sz) else {
            return out;
        };
        let ids_raw = unsafe { std::slice::from_raw_parts(id_m.as_ptr(), sz) };
        let mut cands = Vec::with_capacity(count);
        for c in ids_raw.as_chunks::<4>().0 {
            cands.push(i32::from_le_bytes(*c));
        }
        let scores_opt = self.dfl_out.get(5).and_then(|&sp| {
            let _ = self.ctx.invalidate_cache(sp, sz);
            self.ctx.mapped(sp, sz).map(|m| {
                let raw = unsafe { std::slice::from_raw_parts(m.as_ptr(), sz) };
                let mut v = Vec::with_capacity(count);
                for c in raw.as_chunks::<4>().0 {
                    v.push(f32::from_le_bytes(*c));
                }
                v
            })
        });
        if let (Some(sel), Some(scores), Some(&proj_ptr), Some(proj_sp)) = (
            self.dfl_selector.as_ref(),
            scores_opt.as_ref(),
            self.dfl_out.get(3),
            dfl.outputs().get(3),
        ) {
            let proj_bytes = proj_sp.bytes as usize;
            if proj_bytes >= n_slots * sel.rank() * 4 && proj_bytes.is_multiple_of(4) {
                let _ = self.ctx.invalidate_cache(proj_ptr, proj_bytes);
                if let Some(pm) = self.ctx.mapped(proj_ptr, proj_bytes) {
                    let raw = unsafe { std::slice::from_raw_parts(pm.as_ptr(), proj_bytes) };
                    let mut proj = Vec::with_capacity(proj_bytes / 4);
                    for c in raw.as_chunks::<4>().0 {
                        proj.push(f32::from_le_bytes(*c));
                    }
                    match sel.select_chain(
                        anchor_tok,
                        &proj,
                        &cands,
                        scores,
                        (n_slots, top_k),
                        mask_id,
                    ) {
                        Ok(chosen) => {
                            out.copy_from_slice(&chosen[..n_slots]);
                            return out;
                        }
                        Err(err) => {
                            eprintln!("  [warn] dflash selector error: {err}; falling back");
                        }
                    }
                }
            }
        }
        if let Ok(chosen) = crate::selector::select_argmax(
            &cands,
            scores_opt.as_deref(),
            n_slots,
            top_k,
            TOKEN_EMBD_VOCAB as usize,
            mask_id,
        ) {
            out.copy_from_slice(&chosen[..n_slots]);
        }
        out
    }

    pub(super) fn run_dflash_draft(
        &self,
        inj_pos: i32,
        inj_len: usize,
        anchor_tok: u32,
        mask_id: u32,
    ) -> Result<[u32; 7], Box<dyn std::error::Error>> {
        use tessera_gpukit::device::Device;
        let Some(ref dfl) = self.dfl_model else {
            return Ok([mask_id; 7]);
        };
        if self.dfl_in.len() >= 9 {
            // [00] feats: transpose [5, 8, 2048] -> [8, 10240] bf16
            if let Some((fp, fsz)) = self.slots.feat_rows_out {
                let _ = self.ctx.invalidate_cache(fp, fsz);
                let dst_ptr = self.dfl_in[0];
                let dst_sz = 8 * 10240 * 2;
                if fsz >= dst_sz
                    && let (Some(sm), Some(dm)) = (
                        self.ctx.mapped(fp, dst_sz),
                        self.ctx.mapped(dst_ptr, dst_sz),
                    )
                {
                    let src = unsafe { std::slice::from_raw_parts(sm.as_ptr(), dst_sz) };
                    let dst = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), dst_sz) };
                    let row_bytes = 2048 * 2;
                    let valid_r = inj_len.clamp(1, 8);
                    for l in 0..5usize {
                        for r in 0..8usize {
                            let d_off = (r * 5 + l) * row_bytes;
                            if r < valid_r {
                                let s_off = (l * 8 + r) * row_bytes;
                                dst[d_off..d_off + row_bytes]
                                    .copy_from_slice(&src[s_off..s_off + row_bytes]);
                            } else {
                                dst[d_off..d_off + row_bytes].fill(0);
                            }
                        }
                    }
                    let _ = self.ctx.flush_cache(dst_ptr, dst_sz);
                }
            }
            // [01] emb: BF16 embeddings for [newly_accepted_anchor, MASK x 7]
            if let Some(ref file) = self.gguf_file {
                use std::os::unix::fs::FileExt;
                let dst_ptr = self.dfl_in[1];
                let dst_sz = 8 * 2048 * 2;
                if let Some(dm) = self.ctx.mapped(dst_ptr, dst_sz) {
                    let dst = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), dst_sz) };
                    let mut draft_emb = [mask_id; 8];
                    draft_emb[0] = anchor_tok;
                    for (r, &tid) in draft_emb.iter().enumerate() {
                        let clamped = u64::from(tid).min(TOKEN_EMBD_VOCAB - 1);
                        let off = r * (TOKEN_EMBD_ROW_BYTES as usize);
                        let _ = file.read_exact_at(
                            &mut dst[off..off + TOKEN_EMBD_ROW_BYTES as usize],
                            TOKEN_EMBD_OFFSET + clamped * TOKEN_EMBD_ROW_BYTES,
                        );
                    }
                    let _ = self.ctx.flush_cache(dst_ptr, dst_sz);
                }
            }
            // [02] bias: [8, 2064] f32 with Mask::Back(2047) sliding-window eviction
            {
                let dst_ptr = self.dfl_in[2];
                let dst_sz = 8 * 2064 * 4;
                if let Some(dm) = self.ctx.mapped(dst_ptr, dst_sz) {
                    let dst = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), dst_sz) };
                    let neg = (-1.0e4f32).to_le_bytes();
                    let zero = 0.0f32.to_le_bytes();
                    let inj_u = inj_pos.max(0) as usize;
                    let inj_valid = inj_len.clamp(1, 8);
                    let ring_full = inj_u >= 2048;
                    let ring_head = inj_u % 2048;
                    for r in 0..8usize {
                        let mask_oldest = inj_valid + r + 1;
                        let q_pos = inj_u + inj_valid + r;
                        for c in 0..2064usize {
                            let valid = if c < 2048 {
                                if ring_full {
                                    let age = (c + 2048 - ring_head) % 2048;
                                    age >= mask_oldest
                                } else {
                                    c < inj_u && q_pos - c < 2048
                                }
                            } else if c < 2056 {
                                c < 2048 + inj_valid
                            } else {
                                (c - 2056) <= r
                            };
                            let off = (r * 2064 + c) * 4;
                            dst[off..off + 4].copy_from_slice(if valid { &zero } else { &neg });
                        }
                    }
                    let _ = self.ctx.flush_cache(dst_ptr, dst_sz);
                }
            }
            // [03..06] DFlash2 head_dim=128 RoPE (64 distinct freqs, theta=1e7)
            let pos_after = inj_pos + inj_len.clamp(1, 8) as i32;
            for (slot, (base_pos, is_sin)) in [
                (3usize, (inj_pos, false)),
                (4usize, (inj_pos, true)),
                (5usize, (pos_after, false)),
                (6usize, (pos_after, true)),
            ] {
                let dst_ptr = self.dfl_in[slot];
                let dst_sz = 8 * 64 * 4;
                if let Some(dm) = self.ctx.mapped(dst_ptr, dst_sz) {
                    let dst = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), dst_sz) };
                    for r in 0..8usize {
                        let p = (base_pos + r as i32).max(0) as f64;
                        let d_off = r * 64 * 4;
                        for i in 0..64usize {
                            let inv = 10_000_000.0f64.powf(-((2 * i) as f64) / 128.0);
                            let angle = p * inv;
                            let val = (if is_sin { angle.sin() } else { angle.cos() }) as f32;
                            dst[d_off + i * 4..d_off + i * 4 + 4]
                                .copy_from_slice(&val.to_le_bytes());
                        }
                    }
                    self.ctx.flush_cache(dst_ptr, dst_sz)?;
                }
            }
        }
        self.ctx.run_sync(dfl, &self.dfl_in, &self.dfl_out)?;
        // Copy accepted rows 0..inj_len with % 2048 ring wrap.
        if self.dfl_in.len() >= 9 && self.dfl_out.len() >= 2 {
            let n_rows = inj_len.clamp(1, 8);
            let row_bytes = 128 * 2;
            for (out_i, in_i) in [(0usize, 7usize), (1usize, 8usize)] {
                let s_ptr = self.dfl_out[out_i];
                let d_ptr = self.dfl_in[in_i];
                let s_sz = 5 * 2 * 8 * row_bytes;
                let d_sz = 5 * 2 * 2048 * row_bytes;
                self.ctx.invalidate_cache(s_ptr, s_sz)?;
                if let (Some(sm), Some(dm)) =
                    (self.ctx.mapped(s_ptr, s_sz), self.ctx.mapped(d_ptr, d_sz))
                {
                    let src = unsafe { std::slice::from_raw_parts(sm.as_ptr(), s_sz) };
                    let dst = unsafe { std::slice::from_raw_parts_mut(dm.as_ptr(), d_sz) };
                    for r in 0..n_rows {
                        let win_pos = ((inj_pos + r as i32).max(0) as usize) % 2048;
                        for h in 0..10usize {
                            let s_off = (h * 8 + r) * row_bytes;
                            let d_off = (h * 2048 + win_pos) * row_bytes;
                            dst[d_off..d_off + row_bytes]
                                .copy_from_slice(&src[s_off..s_off + row_bytes]);
                            self.ctx.flush_cache(d_ptr + d_off as u64, row_bytes)?;
                        }
                    }
                }
            }
        }
        if self.diag && inj_pos <= 6 {
            for (i, (&ptr, sp)) in self.dfl_out.iter().zip(dfl.outputs()).enumerate() {
                let take = (sp.bytes as usize).clamp(4, 64);
                let _ = self.ctx.invalidate_cache(ptr, take);
                if let Some(m) = self.ctx.mapped(ptr, take) {
                    let s = unsafe { std::slice::from_raw_parts(m.as_ptr(), take) };
                    let vals: Vec<i32> = s
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .take(8)
                        .map(|c| i32::from_le_bytes(*c))
                        .collect();
                    eprintln!("  [dfl_out {i:02}] i32={vals:?}");
                }
            }
        }
        Ok(self.read_draft_tokens(anchor_tok, mask_id))
    }

    pub(super) fn prefill_batch(
        &self,
        pos: i32,
        kv_len: i32,
        toks: &[u32],
        history: &[u32],
        prev_accepted: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.write_step_state(pos, kv_len, toks, history, prev_accepted)?;
        self.ctx
            .run_sync(&self.loop_model, &self.loop_in, &self.loop_out)?;
        Ok(())
    }

    pub(super) fn step_batch(
        &self,
        pos: i32,
        kv_len: i32,
        toks: &[u32],
        history: &[u32],
        prev_accepted: usize,
    ) -> Result<(f64, Vec<i32>), Box<dyn std::error::Error>> {
        use std::time::Instant;
        use tessera_gpukit::device::Device;

        let tok_id = *toks.first().unwrap_or(&0);
        self.write_step_state(pos, kv_len, toks, history, prev_accepted)?;
        let t0 = Instant::now();
        self.ctx
            .run_sync(&self.loop_model, &self.loop_in, &self.loop_out)?;
        self.ctx
            .run_sync(&self.head_model, &self.head_in, &self.head_out)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

        if self.diag && pos == 0 && self.dflash {
            for (name, ptr, sz) in &self.ver_probe {
                let _ = self.ctx.invalidate_cache(*ptr, *sz);
                if let Some(m) = self.ctx.mapped(*ptr, *sz) {
                    let s = unsafe { std::slice::from_raw_parts(m.as_ptr(), *sz) };
                    let nz_bytes = s.iter().filter(|&&b| b != 0).count();
                    if nz_bytes > 0 {
                        eprintln!("  [probe pos=0] {name} bytes={sz} nz_bytes={nz_bytes}");
                    }
                }
            }
        }
        if self.diag && pos <= 6 {
            let mut in_stat = (0.0f32, 0.0f32, 0usize, 0usize);
            if let Some((in0, sz)) = self.slots.res_in {
                let mut raw = vec![0u8; sz];
                self.ctx.download(in0, &mut raw)?;
                in_stat = f32_stats(&raw);
            }
            let mut res_stat = (0.0f32, 0.0f32, 0usize, 0usize);
            if let Some(&loop_out0) = self.loop_out.first() {
                let sz = self.loop_model.outputs()[0].bytes.max(64) as usize;
                self.ctx.invalidate_cache(loop_out0, sz)?;
                let mut raw = vec![0u8; sz];
                self.ctx.download(loop_out0, &mut raw)?;
                res_stat = f32_stats(&raw);
            }
            let mut gdn_stat = (0.0f32, 0.0f32, 0usize, 0usize);
            if let Some((gp, gsz)) = self.slots.gdn_state {
                let take = gsz.min(1024 * 1024);
                let _ = self.ctx.invalidate_cache(gp, take);
                let mut raw = vec![0u8; take];
                if self.ctx.download(gp, &mut raw).is_ok() {
                    gdn_stat = f32_stats(&raw);
                }
            }
            let mut fold_nz = 0usize;
            if let Some((fp, fsz)) = self.slots.gdn_state_fold {
                let take = fsz.min(1024 * 1024);
                let _ = self.ctx.invalidate_cache(fp, take);
                let mut raw = vec![0u8; take];
                if self.ctx.download(fp, &mut raw).is_ok() {
                    fold_nz = f32_stats(&raw).3;
                }
            }
            let mut conv_nz = 0usize;
            if let Some((cp, csz)) = self.slots.gdn_conv {
                let take = csz.min(256 * 1024);
                let _ = self.ctx.invalidate_cache(cp, take);
                let mut raw = vec![0u8; take];
                if self.ctx.download(cp, &mut raw).is_ok() {
                    conv_nz = f32_stats(&raw).3;
                }
            }
            let active = if pos > 0 && !self.state_active_zero {
                1.0f32
            } else {
                0.0f32
            };
            eprintln!(
                "  [diag] pos={pos} kv_len={kv_len} tok={tok_id} active={active} res_in=({:.3},{:.3},nan={},nz={}) res_out=({:.3},{:.3},nan={},nz={}) gdn=({:.3},{:.3},nan={},nz={}) fold_nz={fold_nz} conv_nz={conv_nz}",
                in_stat.0,
                in_stat.1,
                in_stat.2,
                in_stat.3,
                res_stat.0,
                res_stat.1,
                res_stat.2,
                res_stat.3,
                gdn_stat.0,
                gdn_stat.1,
                gdn_stat.2,
                gdn_stat.3
            );
        }

        let mut argmaxes = Vec::new();
        if let Some(&out0) = self.head_out.first() {
            let sz = self.head_model.outputs()[0].bytes.max(64) as usize;
            let row_bytes = 248_320 * 4;
            if self.dflash && sz < row_bytes {
                self.ctx.invalidate_cache(out0, sz)?;
                let mapped = self.ctx.mapped(out0, sz).ok_or("head_out unmapped")?;
                let raw = unsafe { std::slice::from_raw_parts(mapped.as_ptr(), sz) };
                for c in raw.as_chunks::<4>().0.iter().take(8) {
                    argmaxes.push(i32::from_le_bytes(*c));
                }
            } else if sz >= row_bytes {
                let n_rows = if self.dflash {
                    (sz / row_bytes).clamp(1, 8)
                } else {
                    1
                };
                let read_sz = n_rows * row_bytes;
                self.ctx.invalidate_cache(out0, read_sz)?;
                let mapped = self.ctx.mapped(out0, read_sz).ok_or("head_out unmapped")?;
                let raw = unsafe { std::slice::from_raw_parts(mapped.as_ptr(), read_sz) };
                for r in 0..n_rows {
                    let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                    let mut best_v = f32::NEG_INFINITY;
                    let mut best_i = 0i32;
                    for (idx, c) in row.as_chunks::<4>().0.iter().enumerate() {
                        let v = f32::from_le_bytes(*c);
                        if v.is_finite() && v > best_v {
                            best_v = v;
                            best_i = idx as i32;
                        }
                    }
                    argmaxes.push(best_i);
                    if self.diag && r == 0 && pos <= 6 {
                        let st = f32_stats(row);
                        eprintln!(
                            "  [diag] pos={pos} q={} logits=(min={:.4},max={:.4},nan={},nz={}) argmax={best_i} best={best_v:.5}",
                            toks.len(),
                            st.0,
                            st.1,
                            st.2,
                            st.3
                        );
                    }
                }
            }
        }
        if argmaxes.is_empty() {
            argmaxes.push(0);
        }
        Ok((elapsed_ms, argmaxes))
    }

    pub(super) fn step(
        &self,
        pos: i32,
        kv_len: i32,
        tok_id: u32,
        history: &[u32],
    ) -> Result<(f64, i32), Box<dyn std::error::Error>> {
        let prev = if pos > 0 { 1 } else { 0 };
        let (ms, v) = self.step_batch(pos, kv_len, &[tok_id], history, prev)?;
        Ok((ms, v[0]))
    }
}

pub(super) fn f32_stats(raw: &[u8]) -> (f32, f32, usize, usize) {
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    let mut nan = 0usize;
    let mut nz = 0usize;
    for c in raw.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*c);
        if v.is_nan() {
            nan += 1;
        } else {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
            if v != 0.0 {
                nz += 1;
            }
        }
    }
    (mn, mx, nan, nz)
}

pub(super) fn manifest_names(manifest: &serde_json::Value, key: &str) -> Vec<String> {
    manifest["kernels"][key]["in"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v["name"].as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default()
}
