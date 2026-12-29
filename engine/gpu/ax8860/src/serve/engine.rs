//! AX8860P decode, verify8, and DFlash execution engine.

#[cfg(target_arch = "aarch64")]
use super::dc_cache_range;
use super::gguf::*;
use super::{
    BufSlot, ExecBackend, PleRange, StepSlots, copy_kv_ring_head, decode_ple_cmm_direct,
    expand_bf16_row, fill_dfl_bias, fill_dfl_rope_slot, fill_rope_rows, select_draft_tokens,
    transpose_feat_rows, zero_paged_uncached,
};
use crate::runner::CmmPool;
use crate::stage::{HeadOutput, PLE_BF16_BYTES, PleCache, decode_head, head_read_bytes};

pub(super) const MASK_TOKEN_ID: u32 = 248_077;
const DFL_TASK_TIMEOUT_MS: u64 = 30_000;
type Res<T = ()> = Result<T, Box<dyn std::error::Error>>;

pub(super) struct Engine {
    pub(super) ctx: tessera_gpukit::ax8860::Context,
    pub(super) backend: ExecBackend,
    pub(super) dflash: bool,
    pub(super) state_active_zero: bool,
    pub(super) dflash_trace: bool,
    pub(super) swap_gdn_rec: bool,
    pub(super) gdn_accept_onehot: bool,
    pub(super) feat_overlap: bool,
    pub(super) userspace_cache_ops: bool,
    pub(super) max_pos_dirty: i32,
    pub(super) rope: Vec<u8>,
    pub(super) dfl_rope: DflRopeTable,
    pub(super) ple: Option<PleConfig>,
    pub(super) ple_cache: PleCache,
    pub(super) ple_pool: PleWorkerPool,
    pub(super) ple_cmm: Option<PleCmmBuffer>,
    pub(super) ple_row_ids: Vec<u64>,
    pub(super) ple_misses: Vec<PleMiss>,
    pub(super) ple_decoded: Vec<[u8; PLE_BF16_BYTES]>,
    pub(super) gguf_mmap: Option<MmapFile>,
    pub(super) token_embd: Option<Vec<u8>>,
    pub(super) slots: StepSlots,
    pub(super) loop_in: Vec<u64>,
    pub(super) loop_out: Vec<BufSlot>,
    pub(super) head_in: Vec<u64>,
    pub(super) head_scratch: Option<BufSlot>,
    pub(super) head_out: Vec<BufSlot>,
    pub(super) head_out_kind: HeadOutput,
    pub(super) dfl_in: Vec<BufSlot>,
    pub(super) dfl_out: Vec<BufSlot>,
    pub(super) dfl_out_specs: Vec<tessera_gpukit::ax8860::IoSpec>,
    pub(super) dfl_inj_in: Vec<BufSlot>,
    pub(super) dfl_inj_out: Vec<BufSlot>,
    pub(super) dfl_selector: Option<crate::selector::Selector>,
    pub(super) _pool: CmmPool<'static>,
}

impl Engine {
    #[inline]
    pub(super) fn is_async(&self) -> bool {
        matches!(self.backend, ExecBackend::AsyncInterp { .. })
    }

    #[inline]
    fn cache_slot<const INVALIDATE: bool>(
        &self,
        slot: BufSlot,
        off: usize,
        len: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if len == 0 {
            return Ok(());
        }
        let clamped = len.min(slot.size.saturating_sub(off));
        if clamped == 0 {
            return Ok(());
        }
        #[cfg(target_arch = "aarch64")]
        if self.userspace_cache_ops {
            unsafe { dc_cache_range::<INVALIDATE>((slot.vir as usize) + off, clamped) };
            return Ok(());
        }
        #[cfg(not(target_arch = "aarch64"))]
        let _ = self.userspace_cache_ops;
        let phy = slot.phy + off as u64;
        let vir = slot.vir + off as u64;
        match &self.backend {
            ExecBackend::AsyncInterp(st) => {
                if INVALIDATE {
                    st.rt.invalidate_cache_phy(phy, vir, clamped)?;
                } else {
                    st.rt.flush_cache_phy(phy, vir, clamped)?;
                }
                Ok(())
            }
            ExecBackend::SyncEngine { .. } => {
                if INVALIDATE {
                    self.ctx.invalidate_cache(vir, clamped)?;
                } else {
                    self.ctx.flush_cache(vir, clamped)?;
                }
                Ok(())
            }
        }
    }

    #[inline]
    pub(super) fn flush_slot(&self, s: BufSlot, off: usize, len: usize) -> Res {
        self.cache_slot::<false>(s, off, len)
    }

    #[inline]
    pub(super) fn invalidate_slot(&self, s: BufSlot, off: usize, len: usize) -> Res {
        self.cache_slot::<true>(s, off, len)
    }

    #[inline]
    fn token_embd_row(&self, tok_id: u32) -> Option<&[u8]> {
        let clamped = u64::from(tok_id).min(TOKEN_EMBD_VOCAB - 1);
        let row_bytes = TOKEN_EMBD_ROW_BYTES as usize;
        if let Some(ref ram) = self.token_embd {
            let off = (clamped * TOKEN_EMBD_ROW_BYTES) as usize;
            return ram.get(off..off + row_bytes);
        }
        self.gguf_mmap.as_ref()?.slice(
            TOKEN_EMBD_OFFSET + clamped * TOKEN_EMBD_ROW_BYTES,
            row_bytes,
        )
    }

    /// Initializes static MASK embeddings in `dfl_in[1]` rows `1..8` once.
    pub(super) fn init_dfl_mask_rows(&self) -> Result<(), Box<dyn std::error::Error>> {
        let Some(&emb_slot) = self.dfl_in.get(1) else {
            return Ok(());
        };
        let row_bytes = TOKEN_EMBD_ROW_BYTES as usize;
        let Some(mask_row) = self.token_embd_row(MASK_TOKEN_ID) else {
            return Ok(());
        };
        let dst = unsafe { emb_slot.as_mut_slice(8 * row_bytes) };
        for r in 1..8usize {
            let off = r * row_bytes;
            if off + row_bytes <= dst.len() {
                dst[off..off + row_bytes].copy_from_slice(mask_row);
            }
        }
        self.flush_slot(emb_slot, row_bytes, 7 * row_bytes)?;
        Ok(())
    }

    fn zero_cached_slot(&self, slot: BufSlot) -> Result<(), Box<dyn std::error::Error>> {
        unsafe { std::ptr::write_bytes(slot.vir as *mut u8, 0, slot.size) };
        self.flush_slot(slot, 0, slot.size)
    }

    pub(super) fn reset_state(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let mut to_clear = self.slots.reset_slots();
        to_clear.extend(self.loop_out.iter().copied());
        to_clear.extend(self.dfl_out.iter().copied());
        if let Some(s) = self.head_scratch {
            to_clear.push(s);
        }
        for idx in [7usize, 8usize] {
            if let Some(&slot) = self.dfl_in.get(idx) {
                to_clear.push(slot);
            }
        }
        for slot in to_clear {
            self.zero_cached_slot(slot)?;
        }
        let pages_dirty = ((self.max_pos_dirty.max(0) / 256) as usize + 2).min(4096);
        if let Some(slot) = self.slots.qsa_raw_tail {
            let pm_len = (pages_dirty * 10 * 4 * 128 * 2).min(slot.size);
            unsafe { std::ptr::write_bytes(slot.vir as *mut u8, 0, pm_len) };
            self.flush_slot(slot, 0, pm_len)?;
        }
        if let Some(slot) = self.slots.qsa_cache {
            zero_paged_uncached(slot, pages_dirty, 2 * 256 * 2 * 256 * 2);
        }
        if let Some(slot) = self.slots.qsa_index_cache {
            zero_paged_uncached(slot, pages_dirty, 64 * 128 * 2);
        }
        self.max_pos_dirty = 0;
        Ok(())
    }

    pub(super) fn commit_verify_state(
        &mut self,
        base_pos: i32,
        accepted: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let n_acc = accepted.clamp(1, 8);
        let k = n_acc - 1;
        if let (Some(src), Some(dst)) = (self.slots.gdn_conv_rows[k], self.slots.gdn_conv) {
            let len = src.size.min(dst.size);
            self.invalidate_slot(src, 0, len)?;
            unsafe { std::ptr::copy_nonoverlapping(src.vir as *const u8, dst.vir as *mut u8, len) };
            self.flush_slot(dst, 0, len)?;
        }
        if let (Some(src), Some(dst)) = (self.slots.ple_state_rows_out, self.slots.ple_state) {
            let stride = dst.size;
            let off = k * stride;
            if off + stride <= src.size {
                self.invalidate_slot(src, off, stride)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (src.vir as *const u8).add(off),
                        dst.vir as *mut u8,
                        stride,
                    );
                }
                self.flush_slot(dst, 0, stride)?;
            }
        }
        if let (Some(src), Some(dst)) = (self.slots.qsa_tail_rows_out, self.slots.qsa_raw_tail) {
            let layer_bytes = 4 * 128 * 2;
            let row_bytes = 10 * layer_bytes;
            if src.size >= 8 * row_bytes && dst.size >= 4096 * row_bytes {
                let inv_len = n_acc * row_bytes;
                self.invalidate_slot(src, 0, inv_len)?;
                let s = unsafe { src.as_slice(inv_len) };
                let d = unsafe { dst.as_mut_slice(dst.size) };
                for r in 0..n_acc {
                    let cur_pos = (base_pos + r as i32).max(0);
                    if cur_pos > self.max_pos_dirty {
                        self.max_pos_dirty = cur_pos;
                    }
                    let page = (cur_pos / 256) as usize % 4096;
                    let next_same_page = (r + 1 < n_acc)
                        && ((((base_pos + (r + 1) as i32).max(0) / 256) as usize % 4096) == page);
                    if next_same_page {
                        continue;
                    }
                    let s_off = r * row_bytes;
                    let d_off = page * row_bytes;
                    d[d_off..d_off + row_bytes].copy_from_slice(&s[s_off..s_off + row_bytes]);
                    self.flush_slot(dst, d_off, row_bytes)?;
                }
            }
        }
        // Swap gdn_state and gdn_state_fold pointers in O(1).
        if let (Some(si), Some(fi)) = (self.slots.gdn_state_idx, self.slots.gdn_state_fold_idx) {
            self.loop_in.swap(si, fi);
            if let ExecBackend::AsyncInterp(st) = &mut self.backend {
                st.loop_task.swap_inputs(si, fi);
            }
            std::mem::swap(&mut self.slots.gdn_state, &mut self.slots.gdn_state_fold);
        }
        if self.swap_gdn_rec
            && let (Some(ri), Some(ro)) = (self.slots.gdn_rec_in_idx, self.slots.gdn_rec_out_idx)
        {
            self.loop_in.swap(ri, ro);
            if let ExecBackend::AsyncInterp(st) = &mut self.backend {
                st.loop_task.swap_inputs(ri, ro);
            }
            std::mem::swap(&mut self.slots.gdn_rec_in, &mut self.slots.gdn_rec_out);
        } else if let (Some(src), Some(dst)) = (self.slots.gdn_rec_out, self.slots.gdn_rec_in) {
            let len = src.size.min(dst.size);
            self.invalidate_slot(src, 0, len)?;
            unsafe { std::ptr::copy_nonoverlapping(src.vir as *const u8, dst.vir as *mut u8, len) };
            self.flush_slot(dst, 0, len)?;
        }
        Ok(())
    }

    pub(super) fn write_token_embds_range(
        &self,
        start_row: usize,
        toks: &[u32],
        zero_to_row: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let Some(slot) = self.slots.res_in else {
            return Ok(());
        };
        if self.token_embd.is_none() && self.gguf_mmap.is_none() {
            return Ok(());
        }
        let row_bytes = 4 * 2048 * 4;
        let max_rows = (slot.size / row_bytes).max(1);
        let end_row = (start_row + toks.len()).min(max_rows);
        let zero_end = zero_to_row.min(max_rows).max(end_row);
        if start_row >= zero_end {
            return Ok(());
        }
        let flush_off = start_row * row_bytes;
        let flush_len = (zero_end - start_row) * row_bytes;
        let dst = unsafe { slot.as_mut_slice(slot.size) };

        for (idx, &tok_id) in toks.iter().take(end_row - start_row).enumerate() {
            let r = start_row + idx;
            let Some(bf16_row) = self.token_embd_row(tok_id) else {
                return Err("token_embd slice out of range".into());
            };
            expand_bf16_row(bf16_row, dst, r * row_bytes);
        }
        if zero_end > end_row {
            let z_off = end_row * row_bytes;
            let z_len = (zero_end - end_row) * row_bytes;
            dst[z_off..z_off + z_len].fill(0);
        }
        self.flush_slot(slot, flush_off, flush_len)?;
        Ok(())
    }

    pub(super) fn write_ple_embds_range(
        &mut self,
        history: &[u32],
        q_total: usize,
        start_slot: usize,
        end_slot: usize,
        zero_to_slot: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (Some(ple), Some(mmap), Some(slot)) = (&self.ple, &self.gguf_mmap, self.slots.ple_embd)
        else {
            return Ok(());
        };
        let row_out_bytes = ple.offsets.len() * ple.row_elems * 2;
        let max_slots = (slot.size / row_out_bytes.max(1)).max(1);
        let eff_end = end_slot.min(q_total).min(max_slots);
        let zero_end = zero_to_slot.min(max_slots).max(eff_end);
        if start_slot >= zero_end {
            return Ok(());
        }
        let flush_off = start_slot * row_out_bytes;
        let flush_len = ((zero_end - start_slot) * row_out_bytes).min(slot.size - flush_off);
        let dst = unsafe { slot.as_mut_slice(slot.size) };
        let row_copy = (ple.row_elems * 2).min(PLE_BF16_BYTES);
        let base_len = history.len().saturating_sub(q_total);
        if let Some(ref cmm) = self.ple_cmm
            && row_copy == PLE_BF16_BYTES
            && decode_ple_cmm_direct(
                cmm,
                ple,
                history,
                PleRange {
                    base_len,
                    start: start_slot,
                    end: eff_end,
                    row_bytes: row_out_bytes,
                },
                dst,
                &mut self.ple_row_ids,
            )
        {
            if zero_end > eff_end {
                let z_off = eff_end * row_out_bytes;
                let z_len =
                    ((zero_end - eff_end) * row_out_bytes).min(slot.size.saturating_sub(z_off));
                dst[z_off..z_off + z_len].fill(0);
            }
            self.flush_slot(slot, flush_off, flush_len)?;
            return Ok(());
        }
        self.ple_misses.clear();
        for s_idx in start_slot..eff_end {
            let end = (base_len + s_idx + 1).min(history.len());
            ple.fill_row_ids(&history[..end], &mut self.ple_row_ids);
            let mut cursor = s_idx * row_out_bytes;
            for &rid in &self.ple_row_ids {
                if let Some(bf16) = self.ple_cache.get_cached(rid) {
                    let take = row_copy.min(slot.size.saturating_sub(cursor));
                    if take > 0 {
                        dst[cursor..cursor + take].copy_from_slice(&bf16[..take]);
                    }
                } else {
                    self.ple_misses.push(PleMiss {
                        row_id: rid,
                        dst_off: cursor,
                        row_copy,
                    });
                }
                cursor += row_copy;
            }
        }
        if !self.ple_misses.is_empty() {
            let n_miss = self.ple_misses.len();
            if self.ple_decoded.len() < n_miss {
                self.ple_decoded.resize(n_miss, [0u8; PLE_BF16_BYTES]);
            }
            self.ple_pool.decode_batch(
                &self.ple_misses,
                &mut self.ple_decoded[..n_miss],
                dst,
                mmap,
                self.ple_cmm.as_ref(),
            );
            for (i, miss) in self.ple_misses.iter().enumerate() {
                self.ple_cache
                    .insert_decoded(miss.row_id, self.ple_decoded[i]);
            }
        }
        if zero_end > eff_end {
            let z_off = eff_end * row_out_bytes;
            let z_len = ((zero_end - eff_end) * row_out_bytes).min(slot.size.saturating_sub(z_off));
            dst[z_off..z_off + z_len].fill(0);
        }
        self.flush_slot(slot, flush_off, flush_len)?;
        Ok(())
    }

    fn write_bytes_slot(
        &self,
        slot: Option<BufSlot>,
        bytes: &[u8],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let Some(slot) = slot else {
            return Ok(());
        };
        let take = bytes.len().min(slot.size);
        let dst = unsafe { slot.as_mut_slice(take) };
        dst.copy_from_slice(&bytes[..take]);
        self.flush_slot(slot, 0, slot.size.min(64.max(take)))
    }

    pub(super) fn write_step_scalars(
        &mut self,
        pos: i32,
        kv_len: i32,
        q: i32,
        prev_accepted: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if pos < 0 || kv_len < 1 {
            return Err(format!("invalid state: pos={pos} kv_len={kv_len} q={q}").into());
        }
        let end_pos = pos + q;
        if end_pos > self.max_pos_dirty {
            self.max_pos_dirty = end_pos;
        }
        let active = if pos > 0 && !self.state_active_zero {
            1.0f32
        } else {
            0.0f32
        };
        let eff_kv = (pos + q).max(kv_len);
        self.write_bytes_slot(self.slots.state_active, &active.to_le_bytes())?;
        self.write_bytes_slot(self.slots.prefix, &pos.to_le_bytes())?;
        self.write_bytes_slot(self.slots.kv_length, &eff_kv.to_le_bytes())?;
        self.write_bytes_slot(self.slots.query_count, &q.to_le_bytes())?;
        self.write_bytes_slot(self.slots.valid_tokens, &q.to_le_bytes())?;
        if self.slots.gdn_accept.is_some() {
            let mut bytes = [0u8; 32];
            if prev_accepted > 0 {
                if self.gdn_accept_onehot {
                    let k = (prev_accepted - 1).min(7);
                    bytes[k * 4..k * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
                } else {
                    for k in 0..prev_accepted.min(8) {
                        bytes[k * 4..k * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
                    }
                }
            }
            self.write_bytes_slot(self.slots.gdn_accept, &bytes)?;
        }
        if self.slots.positions.is_some() {
            let n_pos = if self.dflash { 8i32 } else { 1i32 };
            let mut bytes = [0u8; 32];
            for off in 0..n_pos {
                let base = (off as usize) * 4;
                bytes[base..base + 4].copy_from_slice(&(pos + off.min(q - 1)).to_le_bytes());
            }
            self.write_bytes_slot(self.slots.positions, &bytes[..(n_pos as usize) * 4])?;
        }
        if self.slots.cache_location.is_some() {
            let mut bytes = [0u8; 8];
            bytes[0..4].copy_from_slice(&(pos.max(0) / 256).to_le_bytes());
            bytes[4..8].copy_from_slice(&(pos.max(0) % 256).to_le_bytes());
            self.write_bytes_slot(self.slots.cache_location, &bytes)?;
        }
        self.write_bytes_slot(self.slots.cos_block_base, &(pos.max(0) / 4).to_le_bytes())?;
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

    pub(super) fn write_step_state(
        &mut self,
        pos: i32,
        kv_len: i32,
        toks: &[u32],
        history: &[u32],
        prev_accepted: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let q: i32 = if self.dflash {
            toks.len().clamp(1, 8) as i32
        } else {
            1
        };
        let zero_to = if self.dflash && (q as usize) < 8 {
            8
        } else {
            0
        };
        self.write_token_embds_range(0, toks, zero_to)?;
        self.write_ple_embds_range(history, q as usize, 0, q as usize, zero_to)?;
        self.write_step_scalars(pos, kv_len, q, prev_accepted)
    }

    fn write_rope_rows(
        &self,
        slot: Option<BufSlot>,
        count: usize,
        is_sin: bool,
        row_at: impl Fn(usize) -> usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(s) = slot {
            let take = fill_rope_rows(&self.rope, s, count, is_sin, row_at);
            self.flush_slot(s, 0, take)?;
        }
        Ok(())
    }

    pub(super) fn read_draft_score0(&self) -> f32 {
        let Some(&slot) = self.dfl_out.get(5) else {
            return 0.0;
        };
        let _ = self.invalidate_slot(slot, 0, 4);
        let s = unsafe { slot.as_slice(4) };
        f32::from_le_bytes([s[0], s[1], s[2], s[3]])
    }

    pub(super) fn read_draft_tokens(&mut self, anchor_tok: u32, mask_id: u32) -> [u32; 7] {
        let out = [mask_id; 7];
        let (Some(&id_slot), Some(id_sp)) = (self.dfl_out.get(4), self.dfl_out_specs.get(4)) else {
            return out;
        };
        let n_slots = 7usize;
        let top_k = if let Some(&k) = id_sp.shape.get(1).filter(|&&k| k > 0) {
            k as usize
        } else if id_sp.bytes >= (n_slots * 4) as u64 {
            (id_sp.bytes as usize) / (n_slots * 4)
        } else {
            16usize
        };
        let count = n_slots * top_k;
        let sz = count * 4;
        if (id_sp.bytes as usize) < sz {
            return out;
        }
        let _ = self.invalidate_slot(id_slot, 0, sz);
        let cands: &[i32] = unsafe { std::slice::from_raw_parts(id_slot.vir as *const i32, count) };
        let scores: Option<&[f32]> = if let Some(&sp) = self.dfl_out.get(5) {
            let _ = self.invalidate_slot(sp, 0, sz);
            Some(unsafe { std::slice::from_raw_parts(sp.vir as *const f32, count) })
        } else {
            None
        };
        let proj: Option<&[f32]> = if let (Some(sel), Some(&proj_slot), Some(proj_sp)) = (
            self.dfl_selector.as_ref(),
            self.dfl_out.get(3),
            self.dfl_out_specs.get(3),
        ) {
            let proj_bytes = proj_sp.bytes as usize;
            if proj_bytes >= n_slots * sel.rank() * 4 && proj_bytes.is_multiple_of(4) {
                let _ = self.invalidate_slot(proj_slot, 0, proj_bytes);
                Some(unsafe {
                    std::slice::from_raw_parts(proj_slot.vir as *const f32, proj_bytes / 4)
                })
            } else {
                None
            }
        } else {
            None
        };
        select_draft_tokens(
            self.dfl_selector.as_ref(),
            anchor_tok,
            mask_id,
            cands,
            scores,
            proj,
            top_k,
        )
    }

    /// Pre-transposes all 8 rows of `feat_rows_out` -> `dfl_in[0]` and writes `cos_inj`/`sin_inj`.
    pub(super) fn pretranspose_feat_all8(
        &mut self,
        inj_pos: i32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if self.dfl_in.len() < 5 {
            return Ok(());
        }
        if let Some(fp) = self.slots.feat_rows_out {
            let dst_slot = self.dfl_in[0];
            let dst_sz = 8 * 10240 * 2;
            if fp.size >= dst_sz && dst_slot.size >= dst_sz {
                self.invalidate_slot(fp, 0, dst_sz)?;
                let src = unsafe { fp.as_slice(dst_sz) };
                let dst = unsafe { dst_slot.as_mut_slice(dst_sz) };
                transpose_feat_rows(src, dst, 0, 8);
                self.flush_slot(dst_slot, 0, dst_sz)?;
            }
        }
        for (slot_idx, is_sin) in [(3usize, false), (4usize, true)] {
            let dst_slot = self.dfl_in[slot_idx];
            fill_dfl_rope_slot(&mut self.dfl_rope, dst_slot, inj_pos, 8, 8, is_sin);
            self.flush_slot(dst_slot, 0, 8 * 64 * 4)?;
        }
        Ok(())
    }

    /// Prepares `dfl_in[0..7]` for drafter execution.
    pub(super) fn prepare_dfl_inputs(
        &mut self,
        inj_pos: i32,
        inj_len: usize,
        anchor_tok: u32,
        feats_pretransposed: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if self.dfl_in.len() < 9 {
            return Ok(());
        }
        let valid_r = inj_len.clamp(1, 8);
        if let Some(fp) = self.slots.feat_rows_out {
            let dst_slot = self.dfl_in[0];
            let dst_sz = 8 * 10240 * 2;
            if fp.size >= dst_sz && dst_slot.size >= dst_sz {
                let row_bytes = 2048 * 2;
                let dst = unsafe { dst_slot.as_mut_slice(dst_sz) };
                if !feats_pretransposed {
                    if valid_r >= 5 {
                        self.invalidate_slot(fp, 0, dst_sz)?;
                    } else {
                        for l in 0..5usize {
                            self.invalidate_slot(fp, l * 8 * row_bytes, valid_r * row_bytes)?;
                        }
                    }
                    let src = unsafe { fp.as_slice(dst_sz) };
                    transpose_feat_rows(src, dst, 0, valid_r);
                }
                if valid_r < 8 {
                    let z_off = valid_r * 5 * row_bytes;
                    dst[z_off..dst_sz].fill(0);
                    if feats_pretransposed {
                        self.flush_slot(dst_slot, z_off, dst_sz - z_off)?;
                    }
                }
                if !feats_pretransposed {
                    self.flush_slot(dst_slot, 0, dst_sz)?;
                }
            }
        }
        if let Some(src_row) = self.token_embd_row(anchor_tok) {
            let dst_slot = self.dfl_in[1];
            let row_bytes = TOKEN_EMBD_ROW_BYTES as usize;
            unsafe { dst_slot.as_mut_slice(row_bytes) }.copy_from_slice(src_row);
            self.flush_slot(dst_slot, 0, row_bytes)?;
        }
        {
            let dst_slot = self.dfl_in[2];
            let dst_f32 =
                unsafe { std::slice::from_raw_parts_mut(dst_slot.vir as *mut f32, 8 * 2064) };
            fill_dfl_bias(dst_f32, inj_pos, valid_r);
            self.flush_slot(dst_slot, 0, 8 * 2064 * 4)?;
        }
        let pos_after = inj_pos + valid_r as i32;
        let rope_slots: &[(usize, i32, bool)] = if feats_pretransposed {
            &[(5, pos_after, false), (6, pos_after, true)]
        } else {
            &[
                (3, inj_pos, false),
                (4, inj_pos, true),
                (5, pos_after, false),
                (6, pos_after, true),
            ]
        };
        for &(slot_idx, base_pos, is_sin) in rope_slots {
            let dst_slot = self.dfl_in[slot_idx];
            fill_dfl_rope_slot(&mut self.dfl_rope, dst_slot, base_pos, 8, 8, is_sin);
            self.flush_slot(dst_slot, 0, 8 * 64 * 4)?;
        }
        Ok(())
    }

    fn scatter_dfl_kv(
        &self,
        src_k: BufSlot,
        src_v: BufSlot,
        src_stride: usize,
        inj_pos: i32,
        n_rows: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if self.dfl_in.len() < 9 || n_rows == 0 {
            return Ok(());
        }
        let row_bytes = 128 * 2;
        let start_win = (inj_pos.max(0) as usize) % 2048;
        let s_sz = 10 * src_stride * row_bytes;
        let d_sz = 10 * 2048 * row_bytes;
        for (s_slot, in_i) in [(src_k, 7usize), (src_v, 8usize)] {
            let d_slot = self.dfl_in[in_i];
            self.invalidate_slot(s_slot, 0, s_sz)?;
            let src = unsafe { s_slot.as_slice(s_sz) };
            let dst = unsafe { d_slot.as_mut_slice(d_sz) };
            copy_kv_ring_head(src, dst, src_stride, start_win, n_rows, |off, len| {
                self.flush_slot(d_slot, off, len)
            })?;
        }
        Ok(())
    }

    /// Copies accepted DFlash KV rows with coalesced flushes.
    pub(super) fn copy_dfl_kv(
        &self,
        inj_pos: i32,
        inj_len: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if self.dfl_out.len() < 2 {
            return Ok(());
        }
        self.scatter_dfl_kv(
            self.dfl_out[0],
            self.dfl_out[1],
            8,
            inj_pos,
            inj_len.clamp(1, 8),
        )
    }

    /// Returns true if `dfl_inject256` batched prefill injection is loaded.
    #[inline]
    pub(super) fn has_dfl_inject(&self) -> bool {
        self.dfl_inj_in.len() >= 3 && self.dfl_inj_out.len() >= 2
    }

    /// Transposes `valid_r` feature rows into the batched inject buffer.
    pub(super) fn stage_dfl_inject(
        &self,
        dst_row: usize,
        valid_r: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (Some(fp), Some(&dst_slot)) = (self.slots.feat_rows_out, self.dfl_inj_in.first())
        else {
            return Ok(());
        };
        let src_sz = 5 * 8 * 2048 * 2;
        self.invalidate_slot(fp, 0, src_sz)?;
        let src = unsafe { fp.as_slice(src_sz) };
        let dst = unsafe { dst_slot.as_mut_slice(dst_slot.size) };
        transpose_feat_rows(src, dst, dst_row, valid_r.clamp(1, 8));
        Ok(())
    }

    /// Runs batched drafter injection and updates the KV ring.
    pub(super) fn run_dfl_inject(
        &mut self,
        base_pos: i32,
        count: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if !self.has_dfl_inject() || count == 0 {
            return Ok(());
        }
        let n = count.min(256);
        let feat_slot = self.dfl_inj_in[0];
        let feat_row_bytes = 10240 * 2;
        if n < 256 {
            let dst = unsafe { feat_slot.as_mut_slice(256 * feat_row_bytes) };
            dst[n * feat_row_bytes..256 * feat_row_bytes].fill(0);
        }
        self.flush_slot(feat_slot, 0, 256 * feat_row_bytes)?;
        for (slot_idx, is_sin) in [(1usize, false), (2usize, true)] {
            let dst_slot = self.dfl_inj_in[slot_idx];
            fill_dfl_rope_slot(&mut self.dfl_rope, dst_slot, base_pos, 256, n, is_sin);
            self.flush_slot(dst_slot, 0, 256 * 64 * 4)?;
        }
        match &mut self.backend {
            ExecBackend::AsyncInterp(st) => {
                if let Some(task) = st.dfl_inj_task.as_ref() {
                    let tid = st.stream.enqueue_tracked(task, &st.dfl_done)?;
                    st.dfl_inflight_tid = Some(tid);
                    self.wait_dfl_async()?;
                } else {
                    return Ok(());
                }
            }
            ExecBackend::SyncEngine {
                dfl_inj_model: Some(m),
                ..
            } => {
                let iv: Vec<u64> = self.dfl_inj_in.iter().map(|s| s.vir).collect();
                let ov: Vec<u64> = self.dfl_inj_out.iter().map(|s| s.vir).collect();
                self.ctx.run_sync(m, &iv, &ov)?;
            }
            _ => return Ok(()),
        }
        self.scatter_dfl_kv(self.dfl_inj_out[0], self.dfl_inj_out[1], 256, base_pos, n)
    }

    /// Launches `loop_model` (only, no head) asynchronously on the NPU stream.
    pub(super) fn launch_loop_async(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        match &mut self.backend {
            ExecBackend::AsyncInterp(st) => {
                let tid = st.stream.enqueue_tracked(&st.loop_task, &st.ver_done)?;
                st.ver_inflight_tid = Some(tid);
                Ok(())
            }
            ExecBackend::SyncEngine { loop_model, .. } => {
                let out_virs: Vec<u64> = self.loop_out.iter().map(|s| s.vir).collect();
                self.ctx.run_sync(loop_model, &self.loop_in, &out_virs)?;
                Ok(())
            }
        }
    }

    /// Launches verify8 and head chained on NpuStream.
    pub(super) fn launch_verify_chain_async(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let feat_ovl = self.feat_overlap && self.dflash;
        match &mut self.backend {
            ExecBackend::AsyncInterp(st) => {
                if feat_ovl {
                    let ltid = st.stream.enqueue_tracked(&st.loop_task, &st.loop_done)?;
                    let htid = st.stream.enqueue_tracked(&st.head_task, &st.ver_done)?;
                    st.loop_inflight_tid = Some(ltid);
                    st.ver_inflight_tid = Some(htid);
                } else {
                    let tid = st
                        .stream
                        .submit_chain(&[&st.loop_task, &st.head_task], &st.ver_done)?;
                    st.loop_inflight_tid = None;
                    st.ver_inflight_tid = Some(tid);
                }
                Ok(())
            }
            ExecBackend::SyncEngine {
                loop_model,
                head_model,
                ..
            } => {
                let loop_outs: Vec<u64> = self.loop_out.iter().map(|s| s.vir).collect();
                let head_outs: Vec<u64> = self.head_out.iter().map(|s| s.vir).collect();
                self.ctx.run_sync(loop_model, &self.loop_in, &loop_outs)?;
                self.ctx.run_sync(head_model, &self.head_in, &head_outs)?;
                Ok(())
            }
        }
    }

    fn wait_slot(&mut self, which: u8) -> Result<bool, Box<dyn std::error::Error>> {
        if let ExecBackend::AsyncInterp(st) = &mut self.backend {
            let (tok, tid_slot) = match which {
                0 => (&st.loop_done, &mut st.loop_inflight_tid),
                1 => (&st.ver_done, &mut st.ver_inflight_tid),
                _ => (&st.dfl_done, &mut st.dfl_inflight_tid),
            };
            if let Some(tid) = tid_slot.take() {
                if let Err(err) = tok.wait(st.wait_mode, DFL_TASK_TIMEOUT_MS) {
                    let _ = st.stream.cancel_task(tid);
                    return Err(err.into());
                }
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Waits for `loop_model` before `head_model` finishes.
    pub(super) fn wait_loop_async(&mut self) -> Result<bool, Box<dyn std::error::Error>> {
        self.wait_slot(0)
    }

    /// Waits for the in-flight loop or verify+head chain to finish.
    pub(super) fn wait_verify_async(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let _ = self.wait_slot(1)?;
        Ok(())
    }

    /// Launches `dfl_model` asynchronously on the NPU stream.
    pub(super) fn launch_dfl_async(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        match &mut self.backend {
            ExecBackend::AsyncInterp(st) => {
                if let Some(task) = st.dfl_task.as_ref() {
                    let tid = st.stream.enqueue_tracked(task, &st.dfl_done)?;
                    st.dfl_inflight_tid = Some(tid);
                }
                Ok(())
            }
            ExecBackend::SyncEngine {
                dfl_model: Some(dfl),
                ..
            } => {
                let in_virs: Vec<u64> = self.dfl_in.iter().map(|s| s.vir).collect();
                let out_virs: Vec<u64> = self.dfl_out.iter().map(|s| s.vir).collect();
                self.ctx.run_sync(dfl, &in_virs, &out_virs)?;
                Ok(())
            }
            ExecBackend::SyncEngine {
                dfl_model: None, ..
            } => Ok(()),
        }
    }

    /// Waits for the in-flight `dfl_model` task to finish.
    pub(super) fn wait_dfl_async(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let _ = self.wait_slot(2)?;
        Ok(())
    }

    /// Decodes `head_out[0]` after `wait_verify_async`.
    pub(super) fn decode_head_output(&self) -> Result<Vec<i32>, Box<dyn std::error::Error>> {
        let mut argmaxes = Vec::new();
        if let Some(&out0) = self.head_out.first() {
            let inv_sz = head_read_bytes(self.head_out_kind).max(64);
            self.invalidate_slot(out0, 0, inv_sz)?;
            let raw = unsafe { out0.as_slice(inv_sz) };
            argmaxes = decode_head(self.head_out_kind, raw)?;
        }
        if argmaxes.is_empty() {
            argmaxes.push(0);
        }
        Ok(argmaxes)
    }

    pub(super) fn run_dflash_draft(
        &mut self,
        inj_pos: i32,
        inj_len: usize,
        anchor_tok: u32,
        mask_id: u32,
    ) -> Result<[u32; 7], Box<dyn std::error::Error>> {
        self.prepare_dfl_inputs(inj_pos, inj_len, anchor_tok, false)?;
        self.launch_dfl_async()?;
        self.wait_dfl_async()?;
        self.copy_dfl_kv(inj_pos, inj_len)?;
        Ok(self.read_draft_tokens(anchor_tok, mask_id))
    }

    pub(super) fn prefill_batch(
        &mut self,
        pos: i32,
        kv_len: i32,
        toks: &[u32],
        history: &[u32],
        prev_accepted: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.write_step_state(pos, kv_len, toks, history, prev_accepted)?;
        self.launch_loop_async()?;
        self.wait_verify_async()
    }

    pub(super) fn step(
        &mut self,
        pos: i32,
        kv_len: i32,
        tok_id: u32,
        history: &[u32],
    ) -> Result<(f64, i32), Box<dyn std::error::Error>> {
        use std::time::Instant;
        let prev = if pos > 0 { 1 } else { 0 };
        self.write_step_state(pos, kv_len, &[tok_id], history, prev)?;
        let t0 = Instant::now();
        self.launch_verify_chain_async()?;
        self.wait_verify_async()?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        let argmaxes = self.decode_head_output()?;
        Ok((elapsed_ms, argmaxes[0]))
    }
}
