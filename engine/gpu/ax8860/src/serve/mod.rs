//! OpenAI-compatible HTTP server for Qwen4-35B on AX8860P.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
mod chat;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
mod engine;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
mod gguf;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
mod http;

#[cfg(all(feature = "ax8860", target_os = "linux"))]
use crate::interpreter::{
    CompletionToken, InterpModel, InterpreterRuntime, NpuStream, PreparedTask, WaitMode,
};

/// Pre-resolved CMM buffer span avoiding per-step allocator lookups.
#[cfg(all(feature = "ax8860", target_os = "linux"))]
#[derive(Clone, Copy)]
pub(super) struct BufSlot {
    pub(super) vir: u64,
    pub(super) phy: u64,
    pub(super) size: usize,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl BufSlot {
    pub(super) fn resolve(
        ctx: &tessera_gpukit::ax8860::Context,
        vir: u64,
        size: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let (phy, _) = ctx.resolve_span(vir, size)?;
        Ok(Self { vir, phy, size })
    }

    #[inline]
    pub(super) unsafe fn as_slice(&self, len: usize) -> &[u8] {
        let n = len.min(self.size);
        unsafe { std::slice::from_raw_parts(self.vir as *const u8, n) }
    }

    #[inline]
    pub(super) unsafe fn as_mut_slice<'a>(self, len: usize) -> &'a mut [u8] {
        let n = len.min(self.size);
        unsafe { std::slice::from_raw_parts_mut(self.vir as *mut u8, n) }
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
#[derive(Default)]
pub(super) struct StepSlots {
    pub(super) res_in: Option<BufSlot>,
    pub(super) ple_embd: Option<BufSlot>,
    pub(super) state_active: Option<BufSlot>,
    pub(super) positions: Option<BufSlot>,
    pub(super) prefix: Option<BufSlot>,
    pub(super) kv_length: Option<BufSlot>,
    pub(super) query_count: Option<BufSlot>,
    pub(super) valid_tokens: Option<BufSlot>,
    pub(super) q_cos: Option<BufSlot>,
    pub(super) q_sin: Option<BufSlot>,
    pub(super) gdn_state: Option<BufSlot>,
    pub(super) gdn_state_fold: Option<BufSlot>,
    pub(super) gdn_state_idx: Option<usize>,
    pub(super) gdn_state_fold_idx: Option<usize>,
    pub(super) gdn_accept: Option<BufSlot>,
    pub(super) gdn_conv: Option<BufSlot>,
    pub(super) ple_state: Option<BufSlot>,
    pub(super) ple_state_scratch: Option<BufSlot>,
    pub(super) gdn_state_sel: Option<BufSlot>,
    pub(super) gdn_conv_sel: Option<BufSlot>,
    pub(super) gdn_state_rows_sel: Option<BufSlot>,
    pub(super) gdn_conv_rows_sel: Option<BufSlot>,
    pub(super) qsa_cache: Option<BufSlot>,
    pub(super) qsa_index_cache: Option<BufSlot>,
    pub(super) qsa_raw_tail: Option<BufSlot>,
    pub(super) qsa_tail_rows_out: Option<BufSlot>,
    pub(super) cos_block_base: Option<BufSlot>,
    pub(super) index_cos: Option<BufSlot>,
    pub(super) index_sin: Option<BufSlot>,
    pub(super) ple_tmp: Option<BufSlot>,
    pub(super) feat_out: Option<BufSlot>,
    pub(super) feat_rows_out: Option<BufSlot>,
    pub(super) ple_state_rows_out: Option<BufSlot>,
    pub(super) gdn_conv_rows: [Option<BufSlot>; 8],
    pub(super) gdn_rec_in: Option<BufSlot>,
    pub(super) gdn_rec_out: Option<BufSlot>,
    pub(super) gdn_rec_in_idx: Option<usize>,
    pub(super) gdn_rec_out_idx: Option<usize>,
    pub(super) cache_location: Option<BufSlot>,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl StepSlots {
    pub(super) fn bind_slot(&mut self, name: &str, idx: usize, slot: BufSlot) {
        match name {
            "res_in" => self.res_in = Some(slot),
            "ple_embd" => self.ple_embd = Some(slot),
            "state_active" => self.state_active = Some(slot),
            "positions" => self.positions = Some(slot),
            "prefix" => self.prefix = Some(slot),
            "kv_length" => self.kv_length = Some(slot),
            "query_count" => self.query_count = Some(slot),
            "valid_tokens" => self.valid_tokens = Some(slot),
            "q_cos" => self.q_cos = Some(slot),
            "q_sin" => self.q_sin = Some(slot),
            "gdn_state" => {
                self.gdn_state = Some(slot);
                self.gdn_state_idx = Some(idx);
            }
            "gdn_state_fold" => {
                self.gdn_state_fold = Some(slot);
                self.gdn_state_fold_idx = Some(idx);
            }
            "gdn_accept" => self.gdn_accept = Some(slot),
            "gdn_conv" => self.gdn_conv = Some(slot),
            "ple_state" => self.ple_state = Some(slot),
            "ple_state_scratch" => self.ple_state_scratch = Some(slot),
            "gdn_state_sel" => self.gdn_state_sel = Some(slot),
            "gdn_conv_sel" => self.gdn_conv_sel = Some(slot),
            "gdn_state_rows_sel" => self.gdn_state_rows_sel = Some(slot),
            "gdn_conv_rows_sel" => self.gdn_conv_rows_sel = Some(slot),
            "qsa_raw_tail" => self.qsa_raw_tail = Some(slot),
            "qsa_tail_rows_out" => self.qsa_tail_rows_out = Some(slot),
            "cos_block_base" => self.cos_block_base = Some(slot),
            "index_cos" => self.index_cos = Some(slot),
            "index_sin" => self.index_sin = Some(slot),
            "ple_tmp" => self.ple_tmp = Some(slot),
            "feat_out" => self.feat_out = Some(slot),
            "feat_rows_out" => self.feat_rows_out = Some(slot),
            "ple_state_rows_out" => self.ple_state_rows_out = Some(slot),
            "gdn_rec_in" => {
                self.gdn_rec_in = Some(slot);
                self.gdn_rec_in_idx = Some(idx);
            }
            "gdn_rec_out" => {
                self.gdn_rec_out = Some(slot);
                self.gdn_rec_out_idx = Some(idx);
            }
            "gdn_conv_row0" => self.gdn_conv_rows[0] = Some(slot),
            "gdn_conv_row1" => self.gdn_conv_rows[1] = Some(slot),
            "gdn_conv_row2" => self.gdn_conv_rows[2] = Some(slot),
            "gdn_conv_row3" => self.gdn_conv_rows[3] = Some(slot),
            "gdn_conv_row4" => self.gdn_conv_rows[4] = Some(slot),
            "gdn_conv_row5" => self.gdn_conv_rows[5] = Some(slot),
            "gdn_conv_row6" => self.gdn_conv_rows[6] = Some(slot),
            "gdn_conv_row7" => self.gdn_conv_rows[7] = Some(slot),
            "cache_location" => self.cache_location = Some(slot),
            _ => {}
        }
    }

    pub(super) fn reset_slots(&self) -> Vec<BufSlot> {
        let mut out = Vec::with_capacity(32);
        for slot in [
            self.gdn_state,
            self.gdn_state_fold,
            self.gdn_rec_in,
            self.gdn_rec_out,
            self.gdn_accept,
            self.gdn_conv,
            self.ple_state,
            self.ple_state_scratch,
            self.gdn_state_sel,
            self.gdn_conv_sel,
            self.gdn_state_rows_sel,
            self.gdn_conv_rows_sel,
            self.qsa_tail_rows_out,
            self.ple_tmp,
            self.feat_out,
            self.feat_rows_out,
            self.ple_state_rows_out,
        ]
        .into_iter()
        .flatten()
        {
            out.push(slot);
        }
        out.extend(self.gdn_conv_rows.into_iter().flatten());
        out
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub(super) fn zero_paged_uncached(slot: BufSlot, pages_dirty: usize, page_bytes: usize) {
    let pm_len = (pages_dirty * 10 * page_bytes).min(slot.size);
    unsafe { std::ptr::write_bytes(slot.vir as *mut u8, 0, pm_len) };
    let layer_stride = 4096 * page_bytes;
    let lm_len = pages_dirty * page_bytes;
    for l in 1..10usize {
        let off = l * layer_stride;
        if off + lm_len <= slot.size {
            unsafe { std::ptr::write_bytes((slot.vir as *mut u8).add(off), 0, lm_len) };
        }
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub(super) fn transpose_feat_rows(src: &[u8], dst: &mut [u8], dst_row: usize, valid_r: usize) {
    let row_bytes = 2048 * 2;
    let feat_bytes = 5 * row_bytes;
    for r in 0..valid_r {
        let out_r = dst_row + r;
        if (out_r + 1) * feat_bytes > dst.len() {
            break;
        }
        for l in 0..5usize {
            let s_off = (l * 8 + r) * row_bytes;
            let d_off = out_r * feat_bytes + l * row_bytes;
            dst[d_off..d_off + row_bytes].copy_from_slice(&src[s_off..s_off + row_bytes]);
        }
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub(super) fn fill_dfl_bias(dst_f32: &mut [f32], inj_pos: i32, valid_r: usize) {
    let inj_u = inj_pos.max(0) as usize;
    let ring_full = inj_u >= 2048;
    let ring_head = inj_u % 2048;
    for r in 0..8usize {
        let row = &mut dst_f32[r * 2064..(r + 1) * 2064];
        let mask_oldest = valid_r + r + 1;
        if !ring_full {
            let q_pos = inj_u + valid_r + r;
            let valid_start = (q_pos + 1).saturating_sub(2048).min(inj_u);
            if valid_start > 0 {
                row[..valid_start].fill(-1.0e4);
            }
            if inj_u > valid_start {
                row[valid_start..inj_u].fill(0.0);
            }
            if inj_u < 2048 {
                row[inj_u..2048].fill(-1.0e4);
            }
        } else {
            row[..2048].fill(0.0);
            let end = ring_head + mask_oldest;
            if end <= 2048 {
                row[ring_head..end].fill(-1.0e4);
            } else {
                row[ring_head..2048].fill(-1.0e4);
                row[..(end - 2048)].fill(-1.0e4);
            }
        }
        row[2048..2048 + valid_r].fill(0.0);
        if valid_r < 8 {
            row[2048 + valid_r..2056].fill(-1.0e4);
        }
        row[2056..2056 + r + 1].fill(0.0);
        if r + 1 < 8 {
            row[2056 + r + 1..2064].fill(-1.0e4);
        }
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn fill_dfl_rope_slot(
    tbl: &mut gguf::DflRopeTable,
    slot: BufSlot,
    base_pos: i32,
    rows: usize,
    clamp_n: usize,
    is_sin: bool,
) {
    let max_p = (base_pos.max(0) as usize) + rows;
    tbl.ensure(max_p);
    let dst_f32 = unsafe { std::slice::from_raw_parts_mut(slot.vir as *mut f32, rows * 64) };
    let cap = clamp_n.max(1);
    for r in 0..rows {
        let p = (base_pos + (r.min(cap - 1) as i32)).max(0) as usize;
        let src = if is_sin {
            tbl.sin_row(p)
        } else {
            tbl.cos_row(p)
        };
        dst_f32[r * 64..(r + 1) * 64].copy_from_slice(src);
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn expand_bf16_row(bf16_row: &[u8], dst: &mut [u8], row_base: usize) {
    let row_f32 = unsafe {
        std::slice::from_raw_parts_mut(dst.as_mut_ptr().add(row_base) as *mut u32, 4 * 2048)
    };
    for (i, pair) in bf16_row.as_chunks::<2>().0.iter().enumerate() {
        let bits = (u16::from_le_bytes(*pair) as u32) << 16;
        row_f32[i] = bits;
        row_f32[2048 + i] = bits;
        row_f32[4096 + i] = bits;
        row_f32[6144 + i] = bits;
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub(super) struct PleRange {
    pub(super) base_len: usize,
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) row_bytes: usize,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn decode_ple_cmm_direct(
    cmm: &gguf::PleCmmBuffer,
    ple: &gguf::PleConfig,
    history: &[u32],
    range: PleRange,
    dst: &mut [u8],
    row_ids: &mut Vec<u64>,
) -> bool {
    use crate::stage::{PLE_BF16_BYTES, PLE_ROW_BYTES, decode_ple};
    let cmm_loaded = cmm.loaded_bytes();
    let cmm_ptr = cmm.raw_ptr() as *const u8;
    for s_idx in range.start..range.end {
        let end = (range.base_len + s_idx + 1).min(history.len());
        ple.fill_row_ids(&history[..end], row_ids);
        let mut cursor = s_idx * range.row_bytes;
        for (i, &rid) in row_ids.iter().enumerate() {
            let byte_off = rid * (PLE_ROW_BYTES as u64);
            if byte_off + (PLE_ROW_BYTES as u64) > cmm_loaded {
                return false;
            }
            #[cfg(target_arch = "aarch64")]
            if let Some(&next_rid) = row_ids.get(i + 1) {
                let next_off = next_rid * (PLE_ROW_BYTES as u64);
                if next_off + (PLE_ROW_BYTES as u64) <= cmm_loaded {
                    unsafe {
                        let p = cmm_ptr.add(next_off as usize);
                        std::arch::asm!(
                            "prfm pldl1keep, [{p0}]",
                            "prfm pldl1keep, [{p1}]",
                            "prfm pldl1keep, [{p2}]",
                            p0 = in(reg) p,
                            p1 = in(reg) p.add(64),
                            p2 = in(reg) p.add(128),
                            options(nostack, preserves_flags, readonly)
                        );
                    }
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            let _ = i;
            if cursor + PLE_BF16_BYTES <= dst.len() {
                let raw =
                    unsafe { &*(cmm_ptr.add(byte_off as usize) as *const [u8; PLE_ROW_BYTES]) };
                let out =
                    unsafe { &mut *(dst.as_mut_ptr().add(cursor) as *mut [u8; PLE_BF16_BYTES]) };
                decode_ple(raw, out);
            }
            cursor += PLE_BF16_BYTES;
        }
    }
    true
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn select_draft_tokens(
    selector: Option<&crate::selector::Selector>,
    anchor_tok: u32,
    mask_id: u32,
    cands: &[i32],
    scores: Option<&[f32]>,
    proj: Option<&[f32]>,
    top_k: usize,
) -> [u32; 7] {
    let mut out = [mask_id; 7];
    let n_slots = 7usize;
    if let (Some(sel), Some(scores_slice), Some(proj_slice)) = (selector, scores, proj) {
        match sel.select_chain(
            anchor_tok,
            proj_slice,
            cands,
            scores_slice,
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
    if let Ok(chosen) = crate::selector::select_argmax(
        cands,
        scores,
        n_slots,
        top_k,
        gguf::TOKEN_EMBD_VOCAB as usize,
        mask_id,
    ) {
        out.copy_from_slice(&chosen[..n_slots]);
    }
    out
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn copy_kv_ring_head(
    src: &[u8],
    dst: &mut [u8],
    src_stride: usize,
    start_win: usize,
    n_rows: usize,
    flush_fn: impl Fn(usize, usize) -> Result<(), Box<dyn std::error::Error>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let row_bytes = 128 * 2;
    let contiguous = start_win + n_rows <= 2048;
    for h in 0..10usize {
        if contiguous {
            let span = n_rows * row_bytes;
            let s_off = (h * src_stride) * row_bytes;
            let d_off = (h * 2048 + start_win) * row_bytes;
            dst[d_off..d_off + span].copy_from_slice(&src[s_off..s_off + span]);
            flush_fn(d_off, span)?;
        } else {
            let first_n = 2048 - start_win;
            let second_n = n_rows - first_n;
            let s0 = (h * src_stride) * row_bytes;
            let d0 = (h * 2048 + start_win) * row_bytes;
            dst[d0..d0 + first_n * row_bytes].copy_from_slice(&src[s0..s0 + first_n * row_bytes]);
            flush_fn(d0, first_n * row_bytes)?;
            let s1 = (h * src_stride + first_n) * row_bytes;
            let d1 = (h * 2048) * row_bytes;
            dst[d1..d1 + second_n * row_bytes].copy_from_slice(&src[s1..s1 + second_n * row_bytes]);
            flush_fn(d1, second_n * row_bytes)?;
        }
    }
    Ok(())
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn fill_rope_rows(
    rope: &[u8],
    slot: BufSlot,
    count: usize,
    is_sin: bool,
    row_at: impl Fn(usize) -> usize,
) -> usize {
    let take = (count * 64).min(slot.size);
    let dst = unsafe { slot.as_mut_slice(take) };
    let half = if is_sin { gguf::ROPE_HALF_BYTES } else { 0 };
    for off in 0..count {
        let base = off * 64;
        if base + 64 <= take {
            let r_off = half + row_at(off) * gguf::ROPE_ROW_F32_BYTES;
            dst[base..base + 64].copy_from_slice(&gguf::f32_row_bf16(
                &rope[r_off..r_off + gguf::ROPE_ROW_F32_BYTES],
            ));
        }
    }
    take
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub(super) struct AsyncInterpState {
    pub(super) rt: &'static InterpreterRuntime,
    pub(super) stream: NpuStream,
    pub(super) wait_mode: WaitMode,
    pub(super) _loop_model: InterpModel,
    pub(super) loop_task: PreparedTask,
    pub(super) _head_model: InterpModel,
    pub(super) head_task: PreparedTask,
    pub(super) _dfl_model: Option<InterpModel>,
    pub(super) dfl_task: Option<PreparedTask>,
    pub(super) _dfl_inj_model: Option<InterpModel>,
    pub(super) dfl_inj_task: Option<PreparedTask>,
    pub(super) loop_done: CompletionToken,
    pub(super) ver_done: CompletionToken,
    pub(super) dfl_done: CompletionToken,
    pub(super) loop_inflight_tid: Option<u32>,
    pub(super) ver_inflight_tid: Option<u32>,
    pub(super) dfl_inflight_tid: Option<u32>,
}

/// Execution backend: async stream or sync engine.
#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub(super) enum ExecBackend {
    AsyncInterp(Box<AsyncInterpState>),
    SyncEngine {
        loop_model: tessera_gpukit::ax8860::Kernel,
        head_model: tessera_gpukit::ax8860::Kernel,
        dfl_model: Option<tessera_gpukit::ax8860::Kernel>,
        dfl_inj_model: Option<tessera_gpukit::ax8860::Kernel>,
    },
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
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

#[cfg(all(feature = "ax8860", target_os = "linux", target_arch = "aarch64"))]
#[inline]
pub(super) unsafe fn dc_cache_range<const INVALIDATE: bool>(addr: usize, len: usize) {
    let mut p = addr & !63;
    let end = (addr + len + 63) & !63;
    while p < end {
        unsafe {
            if INVALIDATE {
                std::arch::asm!(
                    "dc civac, {p}",
                    p = in(reg) p,
                    options(nostack, preserves_flags)
                );
            } else {
                std::arch::asm!(
                    "dc cvac, {p}",
                    p = in(reg) p,
                    options(nostack, preserves_flags)
                );
            }
        }
        p += 64;
    }
    unsafe {
        std::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
}

/// Starts the AX8860P HTTP server from CLI arguments.
#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    http::run()
}

/// Starts the AX8860P HTTP server from CLI arguments.
#[cfg(not(all(feature = "ax8860", target_os = "linux")))]
pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    Err("rebuild on Linux with --features ax8860".into())
}
