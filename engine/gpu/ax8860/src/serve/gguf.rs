//! GGUF tokenizer, PLE lookup, and chat prompt encoding.

pub(super) const TOKEN_EMBD_OFFSET: u64 = 39_891_066_880;
pub(super) const TOKEN_EMBD_ROW_BYTES: u64 = 4096;
pub(super) const TOKEN_EMBD_VOCAB: u64 = 248_320;
pub(super) const ROPE_POSITIONS: usize = 32_768;
pub(super) const ROPE_ROW_F32_BYTES: usize = 128;
pub(super) const ROPE_HALF_BYTES: usize = ROPE_POSITIONS * ROPE_ROW_F32_BYTES;
pub(super) const BOS_TOKEN_ID: u32 = 248_044;
pub(super) const EOS_TOKEN_ID: u32 = 248_046;

pub(super) use crate::bpe::Vocab;

pub(super) const PLE_OFFSET: u64 = 18_130_579_456;

/// Read-only memory-mapped file backing zero-syscall token embedding and PLE reads.
pub(super) struct MmapFile {
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub(super) fn open(path: &std::path::Path) -> Result<Self, Box<dyn std::error::Error>> {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())?;
        if len == 0 {
            return Err("cannot mmap empty file".into());
        }
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error().into());
        }
        let ptr = raw as *const u8;
        // Random access hint avoids kernel readahead amplification.
        let ple_off = PLE_OFFSET as usize;
        if ple_off < len {
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
            let aligned = ple_off & !(page - 1);
            let span = len - aligned;
            unsafe {
                let _ = libc::madvise(
                    ptr.add(aligned) as *mut libc::c_void,
                    span,
                    libc::MADV_RANDOM,
                );
            }
        }
        Ok(Self { ptr, len })
    }

    #[inline]
    pub(super) fn raw_parts(&self) -> (*const u8, usize) {
        (self.ptr, self.len)
    }

    #[inline]
    pub(super) fn slice(&self, offset: u64, len: usize) -> Option<&[u8]> {
        let start = usize::try_from(offset).ok()?;
        let end = start.checked_add(len)?;
        if end > self.len {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts(self.ptr.add(start), len) })
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

pub(super) struct PleConfig {
    heads_per_ngram: usize,
    pub(super) row_elems: usize,
    multipliers: Vec<i64>,
    pub(super) offsets: Vec<i64>,
    vocab_sizes: Vec<i64>,
}

impl PleConfig {
    pub(super) fn from_json(path: &std::path::Path) -> Option<Self> {
        let val: serde_json::Value = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
        let ple = val.get("ple").unwrap_or(&val);
        let heads_per_ngram = ple
            .get("heads_per_ngram")
            .and_then(|v| v.as_u64())
            .unwrap_or(8) as usize;
        let row_elems = ple.get("row_elems").and_then(|v| v.as_u64()).unwrap_or(128) as usize;
        let parse_i64_vec = |key: &str| -> Vec<i64> {
            ple.get(key)
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|x| x.as_i64()).collect())
                .unwrap_or_default()
        };
        let multipliers = parse_i64_vec("layer_multipliers");
        let offsets = parse_i64_vec("head_offsets");
        let vocab_sizes = parse_i64_vec("head_vocab_sizes");
        if multipliers.len() < 2 || offsets.is_empty() || offsets.len() != vocab_sizes.len() {
            return None;
        }
        Some(Self {
            heads_per_ngram,
            row_elems,
            multipliers,
            offsets,
            vocab_sizes,
        })
    }

    pub(super) fn fill_row_ids(&self, history: &[u32], out: &mut Vec<u64>) {
        out.clear();
        let cur = i64::from(*history.last().unwrap_or(&0));
        let prev1 = if history.len() >= 2 {
            i64::from(history[history.len() - 2])
        } else {
            i64::from(BOS_TOKEN_ID)
        };
        let prev2 = if history.len() >= 3 {
            i64::from(history[history.len() - 3])
        } else {
            i64::from(BOS_TOKEN_ID)
        };
        let two = cur.wrapping_mul(self.multipliers[0]) ^ prev1.wrapping_mul(self.multipliers[1]);
        let m2 = self.multipliers.get(2).copied().unwrap_or(0);
        let three = two ^ prev2.wrapping_mul(m2);
        for (h, (&off, &vsz)) in self.offsets.iter().zip(self.vocab_sizes.iter()).enumerate() {
            let mix = if h < self.heads_per_ngram { two } else { three };
            let idx = (mix.rem_euclid(vsz.max(1)) + off) as u64;
            out.push(idx);
        }
    }
}

pub(super) fn f32_row_bf16(src: &[u8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (i, chunk) in src.as_chunks::<4>().0.iter().take(32).enumerate() {
        let bits = u32::from_le_bytes(*chunk);
        let lsb = (bits >> 16) & 1;
        let bf16 = (bits.wrapping_add(0x7fff + lsb) >> 16) as u16;
        let bytes = bf16.to_le_bytes();
        out[2 * i] = bytes[0];
        out[2 * i + 1] = bytes[1];
    }
    out
}

pub(super) const IM_START_ID: u32 = 248_045;
pub(super) const IM_END_ID: u32 = 248_046;
pub(super) const THINK_START_ID: u32 = 248_068;
pub(super) const THINK_END_ID: u32 = 248_069;

pub(super) fn encode_chat_prompt(req: &serde_json::Value, vocab: &Vocab) -> Vec<u32> {
    if let Some(arr) = req.get("prompt_ids").and_then(|v| v.as_array())
        && !arr.is_empty()
    {
        return arr
            .iter()
            .filter_map(|v| v.as_u64().map(|x| x as u32))
            .collect();
    }
    if let Some(arr) = req.get("messages").and_then(|v| v.as_array())
        && !arr.is_empty()
    {
        let mut out = Vec::new();
        for msg in arr {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = msg.get("content").and_then(|v| v.as_str()).unwrap_or("");
            out.push(IM_START_ID);
            out.extend(vocab.encode(&format!("{role}\n{content}")));
            out.push(IM_END_ID);
            out.extend(vocab.encode("\n"));
        }
        out.push(IM_START_ID);
        out.extend(vocab.encode("assistant\n"));
        out.push(THINK_START_ID);
        out.extend(vocab.encode("\n\n"));
        out.push(THINK_END_ID);
        out.extend(vocab.encode("\n\n"));
        return out;
    }
    let raw = req.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
    vocab.encode(raw)
}

pub(super) fn load_selector(
    explicit: Option<&std::path::Path>,
    pack_val: Option<&serde_json::Value>,
    pack_dir: &std::path::Path,
    banks_dir: Option<&std::path::Path>,
    model_rank: Option<usize>,
) -> Result<Option<crate::selector::Selector>, Box<dyn std::error::Error>> {
    use crate::selector::{CodebookOrder, Selector, parse_order};
    use std::path::PathBuf;

    let sel_meta = pack_val.and_then(|v| v.get("selector"));
    let meta_rank = sel_meta
        .and_then(|s| s.get("rank"))
        .and_then(|v| v.as_u64())
        .map(|r| r as usize);
    let meta_order = if let Some(arr) = sel_meta
        .and_then(|s| s.get("order"))
        .and_then(|v| v.as_array())
    {
        if arr.len() != 2 {
            return Err("selector order in dflash_pack.json must have 2 entries".into());
        }
        let a = arr[0].as_str().ok_or("selector order[0] must be string")?;
        let b = arr[1].as_str().ok_or("selector order[1] must be string")?;
        parse_order(a, b)?
    } else {
        CodebookOrder::PredFirst
    };

    struct Target {
        path: PathBuf,
        off: u64,
        rows: Option<usize>,
        rank: usize,
        order: CodebookOrder,
        tag: &'static str,
    }
    let target = if let Some(path) = explicit {
        let rank = meta_rank
            .or(model_rank)
            .ok_or("cannot determine selector rank for --dflash-selector")?;
        Some(Target {
            path: path.to_path_buf(),
            off: 0,
            rows: None,
            rank,
            order: meta_order,
            tag: "",
        })
    } else if let Some(meta) = sel_meta
        && let Some(raw_file) = meta.get("file").and_then(|v| v.as_str())
    {
        if let Some(dt) = meta.get("dtype").and_then(|v| v.as_str())
            && dt != "f16"
        {
            return Err(format!("unsupported selector dtype {dt} (expected f16)").into());
        }
        let p = PathBuf::from(raw_file);
        let resolved = if p.is_absolute() {
            p
        } else if pack_dir.join(&p).exists() {
            pack_dir.join(&p)
        } else if let Some(bdir) = banks_dir
            && bdir.join(&p).exists()
        {
            bdir.join(&p)
        } else {
            pack_dir.join(&p)
        };
        if !resolved.exists() {
            eprintln!(
                "  [init] dflash_selector missing at {}, falling back to dfl_out[05] argmax",
                resolved.display()
            );
            return Ok(None);
        }
        let off = meta.get("off").and_then(|v| v.as_u64()).unwrap_or(0);
        let rows = meta
            .get("rows")
            .and_then(|v| v.as_u64())
            .map(|r| r as usize);
        let rank = meta_rank
            .or(model_rank)
            .ok_or("missing selector rank in dflash_pack.json")?;
        Some(Target {
            path: resolved,
            off,
            rows,
            rank,
            order: meta_order,
            tag: "",
        })
    } else {
        let mut found = None;
        for dir in banks_dir.into_iter().chain(std::iter::once(pack_dir)) {
            let candidate = dir.join("dflash2-selector-f16.bin");
            if candidate.exists() {
                let rank = model_rank
                    .ok_or("cannot determine selector rank from dfl_step output[03] shape")?;
                found = Some(Target {
                    path: candidate,
                    off: 0,
                    rows: None,
                    rank,
                    order: CodebookOrder::PredFirst,
                    tag: " auto-discovered",
                });
                break;
            }
        }
        found
    };

    let Some(Target {
        path,
        off,
        rows,
        rank,
        order,
        tag,
    }) = target
    else {
        eprintln!("  [init] dflash_selector not found, falling back to dfl_out[05] argmax");
        return Ok(None);
    };
    let sel = Selector::from_file(&path, off, rows, rank, order)?;
    if let Some(mr) = model_rank
        && sel.rank() != mr
    {
        return Err(format!(
            "selector rank {} does not match model output[03] rank {mr}",
            sel.rank()
        )
        .into());
    }
    eprintln!(
        "  [init] dflash_selector{tag}={} rows={} rank={} order={:?}",
        path.display(),
        sel.vocab(),
        sel.rank(),
        sel.order()
    );
    Ok(Some(sel))
}

pub(super) fn load_pack_banks(
    json_path: &std::path::Path,
    default_bin: &str,
) -> Result<
    (
        serde_json::Value,
        std::collections::HashMap<String, crate::stage::BankMeta>,
    ),
    Box<dyn std::error::Error>,
> {
    use crate::stage::BankMeta;
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};

    let val: serde_json::Value = serde_json::from_slice(&std::fs::read(json_path)?)?;
    let base_dir = json_path.parent().unwrap_or(Path::new("."));
    let default_file = val
        .get("file")
        .and_then(|v| v.as_str())
        .unwrap_or(default_bin);
    let mut map = HashMap::new();
    if let Some(obj) = val
        .get("banks")
        .or_else(|| val.get("tensors"))
        .and_then(|v| v.as_object())
    {
        for (name, entry) in obj {
            let rel = entry
                .get("file")
                .and_then(|v| v.as_str())
                .unwrap_or(default_file);
            let raw_path = PathBuf::from(rel);
            let path = if raw_path.is_absolute() {
                raw_path
            } else {
                base_dir.join(raw_path)
            };
            let offset = entry
                .get("off")
                .or_else(|| entry.get("offset"))
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("missing off for bank {name} in {}", json_path.display()))?;
            let bytes = entry
                .get("bytes")
                .or_else(|| entry.get("nbytes"))
                .or_else(|| entry.get("size"))
                .and_then(|v| v.as_u64())
                .ok_or_else(|| {
                    format!("missing bytes for bank {name} in {}", json_path.display())
                })?;
            if bytes > 0 {
                map.insert(
                    name.clone(),
                    BankMeta {
                        path,
                        offset,
                        bytes,
                    },
                );
            }
        }
    }
    Ok((val, map))
}

pub(super) fn discover_ver_pack(
    explicit: Option<&std::path::Path>,
    ver_head: Option<&std::path::Path>,
    kdir: &std::path::Path,
) -> Option<std::path::PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    let head_path = ver_head?;
    let dir = head_path.parent()?;
    let stem = head_path.file_stem()?.to_string_lossy();
    let kdir_banks = kdir.join("qwen4exp-banks.json");
    let candidates = [
        dir.join(format!("{stem}.json")),
        dir.join(format!("{stem}_pack.json")),
        dir.join("ver_head_pack.json"),
        dir.join("qwen4exp-banks.json"),
    ];
    candidates
        .into_iter()
        .find(|cand| cand.exists() && *cand != kdir_banks)
}

pub(super) fn alloc_stream_bank(
    ctx: &tessera_gpukit::ax8860::Context,
    pool: &mut crate::runner::CmmPool<'_>,
    name: &str,
    meta: &crate::stage::BankMeta,
    alloc_bytes: usize,
) -> Result<u64, Box<dyn std::error::Error>> {
    use tessera_gpukit::device::Device;
    if !meta.path.exists() {
        return Err(format!(
            "bank tensor {name} backing file missing: {}",
            meta.path.display()
        )
        .into());
    }
    let ptr = pool.alloc_cached(alloc_bytes)?;
    let raw_bytes = meta.bytes as usize;
    if raw_bytes < alloc_bytes {
        ctx.zero(ptr, alloc_bytes)?;
    }
    crate::runner::stream_bank(ctx, &meta.path, meta.offset, raw_bytes, ptr)?;
    if raw_bytes < alloc_bytes {
        ctx.flush_cache(ptr, alloc_bytes)?;
    }
    Ok(ptr)
}

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::stage::{PLE_BF16_BYTES, PLE_ROW_BYTES, decode_ple};

/// Total byte size of Q8_0 PLE table.
pub(super) const PLE_TOTAL_BYTES: usize = 160_003_086 * PLE_ROW_BYTES;

/// Loads the BF16 token embedding table into host RAM.
pub(super) fn load_token_embd(
    gguf_path: &Path,
    threads: usize,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let total = (TOKEN_EMBD_VOCAB * TOKEN_EMBD_ROW_BYTES) as usize;
    let mut buf = vec![0u8; total];
    let n_threads = threads.clamp(1, 8);
    let chunk_size = total.div_ceil(n_threads);
    let base_addr = buf.as_mut_ptr() as usize;
    let mut handles = Vec::with_capacity(n_threads);
    for tid in 0..n_threads {
        let off = tid * chunk_size;
        if off >= total {
            break;
        }
        let len = (total - off).min(chunk_size);
        let path = gguf_path.to_path_buf();
        handles.push(thread::spawn(move || -> std::io::Result<()> {
            let file = File::open(&path)?;
            let dst = unsafe { std::slice::from_raw_parts_mut((base_addr + off) as *mut u8, len) };
            file.read_exact_at(dst, TOKEN_EMBD_OFFSET + off as u64)
        }));
    }
    for h in handles {
        h.join().map_err(|_| "token_embd loader panicked")??;
    }
    Ok(buf)
}

/// Pinned CMM buffer holding leading PLE bytes.
pub(super) struct PleCmmBuffer {
    base_vir: u64,
    cap_bytes: usize,
    loaded_bytes: Arc<AtomicU64>,
    loader_handles: Vec<JoinHandle<()>>,
}

impl PleCmmBuffer {
    /// Allocates cached CMM and starts parallel PLE loading.
    pub(super) fn start(
        pool: &mut crate::runner::CmmPool<'_>,
        gguf_path: &Path,
        gb: usize,
        sync_wait: bool,
        threads: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let want = (gb.saturating_mul(1024 * 1024 * 1024)).min(PLE_TOTAL_BYTES);
        if want == 0 {
            return Err("ple_cmm_gb must be positive".into());
        }
        let base_vir = pool.alloc_cached(want)?;
        let loaded_bytes = Arc::new(AtomicU64::new(0));
        let n_threads = threads.clamp(1, 16);
        let chunk_bytes = 64usize * 1024 * 1024;
        let total_chunks = want.div_ceil(chunk_bytes);
        let next_chunk = Arc::new(AtomicUsize::new(0));
        let done_chunks = Arc::new(AtomicUsize::new(0));

        // Track contiguous prefix loaded in 64 MiB chunks.
        let mut loader_handles = Vec::with_capacity(n_threads);
        let chunk_flags: Arc<Vec<AtomicBool>> =
            Arc::new((0..total_chunks).map(|_| AtomicBool::new(false)).collect());
        let path_owned = gguf_path.to_path_buf();

        for _ in 0..n_threads {
            let path = path_owned.clone();
            let next_c = Arc::clone(&next_chunk);
            let done_c = Arc::clone(&done_chunks);
            let flags = Arc::clone(&chunk_flags);
            let loaded = Arc::clone(&loaded_bytes);
            loader_handles.push(thread::spawn(move || {
                let Ok(file) = File::open(&path) else {
                    return;
                };
                loop {
                    let ci = next_c.fetch_add(1, Ordering::Relaxed);
                    if ci >= total_chunks {
                        break;
                    }
                    let off = ci * chunk_bytes;
                    let len = (want - off).min(chunk_bytes);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((base_vir as *mut u8).add(off), len)
                    };
                    if file.read_exact_at(dst, PLE_OFFSET + off as u64).is_err() {
                        break;
                    }
                    flags[ci].store(true, Ordering::Release);
                    let _ = done_c.fetch_add(1, Ordering::AcqRel);
                    // Advance contiguous loaded prefix monotonically.
                    loop {
                        let cur = loaded.load(Ordering::Acquire) as usize;
                        if cur >= want {
                            break;
                        }
                        let cur_ci = cur / chunk_bytes;
                        if cur_ci >= total_chunks || !flags[cur_ci].load(Ordering::Acquire) {
                            break;
                        }
                        let new_end = ((cur_ci + 1) * chunk_bytes).min(want) as u64;
                        if loaded
                            .compare_exchange(
                                cur as u64,
                                new_end,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            )
                            .is_ok()
                        {
                            continue;
                        }
                    }
                }
            }));
        }

        let mut buf = Self {
            base_vir,
            cap_bytes: want,
            loaded_bytes,
            loader_handles,
        };
        if sync_wait {
            buf.wait_loaded();
        }
        Ok(buf)
    }

    pub(super) fn wait_loaded(&mut self) {
        for h in self.loader_handles.drain(..) {
            let _ = h.join();
        }
    }

    #[inline]
    pub(super) fn cap_bytes(&self) -> usize {
        self.cap_bytes
    }

    #[inline]
    pub(super) fn loaded_bytes(&self) -> u64 {
        self.loaded_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn raw_ptr(&self) -> u64 {
        self.base_vir
    }
}

impl Drop for PleCmmBuffer {
    fn drop(&mut self) {
        self.wait_loaded();
    }
}

/// One PLE cache miss to fetch and decode in parallel.
#[derive(Clone, Copy)]
pub(super) struct PleMiss {
    pub(super) row_id: u64,
    pub(super) dst_off: usize,
    pub(super) row_copy: usize,
}

struct BatchJob {
    misses_ptr: *const PleMiss,
    misses_len: usize,
    out_bf16_ptr: *mut [u8; PLE_BF16_BYTES],
    dst_ptr: *mut u8,
    dst_len: usize,
    mmap_ptr: *const u8,
    mmap_len: usize,
    cmm_ptr: *const u8,
    cmm_loaded: u64,
    next_idx: AtomicUsize,
    remaining: AtomicUsize,
}

unsafe impl Send for BatchJob {}
unsafe impl Sync for BatchJob {}

struct SharedPool {
    job: Mutex<Option<Arc<BatchJob>>>,
    cv: Condvar,
    epoch: AtomicU64,
    shutdown: AtomicBool,
}

/// Persistent worker pool for parallel PLE decode.
pub(super) struct PleWorkerPool {
    shared: Arc<SharedPool>,
    handles: Vec<JoinHandle<()>>,
    n_threads: usize,
}

impl PleWorkerPool {
    pub(super) fn new(n_threads: usize) -> Self {
        let n_threads = n_threads.clamp(1, 16);
        let shared = Arc::new(SharedPool {
            job: Mutex::new(None),
            cv: Condvar::new(),
            epoch: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
        });
        let mut handles = Vec::with_capacity(n_threads.saturating_sub(1));
        for _ in 1..n_threads {
            let st = Arc::clone(&shared);
            handles.push(thread::spawn(move || worker_loop(st)));
        }
        Self {
            shared,
            handles,
            n_threads,
        }
    }

    /// Executes `misses` in parallel across worker threads + caller thread.
    pub(super) fn decode_batch(
        &self,
        misses: &[PleMiss],
        out_bf16: &mut [[u8; PLE_BF16_BYTES]],
        dst: &mut [u8],
        mmap: &MmapFile,
        cmm: Option<&PleCmmBuffer>,
    ) {
        if misses.is_empty() {
            return;
        }
        let (mmap_ptr, mmap_len) = mmap.raw_parts();
        let (cmm_ptr, cmm_loaded) = match cmm {
            Some(c) => (c.raw_ptr() as *const u8, c.loaded_bytes()),
            None => (std::ptr::null(), 0),
        };
        let job = Arc::new(BatchJob {
            misses_ptr: misses.as_ptr(),
            misses_len: misses.len(),
            out_bf16_ptr: out_bf16.as_mut_ptr(),
            dst_ptr: dst.as_mut_ptr(),
            dst_len: dst.len(),
            mmap_ptr,
            mmap_len,
            cmm_ptr,
            cmm_loaded,
            next_idx: AtomicUsize::new(0),
            remaining: AtomicUsize::new(misses.len()),
        });
        if self.n_threads <= 1 || misses.len() < 4 {
            for i in 0..misses.len() {
                run_one(&job, i);
            }
            return;
        }
        {
            let mut guard = self.shared.job.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(Arc::clone(&job));
            self.shared.epoch.fetch_add(1, Ordering::Release);
            self.shared.cv.notify_all();
        }
        loop {
            let idx = job.next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= job.misses_len {
                break;
            }
            run_one(&job, idx);
            job.remaining.fetch_sub(1, Ordering::Release);
        }
        while job.remaining.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        let mut guard = self.shared.job.lock().unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }
}

impl Drop for PleWorkerPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let _guard = self.shared.job.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.epoch.fetch_add(1, Ordering::Release);
            self.shared.cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[inline]
fn run_one(job: &BatchJob, idx: usize) {
    let miss = unsafe { *job.misses_ptr.add(idx) };
    let byte_off = miss.row_id * (PLE_ROW_BYTES as u64);
    let raw: &[u8; PLE_ROW_BYTES] =
        if !job.cmm_ptr.is_null() && byte_off + (PLE_ROW_BYTES as u64) <= job.cmm_loaded {
            unsafe { &*(job.cmm_ptr.add(byte_off as usize) as *const [u8; PLE_ROW_BYTES]) }
        } else {
            let abs_off = (PLE_OFFSET + byte_off) as usize;
            if abs_off + PLE_ROW_BYTES > job.mmap_len {
                return;
            }
            unsafe { &*(job.mmap_ptr.add(abs_off) as *const [u8; PLE_ROW_BYTES]) }
        };
    let out = unsafe { &mut *job.out_bf16_ptr.add(idx) };
    decode_ple(raw, out);
    let take = miss.row_copy.min(job.dst_len.saturating_sub(miss.dst_off));
    if take > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(out.as_ptr(), job.dst_ptr.add(miss.dst_off), take);
        }
    }
}

fn worker_loop(shared: Arc<SharedPool>) {
    let mut seen_epoch = shared.epoch.load(Ordering::Acquire);
    loop {
        let job_opt = {
            let mut guard = shared.job.lock().unwrap_or_else(|e| e.into_inner());
            while !shared.shutdown.load(Ordering::Acquire)
                && (shared.epoch.load(Ordering::Acquire) == seen_epoch || guard.is_none())
            {
                guard = shared.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            seen_epoch = shared.epoch.load(Ordering::Acquire);
            guard.as_ref().map(Arc::clone)
        };
        if let Some(job) = job_opt {
            loop {
                let idx = job.next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= job.misses_len {
                    break;
                }
                run_one(&job, idx);
                job.remaining.fetch_sub(1, Ordering::Release);
            }
        }
    }
}

/// Growable DFlash2 head_dim=128 RoPE table.
pub(super) struct DflRopeTable {
    inv_freq: [f64; 64],
    cos: Vec<f32>,
    sin: Vec<f32>,
    len_pos: usize,
}

impl DflRopeTable {
    pub(super) fn new(initial_positions: usize) -> Self {
        let mut inv_freq = [0.0f64; 64];
        for (i, slot) in inv_freq.iter_mut().enumerate() {
            *slot = 10_000_000.0f64.powf(-((2 * i) as f64) / 128.0);
        }
        let mut tbl = Self {
            inv_freq,
            cos: Vec::new(),
            sin: Vec::new(),
            len_pos: 0,
        };
        tbl.ensure(initial_positions);
        tbl
    }

    pub(super) fn ensure(&mut self, needed_pos: usize) {
        if needed_pos <= self.len_pos {
            return;
        }
        let target = needed_pos.next_power_of_two().max(self.len_pos + 1024);
        self.cos.resize(target * 64, 0.0);
        self.sin.resize(target * 64, 0.0);
        for p in self.len_pos..target {
            let pf = p as f64;
            let base = p * 64;
            for i in 0..64usize {
                let angle = pf * self.inv_freq[i];
                self.cos[base + i] = angle.cos() as f32;
                self.sin[base + i] = angle.sin() as f32;
            }
        }
        self.len_pos = target;
    }

    #[inline]
    pub(super) fn cos_row(&self, pos: usize) -> &[f32] {
        let base = pos * 64;
        &self.cos[base..base + 64]
    }

    #[inline]
    pub(super) fn sin_row(&self, pos: usize) -> &[f32] {
        let base = pos * 64;
        &self.sin[base..base + 64]
    }
}
