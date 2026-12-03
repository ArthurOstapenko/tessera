//! Host-side n-gram embedding tables for layer PLE / Engram inputs.

use crate::Row;
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::Arc;
use tessera_graph::{Bf16, E4M3};
use tessera_mem::Tensor;

mod pool;
#[cfg(test)]
mod pool_test;
use pool::{MultiSpan, ReadPool, Span, advise_random, read_multi};

/// On-disk row encoding for a PLE table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PleRowFormat {
    /// Unscaled little-endian F32 values (`row_dim * 4` bytes/row).
    F32,
    /// Unscaled little-endian BF16 values (`row_dim * 2` bytes/row).
    Bf16,
    /// FP8 E4M3 values (`row_dim` bytes/row) with one global scale.
    Fp8(f32),
    /// Per-row BF16-scaled FP8 E4M3 padded to `stride` bytes.
    Fp8RowScale { stride: usize },
}

impl PleRowFormat {
    fn disk_bytes(self, row_dim: usize) -> usize {
        match self {
            Self::F32 => row_dim * 4,
            Self::Bf16 => row_dim * 2,
            Self::Fp8(_) => row_dim,
            Self::Fp8RowScale { stride } => stride,
        }
    }

    fn cache_bytes(self, row_dim: usize) -> usize {
        match self {
            Self::F32 => row_dim * 4,
            Self::Bf16 => row_dim * 2,
            Self::Fp8(_) => row_dim,
            Self::Fp8RowScale { .. } => row_dim + 2,
        }
    }
}

/// One contiguous row shard of an on-disk PLE table.
#[derive(Clone, Debug, PartialEq)]
pub struct PleShard {
    pub path: PathBuf,
    /// Byte offset where shard rows begin in `path`.
    pub data_offset: u64,
    /// Row count in this shard.
    pub rows: u64,
    /// Optional per-shard FP8 scale.
    pub fp8_scale: Option<f32>,
}

impl PleShard {
    /// Creates a shard without a per-shard FP8 scale.
    pub fn new(path: PathBuf, data_offset: u64, rows: u64) -> Self {
        Self {
            path,
            data_offset,
            rows,
            fp8_scale: None,
        }
    }

    /// Creates a shard spanning the rest of `path` after `data_offset`.
    pub fn from_file(path: PathBuf, data_offset: u64, row_bytes: usize) -> io::Result<Self> {
        let bad = |msg| io::Error::new(io::ErrorKind::InvalidInput, msg);
        if row_bytes == 0 {
            return Err(bad("PLE row_bytes must be positive"));
        }
        let avail = std::fs::metadata(&path)?
            .len()
            .checked_sub(data_offset)
            .ok_or_else(|| bad("PLE shard offset exceeds file size"))?;
        Ok(Self::new(path, data_offset, avail / row_bytes as u64))
    }

    /// Sets a per-shard FP8 scale override.
    pub fn with_fp8_scale(mut self, scale: f32) -> Self {
        self.fp8_scale = Some(scale);
        self
    }
}

/// Configuration for one on-disk n-gram embedding table.
#[derive(Clone, Debug)]
pub struct PleTable {
    /// Contiguous row shards covering logical rows `0..total_rows`.
    pub shards: Vec<PleShard>,
    pub format: PleRowFormat,
    /// One per n-gram place, the current token first.
    pub multipliers: Vec<i64>,
    /// Per head, its first row. Bigram heads come first.
    pub offsets: Vec<i64>,
    /// Per head, its row count.
    pub vocab_sizes: Vec<i64>,
    /// Optional token-id compression table with `pad_token` fallback.
    pub token_map: Option<Vec<i32>>,
}

impl PleTable {
    pub fn heads(&self) -> usize {
        self.offsets.len()
    }

    fn misfit(&self, row_dim: usize) -> Option<String> {
        let heads = self.heads();
        if self.vocab_sizes.len() != heads {
            return Some(format!(
                "{heads} offsets but {} vocab sizes",
                self.vocab_sizes.len()
            ));
        }
        if self.multipliers.is_empty() {
            if heads != 1 {
                return Some(format!("direct table requires 1 head, got {heads}"));
            }
        } else {
            let orders = self.multipliers.len().saturating_sub(1);
            if orders == 0 {
                return Some(format!(
                    "{} multipliers, want 2 or more",
                    self.multipliers.len()
                ));
            }
            if heads == 0 || !heads.is_multiple_of(orders) {
                return Some(format!(
                    "{heads} heads do not split over {orders} n-gram orders"
                ));
            }
        }
        if let PleRowFormat::Fp8(scale) = self.format
            && !scale.is_finite()
        {
            return Some("FP8 scale must be finite".into());
        }
        if let PleRowFormat::Fp8RowScale { stride } = self.format
            && stride < row_dim + 2
        {
            return Some(format!(
                "row stride {stride} smaller than row_dim + 2 ({})",
                row_dim + 2
            ));
        }
        let mut needed_rows = 0u64;
        for (&offset, &vocab) in self.offsets.iter().zip(&self.vocab_sizes) {
            if vocab <= 0 {
                return Some("a head has no rows".into());
            }
            let Some(end) = u64::try_from(offset)
                .ok()
                .and_then(|o| o.checked_add(vocab as u64))
            else {
                return Some(format!("invalid head range {offset}+{vocab}"));
            };
            needed_rows = needed_rows.max(end);
        }
        if self.shards.is_empty() {
            return Some("PLE table requires at least one shard".into());
        }
        let disk_bytes = self.format.disk_bytes(row_dim) as u64;
        let is_fp8 = matches!(self.format, PleRowFormat::Fp8(_));
        let mut total_rows = 0u64;
        for (i, shard) in self.shards.iter().enumerate() {
            if shard.rows == 0 {
                return Some(format!("PLE shard {i} has zero rows"));
            }
            if shard
                .rows
                .checked_mul(disk_bytes)
                .and_then(|b| shard.data_offset.checked_add(b))
                .is_none()
            {
                return Some(format!("PLE shard {i} byte range overflows u64"));
            }
            if shard.fp8_scale.is_some_and(|s| !is_fp8 || !s.is_finite()) {
                return Some(format!("PLE shard {i} has invalid fp8_scale"));
            }
            let Some(next) = total_rows.checked_add(shard.rows) else {
                return Some("PLE shard row count overflows u64".into());
            };
            total_rows = next;
        }
        (total_rows < needed_rows)
            .then(|| format!("PLE shards cover {total_rows} rows, need {needed_rows}"))
    }
}

/// Configuration for on-disk PLE tables concatenated per row.
#[derive(Clone, Debug)]
pub struct PleConfig {
    pub tables: Vec<PleTable>,
    pub pad_token: i32,
    /// When true, tokens at or before `pad_token` read as `pad_token`.
    pub stop_at_eos: bool,
    pub row_dim: usize,
    pub cache_rows: usize,
}

impl PleConfig {
    /// Default cache size per table: 524,288 rows.
    pub const DEFAULT_CACHE_ROWS: usize = 1 << 19;

    /// Single-table config with EOS boundary stopping.
    pub fn single(table: PleTable, pad_token: i32, row_dim: usize, cache_rows: usize) -> Self {
        Self {
            tables: vec![table],
            pad_token,
            stop_at_eos: true,
            row_dim,
            cache_rows,
        }
    }

    /// Direct token embedding table indexed by token id.
    pub fn direct(
        path: PathBuf,
        data_offset: u64,
        format: PleRowFormat,
        vocab: usize,
        row_dim: usize,
        cache_rows: usize,
    ) -> Self {
        Self {
            tables: vec![PleTable {
                shards: vec![PleShard::new(path, data_offset, vocab as u64)],
                format,
                multipliers: Vec::new(),
                offsets: vec![0],
                vocab_sizes: vec![vocab as i64],
                token_map: None,
            }],
            pad_token: 0,
            stop_at_eos: false,
            row_dim,
            cache_rows,
        }
    }

    pub fn heads(&self) -> usize {
        self.tables.iter().map(PleTable::heads).sum()
    }

    pub fn embed_dim(&self) -> usize {
        self.row_dim * self.heads()
    }

    fn misfit(&self) -> Option<String> {
        if self.tables.is_empty() {
            return Some("PLE requires at least one table".into());
        }
        if self.row_dim == 0 {
            return Some("PLE row_dim must be positive".into());
        }
        for t in &self.tables {
            if let Some(why) = t.misfit(self.row_dim) {
                return Some(why);
            }
        }
        None
    }
}

/// Maximum byte span for coalesced disk reads.
const COALESCE_BYTES: u64 = 4096;

struct ShardEntry {
    file_idx: usize,
    data_offset: u64,
    row_start: u64,
    row_end: u64,
    fp8_scale: f32,
}

struct ShardSpan {
    file_idx: usize,
    shard_idx: usize,
    span: Span,
}

struct TableReader {
    files: Vec<Arc<File>>,
    shards: Vec<ShardEntry>,
    uniform_scale: f32,
    has_shard_scales: bool,
    cfg: Arc<PleTable>,
    row_dim: usize,
    disk_bytes: usize,
    cache_bytes: usize,
    tags: Vec<u64>,
    data: Vec<u8>,
    mask: usize,
    read_buf: Vec<u8>,
    misses: Vec<(u64, usize)>,
    spans: Vec<ShardSpan>,
}

fn hash_table_token(
    cfg: &PleTable,
    history: &[i32],
    pad_token: i32,
    stop_at_eos: bool,
    ids: &mut [u64],
) {
    let compress = |raw: i32| -> i64 {
        let Some(lut) = &cfg.token_map else {
            return i64::from(raw);
        };
        let fallback = usize::try_from(pad_token)
            .ok()
            .and_then(|i| lut.get(i).copied())
            .unwrap_or(0);
        let mapped = usize::try_from(raw)
            .ok()
            .and_then(|i| lut.get(i).copied())
            .unwrap_or(fallback);
        i64::from(mapped)
    };
    let m = &cfg.multipliers;
    if m.is_empty() {
        let raw = history.last().copied().unwrap_or(pad_token);
        let tok = compress(raw);
        ids[0] = (tok.rem_euclid(cfg.vocab_sizes[0]) + cfg.offsets[0]) as u64;
        return;
    }
    let per = cfg.heads() / (m.len() - 1);
    let (mut mix, mut ended) = (0i64, false);
    for (j, &mj) in m.iter().enumerate() {
        let raw = match history.len().checked_sub(j + 1) {
            Some(at) if !ended => history[at],
            _ => pad_token,
        };
        if stop_at_eos {
            ended |= j > 0 && raw == pad_token;
        }
        mix ^= compress(raw).wrapping_mul(mj);
        let heads = j.saturating_sub(1) * per..j * per;
        let sizes = cfg.vocab_sizes[heads.clone()].iter();
        let rows = sizes.zip(&cfg.offsets[heads.clone()]);
        for (id, (size, offset)) in ids[heads].iter_mut().zip(rows) {
            *id = (mix.rem_euclid(*size) + offset) as u64;
        }
    }
}

impl TableReader {
    fn open(
        cfg: Arc<PleTable>,
        row_dim: usize,
        cache_rows: usize,
        open_files: &mut HashMap<PathBuf, Arc<File>>,
    ) -> io::Result<Self> {
        let mut files = Vec::new();
        let mut local_idx: HashMap<PathBuf, usize> = HashMap::new();
        let mut shards = Vec::with_capacity(cfg.shards.len());
        let base_scale = match cfg.format {
            PleRowFormat::Fp8(s) => s,
            _ => 1.0,
        };
        let mut row_start = 0u64;
        for s in &cfg.shards {
            let file_idx = if let Some(&idx) = local_idx.get(&s.path) {
                idx
            } else {
                let file = match open_files.get(&s.path) {
                    Some(f) => Arc::clone(f),
                    None => {
                        let f = Arc::new(File::open(&s.path)?);
                        advise_random(&f);
                        open_files.insert(s.path.clone(), Arc::clone(&f));
                        f
                    }
                };
                files.push(file);
                let idx = files.len() - 1;
                local_idx.insert(s.path.clone(), idx);
                idx
            };
            let row_end = row_start + s.rows;
            shards.push(ShardEntry {
                file_idx,
                data_offset: s.data_offset,
                row_start,
                row_end,
                fp8_scale: s.fp8_scale.unwrap_or(base_scale),
            });
            row_start = row_end;
        }
        let uniform_scale = shards[0].fp8_scale;
        let has_shard_scales = matches!(cfg.format, PleRowFormat::Fp8(_))
            && shards
                .iter()
                .any(|s| s.fp8_scale.to_bits() != uniform_scale.to_bits());
        let (cap, disk_bytes, cache_bytes) = (
            cache_rows.max(1).next_power_of_two(),
            cfg.format.disk_bytes(row_dim),
            cfg.format.cache_bytes(row_dim),
        );
        Ok(Self {
            files,
            shards,
            uniform_scale,
            has_shard_scales,
            row_dim,
            disk_bytes,
            cache_bytes,
            tags: vec![u64::MAX; cap],
            data: vec![0u8; cap * cache_bytes],
            mask: cap - 1,
            read_buf: vec![0u8; COALESCE_BYTES.max(disk_bytes as u64) as usize],
            misses: Vec::new(),
            spans: Vec::new(),
            cfg,
        })
    }

    fn shard_for(&self, row_id: u64) -> usize {
        if self.shards.len() == 1 {
            return 0;
        }
        self.shards.partition_point(|s| s.row_end <= row_id)
    }

    fn hash_token(&self, history: &[i32], pad_token: i32, stop_at_eos: bool, ids: &mut [u64]) {
        hash_table_token(&self.cfg, history, pad_token, stop_at_eos, ids);
    }

    fn decode(&self, raw: &[u8], fp8_scale: f32, dst: &mut [f32]) {
        match self.cfg.format {
            PleRowFormat::F32 => {
                let (quads, _) = raw[..self.row_dim * 4].as_chunks::<4>();
                for (o, b) in dst.iter_mut().zip(quads) {
                    *o = f32::from_le_bytes(*b);
                }
            }
            PleRowFormat::Bf16 => {
                let (pairs, _) = raw[..self.row_dim * 2].as_chunks::<2>();
                for (o, b) in dst.iter_mut().zip(pairs) {
                    *o = f32::from(Bf16(u16::from_le_bytes(*b)));
                }
            }
            PleRowFormat::Fp8(_) => {
                for (o, &b) in dst.iter_mut().zip(&raw[..self.row_dim]) {
                    *o = f32::from(E4M3(b)) * fp8_scale;
                }
            }
            PleRowFormat::Fp8RowScale { .. } => {
                let sb = [raw[self.row_dim], raw[self.row_dim + 1]];
                let scale = f32::from(Bf16(u16::from_le_bytes(sb)));
                for (o, &b) in dst.iter_mut().zip(&raw[..self.row_dim]) {
                    *o = f32::from(E4M3(b)) * scale;
                }
            }
        }
    }

    fn slot_index(&self, row_id: u64) -> usize {
        (row_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize) & self.mask
    }

    fn prepare_fetch(&mut self, jobs: &[(u64, usize)], out: &mut [f32]) {
        let dim = self.row_dim;
        self.misses.clear();
        self.spans.clear();
        for &(row_id, dst_off) in jobs {
            let idx = self.slot_index(row_id);
            if self.tags[idx] == row_id {
                let off = idx * self.cache_bytes;
                let scale = if self.has_shard_scales {
                    self.shards[self.shard_for(row_id)].fp8_scale
                } else {
                    self.uniform_scale
                };
                self.decode(
                    &self.data[off..off + self.cache_bytes],
                    scale,
                    &mut out[dst_off..dst_off + dim],
                );
            } else {
                self.misses.push((row_id, dst_off));
            }
        }
        if self.misses.is_empty() {
            return;
        }
        self.misses.sort_unstable_by_key(|&(row_id, _)| row_id);
        let rb = self.disk_bytes as u64;
        let max_span_rows = (COALESCE_BYTES / rb).max(1);
        let mut total_bytes = 0usize;
        let mut i = 0;
        let mut shard_idx = 0usize;
        while i < self.misses.len() {
            let r0 = self.misses[i].0;
            if r0 >= self.shards[shard_idx].row_end {
                shard_idx = self.shard_for(r0);
            }
            let shard = &self.shards[shard_idx];
            let mut j = i + 1;
            while j < self.misses.len()
                && self.misses[j].0 < shard.row_end
                && self.misses[j].0 - r0 < max_span_rows
            {
                j += 1;
            }
            let r_last = self.misses[j - 1].0;
            let bytes = ((r_last - r0 + 1) * rb) as usize;
            self.spans.push(ShardSpan {
                file_idx: shard.file_idx,
                shard_idx,
                span: Span {
                    at: shard.data_offset + (r0 - shard.row_start) * rb,
                    bytes,
                    buf_off: total_bytes,
                    start: i,
                    end: j,
                },
            });
            total_bytes += bytes;
            i = j;
        }
        if self.read_buf.len() < total_bytes {
            self.read_buf.resize(total_bytes, 0);
        }
    }

    fn finish_fetch(&mut self, out: &mut [f32]) {
        if self.spans.is_empty() {
            return;
        }
        let dim = self.row_dim;
        let rb = self.disk_bytes as u64;
        for s in &self.spans {
            let sp = &s.span;
            let r0 = self.misses[sp.start].0;
            let scale = self.shards[s.shard_idx].fp8_scale;
            let mut prev_cached = u64::MAX;
            for k in sp.start..sp.end {
                let (row_id, dst_off) = self.misses[k];
                let rel = sp.buf_off + ((row_id - r0) * rb) as usize;
                let src = &self.read_buf[rel..rel + self.cache_bytes];
                self.decode(src, scale, &mut out[dst_off..dst_off + dim]);
                if row_id != prev_cached {
                    let idx = self.slot_index(row_id);
                    let at = idx * self.cache_bytes;
                    self.data[at..at + self.cache_bytes].copy_from_slice(src);
                    self.tags[idx] = row_id;
                    prev_cached = row_id;
                }
            }
        }
    }

    fn prewarm_direct(&mut self) -> io::Result<()> {
        if !self.cfg.multipliers.is_empty() || self.cfg.heads() != 1 {
            return Ok(());
        }
        let rows = (self.cfg.vocab_sizes[0] as usize).min(self.mask + 1);
        if rows == 0 {
            return Ok(());
        }
        let rb = self.disk_bytes;
        let chunk = (4 * 1024 * 1024 / rb).max(1).min(rows);
        let mut buf = vec![0u8; chunk * rb];
        let start_row = self.cfg.offsets[0] as u64;
        let end_row = start_row + rows as u64;
        let mut row = start_row;
        let mut shard_idx = self.shard_for(row);
        while row < end_row {
            let shard = &self.shards[shard_idx];
            let avail = (shard.row_end - row).min(end_row - row) as usize;
            let take = avail.min(chunk);
            let bytes = take * rb;
            let at = shard.data_offset + (row - shard.row_start) * rb as u64;
            self.files[shard.file_idx].read_exact_at(&mut buf[..bytes], at)?;
            for i in 0..take {
                let row_id = row + i as u64;
                let idx = self.slot_index(row_id);
                let dst = idx * self.cache_bytes;
                let src = i * rb;
                self.data[dst..dst + self.cache_bytes]
                    .copy_from_slice(&buf[src..src + self.cache_bytes]);
                self.tags[idx] = row_id;
            }
            row += take as u64;
            if row == shard.row_end {
                shard_idx += 1;
            }
        }
        Ok(())
    }
}

struct PleInner {
    tables: Vec<TableReader>,
    pool: Option<ReadPool>,
    pad_token: i32,
    stop_at_eos: bool,
    row_dim: usize,
    embed_dim: usize,
    tokens: Vec<Vec<i32>>,
    prev_pos: Vec<u32>,
    jobs: Vec<Vec<(u64, usize)>>,
    multi: Vec<MultiSpan>,
}

impl PleInner {
    fn fetch_all(&mut self, out: &mut [f32]) -> io::Result<()> {
        self.multi.clear();
        for (table, jobs) in self.tables.iter_mut().zip(&self.jobs) {
            table.prepare_fetch(jobs, out);
            for s in &table.spans {
                self.multi.push(MultiSpan {
                    file: &*table.files[s.file_idx],
                    at: s.span.at,
                    bytes: s.span.bytes,
                    // SAFETY: Each span covers a disjoint slice of `table.read_buf`.
                    dst: unsafe { table.read_buf.as_mut_ptr().add(s.span.buf_off) },
                });
            }
        }
        if !self.multi.is_empty() {
            read_multi(&mut self.pool, &self.multi)?;
            for table in &mut self.tables {
                table.finish_fetch(out);
            }
        }
        Ok(())
    }
}

struct PrefetchDone {
    inner: PleInner,
    rows: Vec<Row>,
    filled: usize,
    saved_lens: Vec<usize>,
    result: io::Result<Vec<f32>>,
}

struct PleHasher {
    tables: Vec<Arc<PleTable>>,
    pad_token: i32,
    stop_at_eos: bool,
}

impl PleHasher {
    fn hash_token(&self, history: &[i32], ids: &mut [u64]) {
        let mut off = 0;
        for table in &self.tables {
            let h = table.heads();
            hash_table_token(
                table,
                history,
                self.pad_token,
                self.stop_at_eos,
                &mut ids[off..off + h],
            );
            off += h;
        }
    }
}

/// Direct-mapped host cache and reader for PLE tables.
pub struct PleStore {
    hasher: PleHasher,
    inner: Option<PleInner>,
    prefetch: Option<std::thread::JoinHandle<PrefetchDone>>,
    hint: Option<Vec<Row>>,
}

impl Drop for PleStore {
    fn drop(&mut self) {
        if let Some(h) = self.prefetch.take() {
            let _ = h.join();
        }
    }
}

fn rows_match(a: &[Row], b: &[Row]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.slot == y.slot && x.position == y.position && x.token == y.token)
}

impl PleInner {
    fn prewarm_direct(&mut self) -> io::Result<()> {
        for table in &mut self.tables {
            table.prewarm_direct()?;
        }
        Ok(())
    }

    fn ensure_slot(&mut self, slot: usize) {
        if slot < self.tokens.len() {
            return;
        }
        let n = slot + 1;
        self.tokens.resize_with(n, Vec::new);
        self.prev_pos.resize(n, u32::MAX);
    }

    fn seed(&mut self, slot: u32, prefix: &[u32]) {
        let s = slot as usize;
        self.ensure_slot(s);
        self.tokens[s].clear();
        self.tokens[s].extend(prefix.iter().map(|&t| t as i32));
        self.prev_pos[s] = u32::MAX;
    }

    fn fill_vec(&mut self, rows: &[Row], filled: usize) -> io::Result<Vec<f32>> {
        let width = self.embed_dim;
        let dim = self.row_dim;
        let mut out = vec![0.0f32; filled * width];
        let mut ids = vec![0u64; self.tables.iter().map(|t| t.cfg.heads()).sum()];
        for q in &mut self.jobs {
            q.clear();
        }
        // Repeats count only within one launch.
        self.prev_pos.fill(u32::MAX);
        let mut repeat_of: Vec<Option<usize>> = vec![None; rows.len()];
        let mut last_idx_for_slot: Vec<Option<usize>> = vec![None; self.tokens.len()];

        for (r, row) in rows.iter().enumerate() {
            let s = row.slot as usize;
            self.ensure_slot(s);
            if last_idx_for_slot.len() <= s {
                last_idx_for_slot.resize(s + 1, None);
            }
            let pos = row.position as usize;
            let tok = row.token as i32;
            if row.position == self.prev_pos[s] && self.tokens[s].get(pos).copied() == Some(tok) {
                repeat_of[r] = last_idx_for_slot[s];
                continue;
            }
            if pos == 0 {
                self.tokens[s].clear();
            }
            if self.tokens[s].len() <= pos {
                self.tokens[s].resize(pos + 1, self.pad_token);
            }
            self.tokens[s][pos] = tok;
            let mut h_off = 0;
            for (ti, table) in self.tables.iter().enumerate() {
                let heads = table.cfg.heads();
                table.hash_token(
                    &self.tokens[s][..=pos],
                    self.pad_token,
                    self.stop_at_eos,
                    &mut ids[h_off..h_off + heads],
                );
                let base = r * width + h_off * dim;
                for (h, &id) in ids[h_off..h_off + heads].iter().enumerate() {
                    self.jobs[ti].push((id, base + h * dim));
                }
                h_off += heads;
            }
            self.prev_pos[s] = row.position;
            last_idx_for_slot[s] = Some(r);
        }

        self.fetch_all(&mut out)?;

        for (r, src_r) in repeat_of.iter().enumerate() {
            if let Some(src_r) = *src_r {
                let src_off = src_r * width;
                out.copy_within(src_off..src_off + width, r * width);
            }
        }

        if let Some(last) = rows.len().checked_sub(1) {
            let last_off = last * width;
            for r in rows.len()..filled {
                out.copy_within(last_off..last_off + width, r * width);
            }
        }
        Ok(out)
    }

    fn fill(&mut self, rows: &[Row], filled: usize) -> io::Result<Tensor> {
        let width = self.embed_dim;
        self.fill_vec(rows, filled)
            .map(|out| Tensor::f32(vec![filled, width], out))
    }

    fn fill_tokens(&mut self, tokens: &[u32], filled: usize) -> io::Result<Tensor> {
        let width = self.embed_dim;
        let dim = self.row_dim;
        let mut out = vec![0.0f32; filled * width];
        for q in &mut self.jobs {
            q.clear();
        }
        for (r, &tok) in tokens.iter().enumerate() {
            let mut h_off = 0;
            for (ti, table) in self.tables.iter().enumerate() {
                let heads = table.cfg.heads();
                let mut ids = vec![0u64; heads];
                table.hash_token(&[tok as i32], self.pad_token, self.stop_at_eos, &mut ids);
                let base = r * width + h_off * dim;
                for (h, &id) in ids.iter().enumerate() {
                    self.jobs[ti].push((id, base + h * dim));
                }
                h_off += heads;
            }
        }
        self.fetch_all(&mut out)?;
        if let Some(last) = tokens.len().checked_sub(1) {
            let last_off = last * width;
            for r in tokens.len()..filled {
                out.copy_within(last_off..last_off + width, r * width);
            }
        }
        Ok(Tensor::f32(vec![filled, width], out))
    }
}

impl PleStore {
    pub fn open(cfg: PleConfig) -> io::Result<Self> {
        if let Some(why) = cfg.misfit() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, why));
        }
        let embed_dim = cfg.embed_dim();
        let n_tables = cfg.tables.len();
        let mut tables = Vec::with_capacity(n_tables);
        let mut hash_tables = Vec::with_capacity(n_tables);
        let mut open_files = HashMap::new();
        for table in cfg.tables {
            let shared = Arc::new(table);
            hash_tables.push(Arc::clone(&shared));
            let reader = TableReader::open(shared, cfg.row_dim, cfg.cache_rows, &mut open_files)?;
            tables.push(reader);
        }
        Ok(Self {
            hasher: PleHasher {
                tables: hash_tables,
                pad_token: cfg.pad_token,
                stop_at_eos: cfg.stop_at_eos,
            },
            inner: Some(PleInner {
                tables,
                pool: None,
                pad_token: cfg.pad_token,
                stop_at_eos: cfg.stop_at_eos,
                row_dim: cfg.row_dim,
                embed_dim,
                tokens: Vec::new(),
                prev_pos: Vec::new(),
                jobs: vec![Vec::new(); n_tables],
                multi: Vec::new(),
            }),
            prefetch: None,
            hint: None,
        })
    }

    fn reclaim(&mut self) -> &mut PleInner {
        if let Some(h) = self.prefetch.take() {
            let mut done = h.join().expect("ple prefetch");
            done.inner.tokens.truncate(done.saved_lens.len());
            for (toks, len) in done.inner.tokens.iter_mut().zip(done.saved_lens) {
                toks.truncate(len);
            }
            done.inner.prev_pos.fill(u32::MAX);
            self.inner = Some(done.inner);
        }
        self.inner.as_mut().expect("ple inner present")
    }

    /// Queues the next prefill chunk for background prefetch.
    pub fn set_hint(&mut self, rows: Vec<Row>) {
        self.hint = Some(rows);
    }

    /// Launches background prefetch for any queued prefill chunk.
    pub fn start_hint(&mut self, bucket: impl FnOnce(usize) -> usize) {
        if let Some(rows) = self.hint.take() {
            let filled = bucket(rows.len());
            self.prefetch_next(rows, filled);
        }
    }

    /// Prefetches the next prefill chunk on a background thread.
    pub fn prefetch_next(&mut self, rows: Vec<Row>, filled: usize) {
        if rows.is_empty() {
            return;
        }
        let inner_ref = self.reclaim();
        // Only prefetch append-only continuations so rollback via truncate is lossless.
        if rows.iter().any(|r| {
            r.position == 0
                || (r.position as usize) < inner_ref.tokens.get(r.slot as usize).map_or(0, Vec::len)
        }) {
            return;
        }
        let mut inner = self.inner.take().expect("ple inner present");
        let saved_lens: Vec<usize> = inner.tokens.iter().map(Vec::len).collect();
        self.prefetch = Some(std::thread::spawn(move || {
            let result = inner.fill_vec(&rows, filled);
            PrefetchDone {
                inner,
                rows,
                filled,
                saved_lens,
                result,
            }
        }));
    }

    /// Whether any table depends on prior token history (n-gram multipliers).
    pub fn is_stateful(&self) -> bool {
        self.hasher.tables.iter().any(|t| !t.multipliers.is_empty())
    }

    /// Sequentially fills the direct cache prefix from disk.
    pub fn prewarm_direct(&mut self) -> io::Result<()> {
        self.reclaim().prewarm_direct()
    }

    /// Each head's row id for the last token of `history`.
    pub fn hash_token(&self, history: &[i32], ids: &mut [u64]) {
        self.hasher.hash_token(history, ids);
    }

    /// Seeds `slot`'s token history with an adopted cached `prefix`.
    pub fn seed(&mut self, slot: u32, prefix: &[u32]) {
        self.reclaim().seed(slot, prefix);
    }

    /// Fills `[filled, embed_dim]` embeddings for `rows`, padding tail.
    pub fn fill(&mut self, rows: &[Row], filled: usize) -> io::Result<Tensor> {
        if let Some(h) = self.prefetch.take() {
            let mut done = h.join().expect("ple prefetch");
            if done.filled == filled && rows_match(&done.rows, rows) {
                let width = done.inner.embed_dim;
                self.inner = Some(done.inner);
                return done.result.map(|out| Tensor::f32(vec![filled, width], out));
            }
            done.inner.tokens.truncate(done.saved_lens.len());
            for (toks, len) in done.inner.tokens.iter_mut().zip(done.saved_lens) {
                toks.truncate(len);
            }
            done.inner.prev_pos.fill(u32::MAX);
            self.inner = Some(done.inner);
        }
        self.inner
            .as_mut()
            .expect("ple inner present")
            .fill(rows, filled)
    }

    /// Fills `[filled, embed_dim]` direct embeddings for `tokens`.
    pub fn fill_tokens(&mut self, tokens: &[u32], filled: usize) -> io::Result<Tensor> {
        self.reclaim().fill_tokens(tokens, filled)
    }

    #[cfg(test)]
    pub(crate) fn table_stats(&mut self, table: usize) -> (usize, usize) {
        let t = &self.reclaim().tables[table];
        (t.files.len(), t.spans.len())
    }
}

impl crate::Engine {
    /// Attaches a host PLE store for `Role::Ple` graphs.
    pub fn set_ple(&mut self, store: PleStore) {
        self.stateful |= store.is_stateful();
        self.ple = Some(store);
    }

    /// Whether a host PLE store is attached.
    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }

    /// Hints the next prefill chunk for background PLE prefetch.
    pub fn hint_next_ple(&mut self, rows: Vec<Row>) {
        if let Some(ple) = &mut self.ple {
            ple.set_hint(rows);
        }
    }
}
