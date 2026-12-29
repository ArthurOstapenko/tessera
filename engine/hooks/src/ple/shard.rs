//! Row-owned, packed, and head-sharded PLE feeds across ranks.

use super::format::{pad_tail, table_cache_bytes};
use super::pool::read_multi;
use std::io;
use tessera_graph::{Graph, NodeId, Op, Stage};
use tessera_mem::Tensor;
use tessera_mem::ple::{PleRowFormat, fp8_row_form};

/// Background prefetch output payload (decoded F32 or packed bytes).
pub(super) enum PrefetchOut {
    F32(Vec<f32>),
    Packed(Vec<u8>),
}

impl PrefetchOut {
    pub(super) fn into_f32(self) -> Vec<f32> {
        match self {
            Self::F32(v) => v,
            Self::Packed(_) => unreachable!("expected F32 prefetch"),
        }
    }
    pub(super) fn into_packed(self) -> Vec<u8> {
        match self {
            Self::Packed(v) => v,
            Self::F32(_) => unreachable!("expected packed prefetch"),
        }
    }
}

fn scatter_shards<T: Copy + Default>(
    tables: &[(usize, usize)],
    parts: &[Vec<u8>],
    (used, filled): (usize, usize),
    (row_len, elem_bytes, world): (usize, usize, usize),
    mut copy_head: impl FnMut(&mut [T], &[u8]),
) -> io::Result<Vec<T>> {
    if world == 0 || !row_len.is_multiple_of(world) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid PLE shard layout",
        ));
    }
    let my_len = row_len / world;
    let expect = used * my_len * elem_bytes;
    if used > filled || parts.len() != world || parts.iter().any(|p| p.len() != expect) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "PLE head-shard exchange size mismatch",
        ));
    }
    let mut out = vec![T::default(); filled * row_len];
    for (rk, bytes) in parts.iter().enumerate() {
        for r in 0..used {
            let (mut src, mut col_off) = (r * my_len, 0usize);
            for &(heads, span) in tables {
                for h in (rk..heads).step_by(world) {
                    let dst = &mut out[r * row_len + col_off + h * span..][..span];
                    copy_head(dst, &bytes[src * elem_bytes..(src + span) * elem_bytes]);
                    src += span;
                }
                col_off += heads * span;
            }
        }
    }
    Ok(out)
}

/// Reassembles packed head-shard rows and pads tail to `filled`.
pub fn scatter_packed_shards(
    tables: &[(usize, usize)],
    parts: &[Vec<u8>],
    rows: (usize, usize),
    row_bytes: usize,
    world: usize,
) -> io::Result<Vec<u8>> {
    let mut out = scatter_shards(tables, parts, rows, (row_bytes, 1, world), |d, s| {
        d.copy_from_slice(s);
    })?;
    pad_tail(&mut out, rows.0, rows.1, row_bytes, None);
    Ok(out)
}

fn table_rows_cap(t: &super::PleTable) -> (u64, usize) {
    let rows = t.shards.iter().map(|s| s.rows).fold(0, u64::saturating_add);
    let cap = (rows.min(usize::MAX as u64) as usize).max(1);
    (
        rows,
        cap.checked_next_power_of_two()
            .unwrap_or(1usize << (usize::BITS - 1)),
    )
}

impl super::PleConfig {
    /// Registered packed form when every table uses uniform `Fp8RowScale`.
    pub fn packed_form(&self) -> Option<&'static str> {
        let first = self.tables.first()?;
        let dim = first.row_dim.unwrap_or(self.row_dim);
        let ok = self.tables.iter().all(|t| {
            matches!(t.format, PleRowFormat::Fp8RowScale { .. })
                && t.row_dim.unwrap_or(self.row_dim) == dim
        });
        ok.then(|| fp8_row_form(dim)).flatten()
    }

    /// Sets per-table cache rows, capped at table rows.
    pub fn set_cache_rows(&mut self, rows: usize) {
        if rows == 0 || self.tables.is_empty() {
            return;
        }
        let target = rows.next_power_of_two();
        for t in &mut self.tables {
            t.cache_rows = Some(target.min(table_rows_cap(t).1));
        }
        self.cache_rows = target;
    }

    /// Sizes per-table cache rows within `mib` MiB total.
    pub fn set_cache_mib(&mut self, mib: usize) {
        if mib == 0 || self.tables.is_empty() {
            return;
        }
        let budget = (mib as u64).saturating_mul(1 << 20);
        let mut total_disk = 0u64;
        let meta: Vec<_> = self
            .tables
            .iter()
            .map(|t| {
                let cb = t.format.cache_bytes(t.row_dim.unwrap_or(self.row_dim));
                let (rows, max_cap) = table_rows_cap(t);
                let disk = rows.max(1).saturating_mul(cb as u64);
                total_disk = total_disk.saturating_add(disk);
                (max_cap, cb, disk)
            })
            .collect();
        if total_disk == 0 {
            return;
        }
        let mut caps = Vec::with_capacity(meta.len());
        for (t, &(max_cap, cb, disk)) in self.tables.iter_mut().zip(&meta) {
            let share = ((budget as u128 * disk as u128) / total_disk as u128) as u64;
            let mut cap = 1usize;
            while let Some(next) = cap.checked_mul(2)
                && next <= max_cap
                && table_cache_bytes(next, cb) <= share
            {
                cap = next;
            }
            t.cache_rows = Some(cap);
            caps.push(cap);
        }
        if caps.windows(2).all(|w| w[0] == w[1]) {
            self.cache_rows = caps[0];
        }
    }
}

/// Native-endian byte view of `vals` without allocation.
pub fn f32_ne_bytes(vals: &[f32]) -> &[u8] {
    // SAFETY: Every `f32` bit pattern is valid initialized bytes.
    unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), std::mem::size_of_val(vals)) }
}

/// Reassembles active head-shard rows and pads tail to `filled`.
pub fn scatter_head_shards(
    tables: &[(usize, usize)],
    parts: &[Vec<u8>],
    rows: (usize, usize),
    embed_dim: usize,
    world: usize,
) -> io::Result<Tensor> {
    let mut out = scatter_shards(tables, parts, rows, (embed_dim, 4, world), |d, s| {
        for (o, b) in d.iter_mut().zip(s.as_chunks::<4>().0) {
            *o = f32::from_ne_bytes(*b);
        }
    })?;
    tessera_kv::ple_io::pad_tail(&mut out, rows.0, rows.1, embed_dim, None);
    Ok(Tensor::f32(vec![rows.1, embed_dim], out))
}

/// Whether every consumer of `entry`'s `port` slices it with `Stage::OwnRows`.
pub fn ple_is_owned(graph: &Graph, entry: usize, port: usize) -> bool {
    let want = Op::Input {
        entry: entry as u32,
        port: port as u32,
    };
    let Some(pos) = graph.nodes.iter().position(|n| n.op == want) else {
        return false;
    };
    let id = NodeId(pos as u32);
    let mut seen = false;
    for n in &graph.nodes[pos + 1..] {
        if !n.args.contains(&id) {
            continue;
        }
        seen = true;
        if !matches!(&n.op, Op::Row(r) if r.0.as_slice() == [Stage::OwnRows]) {
            return false;
        }
    }
    seen
}

/// Returns this rank's row range when `ple_feeds` are all owned.
pub fn owned_slice(
    dev: &tessera_lower::Device,
    graph: &Graph,
    entry: usize,
    ple_feeds: &[usize],
    filled: usize,
) -> Option<(usize, usize)> {
    (dev.ranks() > 1
        && !ple_feeds.is_empty()
        && ple_feeds.iter().all(|&p| ple_is_owned(graph, entry, p)))
    .then(|| {
        let (first, count) = dev.division().rows(filled, dev.rank as usize);
        (first, first + count)
    })
    .filter(|&(lo, hi)| lo > 0 || hi < filled)
}

/// Frame target below 1 MiB RDMA inline cap.
const SCALE_FRAME_TARGET: usize = 768 * 1024;
const SCALE_REQ_ITEM_BYTES: usize = 10;
const SCALE_PAR_MIN_ITEMS: usize = 4096;

struct ScaleReqItem {
    ti: u16,
    si: u32,
    off: usize,
    row_id: u64,
}

struct RemoteScalePlan {
    per_owner: Vec<Vec<ScaleReqItem>>,
    pending: Vec<Vec<u32>>,
    fallback: Vec<Vec<bool>>,
}

impl RemoteScalePlan {
    fn empty(world: usize) -> Self {
        Self {
            per_owner: (0..world).map(|_| Vec::new()).collect(),
            pending: Vec::new(),
            fallback: Vec::new(),
        }
    }

    fn has_items(&self) -> bool {
        self.per_owner.iter().any(|v| !v.is_empty())
    }
}

fn head_owner(cfg: &super::PleTable, row_id: u64, world: usize, hint: &mut usize) -> Option<usize> {
    let n = cfg.offsets.len();
    if n == 0 || world == 0 {
        return None;
    }
    let mut h = (*hint).min(n - 1);
    while h + 1 < n && (cfg.offsets[h] + cfg.vocab_sizes[h]) as u64 <= row_id {
        h += 1;
    }
    let (lo, hi) = (
        cfg.offsets[h] as u64,
        (cfg.offsets[h] + cfg.vocab_sizes[h]) as u64,
    );
    if row_id >= lo && row_id < hi {
        *hint = h;
        return Some(h % world);
    }
    for (idx, (&o, &v)) in cfg.offsets.iter().zip(&cfg.vocab_sizes).enumerate() {
        let (s, e) = (o as u64, (o + v) as u64);
        if row_id >= s && row_id < e {
            *hint = idx;
            return Some(idx % world);
        }
    }
    None
}

fn collect_remote_scales(
    inner: &mut super::PleInner,
    rank: usize,
    world: usize,
) -> RemoteScalePlan {
    let mut per_owner: Vec<Vec<ScaleReqItem>> = (0..world).map(|_| Vec::new()).collect();
    let mut pending = Vec::with_capacity(inner.tables.len());
    let mut fallback = Vec::with_capacity(inner.tables.len());
    for (ti, table) in inner.tables.iter_mut().enumerate() {
        let n_sp = table.spans.len();
        pending.push(vec![0u32; n_sp]);
        fallback.push(vec![false; n_sp]);
        let sb = table.scale_bytes;
        if sb == 0 {
            continue;
        }
        let mut h_hint = 0usize;
        for (si, span) in table.spans.iter_mut().enumerate() {
            if span.scale_bytes == 0 {
                continue;
            }
            let r0 = table.misses[span.span.start].0;
            let span_rows = span.scale_bytes / sb;
            let mut need = 0u32;
            let mut miss_local = false;
            for d in 0..span_rows {
                let row_id = r0 + d as u64;
                let off = span.scale_buf_off + d * sb;
                if let Some(sc) = table.scale_cache.as_ref().and_then(|c| c.get(row_id, sb)) {
                    table.scale_buf[off..off + sb].copy_from_slice(sc);
                } else if let Some(owner) = head_owner(&table.cfg, row_id, world, &mut h_hint)
                    && owner != rank
                {
                    per_owner[owner].push(ScaleReqItem {
                        ti: ti as u16,
                        si: si as u32,
                        off,
                        row_id,
                    });
                    need += 1;
                } else {
                    miss_local = true;
                }
            }
            if need == 0 && !miss_local {
                span.scale_remote = true;
            } else {
                pending[ti][si] = need;
                fallback[ti][si] = miss_local;
            }
        }
    }
    RemoteScalePlan {
        per_owner,
        pending,
        fallback,
    }
}

fn read_u32_le(buf: &[u8], off: &mut usize) -> Option<usize> {
    let bytes: [u8; 4] = buf.get(*off..*off + 4)?.try_into().ok()?;
    *off += 4;
    Some(u32::from_le_bytes(bytes) as usize)
}

fn extract_req_slice(frame: &[u8], owner: usize, world: usize) -> Option<&[u8]> {
    let mut off = 1usize;
    if frame.len() < off {
        return None;
    }
    for o in 0..world {
        let count = read_u32_le(frame, &mut off)?;
        let bytes = count.checked_mul(SCALE_REQ_ITEM_BYTES)?;
        let end = off.checked_add(bytes)?;
        let slice = frame.get(off..end)?;
        if o == owner {
            return Some(slice);
        }
        off = end;
    }
    None
}

fn extract_rep_block(frame: &[u8], target: usize, world: usize) -> Option<&[u8]> {
    let mut off = 0usize;
    for r in 0..world {
        let len = read_u32_le(frame, &mut off)?;
        let end = off.checked_add(len)?;
        let slice = frame.get(off..end)?;
        if r == target {
            return Some(slice);
        }
        off = end;
    }
    None
}

fn fill_req_block(tables: &[super::TableReader], req_slice: &[u8]) -> Vec<u8> {
    if req_slice.is_empty() || !req_slice.len().is_multiple_of(SCALE_REQ_ITEM_BYTES) {
        return Vec::new();
    }
    let count = req_slice.len() / SCALE_REQ_ITEM_BYTES;
    let max_sb = tables.iter().map(|t| t.scale_bytes).max().unwrap_or(0);
    let mut out = Vec::with_capacity(count.saturating_mul(max_sb));
    for chunk in req_slice.as_chunks::<SCALE_REQ_ITEM_BYTES>().0 {
        let ti = u16::from_le_bytes([chunk[0], chunk[1]]) as usize;
        let row_id = u64::from_le_bytes([
            chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7], chunk[8], chunk[9],
        ]);
        let Some(table) = tables.get(ti) else {
            out.clear();
            return out;
        };
        let Some(sc) = table
            .scale_cache
            .as_ref()
            .and_then(|c| c.get(row_id, table.scale_bytes))
        else {
            out.clear();
            return out;
        };
        out.extend_from_slice(sc);
    }
    out
}

fn build_scale_reply(
    tables: &[super::TableReader],
    reqs: &[Vec<u8>],
    rank: usize,
    world: usize,
) -> Vec<u8> {
    let slices: Vec<&[u8]> = (0..world)
        .map(|q| {
            reqs.get(q)
                .and_then(|f| extract_req_slice(f, rank, world))
                .unwrap_or(&[])
        })
        .collect();
    let total_items: usize = slices.iter().map(|s| s.len() / SCALE_REQ_ITEM_BYTES).sum();
    let blocks: Vec<Vec<u8>> = if total_items >= SCALE_PAR_MIN_ITEMS && world > 1 {
        let mut out: Vec<Vec<u8>> = (0..world).map(|_| Vec::new()).collect();
        std::thread::scope(|s| {
            for (slot, &sl) in out.iter_mut().zip(&slices) {
                if !sl.is_empty() {
                    s.spawn(move || *slot = fill_req_block(tables, sl));
                }
            }
        });
        out
    } else {
        slices
            .iter()
            .map(|&sl| fill_req_block(tables, sl))
            .collect()
    };
    let total_bytes: usize = world * 4 + blocks.iter().map(Vec::len).sum::<usize>();
    let mut rep = Vec::with_capacity(total_bytes);
    for b in blocks {
        rep.extend_from_slice(&(b.len() as u32).to_le_bytes());
        rep.extend_from_slice(&b);
    }
    rep
}

fn exchange_peer_scales<E>(
    inner: &mut super::PleInner,
    plan: &mut RemoteScalePlan,
    (rank, world): (usize, usize),
    exchange: &mut impl FnMut(&[u8]) -> Result<Vec<Vec<u8>>, E>,
) -> Result<(), E> {
    let max_sb = inner
        .tables
        .iter()
        .map(|t| t.scale_bytes)
        .max()
        .unwrap_or(8)
        .max(8);
    let peers = world.saturating_sub(1).max(1);
    let header = 1 + world * 4;
    let per_owner_cap = ((SCALE_FRAME_TARGET.saturating_sub(header))
        / (peers * max_sb.max(SCALE_REQ_ITEM_BYTES)))
    .max(1);
    let mut cursors = vec![0usize; world];
    let mut sent = vec![(0usize, 0usize); world];
    let mut req_buf = Vec::new();
    loop {
        req_buf.clear();
        let mut more = false;
        for o in 0..world {
            let start = cursors[o];
            let end = (start + per_owner_cap).min(plan.per_owner[o].len());
            sent[o] = (start, end);
            cursors[o] = end;
            more |= end < plan.per_owner[o].len();
        }
        req_buf.push(u8::from(more));
        for (o, &(st, en)) in sent.iter().enumerate() {
            req_buf.extend_from_slice(&((en - st) as u32).to_le_bytes());
            for item in &plan.per_owner[o][st..en] {
                req_buf.extend_from_slice(&item.ti.to_le_bytes());
                req_buf.extend_from_slice(&item.row_id.to_le_bytes());
            }
        }
        let reqs = exchange(&req_buf)?;
        let rep_buf = build_scale_reply(&inner.tables, &reqs, rank, world);
        let reps = exchange(&rep_buf)?;
        if reps.len() == world {
            for (o, &(st, en)) in sent.iter().enumerate() {
                if st == en {
                    continue;
                }
                let items = &plan.per_owner[o][st..en];
                let expect: usize = items
                    .iter()
                    .map(|it| inner.tables[it.ti as usize].scale_bytes)
                    .sum();
                let block = extract_rep_block(&reps[o], rank, world);
                if let Some(mut bytes) = block.filter(|b| b.len() == expect) {
                    for it in items {
                        let (ti, si) = (it.ti as usize, it.si as usize);
                        let sb = inner.tables[ti].scale_bytes;
                        inner.tables[ti].scale_buf[it.off..it.off + sb]
                            .copy_from_slice(&bytes[..sb]);
                        bytes = &bytes[sb..];
                        plan.pending[ti][si] = plan.pending[ti][si].saturating_sub(1);
                        if plan.pending[ti][si] == 0 && !plan.fallback[ti][si] {
                            inner.tables[ti].spans[si].scale_remote = true;
                        }
                    }
                } else {
                    for it in items {
                        plan.fallback[it.ti as usize][it.si as usize] = true;
                    }
                }
            }
        }
        let any_more = reqs.iter().any(|b| b.first().copied().unwrap_or(0) != 0);
        if !any_more {
            break;
        }
    }
    Ok(())
}

impl super::PleInner {
    pub(super) fn queue_rows(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        shard: Option<(usize, usize)>,
        (width, packed): (usize, bool),
    ) -> io::Result<usize> {
        if !super::valid_inv(rows.len(), Some(filled), inv) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid PLE inverse permutation",
            ));
        }
        let (base, out_rows) = own.map_or((0, filled), |(lo, hi)| (lo, hi - lo));
        self.prep_jobs();
        self.prev_pos.fill(u32::MAX);
        self.repeat_buf.clear();
        self.repeat_buf.resize(rows.len(), None);
        self.last_slot_buf.clear();
        self.last_slot_buf.resize(self.tokens.len(), None);
        let last_r = rows.len().saturating_sub(1);
        let need_last =
            inv.is_none() && own.is_some_and(|(_, hi)| hi > rows.len()) && !rows.is_empty();
        for (r, row) in rows.iter().enumerate() {
            let (s, pos, tok) = (row.slot as usize, row.position as usize, row.token as i32);
            self.ensure_slot(s);
            if self.last_slot_buf.len() <= s {
                self.last_slot_buf.resize(s + 1, None);
            }
            let dst = inv.map_or(r, |v| v[r] as usize);
            let in_slice = own.is_none_or(|(lo, hi)| (lo..hi).contains(&dst));
            let mine = in_slice || (need_last && r == last_r && out_rows > 0);
            let dst_r = if in_slice { dst - base } else { 0 };
            if row.position == self.prev_pos[s] && self.tokens[s].get(pos).copied() == Some(tok) {
                if !mine {
                    continue;
                }
                if let Some(src_d) = self.last_slot_buf[s] {
                    self.repeat_buf[r] = Some(src_d);
                    continue;
                }
            }
            if pos == 0 {
                self.tokens[s].clear();
            }
            if self.tokens[s].len() <= pos {
                self.tokens[s].resize(pos + 1, self.pad_token);
            }
            self.tokens[s][pos] = tok;
            if mine {
                super::hash_all_tables(
                    self.tables.iter().map(|t| &t.cfg),
                    &self.tokens[s][..=pos],
                    self.pad_token,
                    self.stop_at_eos,
                    &mut self.ids_buf,
                );
                self.queue_ids(Some(dst_r * width), shard, packed);
                (self.prev_pos[s], self.last_slot_buf[s]) = (row.position, Some(dst_r));
            } else {
                (self.prev_pos[s], self.last_slot_buf[s]) = (u32::MAX, None);
            }
        }
        Ok(out_rows)
    }

    pub(super) fn apply_repeats<T: Copy>(
        &self,
        out: &mut [T],
        width: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
    ) {
        let base = own.map_or(0, |(lo, _)| lo);
        for (r, &src_d) in self.repeat_buf.iter().enumerate() {
            if let Some(src_d) = src_d {
                let dst = inv.map_or(r, |v| v[r] as usize);
                let dst_d = if own.is_none_or(|(lo, hi)| (lo..hi).contains(&dst)) {
                    dst - base
                } else {
                    0
                };
                out.copy_within(src_d * width..(src_d + 1) * width, dst_d * width);
            }
        }
    }

    pub(super) fn begin_fill_vec_impl(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        shard: Option<(usize, usize)>,
    ) -> io::Result<Vec<f32>> {
        let width = shard.map_or(self.embed_dim, |(_, w)| self.embed_dim / w);
        let out_rows = self.queue_rows(rows, filled, own, inv, shard, (width, false))?;
        let mut out = vec![0.0f32; out_rows * width];
        for (table, jobs) in self.tables.iter_mut().zip(&self.jobs) {
            table.prepare(jobs, Some(&mut out));
        }
        Ok(out)
    }

    pub(super) fn finish_fill_vec_impl(
        &mut self,
        mut out: Vec<f32>,
        (used, filled): (usize, usize),
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        shard: Option<(usize, usize)>,
    ) -> io::Result<Vec<f32>> {
        let width = shard.map_or(self.embed_dim, |(_, w)| self.embed_dim / w);
        self.run_spans(Some(&mut out))?;
        self.apply_repeats(&mut out, width, own, inv);
        if inv.is_none() {
            pad_tail(&mut out, used, filled, width, own);
        }
        Ok(out)
    }

    pub(super) fn fill_packed_vec(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        shard: Option<(usize, usize)>,
    ) -> io::Result<Vec<u8>> {
        let step = shard.map_or(1, |(_, w)| w);
        let row_bytes: usize = self
            .tables
            .iter()
            .map(|t| (t.cfg.heads() / step) * t.cache_bytes)
            .sum();
        let out_rows = self.queue_rows(rows, filled, own, inv, shard, (row_bytes, true))?;
        let mut out = vec![0u8; out_rows * row_bytes];
        for (table, jobs) in self.tables.iter_mut().zip(&self.jobs) {
            let cb = table.cache_bytes;
            table.hits.clear();
            table.misses.clear();
            table.spans.clear();
            for &(id, dst_off) in jobs {
                if let Some(idx) = table.lookup(id, true) {
                    let off = idx * cb;
                    out[dst_off..dst_off + cb].copy_from_slice(&table.data[off..off + cb]);
                } else {
                    table.misses.push((id, dst_off));
                }
            }
            table.build_spans();
        }
        self.collect_spans();
        if !self.multi.is_empty() {
            read_multi(&mut self.pool, &self.multi, &mut self.cold)?;
            for table in &mut self.tables {
                let cb = table.cache_bytes;
                for si in 0..table.spans.len() {
                    let s = &table.spans[si];
                    let (start, end, bo, so, sc) = (
                        s.span.start,
                        s.span.end,
                        s.span.buf_off,
                        s.scale_buf_off,
                        s.scale_bytes > 0,
                    );
                    let (r0, mut prev_cached, mut prev_at) =
                        (table.misses[start].0, u64::MAX, 0usize);
                    for k in start..end {
                        let (row_id, dst_off) = table.misses[k];
                        if row_id != prev_cached {
                            (prev_cached, prev_at) =
                                (row_id, table.cache_miss(row_id, r0, (bo, so, sc, false)));
                        }
                        out[dst_off..dst_off + cb]
                            .copy_from_slice(&table.data[prev_at..prev_at + cb]);
                    }
                }
            }
        }
        self.apply_repeats(&mut out, row_bytes, own, inv);
        if inv.is_none() {
            pad_tail(&mut out, rows.len(), filled, row_bytes, own);
        }
        Ok(out)
    }
}

impl super::PleStore {
    /// Whether tables have disk scales eligible for peer sharing.
    pub fn has_sharded_scales(&self, world: usize) -> bool {
        self.has_scales && self.can_head_shard(world)
    }

    /// Fills owned rows, sharing non-local scales from peer RAM.
    pub fn fill_owned_synced<E: From<io::Error>>(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        (rank, world): (usize, usize),
        mut exchange: impl FnMut(&[u8]) -> Result<Vec<Vec<u8>>, E>,
    ) -> Result<Tensor, E> {
        self.last_warm.clear();
        let prefetched = self
            .state
            .take_prefetch(self.bg.as_ref(), rows, filled, own, inv);
        if !self.has_sharded_scales(world) {
            return match prefetched {
                Some(res) => Ok(res?),
                None => Ok(self
                    .state
                    .reclaim(self.bg.as_ref())
                    .fill(rows, filled, own, inv)?),
            };
        }
        let inner = self.state.reclaim(self.bg.as_ref());
        let has_cache = inner
            .tables
            .iter()
            .all(|t| t.scale_bytes == 0 || t.scale_cache.is_some());
        let (mut prep_out, mut prep_err, mut plan) = (None, None, RemoteScalePlan::empty(world));
        if prefetched.is_none() {
            match inner.begin_fill_vec(rows, filled, own, inv, None) {
                Ok(out) => {
                    plan = collect_remote_scales(inner, rank, world);
                    prep_out = Some(out);
                }
                Err(e) => prep_err = Some(e),
            }
        }
        let flag = if prep_err.is_some() {
            0u8
        } else {
            (u8::from(has_cache) << 1) | u8::from(plan.has_items())
        };
        let flags = exchange(&[flag])?;
        let all_have = flags.len() == world
            && flags
                .iter()
                .all(|f| f.first().copied().unwrap_or(0) & 2 != 0);
        let any_need = flags
            .iter()
            .any(|f| f.first().copied().unwrap_or(0) & 1 != 0);
        if all_have && any_need {
            exchange_peer_scales(inner, &mut plan, (rank, world), &mut exchange)?;
        }
        if let Some(e) = prep_err {
            return Err(e.into());
        }
        if let Some(res) = prefetched {
            return Ok(res?);
        }
        let Some(prep_out) = prep_out else {
            return Err(io::Error::other("missing prepared PLE output").into());
        };
        let out = inner.finish_fill_vec(prep_out, (rows.len(), filled), own, inv, None)?;
        let (width, out_rows) = (inner.embed_dim, own.map_or(filled, |(lo, hi)| hi - lo));
        Ok(Tensor::f32(vec![out_rows, width], out))
    }

    /// Registered packed form name if tables support packed transfer.
    pub fn packed_form(&self) -> Option<&'static str> {
        self.packed_form
    }

    /// Packed byte count per token row across all tables.
    pub fn packed_row_bytes(&self) -> usize {
        self.packed_row_bytes
    }

    /// Per-table `(heads, cache_bytes)` metadata and total packed row bytes.
    pub fn packed_layout(&self) -> (&[(usize, usize)], usize) {
        (&self.packed_meta, self.packed_row_bytes)
    }

    /// Enables or disables packed background prefetch output.
    pub fn set_packed_prefetch(&mut self, on: bool) {
        if self.packed_prefetch != on {
            let _ = self.state.reclaim(self.bg.as_ref());
            self.packed_prefetch = on;
        }
    }

    /// Fills owned packed row bytes with optional zigzag `inv`.
    pub fn fill_packed(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
    ) -> io::Result<Vec<u8>> {
        self.fill_out(rows, filled, own, inv, None, true)
            .map(PrefetchOut::into_packed)
    }

    /// Fills this rank's head shard as packed bytes.
    pub fn fill_packed_shard(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        rank: usize,
        world: usize,
    ) -> io::Result<Vec<u8>> {
        self.fill_out(rows, filled, None, None, Some((rank, world)), true)
            .map(PrefetchOut::into_packed)
    }

    #[cfg(test)]
    pub(crate) fn remote_scale_counts(&mut self) -> (usize, usize) {
        let inner = self.state.reclaim(self.bg.as_ref());
        let (mut remote, mut disk) = (0usize, 0usize);
        for t in &inner.tables {
            for s in &t.spans {
                if s.scale_bytes > 0 {
                    if s.scale_remote {
                        remote += 1;
                    } else {
                        disk += 1;
                    }
                }
            }
        }
        (remote, disk)
    }

    #[cfg(test)]
    pub(crate) fn drop_scale_caches(&mut self) {
        let inner = self.state.reclaim(self.bg.as_ref());
        for t in &mut inner.tables {
            t.scale_cache = None;
        }
    }
}
