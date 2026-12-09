//! On-device multi-slot LRU prefix cache for Drama-3 prompts.

/// Extra backbone/tower slots reserved for cached prompt prefixes.
pub(crate) const PREFIX_CACHE_SLOTS: usize = 4;
const MIN_PREFIX_ROWS: usize = 2;

struct PrefixEntry {
    slot: usize,
    rows: Vec<i32>,
    len: usize,
    last_hidden: Vec<f32>,
    last_used: u64,
}

/// Tracks cached prompt prefixes stored in reserved runner slots.
pub(crate) struct PrefixCache {
    base_slot: usize,
    cap: usize,
    clock: u64,
    entries: Vec<PrefixEntry>,
    last_prompt: Vec<i32>,
}

impl PrefixCache {
    pub(crate) fn new(base_slot: usize, cap: usize) -> Self {
        Self {
            base_slot,
            cap,
            clock: 0,
            entries: Vec::with_capacity(cap),
            last_prompt: Vec::new(),
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Returns `(cache_slot, prefix_len, last_hidden)` for longest match.
    pub(crate) fn lookup(
        &mut self,
        rows_flat: &[i32],
        num_rows: usize,
        row_width: usize,
    ) -> Option<(usize, usize, Vec<f32>)> {
        let mut best: Option<(usize, usize)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            if e.len <= num_rows
                && rows_flat[..e.len * row_width] == e.rows[..]
                && best.is_none_or(|(_, len)| e.len > len)
            {
                best = Some((idx, e.len));
            }
        }
        let (idx, len) = best?;
        let tick = self.next_tick();
        let entry = &mut self.entries[idx];
        entry.last_used = tick;
        Some((entry.slot, len, entry.last_hidden.clone()))
    }

    /// Chooses a longer prefix length to snapshot, when worthwhile.
    pub(crate) fn target_prefix(
        &self,
        rows_flat: &[i32],
        num_rows: usize,
        row_width: usize,
        eos: i32,
        hit_len: usize,
    ) -> Option<usize> {
        if self.cap == 0 || num_rows <= MIN_PREFIX_ROWS {
            return None;
        }
        let max_save = num_rows - 1;
        let turn_p = find_turn_prefix(rows_flat, num_rows, row_width, eos).min(max_save);
        let lcp = common_prefix_rows(&self.last_prompt, rows_flat, num_rows, row_width);
        let lcp_p = if lcp < num_rows { lcp.min(max_save) } else { 0 };
        let best = turn_p.max(lcp_p);
        (best >= MIN_PREFIX_ROWS && best > hit_len).then_some(best)
    }

    /// Reserves or evicts a cache slot for `rows_flat[..len]`.
    pub(crate) fn alloc_slot(
        &self,
        rows_flat: &[i32],
        len: usize,
        row_width: usize,
    ) -> Option<usize> {
        if self.cap == 0 {
            return None;
        }
        let prefix = &rows_flat[..len * row_width];
        if self.entries.iter().any(|e| e.rows == prefix) {
            return None;
        }
        if self.entries.len() < self.cap {
            return Some(self.base_slot + self.entries.len());
        }
        self.entries
            .iter()
            .min_by_key(|e| e.last_used)
            .map(|e| e.slot)
    }

    /// Records a snapshotted prefix in `slot`.
    pub(crate) fn store(
        &mut self,
        slot: usize,
        rows_flat: &[i32],
        len: usize,
        row_width: usize,
        last_hidden: Vec<f32>,
    ) {
        let tick = self.next_tick();
        self.entries.retain(|e| e.slot != slot);
        self.entries.push(PrefixEntry {
            slot,
            rows: rows_flat[..len * row_width].to_vec(),
            len,
            last_hidden,
            last_used: tick,
        });
    }

    /// Remembers the latest prompt for common-prefix discovery.
    pub(crate) fn note_prompt(&mut self, rows_flat: &[i32], num_rows: usize, row_width: usize) {
        if self.cap == 0 {
            return;
        }
        let take = num_rows * row_width;
        self.last_prompt.clear();
        self.last_prompt.extend_from_slice(&rows_flat[..take]);
    }
}

/// Returns rows through the second-to-last `eos` turn boundary.
fn find_turn_prefix(rows_flat: &[i32], num_rows: usize, row_width: usize, eos: i32) -> usize {
    let mut prev = None;
    let mut last = None;
    for r in 0..num_rows {
        if rows_flat[r * row_width] == eos {
            prev = last;
            last = Some(r);
        }
    }
    prev.map_or(0, |r| r + 1)
}

/// Counts leading identical rows shared with the previous prompt.
fn common_prefix_rows(
    prev_flat: &[i32],
    rows_flat: &[i32],
    num_rows: usize,
    row_width: usize,
) -> usize {
    let prev_rows = prev_flat.len() / row_width;
    let limit = prev_rows.min(num_rows);
    let mut matched = 0;
    while matched < limit {
        let off = matched * row_width;
        if prev_flat[off..off + row_width] != rows_flat[off..off + row_width] {
            break;
        }
        matched += 1;
    }
    matched
}
