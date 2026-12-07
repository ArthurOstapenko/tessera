//! Orders ops so the fewest temporary elements are live.

use crate::assign::{assign, assign_waves};
use crate::pack_shape;
use crate::select::{Home, Op, Selected, Val};
use std::collections::VecDeque;
use tessera_steps::{StripOp, StripVal, build_strip_plan};

/// Facts an order needs about each value.
struct Lives<'a> {
    s: &'a Selected,
    /// Per value: ops yet to read it. Outputs stay positive.
    readers: Vec<usize>,
    /// Whether a temp base value has already been written.
    alloc: Vec<bool>,
}

impl<'a> Lives<'a> {
    fn new(s: &'a Selected) -> Self {
        let mut readers = vec![0; s.values.len()];
        for op in &s.ops {
            for v in distinct_base(s, &op.reads) {
                readers[v.0 as usize] += 1;
            }
        }
        for (v, _) in &s.outputs {
            readers[s.base_val(*v).0 as usize] += 1;
        }
        Self {
            s,
            readers,
            alloc: vec![false; s.values.len()],
        }
    }

    fn temp(&self, v: Val) -> bool {
        self.s.values[v.0 as usize].home == Home::Temp
    }

    /// Temporary elements op `i` writes. Kept rows count zero.
    fn written(&self, i: usize) -> isize {
        let op = &self.s.ops[i];
        let b0 = self.s.base_val(op.write);
        let add = |b: Val| {
            let n = self.s.values[b.0 as usize].len as isize;
            if self.temp(b) && !self.alloc[b.0 as usize] {
                n
            } else {
                0
            }
        };
        add(b0)
            + distinct_base(self.s, &op.also)
                .filter(|&b| b != b0)
                .map(add)
                .sum::<isize>()
    }

    /// Elements op `i` allocates, less those it lets go.
    fn growth(&self, i: usize) -> isize {
        let len = |v: Val| self.s.values[v.0 as usize].len as isize;
        let dies = |v: &Val| self.temp(*v) && self.readers[v.0 as usize] == 1;
        // In place or not, a dying input frees its size.
        self.written(i)
            - distinct_base(self.s, &self.s.ops[i].reads)
                .filter(dies)
                .map(len)
                .sum::<isize>()
    }

    fn run(&mut self, i: usize) {
        let op = &self.s.ops[i];
        for &v in std::iter::once(&op.write).chain(&op.also) {
            self.alloc[self.s.base_val(v).0 as usize] = true;
        }
        for v in distinct_base(self.s, &op.reads) {
            self.readers[v.0 as usize] -= 1;
        }
    }
}

fn distinct_base<'a>(s: &'a Selected, reads: &'a [Val]) -> impl Iterator<Item = Val> + 'a {
    reads.iter().enumerate().filter_map(move |(k, &r)| {
        let b = s.base_val(r);
        (!reads[..k].iter().any(|&p| s.base_val(p) == b)).then_some(b)
    })
}

/// Runs the ready op that grows live memory least.
pub fn schedule(s: &Selected) -> Vec<usize> {
    order(s, false)
}

/// Runs ready ops in concurrent waves with low growth.
pub fn schedule_waves(s: &Selected) -> Vec<usize> {
    order(s, true)
}

fn link(after: &mut [Vec<usize>], waiting: &mut [usize], from: usize, to: usize) {
    if from != to && !after[from].contains(&to) {
        after[from].push(to);
        waiting[to] += 1;
    }
}

/// Marks directly joined, non-shrinking collectives eligible for priority.
fn direct_joins(
    s: &Selected,
    after: &[Vec<usize>],
    before: &[Vec<usize>],
    waiting: &[usize],
    is_comm: &[bool],
    depth: &[u32],
    comms: &[usize],
) -> Vec<bool> {
    let n = after.len();
    let mut latest = vec![0u32; n];
    for (pos, &c) in comms.iter().enumerate() {
        latest[c] = pos as u32 + 1;
    }
    let mut indeg = waiting.to_vec();
    let mut queue: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut head = 0;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        let lu = latest[u];
        for &v in &after[u] {
            latest[v] = latest[v].max(lu);
            indeg[v] -= 1;
            if indeg[v] == 0 {
                queue.push(v);
            }
        }
    }
    let temp_len = |v: Val| {
        let val = &s.values[v.0 as usize];
        if val.home == Home::Temp { val.len } else { 0 }
    };
    let shrinks_temp = |c: usize| {
        let op = &s.ops[c];
        let reads: usize = distinct_base(s, &op.reads).map(temp_len).sum();
        let b0 = s.base_val(op.write);
        let writes = temp_len(b0)
            + distinct_base(s, &op.also)
                .filter(|&b| b != b0)
                .map(temp_len)
                .sum::<usize>();
        reads > writes
    };
    comms
        .iter()
        .enumerate()
        .map(|(pos, &c)| {
            if shrinks_temp(c) {
                return false;
            }
            let tag = pos as u32 + 1;
            let op = &s.ops[c];
            after[c].iter().any(|&v| {
                !is_comm[v]
                    && latest[v] == tag
                    && before[v]
                        .iter()
                        .all(|&u| u == c || depth[u] + u32::from(is_comm[u]) <= depth[c])
                    && writes_to(s, op, &s.ops[v])
            })
        })
        .collect()
}

fn writes_to(s: &Selected, from: &Op, to: &Op) -> bool {
    std::iter::once(from.write)
        .chain(from.also.iter().copied())
        .any(|w| to.reads.iter().any(|r| s.base_val(*r) == s.base_val(w)))
}

/// Maps each op to its earliest allowed canonical collective.
fn earliest_allowed(
    before: &[Vec<usize>],
    is_comm: &[bool],
    comms: &[usize],
    allowed: &[bool],
) -> Vec<u32> {
    let mut earliest = vec![u32::MAX; before.len()];
    let mut stack = Vec::new();
    for (pos, &c) in comms.iter().enumerate() {
        let tag = pos as u32;
        if !allowed[pos] || earliest[c] != u32::MAX {
            continue;
        }
        earliest[c] = tag;
        stack.push(c);
        while let Some(u) = stack.pop() {
            for &p in &before[u] {
                if !is_comm[p] && earliest[p] == u32::MAX {
                    earliest[p] = tag;
                    stack.push(p);
                }
            }
        }
    }
    earliest
}

fn packed_scratch(s: &Selected, order: &[usize], waves: bool) -> usize {
    if waves {
        assign_waves(s, order).scratch()
    } else {
        assign(s, order).scratch()
    }
}

/// Marks ops exclusive to `s.early_outputs`.
fn early_ops(s: &Selected, before: &[Vec<usize>], is_comm: &[bool]) -> Vec<bool> {
    let n = s.ops.len();
    if s.early_outputs.is_empty() {
        return vec![false; n];
    }
    let is_early_val = |v: Val| {
        let b = s.base_val(v);
        s.early_outputs.iter().any(|&e| s.base_val(e) == b)
    };
    let mut non_early = vec![false; n];
    let mut stack = Vec::new();
    for (i, op) in s.ops.iter().enumerate() {
        let writes_non_early_out = std::iter::once(op.write)
            .chain(op.also.iter().copied())
            .any(|v| {
                let b = s.base_val(v);
                matches!(s.values[b.0 as usize].home, Home::Kept { .. })
                    || (!is_early_val(b) && s.outputs.iter().any(|&(o, _)| s.base_val(o) == b))
            });
        if is_comm[i] || writes_non_early_out {
            non_early[i] = true;
            stack.push(i);
        }
    }
    while let Some(u) = stack.pop() {
        for &p in &before[u] {
            if !non_early[p] {
                non_early[p] = true;
                stack.push(p);
            }
        }
    }
    let mut early = vec![false; n];
    for (i, op) in s.ops.iter().enumerate() {
        if !non_early[i]
            && std::iter::once(op.write)
                .chain(op.also.iter().copied())
                .any(is_early_val)
        {
            early[i] = true;
            stack.push(i);
        }
    }
    while let Some(u) = stack.pop() {
        for &p in &before[u] {
            if !non_early[p] && !early[p] {
                early[p] = true;
                stack.push(p);
            }
        }
    }
    early
}

#[allow(clippy::too_many_arguments)]
fn greedy_order(
    s: &Selected,
    waves: bool,
    after: &[Vec<usize>],
    init_waiting: &[usize],
    is_comm: &[bool],
    early: &[bool],
    next_strip: &[usize],
    earliest_comm: Option<&[u32]>,
) -> Vec<usize> {
    let mut waiting = init_waiting.to_vec();
    let weight_only: Vec<bool> =
        s.ops
            .iter()
            .map(|op| {
                !op.reads.is_empty()
                    && op.reads.iter().all(|v| {
                        matches!(s.values[s.base_val(*v).0 as usize].home, Home::Weight(_))
                    })
            })
            .collect();
    let mut act_waiting = vec![0usize; s.ops.len()];
    for (u, next) in after.iter().enumerate() {
        if !weight_only[u] {
            for &v in next {
                act_waiting[v] += 1;
            }
        }
    }
    let mut comm_seq = vec![0u32; s.values.len()];
    let (mut next_seq, mut cur_wave, mut prev) = (0u32, 0u32, usize::MAX);
    let mut min_wave = vec![0u32; s.ops.len()];
    let mut ready: Vec<usize> = (0..s.ops.len()).filter(|i| waiting[*i] == 0).collect();
    let mut lives = Lives::new(s);
    let mut order = Vec::with_capacity(s.ops.len());
    while !ready.is_empty() {
        // Issue comm ops first, overlap independent compute, join oldest.
        let tier = |idx: usize| -> u32 {
            if is_comm[idx] {
                return 0;
            }
            // Defer weight-only ops until a consumer's activation inputs finish.
            if weight_only[idx]
                && lives.growth(idx) > 0
                && !after[idx].iter().any(|&c| act_waiting[c] == 0)
            {
                return u32::MAX;
            }
            let age = |v: &Val| comm_seq[s.base_val(*v).0 as usize];
            1 + s.ops[idx].reads.iter().map(age).max().unwrap_or(0)
        };
        let wave = |i: usize| u8::from(waves && (min_wave[i] == 0 || min_wave[i] > cur_wave));
        let key = |&at: &usize| {
            let i = ready[at];
            let stick = u8::from(next_strip.get(prev).copied() != Some(i));
            let tap = u8::from(!early[i]);
            let feeds_next = u8::from(earliest_comm.is_some_and(|ec| ec[i] != next_seq));
            (stick, tier(i), wave(i), tap, feeds_next, lives.growth(i), i)
        };
        let next = ready.swap_remove((0..ready.len()).min_by_key(key).expect("ready"));
        prev = next;
        if waves {
            cur_wave = cur_wave.max(min_wave[next]);
        }
        lives.run(next);
        if is_comm[next] {
            next_seq += 1;
            comm_seq[s.base_val(s.ops[next].write).0 as usize] = next_seq;
            for &v in &s.ops[next].also {
                comm_seq[s.base_val(v).0 as usize] = next_seq;
            }
        } else {
            for &v in &s.ops[next].reads {
                comm_seq[s.base_val(v).0 as usize] = 0;
            }
        }
        order.push(next);
        let done_wave = if waves {
            cur_wave.max(min_wave[next])
        } else {
            0
        };
        for &r in &after[next] {
            if waves {
                min_wave[r] = min_wave[r].max(done_wave + 1);
            }
            if !weight_only[next] {
                act_waiting[r] -= 1;
            }
            waiting[r] -= 1;
            if waiting[r] == 0 {
                ready.push(r);
            }
        }
    }
    assert_eq!(order.len(), s.ops.len(), "traced order is always possible");
    order
}

fn order(s: &Selected, waves: bool) -> Vec<usize> {
    // Track RAW, WAR, and WAW edges for shared kept buffers.
    let mut last_writer = vec![None::<usize>; s.values.len()];
    let mut readers_since = vec![Vec::<usize>::new(); s.values.len()];
    let mut after: Vec<Vec<usize>> = vec![Vec::new(); s.ops.len()];
    let mut waiting = vec![0usize; s.ops.len()];
    for (i, op) in s.ops.iter().enumerate() {
        for v in distinct_base(s, &op.reads) {
            if let Some(w) = last_writer[v.0 as usize] {
                link(&mut after, &mut waiting, w, i);
            }
            readers_since[v.0 as usize].push(i);
        }
        for v in std::iter::once(op.write).chain(op.also.iter().copied()) {
            let v = s.base_val(v);
            if let Some(prev_w) = last_writer[v.0 as usize] {
                link(&mut after, &mut waiting, prev_w, i);
            }
            for prev_r in readers_since[v.0 as usize].drain(..) {
                link(&mut after, &mut waiting, prev_r, i);
            }
            last_writer[v.0 as usize] = Some(i);
        }
    }
    let mut next_strip = vec![usize::MAX; s.ops.len()];
    for &(from, to) in &s.strip_edges {
        link(&mut after, &mut waiting, from, to);
        next_strip[from] = if to == from + 1 { to } else { next_strip[from] };
    }
    let is_comm: Vec<bool> = s.ops.iter().map(|op| op.kernel.crosses()).collect();
    // Order crossing ops canonically by depth and covered graph node.
    let mut depth = vec![0u32; s.ops.len()];
    for (u, next) in after.iter().enumerate() {
        let d = depth[u] + u32::from(is_comm[u]);
        for &v in next {
            depth[v] = depth[v].max(d);
        }
    }
    let mut comms: Vec<usize> = (0..s.ops.len()).filter(|&i| is_comm[i]).collect();
    comms.sort_by_key(|&i| (depth[i], s.ops[i].covers.iter().copied().min(), i));
    let mut before: Vec<Vec<usize>> = vec![Vec::new(); s.ops.len()];
    for (u, next) in after.iter().enumerate() {
        for &v in next {
            before[v].push(u);
        }
    }
    let early = early_ops(s, &before, &is_comm);
    let mut allowed = direct_joins(s, &after, &before, &waiting, &is_comm, &depth, &comms);
    for w in comms.windows(2) {
        link(&mut after, &mut waiting, w[0], w[1]);
    }
    let base = greedy_order(
        s,
        waves,
        &after,
        &waiting,
        &is_comm,
        &early,
        &next_strip,
        None,
    );
    if !allowed.iter().any(|&ok| ok) {
        return base;
    }
    let run = |al: &[bool]| {
        let earliest = earliest_allowed(&before, &is_comm, &comms, al);
        greedy_order(
            s,
            waves,
            &after,
            &waiting,
            &is_comm,
            &early,
            &next_strip,
            Some(&earliest),
        )
    };
    let base_scratch = packed_scratch(s, &base, waves);
    let cand = run(&allowed);
    if packed_scratch(s, &cand, waves) <= base_scratch {
        return cand;
    }
    // Accept clean collective ranges without assuming prefix monotonicity.
    let active: Vec<usize> = allowed
        .iter()
        .enumerate()
        .filter_map(|(pos, &ok)| ok.then_some(pos))
        .collect();
    if active.len() <= 1 {
        return base;
    }
    if active.len() <= 8 {
        for &drop in active.iter().rev() {
            allowed[drop] = false;
            let ord = run(&allowed);
            if packed_scratch(s, &ord, waves) <= base_scratch {
                return ord;
            }
            allowed[drop] = true;
        }
    }
    let mut keep = vec![false; comms.len()];
    let mut best = base;
    let mid = active.len() / 2;
    let mut queue = VecDeque::from([(0, mid), (mid, active.len())]);
    while let Some((lo, hi)) = queue.pop_front() {
        if lo >= hi {
            continue;
        }
        for &pos in &active[lo..hi] {
            keep[pos] = true;
        }
        let ord = run(&keep);
        if packed_scratch(s, &ord, waves) <= base_scratch {
            best = ord;
        } else {
            for &pos in &active[lo..hi] {
                keep[pos] = false;
            }
            if hi - lo > 1 {
                let mid = (lo + hi) / 2;
                queue.push_back((lo, mid));
                queue.push_back((mid, hi));
            }
        }
    }
    best
}

/// The most temporary elements alive at once under `order`.
pub fn peak(s: &Selected, order: &[usize]) -> usize {
    let mut lives = Lives::new(s);
    let (mut live, mut most) = (0isize, 0isize);
    for &i in order {
        // The write exists before the reads are let go.
        let growth = lives.growth(i);
        most = most.max(live + lives.written(i).max(growth));
        live += growth;
        lives.run(i);
    }
    most as usize
}

/// Splits L2-spilling row-independent clusters into L2-resident strips.
pub(crate) fn strip_l2(s: &mut Selected, budget: usize) {
    let vals: Vec<_> = s
        .values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let fl = [
                v.home == Home::Temp,
                matches!(v.home, Home::Temp | Home::Input(_)),
                matches!(v.home, Home::Kept { .. }),
                s.outputs.iter().any(|&(o, _)| o.0 as usize == i),
            ];
            StripVal::from_form(v.form, v.len, v.bytes, fl)
        })
        .collect();
    let ops: Vec<_> = s
        .ops
        .iter()
        .map(|o| {
            let rs = o.reads.iter().map(|v| v.0 as usize).collect();
            let ws = std::iter::once(o.write)
                .chain(o.also.iter().copied())
                .map(|v| v.0 as usize)
                .collect();
            StripOp::from_kernel(&*o.kernel, o.zone, o.counters, rs, ws)
        })
        .collect();
    let Some(plan) = build_strip_plan(&ops, &vals, budget) else {
        return;
    };
    let orig = std::mem::take(&mut s.ops);
    let alloc = |of: usize, len: usize, skip: Option<usize>| {
        let home = skip.map_or(Home::Temp, |sk| Home::Slice(Val(of as u32), sk));
        let (mut v, (dims, shape)) = (s.values[of], pack_shape(&[len], len));
        (v.len, v.home, v.dims, v.shape, v.bytes) = (len, home, dims, shape, None);
        s.values.push(v);
        Val(s.values.len() as u32 - 1)
    };
    let build = |o: &Op, kernel, reads, mut also: Vec<Val>| Op {
        kernel,
        reads,
        write: also.remove(0),
        also,
        ..o.clone()
    };
    s.strip_interior = plan.interior().to_vec();
    (s.ops, s.strip_edges) = plan.expand(
        vals.len(),
        &orig,
        Clone::clone,
        |o, r| o.kernel.slice_rows(r).expect("slice"),
        |v| Val(v as u32),
        alloc,
        build,
    );
}
