//! Orders ops so the fewest temporary elements are live.

use crate::select::{Home, Selected, Val};

/// Facts an order needs about each value.
struct Lives<'a> {
    s: &'a Selected,
    /// Per value: ops yet to read it. Outputs stay positive.
    readers: Vec<usize>,
}

impl<'a> Lives<'a> {
    fn new(s: &'a Selected) -> Self {
        let mut readers = vec![0; s.values.len()];
        for op in &s.ops {
            for v in distinct(&op.reads) {
                readers[v.0 as usize] += 1;
            }
        }
        for (v, _) in &s.outputs {
            readers[v.0 as usize] += 1;
        }
        Self { s, readers }
    }

    fn temp(&self, v: Val) -> bool {
        self.s.values[v.0 as usize].home == Home::Temp
    }

    /// Temporary elements op `i` writes. Kept rows count zero.
    fn written(&self, i: usize) -> isize {
        let op = &self.s.ops[i];
        let count = |v: Val| {
            let n = self.s.values[v.0 as usize].len as isize;
            if self.temp(v) { n } else { 0 }
        };
        count(op.write) + op.also.iter().copied().map(count).sum::<isize>()
    }

    /// Elements op `i` allocates, less those it lets go.
    fn growth(&self, i: usize) -> isize {
        let op = &self.s.ops[i];
        let len = |v: Val| self.s.values[v.0 as usize].len as isize;
        let dies = |v: &Val| self.temp(*v) && self.readers[v.0 as usize] == 1;
        // In place or not, a dying input frees its size.
        self.written(i) - distinct(&op.reads).filter(dies).map(len).sum::<isize>()
    }

    fn run(&mut self, i: usize) {
        for v in distinct(&self.s.ops[i].reads) {
            self.readers[v.0 as usize] -= 1;
        }
    }
}

fn distinct(reads: &[Val]) -> impl Iterator<Item = Val> + '_ {
    let first = |(at, v): &(usize, &Val)| !reads[..*at].contains(v);
    reads.iter().enumerate().filter(first).map(|(_, v)| *v)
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

fn order(s: &Selected, waves: bool) -> Vec<usize> {
    // Track RAW, WAR, and WAW edges for shared kept buffers.
    let mut last_writer = vec![None::<usize>; s.values.len()];
    let mut readers_since = vec![Vec::<usize>::new(); s.values.len()];
    let mut after: Vec<Vec<usize>> = vec![Vec::new(); s.ops.len()];
    let mut waiting = vec![0usize; s.ops.len()];
    for (i, op) in s.ops.iter().enumerate() {
        for v in distinct(&op.reads) {
            if let Some(w) = last_writer[v.0 as usize] {
                link(&mut after, &mut waiting, w, i);
            }
            readers_since[v.0 as usize].push(i);
        }
        for v in std::iter::once(op.write).chain(op.also.iter().copied()) {
            if let Some(prev_w) = last_writer[v.0 as usize] {
                link(&mut after, &mut waiting, prev_w, i);
            }
            for prev_r in readers_since[v.0 as usize].drain(..) {
                link(&mut after, &mut waiting, prev_r, i);
            }
            last_writer[v.0 as usize] = Some(i);
        }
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
    for w in comms.windows(2) {
        link(&mut after, &mut waiting, w[0], w[1]);
    }
    let mut comm_seq = vec![0u32; s.values.len()];
    let (mut next_seq, mut cur_wave) = (0u32, 0u32);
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
            let age = |v: &Val| comm_seq[v.0 as usize];
            1 + s.ops[idx].reads.iter().map(age).max().unwrap_or(0)
        };
        let wave = |i: usize| u8::from(waves && (min_wave[i] == 0 || min_wave[i] > cur_wave));
        let key = |&at: &usize| {
            let i = ready[at];
            (tier(i), wave(i), lives.growth(i), i)
        };
        let next = ready.swap_remove((0..ready.len()).min_by_key(key).expect("ready"));
        if waves {
            cur_wave = cur_wave.max(min_wave[next]);
        }
        lives.run(next);
        if is_comm[next] {
            next_seq += 1;
            comm_seq[s.ops[next].write.0 as usize] = next_seq;
            for &v in &s.ops[next].also {
                comm_seq[v.0 as usize] = next_seq;
            }
        } else {
            for &v in &s.ops[next].reads {
                comm_seq[v.0 as usize] = 0;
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
            waiting[r] -= 1;
            if waiting[r] == 0 {
                ready.push(r);
            }
        }
    }
    assert_eq!(order.len(), s.ops.len(), "traced order is always possible");
    order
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
