//! O(1) incremental Suffix Automaton over token histories.

use std::collections::HashMap;

/// Sentinel for absent automaton state or token position.
const NONE: u32 = u32::MAX;
/// Linear transition cap before promoting edges to a `HashMap`.
const SMALL_CAP: usize = 16;
/// Max suffix-link ancestors refreshed on `extend` for O(1) append.
const LINK_HOPS: u32 = 4;
/// Max same-length suffix-link hops scanned under `tie_cap`.
const TIE_HOPS: u32 = 8;

/// Compact outgoing transition table per automaton state.
#[derive(Clone, Copy, Debug, Default)]
enum Edges {
    #[default]
    Empty,
    One(u32, u32),
    Small(u32),
    Map(u32),
}

/// Single state inside the incremental suffix automaton.
#[derive(Clone, Copy, Debug)]
struct SamNode {
    len: u32,
    link: u32,
    first_pos: u32,
    last_pos: u32,
    prev_pos: u32,
    edges: Edges,
}

impl SamNode {
    fn root() -> Self {
        Self {
            len: 0,
            link: NONE,
            first_pos: NONE,
            last_pos: NONE,
            prev_pos: NONE,
            edges: Edges::Empty,
        }
    }
}

/// Incremental Suffix Automaton for exact long-horizon suffix matching.
#[derive(Clone, Debug)]
pub(super) struct SuffixSam {
    nodes: Vec<SamNode>,
    small: Vec<Vec<(u32, u32)>>,
    maps: Vec<HashMap<u32, u32>>,
    last: u32,
}

impl Default for SuffixSam {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixSam {
    /// Creates an empty automaton with only the root state.
    pub(super) fn new() -> Self {
        Self {
            nodes: vec![SamNode::root()],
            small: Vec::new(),
            maps: Vec::new(),
            last: 0,
        }
    }

    /// Number of non-root states currently indexed.
    pub(super) fn len(&self) -> usize {
        self.nodes.len().saturating_sub(1)
    }

    /// Clears all indexed states back to the root.
    pub(super) fn clear(&mut self) {
        self.nodes.truncate(1);
        if let Some(root) = self.nodes.first_mut() {
            *root = SamNode::root();
        } else {
            self.nodes.push(SamNode::root());
        }
        self.small.clear();
        self.maps.clear();
        self.last = 0;
    }

    fn edge_get(&self, node: u32, tok: u32) -> Option<u32> {
        match self.nodes[node as usize].edges {
            Edges::Empty => None,
            Edges::One(k, v) => (k == tok).then_some(v),
            Edges::Small(idx) => self.small[idx as usize]
                .iter()
                .find_map(|&(k, to)| (k == tok).then_some(to)),
            Edges::Map(idx) => self.maps[idx as usize].get(&tok).copied(),
        }
    }

    fn edge_set(&mut self, node: u32, tok: u32, to: u32) {
        match self.nodes[node as usize].edges {
            Edges::Empty => self.nodes[node as usize].edges = Edges::One(tok, to),
            Edges::One(k, _) if k == tok => self.nodes[node as usize].edges = Edges::One(tok, to),
            Edges::One(k, v) => {
                let idx = self.small.len() as u32;
                self.small.push(vec![(k, v), (tok, to)]);
                self.nodes[node as usize].edges = Edges::Small(idx);
            }
            Edges::Small(idx) => {
                let vec = &mut self.small[idx as usize];
                if let Some((_, v)) = vec.iter_mut().find(|(k, _)| *k == tok) {
                    *v = to;
                    return;
                }
                if vec.len() < SMALL_CAP {
                    vec.push((tok, to));
                    return;
                }
                let entries = std::mem::take(vec);
                let mut map = HashMap::with_capacity(entries.len() + 1);
                for (k, v) in entries {
                    map.insert(k, v);
                }
                map.insert(tok, to);
                let midx = self.maps.len() as u32;
                self.maps.push(map);
                self.nodes[node as usize].edges = Edges::Map(midx);
            }
            Edges::Map(idx) => {
                self.maps[idx as usize].insert(tok, to);
            }
        }
    }

    fn clone_edges(&mut self, edges: Edges) -> Edges {
        match edges {
            Edges::Empty => Edges::Empty,
            Edges::One(k, v) => Edges::One(k, v),
            Edges::Small(idx) => {
                let copy = self.small[idx as usize].clone();
                let next = self.small.len() as u32;
                self.small.push(copy);
                Edges::Small(next)
            }
            Edges::Map(idx) => {
                let copy = self.maps[idx as usize].clone();
                let next = self.maps.len() as u32;
                self.maps.push(copy);
                Edges::Map(next)
            }
        }
    }

    fn record_pos(&mut self, mut v: u32, pos: u32) {
        let mut hops = 0u32;
        while v != 0 && v != NONE && hops < LINK_HOPS {
            let n = &mut self.nodes[v as usize];
            if n.last_pos == pos {
                break;
            }
            n.prev_pos = n.last_pos;
            n.last_pos = pos;
            v = n.link;
            hops += 1;
        }
    }

    fn clone_state(&mut self, p: u32, q: u32, tok: u32, pos: u32) -> u32 {
        let qn = self.nodes[q as usize];
        let edges = self.clone_edges(qn.edges);
        let clone_id = self.nodes.len() as u32;
        let prev = if qn.last_pos == pos {
            qn.prev_pos
        } else {
            qn.last_pos
        };
        let clone = SamNode {
            len: self.nodes[p as usize].len + 1,
            link: qn.link,
            first_pos: qn.first_pos,
            last_pos: pos,
            prev_pos: prev,
            edges,
        };
        self.nodes.push(clone);
        let mut cur = p;
        while cur != NONE && self.edge_get(cur, tok) == Some(q) {
            self.edge_set(cur, tok, clone_id);
            cur = self.nodes[cur as usize].link;
        }
        self.nodes[q as usize].link = clone_id;
        clone_id
    }

    /// Appends one token occurring at 0-based `pos`.
    pub(super) fn extend(&mut self, tok: u32, pos: u32) {
        let mut p = self.last;
        if let Some(q) = self.edge_get(p, tok) {
            let next = if self.nodes[q as usize].len == self.nodes[p as usize].len + 1 {
                self.record_pos(q, pos);
                q
            } else {
                let clone = self.clone_state(p, q, tok, pos);
                let parent = self.nodes[clone as usize].link;
                self.record_pos(parent, pos);
                clone
            };
            self.last = next;
            return;
        }
        let cur = self.nodes.len() as u32;
        let cur_len = self.nodes[p as usize].len + 1;
        self.nodes.push(SamNode {
            len: cur_len,
            link: 0,
            first_pos: pos,
            last_pos: pos,
            prev_pos: NONE,
            edges: Edges::Empty,
        });
        while p != NONE && self.edge_get(p, tok).is_none() {
            self.edge_set(p, tok, cur);
            p = self.nodes[p as usize].link;
        }
        if p != NONE
            && let Some(q) = self.edge_get(p, tok)
        {
            if self.nodes[q as usize].len == self.nodes[p as usize].len + 1 {
                self.nodes[cur as usize].link = q;
                self.record_pos(q, pos);
            } else {
                let clone = self.clone_state(p, q, tok, pos);
                self.nodes[cur as usize].link = clone;
                let parent = self.nodes[clone as usize].link;
                self.record_pos(parent, pos);
            }
        }
        self.last = cur;
    }

    /// Finds longest, approximately most recent `(match_len, end_pos)` for `history + extra`.
    pub(super) fn find_match(
        &self,
        history_len: usize,
        extra: &[u32],
        prompt_len: usize,
        min_len: usize,
        tie_cap: Option<usize>,
    ) -> Option<(usize, usize)> {
        let nt = history_len + extra.len();
        if history_len == 0 || nt <= min_len || self.nodes.len() <= 1 {
            return None;
        }
        let mut v = self.last;
        let mut cur_len = self.nodes[v as usize].len as usize;
        for &tok in extra {
            while v != 0 && self.edge_get(v, tok).is_none() {
                v = self.nodes[v as usize].link;
                if v == NONE {
                    v = 0;
                    cur_len = 0;
                    break;
                }
                cur_len = self.nodes[v as usize].len as usize;
            }
            if let Some(next) = self.edge_get(v, tok) {
                v = next;
                cur_len += 1;
            } else {
                v = 0;
                cur_len = 0;
            }
        }
        let max_pos = if extra.is_empty() {
            history_len - 1
        } else {
            history_len
        };
        let mut best: Option<(usize, usize)> = None;
        let mut tie_hops = 0u32;
        while v != 0 && v != NONE && cur_len >= min_len {
            let n = &self.nodes[v as usize];
            let recent = if (n.last_pos as usize) < max_pos {
                Some(n.last_pos as usize)
            } else if (n.prev_pos as usize) < max_pos {
                Some(n.prev_pos as usize)
            } else {
                None
            };
            let earliest = ((n.first_pos as usize) < max_pos).then_some(n.first_pos as usize);
            for pos in [recent, earliest].into_iter().flatten() {
                let need = if pos < prompt_len {
                    min_len
                } else {
                    min_len + 2
                };
                let m = cur_len.min(pos + 1).min(nt - 1);
                if m < need {
                    continue;
                }
                let eff = tie_cap.map_or(m, |cap| m.min(cap));
                let better = match best {
                    None => true,
                    Some((bl, bp)) => eff > bl || (eff == bl && pos > bp),
                };
                if better {
                    best = Some((eff, pos));
                }
            }
            let next_v = n.link;
            if next_v == 0 || next_v == NONE {
                break;
            }
            let next_len = self.nodes[next_v as usize].len as usize;
            if let Some((bl, _)) = best {
                let next_eff = tie_cap.map_or(next_len, |cap| next_len.min(cap));
                if next_eff < bl || (next_eff == bl && tie_cap.is_none()) {
                    break;
                }
                if next_eff == bl {
                    tie_hops += 1;
                    if tie_hops >= TIE_HOPS {
                        break;
                    }
                }
            }
            v = next_v;
            cur_len = next_len;
        }
        best
    }
}
