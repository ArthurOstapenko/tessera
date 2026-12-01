//! Values that depend on a plan's rows or chip.

use crate::Backend;
use std::ops::RangeInclusive;
use tessera_graph::same_text;

/// A value for one name, for some plans.
#[derive(Clone, Copy, Debug)]
pub struct Entry<'a> {
    pub name: &'a str,
    pub value: usize,
    /// The first and last plan rows, or any.
    pub rows: Option<(u64, u64)>,
    /// The platform's architecture name, or any.
    pub chip: Option<&'a str>,
    /// The fault text for an entry without effect.
    pub fault: &'a str,
}

/// The ends of `range`.
pub const fn span(range: RangeInclusive<u64>) -> (u64, u64) {
    (*range.start(), *range.end())
}

/// The plan a value resolves for.
#[derive(Clone, Copy, Debug)]
pub struct Target<'a> {
    pub rows: u64,
    pub chip: &'a str,
}

impl Target<'_> {
    /// A plan outside every test.
    pub const NONE: Target<'static> = Target { rows: 0, chip: "" };
}

impl Entry<'_> {
    pub const fn holds(&self, target: &Target) -> bool {
        let rows = match self.rows {
            Some((from, to)) => from <= target.rows && target.rows <= to,
            None => true,
        };
        let chip = match self.chip {
            Some(name) => same_text(name, target.chip),
            None => true,
        };
        rows && chip
    }

    /// The rows where a value may change near this entry.
    const fn ends(&self) -> [u64; 4] {
        match self.rows {
            Some((from, to)) => [from.saturating_sub(1), from, to, to.saturating_add(1)],
            None => [0; 4],
        }
    }
}

/// The last entry that holds, else `base`. `skip` hides one.
pub const fn value(
    name: &str,
    base: Option<usize>,
    layers: [&[Entry]; 2],
    skip: Option<usize>,
    target: &Target,
) -> Option<usize> {
    let mut out = base;
    let mut layer = 0;
    while layer < 2 {
        let entries = layers[layer];
        let mut i = 0;
        while i < entries.len() {
            let e = &entries[i];
            let skipped = layer == 1 && matches!(skip, Some(at) if at == i);
            if !skipped && same_text(e.name, name) && e.holds(target) {
                out = Some(e.value);
            }
            i += 1;
        }
        layer += 1;
    }
    out
}

const fn same(a: Option<usize>, b: Option<usize>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a == b,
        (None, None) => true,
        _ => false,
    }
}

/// Entry `at` of both layers taken as one list.
const fn nth<'a, 'b>(layers: [&'b [Entry<'a>]; 2], at: usize) -> Option<&'b Entry<'a>> {
    if at < layers[0].len() {
        Some(&layers[0][at])
    } else if at - layers[0].len() < layers[1].len() {
        Some(&layers[1][at - layers[0].len()])
    } else {
        None
    }
}

/// Whether upper entry `at` changes some plan's value.
pub const fn acts(base: Option<usize>, layers: [&[Entry]; 2], at: usize) -> bool {
    let entry = &layers[1][at];
    let count = layers[0].len() + layers[1].len();
    let mut i = 0;
    // Values change at range ends. Past the list: rows zero.
    while i <= count {
        let ends = match nth(layers, i) {
            Some(near) => near.ends(),
            None => [0; 4],
        };
        let mut j = 0;
        // Past the list: an unnamed chip.
        while j <= count {
            let chip = match nth(layers, j) {
                Some(Entry {
                    chip: Some(chip), ..
                }) => *chip,
                _ => "",
            };
            let mut end = 0;
            while end < ends.len() {
                let rows = ends[end];
                let target = Target { rows, chip };
                let with = value(entry.name, base, layers, None, &target);
                let without = value(entry.name, base, layers, Some(at), &target);
                if entry.holds(&target) && !same(with, without) {
                    return true;
                }
                end += 1;
            }
            j += 1;
        }
        i += 1;
    }
    false
}

/// Whether a platform table lists `chip`, for `backend` or any.
pub fn tabled(chip: &str, backend: Option<Backend>) -> bool {
    for row in tessera_platform::platform::rows() {
        for pattern in &row.matches {
            let Some((name, arch)) = pattern.split_once(' ') else {
                continue;
            };
            let fits = match arch.strip_suffix('*') {
                Some(lead) => chip.starts_with(lead),
                None => chip == arch,
            };
            if fits && backend.is_none_or(|b| b.name() == name) {
                return true;
            }
        }
    }
    false
}
