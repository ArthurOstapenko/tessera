//! AX8860P rules for causal depthwise conv and gated delta.

mod conv;
mod delta;

use tessera_ax8860_axk::{AxKernel, KeptKernel, KeptOut};
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{Draft, Keeping, Load, Ops, Read, T, Tree};

pub(crate) const BEAT_BYTES: usize = 32;
pub(crate) const WIDTH_STEP: usize = 16;
pub(crate) const MAX_SLOTS: usize = 1 << 23;

/// Halves tile and segment sizes until `fit` builds.
pub(crate) fn shrink_fit(
    tile: usize,
    seg: usize,
    mut fit: impl FnMut(usize, usize) -> Option<&'static str>,
) -> Option<&'static str> {
    let mut t = tile.next_multiple_of(WIDTH_STEP);
    while t >= WIDTH_STEP {
        let mut s = seg.max(1);
        loop {
            if let Some(text) = fit(t, s) {
                return Some(text);
            }
            if s == 1 {
                break;
            }
            s /= 2;
        }
        t = (t / 2 / WIDTH_STEP) * WIDTH_STEP;
    }
    None
}

/// A streaming kernel with optional ragged kept state.
pub(crate) struct Stream {
    pub name: &'static str,
    pub text: &'static str,
    pub commit_text: Option<&'static str>,
    pub keeping: Option<Keeping>,
    pub sizes: Vec<usize>,
    pub work: usize,
    pub inputs: Vec<T>,
    /// Bytes of each input stream the cost model counts.
    pub streamed: Vec<usize>,
    /// Kept state index with its slot and position nodes.
    pub state: Option<(u32, [T; 2])>,
    /// Elements of kept f32 state the kernel reads and writes.
    pub state_elems: usize,
    /// Float ops in one trip of eight lanes.
    pub trip_float: usize,
    pub lane_work: usize,
    pub cores: usize,
    pub out: &'static dyn Stored,
    pub out_len: usize,
}

pub(crate) fn stream_draft(tree: &Tree, s: Stream) -> Vec<Draft> {
    let mut reads: Vec<Read> = s.inputs.iter().copied().map(Read::Node).collect();
    let mut read_forms: Vec<&'static dyn Stored> =
        s.inputs.iter().map(|&t| tree.node(t).form).collect();
    let mut read_bytes: Vec<f64> = s.streamed.iter().map(|&b| b as f64).collect();
    let mut writes = vec![s.out];
    let mut state_bytes = 0;
    if let Some((idx, [sl, pos])) = s.state {
        reads.extend([Read::Node(sl), Read::Node(pos), Read::Kept(idx)]);
        read_forms.extend([tree.node(sl).form, tree.node(pos).form, F32_FORM]);
        writes.push(F32_FORM);
        state_bytes = F32_FORM.bytes(s.state_elems);
    }
    read_bytes.push(state_bytes as f64);
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: read_bytes,
        trip: Ops {
            float: s.trip_float as f64,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: s.lane_work.div_ceil(8 * s.cores) as f64,
        group: 1,
        threads: s.cores,
        written: (s.out.bytes(s.out_len) + state_bytes) as f64,
        ..Load::default()
    };
    let base = AxKernel {
        name: s.name,
        text: s.text,
        sizes: s.sizes,
        work: s.work,
        reads: read_forms,
        writes,
        load,
    };
    let kernel = KeptKernel {
        base,
        kept_out: s.keeping.map_or(KeptOut::None, KeptOut::Single),
        skip_tail: 0,
        commit_text: s.commit_text,
    };
    vec![Draft::new(kernel, reads, s.out_len)]
}
