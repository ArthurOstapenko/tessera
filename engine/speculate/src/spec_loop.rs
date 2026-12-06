//! Shared SPMD speculative entry macro and re-exports.

use crate::spec_len::{DFlashState, DFlashTiming, DraftAction, SpecLen};
use crate::speculate::{Drafter, SpecStats};
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;
use tessera_engine_comm::{Error as CommError, Transport};
pub(crate) use tessera_engine_hooks::dfly::DflyCopy as D2dCopy;
pub(crate) use tessera_engine_hooks::spec_wire::{
    FNV_SEED, SpecReq, fnv_u32, follow_loop, run_speculate, run_speculate_timed, span, start_req,
};
use tessera_engine_hooks::{Error, Hooks, PleRowFormat, PleStore, Request, TapsBuf};
use tessera_graph::DimName::Vocab;
use tessera_graph::{Bf16, DType, E4M3, Graph, Role};
use tessera_interp::Tensor;
use tessera_lower::form::writable;
use tessera_lower::{Device, Slot};
use tessera_run::{AddNorm, Error as RunError, Run, SliceOp, Sum};

/// Copies `rows` at `dst_row` and pads tail to `pad_to`.
pub(crate) fn fill_d2d(runner: &mut dyn Run, dst: Slot, copy: D2dCopy) -> Result<(), Error> {
    let row_bytes = copy.width * 4;
    runner.copy_from(
        dst,
        copy.dst_row * row_bytes,
        copy.src,
        copy.rows * row_bytes,
    )?;
    let end = copy.dst_row + copy.rows;
    if copy.pad_to > end {
        let base = runner.address(dst).ok_or(RunError::Unaddressed(0))?;
        let tail = end - 1;
        let tail_addr = base + (tail * row_bytes) as u64;
        let mut have = 1usize;
        while tail + have < copy.pad_to {
            let chunk = have.min(copy.pad_to - (tail + have));
            runner.copy_from(dst, (tail + have) * row_bytes, tail_addr, chunk * row_bytes)?;
            have += chunk;
        }
    }
    Ok(())
}

/// Expected `(vocab, hidden)` for a graph with a `Role::Ple` input.
pub(crate) fn ple_shape(graph: &Graph) -> Result<Option<(usize, usize)>, Error> {
    let Some(port) = graph.entries[0].inputs.iter().find(|p| p.role == Role::Ple) else {
        return Ok(None);
    };
    let hidden = port
        .ty
        .shape
        .0
        .last()
        .and_then(|d| d.value(&graph.dims, &|_| None))
        .map(|n| n as usize)
        .ok_or(Error::Taps)?;
    let vocab = graph
        .dims
        .iter()
        .find(|d| d.name == Vocab)
        .map(|d| d.size.max() as usize)
        .ok_or(Error::Taps)?;
    Ok(Some((vocab, hidden)))
}

/// Validates a direct `PleStore` against `want = (vocab, hidden)`.
pub(crate) fn validate_ple(
    want: Option<(usize, usize)>,
    tp_attached: bool,
    store: &mut PleStore,
) -> Result<(), Error> {
    let bad = |msg: String| Error::Ple(std::io::Error::new(std::io::ErrorKind::InvalidInput, msg));
    if tp_attached {
        return Err(bad("dflash TP PLE store cannot be replaced".into()));
    }
    let Some((want_vocab, want_hidden)) = want else {
        return Err(Error::Port {
            entry: 0,
            role: Role::Ple,
        });
    };
    let Some((vocab, hidden, _)) = store.direct_spec() else {
        return Err(bad(
            "dflash requires an unmapped single direct PLE table".into()
        ));
    };
    if vocab != want_vocab || hidden != want_hidden {
        return Err(bad(format!(
            "dflash PLE shape [{vocab}, {hidden}] does not match [{want_vocab}, {want_hidden}]"
        )));
    }
    store.check_extent()?;
    Ok(())
}

/// Host `Role::Ple` activation rounding mode matching device `Gather`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PleRound {
    None,
    Bf16Hw,
    Bf16Cuda,
    Bf16Soft,
    Fp8Hw,
    Fp8Soft,
}

/// Resolves the `head`-scope gather output rounding mode once on open.
pub(crate) fn ple_round(device: &Device) -> PleRound {
    let act = writable(device.pins.at("head").activations).name();
    let backend = device.platform.backend.as_str();
    let sm = device
        .platform
        .arch
        .strip_prefix("sm_")
        .and_then(|s| s.parse::<u32>().ok());
    match act {
        "bf16" => match backend {
            "host" => PleRound::Bf16Hw,
            "metal" if device.platform.limits.msl_bfloat => PleRound::Bf16Hw,
            "cuda" if sm.is_some_and(|v| v >= 80) => PleRound::Bf16Cuda,
            _ => PleRound::Bf16Soft,
        },
        "fp8" => match backend {
            "host" => PleRound::Fp8Hw,
            "cuda" if sm.is_some_and(|v| v >= 89) => PleRound::Fp8Hw,
            _ => PleRound::Fp8Soft,
        },
        _ => PleRound::None,
    }
}

/// Rounds host `Role::Ple` floats to match device gather output form.
pub(crate) fn round_ple(ple: Tensor, fmt: PleRowFormat, mode: PleRound) -> Tensor {
    if mode == PleRound::None || (mode == PleRound::Bf16Soft && fmt == PleRowFormat::Bf16) {
        return ple;
    }
    let Ok(src) = ple.floats() else {
        return ple;
    };
    if fmt == PleRowFormat::Bf16
        && matches!(mode, PleRound::Bf16Hw | PleRound::Bf16Cuda)
        && !src.iter().any(|v| v.is_nan())
    {
        return ple;
    }
    let out: Vec<f32> = match mode {
        PleRound::Bf16Hw => src.iter().map(|&v| f32::from(Bf16::from(v))).collect(),
        PleRound::Bf16Cuda => src
            .iter()
            .map(|&v| {
                if v.is_nan() {
                    f32::from(Bf16(0x7fff))
                } else {
                    f32::from(Bf16::from(v))
                }
            })
            .collect(),
        PleRound::Bf16Soft => src
            .iter()
            .map(|&v| {
                let b = v.to_bits();
                let h = (b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1) >> 16) as u16;
                f32::from(Bf16(h))
            })
            .collect(),
        PleRound::Fp8Hw => src.iter().map(|&v| f32::from(E4M3::from(v))).collect(),
        PleRound::Fp8Soft => src
            .iter()
            .map(|&v| {
                let b = E4M3::from(v).0;
                if (b & 0x7f) == 0x7f {
                    if b & 0x80 != 0 { -480.0 } else { 480.0 }
                } else {
                    f32::from(E4M3(b))
                }
            })
            .collect(),
        PleRound::None => return ple,
    };
    Tensor::f32(ple.shape, out)
}

const PLE_HASH: u64 = 0x9E37_79B9_7F4A_7C15;

fn ple_slot(row: u64, mask: usize) -> usize {
    (row.wrapping_mul(PLE_HASH) as usize) & mask
}

fn ple_all_cached(tags: &[u64], vocab: usize, tokens: &[u32]) -> bool {
    if tags.is_empty() {
        return false;
    }
    let mask = tags.len() - 1;
    tokens.iter().all(|&t| {
        let id = u64::from(t);
        id >= vocab as u64 || tags[ple_slot(id, mask)] == id
    })
}

fn ple_mark_cached(
    tags: &mut Vec<u64>,
    seen: &mut Vec<u32>,
    epoch: &mut u32,
    cache_len: usize,
    vocab: usize,
    tokens: &[u32],
) {
    if tags.len() != cache_len {
        tags.clear();
        tags.resize(cache_len, u64::MAX);
        seen.clear();
        seen.resize(cache_len, 0);
        *epoch = 0;
    }
    *epoch = epoch.wrapping_add(1);
    if *epoch == 0 {
        seen.fill(0);
        *epoch = 1;
    }
    let mask = cache_len - 1;
    for &t in tokens {
        let id = u64::from(t);
        if id >= vocab as u64 {
            continue;
        }
        let slot = ple_slot(id, mask);
        if seen[slot] != *epoch {
            seen[slot] = *epoch;
            tags[slot] = id;
        } else if tags[slot] != id {
            tags[slot] = u64::MAX;
        }
    }
}

/// Verifies all TP ranks agree on host vs device embedding.
pub(crate) fn agree_ple_mode(
    comm: Option<&mut Box<dyn Transport>>,
    has_ple: bool,
) -> Result<(), Error> {
    let Some(comm) = comm else {
        return Ok(());
    };
    let mine = [u8::from(has_ple)];
    let votes = comm.exchange(&mine).map_err(RunError::from)?;
    if votes.iter().all(|v| v.as_slice() == mine) {
        Ok(())
    } else {
        Err(RunError::OutputsDisagree.into())
    }
}

/// Coordinates host PLE lookup success and cache size on misses.
fn agree_ple(
    comm: Option<&mut Box<dyn Transport>>,
    cache_len: usize,
    res: Result<Tensor, Error>,
) -> Result<Tensor, Error> {
    let Some(comm) = comm else {
        return res;
    };
    let mut msg = [0u8; 9];
    msg[0] = u8::from(res.is_ok());
    msg[1..].copy_from_slice(&(cache_len as u64).to_le_bytes());
    let votes = comm.exchange(&msg).map_err(RunError::from)?;
    let same = votes
        .iter()
        .all(|v| v.len() == 9 && v[0] == 1 && v[1..] == msg[1..]);
    if same && cache_len > 0 {
        res
    } else {
        Err(res
            .err()
            .unwrap_or_else(|| RunError::OutputsDisagree.into()))
    }
}

/// Host `Role::Ple` state attached to a `Drafter`.
pub(crate) struct PleState {
    shape: Option<(usize, usize)>,
    round: PleRound,
    store: Option<PleStore>,
    tags: Vec<u64>,
    seen: Vec<u32>,
    epoch: u32,
}

impl PleState {
    pub(crate) fn new(graph: &Graph, device: &Device) -> Result<Self, Error> {
        Ok(Self {
            shape: ple_shape(graph)?,
            round: ple_round(device),
            store: None,
            tags: Vec::new(),
            seen: Vec::new(),
            epoch: 0,
        })
    }

    pub(crate) fn active(&self) -> bool {
        self.shape.is_some()
    }

    pub(crate) fn attach(&mut self, mut store: PleStore, ranked: bool) -> Result<(), Error> {
        validate_ple(self.shape, ranked && self.store.is_some(), &mut store)?;
        self.tags.clear();
        self.seen.clear();
        self.epoch = 0;
        self.store = Some(store);
        Ok(())
    }

    pub(crate) fn fill(
        &mut self,
        comm: Option<&mut Box<dyn Transport>>,
        tokens: &[u32],
        filled: usize,
    ) -> Result<Option<Tensor>, Error> {
        let Some((vocab, _)) = self.shape else {
            return Ok(None);
        };
        let warm = comm.is_some() && ple_all_cached(&self.tags, vocab, tokens);
        let (cache_len, res) = match self.store.as_mut() {
            Some(store) => {
                let fmt = store.direct_spec().map_or(PleRowFormat::F32, |(_, _, f)| f);
                let len = store.cache_len();
                let out = store
                    .fill_tokens(tokens, filled)
                    .map(|t| round_ple(t, fmt, self.round))
                    .map_err(Error::from);
                (len, out)
            }
            None => (
                0,
                Err(Error::Port {
                    entry: 0,
                    role: Role::Ple,
                }),
            ),
        };
        if warm {
            return res.map(Some);
        }
        let has_comm = comm.is_some();
        let out = match agree_ple(comm, cache_len, res) {
            Ok(t) => t,
            Err(e) => {
                self.tags.clear();
                return Err(e);
            }
        };
        if has_comm {
            ple_mark_cached(
                &mut self.tags,
                &mut self.seen,
                &mut self.epoch,
                cache_len,
                vocab,
                tokens,
            );
        }
        Ok(Some(out))
    }
}

/// One transport shared by target and drafter in alternation.
pub(crate) struct SharedTransport(pub(crate) Rc<RefCell<Box<dyn Transport>>>);

impl Transport for SharedTransport {
    fn rank(&self) -> u32 {
        self.0.borrow().rank()
    }

    fn ranks(&self) -> u32 {
        self.0.borrow().ranks()
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        self.0.borrow_mut().exchange(mine)
    }
}

/// One persistent sum grid shared by target and drafter.
pub(crate) struct SharedSum(pub(crate) Rc<RefCell<Box<dyn Sum>>>);

impl Sum for SharedSum {
    fn sum(&mut self, from: u64, to: u64, len: usize, wire: DType) -> Result<(), RunError> {
        self.0.borrow_mut().sum(from, to, len, wire)
    }

    fn sum_bf16(&mut self, from: u64, to: u64, len: usize, wire: DType) -> Result<bool, RunError> {
        self.0.borrow_mut().sum_bf16(from, to, len, wire)
    }

    fn sum_add_norm(&mut self, args: AddNorm) -> Result<bool, RunError> {
        self.0.borrow_mut().sum_add_norm(args)
    }

    fn wire(&self) -> DType {
        self.0.borrow().wire()
    }

    fn carries(&self, wire: DType) -> bool {
        self.0.borrow().carries(wire)
    }

    fn shares_bus(&self) -> bool {
        self.0.borrow().shares_bus()
    }

    fn gather(&mut self, f: u64, t: u64, p: usize, n: usize, r: usize) -> Result<bool, RunError> {
        self.0.borrow_mut().gather(f, t, p, n, r)
    }

    fn gather_bf16(
        &mut self,
        f: u64,
        t: u64,
        p: usize,
        n: usize,
        r: usize,
    ) -> Result<bool, RunError> {
        self.0.borrow_mut().gather_bf16(f, t, p, n, r)
    }

    fn reduce_scatter(&mut self, op: SliceOp) -> Result<bool, RunError> {
        self.0.borrow_mut().reduce_scatter(op)
    }

    fn gather_rows(&mut self, op: SliceOp) -> Result<bool, RunError> {
        self.0.borrow_mut().gather_rows(op)
    }

    fn capturable(&self) -> bool {
        self.0.borrow().capturable()
    }

    fn pause(&mut self) -> Result<(), RunError> {
        self.0.borrow_mut().pause()
    }

    fn check(&mut self) -> Result<(), RunError> {
        self.0.borrow_mut().check()
    }

    fn timing(&mut self, on: bool) {
        self.0.borrow_mut().timing(on);
    }

    fn spent(&mut self) -> Result<Option<[f64; 2]>, RunError> {
        self.0.borrow_mut().spent()
    }
}

macro_rules! spec_entry {
    (
        $ty:ty,
        $policy:ty,
        $field:ident $(=> $setter:ident)?,
        |$this:ident, $target:ident, $req:ident, $p:ident, $emit:ident| $body:expr
    ) => {
        impl<'a> $ty {
            $(
                /// Configures adaptive or truncated draft length selection.
                pub fn $setter(mut self, $field: $policy) -> Self {
                    self.$field = $field;
                    self
                }
            )?

            /// Sets the maximum prompt rows per prefill step.
            pub fn with_prefill_chunk(mut self, rows: usize) -> Self {
                self.prefill_chunk = Some(rows.max(1));
                self
            }

            /// Starts or flushes dynamic profiling on the target engine.
            pub fn settle(&mut self) -> Result<(), tessera_engine_hooks::Error> {
                self.target.settle()
            }

            /// Follows rank 0's speculative requests until dismissed.
            pub fn follow(&mut self) -> Result<(), tessera_engine_hooks::Error> {
                let $this = self;
                $crate::spec_loop::follow_loop(
                    $this.target,
                    <$policy>::decode,
                    |$target, $req, $p| {
                        let $emit: &mut dyn FnMut(tessera_engine_hooks::Event) -> bool =
                            &mut |_| true;
                        $body?;
                        Ok(())
                    },
                )
            }

            /// Greedy speculative decoding matching target output token-for-token.
            pub fn generate(
                &mut self,
                request: tessera_engine_hooks::Request,
                emit: &mut dyn FnMut(tessera_engine_hooks::Event) -> bool,
            ) -> Result<$crate::SpecStats, tessera_engine_hooks::Error> {
                let $this = self;
                let $p = $this.$field.fresh();
                let mut $req = $crate::spec_loop::SpecReq {
                    request,
                    chunk: $this.prefill_chunk,
                };
                $this.target.settle()?;
                if !$crate::spec_loop::start_req($this.target, &mut $req, emit, |w| $p.encode(w))? {
                    $this.target.settle()?;
                    return Ok($crate::SpecStats::default());
                }
                let ($target, $emit) = (&mut *$this.target, emit);
                let stats = $body;
                $target.clear_slot_visual_local(0);
                $target.settle()?;
                stats
            }
        }
    };
}
pub(crate) use spec_entry;

/// Request context for DFlash skip-drafting and split timing.
pub(crate) struct DFlashCtx {
    dims: [usize; 5],
    pub(crate) timing: DFlashTiming,
}

impl DFlashCtx {
    pub(crate) fn new(t: &dyn Hooks, dr: &Drafter, policy: &SpecLen, req: &Request) -> Self {
        let drop = dr
            .sliding_window()
            .map_or(0, |w| req.tokens.len().saturating_sub(w));
        let dims = [dr.block(), dr.tap_width(), t.context(), dr.context(), drop];
        Self {
            dims,
            timing: DFlashTiming::new(t.rank(), req.guide.is_some(), policy),
        }
    }

    pub(crate) fn on_chunk(
        &self,
        dr: &mut Drafter,
        pos: usize,
        prompt: &[u32],
        len: usize,
        taps: TapsBuf,
    ) -> Result<(), Error> {
        let [block, tap_w, _, d_ctx, drop] = self.dims;
        let end = pos + len;
        if end > drop && (prompt.len() - drop) + block <= d_ctx {
            let skip = drop.saturating_sub(pos);
            let (in_t, w) = (taps.as_in_from(skip, tap_w), dr.draft_wants());
            dr.run_taps(0, prompt[end], end - drop, pos + skip - drop, in_t, w)?;
        }
        Ok(())
    }

    pub(crate) fn init(&self, pos: usize, taps: TapsBuf, spec: SpecLen) -> DFlashState {
        let skip = self.dims[4].saturating_sub(pos);
        DFlashState::new(pos + skip - self.dims[4], skip, taps, spec)
    }

    pub(crate) fn draft(
        &self,
        t: &dyn Hooks,
        dr: &mut Drafter,
        st: &mut DFlashState,
        (start, anchor, rem): (usize, u32, usize),
    ) -> Result<Option<Vec<u32>>, Error> {
        let [block, tap_w, max_ctx, d_ctx, drop] = self.dims;
        let (d_start, w) = (start - drop, dr.draft_wants());
        let fits = start + block <= max_ctx && d_start + block <= d_ctx;
        if rem == 0 {
            if d_start > st.taps.ctx_pos() && fits {
                let _ = st.taps.flush_with(t.runner(), tap_w, d_start, |c, x| {
                    dr.run_taps(0, anchor, d_start, c, x, w)
                })?;
            } else if !fits {
                st.taps.clear();
            }
            (st.last_lp, st.last_action) = (None, DraftAction::Skip);
            return Ok(None);
        }
        let avail = dr
            .draft_k()
            .min(rem.saturating_sub(1))
            .min(max_ctx.saturating_sub(start + 1));
        if st
            .prepare_draft(t.runner(), tap_w, fits, rem, avail)?
            .is_none()
        {
            return Ok(None);
        }
        let t0 = Instant::now();
        let (out, flushed) = st.taps.flush_with(t.runner(), tap_w, d_start, |c, x| {
            dr.run_taps(0, anchor, d_start, c, x, w)
        })?;
        let (drafts, lp) = dr.read_draft(&out)?;
        if flushed <= block {
            self.timing
                .observe_draft(&mut st.spec, t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(st.pick_draft(drafts, lp, avail))
    }

    pub(crate) fn advance(
        &self,
        t: &mut dyn Hooks,
        dr: &Drafter,
        st: &mut DFlashState,
        (start, acc, commit, v_ms): (usize, (usize, usize), usize, f64),
        taps: TapsBuf,
        stats: &mut SpecStats,
    ) -> Result<(), Error> {
        let [block, tap_w, max_ctx, d_ctx, drop] = self.dims;
        let next = start + commit;
        let avail = dr.draft_k().min(max_ctx.saturating_sub(next + 1));
        let fits = next + block <= max_ctx && next.saturating_sub(drop) + block <= d_ctx;
        st.advance(
            t,
            &self.timing,
            tap_w,
            acc,
            commit,
            v_ms,
            avail,
            fits,
            taps,
            stats,
        )
    }
}
