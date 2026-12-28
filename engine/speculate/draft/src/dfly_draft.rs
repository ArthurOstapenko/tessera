//! Hy4-flash built-in DFly2 / DFly v2.1 speculative drafter.

use crate::launch::sync_prep;
use crate::speculate::{DraftCore, draft_methods};
use tessera_engine_comm::Transport;
use tessera_engine_hooks::gumbel::conf_lps;
use tessera_engine_hooks::{Error, Hooks, Lanes, Place, open_rank};
use tessera_graph::{DimName, Graph, Role};
use tessera_lower::{Recipe, Settings, Wants, Weight};
use tessera_models::hy4::dfly;
use tessera_run::{Run, open};
use tessera_speculate_core::dfly::{DflyBatchArgs, DflySeq, pack_step_batch};

const BLOCK_DIM: DimName = DimName::named("Block");
const CTX_KV_DIM: DimName = DimName::named("CtxKv");

/// Validated DFly2 / DFly v2.1 graph dimensions extracted at open time.
struct DflyDims {
    block: usize,
    draft_k: usize,
    has_conf: bool,
    kv_width: usize,
    hidden: usize,
}

/// Shards (when placed) and validates DFly stepper dimensions.
fn prepare_graph(
    graph: Graph,
    context: usize,
    recipe: &Recipe,
    place: Option<&Place>,
) -> Result<(Graph, DflyDims), Error> {
    if context < 2 {
        return Err(Error::Rows);
    }
    let graph = match place {
        Some(place) => {
            let shares = recipe.pins.shares(&graph);
            let sharded = dfly::shard(&graph, &place.parts, &shares, place.moe)?;
            place.log_whole(&graph, "dfly ", &sharded.whole);
            place.resolve(sharded.graph, &recipe.sums)
        }
        None => graph,
    };
    let dim = |name| {
        graph
            .dims
            .iter()
            .find(|d| d.name == name)
            .map_or(0, |d| d.size.max() as usize)
    };
    let block = dim(BLOCK_DIM);
    let kv_width = dim(CTX_KV_DIM);
    let hidden = dim(DimName::Hidden);
    let outputs = graph
        .entries
        .first()
        .map(|e| e.outputs.as_slice())
        .unwrap_or(&[]);
    let draft_k = outputs.iter().filter(|o| o.role == Role::Tokens).count();
    let has_conf = outputs.iter().any(|o| o.role == Role::Taps);
    if block == 0 || draft_k == 0 || draft_k > block || kv_width == 0 || hidden == 0 {
        return Err(Error::Rows);
    }
    let dims = DflyDims {
        block,
        draft_k,
        has_conf,
        kv_width,
        hidden,
    };
    Ok((graph, dims))
}

/// Runs Hy4-flash's 5-layer DFly2 / DFly v2.1 drafter with kept KV.
pub struct DflyDrafter {
    pub core: DraftCore,
    block: usize,
    draft_k: usize,
    has_conf: bool,
    pub mask_token: u32,
    kv_width: usize,
    hidden: usize,
}

draft_methods!(DflyDrafter, solo);

impl DflyDrafter {
    /// Opens a single-rank Hy4 DFly stepper graph.
    pub fn open(
        graph: Graph,
        context: usize,
        mask_token: u32,
        recipe: &Recipe,
        settings: &Settings,
    ) -> Result<Self, Error> {
        Self::build(graph, context, mask_token, (recipe, settings), None, |p| {
            Ok(open(p, settings)?)
        })
    }

    /// Opens one rank of a TP-sharded Hy4 DFly stepper graph.
    pub fn open_ranked<T: Transport + 'static>(
        graph: Graph,
        context: usize,
        mask_token: u32,
        opts: (&Recipe, &Settings),
        mut place: Place,
        sums: T,
    ) -> Result<Self, Error> {
        place.rank = sums.rank();
        let grid = place.grid.take();
        place.settle(grid.as_deref(), &opts.0.pins);
        let [run_sums, mut gate] = crate::Drafter::share_transport(Box::new(sums));
        let res = Self::build(graph, context, mask_token, opts, Some(&place), |p| {
            open_rank(p, opts.1, run_sums, grid)
        });
        crate::launch::agree_open_rank(Some(&mut gate), res, Self::open_sig)
    }

    pub(crate) fn open_sig(&self) -> (&DraftCore, [u64; 4]) {
        let shape =
            ((self.block as u64) << 32) | ((self.draft_k as u64) << 1) | u64::from(self.has_conf);
        (
            &self.core,
            [
                shape,
                self.kv_width as u64,
                self.hidden as u64,
                self.mask_token as u64,
            ],
        )
    }

    /// Maps slot zero linearly and agrees solo context and config.
    pub fn map_solo_cap(
        &mut self,
        target: &mut dyn Hooks,
        limit: usize,
        bad: bool,
    ) -> Result<usize, Error> {
        let sig = self.open_sig().1;
        self.core.map_solo_cap(target, limit, bad, &sig)
    }

    fn build(
        graph: Graph,
        context: usize,
        mask_token: u32,
        (recipe, settings): (&Recipe, &Settings),
        place: Option<&Place>,
        make: impl FnOnce(tessera_lower::Plan) -> Result<Box<dyn Run>, Error>,
    ) -> Result<Self, Error> {
        tessera_run::configure(settings);
        let (graph, dims) = prepare_graph(graph, context, recipe, place)?;
        let wants = if dims.has_conf {
            Wants::roles(&graph, 0, &[Role::Tokens, Role::Taps])
        } else {
            Wants::roles(&graph, 0, &[Role::Tokens])
        };
        let core = DraftCore::open(
            graph, context, 1, wants, recipe, settings, place, "dfly", make,
        )?;
        Ok(Self {
            core,
            block: dims.block,
            draft_k: dims.draft_k,
            has_conf: dims.has_conf,
            mask_token,
            kv_width: dims.kv_width,
            hidden: dims.hidden,
        })
    }

    pub fn lanes(&self) -> Option<&Lanes> {
        self.core.lanes.as_ref()
    }

    pub fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        self.core.lanes.as_mut()
    }

    pub fn min_pool_pages(&self) -> usize {
        self.core.min_pool_pages
    }

    pub fn max_pool_pages(&self) -> usize {
        self.core.max_pool_pages
    }

    pub fn resize_kv_pool(&mut self, target: usize) -> Result<usize, Error> {
        self.core.resize_kv_pool(target)
    }

    pub fn copy_kept_pages(
        &mut self,
        page: usize,
        copies: &[tessera_kv::PageCopy],
    ) -> Result<(), Error> {
        self.core
            .runner
            .copy_kept_pages(page, copies, None)?
            .then_some(())
            .ok_or(Error::RowPlace)
    }

    pub fn draft_wants(&self) -> Wants {
        if self.has_conf {
            Wants::roles(&self.core.graph, 0, &[Role::Tokens, Role::Taps])
        } else {
            Wants::roles(&self.core.graph, 0, &[Role::Tokens])
        }
    }

    /// Peak bytes this DFly drafter needs across launches.
    pub fn peak_bytes(&self, max_prefill: Option<usize>) -> u64 {
        self.core
            .peak_bytes(self.draft_wants(), self.block, max_prefill)
    }

    /// Mask token id used to pad DFly draft blocks.
    pub fn mask_token(&self) -> u32 {
        self.mask_token
    }

    /// Query tokens per sequence (`draft_k` or `draft_k + 1`).
    pub fn block(&self) -> usize {
        self.block
    }

    /// Draft tokens produced per DFly launch.
    pub fn draft_k(&self) -> usize {
        self.draft_k
    }

    /// Whether the drafter emits per-slot acceptance confidence scores.
    pub fn has_conf(&self) -> bool {
        self.has_conf
    }

    /// KV tap width sliced out of target taps.
    pub fn kv_width(&self) -> usize {
        self.kv_width
    }

    /// Expected target tap width (`kv_width + hidden`).
    pub fn tap_width(&self) -> usize {
        self.kv_width + self.hidden
    }

    /// Ring capacity when every DFly cache uses a ring.
    pub fn ring_cap(&self) -> Option<usize> {
        let (g, knobs) = (&self.core.graph, &self.core.device.knobs);
        if g.kept.is_empty() {
            return None;
        }
        (0..g.kept.len()).try_fold(0usize, |cap, i| {
            tessera_lower::sliding_ring_with(g, i as u32, knobs).map(|r| cap.max(r))
        })
    }

    /// Attention window when every DFly cache uses a ring.
    pub fn ring_window(&self) -> Option<usize> {
        let cap = self.ring_cap()?;
        let core = &self.core;
        let slack = tessera_lower::sliding_ring_slack_with(&core.graph, &core.device.knobs);
        Some(cap.saturating_sub(slack))
    }

    /// Runs one DFly batch step, voting on prep when ranked.
    pub fn step_batch_synced(
        &mut self,
        target: &mut dyn Hooks,
        seqs: &[DflySeq<'_>],
        wants: Wants,
        wait: bool,
    ) -> Result<crate::DraftBatch, Error> {
        let packed = pack_step_batch(DflyBatchArgs {
            slots: self.core.slots,
            context: self.core.effective_ctx(),
            block: self.block,
            mask_token: self.mask_token,
            kv_width: self.kv_width,
            hidden: self.hidden,
            seqs,
        });
        let packed = sync_prep(&mut Some(&mut *target), packed)?;
        let outs = self.core.exec_tap_synced(
            Some(&mut *target),
            &packed.feeds,
            &packed.copies,
            &packed.sizes,
            wants,
            wait,
        )?;
        let n = seqs.len();
        let want_roles: Vec<Role> = self
            .core
            .graph
            .entries
            .first()
            .map(|e| {
                e.outputs
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| wants.has(i))
                    .map(|(_, o)| o.role)
                    .collect()
            })
            .unwrap_or_default();
        let read = (|| -> Result<crate::DraftBatch, Error> {
            let mut per_seq = vec![Vec::with_capacity(self.draft_k); n];
            let mut probs: Option<Vec<f32>> = None;
            for (&s, role) in outs.iter().zip(want_roles) {
                match role {
                    Role::Tokens => {
                        let ids = self.core.runner.ids(s)?;
                        if ids.len() < n {
                            return Err(Error::Rows);
                        }
                        for (b, row) in per_seq.iter_mut().enumerate() {
                            row.push(ids[b]);
                        }
                    }
                    Role::Taps => {
                        let raw = self.core.runner.read(s)?;
                        let f = raw.floats().map_err(tessera_run::Error::from)?;
                        if f.len() < n * self.draft_k {
                            return Err(Error::Rows);
                        }
                        probs = Some(f[..n * self.draft_k].to_vec());
                    }
                    _ => {}
                }
            }
            Ok(per_seq
                .into_iter()
                .enumerate()
                .map(|(i, ids)| (ids, conf_lps(probs.as_deref(), i, self.draft_k)))
                .collect())
        })();
        sync_prep(&mut Some(&mut *target), read)
    }
}
