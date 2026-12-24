//! Shared SPMD speculative entry macro and re-exports.

pub(crate) use crate::solo::{drop_all_stages, run_dflash_req};
pub(crate) use tessera_speculate_core::follow::{FNV_SEED, fnv_u32, span};

macro_rules! spec_entry {
    (
        $ty:ty,
        $policy:ty,
        $field:ident $(=> $setter:ident)? $(, gumbel = $gumbel:ident $(, draft_temp_cap = $cap:ident $(, tree = $tree:ident)?)?)?,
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
                $crate::solo::follow_loop(
                    $this.target,
                    <$policy>::decode,
                    |$target, $req, $p| {
                        let $emit: &mut dyn FnMut(tessera_engine_hooks::Event) -> bool =
                            &mut |_| true;
                        tessera_speculate_core::follow::agree_solo_target($target)?;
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
                #[allow(unused_mut, unused_assignments)]
                let mut gumbel = false;
                #[allow(unused_mut, unused_assignments)]
                let mut draft_temp_cap = None;
                #[allow(unused_mut, unused_assignments)]
                let mut tree = None;
                $(
                    gumbel = $this.$gumbel;
                    $(
                        draft_temp_cap = $this.$cap;
                        $(tree = $this.$tree;)?
                    )?
                )?
                let mut $req = $crate::solo::SpecReq {
                    guided: request.is_guided(),
                    request,
                    chunk: $this.prefill_chunk,
                    gumbel,
                    draft_temp_cap,
                    tree,
                    residual: true,
                };
                $this.target.settle()?;
                if !$crate::solo::start_req($this.target, &mut $req, emit, |w| $p.encode(w))? {
                    $this.target.settle()?;
                    return Ok($crate::SpecStats::default());
                }
                let _guard = tessera_engine_settings::metrics::enter_request(
                    $req.request.tokens.len(),
                    $crate::is_lead($this.target),
                );
                let ($target, $emit) = (&mut *$this.target, emit);
                let stats = tessera_speculate_core::follow::agree_solo_target($target)
                    .and_then(|()| $body);
                $target.clear_slot_visual_local(0);
                if stats.is_ok() || $target.rank().is_none() {
                    $target.settle()?;
                }
                stats
            }
        }
    };
}
pub(crate) use spec_entry;
