//! Attention rules for the CPU and GPU. Linking registers them.

mod attend;
mod conv;
mod cpu;
mod cuda_conv;
mod delta;
mod dflash_conv;
pub mod flash;
mod flash_rows;
mod group_index;
pub mod hand;
#[cfg(test)]
mod hand_test;
pub mod indexer;
mod join_rope;
mod kv_norm_scatter;
mod kv_prep;
pub mod listed;
mod packed;
mod qsa;
mod slots;

use tessera_lower::form::Load as Stored;
use tessera_lower::kernels::Map;
use tessera_lower::{Draft, T, Tree, sites};

/// Checks a two-float-input kernel's accepted input forms.
pub(crate) fn pair_accepts(forms: [&dyn Stored; 2], input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == forms[0].name(),
        1 => form.name() == forms[1].name(),
        _ => !form.narrow(),
    }
}

/// A listed site with all keys present, and its picks.
fn fixed_list(tree: &Tree, (site, ids): (sites::Attend, T)) -> Option<(sites::Attend, T, usize)> {
    if site.sizes.keys.runtime() {
        return None;
    }
    Some((site, ids, *tree.node(ids).shape.last()?))
}

/// GPU whole sequences: scaled queries and the output length.
fn scaled(site: &sites::Attend) -> Option<(Draft, usize)> {
    let a = &site.sizes;
    // Sequences would sit at moving offsets as the keys grow.
    if a.keys.runtime() && a.seqs > 1 {
        return None;
    }
    let out = a.seqs * site.out();
    let scale = Map::scaled(site.scale, site.q_form);
    Some((Draft::new(scale, [site.q], out), out))
}
