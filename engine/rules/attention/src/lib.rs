//! Attention rules for the CPU and GPU. Linking registers them.

mod attend;
mod conv;
mod cpu;
mod delta;
mod dflash_conv;
mod flash;
mod flash_rows;
#[cfg(test)]
mod flash_test;
mod group_index;
pub mod group_plan;
pub mod hand;
#[cfg(test)]
mod hand_test;
mod indexer;
mod join_rope;
mod kv_prep;
pub mod listed;
mod packed;
pub mod qsa;
mod slots;

use tessera_graph::{Mask, Op};
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::{Dense, Layout};
use tessera_lower::kernels::Map;
pub(crate) use tessera_lower::plan_target;
use tessera_lower::{Arg, Draft, T, Term, Tree, sites};

/// The scalars of `kept` over `seqs` and `context`, as counts.
pub(crate) fn kept_args(
    kept: &dyn Layout,
    seqs: usize,
    context: usize,
) -> impl Iterator<Item = Arg> {
    let values = kept.values(seqs, context);
    values.into_iter().map(|v| Arg::count(v as usize))
}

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

/// Matched ragged f32-query attention site.
#[derive(Clone, Copy, Debug)]
pub struct RaggedF32 {
    pub q: T,
    pub k: T,
    pub v: T,
    pub slots: T,
    pub positions: T,
    pub scale: f32,
    pub back: usize,
    pub rows: usize,
    pub heads: usize,
    pub width: usize,
    pub seqs: usize,
    pub kv_heads: usize,
    pub kv_form: &'static dyn Stored,
    pub kept: &'static dyn Layout,
    pub context: usize,
    pub slot_bias_arg: Option<usize>,
}

/// Matches a ragged f32-query attention site.
pub fn ragged_f32(
    tree: &Tree,
    at: T,
    allow_back: bool,
    allow_slot_bias: bool,
) -> Option<RaggedF32> {
    let node = tree.node(at);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    if !a.ragged
        || a.tree
        || a.picked
        || a.sinks
        || a.rel_bias
        || (!allow_slot_bias && a.slot_bias)
        || node.form.name() != "f32"
    {
        return None;
    }
    let back = match a.mask {
        Mask::Causal => u32::MAX as usize,
        Mask::Back(n) if allow_back => n.min(u32::MAX as u64) as usize,
        _ => return None,
    };
    let (q, k, v, slots, positions) = (
        node.args[0],
        node.args[1],
        node.args[2],
        node.args[3],
        node.args[4],
    );
    let kv_form = tree.node(k).form;
    if tree.node(q).form.name() != "f32" || tree.node(v).form.name() != kv_form.name() {
        return None;
    }
    let (&[rows, heads, width], &[seqs, most, kv_heads, _]) =
        (&tree.node(q).shape[..], &tree.node(k).shape[..])
    else {
        return None;
    };
    if tree.node(v).shape.last() != Some(&width) || kv_heads == 0 || !heads.is_multiple_of(kv_heads)
    {
        return None;
    }
    let (kept, context): (&'static dyn Layout, usize) =
        match (&tree.node(k).term, &tree.node(v).term) {
            (Term::Op(Op::Append(ki)), Term::Op(Op::Append(vi))) => {
                let (_, kl, kc) = tree.kept_layout(*ki)?;
                let (_, vl, vc) = tree.kept_layout(*vi)?;
                if vl != kl || vc != kc {
                    return None;
                }
                (kl, kc)
            }
            (Term::Op(Op::Append(_)), _) | (_, Term::Op(Op::Append(_))) => return None,
            _ => (&Dense, most),
        };
    Some(RaggedF32 {
        q,
        k,
        v,
        slots,
        positions,
        scale: a.scale,
        back,
        rows,
        heads,
        width,
        seqs,
        kv_heads,
        kv_form,
        kept,
        context,
        slot_bias_arg: a.slot_bias_arg(),
    })
}
