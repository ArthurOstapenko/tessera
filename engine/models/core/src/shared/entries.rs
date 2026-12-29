//! Step entries that tree-verify and KV compaction graphs open.

use super::port;
use tessera_trace::DimName::{Hidden, Rows};
use tessera_trace::{DType, EntryKind, Graph, Kept, Model, Role, Tensor, mask_port};

/// Opens a tree-verify entry with optional PLE and mask.
pub fn tree_verify_entry(
    m: &Model,
    host_embed: bool,
    masked: bool,
) -> ([Tensor; 6], Option<Tensor>, Option<Tensor>) {
    let mut ports = vec![
        port(Role::Tokens, [Rows], DType::U32),
        port(Role::Positions, [Rows], DType::U32),
        port(Role::Slots, [Rows], DType::U32),
        port(Role::RopePositions, [Rows], DType::U32),
        port(Role::TreeMeta, vec![Rows.into(), 3u64.into()], DType::U32),
        port(Role::TreeParents, [Rows], DType::U32),
    ];
    if host_embed {
        ports.push(port(Role::Ple, [Rows, Hidden], DType::F32));
    }
    if masked {
        ports.push(mask_port());
    }
    let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
    let mut next = || ins.next().unwrap();
    let base = [next(), next(), next(), next(), next(), next()];
    let ple = host_embed.then(&mut next);
    (base, ple, ins.next())
}

/// Finishes a snapshot KV compaction entry across `kept` caches.
pub fn compact_kv_entry<'a>(m: &Model, kept: impl IntoIterator<Item = &'a Kept>) -> Graph {
    let [cs, csrc, cdst] = m.entry(
        EntryKind::Step,
        [
            port(Role::Slots, [Rows], DType::U32),
            port(Role::CompactSrc, [Rows], DType::U32),
            port(Role::CompactDst, [Rows], DType::U32),
        ],
    );
    let compacts: Vec<Tensor> = kept
        .into_iter()
        .map(|k| m.compact_kept(k, &cs, &csrc, &cdst))
        .collect();
    let outs: Vec<(Role, &Tensor)> = compacts.iter().map(|t| (Role::CompactDst, t)).collect();
    m.finish_many(&outs)
}
