//! CUDA Blackwell rule for DeepSeek-V4.1 sparse indexing and kept-cache helpers.

use tessera_graph::Op;
use tessera_lower::form::{Load as Stored, kv_read};
use tessera_lower::kept::Layout;
use tessera_lower::{Read, T, Term, Tree};

pub fn fmt_code(name: &str) -> Option<u8> {
    match name {
        "f32" => Some(0),
        "bf16" => Some(1),
        "fp8" => Some(2),
        "nvfp4_g16" => Some(4),
        _ => None,
    }
}

pub struct KeptCache {
    pub layout: &'static dyn Layout,
    pub context: usize,
    pub sparse: bool,
    pub read: Read,
    pub dep: Option<Read>,
    pub form: &'static dyn Stored,
}

pub fn resolve_cache(tree: &Tree, id: T) -> Option<KeptCache> {
    let node = tree.node(id);
    let (ki, read, dep, form) = match node.term {
        Term::Op(Op::Append(ki)) => (ki, Read::Node(id), None, kv_read(node.form)),
        Term::Op(Op::CacheComp(c)) => (
            c.kept,
            Read::Kept(c.kept),
            Some(Read::Node(id)),
            kv_read(tree.kept_row_form(c.kept)),
        ),
        _ => return None,
    };
    let (_, layout, context) = tree.kept_layout(ki)?;
    Some(KeptCache {
        layout,
        context,
        sparse: tree.is_sparse_kept(ki),
        read,
        dep,
        form,
    })
}

mod index;
mod prune;
