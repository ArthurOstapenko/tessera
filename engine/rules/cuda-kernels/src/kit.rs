//! Helpers the kernel rule files share.

use tessera_graph::{DimName, Op, View};
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{T, Term, Tree};

/// Whether a plain float form is BF16.
pub(crate) fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

pub(crate) fn flag_bf16(flags: u8, bit: u8) -> bool {
    (flags & (1 << bit)) != 0
}

pub(crate) fn flag_bytes(flags: u8, bit: u8, elems: usize) -> f64 {
    (if flag_bf16(flags, bit) { 2 } else { 4 } * elems) as f64
}

/// Peels unshared reshapes off `t`.
pub(crate) fn strip_reshapes(tree: &Tree, mut t: T) -> T {
    while !tree.root(t) && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        t = tree.node(t).args[0];
    }
    t
}

/// The plan target for `rows` on the tree's chip.
pub(crate) fn target<'a>(tree: &'a Tree<'_>, rows: usize) -> Target<'a> {
    Target {
        rows: rows as u64,
        chip: &tree.chip,
    }
}

/// Knob target resolved against plan `Rows`, falling back to `fallback`.
pub(crate) fn plan_target<'a>(tree: &'a Tree<'_>, fallback: usize) -> Target<'a> {
    Target {
        rows: tree.size(DimName::Rows).unwrap_or(fallback as u64),
        chip: &tree.chip,
    }
}

/// A matmul of rows `x` by a BF16 leaf weight.
pub(crate) struct LeafMm {
    pub x: T,
    pub w: T,
    pub rows: usize,
    pub n: usize,
    pub k: usize,
    pub x_bf16: bool,
}

/// Matches matmul `mat` under `at` within `limits(n, k)`.
pub(crate) fn leaf_mm(
    tree: &Tree,
    mat: T,
    at: T,
    limits: impl Fn(usize, usize) -> bool,
) -> Option<LeafMm> {
    let node = tree.node(mat);
    let (x, w) = (node.args[0], node.args[1]);
    if !tree.leaf(w) || tree.node(w).form.name() != BF16_FORM.name() {
        return None;
    }
    let x_bf16 = form_bf16(tree.node(x).form)?;
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if !limits(n, k) {
        return None;
    }
    if tree.node(x).shape.last() != Some(&k) || tree.node(at).shape.last() != Some(&n) {
        return None;
    }
    let total_x = tree.elements(x);
    if total_x == 0 || !total_x.is_multiple_of(k) {
        return None;
    }
    let rows = total_x / k;
    Some(LeafMm {
        x,
        w,
        rows,
        n,
        k,
        x_bf16,
    })
}

/// Declares a kernel file's base values, module and rule.
macro_rules! kernel_file {
    (
        file = $file:literal,
        rule = $rule:literal,
        check = $check:ident,
        concrete {
            $($name:ident : $define:ident = $value:expr $(, knob $lo:literal..=$hi:literal)?;)*
        }
        $(optional {
            $($oname:ident : $odefine:ident = $ovalue:expr, knob $olo:literal..=$ohi:literal, unset;)*
        })?
    ) => {
        mod base {
            use tessera_lower::{Draft, T, Tree};

            tessera_lower::kernel_base! {
                abstract {}
                concrete {
                    $($name: $define = $value $(, knob $lo..=$hi)?;)*
                    $($($oname: $odefine = $ovalue, knob $olo..=$ohi, unset;)*)?
                }
            }

            const fn required(_: &Port) -> &'static [&'static str] {
                &[$(stringify!($name)),*]
            }

            pub fn check(
                tree: &Tree,
                at: T,
                port: &'static Port,
            ) -> Option<Result<Vec<Draft>, String>> {
                super::$check(tree, at, port)
            }
        }

        tessera_lower::kernel_module! {
            file = $file,
            base = base,
            rule = $rule,
        }
    };
}

pub(crate) use kernel_file;
