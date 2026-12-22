//! Two bits per scale operand, in kernel argument order.
use tessera_lower::{T, Tree, form::Load as Stored, prefixed};

#[derive(Clone, Copy, Debug, Hash)]
pub(crate) struct Scales(u8);

impl Scales {
    pub(crate) fn of(tree: &Tree, reads: &[T]) -> Option<Self> {
        let mut modes = 0;
        for (i, &t) in reads.iter().enumerate() {
            let mode = match tree.node(t).form.name() {
                "f32" => 0,
                "f16" => 1,
                "b128_f16" => 2,
                _ => return None,
            };
            modes |= mode << (2 * i);
        }
        Some(Self(modes))
    }

    pub(crate) fn accepts(self, i: usize, form: &dyn Stored) -> bool {
        form.name() == ["f32", "f16", "b128_f16"][usize::from((self.0 >> (2 * i)) & 3)]
    }

    pub(crate) fn bytes(self, i: usize, len: usize) -> f64 {
        let width = [4.0, 2.0, 2.0 / 128.0][usize::from((self.0 >> (2 * i)) & 3)];
        width * len as f64
    }

    pub(crate) fn entry(self, base: &'static str) -> &'static str {
        if self.0 == 0 {
            base
        } else {
            prefixed(&format!("r2s{}_", self.0), base)
        }
    }

    pub(crate) fn def(self) -> Option<(&'static str, usize)> {
        (self.0 != 0).then_some(("R2_SCALES", self.0.into()))
    }
}
