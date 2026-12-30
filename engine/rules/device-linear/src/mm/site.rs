//! A matched small-batch matmul site and its drafts.

use super::mx8::{self, MxIo, Mxfp8Reduce};
use super::reduce::FastMmReduce;
use super::{FastMm, MmKind, tune};
use tessera_linear::io::RocmSource;
use tessera_linear::{Epi, MmDims};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Read, T, Tree};

pub(crate) struct MmSite {
    pub(super) x: T,
    pub(super) w: T,
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) ks: usize,
    pub(super) kind: MmKind,
    pub(super) min_blocks: Option<u32>,
    pub(super) prep_min_blocks: Option<u32>,
    pub(super) reduce_min_blocks: Option<u32>,
    pub(super) evict: Option<u32>,
    pub(super) rms_eps: Option<f32>,
    pub(super) x_bf16: bool,
    pub(super) x_f16: bool,
    pub(super) x_mx8: bool,
    pub(super) w8a16: bool,
    pub(super) i4_n64: bool,
    pub(super) form: &'static dyn Stored,
    /// Convert f32 input to BF16 once before an MXINT8 tile.
    pub(super) x_pairs: bool,
    pub(super) exact_f32_x: bool,
    pub(super) sliced_exact: bool,
}

impl MmDims for MmSite {
    fn dims(&self) -> (usize, usize) {
        (self.m, self.n)
    }
}

impl MmSite {
    pub(super) fn is_lossy_on_exact(&self, chip: &str) -> bool {
        self.sliced_exact
            && ((self.kind.in_bf16_mm() && !self.x_bf16 && !self.x_f16)
                || (matches!(self.form.name(), "mxfp8" | "mxfp8p")
                    && !self.x_mx8
                    && tessera_device::sm_arch(chip).is_some_and(|v| v >= 120)
                    && (!self.kind.is_mx_small() || !self.w8a16)))
    }

    pub(super) fn rebind(&mut self, tree: &Tree, kind: MmKind, ks: usize) {
        let target = crate::plan_target(tree, self.m);
        (self.kind, self.ks) = (kind, ks);
        self.w8a16 =
            kind.is_mx_small() && (self.exact_f32_x || tune::mx_w8a16(&tree.knobs, target, self.m));
        self.min_blocks = kind.min_blocks(&tree.knobs, target);
        self.reduce_min_blocks = kind.reduce_min_blocks(&tree.knobs, target);
        self.evict = kind.evict(&tree.knobs, target);
        self.i4_n64 = super::use_i4_n64(tree, target, self.form, kind, self.n);
    }

    pub(super) fn reduce_draft(&self, prev: usize, epi: Epi) -> Draft {
        let reads = [Read::Draft(prev)]
            .into_iter()
            .chain(epi.other.map(Read::Node))
            .chain(epi.bias2.map(Read::Node));
        if epi.y_mx8 || epi.o_mx8 {
            let red = Mxfp8Reduce {
                m: self.m,
                n: self.n,
                ks: self.ks,
                mode: epi.mode,
                min_blocks: self.reduce_min_blocks,
                evict: self.evict,
                y_io: MxIo::from_flags(epi.y_bf16, epi.y_mx8),
                o_io: MxIo::from_flags(epi.o_bf16, epi.o_mx8),
            };
            return Draft::new(red, reads, self.m * self.n);
        }
        let red = FastMmReduce {
            m: self.m,
            n: self.n,
            ks: self.ks,
            mode: epi.mode,
            rocm: RocmSource(None),
            min_blocks: self.reduce_min_blocks,
            y_bf16: epi.y_bf16,
            o_bf16: epi.o_bf16,
        };
        Draft::new(red, reads, self.m * self.n)
    }

    pub(super) fn draft(self, epi: Epi) -> Vec<Draft> {
        let ks = if self.kind.is_split() { self.ks } else { 1 };
        let fused = self.kind.is_fused_split();
        let direct = ks == 1 || fused;
        let mm = FastMm {
            m: self.m,
            n: self.n,
            k: self.k,
            ks,
            mode: if direct { epi.mode } else { 0 },
            min_blocks: self.min_blocks,
            evict: self.evict,
            kind: self.kind,
            rms_eps: self.rms_eps,
            x_bf16: self.x_bf16,
            y_bf16: direct && epi.y_bf16,
            o_bf16: direct && epi.o_bf16,
            f16_io: [self.x_f16, direct && epi.y_f16, direct && epi.o_f16],
            w8a16: self.w8a16,
            i4_n64: self.i4_n64,
            form: self.form,
            x_pairs: self.x_pairs,
        };
        let len = self.m * self.k;
        let mut out: Vec<Draft> = match self.x_pairs {
            true => vec![Draft::new(mx8::XBf16 { len }, [self.x], len / 2)],
            false => Vec::new(),
        };
        let x = out.first().map_or(Read::Node(self.x), |_| Read::Draft(0));
        if !direct {
            out.push(Draft::new(
                mm,
                [x, Read::Node(self.w)],
                ks * self.m * self.n,
            ));
            out.push(self.reduce_draft(out.len() - 1, epi));
            return out;
        }
        let reads = [x, Read::Node(self.w)]
            .into_iter()
            .chain(epi.other.map(Read::Node))
            .chain(epi.bias2.map(Read::Node));
        let mut d = Draft::new(mm, reads, self.m * self.n);
        if fused {
            let (_, down) = self.kind.grid(self.m, self.n, self.k, ks, self.i4_n64);
            d = d
                .scratch(ks * self.m * self.n)
                .counters((self.n / 16) * down);
        }
        out.push(d);
        out
    }
}
