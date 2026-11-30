//! Native ROCm wave32 vectorized argmax rule for f32 and bf16.

use std::sync::OnceLock;
use tessera_device::{Backend, flatten_for, needs, rocm_rule};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Draft, GUESS, Kernel, Launch, Load, Read, Shape, Source, Step, T, Tree, load_key, sites,
};

const KERNEL: &str = include_str!("argmax.cu");
const THREADS: usize = 256;
const SMEM: usize = 64;
const SPLIT_MIN_WIDTH: usize = 8192;

pub fn rocm_argmax_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "argmax.kernel", KERNEL))
}

/// The logits form of an argmax kernel.
trait Typed {
    fn bf16(&self) -> bool;

    /// Bytes per logit.
    fn elem(&self) -> usize {
        if self.bf16() { 2 } else { 4 }
    }

    /// Logits one block reads per trip.
    fn stride(&self) -> usize {
        THREADS * 16 / self.elem()
    }
}

fn accepts_in<K: Typed>(k: &K, input: usize, form: &dyn Stored) -> bool {
    let want = match (input, k.bf16()) {
        (0, true) => BF16_FORM.name(),
        (0, false) => F32_FORM.name(),
        _ => "u32",
    };
    form.name() == want
}

fn grid(s: &Step, counts: &[usize], across: usize, down: usize) -> Vec<Launch> {
    let shape = Shape::Grid {
        across,
        down,
        threads: THREADS,
    };
    vec![Launch::plain(s, counts, shape)]
}

pub(crate) fn u32_out<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn grid_load(groups: usize, trips: usize, read_bytes: usize, write_bytes: usize) -> Option<Load> {
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: trips as f64,
        reads: vec![read_bytes as f64],
        written: write_bytes as f64,
        flight: THREADS as f64,
        group_bytes: SMEM as f64,
        ..Load::default()
    })
}

/// Declares one argmax kernel with the shared needs and forms.
macro_rules! argmax_kernel {
    ($(#[$doc:meta])* $name:ident, $entry:literal, [$($size:ident),*], $wa:ident * $wb:ident,
     $launches:ident, $load:ident, ($($field:ident),*)) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Kernel)]
        #[launch(
            name = $entry,
            sizes = [$(self.$size),*],
            work = self.$wa * self.$wb,
            guess = GUESS * 0.25,
            needs = needs(Backend::Rocm, SMEM, THREADS),
            accepts = accepts_in,
            emits = u32_out,
            source = Source::rocm(rocm_argmax_source(), $entry),
            launches = $launches,
            load = $load,
            load_key = load_key(($(self.$size,)* self.bf16)),
        )]
        struct $name {
            $($field: usize,)*
            bf16: bool,
        }

        impl Typed for $name {
            fn bf16(&self) -> bool {
                self.bf16
            }
        }
    };
}

argmax_kernel!(
    /// Single-launch vectorized ROCm argmax, one block per row.
    ArgmaxRow, "rocm_argmax_row", [rows, width], rows * width,
    row_launches, row_load, (rows, width, first, whole)
);

fn row_launches(k: &ArgmaxRow, s: &Step) -> Vec<Launch> {
    let counts = [k.rows, k.width, k.first, k.whole, usize::from(k.bf16)];
    grid(s, &counts, k.rows, 1)
}

fn row_load(k: &ArgmaxRow, _: usize) -> Option<Load> {
    let read = k.elem() * k.rows * k.width;
    grid_load(k.rows, k.width.div_ceil(k.stride()), read, 4 * k.rows)
}

argmax_kernel!(
    /// Stage 1 vectorized split-width argmax across chunk peaks.
    ArgmaxPart, "rocm_argmax_part", [rows, width, parts], rows * width,
    part_launches, part_load, (rows, width, parts)
);

fn part_launches(k: &ArgmaxPart, s: &Step) -> Vec<Launch> {
    let counts = [k.rows, k.width, k.parts, usize::from(k.bf16)];
    grid(s, &counts, k.parts, k.rows)
}

fn part_load(k: &ArgmaxPart, _: usize) -> Option<Load> {
    let (blocks, read) = (k.rows * k.parts, k.elem() * k.rows * k.width);
    let chunk = k.width.div_ceil(k.parts).div_ceil(k.stride());
    grid_load(blocks, chunk, read, 4 * blocks)
}

argmax_kernel!(
    /// Stage 2 argmax reduction across split-width chunk peaks.
    ArgmaxFin, "rocm_argmax_fin", [rows, width, parts], rows * parts,
    fin_launches, fin_load, (rows, width, parts, first, whole)
);

fn fin_launches(k: &ArgmaxFin, s: &Step) -> Vec<Launch> {
    let flag = usize::from(k.bf16);
    let counts = [k.rows, k.width, k.parts, k.first, k.whole, flag];
    grid(s, &counts, k.rows, 1)
}

fn fin_load(k: &ArgmaxFin, _: usize) -> Option<Load> {
    let read = (4 + k.elem()) * k.rows * k.parts;
    grid_load(k.rows, k.parts.div_ceil(THREADS), read, 4 * k.rows)
}

fn check_argmax(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let sites::Top {
        x,
        rows,
        width,
        k,
        first,
        whole,
    } = tree.site(at)?;
    if k != 1 || rows == 0 || width == 0 {
        return None;
    }
    let form = tree.node(x).form.name();
    let bf16 = if form == F32_FORM.name() {
        false
    } else if form == BF16_FORM.name() {
        true
    } else {
        return Some(Err(format!("rocm_argmax unsupported form {form}")));
    };
    if rows < 32 && width > SPLIT_MIN_WIDTH {
        let parts = (80 / rows).clamp(2, width.div_ceil(1024)).min(64);
        return Some(Ok(vec![
            Draft::new(
                ArgmaxPart {
                    rows,
                    width,
                    parts,
                    bf16,
                },
                [x],
                rows * parts,
            ),
            Draft::new(
                ArgmaxFin {
                    rows,
                    width,
                    parts,
                    first,
                    whole,
                    bf16,
                },
                [Read::Node(x), Read::Draft(0)],
                rows,
            ),
        ]));
    }
    Some(Ok(vec![Draft::new(
        ArgmaxRow {
            rows,
            width,
            first,
            whole,
            bf16,
        },
        [x],
        rows,
    )]))
}

rocm_rule!("rocm_argmax", check = check_argmax);
