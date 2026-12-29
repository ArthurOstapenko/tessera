//! Opt-in stacked trellis MXFP8 with strided I/O.
use crate::stacked_trellis::StackedTrellis;
use tessera_device::{Backend, form_bf16, io_defs, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T};
use tessera_mem::trellis::MUL1_F16_BOOK;

tessera_device::device_module!(
    fp8_source,
    fp8_source_with = Cuda(
        "ds41_stacked_trellis_fp8.cu",
        include_str!("stacked_trellis_fp8.cu"),
        tessera_cuda_rocm_trellis::PREFILL_HEADERS
    )
);

pub(crate) fn eligible(k: &StackedTrellis, compute: Compute, min_rows: usize) -> bool {
    compute == Compute::Bf16
        && k.turned
        && k.book == MUL1_F16_BOOK
        && k.k2 == 8
        && k.rows >= min_rows
        && k.rows.is_multiple_of(128)
        && k.ks == 1
}

fn fp8_needs(prep: bool) -> Needs {
    Needs {
        mxfp8_tile: true,
        fp16_tile: true,
        ..needs(
            Backend::Cuda,
            if prep {
                8 * 272 * 4
            } else {
                2 * 16 * 272 * 4 + 16
            },
            256,
        )
    }
}

fn source(k: &Fp8, prep: bool) -> tessera_lower::Source {
    fp8_source_with(
        if prep {
            "ds41_sttr_fp8_prep_v1"
        } else {
            "ds41_sttr_fp8_mma_v1"
        },
        io_defs(
            [
                ("PRE_ONLY_DTR_K4", 1),
                ("PRE_ONLY_DTR_GEN", 1),
                ("DTR_PRE_SWIZZLE", 8),
            ],
            k.k.x_bf16,
            k.k.y_bf16,
            false,
        ),
    )
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.prep { "ds41_stacked_trellis_fp8_prep" } else { "ds41_stacked_trellis_fp8" },
    sizes = [self.k.batches, self.k.rows, self.k.n, self.k.k],
    work = if self.prep { self.k.batches * self.k.rows * self.k.k } else { self.k.len * self.k.k },
    accepts = accepts,
    emits = if self.prep { form.name() == "f32" } else { form_bf16(form) == Some(self.k.y_bf16) },
    needs = fp8_needs(self.prep),
    order = Order::PerConfig,
    source = source(self, self.prep),
    launches = launches,
    load = load,
    unproven,
    pdl,
)]
struct Fp8 {
    k: StackedTrellis,
    prep: bool,
}

fn accepts(p: &Fp8, i: usize, form: &dyn Stored) -> bool {
    if p.prep {
        match i {
            0 => form_bf16(form) == Some(p.k.x_bf16),
            1 => form.name() == "f32",
            _ => false,
        }
    } else {
        match i {
            0 | 2 => form.name() == "f32",
            1 => form.name() == p.k.form.name(),
            _ => false,
        }
    }
}

fn launches(p: &Fp8, step: &Step) -> Vec<Launch> {
    let k = p.k;
    let (args, shape) = if p.prep {
        let mut args = vec![step.read(0), step.read(1), step.out()];
        args.extend([k.rows, k.k, k.x_stride[0], k.x_stride[1]].map(Arg::count));
        (
            args,
            Shape::grid((k.batches * (k.k / 128), k.rows / 64), 256),
        )
    } else {
        let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
        args.extend(
            [
                k.rows,
                k.n,
                k.k,
                k.total_n,
                k.block_rows,
                k.first_row,
                k.o_stride[0],
                k.o_stride[1],
            ]
            .map(Arg::count),
        );
        (
            args,
            Shape::grid((k.batches * (k.n / 128), k.rows / 128), 256),
        )
    };
    vec![Launch { args, shape }]
}

pub(crate) fn drafts(k: StackedTrellis, reads: Vec<T>) -> Vec<Draft> {
    let words = k.batches * (k.rows / 64) * (k.k / 128) * 8 * 272;
    vec![
        Draft::new(Fp8 { k, prep: true }, [reads[0], reads[2]], words),
        Draft::new(
            Fp8 { k, prep: false },
            [Read::Draft(0), Read::Node(reads[1]), Read::Node(reads[3])],
            k.len,
        ),
    ]
}

// Logical byte counts, consistent with dense prefill.
fn load(p: &Fp8, _: usize) -> Option<Load> {
    let k = p.k;
    let xbytes = k.batches * k.rows * k.k;
    let groups = if p.prep {
        k.batches * (k.rows / 64) * (k.k / 128)
    } else {
        k.batches * (k.rows / 128) * (k.n / 128)
    };
    let mut load = Load {
        threads: groups * 256,
        group: 256,
        trips: if p.prep { 1.0 } else { (k.k / 128) as f64 },
        reads: if p.prep {
            vec![
                (xbytes * if k.x_bf16 { 2 } else { 4 }) as f64,
                (4 * k.k) as f64,
            ]
        } else {
            vec![
                k.form.bytes(k.batches * k.n * k.k) as f64,
                (xbytes * 17 / 16) as f64,
                (4 * k.batches * k.n) as f64,
            ]
        },
        written: if p.prep {
            (xbytes * 17 / 16) as f64
        } else {
            (k.len * if k.y_bf16 { 2 } else { 4 }) as f64
        },
        flight: if p.prep { 512.0 } else { 1024.0 },
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}
