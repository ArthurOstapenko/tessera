//! Picked products of bf16 or planar quantized experts.

use crate::site::{Experts, Set};
use tessera_ax8860_axk::{AxKernel, Axk, LACKS, is_bf16};
use tessera_lower::form::F32_FORM;
use tessera_lower::{Draft, Load, Ops, T, Tree, plan_target};

static KERNEL: Axk = Axk::new(include_str!("experts.axk"));
/// Inputs and outputs are multiples of this.
const STEP: usize = 16;
/// Inputs whose scales fill whole beats.
const SCALED_STEP: usize = 64;
/// The scales of this many inputs are transposed together.
const LEAST_SCALED: usize = 512;
/// Outputs of one product: 16 for each of 8 picks.
const JOB_OUTPUTS: usize = 128;
/// Bytes of one OCM line.
const LINE_BYTES: usize = 128;

tessera_lower::knob_table! {
    kernel "ax8860_experts" as ExpertsTune;
    // Weight tensors in OCM, if it has space.
    buffers = 8, knob 1..=1024;
    // Groups of 8 picks with own buffers.
    turns = 1, knob 1..=1024;
    // OCM for a program that needs more than the default.
    program = 1_048_576, knob 1..=7_259_136;
}

/// The kernel's number for the weight form of all sets.
fn format(tree: &Tree, sets: &[(Set, usize, usize)]) -> Option<usize> {
    let name = tree.node(sets.first()?.0.w).form.name();
    let format = ["bf16", "mxfp4p", "mxfp8p"]
        .iter()
        .position(|&n| n == name)?;
    for &(set, inputs, outputs) in sets {
        let fits = match format {
            0 => inputs.is_multiple_of(STEP),
            _ => inputs >= LEAST_SCALED && inputs.is_multiple_of(SCALED_STEP),
        };
        let same = tree.node(set.w).form.name() == name;
        if !fits || !same || !outputs.is_multiple_of(STEP) {
            return None;
        }
    }
    Some(format)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = Experts::find(tree, at)?;
    let node = tree.node(at);
    let sets = site.sets();
    let format = format(tree, &sets)?;
    let picked = site.rows * site.picks;
    if picked == 0 || tree.node(site.ids).form.name() != "u32" {
        return None;
    }
    // Kernels use 1 or 4 cores. Each needs a product.
    let cores = if site.middle.min(site.outputs) < 4 * STEP {
        1
    } else {
        4
    };
    let fp32 = |t: T| is_bf16(tree.node(t).form).map(|narrow| usize::from(!narrow));
    let mut params = vec![
        ("n_cores", cores),
        ("batch", site.rows),
        ("picks", site.picks),
        ("experts", site.count),
        ("inputs", site.inputs),
        ("outputs", site.outputs),
        ("format", format),
        ("own_inputs", usize::from(site.own_inputs)),
        ("fp32_inputs", fp32(site.x)?),
        ("fp32_results", fp32(at)?),
        ("first_rows", site.first.stride),
        ("first_at", site.first.offset),
    ];
    let mut reads = vec![site.x, site.ids];
    reads.extend(sets.iter().map(|(set, ..)| set.w));
    if let Some(up) = site.up {
        params.extend([("gated", 1), ("up_rows", up.stride), ("up_at", up.offset)]);
    }
    if let Some(down) = site.down {
        params.extend([("inner", site.middle), ("down_rows", down.stride)]);
        params.push(("down_at", down.offset));
    }
    if let Some(gates) = site.gates {
        params.extend([("mixed", 1), ("fp32_gates", fp32(gates)?)]);
        reads.push(gates);
    }
    let tune = ExpertsTune::at(&tree.knobs, plan_target(tree, site.rows));
    params.push(("turns", tune.turns()));
    let halves = std::iter::successors(Some(tune.buffers()), |n| (*n > 1).then_some(n / 2));
    let built = halves.into_iter().find_map(|buffers| {
        let mut params = params.clone();
        params.push(("buffers", buffers));
        // One row has the same segments, but compiles faster.
        let mut one = params.clone();
        one.retain(|(name, _)| *name != "batch");
        one.push(("batch", 1));
        if KERNEL.largest(tree, &one, "rows", 1).is_some() {
            return KERNEL.largest(tree, &params, "rows", site.rows);
        }
        params.push(("program", tune.program()));
        KERNEL.largest(tree, &params, "rows", 1)
    });
    let (text, rows) = built?;

    let weights: usize = sets.iter().map(|(_, k, n)| k * n).sum();
    let mut bytes = Vec::with_capacity(reads.len());
    for &t in &reads {
        let node = tree.node(t);
        let used = sets.iter().find(|(set, ..)| set.w == t);
        let elements = used.map_or(tree.elements(t), |(_, k, n)| picked * k * n);
        bytes.push(node.form.bytes(elements) as f64);
    }
    // 16 results of each of 8 picks are used.
    let products = (picked * weights).div_ceil(JOB_OUTPUTS);
    let load = Load {
        group_bytes: 0.0,
        flight: (2 * LINE_BYTES) as f64,
        reads: bytes,
        trip: Ops {
            bf16_flops: (2 * JOB_OUTPUTS) as f64,
            loads: (2 * JOB_OUTPUTS) as f64 / LINE_BYTES as f64,
            width: LINE_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: products.div_ceil(cores) as f64,
        group: 1,
        threads: cores,
        written: node.form.bytes(tree.elements(at)) as f64,
    };
    let mut writes = vec![node.form];
    let between = site.down.map_or(0, |_| (picked * site.middle).div_ceil(2));
    if between > 0 {
        writes.push(F32_FORM);
    }
    let kernel = AxKernel {
        name: "ax8860_experts",
        text,
        sizes: vec![
            site.rows,
            site.picks,
            site.inputs,
            site.middle,
            site.outputs,
            rows,
        ],
        work: picked * weights,
        reads: reads.iter().map(|&t| tree.node(t).form).collect(),
        writes,
        load,
    };
    let draft = Draft::new(kernel, reads, tree.elements(at)).scratch(between);
    Some(vec![draft])
}

tessera_lower::rule!("ax8860_experts", propose, lacks = LACKS);
