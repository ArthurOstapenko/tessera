//! AX8860P matmul lowering rule for BF16 and planar quantized weights.

use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, is_bf16};
use tessera_graph::Op;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Load, Ops, T, Term, Tree, plan_target};
use tessera_sites::Matmul;

static KERNEL_BF16: Axk = Axk::new(include_str!("matmul_bf16.axk"));
static KERNEL_QUANT: Axk = Axk::new(include_str!("matmul_quant.axk"));
static KERNEL_W4A8: Axk = Axk::new(include_str!("matmul_w4a8.axk"));

/// Output alignment in elements.
const STEP: usize = 16;
/// Outputs of one CONV product on a core.
const JOB_OUTPUTS: usize = 128;
/// Largest BF16 inputs per CONV pass.
const BF16_MAX_PASS: usize = 384;
/// Largest FP8 inputs per CONV pass.
const FP8_MAX_PASS: usize = 1536;
/// Largest 4-bit inputs per CONV pass.
const FP4_MAX_PASS: usize = 1536;
/// Bytes of one OCM line.
const LINE_BYTES: usize = 128;
/// Largest row count in the CONV batch field.
const MAX_ROWS: usize = 1 << 10;

tessera_lower::knob_table! {
    kernel "ax8860_matmul" as MatmulTune;
    // BF16 inputs per CONV pass (128, 256, or 384).
    most = 256, knob 128..=384;
    // Contiguous passes merged into one weight load.
    joined = 4, knob 1..=1024;
    // Weight buffers in OCM for BF16 kernels.
    bf16_buffers = 6, knob 2..=1024;
    // Prefetch distance in weight steps for BF16 kernels.
    bf16_ahead = 2, knob 1..=1024;
    // Weight buffers in OCM for planar FP4/FP8 kernels.
    buffers = 8, knob 2..=1024;
    // Prefetch distance in weight steps for planar FP4/FP8 kernels.
    ahead = 6, knob 1..=1024;
    // Input channels per CONV pass for FP4 kernels.
    fp4_pass_in = 1024, knob 256..=1536;
    // Input channels per CONV pass for FP8 kernels.
    fp8_pass_in = 768, knob 256..=1536;
    // Largest row tile per CONV segment.
    max_rows = 1024, knob 1..=1024;
    // Weight buffers in OCM for W4A8 kernels.
    w4a8_buffers = 6, knob 2..=1024;
    // Prefetch distance in weight steps for W4A8 kernels.
    w4a8_ahead = 4, knob 1..=1024;
    // Input channels per CONV pass for W4A8 kernels.
    w4a8_pass_in = 1024, knob 128..=1536;
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Bf16,
    Mxfp4p,
    Mxfp8p,
    Nvfp4p,
    W4a8p,
}

impl Kind {
    fn of(name: &str) -> Option<Self> {
        match name {
            "bf16" => Some(Self::Bf16),
            "mxfp4p" => Some(Self::Mxfp4p),
            "mxfp8p" => Some(Self::Mxfp8p),
            "nvfp4p" => Some(Self::Nvfp4p),
            "w4a8p" => Some(Self::W4a8p),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "ax8860_matmul_bf16",
            Self::Mxfp4p => "ax8860_matmul_mxfp4p",
            Self::Mxfp8p => "ax8860_matmul_mxfp8p",
            Self::Nvfp4p => "ax8860_matmul_nvfp4p",
            Self::W4a8p => "ax8860_matmul_w4a8p",
        }
    }

    fn input_step(self) -> usize {
        match self {
            Self::Bf16 => STEP,
            Self::Mxfp8p => 32,
            Self::Mxfp4p | Self::Nvfp4p => 64,
            Self::W4a8p => 128,
        }
    }

    fn pass_inputs(self, tune: &MatmulTune) -> usize {
        match self {
            Self::Bf16 => (tune.most() / 128 * 128).clamp(128, BF16_MAX_PASS),
            Self::Mxfp8p => (tune.fp8_pass_in() / 32 * 32).clamp(256, FP8_MAX_PASS),
            Self::Mxfp4p | Self::Nvfp4p => (tune.fp4_pass_in() / 64 * 64).clamp(256, FP4_MAX_PASS),
            Self::W4a8p => (tune.w4a8_pass_in() / 128 * 128).clamp(128, FP4_MAX_PASS),
        }
    }

    fn scale_table(self) -> Vec<i32> {
        match self {
            Self::Mxfp4p => (0..128i32).map(|k| (2 * k) | ((2 * k + 1) << 16)).collect(),
            Self::Mxfp8p => (0..128i32)
                .map(|k| ((2 * k) << 7) | (((2 * k + 1) << 7) << 16))
                .collect(),
            _ => vec![0; 8],
        }
    }
}

struct Site {
    x: T,
    w: T,
    batches: usize,
    m: usize,
    n: usize,
    stored_n: usize,
    k: usize,
    w_form: &'static dyn Stored,
}

fn find_site(tree: &Tree, at: T) -> Option<Site> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    if let Some(site) = tree.site::<Matmul>(at)
        && site.picked.is_none()
        && tree.leaf(site.w)
    {
        let stored_n = *tree.node(site.w).shape.first()?;
        if tree.elements(site.x) != site.m * site.k {
            return None;
        }
        return Some(Site {
            x: site.x,
            w: site.w,
            batches: 1,
            m: site.m,
            n: site.n,
            stored_n,
            k: site.k,
            w_form: site.form,
        });
    }
    let (x, w) = (node.args[0], *node.args.get(1)?);
    if !tree.leaf(w) {
        return None;
    }
    let [batches, n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let elements = tree.elements(x);
    let stride = batches.checked_mul(k)?;
    if stride == 0 || !elements.is_multiple_of(stride) {
        return None;
    }
    Some(Site {
        x,
        w,
        batches,
        m: elements / stride,
        n,
        stored_n: n,
        k,
        w_form: tree.node(w).form,
    })
}

fn build_bf16(
    tree: &Tree,
    base: &[(&'static str, usize)],
    site: &Site,
    products: usize,
    tune: &MatmulTune,
) -> Option<(&'static str, usize, usize)> {
    let max_rows = site.m.min(tune.max_rows()).min(MAX_ROWS);
    let most = Kind::Bf16.pass_inputs(tune);
    let max_joined = site.k.div_ceil(most).min(tune.joined().max(1));
    let mut buffers = tune.bf16_buffers().max(2);
    loop {
        let ahead = tune.bf16_ahead().min(buffers - 1).max(1);
        let mut params = base.to_vec();
        params.extend([("most", most), ("buffers", buffers), ("ahead", ahead)]);
        let one = [("batch", 1), ("rows", 1), ("each", 1)];
        let joined = KERNEL_BF16
            .largest(tree, &[&params[..], &one].concat(), "joined", max_joined)
            .map(|(_, v)| v);
        if let Some(j) = joined {
            params.push(("joined", j));
            if let Some((_, each)) =
                KERNEL_BF16.largest(tree, &[&params[..], &one[..2]].concat(), "each", products)
            {
                params.extend([("each", each), ("batch", site.m)]);
                if let Some((text, rows)) = KERNEL_BF16.largest(tree, &params, "rows", max_rows) {
                    return Some((text, rows, most));
                }
            }
        }
        if buffers <= 2 {
            return None;
        }
        buffers = (buffers / 2).max(2);
    }
}

fn build_quant(
    tree: &Tree,
    kind: Kind,
    base: &[(&'static str, usize)],
    site: &Site,
    products: usize,
    tune: &MatmulTune,
) -> Option<(&'static str, usize, usize)> {
    let max_rows = site.m.min(tune.max_rows()).min(MAX_ROWS);
    let (kernel, mut buffers, ahead_want) = match kind {
        Kind::W4a8p => (
            &KERNEL_W4A8,
            tune.w4a8_buffers().max(2),
            tune.w4a8_ahead().max(1),
        ),
        _ => (&KERNEL_QUANT, tune.buffers().max(2), tune.ahead().max(1)),
    };
    let consts = match kind {
        Kind::W4a8p => Vec::new(),
        _ => vec![("scale_table", Const::Words(kind.scale_table()))],
    };
    let step = kind.input_step();
    let min_pass = step.max(if kind == Kind::W4a8p { 128 } else { 256 });
    let mut pass_in = kind.pass_inputs(tune);
    loop {
        let max_joined = site.k.div_ceil(pass_in).min(tune.joined().max(1));
        let mut cur_bufs = buffers;
        loop {
            let ahead = ahead_want.min(cur_bufs - 1).max(1);
            let mut params = base.to_vec();
            if kind != Kind::W4a8p {
                let fmt = match kind {
                    Kind::Mxfp4p => 1,
                    Kind::Mxfp8p => 2,
                    Kind::Nvfp4p => 3,
                    _ => unreachable!(),
                };
                params.push(("format", fmt));
            }
            params.extend([
                ("buffers", cur_bufs),
                ("ahead", ahead),
                ("pass_in", pass_in),
            ]);
            let one = [("batch", 1), ("rows", 1), ("each", 1)];
            let joined = kernel
                .largest_with(
                    tree,
                    &[&params[..], &one].concat(),
                    &consts,
                    "joined",
                    max_joined,
                )
                .map(|(_, v)| v);
            if let Some(j) = joined {
                params.push(("joined", j));
                if let Some((_, each)) = kernel.largest_with(
                    tree,
                    &[&params[..], &one[..2]].concat(),
                    &consts,
                    "each",
                    products,
                ) {
                    params.extend([("each", each), ("batch", site.m)]);
                    if let Some((text, rows)) =
                        kernel.largest_with(tree, &params, &consts, "rows", max_rows)
                    {
                        return Some((text, rows, pass_in));
                    }
                }
            }
            if cur_bufs <= 2 {
                break;
            }
            cur_bufs = (cur_bufs / 2).max(2);
        }
        let next = (pass_in / 2 / step) * step;
        if next < min_pass || next == pass_in {
            return None;
        }
        pass_in = next;
        buffers = 2;
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = find_site(tree, at)?;
    let kind = Kind::of(site.w_form.name())?;
    let (x_form, out_form) = (tree.node(site.x).form, tree.node(at).form);
    if site.m == 0 || site.n == 0 || site.k == 0 || !site.k.is_multiple_of(kind.input_step()) {
        return None;
    }
    let tune = MatmulTune::at(&tree.knobs, plan_target(tree, site.batches * site.m));
    // Kernels use 1 or 4 cores. Each needs a product.
    let cores = if site.n.div_ceil(JOB_OUTPUTS) < 4 {
        1
    } else {
        4
    };
    let base = vec![
        ("n_cores", cores),
        ("batches", site.batches),
        ("inputs", site.k),
        ("outputs", site.n),
        ("stored_outputs", site.stored_n),
        ("fp32_inputs", usize::from(!is_bf16(x_form)?)),
        ("fp32_results", usize::from(!is_bf16(out_form)?)),
    ];
    let products = site.n.div_ceil(JOB_OUTPUTS).div_ceil(cores);
    let (text, rows, pass_in) = match kind {
        Kind::Bf16 => build_bf16(tree, &base, &site, products, &tune)?,
        _ => build_quant(tree, kind, &base, &site, products, &tune)?,
    };
    let total_m = site.batches * site.m;
    let weight_loads = site.m.div_ceil(rows);
    let w_bytes = site.w_form.bytes_shape(&tree.node(site.w).shape);
    let trip_bytes = (JOB_OUTPUTS as f64 * pass_in as f64 * site.w_form.element_bytes()) as usize;
    let load = Load {
        group_bytes: 0.0,
        flight: (2 * LINE_BYTES) as f64,
        reads: vec![
            x_form.bytes(total_m * site.k) as f64,
            (w_bytes * weight_loads) as f64,
        ],
        trip: Ops {
            bf16_flops: (2 * site.m * JOB_OUTPUTS * pass_in) as f64,
            loads: (trip_bytes / LINE_BYTES * weight_loads) as f64,
            width: LINE_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (site.batches * site.n.div_ceil(JOB_OUTPUTS) * site.k.div_ceil(pass_in))
            .div_ceil(cores) as f64,
        group: 1,
        threads: cores,
        written: out_form.bytes(total_m * site.n) as f64,
    };
    let kernel = AxKernel {
        name: kind.name(),
        text,
        sizes: vec![site.batches, site.m, site.n, site.k, rows],
        work: total_m * site.n * site.k,
        reads: vec![x_form, site.w_form],
        writes: vec![out_form],
        load,
    };
    Some(vec![Draft::new(kernel, [site.x, site.w], total_m * site.n)])
}

tessera_lower::rule!("ax8860_matmul", propose, lacks = LACKS);
