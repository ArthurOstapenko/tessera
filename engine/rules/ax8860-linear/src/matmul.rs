//! AX8860P matmul lowering rule for BF16 weights.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use ax_tinyc::{asm::print, compile};
use tessera_graph::Op;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Backend, Draft, GUESS, Kernel, Lanes, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term,
    Tree,
};

const AX8860_LACKS: &[Backend] = Backend::Ax8860.others();
const ENTRY: &str = "ax8860_matmul_bf16";
/// Inputs and outputs are multiples of this.
const STEP: usize = 16;
/// Outputs of one product on a core.
const JOB_OUTPUTS: usize = 128;
/// Inputs of one product.
const JOB_INPUTS: usize = 384;
/// Bytes of one OCM line.
const LINE_BYTES: usize = 128;
/// Largest row count in the CONV batch field.
const MAX_ROWS: usize = 1 << 10;

/// Launch constants of one matmul kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Spec {
    cores: usize,
    m: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    out_bf16: bool,
}

/// Kernel text, and the rows of each segment.
type Built = Option<(&'static str, usize)>;

impl Spec {
    /// Compiles with the most rows per segment that fit OCM.
    fn compile(&self) -> Built {
        static KERNEL: OnceLock<compile::Source> = OnceLock::new();
        let kernel = KERNEL.get_or_init(|| {
            compile::Source::parse(include_str!("matmul_bf16.axk")).expect("the kernel parses")
        });
        let mut rows = self.m.min(MAX_ROWS);
        while rows > 0 {
            let values = [
                ("n_cores", self.cores),
                ("batch", self.m),
                ("inputs", self.k),
                ("outputs", self.n),
                ("rows", rows),
                ("fp32_inputs", usize::from(!self.x_bf16)),
                ("fp32_results", usize::from(!self.out_bf16)),
            ];
            let defines = values.map(|(name, value)| format!("{name}={value}"));
            if let Ok(module) = kernel.module(&defines.each_ref().map(String::as_str)) {
                let asm = print(&module).expect("a valid module prints");
                return Some((Box::leak(asm.into_boxed_str()), rows));
            }
            rows /= 2;
        }
        None
    }

    fn built(&self) -> Built {
        static CACHE: OnceLock<Mutex<HashMap<Spec, Built>>> = OnceLock::new();
        let mut cache = CACHE
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *cache.entry(*self).or_insert_with(|| self.compile())
    }
}

/// Matmul of BF16 weights on the CONV units.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = ENTRY,
    sizes = [self.spec.m, self.spec.n, self.spec.k],
    work = self.spec.m * self.spec.n * self.spec.k,
    guess = GUESS * 0.2,
    shape = Shape::grid((1, 1), 1),
    needs = Needs {
        lanes: Lanes::Any,
        group_threads: 1,
        compiler: true,
        lacks: AX8860_LACKS,
        ..Needs::default()
    },
    accepts = accepts,
    emits = emits,
    source = Source::only(Backend::Ax8860, self.text, ENTRY),
    launches = launches,
    load = load,
)]
struct Matmul {
    spec: Spec,
    text: &'static str,
    /// Rows that one load of the weights serves.
    rows: usize,
}

fn is_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn accepts(k: &Matmul, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => is_bf16(form) == Some(k.spec.x_bf16),
        1 => is_bf16(form) == Some(true),
        _ => false,
    }
}

fn emits(k: &Matmul, form: &dyn Stored) -> bool {
    is_bf16(form) == Some(k.spec.out_bf16)
}

fn launches(_: &Matmul, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![step.read(0), step.read(1), step.out()],
        shape: Shape::grid((1, 1), 1),
    }]
}

fn load(kernel: &Matmul, _: usize) -> Option<Load> {
    let Spec {
        cores,
        m,
        n,
        k,
        x_bf16,
        out_bf16,
    } = kernel.spec;
    let bytes = |bf16: bool| if bf16 { 2 } else { 4 };
    let weight_loads = m.div_ceil(kernel.rows);
    Some(Load {
        group_bytes: 0.0,
        flight: (2 * LINE_BYTES) as f64,
        reads: vec![
            (m * k * bytes(x_bf16)) as f64,
            (n * k * 2 * weight_loads) as f64,
        ],
        trip: Ops {
            bf16_flops: (2 * m * JOB_OUTPUTS * JOB_INPUTS) as f64,
            loads: (2 * JOB_OUTPUTS * JOB_INPUTS / LINE_BYTES * weight_loads) as f64,
            width: LINE_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (n.div_ceil(JOB_OUTPUTS) * k.div_ceil(JOB_INPUTS)).div_ceil(cores) as f64,
        group: 1,
        threads: cores,
        written: (m * n * bytes(out_bf16)) as f64,
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (node.args[0], *node.args.get(1)?);
    if !tree.leaf(w) || is_bf16(tree.node(w).form) != Some(true) {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let elements = tree.elements(x);
    if [n, k].iter().any(|&d| d == 0 || !d.is_multiple_of(STEP)) || !elements.is_multiple_of(k) {
        return None;
    }
    let spec = Spec {
        // Kernels use 1 or 4 cores. Each needs a product.
        cores: if n.div_ceil(JOB_OUTPUTS) < 4 { 1 } else { 4 },
        m: elements / k,
        n,
        k,
        x_bf16: is_bf16(tree.node(x).form)?,
        out_bf16: is_bf16(node.form)?,
    };
    let (text, rows) = spec.built()?;
    let kernel = Matmul { spec, text, rows };
    Some(vec![Draft::new(kernel, vec![x, w], spec.m * n)])
}

tessera_lower::rule!("ax8860_matmul", propose, lacks = AX8860_LACKS);
