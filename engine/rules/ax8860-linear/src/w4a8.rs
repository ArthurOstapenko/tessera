//! AX8860P W4A8 matmul lowering rule compiled by `ax-tinyc`.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use ax_tinyc::asm::print;
use ax_tinyc::compile::{Format, MatMul};
use tessera_graph::Op;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Backend, Draft, GUESS, Kernel, Lanes, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term,
    Tree,
};

const AX8860_LACKS: &[Backend] = Backend::Ax8860.others();
const ENTRY: &str = "ax8860_matmul_w4a8";
const MIN_INPUTS: usize = 512;
const LINE_INPUTS: usize = 64;
const TILE_OUTPUTS: usize = 256;
const FOUR_CORES: u8 = 4;
const ONE_CORE: u8 = 1;

type SpecCache = Mutex<HashMap<(u8, usize, usize, usize), &'static str>>;

/// Choose hardware core count (`4` or `1`) for `n`.
fn pick_cores(n: usize) -> Option<u8> {
    if n == 0 || !n.is_multiple_of(TILE_OUTPUTS) {
        return None;
    }
    if n.is_multiple_of(TILE_OUTPUTS * usize::from(FOUR_CORES)) {
        Some(FOUR_CORES)
    } else {
        Some(ONE_CORE)
    }
}

/// True when `(m, n, k)` satisfies `ax-tinyc` W4A8 constraints.
fn fits_w4a8(m: usize, n: usize, k: usize) -> Option<u8> {
    if m != 1 && m != 64 {
        return None;
    }
    if k < MIN_INPUTS || !k.is_multiple_of(LINE_INPUTS) {
        return None;
    }
    pick_cores(n)
}

fn w4a8_source(k: &Ax8860W4a8) -> Source {
    static CACHE: OnceLock<SpecCache> = OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let key = (k.cores, k.m, k.k, k.n);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let text = *guard.entry(key).or_insert_with(|| {
        let job = MatMul {
            cores: u32::from(k.cores),
            batch: k.m as u32,
            inputs: k.k as u32,
            outputs: k.n as u32,
            format: Format::S8 { scale: 1.0 },
            codes: None,
        };
        let module = job.module().expect("validated W4A8 shape lowers");
        let asm = print(&module).expect("valid module prints");
        Box::leak(asm.into_boxed_str())
    });
    Source::only(Backend::Ax8860, text, ENTRY)
}

fn is_act_form(form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "bf16")
}

fn is_w4_form(form: &dyn Stored) -> bool {
    matches!(form.name(), "q4_0" | "int4_g32" | "int4_g128")
}

/// AX8860P 4-bit weight by 8-bit activation linear kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = ENTRY,
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS * 0.2,
    shape = Shape::grid((1, 1), 1),
    needs = Needs {
        lanes: Lanes::Any,
        group_threads: 1,
        compiler: true,
        lacks: AX8860_LACKS,
        ..Needs::default()
    },
    accepts = w4a8_accepts,
    emits = w4a8_emits,
    source = w4a8_source(self),
    launches = w4a8_launches,
    load = w4a8_load,
)]
struct Ax8860W4a8 {
    cores: u8,
    m: usize,
    n: usize,
    k: usize,
}

fn w4a8_accepts(_: &Ax8860W4a8, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => is_act_form(form),
        1 => is_w4_form(form),
        _ => false,
    }
}

fn w4a8_emits(_: &Ax8860W4a8, form: &dyn Stored) -> bool {
    is_act_form(form)
}

fn w4a8_launches(_: &Ax8860W4a8, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![step.read(0), step.read(1), step.out()],
        shape: Shape::grid((1, 1), 1),
    }]
}

fn w4a8_load(k: &Ax8860W4a8, _: usize) -> Option<Load> {
    let w_bytes = ((k.n * k.k) / 2) as f64;
    let x_bytes = (k.m * k.k) as f64;
    let y_bytes = (k.m * k.n) as f64;
    let units = f64::from(k.cores);
    let trips = (k.k / LINE_INPUTS).max(1) as f64;
    Some(Load {
        group_bytes: 0.0,
        flight: units * 256.0,
        reads: vec![w_bytes, x_bytes],
        trip: Ops {
            int: (k.m * TILE_OUTPUTS) as f64,
            loads: 2.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        trips,
        group: 1,
        threads: usize::from(k.cores),
        written: y_bytes,
    })
}

fn propose_ax8860_w4a8(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) || !is_act_form(node.form) {
        return None;
    }
    let (x, w) = (node.args[0], *node.args.get(1)?);
    if !tree.leaf(w) || !is_w4_form(tree.node(w).form) || !is_act_form(tree.node(x).form) {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let elems = tree.elements(x);
    if k == 0 || !elems.is_multiple_of(k) {
        return None;
    }
    let m = elems / k;
    let cores = fits_w4a8(m, n, k)?;
    let kernel = Ax8860W4a8 { cores, m, n, k };
    Some(vec![Draft::new(kernel, vec![x, w], m * n)])
}

tessera_lower::rule!("ax8860_w4a8", propose_ax8860_w4a8, lacks = AX8860_LACKS);
