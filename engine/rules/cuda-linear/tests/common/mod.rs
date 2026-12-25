//! Shared CUDA test platforms, runners, graphs and step helpers.
#![allow(dead_code)]

use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, DimExpr, Graph, Op, PathSeg, Row, Stage, TensorType};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::Pins;
use tessera_lower::form::Load as Stored;
use tessera_testkit::graphs::push_node;
use tessera_trace::{Act, EntryKind, Linear, Model, Role};

pub use tessera_rule_cases::testing::linear::*;
use tessera_rule_cases::testing::logits;

/// Value of leading `#define <key> <val>` in `text`, rejecting duplicates.
pub fn prefix_def(text: &str, key: &str) -> Option<String> {
    let mut found = None;
    for line in text.lines().take_while(|l| l.starts_with("#define ")) {
        let p: Vec<_> = line.split_whitespace().collect();
        assert!(p.len() >= 2, "bad define: {line}");
        if p[1] == key {
            assert!(found.is_none(), "dup define {key}: {line}");
            found = Some(p.get(2).copied().unwrap_or("").to_string());
        }
    }
    found
}

pub fn proj_graph(ns: &[u64], k: u64, epi: u8) -> Graph {
    proj_graph_batch(ns, k, None, epi, DType::F32)
}

pub fn proj_graph_batch(ns: &[u64], k: u64, batch: Option<u64>, epi: u8, dt: DType) -> Graph {
    let mut dims = vec![DimExpr::from(Rows)];
    dims.extend(batch.map(DimExpr::from));
    dims.push(k.into());
    let (m, ty) = (
        Model::new(vec![Dim::bounded(Rows, 64)]),
        TensorType::new(dims, dt),
    );
    let [x] = m.entry(EntryKind::Forward, [logits(ty)]);
    let mk = |(i, &n): (usize, &u64)| {
        let nm = if ns.len() == 1 {
            "proj".into()
        } else {
            format!("proj_{i}")
        };
        let wt = TensorType::new(vec![n.into(), k.into()], dt);
        x.matmul(&Linear::of(m.weight(&[PathSeg::Field(nm)], wt)))
    };
    let outs: Vec<_> = ns.iter().enumerate().map(mk).collect();
    let out = outs.into_iter().reduce(|a, b| a.concat(&b)).unwrap();
    let mut g = m.finish([(Role::Logits, &out)]);
    let st: &[Stage] = match epi {
        1 => &[Stage::Scale(0.5), Stage::Act(Act::Silu)],
        2 => &[
            Stage::Scale(0.25),
            Stage::Act(Act::Sigmoid),
            Stage::Scale(2.0),
        ],
        3 => &[Stage::Scale(1.2), Stage::Act(Act::Silu)],
        _ => &[],
    };
    for stage in st.iter().cloned() {
        let prev = g.entries[0].outputs[0].node;
        let ty = g.nodes[prev.0 as usize].ty.clone();
        let id = push_node(&mut g, Op::Row(Row(vec![stage])), vec![prev], ty);
        g.entries[0].outputs[0].node = id;
    }
    g
}

pub fn pin_projs(count: usize, act: &'static dyn Stored, weight: &'static dyn Stored) -> Pins {
    if count == 1 {
        return Pins::all(act).pin("proj", weight);
    }
    (0..count).fold(Pins::all(act), |p, i| p.pin(&format!("proj_{i}"), weight))
}

/// Parameters for a live CUDA `hc_down_inject` parity check.
pub struct HcDiCase {
    pub rule: &'static str,
    pub down_form: &'static dyn Stored,
    pub m: u64,
    pub dims: [u64; 3],
    pub inject_first: bool,
    pub bf16_io: bool,
    pub compute: tessera_lower::Compute,
    pub check_spills: bool,
}

/// Runs live CUDA parity for `hc_down_inject`.
pub fn run_hc_di_cuda(rng: &mut tessera_testkit::Noise, c: &HcDiCase) -> Option<String> {
    use tessera_interp::run;
    use tessera_lower::form::{BF16_FORM, F32_FORM};
    use tessera_lower::{Device, lower};
    use tessera_rule_cases::testing::{
        cuda::{assert_close, cuda_settings, step_text},
        picked::act_in,
    };
    use tessera_testkit::graphs::named_down_inject;
    let s = cuda_settings()?;
    let [hidden, rank, inject] = c.dims;
    let act = if c.bf16_io { BF16_FORM } else { F32_FORM };
    let mut pins = Pins::all(act);
    pins.weights = BF16_FORM;
    let pins = pins.pin("down", c.down_form);
    let mut dev = Device::guess(&s).pinned(pins).with_compute(c.compute);
    if c.rule == "cuda_hc_down_inject_q8" && c.m > 4 {
        dev.knobs.set("q8_narrow:max_rows", c.m).unwrap();
    }
    let mk_g = |bf16| named_down_inject(c.dims, c.inject_first, bf16, c.m.max(1));
    let plan = lower(&mk_g(c.bf16_io), 0, &[(Rows, c.m)], &dev).unwrap();
    let st = plan.steps.iter().find(|st| st.rule == c.rule).unwrap();
    let text = step_text(st).to_string();
    assert_eq!(text.contains("#define X_BF16 1"), c.bf16_io);
    let k = (4 * hidden) as usize;
    let w_dn = rand_tensor(rng, vec![rank as usize, k], 0.25, c.down_form);
    let w_inj = rand_tensor(rng, vec![inject as usize, k], 0.25, BF16_FORM);
    let x_f32 = rand_tensor(rng, vec![c.m as usize, k], 0.5, act);
    let x_gpu = act_in(vec![c.m as usize, k], x_f32.floats().unwrap(), c.bf16_io);
    let ws = [w_dn.clone(), w_inj.clone()];
    let want = run(&mk_g(false), &ws, 0, std::slice::from_ref(&x_f32)).unwrap();
    let mut rt = tessera_run::open(plan, &s).unwrap();
    if c.check_spills {
        for i in 0..rt.plan().steps.len() {
            assert_eq!(
                rt.step_attrs(i).unwrap().local_bytes,
                0,
                "{} spill {i}",
                c.rule
            );
        }
    }
    rt.load(0, w_dn.view()).unwrap();
    rt.load(1, w_inj.view()).unwrap();
    let got = rt.run(&[x_gpu.view()]).unwrap();
    let tol = if c.bf16_io { 5e-2 } else { 2e-3 };
    for (i, (gt, wt)) in got.iter().zip(&want).enumerate() {
        let (wf, gf) = (wt.view().to_f32().unwrap(), gt.view().to_f32().unwrap());
        assert_close(
            &wf,
            &gf,
            0.9999,
            tol,
            &format!("{} m={} o={i}", c.rule, c.m),
        );
    }
    Some(text)
}
