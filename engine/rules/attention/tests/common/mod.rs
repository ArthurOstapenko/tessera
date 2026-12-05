//! Shared helpers for attention rule tests.

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{self, Context, HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::Tensor;
use tessera_lower::{Device, Limits, Plan, Platform, Settings};
use tessera_run::{Run, open};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Mask, Model, Port, Role};

pub fn dev(be: &str, arch: &str, units: usize, bw: f64) -> Device {
    let base = Platform::assumed(Limits::assumed());
    Device::guess(&host()).on(Platform {
        backend: be.into(),
        arch: arch.into(),
        units: if units > 0 { units } else { base.units },
        bandwidth: if bw > 0.0 { bw } else { base.bandwidth },
        ..base
    })
}

pub fn cuda_settings() -> Option<Settings> {
    (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
}

pub fn run_step(
    runner: &mut Option<Box<dyn Run>>,
    plan: Plan,
    settings: &Settings,
    inputs: &[Tensor],
) -> Tensor {
    run_step_w(runner, plan, settings, None, inputs)
}

pub fn run_step_w(
    runner: &mut Option<Box<dyn Run>>,
    plan: Plan,
    settings: &Settings,
    weight: Option<&Tensor>,
    inputs: &[Tensor],
) -> Tensor {
    let r = match runner.as_mut() {
        Some(r) => {
            r.replan(&plan).unwrap();
            r
        }
        None => {
            let table = plan.table;
            let r = runner.insert(open(plan, settings).unwrap());
            if let Some(w) = weight {
                r.load(0, w.view()).unwrap();
            }
            if let Some(table) = table {
                let pages: Vec<u8> = (0..table.len as u32)
                    .rev()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                r.held_mut().upload(table, &pages).unwrap();
            }
            r
        }
    };
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    r.run(&views).unwrap().remove(0)
}

pub fn ragged_kept(bounds: [u64; 3], mask: Mask, dims3: [u64; 3], sinks: bool) -> Graph {
    let ([seqs, rows, ctx], [heads, kv_heads, width]) = (bounds, dims3);
    let m = Model::new(vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Rows, rows),
        Dim::bounded(Context, ctx),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ]);
    let fl = |h| TensorType::new([Rows, h, HeadDim], DType::F32);
    let ids = TensorType::new([Rows], DType::U32);
    let p = |role, ty| Port { role, ty };
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (keys, values) = (m.kept(kept.clone()), m.kept(kept));
    let mut ports = vec![
        p(Role::Tokens, fl(Heads)),
        p(Role::Tokens, fl(KvHeads)),
        p(Role::Tokens, fl(KvHeads)),
        p(Role::Slots, ids.clone()),
        p(Role::Positions, ids),
    ];
    if sinks {
        ports.push(p(Role::Tokens, TensorType::new([Heads], DType::F32)));
    }
    let ins = m.entry_many(EntryKind::Step, &ports);
    let by = [&ins[3], &ins[4]];
    let (k, v) = (ins[1].append(&keys, by), ins[2].append(&values, by));
    let out = if sinks {
        m.attend_rows_sinks(mask, 0.125, [&ins[0], &k, &v], by, None, &ins[5])
    } else {
        m.attend_rows(mask, 0.125, [&ins[0], &k, &v], by, None)
    };
    m.finish([(Role::Logits, &out)])
}

pub fn noise(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| draws.draw()).collect();
    Tensor::f32(shape, data)
}

pub fn port(role: Role, shape: Vec<DimExpr>, dtype: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(shape, dtype),
    }
}

pub fn sizes(rows: usize) -> [(DimName, u64); 2] {
    [(Seqs, 4), (Rows, rows as u64)]
}

pub fn run_of(slot: u32, first: u32, count: u32) -> Vec<(u32, u32)> {
    (first..first + count).map(|p| (slot, p)).collect()
}

pub fn conv_graph(
    width: u64,
    max_rows: u64,
    taps: u64,
    dilation: u32,
    dynamic: bool,
    post: u8,
    weight_w: bool,
) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, width),
    ]);
    let rows: DimExpr = Rows.into();
    let mut w_shape = vec![Hidden.into(), taps.into()];
    if dynamic {
        w_shape.insert(0, rows.clone());
    }
    let xp = port(Role::Tokens, vec![rows.clone(), Hidden.into()], DType::F32);
    let sp = port(Role::Slots, vec![rows.clone()], DType::U32);
    let pp = port(Role::Positions, vec![rows.clone()], DType::U32);
    let rp = port(Role::Tokens, vec![rows, Hidden.into()], DType::F32);
    let (x, w, slots, positions, res) = if weight_w {
        let w = m.weight(
            &[PathSeg::Field("w".into())],
            TensorType::new(w_shape, DType::F32),
        );
        if post == 2 {
            let [x, s, p, r] = m.entry(EntryKind::Step, [xp, sp, pp, rp]);
            (x, w, s, p, Some(r))
        } else {
            let [x, s, p] = m.entry(EntryKind::Step, [xp, sp, pp]);
            (x, w, s, p, None)
        }
    } else {
        let wp = port(Role::Tokens, w_shape, DType::F32);
        if post == 2 {
            let [x, w, s, p, r] = m.entry(EntryKind::Step, [xp, wp, sp, pp, rp]);
            (x, w, s, p, Some(r))
        } else {
            let [x, w, s, p] = m.entry(EntryKind::Step, [xp, wp, sp, pp]);
            (x, w, s, p, None)
        }
    };
    let hist = (taps - 1) * dilation as u64;
    let state = TensorType::new(vec![Seqs.into(), hist.into(), Hidden.into()], DType::F32);
    let y = x.conv_rows_dynamic(&w, dilation, &m.kept(state), [&slots, &positions]);
    let out = if post == 0 {
        y
    } else {
        let scaled = x.add(&y).scale(5f32.sqrt().recip());
        match post {
            1 => scaled,
            2 => res.unwrap().add(&scaled),
            _ => y.add(&scaled),
        }
    };
    m.finish([(Role::Logits, &out)])
}
