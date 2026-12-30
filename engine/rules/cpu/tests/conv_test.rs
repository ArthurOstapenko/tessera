//! CPU JIT and lockstep near and 1x1 conv parity tests.

#[allow(dead_code)]
mod common;

use tessera_cpu as _;

use common::{both, cpu, lowered};
use tessera_graph::{
    Act, DType, Dim, DimName, DimName::Rows, Graph, Op, PathSeg, Port, Row, Stage,
};
use tessera_graph::{TensorType, Weight as GraphWeight};
use tessera_interp::Tensor;
use tessera_lower::form::{F16_FORM, F32_FORM, Load as Stored, Weight};
use tessera_lower::{Device, Pins};
use tessera_rule_cases::testing::logits;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{Near, linear, near, push_node};

fn draw(noise: &mut Noise, n: usize) -> Vec<f32> {
    (0..n).map(|_| noise.draw() * 0.35).collect()
}

fn add_epi(mut g: Graph, act: Act, resid: bool) -> Graph {
    let mat = g.entries[0].outputs.last().unwrap().node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let bt = TensorType::new(vec![ty.shape.0.last().unwrap().clone()], DType::F32);
    let wid = g.weights.len() as u32;
    g.weights.push(GraphWeight {
        path: vec![PathSeg::Field("b".into())],
        ty: bt.clone(),
    });
    let b = push_node(&mut g, Op::Weight(wid), vec![], bt);
    let add = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Add])),
        vec![mat, b],
        ty.clone(),
    );
    let mut out = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Act(act)])),
        vec![add],
        ty.clone(),
    );
    if resid {
        let port = g.entries[0].inputs.len() as u32;
        let role = g.entries[0].inputs[0].role;
        g.entries[0].inputs.push(Port {
            role,
            ty: ty.clone(),
        });
        let r = push_node(&mut g, Op::Input { entry: 0, port }, vec![], ty.clone());
        out = push_node(&mut g, Op::Row(Row(vec![Stage::Add])), vec![out, r], ty);
    }
    g.entries[0].outputs.last_mut().unwrap().node = out;
    g
}

fn verify(
    g: &Graph,
    rows: u64,
    wi: usize,
    form: &'static dyn Stored,
    ws: &[Tensor],
    ins: &[Tensor],
    tol: f32,
) {
    let pins = if form.name() == "f32" {
        Pins::default()
    } else {
        Pins::default().pin("w", form)
    };
    let dev = Device::guess(&cpu()).pinned(pins);
    let plan = lowered(g, &[(Rows, rows)], &dev, "cpu_near_tiled");
    let want = tessera_interp::run(g, ws, 0, ins).unwrap();
    let mut loads: Vec<_> = ws.iter().cloned().map(Weight::Floats).collect();
    if form.name() != "f32" {
        loads[wi] = Weight::Packed(form, form.pack(ws[wi].floats().unwrap()));
    }
    both(plan, &loads, ins, &want, tol, form.name());
}

#[test]
fn cpu_conv_parity() {
    let mut noise = Noise(421);
    // Width 64 is the zero-copy K-blocked near path (k=576).
    for (w, resid, form, tol, every) in [
        (3usize, false, F32_FORM, 1e-4f32, 144),
        (16, true, F16_FORM, 2e-2, 144),
        (64, false, F32_FORM, 2e-4, 17),
    ] {
        let spec = Near {
            max_rows: 4,
            pixels: 16,
            taps: 9,
            width: w as u64,
            pre_pixels: 0,
            bf16_y: false,
        };
        let g = add_epi(near(&spec), Act::Silu, resid);
        let id_v = (0..144)
            .map(|i| {
                if i % every == 0 {
                    20.0
                } else {
                    (i % 16) as f32
                }
            })
            .collect();
        let wp = form.pack(&draw(&mut noise, w * 9 * w));
        let ws = vec![
            Tensor::f32(vec![16, 9], id_v),
            Tensor::f32(vec![w, 9 * w], form.unpack_all(&wp)),
            Tensor::f32(vec![w], draw(&mut noise, w)),
        ];
        let x = Tensor::f32(vec![2, 16, w], draw(&mut noise, 2 * 16 * w));
        let mut ins = vec![x.clone(), x];
        if resid {
            ins.push(Tensor::f32(vec![2, 16, w], draw(&mut noise, 2 * 16 * w)));
        }
        verify(&g, 2, 1, form, &ws, &ins, tol);
    }
    // Narrow N=8, Bias + Sigmoid fusion (one2one_cv3.*.2) and m=300 > ROW_TILE.
    for (bound, k, n, act, m, tol) in [
        (32u64, 32usize, 16usize, Act::Silu, 19usize, 1e-4f32),
        (32, 32, 8, Act::Silu, 19, 1e-4),
        (32, 32, 80, Act::Sigmoid, 19, 1e-4),
        (320, 512, 48, Act::Silu, 300, 2e-4),
    ] {
        let g = add_epi(
            linear(&[Dim::bounded(Rows, bound)], k as u64, n as u64),
            act,
            false,
        );
        let ws = vec![
            Tensor::f32(vec![n, k], draw(&mut noise, n * k)),
            Tensor::f32(vec![n], draw(&mut noise, n)),
        ];
        let ins = [Tensor::f32(vec![m, k], draw(&mut noise, m * k))];
        verify(&g, m as u64, 0, F32_FORM, &ws, &ins, tol);
    }
}

#[test]
fn cpu_ops_parity() {
    use tessera_graph::{DimExpr, Entry, EntryKind, Output, Role, View};
    let dev = Device::guess(&cpu());
    let mut noise = Noise(913);
    let run_both = |g: &Graph, sizes: &[(DimName, u64)], rule: &str, ins: &[Tensor], tol: f32| {
        let want = tessera_interp::run(g, &[], 0, ins).unwrap();
        both(lowered(g, sizes, &dev, rule), &[], ins, &want, tol, rule);
    };

    let wrap = |g: &mut Graph, ins: Vec<TensorType>, node| {
        let inputs = ins.into_iter().map(logits).collect();
        let outputs = vec![Output {
            role: Role::Logits,
            node,
        }];
        g.entries.push(Entry {
            kind: EntryKind::Forward,
            inputs,
            outputs,
        });
    };

    // Softmax [37, 400] with wide dynamic range.
    let f = |d: &[DimExpr]| TensorType::new(d.to_vec(), DType::F32);
    let mut gsm = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let xt = f(&[Rows.into(), 400u64.into()]);
    let xi = push_node(
        &mut gsm,
        Op::Input { entry: 0, port: 0 },
        vec![],
        xt.clone(),
    );
    let out = push_node(
        &mut gsm,
        Op::Row(Row(vec![Stage::Softmax])),
        vec![xi],
        xt.clone(),
    );
    wrap(&mut gsm, vec![xt], out);
    let sm_in = Tensor::f32(
        vec![37, 400],
        (0..37 * 400)
            .map(|i| {
                if i % 97 == 0 {
                    -200.0
                } else {
                    noise.draw() * 6.0
                }
            })
            .collect(),
    );
    run_both(&gsm, &[(Rows, 37)], "cpu_softmax", &[sm_in], 1e-5);

    // Batched matmul [2, 48, 32] @ [2, 40, 32]^T.
    let mut gbm = Graph::new(vec![Dim::bounded(Rows, 4)]);
    let xbt = f(&[Rows.into(), 48u64.into(), 32u64.into()]);
    let wbt = f(&[Rows.into(), 40u64.into(), 32u64.into()]);
    let obt = f(&[Rows.into(), 48u64.into(), 40u64.into()]);
    let xb = push_node(
        &mut gbm,
        Op::Input { entry: 0, port: 0 },
        vec![],
        xbt.clone(),
    );
    let wb = push_node(
        &mut gbm,
        Op::Input { entry: 0, port: 1 },
        vec![],
        wbt.clone(),
    );
    let ob = push_node(&mut gbm, Op::Matmul, vec![xb, wb], obt);
    wrap(&mut gbm, vec![xbt, wbt], ob);
    let bm_x = Tensor::f32(vec![2, 48, 32], draw(&mut noise, 2 * 48 * 32));
    let bm_w = Tensor::f32(vec![2, 40, 32], draw(&mut noise, 2 * 40 * 32));
    run_both(&gbm, &[(Rows, 2)], "cpu_batched", &[bm_x, bm_w], 1e-4);

    // Concat (cpu_join) + Slice + Permute (cpu_strided).
    let mut gv = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let at = f(&[Rows.into(), 16u64.into()]);
    let bt = f(&[Rows.into(), 24u64.into()]);
    let ct = f(&[Rows.into(), 40u64.into()]);
    let ai = push_node(&mut gv, Op::Input { entry: 0, port: 0 }, vec![], at.clone());
    let bi = push_node(&mut gv, Op::Input { entry: 0, port: 1 }, vec![], bt.clone());
    let cat = push_node(&mut gv, Op::View(View::Concat), vec![ai, bi], ct);
    let slice = View::Slice {
        axis: 1,
        start: 8u64.into(),
        len: 24u64.into(),
    };
    let sl = push_node(&mut gv, Op::View(slice), vec![cat], bt.clone());
    let pm = push_node(
        &mut gv,
        Op::View(View::Permute(vec![1, 0])),
        vec![sl],
        f(&[24u64.into(), Rows.into()]),
    );
    wrap(&mut gv, vec![at, bt], pm);
    let va = Tensor::f32(vec![37, 16], draw(&mut noise, 37 * 16));
    let vb = Tensor::f32(vec![37, 24], draw(&mut noise, 37 * 24));
    run_both(&gv, &[(Rows, 37)], "cpu_view", &[va, vb], 1e-6);
}
