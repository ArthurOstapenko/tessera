use tessera_graph::DimName::{HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, Role};
use tessera_interp::Tensor;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Pins};
use tessera_rule_cases::testing::retyped;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Model, Port, TensorType};

fn step_model(seqs: u64, [h, kh, dk, dv]: [u64; 4], max_rows: u64) -> Model {
    Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, h),
        Dim::fixed(KvHeads, kh),
        Dim::fixed(HeadDim, dk),
        Dim::fixed(Hidden, dv),
    ])
}

fn tok_port(sh: Vec<DimExpr>) -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new(sh, DType::F32),
    }
}

fn id_port(role: Role) -> Port {
    Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    }
}

/// `dev` with BF16 pins if `bf`, and `knob` if set.
pub fn dev_with(dev: &Device, bf: bool, knob: &str) -> Device {
    let mut d = dev.clone();
    if bf {
        let pins = Pins::all(BF16_FORM);
        d = d.pinned(pins.activations(BF16_FORM).outputs(BF16_FORM));
    }
    if !knob.is_empty() {
        d.knobs.parse(knob).unwrap();
    }
    d
}

/// `g`, retyped to BF16 when `bf`.
pub fn bf_graph(g: &Graph, bf: bool) -> Graph {
    let g = g.clone();
    if bf {
        retyped(g, DType::Bf16, DType::Bf16)
    } else {
        g
    }
}

/// The device tensor and its f32 round trip.
pub fn pack_pair(sh: Vec<usize>, xs: Vec<f32>, bf: bool) -> (Tensor, Tensor) {
    let pk = bf.then(|| BF16_FORM.pack(&xs));
    let rt = Tensor::f32(
        sh.clone(),
        pk.as_ref().map_or(xs, |p| BF16_FORM.unpack_all(p)),
    );
    let dt = pk.map_or_else(|| rt.clone(), |p| Tensor::from_bytes(sh, DType::Bf16, &p));
    (dt, rt)
}

pub fn make_pair(
    sh: Vec<usize>,
    bf: bool,
    draws: &mut Noise,
    f: fn(f32) -> f32,
) -> (Tensor, Tensor) {
    let xs = (0..sh.iter().product()).map(|_| f(draws.draw())).collect();
    pack_pair(sh, xs, bf)
}

fn build_delta_graph(seqs: u64, dims: [u64; 4], max_rows: u64, hh: Option<u32>) -> Graph {
    let m = step_model(seqs, dims, max_rows);
    let [r, he, ke, de, ve] = [Rows, Heads, KvHeads, HeadDim, Hidden].map(DimExpr::from);
    let ports = match hh {
        Some(n) => {
            let hd = DimExpr::from(u64::from(n));
            [
                tok_port(vec![r.clone(), ke.clone(), de.clone()]),
                tok_port(vec![r.clone(), ke, hd.clone(), de]),
                tok_port(vec![r.clone(), he.clone(), hd.clone(), ve]),
                tok_port(vec![r.clone(), he.clone()]),
                tok_port(vec![r, he, hd]),
                id_port(Role::Slots),
                id_port(Role::Positions),
            ]
        }
        None => [
            tok_port(vec![r.clone(), ke.clone(), de.clone()]),
            tok_port(vec![r.clone(), ke, de.clone()]),
            tok_port(vec![r.clone(), he.clone(), ve]),
            tok_port(vec![r.clone(), he.clone(), de]),
            tok_port(vec![r, he]),
            id_port(Role::Slots),
            id_port(Role::Positions),
        ],
    };
    let e = m.entry(EntryKind::Step, ports);
    let kept = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let scale = (dims[2] as f32).recip();
    let out = match hh {
        Some(n) => m.delta_householder_rows(
            scale,
            n,
            &kept,
            [&e[0], &e[1], &e[2]],
            [&e[3], &e[4]],
            [&e[5], &e[6]],
        ),
        None => m.delta_rows(
            scale,
            &kept,
            [&e[0], &e[1], &e[2]],
            [&e[3], &e[4]],
            [&e[5], &e[6]],
        ),
    };
    m.finish([(Role::Logits, &out)])
}

pub fn hh_graph(seqs: u64, dims: [u64; 4], hh: u32) -> Graph {
    build_delta_graph(seqs, dims, 4096, Some(hh))
}

pub fn hh_inputs(
    [h, kh, dk, dv, hh]: [usize; 5],
    [slots, pos]: [&[u32]; 2],
    bf: bool,
    draws: &mut Noise,
) -> ([Tensor; 7], [Tensor; 7]) {
    let n = slots.len();
    let (q, qr) = make_pair(vec![n, kh, dk], bf, draws, |x| x * 0.5);
    let (k, kr) = make_pair(vec![n, kh, hh, dk], bf, draws, |x| x * 0.1);
    let (v, vr) = make_pair(vec![n, h, hh, dv], bf, draws, |x| x * 0.5);
    let (g, gr) = make_pair(vec![n, h], bf, draws, |x| -0.05 - 0.15 * x.abs());
    let (b, br) = make_pair(vec![n, h, hh], bf, draws, |x| 0.05 + 0.1 * x.abs());
    let [ts, tp] = [slots, pos].map(|x| Tensor::u32(vec![n], x.into()));
    (
        [q, k, v, g, b, ts.clone(), tp.clone()],
        [qr, kr, vr, gr, br, ts, tp],
    )
}

pub fn kda_graph(seqs: u64, dims: [u64; 4], max_rows: u64) -> Graph {
    build_delta_graph(seqs, dims, max_rows, None)
}
