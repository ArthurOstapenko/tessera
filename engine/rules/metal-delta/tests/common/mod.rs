use tessera_graph::DimName::{HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, Role};
use tessera_interp::Tensor;
use tessera_lower::form::BF16_FORM;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Model, Port, TensorType};

pub fn hh_graph(seqs: u64, [h, kh, dk, dv]: [u64; 4], hh: u32) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, h),
        Dim::fixed(KvHeads, kh),
        Dim::fixed(HeadDim, dk),
        Dim::fixed(Hidden, dv),
    ]);
    let [r, he, ke, de, ve] = [Rows, Heads, KvHeads, HeadDim, Hidden].map(DimExpr::from);
    let hd = DimExpr::from(u64::from(hh));
    let tk = |sh: Vec<DimExpr>| Port {
        role: Role::Tokens,
        ty: TensorType::new(sh, DType::F32),
    };
    let id = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let e = m.entry(
        EntryKind::Step,
        [
            tk(vec![r.clone(), ke.clone(), de.clone()]),
            tk(vec![r.clone(), ke, hd.clone(), de]),
            tk(vec![r.clone(), he.clone(), hd.clone(), ve]),
            tk(vec![r.clone(), he.clone()]),
            tk(vec![r, he, hd]),
            id(Role::Slots),
            id(Role::Positions),
        ],
    );
    let kept = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let out = m.delta_householder_rows(
        (dk as f32).recip(),
        hh,
        &kept,
        [&e[0], &e[1], &e[2]],
        [&e[3], &e[4]],
        [&e[5], &e[6]],
    );
    m.finish([(Role::Logits, &out)])
}

pub fn hh_inputs(
    [h, kh, dk, dv, hh]: [usize; 5],
    [slots, pos]: [&[u32]; 2],
    bf: bool,
    draws: &mut Noise,
) -> ([Tensor; 7], [Tensor; 7]) {
    let n = slots.len();
    let mut mk = |sh: Vec<usize>, f: fn(f32) -> f32| {
        let xs: Vec<f32> = (0..sh.iter().product()).map(|_| f(draws.draw())).collect();
        let pk = bf.then(|| BF16_FORM.pack(&xs));
        let rt = Tensor::f32(
            sh.clone(),
            pk.as_ref().map_or(xs, |p| BF16_FORM.unpack_all(p)),
        );
        let dt = pk.map_or_else(|| rt.clone(), |p| Tensor::from_bytes(sh, DType::Bf16, &p));
        (dt, rt)
    };
    let (q, qr) = mk(vec![n, kh, dk], |x| x * 0.5);
    let (k, kr) = mk(vec![n, kh, hh, dk], |x| x * 0.1);
    let (v, vr) = mk(vec![n, h, hh, dv], |x| x * 0.5);
    let (g, gr) = mk(vec![n, h], |x| -0.05 - 0.15 * x.abs());
    let (b, br) = mk(vec![n, h, hh], |x| 0.05 + 0.1 * x.abs());
    let [ts, tp] = [slots, pos].map(|x| Tensor::u32(vec![n], x.into()));
    (
        [q, k, v, g, b, ts.clone(), tp.clone()],
        [qr, kr, vr, gr, br, ts, tp],
    )
}
