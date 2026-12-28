//! Shared delta and Householder graph and input fixtures.
use super::cuda::step_entry;
use tessera_gpukit::platform::Platform;
use tessera_graph::DType::{Bf16 as Bf, F32, U32};
use tessera_graph::DimName::{self, Rows};
use tessera_graph::{Dim, DimExpr, Graph, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, lower};
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Model, Port, Role};

pub fn delta_io(d: [usize; 5], sp: [&[u32]; 2], bf: bool, sd: u64) -> ([Tensor; 7], [Tensor; 7]) {
    let ([h, kh, dk, dv, hh], n, mut rng, f) = (d, sp[0].len(), Noise(sd), BF16_FORM);
    let mut mk = |sh: Vec<usize>, g: fn(f32) -> f32| {
        let xs: Vec<f32> = (0..sh.iter().product()).map(|_| g(rng.draw())).collect();
        let pk = bf.then(|| f.pack(&xs));
        let rt = Tensor::f32(sh.clone(), pk.as_ref().map_or(xs, |p| f.unpack_all(p)));
        let dt = pk.map_or_else(|| rt.clone(), |p| Tensor::from_bytes(sh, Bf, &p));
        (dt, rt)
    };
    let s3 = |a, b| [vec![n, a, b], vec![n, a, hh, b]][usize::from(hh > 1)].clone();
    let sb = [vec![n, h], vec![n, h, hh]][usize::from(hh > 1)].clone();
    let (q, qr) = mk(vec![n, kh, dk], if hh > 1 { |x| x } else { |x| x * 0.1 });
    let (k, kr) = mk(s3(kh, dk), |x| x * 0.1);
    let (v, vr) = mk(s3(h, dv), if hh > 1 { |x| x } else { |x| x * 0.2 });
    let (g, gr) = mk(vec![n, h], |x| -0.05 - 0.15 * x.abs());
    let (b, br) = mk(sb, |x| 0.05 + 0.1 * x.abs());
    let [ts, tp] = sp.map(|x| Tensor::u32(vec![n], x.into()));
    let di = [q, k, v, g, b, ts.clone(), tp.clone()];
    (di, [qr, kr, vr, gr, br, ts, tp])
}

pub fn cuda_plat(arch: &str, dyn_kb: usize) -> Platform {
    let mut p = Platform::preset("cuda", arch).unwrap();
    p.limits.dynamic_group_bytes = dyn_kb * 1024;
    p
}

pub fn hh_graph_bounded(s: u64, d: [u64; 4], hh: u32, max_rows: u64) -> Graph {
    use DimName::{HeadDim as Dk, Heads as H, Hidden as Dv, KvHeads as Kh, Seqs as S};
    let mut ds = vec![Dim::bounded(Rows, max_rows), Dim::fixed(S, s)];
    for (n, v) in [H, Kh, Dk, Dv].into_iter().zip(d) {
        ds.push(Dim::fixed(n, v));
    }
    let (m, hd) = (Model::new(ds), DimExpr::from(u64::from(hh)));
    let [r, he, ke, de, ve] = [Rows, H, Kh, Dk, Dv].map(DimExpr::from);
    let pt = |role, ty| Port { role, ty };
    let tk = |sh| pt(Role::Tokens, TensorType::new(sh, F32));
    let u = |role| pt(role, TensorType::new([Rows], U32));
    let p0 = tk(vec![r.clone(), ke.clone(), de.clone()]);
    let p1 = tk(vec![r.clone(), ke, hd.clone(), de]);
    let p2 = tk(vec![r.clone(), he.clone(), hd.clone(), ve]);
    let (p3, p4) = (tk(vec![r.clone(), he.clone()]), tk(vec![r, he, hd]));
    let ps = [p0, p1, p2, p3, p4, u(Role::Slots), u(Role::Positions)];
    let [q, k, v, g, b, sl, po] = m.entry(EntryKind::Step, ps);
    let st = m.kept(TensorType::new([S, H, Dk, Dv], F32));
    let sc = (d[2] as f32).sqrt().recip();
    let out = m.delta_householder_rows(sc, hh, &st, [&q, &k, &v], [&g, &b], [&sl, &po]);
    m.finish([(Role::Logits, &out)])
}
pub fn hh_graph(s: u64, d: [u64; 4], hh: u32) -> Graph {
    hh_graph_bounded(s, d, hh, 4096)
}

pub fn row_entry(g: &Graph, rows: u64, dev: &Device) -> String {
    step_entry(&lower(g, 0, &[(Rows, rows)], dev).unwrap().steps[0]).to_string()
}
