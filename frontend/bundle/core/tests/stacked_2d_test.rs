//! Row-concatenated 2D `{}` safetensors loading across WeightShare slices.

use tessera_bundle_core::pull_shared;
use tessera_bundle_core::testing::St;
use tessera_checkpoint::File;
use tessera_engine::graph::{DType, DimExpr::Const, Graph, PathSeg, Shape, TensorType, Weight};
use tessera_engine::{Weight::Floats, WeightShare as Ws};

#[test]
fn row_stacked_2d_shares() {
    let mut g = Graph::new(Vec::new());
    let ty = TensorType::new(Shape(vec![Const(1024), Const(8)]), DType::F32);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("key_w".into())],
        ty,
    });
    let r = [("key_w".into(), "engram.key_projs.{}".into())];
    let dir = tessera_testkit::Scratch::new("stacked-2d-shares");
    let bf = |x: f32| ((x.to_bits() >> 16) as u16).to_le_bytes();
    for dt in ["BF16", "F32"] {
        let mut st = St::default();
        for i in 0..4usize {
            let v = (0..2048).map(|k| (i * 2048 + k) as f32);
            let b: Vec<u8> = match dt {
                "F32" => v.flat_map(f32::to_le_bytes).collect(),
                _ => v.flat_map(bf).collect(),
            };
            st.raw(&format!("engram.key_projs.{i}.weight"), dt, &[256, 8], &b);
        }
        let p = dir.join(format!("{dt}.safetensors"));
        st.write(&p);
        let f = File::from_memory(std::fs::read(&p).unwrap()).unwrap();
        for q in [
            None,
            Some((0, 0, 512)),
            Some((0, 255, 258)),
            Some((1, 0, 4)),
        ] {
            let sh = q.map(|(a, f, c)| Ws::axis(a, f, c));
            let (ws, _) = pull_shared(&g, &f, 1, &[&r], &|_| sh).unwrap();
            if dt == "F32"
                && let (Floats(t), Some((0, f, c))) = (&ws[0], q)
            {
                let d = t.floats().unwrap();
                let (a, b) = ((f * 8) as f32, ((f + c) * 8 - 1) as f32);
                assert_eq!((t.shape[0], d[0], *d.last().unwrap()), (c, a, b));
            }
        }
    }
}
