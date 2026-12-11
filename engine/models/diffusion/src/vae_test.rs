use crate::vae::{TAPS, neighbours_rect, upsample_ids};
use tessera_interp::{Tensor as Data, run};
use tessera_models_core::shared::port;
use tessera_trace::DimName::Seqs;
use tessera_trace::{
    DType, Dim, DimExpr, EntryKind, Linear, Model, PathSeg, Role, Tensor, Weights,
};

/// A 3x3 convolution through `ids`, as the decoder runs it.
fn conv(x: &Tensor, ids: &Tensor, w: &Linear, pixels: u64, width: u64) -> Tensor {
    let near = x.permute(&[1, 0, 2]).gather(ids).permute(&[2, 0, 1, 3]);
    let flat: Vec<DimExpr> = vec![Seqs.into(), pixels.into(), (TAPS * width).into()];
    near.reshape(flat).matmul(w)
}

#[test]
fn fused_upsample() {
    // Expand then convolve, against the fused upsample gather.
    let (width, out) = (3u64, 2u64);
    for [h, w] in [[2u64, 2], [3, 5], [4, 1]] {
        let (small, big) = (h * w, 4 * h * w);
        let m = Model::new(vec![Dim::bounded(Seqs, 1)]);
        let ids = |n: u64| port(Role::Keys, vec![n.into(), TAPS.into()], DType::U32);
        let x_ty = vec![Seqs.into(), small.into(), width.into()];
        let [x, plain, fused] = m.entry(
            EntryKind::Forward,
            [port(Role::Tokens, x_ty, DType::F32), ids(big), ids(big)],
        );
        let mut path = vec![PathSeg::Field("w".into())];
        let wt = Linear::declare(&m, &mut path, &[(TAPS * width).into(), out.into()]);
        let cells = x.reshape(vec![
            Seqs.into(),
            h.into(),
            1u64.into(),
            w.into(),
            1u64.into(),
            width.into(),
        ]);
        let wide = cells.expand(2, 2u64).expand(4, 2u64);
        let wide = wide.reshape(vec![Seqs.into(), big.into(), width.into()]);
        let a = conv(&wide, &plain, &wt, big, width);
        let b = conv(&x, &fused, &wt, big, width);
        let g = m.finish([(Role::Logits, &a), (Role::Logits, &b)]);
        let (hu, wu) = (h as usize, w as usize);
        let vals = |n: usize, k: f32| (0..n).map(|i| ((i * 7 % 11) as f32 - 5.0) * k).collect();
        let xs = Data::f32(vec![1, hu * wu, width as usize], vals(hu * wu * 3, 0.5));
        let wv = Data::f32(vec![2, (TAPS * width) as usize], vals(54, 0.25));
        let near = Data::u32(vec![4 * hu * wu, 9], neighbours_rect([2 * hu, 2 * wu]));
        let up = Data::u32(vec![4 * hu * wu, 9], upsample_ids([hu, wu]));
        let got = run(&g, &[wv], 0, &[xs, near, up]).unwrap();
        assert_eq!(
            got[0].floats().unwrap(),
            got[1].floats().unwrap(),
            "{h}x{w}"
        );
    }
}
