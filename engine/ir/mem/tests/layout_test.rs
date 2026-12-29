use tessera_mem::{DType, Layout, Tensor};

fn ref_offsets(layout: &Layout) -> Vec<usize> {
    let rank = layout.shape.len();
    let mut out = Vec::new();
    for mut flat in 0..layout.len() {
        let mut at = 0;
        for d in (0..rank).rev() {
            at += (flat % layout.shape[d]) * layout.strides[d];
            flat /= layout.shape[d];
        }
        out.push(at);
    }
    out
}

fn strided(shape: Vec<usize>, strides: Vec<usize>) -> Layout {
    Layout { shape, strides }
}

/// Values of a 0..n ramp read through `layout`, after `skip`.
fn ramp(layout: &Layout, skip: usize) -> Vec<f32> {
    ref_offsets(layout)
        .into_iter()
        .map(|i| (i + skip) as f32)
        .collect()
}

#[test]
fn contiguous_edges() {
    assert!(Layout::contiguous(vec![]).is_contiguous());
    assert!(Layout::contiguous(vec![5]).is_contiguous());
    assert!(Layout::contiguous(vec![2, 0, 3]).is_contiguous());
    assert!(Layout::contiguous(vec![1, 4]).is_contiguous());
    assert!(!strided(vec![1, 4], vec![1, 1]).is_contiguous());
    assert!(!strided(vec![2, 3], vec![3]).is_contiguous());
    assert!(!strided(vec![2, 0, 3], vec![1, 3, 1]).is_contiguous());
    assert!(Layout::contiguous(vec![2, 0, 3]).is_empty());
    assert!(!Layout::contiguous(vec![]).is_empty());
}

#[test]
fn offsets_match_reference() {
    let cases = vec![
        Layout::contiguous(vec![]),
        Layout::contiguous(vec![2, 0, 3]),
        strided(vec![5], vec![3]),
        Layout::contiguous(vec![2, 3]).permute(&[1, 0]),
        strided(vec![2, 1, 3, 2], vec![100, 999, 0, 7]),
        // Rank 6 exercises heap-backed odometer coordinates.
        Layout::contiguous(vec![2, 3, 2, 2, 2, 3]).permute(&[2, 0, 4, 1, 5, 3]),
    ];
    for layout in cases {
        let want = ref_offsets(&layout);
        // Exercise Iterator::next via a plain for-loop.
        let mut via_next = Vec::new();
        for v in layout.offsets() {
            via_next.push(v);
        }
        assert_eq!(via_next, want);
        // Exercise Iterator::fold via fold accumulation.
        let via_fold = layout.offsets().fold(Vec::new(), |mut acc, v| {
            acc.push(v);
            acc
        });
        assert_eq!(via_fold, want);
    }
}

#[test]
fn packed_chunked_views() {
    let base = Layout::contiguous(vec![2, 3, 4]);
    let data: Vec<f32> = (0..2 * 3 * 4).map(|i| i as f32).collect();
    let t = Tensor::f32(vec![2, 3, 4], data);
    // Permuted outer axes with contiguous inner row.
    let p = t.view().permute(&[1, 0, 2]);
    assert_eq!(p.to_f32().unwrap(), ramp(&base.permute(&[1, 0, 2]), 0));
    // Sliced along innermost axis, contiguous sub-rows.
    let s = t.view().slice(2, 1, 2);
    let (sl, skip) = base.slice(2, 1, 2);
    assert_eq!(s.to_f32().unwrap(), ramp(&sl, skip));
    // Permuted inner axis: non-contiguous unit chunks.
    let q = t.view().permute(&[2, 0, 1]);
    assert_eq!(q.to_f32().unwrap(), ramp(&base.permute(&[2, 0, 1]), 0));
    // Empty strided slice returns empty packed bytes.
    let z = Tensor::zeros(vec![2, 3, 4], DType::F32);
    assert!(z.view().slice(1, 0, 0).packed().unwrap().is_empty());
}
