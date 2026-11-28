use crate::forward::top_picks;

fn naive(last: &[f32], top: usize) -> Vec<(usize, f32)> {
    let most = last.iter().fold(f32::MIN, |m, v| m.max(*v));
    let total: f32 = last.iter().map(|v| (v - most).exp()).sum();
    let mut order: Vec<usize> = (0..last.len()).collect();
    order.sort_by(|a, b| last[*b].total_cmp(&last[*a]));
    order[..top.min(last.len())]
        .iter()
        .map(|&id| (id, (last[id] - most).exp() / total))
        .collect()
}

#[test]
fn matches_full_sort() {
    let cases: &[&[f32]] = &[
        &[],
        &[1.0],
        &[3.0; 7],
        &[-0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -1.0],
        &[
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
            1.0,
            2.0,
            f32::INFINITY,
            2.0,
        ],
    ];
    for &xs in cases {
        let got = top_picks(xs, 5);
        let want = naive(xs, 5);
        assert_eq!(got.len(), want.len());
        for ((gi, gp), (wi, wp)) in got.into_iter().zip(want) {
            assert_eq!(gi, wi);
            assert_eq!(gp.to_bits(), wp.to_bits());
        }
    }
    let mut s = 0x1234_5678_9abc_def0u64;
    let logits: Vec<f32> = (0..4096)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u32 << 24) as f32) * 20.0 - 10.0
        })
        .collect();
    assert_eq!(top_picks(&logits, 5), naive(&logits, 5));
}
