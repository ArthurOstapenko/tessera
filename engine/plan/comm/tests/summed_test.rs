use tessera_engine_comm::summed;

#[test]
fn summed_rank_order() {
    // Non-associative values verify exact left-to-right rank order.
    let order = [[1e8f32, -1e8], [1.0, 1e8], [-1e8, 1.0], [2.0, -1.0]];
    let got = summed(order.iter().map(|p| &p[..]), |x| x);
    assert_eq!(got, [2.0, 0.0]);

    for k in [1usize, 2, 3, 4, 5, 8, 10] {
        for len in [0usize, 1, 4095, 4096, 4097, 9000] {
            let parts: Vec<Vec<f32>> = (0..k)
                .map(|r| {
                    (0..len)
                        .map(|i| ((i * 13 + r * 31) as f32) * 0.003 - 10.0)
                        .collect()
                })
                .collect();
            let got = summed(parts.iter().map(Vec::as_slice), |x| (x * 0.5).round());
            let mut want: Vec<f32> = parts[0].iter().map(|&x| (x * 0.5).round()).collect();
            for p in &parts[1..] {
                for (a, &b) in want.iter_mut().zip(p) {
                    *a += (b * 0.5).round();
                }
            }
            assert_eq!(got.len(), want.len());
            for (a, b) in got.iter().zip(&want) {
                assert_eq!(a.to_bits(), b.to_bits(), "k={k} len={len}");
            }
        }
    }
}
