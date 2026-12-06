use tessera_testkit::{argmax, cosine_f32, max_abs_diff};

fn ref_argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

#[test]
fn argmax_edges() {
    let cases: &[Vec<f32>] = &[
        vec![42.0],
        vec![-0.0, 0.0, -0.0],
        vec![0.0, -0.0, 0.0],
        vec![1.0, 3.0, 3.0, 2.0],
        // NaN inside a 16-element block wins via total_cmp.
        {
            let mut v = vec![10.0; 37];
            v[20] = f32::NAN;
            v[36] = f32::INFINITY;
            v
        },
        // Negative NaN loses to finite values under total_cmp.
        {
            let mut v = vec![-100.0; 35];
            v[0] = -f32::NAN;
            v[34] = -50.0;
            v
        },
        // Peak in tail after full 16-element blocks.
        (0..53).map(|i| i as f32).collect(),
    ];
    for row in cases {
        assert_eq!(
            argmax(row),
            ref_argmax(row),
            "mismatch on len {}",
            row.len()
        );
    }
}

#[test]
fn cosine_lengths() {
    assert_eq!(cosine_f32(&[0.0; 19], &[0.0; 19]), 1.0);
    for n in [1usize, 7, 8, 9, 1003] {
        let a: Vec<f32> = (0..n).map(|i| ((i as f32 + 1.0) * 0.13).sin()).collect();
        let b: Vec<f32> = (0..n)
            .map(|i| ((i as f32 + 1.0) * 0.13 + 0.4).cos())
            .collect();
        let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(&b) {
            d += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        let want = (d / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0) as f32;
        assert!((cosine_f32(&a, &b) - want).abs() < 1e-5, "len {n}");
    }
}

#[test]
#[should_panic(expected = "element 1")]
fn diff_refuses_nan() {
    max_abs_diff(&[1.0, f32::NAN, 2.0], &[1.0, 1.0, 2.0]);
}

#[test]
fn diff_equal_infinities() {
    let inf = f32::NEG_INFINITY;
    assert_eq!(max_abs_diff(&[inf, 1.0], &[inf, 1.5]), 0.5);
}
