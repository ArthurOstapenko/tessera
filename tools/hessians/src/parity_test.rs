use crate::parity::{cosine_f64, dense_err, triu_err};

#[test]
fn metrics_match_naive() {
    let d = 17usize;
    let g: Vec<f32> = (0..d * d).map(|i| (i as f32 * 0.13).sin()).collect();
    let w: Vec<f32> = (0..d * d).map(|i| (i as f32 * 0.13).sin() + 0.01).collect();
    let (mut num, mut den, mut max_d) = (0.0f64, 0.0f64, 0.0f64);
    for (i, (&gv, &wv)) in g.iter().zip(&w).enumerate() {
        let (gf, wf) = (f64::from(gv), f64::from(wv));
        let diff = gf - wf;
        num += diff * diff;
        den += wf * wf;
        if i / d == i % d {
            max_d = max_d.max(diff.abs() / wf.abs().max(1e-12));
        }
    }
    let (gr, gd) = dense_err(&g, &w, d).unwrap();
    assert!((gr - (num / den).sqrt()).abs() < 1e-12);
    assert_eq!(gd, max_d);
    assert!(dense_err(&g, &w[..10], d).is_err());

    let (rows, td) = (3usize, 13usize);
    let tri = td * (td + 1) / 2;
    let gt: Vec<f32> = (0..rows * tri).map(|i| (i as f32 * 0.21).cos()).collect();
    let wt: Vec<f32> = (0..rows * tri)
        .map(|i| (i as f32 * 0.21).cos() - 0.02)
        .collect();
    let (mut tnum, mut tden, mut tmax) = (0.0f64, 0.0f64, 0.0f64);
    let mut idx = 0;
    for _ in 0..rows {
        for r in 0..td {
            for c in r..td {
                let (gf, wf) = (f64::from(gt[idx]), f64::from(wt[idx]));
                let diff = gf - wf;
                let wt_f = if r == c { 1.0 } else { 2.0 };
                tnum += wt_f * diff * diff;
                tden += wt_f * wf * wf;
                if r == c {
                    tmax = tmax.max(diff.abs() / wf.abs().max(1e-12));
                }
                idx += 1;
            }
        }
    }
    let (tr, td_err) = triu_err(&gt, &wt, rows).unwrap();
    assert!((tr - (tnum / tden).sqrt()).abs() < 1e-12);
    assert_eq!(td_err, tmax);
    assert!(triu_err(&gt, &wt, 0).is_err());

    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in g.iter().zip(&w) {
        let (af, bf) = (f64::from(a), f64::from(b));
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    assert!((cosine_f64(&g, &w) - dot / (na.sqrt() * nb.sqrt())).abs() < 1e-12);
    assert_eq!(cosine_f64(&[0.0; 11], &[0.0; 11]), 1.0);
}
