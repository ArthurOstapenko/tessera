use super::schedule::*;

/// `LogitNormalSchedule` values from the PyTorch reference at 1024x1024 and 2048x2048.
#[test]
fn schedule_matches_reference() {
    let cases: [(usize, [f64; 13]); 2] = [
        (
            1024,
            [
                0.00012339458044152707,
                0.008939369581639767,
                0.022460687905550003,
                0.04252630099654198,
                0.07137814909219742,
                0.11204332113265991,
                0.16846105456352234,
                0.24543489515781403,
                0.34809187054634094,
                0.48026734590530396,
                0.6410961151123047,
                0.8198251128196716,
                0.999447226524353,
            ],
        ),
        (
            2048,
            [
                0.00012339458044152707,
                0.006337682716548443,
                0.015987278893589973,
                0.03044991008937359,
                0.05154968425631523,
                0.08191476762294769,
                0.1253025084733963,
                0.18699073791503906,
                0.2740817964076996,
                0.39519059658050537,
                0.5581238865852356,
                0.7628899812698364,
                0.999447226524353,
            ],
        ),
    ];
    for (side, want) in cases {
        let sched =
            LogitNormalSchedule::for_resolution(side, side, TURBO_MU, TURBO_STD, TURBO_ALPHA);
        for (i, w) in want.iter().enumerate() {
            let got = f64::from(sched.at(i, TURBO_STEPS));
            assert_eq!(got, *w, "side {side} step {i}");
        }
    }
}

#[test]
fn ref_positions_anchor() {
    let pos = reference_position_ids(&[(2, 3), (2, 2)], 10);
    assert_eq!(pos.len(), 10);
    assert_eq!(pos[0], [10, 10, 10]);
    assert_eq!(pos[5], [10, 11, 12]);
    // Second image starts 1 + max(2, 3) past first.
    assert_eq!(pos[6], [14, 14, 14]);
    assert_eq!(pos[9], [14, 15, 15]);
}

#[test]
fn batch_output_sizes() {
    let (square, full) = ((1024, 1024), 4096 * 4096);
    let one = resolve_sizes(None, &[Some((1000, 750)), Some((1000, 750))], square, full);
    assert_eq!(one.unwrap(), ((992, 736), Some((1000, 750))));
    let none = resolve_sizes(None, &[None, None], square, full).unwrap();
    assert_eq!(none, (square, None));
    let ask = Some((512, 256));
    let asked = resolve_sizes(ask, &[Some((1000, 750)), None], square, full).unwrap();
    assert_eq!(asked, ((512, 256), None));
    for firsts in [
        [Some((1000, 750)), None],
        [Some((1000, 750)), Some((800, 800))],
    ] {
        let err = resolve_sizes(None, &firsts, square, full)
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("width and height are required"), "{err}");
    }
}

/// Edits fit the plan within 6:1 and restore the canvas.
#[test]
fn reference_output_sizes() {
    let cases = [
        ((4032, 3024), 1024 * 1024, (1152, 864), (4032, 3024)),
        ((6000, 4000), 1024 * 1024, (1248, 832), (6000, 4000)),
        ((8200, 1400), 4096 * 4096, (8192, 1376), (8200, 1400)),
        ((6144, 1024), 1536 * 1536, (3648, 608), (6144, 1024)),
        ((1024, 6144), 1536 * 1536, (608, 3648), (1024, 6144)),
        ((1550, 258), 4096 * 4096, (1536, 256), (1550, 258)),
    ];
    for (reference, most, generated, out) in cases {
        let got = resolve_sizes(None, &[Some(reference)], (1024, 1024), most).unwrap();
        assert_eq!(got, (generated, Some(out)), "{reference:?}");
    }
    let small = resolve_sizes(None, &[Some((4032, 3024))], (256, 256), 256 * 256);
    assert!(small.unwrap_err().to_string().contains("--image-size"));
    let pano = ((3680.0 * 640.0) / (7712.0 * 1339.0_f64)).sqrt();
    assert_eq!(fitted_reference(7712, 1339, pano), (3648, 608));
    assert_eq!(aspect_size((6, 1), 768 * 768), Ok((1824, 304)));
    for w in (256..12_000).step_by(97) {
        for h in (256..12_000).step_by(89) {
            for scale in [0.3, 0.5, 0.7] {
                let (fw, fh) = fitted_reference(w, h, scale);
                let most = scale.max(256.0 / w.min(h) as f64) + 1e-6;
                let fits = fw <= (w as f64 * most) as usize && fh <= (h as f64 * most) as usize;
                let ok = fits && check_references(&[(fw, fh)]).is_ok();
                assert!(ok || check_references(&[(w, h)]).is_err(), "{w}x{h}");
            }
        }
    }
}

#[test]
fn image_size_flag() {
    assert_eq!(plan_tokens(1024).unwrap(), 4096);
    assert_eq!(plan_tokens(4096).unwrap(), 65_536);
    for bad in [0, 128, 1000, 4112] {
        assert!(plan_tokens(bad).is_err(), "{bad}");
    }
}
