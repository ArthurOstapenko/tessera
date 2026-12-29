//! Ling DSpark speculative verification across group boundaries.

use tessera_engine::bailing;
use tessera_engine::testing::{host_settings, open_target, row};
use tessera_lower::{Backend, Pick, Settings};
use tessera_rules as _;
use tessera_testkit::Noise;

#[test]
fn ling_verify_across_groups() {
    // Preserve the mixer schedule and taps at reduced width.
    let mut c = bailing::Config::ling33_flash(1, 40);
    let small = bailing::Config::small_csa();
    c.index = small.index;
    c.base = small.base;
    let s = &mut c.base.stack;
    (s.layers, s.hidden, s.ffn, s.max_seqs, s.max_context) = (72, 16, 16, 1, 40);
    s.taps = vec![56, 64, 72];
    verify_groups(c, host_settings());
}

#[test]
fn ling_cuda_group_pool() {
    if !tessera_gpukit::testing::gpu_required(Backend::Cuda) {
        return;
    }
    tessera_gpukit::testing::require_gpu();
    let mut c = bailing::Config::small_csa();
    let s = &mut c.base.stack;
    (s.max_seqs, s.max_context, s.taps) = (1, 40, vec![1, 2, 4]);
    let mut settings = host_settings();
    settings.backend = Pick::Gpu(Backend::Cuda);
    verify_groups(c, settings);
}

fn verify_groups(c: bailing::Config, settings: Settings) {
    let width = (c.base.stack.hidden as usize) * c.base.stack.taps.len();
    let cuda = settings.gpu() == Some(Backend::Cuda);
    let same = |a: &[f32], b: &[f32]| {
        let diff = tessera_testkit::max_abs_diff(a, b);
        assert!(diff <= if cuda { 1e-5 } else { 0.0 }, "diff {diff}");
    };
    let g = bailing::stepper::<bailing::Moe>(&c);
    let w = tessera_testkit::weights_with(&g, &mut Noise(37), |_| {
        (0.0, if cuda { 0.125 } else { 1.0 })
    });
    let open = || open_target(&g, &w, 40, &settings);
    let (mut ar, mut spec) = (open(), open());
    let input = |i| row(0, i + 1, i);
    let prefix: Vec<_> = (0..10).map(input).collect();
    spec.step_taps(&prefix).unwrap();
    for r in prefix {
        ar.step_taps(&[r]).unwrap();
    }
    let mut pos = 10;
    for keep in [0, 1, 3, 5] {
        let before = spec.recurrent_state().unwrap();
        assert!(!before.is_empty());
        same(&ar.recurrent_state().unwrap(), &before);
        let rows: Vec<_> = (pos..pos + 5).map(input).collect();
        let (ids, taps) = spec.verify(&rows).unwrap();
        assert_eq!(spec.recurrent_state().unwrap(), before);
        if cuda {
            assert!(spec.kernels().contains_key("fast_group_pool"));
        }
        assert_eq!(taps.len(), rows.len() * width);
        if keep == 1 {
            spec.commit_rows(&[true, false, false, false, false])
                .unwrap();
        } else {
            spec.commit(keep).unwrap();
        }
        for (i, r) in rows.into_iter().take(keep).enumerate() {
            let (token, hidden) = ar.step_taps(&[r]).unwrap();
            assert_eq!(token, [ids[i]]);
            same(&hidden, &taps[i * width..(i + 1) * width]);
            pos += 1;
        }
        same(
            &spec.recurrent_state().unwrap(),
            &ar.recurrent_state().unwrap(),
        );
        // Overwrite rejected rows, then query across the next complete group.
        for _ in 0..4 {
            let r = [row(0, 61 - pos, pos)];
            let (got, a) = spec.step_taps(&r).unwrap();
            let (want, b) = ar.step_taps(&r).unwrap();
            assert_eq!(got, want);
            same(&a, &b);
            pos += 1;
        }
    }
}
