use tessera_interp::{Tensor, run};
use tessera_models_diffusion::flux_host::{
    positions, positions_3, positions_refs, shifted, sigmas, slot_bias,
};
use tessera_models_diffusion::flux2::{Config, LATENT, Stacks, TIME, program};
use tessera_testkit::{Noise, max_abs_diff, weights_with};

#[test]
fn diffusers_times() {
    let fitted = [1.0, 0.958_085, 0.883_982, 0.717_497, 0.0];
    let constant = [1.0, 0.954_107, 0.873_897, 0.697_885, 0.0];
    for (got, want) in [(sigmas(1024, 4), fitted), (shifted(6.93, 4), constant)] {
        for (got, want) in got.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{got} against {want}");
        }
    }
}

/// Text uses axis 3. Grids use row-major `(y, x)`.
#[test]
fn flux_positions() {
    let f2 = positions(2, [2, 3]);
    assert_eq!(f2[1], vec![0, 0, 0, 0, 0, 1, 1, 1]);
    assert_eq!(f2[3], vec![0, 1, 0, 0, 0, 0, 0, 0]);
    let grid = (0..6).map(|i| [0.0, (i / 3) as f32 / 2.0, (i % 3) as f32 / 2.0, 0.0]);
    let text = [[0.0; 4], [0.0, 0.0, 0.0, 1.0]];
    let want: Vec<[f32; 4]> = text.into_iter().chain(grid).collect();
    assert_eq!(positions_3(2, [2, 3]), want);
}

#[test]
fn cond_graph() {
    let ids = positions_refs(1, [1, 1], &[[10, 0, 0, 0], [10, 0, 1, 0]]);
    assert_eq!(ids[0], [0, 0, 10, 10]);
    let mk = |biased, share_cond| Config {
        hidden: 16,
        heads: 2,
        ffn: 32,
        text_dim: 8,
        text: 1,
        axes: [2; 4],
        eps: 1e-6,
        max_seqs: 2,
        max_rows: 1,
        model: Stacks {
            double: 1,
            single: 1,
            theta: 2000.0,
            max_cond: 2,
            biased,
            share_cond,
        },
    };
    let (g0, g1) = (program(&mk(false, false)), program(&mk(true, true)));
    let ws = weights_with(&g0, &mut Noise(7), |_| (0.0, 0.05));
    let mut base = vec![
        Tensor::f32(vec![2, 1, LATENT as usize], vec![0.1; 2 * LATENT as usize]),
        Tensor::f32(vec![2, 2, LATENT as usize], vec![0.2; 4 * LATENT as usize]),
        Tensor::f32(vec![2, 1, 8], vec![0.3; 16]),
        Tensor::f32(vec![2, TIME as usize], vec![0.4; 2 * TIME as usize]),
    ];
    base.extend(ids.iter().map(|a| Tensor::u32(vec![2, 4], a.repeat(2))));
    let y0 = run(&g0, &ws, 0, &base).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    base[1] = Tensor::f32(vec![1, 2, LATENT as usize], vec![0.2; 2 * LATENT as usize]);
    base.push(Tensor::f32(
        vec![2, 4, 1],
        slot_bias(1, 1, &[1.0, 1.0]).repeat(2),
    ));
    let y1 = run(&g1, &ws, 0, &base).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    assert!(max_abs_diff(&y0, &y1) < 1e-5);
}
