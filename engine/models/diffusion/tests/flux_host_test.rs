use tessera_interp::{Tensor, run};
use tessera_models_diffusion::flux_host::{
    positions, positions_3, positions_refs, shifted, sigmas,
};
use tessera_models_diffusion::flux2::{Config, LATENT, Stacks, TIME, program};
use tessera_testkit::{Noise, weights_with};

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
    let cfg = Config {
        hidden: 16,
        heads: 2,
        ffn: 32,
        text_dim: 8,
        text: 1,
        axes: [2; 4],
        eps: 1e-6,
        max_seqs: 1,
        max_rows: 1,
        model: Stacks {
            double: 1,
            single: 1,
            theta: 2000.0,
            max_cond: 2,
        },
    };
    let g = program(&cfg);
    let ws = weights_with(&g, &mut Noise(7), |_| (0.0, 0.05));
    let mut ins = vec![
        Tensor::f32(vec![1, 1, LATENT as usize], vec![0.1; LATENT as usize]),
        Tensor::f32(vec![1, 2, LATENT as usize], vec![0.2; 2 * LATENT as usize]),
        Tensor::f32(vec![1, 1, 8], vec![0.3; 8]),
        Tensor::f32(vec![1, TIME as usize], vec![0.4; TIME as usize]),
    ];
    ins.extend(ids.into_iter().map(|a| Tensor::u32(vec![1, 4], a)));
    assert_eq!(
        run(&g, &ws, 0, &ins).unwrap()[0].shape,
        [1, 1, LATENT as usize]
    );
}
