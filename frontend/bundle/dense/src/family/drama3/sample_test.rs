use super::sample::{FrameSampling, RasRing, philox4x32_10, sample_main_ras, sample_residual};
use tessera_engine::drama3::Config;

#[test]
fn philox_and_ras_sampling() {
    // Known Philox4x32-10 zero-input test vector from Salmon et al.
    assert_eq!(
        philox4x32_10([0, 0, 0, 0], [0, 0]),
        [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
    );
    let sp = Config::small().special;
    let cands = sp.main_candidates();
    let mut logits = vec![-10.0f32; cands.len()];
    logits[2] = 5.0;
    logits[3] = 4.9;
    let mut ras = RasRing::default();
    let greedy = FrameSampling {
        temperature: 0.0,
        ..FrameSampling::default()
    };
    let (tok, c0, is_sem) = sample_main_ras(&logits, &cands, &mut ras, &greedy, 0, &sp, 16);
    assert_eq!((tok, c0, is_sem), (cands[2] as i32, 1, true));
    assert!(ras.contains(tok));

    // Stochastic draw is deterministic across identical seeds.
    let stoch = FrameSampling {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 4,
        repetition_penalty: 1.0,
        seed: 123,
    };
    let mut r1 = RasRing::default();
    let mut r2 = RasRing::default();
    assert_eq!(
        sample_main_ras(&logits, &cands, &mut r1, &stoch, 1, &sp, 16),
        sample_main_ras(&logits, &cands, &mut r2, &stoch, 1, &sp, 16)
    );

    let mut res_logits = vec![-5.0f32; 16];
    res_logits[7] = 3.0;
    assert_eq!(sample_residual(&res_logits, &greedy, 0, 1), 7);
}
