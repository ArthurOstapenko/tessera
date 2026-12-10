use crate::ideogram46::*;

#[test]
fn builds_cond_step() {
    let cfg = Config::small();
    let cond = cond_program(&cfg, 16, 8);
    assert_eq!(cond.entries.len(), 1);
    assert_eq!(cond.entries[0].outputs.len(), 3);
    let adaln = adaln_program(&cfg, 16);
    assert_eq!(adaln.entries.len(), 1);
    assert_eq!(adaln.entries[0].outputs.len(), (cfg.layers + 1) as usize);
    let step = step_program(&cfg);
    assert_eq!(step.entries.len(), 1);
    assert_eq!(step.entries[0].outputs.len(), 1);
}

#[test]
fn sinusoidal_matches_reference_bounds() {
    let s0 = sinusoidal(0.0, 8);
    assert_eq!(&s0[..4], &[0.0; 4]);
    assert_eq!(&s0[4..], &[1.0; 4]);
    let s1 = sinusoidal(1.0, 8);
    assert!((s1[0] - 1e4_f32.sin()).abs() < 1e-5);
    assert!((s1[3] - 1.0_f32.sin()).abs() < 1e-5);
    assert!((s1[7] - 1.0_f32.cos()).abs() < 1e-5);
}
