use crate::ideogram46::*;
use tessera_models_core::keys::{Keys, Offered};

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

fn read(json: &str) -> Result<Config, String> {
    let offer = Offered::parse("config.json", json)?;
    let mut keys = Keys::new(std::slice::from_ref(&offer));
    let config = Config::read(&mut keys, 1, 1);
    keys.finish().map_err(|e| e.to_string())?;
    Ok(config)
}

#[test]
fn config_needs_keys() {
    let full = r#"{"num_attention_heads":18,"attention_head_dim":256,"num_layers":34,
        "intermediate_size":12288,"adaln_dim":512,"in_channels":128,"ref_in_channels":512,
        "llm_features_dim":53248,"mrope_section":[24,20,20],"rope_theta":5000000,"norm_eps":1e-5}"#;
    assert_eq!(read(full).unwrap().mrope_section, [88, 20, 20]);
    let err = read(&full.replace(r#","rope_theta":5000000"#, "")).unwrap_err();
    assert!(err.contains("rope_theta"), "{err}");
    let err = read(&full.replace("[24,20,20]", "[24,100,40]")).unwrap_err();
    assert!(err.contains("mrope_section"), "{err}");
}
