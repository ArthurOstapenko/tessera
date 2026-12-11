//! Ideogram 4.6 tap permutation and FP8 weight tests.
use super::ideogram46::{RowFp8, fp8_rows, permute_bytes, permute_cols, stage_bytes};
use tessera_bundle_core::testing::St;
use tessera_engine::mxfp8_rs::assemble;
use tessera_testkit::Scratch;

#[test]
fn permutes_taps() {
    // Two rows of `(h_dim=2, taps=3)` become `(taps, h_dim)`.
    let src: Vec<u32> = (0..12).collect();
    let want = [0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11];
    assert_eq!(permute_cols(&src, 6, 3).unwrap(), want);
    assert!(permute_cols(&src, 6, 4).is_err());
    assert!(permute_cols(&src[..10], 6, 3).is_err());
    assert!(permute_bytes(&[0u8; 12], 6, 3, 3).is_err());
}

#[test]
fn reads_fp8_rows() {
    let dir = Scratch::new("ideo_rows");
    let codes: Vec<u8> = (0..512).map(|i| (i % 120) as u8).collect();
    let mut st = St::default();
    st.raw("l.0.attention.qkv.weight", "F8_E4M3", &[2, 256], &codes);
    st.f32(
        "l.0.attention.qkv.weight_scale",
        &[2],
        &[1.0 + 3.0 / 512.0, 0.25],
    );
    st.write(&dir.join("transformer/a.safetensors"));
    assert!(fp8_rows(&dir).unwrap());
    let rows = RowFp8::open(&dir.join("transformer")).unwrap();
    let want = assemble(256, &codes, &[1.0 + 1.0 / 128.0, 0.25]);
    assert_eq!(rows.bytes("l.0.attention.qkv.weight").unwrap(), want);
    st.zeros("l.0.feed_forward.w1.weight", "BF16", &[2, 256]);
    st.write(&dir.join("transformer/a.safetensors"));
    assert!(!fp8_rows(&dir).unwrap());
    let mut te = St::default();
    te.zeros("language_model.layers.0.q.weight", "BF16", &[2, 256]);
    te.zeros("language_model.embed_tokens.weight", "BF16", &[2, 256]);
    te.zeros("visual.blocks.0.w", "BF16", &[2, 256]);
    te.write(&dir.join("text_encoder/a.safetensors"));
    St::default()
        .zeros("z", "BF16", &[4])
        .write(&dir.join("vae/a.safetensors"));
    // 33 bytes per 32 FP8 codes, no vision tower.
    let got =
        ["fp8", "bf16"].map(|dit| stage_bytes(&dir, dit, "bf16").unwrap().iter().sum::<u64>());
    assert_eq!(got, [2 * 528 + 2 * 1024 + 8, 4 * 1024 + 8]);
}

#[test]
fn sizes_nvfp4_options() {
    let dir = Scratch::new("ideo_fp4");
    let mut st = St::default();
    for l in 0..4 {
        st.zeros(
            &format!("layers.{l}.attention.qkv.weight"),
            "BF16",
            &[16, 256],
        );
        st.zeros(
            &format!("layers.{l}.feed_forward.w2.weight"),
            "BF16",
            &[16, 256],
        );
    }
    st.zeros("llm_cond_proj.weight", "BF16", &[16, 256]);
    st.write(&dir.join("transformer/a.safetensors"));
    for sub in ["text_encoder", "vae"] {
        let mut z = St::default();
        z.zeros("z", "BF16", &[4]);
        z.write(&dir.join(sub).join("a.safetensors"));
    }
    // 4096 elements: 2304 bytes as NVFP4, 4224 as MXFP8.
    let opts = [
        ("nvfp4", 4),
        ("nvfp4:edge=0:mx=w2", 4),
        ("nvfp4:edge=2", 0),
        ("nvfp4:edge=0", 8),
    ];
    for (dit, fp4) in opts {
        let want = fp4 * 2304 + (9 - fp4) * 4224 + 16;
        let got: u64 = stage_bytes(&dir, dit, "bf16").unwrap().iter().sum();
        assert_eq!(got, want, "{dit}");
    }
    for bad in ["nvfp4:edge=x", "nvfp4:mx=q", "nvfp4:fast", "fp4"] {
        assert!(stage_bytes(&dir, bad, "bf16").is_err(), "{bad}");
    }
}
