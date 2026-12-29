use crate::{hy4_dfly, mtp_test::MockOffer};
use tessera_bundle_core::testing::rule_slices;
use tessera_checkpoint::Stored;
use tessera_engine::PathSeg::{Field, Index};
use tessera_engine::dflash::DraftQuant::*;
use tessera_engine::hy4::dfly::{DflyConfig, DflyCorrection::Logit, stepper};

#[test]
fn dfly_quant_pins() {
    let mut c = DflyConfig::small_v21();
    (c.layers, c.vocab, c.hidden, c.v_head, c.target_kv_layers) = (1, 256, 256, 64, vec![7]);
    (c.q_lora, c.kv_lora, c.intermediate) = (256, 64, 256);
    (c.kfly_hid_ffn, c.kfly_kv_ffn) = (256, 64);
    if let Logit {
        intermediate, rank, ..
    } = &mut c.correction
    {
        (*intermediate, *rank) = (256, 128);
    }
    let (g, r) = (stepper(&c), hy4_dfly::rules_for(&c));
    let vp = |s: &str| s.ends_with("sinks") || s.ends_with("slot_scale");
    let off = MockOffer(rule_slices(&g, &r, Stored::BF16, vp));
    let seg = |s: &str| s.parse::<u32>().map(Index).unwrap_or(Field(s.into()));
    let ps = "layers.0.o layers.0.kv_b mtp_eh_proj lc_down lc_out_proj head kfly_ad.hid_gate";
    let ks: Vec<_> = ps
        .split(' ')
        .map(|p| p.split('.').map(seg).collect::<Vec<_>>())
        .collect();
    let (b, m, i8, i4) = ("bf16", "mxfp8", "int8_g64", "int4_g32");
    let chk = |q, h, w: [&str; 7]| {
        let p = hy4_dfly::draft_pins(&g, &off, 1, &[&r], q, h).unwrap();
        assert_eq!(ks.iter().map(|k| p.form(k).name()).collect::<Vec<_>>(), w);
    };
    chk(Bf16, None, [b, b, b, b, b, b, b]);
    chk(MxFp8, None, [m, b, m, b, b, m, b]);
    chk(MxFp8All, None, [m, i8, m, m, b, m, m]);
    chk(Int4, None, [i4, i8, m, m, i4, i4, b]);
    chk(Int4, Some("q4_0"), [i4, i8, m, m, i4, "q4_0", b]);
    chk(Int4, Some("native"), [i4, i8, m, m, i4, b, b]);
    chk(Int4All, None, [i4, i8, i4, i4, i4, i4, i4]);
}
