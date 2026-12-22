//! Offline lowering and bit-exact parity tests for hoisted projections.

use tessera_graph::DimName::{Context, Picks, Rows, Seqs};
use tessera_models::{dflash, gemma4, glm53f, hy4, inkling2, kimi_k31, mistral5, qwen4_exp};
use tessera_parity::{
    assert_bit_exact, check_bf16_mxfp8, check_dflash_entry1, check_dflash_lower, check_dflash_tp2,
    check_dfly_lower, check_entry1_parity, check_kda_multi, check_mistral5_lower,
    check_rocm_narrow, check_rocm_pairs, check_trellis_geglu,
};
use tessera_trace::{Linear, Norm, Rotated};

const SPEC: dflash::TargetSpec = dflash::TargetSpec {
    hidden: 512,
    vocab: 1024,
    layers: 4,
    tied: false,
};

#[test]
fn hoist_dense_lower() {
    let mut dc = dflash::Config::toy(&SPEC, 4, 0, 2, 64);
    (dc.stack.heads, dc.stack.head_dim, dc.kv_heads, dc.stack.ffn) = (4, 128, 2, 1024);
    let dsz = [(Seqs, 1), (Rows, 4), (Context, 64), (Picks, 1)];
    check_dflash_lower(
        &dflash::stepper::<Norm>(&dc),
        &dflash::stepper_rotated::<Norm>(&dc),
        &dsz,
    );

    for tied in [false, true] {
        let mut c = gemma4::small();
        (c.stack.hidden, c.stack.heads, c.stack.head_dim, c.stack.ffn) = (512, 4, 128, 1024);
        (c.kv_heads, c.full_kv_heads, c.full_head_dim, c.k_eq_v) = (2, 2, 128, tied);
        check_bf16_mxfp8(
            &gemma4::stepper::<Linear>(&c),
            &["sm_121"],
            [6, 2, 2],
            &[("kv_norm_scatter", 4), ("norm_rope_cuda", 4)],
        );
        check_trellis_geglu(&gemma4::stepper::<Rotated>(&c), 6, 4);
    }

    let mut q4 = qwen4_exp::Config::qwen4_35b_a3b(1, 64);
    (q4.stack.vocab, q4.stack.hidden, q4.stack.layers) = (1024, 512, 2);
    q4.layers.truncate(2);
    (q4.stack.heads, q4.stack.head_dim, q4.kv_heads, q4.hc_rank) = (4, 128, 2, 64);
    (q4.experts, q4.top_k, q4.shared_ffn, q4.stack.ffn) = (4, 2, 256, 256);
    (
        q4.linear.key_heads,
        q4.linear.value_heads,
        q4.linear.key_dim,
        q4.linear.value_dim,
    ) = (4, 4, 64, 64);
    q4.ple = Some(qwen4_exp::Ple {
        layers: vec![1],
        dim: 512,
        window: 4,
        dilation: 3,
        heads: 4,
        ngram_vocab_size_base: 1024,
        seed: 1234,
    });
    check_bf16_mxfp8(
        &qwen4_exp::stepper::<qwen4_exp::Moe>(&q4),
        &["sm_121"],
        [9, 3, 3],
        &[("norm_gate_cuda", 2)],
    );
}

#[test]
fn hoist_moe_lower() {
    let mut m5 = mistral5::Config::nano(1, 64);
    let mqa = *m5
        .blocks
        .iter()
        .find(|b| b.mixer != m5.blocks[0].mixer)
        .unwrap();
    m5.blocks = vec![m5.blocks[0], mqa];
    check_mistral5_lower(&mistral5::stepper::<mistral5::Moe>(&m5));

    let mut gc = glm53f::Config::glm53f_small();
    (
        gc.stack.hidden,
        gc.stack.ffn,
        gc.dense_ffn,
        gc.q_latent,
        gc.latent,
    ) = (512, 512, 512, 256, 256);
    (
        gc.nope,
        gc.stack.head_dim,
        gc.stack.heads,
        gc.kda.heads,
        gc.kda.head_dim,
    ) = (64, 64, 8, 8, 64);
    (gc.index.heads, gc.index.dim) = (8, 64);
    check_kda_multi(&glm53f::stepper::<glm53f::Plain>(&gc), 1, 2, 5);

    for (std, wb, wm) in [(false, 4, 3), (true, 5, 5)] {
        let mut hc = if std {
            hy4::Config::hy4_full_small()
        } else {
            hy4::Config::hy4_small_sparse()
        };
        (
            hc.stack.hidden,
            hc.routed_hidden,
            hc.dense_ffn,
            hc.stack.ffn,
        ) = (512, if std { 512 } else { 256 }, 512, 256);
        (
            hc.q_latent,
            hc.latent,
            hc.nope,
            hc.rope,
            hc.stack.head_dim,
            hc.stack.heads,
        ) = (256, 256, 64, 32, 64, 8);
        match &mut hc.index {
            Some(hy4::IndexKind::Compressed(ix)) => (ix.heads, ix.dim) = (16, 64),
            Some(hy4::IndexKind::Standard(ix)) => (ix.heads, ix.dim) = (16, 64),
            None => {}
        }
        check_bf16_mxfp8(
            &hy4::stepper::<hy4::PlainLatent>(&hc),
            &["sm_121", "sm_120"],
            [wb, wm, wm],
            &[],
        );
    }

    let mut dfc = hy4::dfly::DflyConfig::small();
    (dfc.hidden, dfc.q_lora, dfc.kv_lora, dfc.nope, dfc.rope) = (512, 256, 256, 64, 32);
    (dfc.v_head, dfc.heads, dfc.intermediate, dfc.hc_intermediate) = (64, 8, 512, 512);
    check_dfly_lower(
        &hy4::dfly::stepper(&dfc),
        &[(Seqs, 1), (Rows, 4), (Context, 64), (Picks, 1)],
    );

    let mut ic = inkling2::Config::small();
    (
        ic.stack.hidden,
        ic.stack.heads,
        ic.stack.head_dim,
        ic.kv_heads,
        ic.d_rel,
        ic.stack.ffn,
    ) = (512, 4, 128, 2, 64, 256);
    check_bf16_mxfp8(
        &inkling2::stepper::<inkling2::Plain>(&ic),
        &["sm_121"],
        [32, 16, 16],
        &[("kv_norm_scatter", 32)],
    );

    let mut kc = kimi_k31::Config::kimi_k31_small();
    (kc.stack.hidden, kc.q_latent, kc.latent, kc.nope, kc.rope) = (512, 256, 256, 64, 32);
    (
        kc.stack.head_dim,
        kc.stack.heads,
        kc.dense_ffn,
        kc.stack.ffn,
    ) = (64, 8, 512, 256);
    check_kda_multi(&kimi_k31::stepper::<kimi_k31::Moe>(&kc), 3, 4, 5);
}

#[test]
fn hoist_rocm_bf16() {
    let mut gc = glm53f::Config::glm53f(2, 128);
    (gc.stack.layers, gc.is_kda, gc.dense_layers) = (2, vec![true, false], 1);
    check_rocm_narrow(
        &glm53f::stepper::<glm53f::Plain>(&gc),
        ".indexer.weights_proj",
        1,
    );

    let mut hf = hy4::Config::hy4_flash(2, 128);
    (hf.stack.layers, hf.engram) = (2, None);
    hf.swa_pattern.truncate(2);
    check_rocm_narrow(&hy4::stepper::<hy4::PlainLatent>(&hf), ".head_w", 2);

    let mut hs = hy4::Config::hy4_full(2, 128);
    hs.stack.layers = 2;
    hs.swa_pattern.truncate(2);
    if let Some(hy4::IndexKind::Standard(ix)) = &mut hs.index {
        ix.full_layers.truncate(2);
    }
    check_rocm_narrow(&hy4::stepper::<hy4::PlainLatent>(&hs), ".weights", 2);

    let mut ic = inkling2::Config::mini(2, 128);
    (ic.stack.layers, ic.global) = (2, vec![true, false]);
    (ic.loop_start, ic.loop_end, ic.loop_passes) = (0, 0, 1);
    let ig = inkling2::stepper::<inkling2::Plain>(&ic);
    check_rocm_narrow(&ig, ".attn.sink", 2);
    check_rocm_pairs(
        &ig,
        &[(".attn.k_wproj", ".attn.wk"), (".attn.v_wproj", ".attn.wv")],
    );
}

#[test]
fn hoist_bit_exact() {
    let mut g4t = gemma4::small();
    g4t.k_eq_v = true;
    let mut q4p = qwen4_exp::Config::moe_tiny();
    q4p.ple = Some(qwen4_exp::Ple {
        layers: vec![1],
        dim: 32,
        window: 4,
        dilation: 3,
        heads: 4,
        ngram_vocab_size_base: 128,
        seed: 7,
    });
    assert_bit_exact(&[
        (
            "gemma4_own",
            gemma4::program::<Linear>(&gemma4::small()),
            0x36ee_6211_c3f5_eaea,
        ),
        (
            "gemma4_tied",
            gemma4::program::<Linear>(&g4t),
            0x5fb3_9554_0805_ed74,
        ),
        (
            "qwen4_ple",
            qwen4_exp::program::<qwen4_exp::Moe>(&q4p),
            0x4eb0_6630_ffaf_df5f,
        ),
        (
            "mistral5",
            mistral5::program::<mistral5::Moe>(&mistral5::Config::mistral5_small()),
            0x7141_ee2a_595b_5f61,
        ),
        (
            "glm53f",
            glm53f::program::<glm53f::Plain>(&glm53f::Config::glm53f_small()),
            0x9a52_aec2_9918_bdab,
        ),
        (
            "hy4_comp",
            hy4::program::<hy4::PlainLatent>(&hy4::Config::hy4_small_sparse()),
            0x01dc_bd25_c8eb_a486,
        ),
        (
            "hy4_std",
            hy4::program::<hy4::PlainLatent>(&hy4::Config::hy4_full_small()),
            0xe13d_7008_4c86_5a21,
        ),
        (
            "inkling2",
            inkling2::program::<inkling2::Plain>(&inkling2::Config::small()),
            0x781a_a9d3_15a5_96b6,
        ),
        (
            "kimi_k31",
            kimi_k31::program::<kimi_k31::Moe>(&kimi_k31::Config::kimi_k31_small()),
            0x2590_5615_958e_4a72,
        ),
    ]);
}

#[test]
fn dflash_entry1_scatter() {
    use tessera_graph::{DType, Parts};
    let mk_cfg = |causal: bool, swa: Option<u64>, head_dim: u64, no_rope: Vec<u64>| {
        let mut c = dflash::Config::toy(&SPEC, 4, 0, 4, 64);
        (c.stack.layers, c.stack.heads, c.stack.head_dim) = (2, 512 / head_dim, head_dim);
        (c.kv_heads, c.stack.ffn, c.causal) = (2, 1024, causal);
        (c.sliding_window, c.no_rope_layers) = (swa, no_rope);
        c
    };
    let sz1 = [(Seqs, 2), (Rows, 4), (Context, 64), (Picks, 1)];
    let sz2 = [(Seqs, 2), (Rows, 4), (Context, 64), (Picks, 2)];
    let stepper = |causal, swa, head_dim, no_rope| {
        dflash::stepper::<Norm>(&mk_cfg(causal, swa, head_dim, no_rope))
    };
    let causal = stepper(true, None, 128, vec![]);
    let swa = stepper(false, Some(16), 128, vec![]);
    let host = dflash::stepper_host_embed::<Norm>(&mk_cfg(true, None, 128, vec![]));
    let narrow = stepper(true, None, 64, vec![]);
    let no_rope = stepper(true, None, 128, vec![1]);
    let lowers = [
        (&causal, &sz1, 2, 0, true),
        (&causal, &sz2, 2, 0, false),
        (&host, &sz1, 2, 0, false),
        (&narrow, &sz1, 2, 0, false),
        (&swa, &sz1, 2, 0, false),
        (&swa, &sz2, 2, 0, false),
        (&no_rope, &sz1, 1, 1, false),
    ];
    for (g, sz, rope, plain, entries) in lowers {
        check_dflash_entry1(g, sz, rope, plain, entries);
    }
    let tp2 = tessera_models::dflash_shard::shard(&causal, &Parts::even(2), &|_, _, _, _| true)
        .unwrap()
        .graph
        .wired(DType::Bf16);
    check_dflash_tp2(&tp2, &sz1, 2);
    let small_spec = dflash::TargetSpec {
        hidden: 16,
        vocab: 32,
        layers: 2,
        tied: false,
    };
    // Each case picks as many blocks as it has slots.
    let cases = [
        (true, None, vec![], 1, false),
        (true, None, vec![], 2, false),
        (false, Some(8), vec![], 1, false),
        (true, None, vec![1], 1, false),
        (true, None, vec![], 1, true),
    ];
    let wants = [
        (0xb3d6_c457_1bb0_8939, 0x5b0e_bb45_72a8_771c),
        (0x34e7_90e6_cfff_fd8d, 0x1b6e_b591_55a0_7a23),
        (0xa0f5_e5cc_c7f9_c2e4, 0x6f64_f93f_2eb1_5831),
        (0xd7d2_efcf_f834_a912, 0xfd73_e274_0874_ff93),
        (0x47f4_f7ff_0913_8d4f, 0x7c45_db9c_d2ee_055d),
    ];
    for ((causal, swa, no_rope, slots, host), want) in cases.into_iter().zip(wants) {
        let mut c = dflash::Config::toy(&small_spec, 4, 31, slots, 32);
        (c.stack.layers, c.causal, c.sliding_window, c.no_rope_layers) = (2, causal, swa, no_rope);
        let g = if host {
            dflash::stepper_host_embed::<Norm>(&c)
        } else {
            dflash::stepper::<Norm>(&c)
        };
        let (block, tw) = (c.block_size as usize, c.tap_width() as usize);
        let noncausal = !causal && swa.is_some();
        check_entry1_parity(&g, (block, tw, slots as usize, noncausal, host), want);
    }
}
