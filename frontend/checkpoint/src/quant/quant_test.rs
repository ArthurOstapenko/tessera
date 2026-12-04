use crate::quant::{Quant, Scheme};
use crate::{File, Offer, Shards, Stored};
use std::path::PathBuf;
use tessera_engine::storage::Form;
use tessera_engine::{Bf16, E4M3, block};

struct TensorSpec<'a> {
    name: &'a str,
    dtype: &'a str,
    shape: &'a [usize],
    data: Vec<u8>,
}

fn spec<'a>(name: &'a str, dtype: &'a str, shape: &'a [usize], data: Vec<u8>) -> TensorSpec<'a> {
    TensorSpec {
        name,
        dtype,
        shape,
        data,
    }
}

/// Writes one safetensors file from raw tensor specs.
fn write_st(path: &std::path::Path, tensors: &[TensorSpec<'_>]) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for t in tensors {
        let start = data.len();
        data.extend_from_slice(&t.data);
        let end = data.len();
        header.insert(
            t.name.to_string(),
            serde_json::json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let json = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&json);
    bytes.extend_from_slice(&data);
    std::fs::write(path, bytes).unwrap();
}

/// Builds a safetensors directory with optional `config.json`.
fn stage_dir(tag: &str, config: Option<&str>, tensors: &[TensorSpec<'_>]) -> PathBuf {
    let dir = tessera_testkit::stage(&format!("quant_{tag}.stamp"), b"")
        .parent()
        .unwrap()
        .join(format!("quant_{tag}_dir"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    if let Some(cfg) = config {
        std::fs::write(dir.join("config.json"), cfg).unwrap();
    }
    write_st(&dir.join("model.safetensors"), tensors);
    dir
}

/// Splits interleaved block bytes into `(head, scales, codes)`.
fn split_blocks(
    packed: &[u8],
    head_bytes: usize,
    scale_bytes: usize,
    code_bytes: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let head = packed[..head_bytes].to_vec();
    let stride = scale_bytes + code_bytes;
    let groups = (packed.len() - head_bytes) / stride;
    let mut scales = Vec::with_capacity(groups * scale_bytes);
    let mut codes = Vec::with_capacity(groups * code_bytes);
    for g in 0..groups {
        let at = head_bytes + g * stride;
        scales.extend_from_slice(&packed[at..at + scale_bytes]);
        codes.extend_from_slice(&packed[at + scale_bytes..at + stride]);
    }
    (head, scales, codes)
}

fn sample_data(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            sign * (((i * 29 + 7) % 100) as f32 / 25.0)
        })
        .collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| Bf16::from(v).0.to_le_bytes())
        .collect()
}

fn verify_block_pair(offer: &dyn Offer, name: &str, want: &[u8], row_bytes: usize, head: usize) {
    assert_eq!(offer.packed(name).unwrap(), want);
    let mut want_rows = want[..head].to_vec();
    want_rows.extend_from_slice(&want[head + row_bytes..head + 3 * row_bytes]);
    assert_eq!(offer.packed_rows(name, (1, 2)).unwrap(), want_rows);
    assert_eq!(offer.packed_axis(name, 0, (1, 2)).unwrap(), want_rows);
    assert!(offer.filed(name).is_none());
}

#[test]
fn parses_quant_schemes() {
    assert_eq!(
        Scheme::parse(
            r#"{"quantization_config":{"quant_method":"fp8","weight_block_size":[128,128]}}"#
        ),
        Some(Scheme::Fp8 {
            block: Some([128, 128])
        })
    );
    assert_eq!(
        Scheme::parse(r#"{"text_config":{"quantization_config":{"quant_method":"mxfp4"}}}"#),
        Some(Scheme::MxFp4)
    );
    assert_eq!(
        Scheme::parse(
            r#"{"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}}"#
        ),
        Some(Scheme::NvFp4)
    );
    assert_eq!(
        Scheme::parse(r#"{"quantization_config":{"quant_method":"compressed-tensors"}}"#),
        Some(Scheme::Mixed)
    );
    assert_eq!(
        Scheme::parse_hf_quant(r#"{"quantization":{"quant_algo":"MIXED_PRECISION"}}"#),
        Some(Scheme::Mixed)
    );
    assert_eq!(
        Scheme::parse_hf_quant(r#"{"quantization":{"quant_algo":"NVFP4"}}"#),
        Some(Scheme::NvFp4)
    );
    assert_eq!(Scheme::parse(r#"{"hidden_size":64}"#), None);
}

#[test]
fn pairs_quant_forms() {
    let vals = sample_data(4 * 64);
    let mxfp8_want = block::MXFP8.pack(&vals);
    let (_, mx8_s, mx8_c) = split_blocks(&mxfp8_want, 0, 1, 32);
    let mxfp4_want = block::MXFP4.pack(&vals);
    let (_, mx4_s, mx4_c) = split_blocks(&mxfp4_want, 0, 1, 16);
    let nvfp4_want = block::NVFP4.pack(&vals);
    let (nv_h, nv_s, nv_c) = split_blocks(&nvfp4_want, 4, 1, 8);
    let inv_head = (1.0f32 / f32::from_le_bytes(nv_h.clone().try_into().unwrap()))
        .to_le_bytes()
        .to_vec();
    let fp8_codes: Vec<u8> = (0..4 * 4).map(|i| E4M3::from((i as f32) - 7.5).0).collect();
    let fp8_scales: Vec<u8> = [0.5f32, 2.0, 1.5, 0.25]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let norm = bf16_bytes(&[1.0, 2.0, 3.0, 4.0]);

    let cfg = r#"{"quantization_config":{"quant_method":"compressed-tensors"}}"#;
    let dir = stage_dir(
        "mixed",
        Some(cfg),
        &[
            spec("l0.q_proj.weight", "F8_E4M3", &[4, 64], mx8_c),
            spec("l0.q_proj.weight_scale", "U8", &[4, 2], mx8_s),
            spec("l0.k_proj_blocks", "U8", &[4, 2, 16], mx4_c),
            spec("l0.k_proj_scales", "U8", &[4, 2], mx4_s),
            spec("l0.v_proj.weight_packed", "U8", &[4, 32], nv_c.clone()),
            spec("l0.v_proj.weight_scale", "F8_E4M3", &[4, 4], nv_s.clone()),
            spec("l0.v_proj.weight_scale_2", "F32", &[1], nv_h),
            spec("l0.o_proj.weight", "U8", &[4, 32], nv_c),
            spec("l0.o_proj.weight_scale", "F8_E4M3", &[4, 4], nv_s),
            spec("l0.o_proj.weight_global_scale", "F32", &[1], inv_head),
            spec("l0.gate_proj.weight", "F8_E4M3", &[4, 4], fp8_codes.clone()),
            spec("l0.gate_proj.weight_scale_inv", "F32", &[2, 2], fp8_scales),
            spec("l0.norm.weight", "BF16", &[4], norm.clone()),
        ],
    );

    let offer = crate::open(&dir, None).unwrap();
    let slices = offer.slices();
    let find = |n: &str| slices.iter().find(|s| s.name == n).unwrap().clone();
    assert_eq!(slices.len(), 6);
    assert_eq!(find("l0.q_proj.weight").stored, Stored::Form(&block::MXFP8));
    assert_eq!(find("l0.k_proj.weight").stored, Stored::Form(&block::MXFP4));
    assert_eq!(find("l0.v_proj.weight").stored, Stored::Form(&block::NVFP4));
    assert_eq!(find("l0.o_proj.weight").stored, Stored::Form(&block::NVFP4));
    assert_eq!(find("l0.gate_proj.weight").stored, Stored::BF16);
    assert_eq!(find("l0.norm.weight").stored, Stored::BF16);
    assert_eq!(find("l0.k_proj.weight").shape, vec![4, 64]);
    assert_eq!(find("l0.v_proj.weight").shape, vec![4, 64]);

    verify_block_pair(&*offer, "l0.q_proj.weight", &mxfp8_want, 2 * 33, 0);
    verify_block_pair(&*offer, "l0.k_proj.weight", &mxfp4_want, 2 * 17, 0);
    verify_block_pair(&*offer, "l0.v_proj.weight", &nvfp4_want, 4 * 9, 4);
    assert_eq!(
        offer.floats("l0.o_proj.weight").unwrap(),
        block::NVFP4.unpack_all(&nvfp4_want)
    );

    let col_share = offer.packed_axis("l0.q_proj.weight", 1, (32, 32)).unwrap();
    let want_col = block::MXFP8
        .share(&mxfp8_want, [4, 64, 1], [32, 32])
        .unwrap();
    assert_eq!(col_share, want_col);

    let got_fp8 = offer.floats("l0.gate_proj.weight").unwrap();
    let scales = [0.5f32, 2.0, 1.5, 0.25];
    let want_fp8: Vec<f32> = (0..16)
        .map(|i| f32::from(E4M3(fp8_codes[i])) * scales[(i / 4 / 2) * 2 + (i % 4) / 2])
        .collect();
    assert_eq!(got_fp8, want_fp8);
    assert_eq!(
        offer.packed_rows("l0.gate_proj.weight", (2, 2)).unwrap(),
        bf16_bytes(&want_fp8[8..16])
    );
    assert!(offer.filed("l0.norm.weight").is_some());
    assert_eq!(offer.packed("l0.norm.weight").unwrap(), norm);

    // Direct `Quant::new` with explicit `Scheme::Fp8`.
    let shards = Shards::from_files(vec![File::open(&dir.join("model.safetensors")).unwrap()]);
    let fp8_only = Quant::new(
        shards,
        Scheme::Fp8 {
            block: Some([2, 2]),
        },
    );
    assert_eq!(fp8_only.floats("l0.gate_proj.weight").unwrap(), want_fp8);

    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn pairs_split_gguf_blocks() {
    let vals = sample_data(4 * 64);
    let q4_want = block::Q4_0.pack(&vals);
    let (_, q4_s, q4_c) = split_blocks(&q4_want, 0, 2, 16);
    let q8_want = block::Q8_0.pack(&vals);
    let (_, q8_s, q8_c) = split_blocks(&q8_want, 0, 2, 32);
    let dir = stage_dir(
        "gguf_split",
        None,
        &[
            spec("l0.q_proj.weight.qs", "U8", &[4, 32], q4_c),
            spec("l0.q_proj.weight.sc", "F16", &[4, 2], q4_s),
            spec("l0.k_proj.weight.q8", "I8", &[4, 64], q8_c),
            spec("l0.k_proj.weight.sc", "F16", &[4, 2], q8_s),
        ],
    );

    let offer = crate::open(&dir, None).unwrap();
    let slices = offer.slices();
    let find = |n: &str| slices.iter().find(|s| s.name == n).unwrap().clone();
    assert_eq!(slices.len(), 2);
    assert_eq!(find("l0.q_proj.weight").stored, Stored::Form(&block::Q4_0));
    assert_eq!(find("l0.k_proj.weight").stored, Stored::Form(&block::Q8_0));
    assert_eq!(find("l0.q_proj.weight").shape, vec![4, 64]);
    verify_block_pair(&*offer, "l0.q_proj.weight", &q4_want, 2 * 18, 0);
    verify_block_pair(&*offer, "l0.k_proj.weight", &q8_want, 2 * 34, 0);
    assert_eq!(
        offer.floats("l0.q_proj.weight").unwrap(),
        block::Q4_0.unpack_all(&q4_want)
    );

    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn fp8_parallel_matches_scalar() {
    // Exceeds PARALLEL_ELEMS with non-multiple block edges.
    let (rows, cols, bm, bk) = (260usize, 260usize, 128usize, 128usize);
    let codes: Vec<u8> = (0..rows * cols)
        .map(|i| ((i * 53 + 17) & 0xff) as u8)
        .collect();
    let (sm, sk) = (rows.div_ceil(bm), cols.div_ceil(bk));
    let scales: Vec<f32> = (0..sm * sk).map(|i| 0.25 + (i % 7) as f32 * 0.25).collect();
    let scale_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let cfg = r#"{"quantization_config":{"quant_method":"fp8","weight_block_size":[128,128]}}"#;
    let dir = stage_dir(
        "fp8_par",
        Some(cfg),
        &[
            spec("w.weight", "F8_E4M3", &[rows, cols], codes.clone()),
            spec("w.weight_scale_inv", "F32", &[sm, sk], scale_bytes),
        ],
    );
    let offer = crate::open(&dir, None).unwrap();
    let (c_ref, s_ref) = (codes.as_slice(), scales.as_slice());
    let want: Vec<f32> = (0..rows)
        .flat_map(|r| {
            let sr = (r / bm) * sk;
            (0..cols).map(move |c| f32::from(E4M3(c_ref[r * cols + c])) * s_ref[sr + c / bk])
        })
        .collect();
    let got_f32 = offer.floats("w.weight").unwrap();
    assert_eq!(got_f32.len(), want.len());
    for (a, b) in got_f32.iter().zip(&want) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(offer.packed("w.weight").unwrap(), bf16_bytes(&want));
    let sub = offer.packed_rows("w.weight", (125, 135)).unwrap();
    assert_eq!(sub, bf16_bytes(&want[125 * cols..260 * cols]));
    std::fs::remove_dir_all(dir).unwrap();
}

/// Stages fused 3D NVFP4 experts, bare `down_proj` and aux scales.
fn stage_fused_modelopt() -> (PathBuf, Vec<f32>, Vec<f32>) {
    let e0: Vec<f32> = (0..64).map(|i| (i as f32 - 20.0) * 0.04).collect();
    let e1: Vec<f32> = (0..64).map(|i| (i as f32 - 40.0) * 0.09).collect();
    let (p0, p1) = (block::NVFP4.pack(&e0), block::NVFP4.pack(&e1));
    let (h0, s0, c0) = split_blocks(&p0, 4, 1, 8);
    let (h1, s1, c1) = split_blocks(&p1, 4, 1, 8);
    let (mut c, mut s, mut h) = (c0, s0, h0);
    c.extend(c1);
    s.extend(s1);
    h.extend(h1);
    let mx = block::MXFP8.pack(&e0);
    let (_, mx_s, mx_c) = split_blocks(&mx, 0, 1, 32);
    let aux = 1.0f32.to_le_bytes().to_vec();
    let cfg = r#"{"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}}"#;
    let dir = stage_dir(
        "fused_modelopt",
        Some(cfg),
        &[
            spec("m.experts.gate_up_proj", "U8", &[2, 4, 8], c.clone()),
            spec(
                "m.experts.gate_up_proj_scale",
                "F8_E4M3",
                &[2, 4, 1],
                s.clone(),
            ),
            spec("m.experts.gate_up_proj_scale_2", "F32", &[2], h.clone()),
            spec("m.experts.down_proj", "U8", &[2, 4, 8], c),
            spec("m.experts.down_proj_scale", "F8_E4M3", &[2, 4, 1], s),
            spec("m.experts.down_proj_scale_2", "F32", &[2], h),
            spec("m.attn.weight", "F8_E4M3", &[2, 32], mx_c),
            spec("m.attn.weight_scale", "F8_E8M0", &[2, 1], mx_s),
            spec("m.attn.input_scale", "F32", &[], aux),
        ],
    );
    (dir, e0, e1)
}

#[test]
fn splits_modelopt_experts() {
    let (dir, e0, e1) = stage_fused_modelopt();
    let offer = crate::open(&dir.join("model.safetensors"), None).unwrap();
    let slices = offer.slices();
    let shape = |n: &str| slices.iter().find(|x| x.name == n).unwrap().shape.clone();
    assert!(!slices.iter().any(|s| s.name == "m.attn.input_scale"));
    assert_eq!(shape("m.experts.gate_proj.weight"), [2, 2, 16]);
    assert_eq!(shape("m.experts.up_proj.weight"), [2, 2, 16]);
    assert_eq!(shape("m.experts.down_proj.weight"), [2, 4, 16]);
    assert_eq!(
        slices
            .iter()
            .find(|s| s.name == "m.attn.weight")
            .unwrap()
            .stored,
        Stored::Form(&block::MXFP8)
    );
    let up_e1 = offer
        .packed_axis("m.experts.up_proj.weight", 0, (1, 1))
        .unwrap();
    let want_e1 = block::NVFP4.unpack_all(&block::NVFP4.pack(&e1))[32..64].to_vec();
    assert_eq!(block::NVFP4.unpack_all(&up_e1), want_e1);
    let gate_all = offer.floats("m.experts.gate_proj.weight").unwrap();
    let want_g0 = &block::NVFP4.unpack_all(&block::NVFP4.pack(&e0))[..32];
    let want_g1 = &block::NVFP4.unpack_all(&block::NVFP4.pack(&e1))[..32];
    for (&got, &exp) in gate_all.iter().zip(want_g0.iter().chain(want_g1)) {
        assert!((got - exp).abs() <= 0.1, "{got} vs {exp}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

fn check_packed_axes() {
    // BF16 fused 3D experts.
    let gate_up_vals: Vec<f32> = (0..4 * 8 * 16).map(|i| (i as f32 - 200.0) * 0.25).collect();
    let down_vals: Vec<f32> = (0..4 * 6 * 16).map(|i| (i as f32 - 150.0) * 0.5).collect();
    let dir = stage_dir(
        "packed_axes_bf16",
        None,
        &[
            spec(
                "m.experts.gate_up_proj",
                "BF16",
                &[4, 8, 16],
                bf16_bytes(&gate_up_vals),
            ),
            spec(
                "m.experts.down_proj",
                "BF16",
                &[4, 6, 16],
                bf16_bytes(&down_vals),
            ),
        ],
    );
    let offer = crate::open(&dir.join("model.safetensors"), None).unwrap();

    // Gate: EP experts 1..3, TP rows 1..3.
    let gate_2d = offer
        .packed_axes("m.experts.gate_proj.weight", (1, 2), (1, 1, 2))
        .unwrap();
    let mut want_gate = Vec::new();
    for e in 1..3 {
        for r in 1..3 {
            let at = (e * 8 + r) * 16;
            want_gate.extend_from_slice(&gate_up_vals[at..at + 16]);
        }
    }
    assert_eq!(gate_2d, bf16_bytes(&want_gate));

    // Up: EP experts 2..4, TP rows 2..4.
    let up_2d = offer
        .packed_axes("m.experts.up_proj.weight", (2, 2), (1, 2, 2))
        .unwrap();
    let mut want_up = Vec::new();
    for e in 2..4 {
        for r in 2..4 {
            let at = (e * 8 + 4 + r) * 16;
            want_up.extend_from_slice(&gate_up_vals[at..at + 16]);
        }
    }
    assert_eq!(up_2d, bf16_bytes(&want_up));

    // Down: EP experts 1..3, TP cols 4..12.
    let down_2d = offer
        .packed_axes("m.experts.down_proj.weight", (1, 2), (2, 4, 8))
        .unwrap();
    let mut want_down = Vec::new();
    for e in 1..3 {
        for r in 0..6 {
            let at = (e * 6 + r) * 16 + 4;
            want_down.extend_from_slice(&down_vals[at..at + 8]);
        }
    }
    assert_eq!(down_2d, bf16_bytes(&want_down));

    // Out-of-bounds axis0 or inner axis fails cleanly.
    assert!(
        offer
            .packed_axes("m.experts.gate_proj.weight", (3, 2), (1, 0, 2))
            .is_err()
    );
    assert!(
        offer
            .packed_axes("m.experts.down_proj.weight", (0, 2), (2, 12, 8))
            .is_err()
    );
    std::fs::remove_dir_all(dir).unwrap();

    // NVFP4 fused 3D experts with per-expert heads.
    let e0: Vec<f32> = (0..128).map(|i| (i as f32 - 40.0) * 0.03).collect();
    let e1: Vec<f32> = (0..128).map(|i| (i as f32 - 80.0) * 0.07).collect();
    let (p0, p1) = (block::NVFP4.pack(&e0), block::NVFP4.pack(&e1));
    let (h0, s0, c0) = split_blocks(&p0, 4, 1, 8);
    let (h1, s1, c1) = split_blocks(&p1, 4, 1, 8);
    let (mut c, mut s, mut h) = (c0, s0, h0);
    c.extend(c1);
    s.extend(s1);
    h.extend(h1);
    let cfg = r#"{"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}}"#;
    let nv_dir = stage_dir(
        "packed_axes_nvfp4",
        Some(cfg),
        &[
            spec("m.experts.gate_up_proj", "U8", &[2, 4, 16], c.clone()),
            spec(
                "m.experts.gate_up_proj_scale",
                "F8_E4M3",
                &[2, 4, 2],
                s.clone(),
            ),
            spec("m.experts.gate_up_proj_scale_2", "F32", &[2], h.clone()),
            spec("m.experts.down_proj", "U8", &[2, 4, 16], c),
            spec("m.experts.down_proj_scale", "F8_E4M3", &[2, 4, 2], s),
            spec("m.experts.down_proj_scale_2", "F32", &[2], h),
        ],
    );
    let nv = crate::open(&nv_dir.join("model.safetensors"), None).unwrap();
    let want_e1 = block::NVFP4.unpack_all(&p1);

    // Gate: expert 1, row 1..2.
    let g_cut = nv
        .packed_axes("m.experts.gate_proj.weight", (1, 1), (1, 1, 1))
        .unwrap();
    assert_eq!(block::NVFP4.unpack_all(&g_cut), want_e1[32..64]);

    // Down: expert 1, block-aligned cols 16..32.
    let d_cut = nv
        .packed_axes("m.experts.down_proj.weight", (1, 1), (2, 16, 16))
        .unwrap();
    let want_d: Vec<f32> = (0..4)
        .flat_map(|r| want_e1[r * 32 + 16..(r + 1) * 32].iter().copied())
        .collect();
    assert_eq!(block::NVFP4.unpack_all(&d_cut), want_d);

    // Unaligned NVFP4 inner slice returns whole bytes.
    let unaligned = nv
        .packed_axes("m.experts.down_proj.weight", (1, 1), (2, 4, 8))
        .unwrap();
    assert_eq!(unaligned, nv.packed("m.experts.down_proj.weight").unwrap());

    std::fs::remove_dir_all(nv_dir).unwrap();
}

#[test]
fn slices_packed_axes() {
    check_packed_axes();
}

/// Verifies standalone `dense/exlr8-mtp.safetensors` splits fused 3D experts.
fn check_exlr8_mtp_3d() {
    let dir = tessera_testkit::stage("exlr8_mtp_fused_3d.stamp", b"")
        .parent()
        .unwrap()
        .join("exlr8_mtp_fused_3d_dir");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("dense")).unwrap();

    // Base EXLR8 vocab and dense shards with `model.language_model.` prefix.
    let emb: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let norm: Vec<f32> = vec![0.5, 1.5];
    write_st(
        &dir.join("dense/exlr8-vocab.safetensors"),
        &[spec(
            "model.language_model.embed_tokens.weight",
            "BF16",
            &[2, 2],
            bf16_bytes(&emb),
        )],
    );
    write_st(
        &dir.join("dense/exlr8-dense.safetensors"),
        &[spec(
            "model.language_model.layers.0.input_layernorm.weight",
            "BF16",
            &[2],
            bf16_bytes(&norm),
        )],
    );

    // Standalone MTP shard with fused `gate_up_proj` and bare `down_proj`.
    let fc: Vec<f32> = vec![10.0, 20.0, 30.0, 40.0];
    let gate_up: Vec<f32> = (0..16).map(|i| (i + 1) as f32).collect();
    let down: Vec<f32> = (0..8).map(|i| (i + 100) as f32).collect();
    write_st(
        &dir.join("dense/exlr8-mtp.safetensors"),
        &[
            spec("mtp.fc_hidden.weight", "BF16", &[2, 2], bf16_bytes(&fc)),
            spec(
                "mtp.layers.0.mlp.experts.gate_up_proj",
                "BF16",
                &[2, 4, 2],
                bf16_bytes(&gate_up),
            ),
            spec(
                "mtp.layers.0.mlp.experts.down_proj",
                "BF16",
                &[2, 2, 2],
                bf16_bytes(&down),
            ),
        ],
    );

    let off = crate::open(&dir, None).unwrap();
    let names: Vec<String> = off.slices().into_iter().map(|s| s.name).collect();
    let has = |n: &str| names.iter().any(|k| k == n);
    assert!(has("model.language_model.embed_tokens.weight"));
    assert!(has("mtp.fc_hidden.weight"));
    assert!(has("mtp.layers.0.mlp.experts.gate_proj.weight"));
    assert!(has("mtp.layers.0.mlp.experts.up_proj.weight"));
    assert!(has("mtp.layers.0.mlp.experts.down_proj.weight"));
    assert!(!has("mtp.layers.0.mlp.experts.gate_up_proj"));
    assert!(!has("mtp.layers.0.mlp.experts.down_proj"));

    // Split gate (rows 0..2) and up (rows 2..4).
    assert_eq!(
        off.floats("mtp.layers.0.mlp.experts.gate_proj.weight")
            .unwrap(),
        [1.0, 2.0, 3.0, 4.0, 9.0, 10.0, 11.0, 12.0]
    );
    assert_eq!(
        off.floats("mtp.layers.0.mlp.experts.up_proj.weight")
            .unwrap(),
        [5.0, 6.0, 7.0, 8.0, 13.0, 14.0, 15.0, 16.0]
    );
    assert_eq!(
        off.floats("mtp.layers.0.mlp.experts.down_proj.weight")
            .unwrap(),
        down
    );
    assert_eq!(off.floats("mtp.fc_hidden.weight").unwrap(), fc);
    assert_eq!(
        off.floats("model.language_model.embed_tokens.weight")
            .unwrap(),
        emb
    );

    // Sliced packed reads route cleanly through the Quant overlay.
    let e1_gate = off
        .packed_axes(
            "mtp.layers.0.mlp.experts.gate_proj.weight",
            (1, 1),
            (1, 1, 1),
        )
        .unwrap();
    assert_eq!(e1_gate, bf16_bytes(&[11.0, 12.0]));

    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn exlr8_mtp_splits_3d() {
    check_exlr8_mtp_3d();
}
