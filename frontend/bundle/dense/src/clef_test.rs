//! A BF16 checkpoint laid out as Cloudflare/clef-2 ships it.

use crate::exlr8_test::{cpu, model_files, open_bundle, ple_ints, recipe};
use crate::family::qwen4_exp::{parse_config, rules_for};
use std::collections::HashMap;
use tessera_bundle_core::Overrides;
use tessera_bundle_core::testing::{St, shape_of};
use tessera_engine::qwen4_exp::{Config, Moe, program};
use tessera_engine::testing::{push_rows, row, step_feeds};
use tessera_engine::{Bf16, Model, PathSeg, Tensor};

const CONFIG: &str = r#"{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_exp","text_config":{"vocab_size":32,"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"moe_intermediate_size":16,"shared_expert_intermediate_size":16,"num_experts":2,"num_experts_per_tok":1,"hc_count":4,"hc_lowrank":8,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":8,"linear_value_head_dim":8,"linear_conv_kernel_dim":4,"layer_types":["linear_attention","full_attention"],"partial_rotary_factor":0.5,"rope_parameters":{"rope_theta":10000,"partial_rotary_factor":0.5},"rms_norm_eps":1e-6,"ple_layer_ids":[2],"ple_embed_dim":32,"ple_conv_kernel_size":4,"ngram_size":3,"heads_per_ngram":8,"eos_token_id":15,"tie_word_embeddings":false}}"#;
const LM: &str = "model.language_model";
const SHARDS: usize = 4;

fn bf16(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| Bf16::from(v).0.to_le_bytes())
        .collect()
}

/// Values for each stem the graph reads, by stem.
fn stems(c: &Config) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let g = program::<Moe>(c);
    let rules = rules_for(c, false, LM, &Default::default());
    let mut out = Vec::new();
    for (at, w) in g.weights.iter().enumerate() {
        let path = PathSeg::dotted(&w.path);
        let stem = rules.iter().find(|(p, _)| *p == path).unwrap().1.clone();
        let shape = shape_of(&g, &w.ty.shape);
        let len: usize = shape.iter().product();
        let vals = (0..len)
            .map(|i| (((i * 7 + at * 3) % 23) as f32 - 11.0) * 0.015)
            .collect();
        out.push((stem, shape, vals));
    }
    out
}

/// Writes the checkpoint, experts fused or split.
fn write(dir: &std::path::Path, c: &Config, fused: bool) {
    let all = stems(c);
    let by: HashMap<&str, &Vec<f32>> = all.iter().map(|(s, _, v)| (s.as_str(), v)).collect();
    let mut st = St::default();
    let (mut qkv, mut conv) = ((Vec::new(), 0), (Vec::new(), 0));
    for (stem, shape, vals) in &all {
        if stem.contains(".mlp.experts.{}.") {
            let (e, rows, cols) = (shape[0], shape[1], shape[2]);
            let base = stem.split(".{}.").next().unwrap();
            let name = stem.rsplit('.').next().unwrap();
            if !fused {
                for i in 0..e {
                    let k = stem.replace("{}", &i.to_string());
                    let at = i * rows * cols;
                    let sl = &vals[at..at + rows * cols];
                    st.raw(&format!("{k}.weight"), "BF16", &[rows, cols], &bf16(sl));
                }
            } else if name == "gate_proj" {
                let up = by[stem.replace("gate_proj", "up_proj").as_str()];
                let mut joined = Vec::new();
                for i in 0..e {
                    let at = i * rows * cols;
                    joined.extend_from_slice(&vals[at..at + rows * cols]);
                    joined.extend_from_slice(&up[at..at + rows * cols]);
                }
                let name = format!("{base}.gate_up_proj");
                st.raw(&name, "BF16", &[e, rows * 2, cols], &bf16(&joined));
            } else if name == "down_proj" {
                let name = format!("{base}.down_proj");
                st.raw(&name, "BF16", shape, &bf16(vals));
            }
        } else if stem.ends_with(".in_proj_q") || stem.ends_with(".in_proj_k") {
            qkv.0.extend_from_slice(&bf16(vals));
            qkv.1 += shape[0];
        } else if stem.ends_with(".in_proj_v") {
            qkv.0.extend_from_slice(&bf16(vals));
            let name = format!("{}qkv.weight", &stem[..stem.len() - 1]);
            st.raw(&name, "BF16", &[qkv.1 + shape[0], shape[1]], &qkv.0);
            qkv = (Vec::new(), 0);
        } else if stem.ends_with(".conv1d_q") || stem.ends_with(".conv1d_k") {
            conv.0.extend_from_slice(&bf16(vals));
            conv.1 += shape[0];
        } else if stem.ends_with(".conv1d_v") {
            conv.0.extend_from_slice(&bf16(vals));
            let name = format!("{}.weight", &stem[..stem.len() - 2]);
            st.raw(&name, "BF16", &[conv.1 + shape[0], 1, shape[1]], &conv.0);
            conv = (Vec::new(), 0);
        } else {
            st.raw(&format!("{stem}.weight"), "BF16", shape, &bf16(vals));
        }
    }
    let pb = format!("{LM}.layers.1.ple.ple_embedding");
    let per = 128 / SHARDS;
    for i in 0..SHARDS {
        let rows: Vec<f32> = (0..per * 2)
            .map(|j| ((i * 5 + j) % 9) as f32 * 0.1)
            .collect();
        let name = format!("{pb}.ngram_embedding.shard_{i}.weight");
        st.raw(&name, "BF16", &[per, 2], &bf16(&rows));
    }
    ple_ints(&mut st, &pb);
    // Draft head tensors the loader must skip.
    st.zeros("mtp.fc_hidden.weight", "BF16", &[32, 32]);
    st.zeros("mtp.layers.0.mlp.experts.down_proj", "BF16", &[2, 32, 16]);
    st.write(&dir.join("model.safetensors"));
    model_files(dir, CONFIG);
}

/// One graph's output rows over fixed tokens.
fn rows(dir: &std::path::Path, hidden: bool) -> Vec<f32> {
    let sizes = [1, 8];
    let overrides = Overrides::default();
    let (graph, weights, pins) = match hidden {
        true => {
            let h = tessera_bundle_core::hidden(dir, sizes, &overrides).unwrap();
            let ple = h.ple.unwrap();
            // Only n-gram rows: the graph embeds on the device.
            assert_eq!(ple.tables.len(), 1);
            assert_eq!(ple.tables[0].shards.len(), SHARDS);
            (h.graph, h.weights, h.pins)
        }
        false => tessera_bundle_core::forward(dir, sizes, &overrides).unwrap(),
    };
    let mut model = Model::open(graph, &recipe(pins), &cpu()).unwrap();
    weights.each(|at, w| model.load_one(at, w)).unwrap();
    let ids = Tensor::u32(vec![1, 8], vec![3, 1, 4, 1, 5, 9, 2, 6]);
    let pos = Tensor::u32(vec![1, 8], (0..8).collect());
    let ple = Tensor::f32(
        vec![1, 8, 32],
        (0..256).map(|i| (i % 7) as f32 * 0.01).collect(),
    );
    model.run(&[ids, pos, ple]).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec()
}

#[test]
fn fused_matches_split() {
    let c = parse_config(CONFIG, [1, 8]).unwrap();
    let (fused, split) = (
        tessera_testkit::Scratch::new("clef-fused"),
        tessera_testkit::Scratch::new("clef-split"),
    );
    write(&fused, &c, true);
    write(&split, &c, false);
    let (a, b) = (rows(&fused, true), rows(&split, true));
    assert_eq!(a.len(), 8 * 32);
    assert!(a.iter().all(|v| v.is_finite()) && a.iter().any(|v| v.abs() > 1e-4));
    assert_eq!(a, b);
}

#[test]
fn hidden_feeds_the_head() {
    let c = parse_config(CONFIG, [1, 8]).unwrap();
    let dir = tessera_testkit::Scratch::new("clef-head");
    write(&dir, &c, true);
    let hidden = rows(&dir, true);
    let logits = rows(&dir, false);
    let head = stems(&c)
        .into_iter()
        .find(|(s, ..)| s == "lm_head")
        .unwrap()
        .2;
    let round = |v: f32| f32::from(Bf16::from(v));
    for row in 0..8 {
        for v in 0..32 {
            let dot: f32 = (0..32)
                .map(|k| hidden[row * 32 + k] * round(head[v * 32 + k]))
                .sum();
            let got = logits[row * 32 + v];
            assert!((dot - got).abs() <= 1e-3 * (1.0 + got.abs()), "{row} {v}");
        }
    }
}

#[test]
fn sharded_table_steps() {
    let c = parse_config(CONFIG, [1, 8]).unwrap();
    let dir = tessera_testkit::Scratch::new("clef-step");
    write(&dir, &c, true);
    let b = tessera_bundle_core::load(&dir, 1, 8).unwrap();
    assert!(b.pins.is_some());
    assert_eq!(b.stop, [15]);
    assert_eq!(b.ple.as_ref().unwrap().tables[0].shards.len(), SHARDS);
    assert!(open_bundle(b).step(&[row(0, 1, 0)]).unwrap()[0] < 32);
}

#[test]
fn hidden_step_matches_whole() {
    use tessera_engine::{PleStore, StepRunner, Wants};
    let c = parse_config(CONFIG, [1, 8]).unwrap();
    let dir = tessera_testkit::Scratch::new("clef-hstep");
    write(&dir, &c, true);
    let ids_v = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let want = {
        let mut ov = Overrides::default();
        ov.device_embed();
        let h = tessera_bundle_core::hidden(&dir, [1, 8], &ov).unwrap();
        let mut ple = PleStore::open(h.ple.unwrap()).unwrap();
        let mut rows = Vec::new();
        push_rows(&mut rows, 0, &ids_v, 0..8);
        let pt = ple.fill(&rows, 8).unwrap().reshaped(vec![1, 8, 32]);
        let mut m = Model::open(h.graph, &recipe(h.pins), &cpu()).unwrap();
        h.weights.each(|at, w| m.load_one(at, w)).unwrap();
        let ins = [
            Tensor::u32(vec![1, 8], ids_v.to_vec()),
            Tensor::u32(vec![1, 8], (0..8).collect()),
            pt,
        ];
        m.run(&ins).unwrap()[0].floats().unwrap().to_vec()
    };
    let h = tessera_bundle_core::hidden_step(&dir, [1, 8], &Overrides::default(), None)
        .unwrap()
        .unwrap();
    let mut ple = PleStore::open(h.ple.unwrap()).unwrap();
    let mut sr = StepRunner::open(h.graph, 8, &recipe(h.pins), &cpu()).unwrap();
    h.weights.each(|at, w| sr.load_one(at, w)).unwrap();
    // Two chunks twice verify pos==0 reset.
    for _ in 0..2 {
        let mut got = Vec::new();
        for (start, end) in [(0usize, 3usize), (3, 8)] {
            let len = end - start;
            let mut rs = Vec::new();
            push_rows(&mut rs, 0, &ids_v, start..end);
            let mut ins = step_feeds(&rs);
            ins.push(ple.fill(&rs, len).unwrap());
            let out = sr.run_step(0, &ins, len, end - 1, 1, Wants::ALL).unwrap();
            got.extend_from_slice(out[0].floats().unwrap());
        }
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }
}

#[test]
fn ragged_matches_single() {
    use tessera_engine::{PleStore, StepRunner, Wants};
    let c = parse_config(CONFIG, [3, 8]).unwrap();
    let dir = tessera_testkit::Scratch::new("clef-hragged");
    write(&dir, &c, true);
    let seqs: [&[u32]; 3] = [&[3, 1, 4], &[1, 5, 9, 2, 6, 5, 3], &[5, 8, 9, 7, 9]];
    let h = tessera_bundle_core::hidden_step(&dir, [3, 8], &Overrides::default(), None)
        .unwrap()
        .unwrap();
    let mut ple = PleStore::open(h.ple.unwrap()).unwrap();
    let mut sr = StepRunner::open(h.graph, 8, &recipe(h.pins), &cpu()).unwrap();
    h.weights.each(|at, w| sr.load_one(at, w)).unwrap();
    let mut want = Vec::new();
    for ids in seqs {
        let n = ids.len();
        let mut rs = Vec::new();
        push_rows(&mut rs, 0, ids, 0..n);
        let mut ins = step_feeds(&rs);
        ins.push(ple.fill(&rs, n).unwrap());
        let out = sr.run_step(0, &ins, n, n - 1, 1, Wants::ALL).unwrap();
        want.push(out[0].floats().unwrap().to_vec());
    }
    let total: usize = seqs.iter().map(|s| s.len()).sum();
    let mut rs = Vec::new();
    for (idx, ids) in seqs.iter().enumerate() {
        push_rows(&mut rs, idx as u32, ids, 0..ids.len());
    }
    let mut ins = step_feeds(&rs);
    ins.push(ple.fill(&rs, total).unwrap());
    // Run twice to verify multi-slot pos==0 reset.
    for _ in 0..2 {
        let out = sr.run_step(0, &ins, total, 6, 3, Wants::ALL).unwrap();
        let all = out[0].floats().unwrap();
        let width = all.len() / total;
        let mut at = 0;
        for (ids, exp) in seqs.iter().zip(&want) {
            let next = at + ids.len() * width;
            for (a, b) in all[at..next].iter().zip(exp) {
                assert!((a - b).abs() < 1e-4, "{a} vs {b}");
            }
            at = next;
        }
    }
}
