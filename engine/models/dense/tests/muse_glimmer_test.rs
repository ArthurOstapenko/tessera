use serde_json::{Value, json};
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{Mask, Op, PathSeg, Role, verify};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::{Device, Pins, Plan, Platform, form::F32_FORM, lower};
use tessera_models_core::keys::{Keys, Offered, Unresolved};
use tessera_models_dense::muse_glimmer::{Config, program, stepper, stepper_host_embed};
use tessera_rules as _;
use tessera_testkit::{Noise, max_abs_diff, weights};

fn text(n: usize) -> Value {
    json!({
        "model_type": "muse_glimmer_text", "tie_word_embeddings": false,
        "hidden_activation": "silu", "attention_bias": false,
        "hidden_size": 24, "vocab_size": 64, "intermediate_size": 32,
        "num_hidden_layers": n, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 8, "sliding_window": 3, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8,
        "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0,
        "qk_scale_factor": 3.87, "rope_parameters": {"rope_theta": 500000.0},
        "layer_types": (["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"].repeat(n/4)),
        "layer_rope_theta": ([500000, 500000, 500000, 0].repeat(n/4))
    })
}

fn config(text: Value) -> Result<Config, Unresolved> {
    let files = [Offered::value("config.json", json!({"text_config": text}))];
    let mut keys = Keys::new(&files);
    let c = Config::read(&mut keys, 2, 16);
    keys.finish()?;
    Ok(c)
}

#[test]
fn schedule_and_taps() {
    let mut t = text(52);
    t["sliding_window"] = json!(2048);
    let mut c = config(t.clone()).unwrap();
    c.stack.taps = vec![2, 14, 26, 38, 50];
    let g = stepper(&c);
    verify(&g).unwrap();
    assert_eq!((g.weights.len(), g.kept.len()), (627, 104));
    assert_eq!(g.entries[0].outputs[2].role, Role::Taps);
    let mut masks = vec![];
    for node in &g.nodes {
        if let Op::Attend(a) = &node.op {
            masks.push(a.mask);
        }
    }
    let local = Mask::Back(2047);
    assert_eq!(masks, [local, local, local, Mask::Causal].repeat(13));
    t["layer_rope_theta"][3] = json!(500000);
    assert!(config(t).is_err());
    let mut t = text(4);
    t["layer_types"][0] = json!("full_attention");
    assert!(config(t).is_err());
}

#[test]
fn slots_cross_window() {
    let mut c = config(text(4)).unwrap();
    let g = program(&c);
    let w = weights(&g, &mut Noise(31));
    let ids = (1..=12).collect::<Vec<u32>>();
    let pos = (0..6).chain(0..6).collect::<Vec<u32>>();
    let full = [ids.clone(), pos.clone()].map(|v| Tensor::u32(vec![2, 6], v));
    let want = run(&g, &w, 0, &full).unwrap();
    c.stack.taps = vec![4, 2];
    let step = stepper(&c);
    let mut store = Store::default();
    for range in [0..2, 2..5, 5..6] {
        let n = range.len();
        let rows = |v: &[u32]| {
            let data = v
                .chunks(6)
                .flat_map(|s| s[range.clone()].to_vec())
                .collect();
            Tensor::u32(vec![2 * n], data)
        };
        let slots = Tensor::u32(vec![2 * n], [vec![0; n], vec![1; n]].concat());
        let got = run_kept(&step, &w, &mut store, 0, &[rows(&ids), rows(&pos), slots]).unwrap();
        let logits = got[1].floats().unwrap();
        let taps = got[2].floats().unwrap();
        assert_eq!(taps.len(), 2 * n * 2 * 24);
        for s in 0..2 {
            let start = (s * 6 + range.start) * 64;
            let expected = &want[0].floats().unwrap()[start..start + n * 64];
            assert!(max_abs_diff(&logits[s * n * 64..(s + 1) * n * 64], expected) < 1e-5);
        }
    }
    let plat = Platform::preset("cuda", "sm_120").unwrap();
    let dev = Device::default().on(plat).pinned(Pins::all(F32_FORM));
    let sp = lower(&step, 0, &[(Seqs, 2), (Context, 16), (Rows, 4)], &dev).unwrap();
    let gp = lower(&g, 0, &[(Seqs, 2), (Context, 6)], &dev).unwrap();
    let n = |p: &Plan, k: &str| p.steps.iter().filter(|s| s.kernel.name() == k).count();
    assert_eq!(n(&sp, "qkv_rope_scatter"), 3);
    assert_eq!(n(&sp, "qkv_norm_scatter"), 1);
    assert_eq!(n(&sp, "append"), 0);
    assert_eq!(n(&gp, "rms_rope_cuda") + n(&gp, "rms_rope_cuda_out"), 6);
}

#[test]
fn host_embed_matches_device() {
    let mut c = config(text(4)).unwrap();
    c.stack.taps = vec![2, 4];
    let dev = stepper(&c);
    let host = stepper_host_embed(&c);
    verify(&host).unwrap();
    assert_eq!(host.weights.len(), dev.weights.len() - 1);
    assert!(
        host.weights
            .iter()
            .all(|w| PathSeg::dotted(&w.path) != "embed")
    );
    assert_eq!(host.entries[0].inputs[3].role, Role::Ple);

    let dev_w = weights(&dev, &mut Noise(47));
    let embed_rows = dev_w[0].floats().unwrap();
    let host_w = dev_w[1..].to_vec();
    let hidden = c.stack.hidden as usize;

    let ids = (1..=12).collect::<Vec<u32>>();
    let pos = (0..6).chain(0..6).collect::<Vec<u32>>();
    let mut dev_store = Store::default();
    let mut host_store = Store::default();
    for range in [0..2, 2..5, 5..6] {
        let n = range.len();
        let rows = |v: &[u32]| -> Vec<u32> {
            let seqs = v.chunks(6);
            seqs.flat_map(|s| s[range.clone()].to_vec()).collect()
        };
        let (slice_ids, slice_pos) = (rows(&ids), rows(&pos));
        let slots = Tensor::u32(vec![2 * n], [vec![0; n], vec![1; n]].concat());
        let mut ple_data = Vec::with_capacity(slice_ids.len() * hidden);
        for &tok in &slice_ids {
            let base = tok as usize * hidden;
            ple_data.extend_from_slice(&embed_rows[base..base + hidden]);
        }
        let ids_t = Tensor::u32(vec![2 * n], slice_ids);
        let pos_t = Tensor::u32(vec![2 * n], slice_pos);
        let ple_t = Tensor::f32(vec![2 * n, hidden], ple_data);

        let feeds = [ids_t, pos_t, slots, ple_t];
        let want = run_kept(&dev, &dev_w, &mut dev_store, 0, &feeds[..3]).unwrap();
        let got = run_kept(&host, &host_w, &mut host_store, 0, &feeds).unwrap();
        assert!(max_abs_diff(got[1].floats().unwrap(), want[1].floats().unwrap()) < 1e-6);
        assert!(max_abs_diff(got[2].floats().unwrap(), want[2].floats().unwrap()) < 1e-6);
    }
}

#[test]
fn tree_verify_lower() {
    let mut c = config(text(4)).unwrap();
    (c.stack.taps, c.tree_verify) = (vec![2, 4], true);
    let (prog, step, host) = (program(&c), stepper(&c), stepper_host_embed(&c));
    verify(&step).unwrap();
    verify(&host).unwrap();
    assert_eq!((step.entries.len(), host.entries.len()), (3, 3));
    let has =
        |g: &tessera_graph::Graph, e: usize, r| g.entries[e].inputs.iter().any(|p| p.role == r);
    assert!(has(&step, 1, Role::TreeMeta) && has(&step, 1, Role::RopePositions));
    assert!(has(&host, 1, Role::Ple));
    assert!(has(&step, 2, Role::CompactSrc) && has(&step, 2, Role::CompactDst));
    c.stack.steps = tessera_models_core::shared::Steps::Masked;
    let masked = stepper_host_embed(&c);
    verify(&masked).unwrap();
    assert!(has(&masked, 1, Role::Allowed) && has(&masked, 1, Role::Ple));

    let (w, mut st, v) = (
        weights(&step, &mut Noise(73)),
        Store::default(),
        c.stack.vocab as usize,
    );
    let u = |s: &[usize], d: &[u32]| Tensor::u32(s.to_vec(), d.to_vec());
    let pre = [
        u(&[5], &[1, 2, 3, 4, 5]),
        u(&[5], &[0, 1, 2, 3, 4]),
        u(&[5], &[0; 5]),
    ];
    run_kept(&step, &w, &mut st, 0, &pre).unwrap();
    // Branching 5-node tree across sliding_window=3.
    let meta = [5, 1, 0, 5, 3, 0, 5, 7, 0, 5, 9, 0, 5, 25, 0];
    let tin = [
        u(&[5], &[10, 11, 12, 13, 14]),
        u(&[5], &[5, 6, 7, 8, 9]),
        u(&[5], &[0; 5]),
        u(&[5], &[5, 6, 7, 6, 7]),
        u(&[5, 3], &meta),
    ];
    let got = run_kept(&step, &w, &mut st, 1, &tin).unwrap();
    let gl = got[1].floats().unwrap();
    let rlast = |seq: &[u32]| {
        let l = seq.len();
        let pos: Vec<u32> = (0..l as u32).collect();
        let o = run(&prog, &w, 0, &[u(&[1, l], seq), u(&[1, l], &pos)]).unwrap();
        o[0].floats().unwrap()[(l - 1) * v..l * v].to_vec()
    };
    let br: [&[u32]; 5] = [
        &[1, 2, 3, 4, 5, 10],
        &[1, 2, 3, 4, 5, 10, 11],
        &[1, 2, 3, 4, 5, 10, 11, 12],
        &[1, 2, 3, 4, 5, 10, 13],
        &[1, 2, 3, 4, 5, 10, 13, 14],
    ];
    for (i, seq) in br.iter().enumerate() {
        assert!(
            max_abs_diff(&gl[i * v..(i + 1) * v], &rlast(seq)) < 1e-5,
            "node {i}"
        );
    }
    // Compact branch [0, 3, 4] and verify next step.
    let cmp = [u(&[2], &[0, 0]), u(&[2], &[8, 9]), u(&[2], &[6, 7])];
    run_kept(&step, &w, &mut st, 2, &cmp).unwrap();
    let nxt = run_kept(
        &step,
        &w,
        &mut st,
        0,
        &[u(&[1], &[15]), u(&[1], &[8]), u(&[1], &[0])],
    )
    .unwrap();
    let want = rlast(&[1, 2, 3, 4, 5, 10, 13, 14, 15]);
    assert!(max_abs_diff(nxt[1].floats().unwrap(), &want) < 1e-5);
    // Lower tree_verify and compact_kv on sm_121 (32q/2kv/128d).
    let mut t128 = text(4);
    for (k, val) in [
        ("hidden_size", 64),
        ("intermediate_size", 64),
        ("num_attention_heads", 32),
        ("num_key_value_heads", 2),
        ("head_dim", 128),
        ("sliding_window", 2048),
    ] {
        t128[k] = json!(val);
    }
    let mut c128 = config(t128).unwrap();
    (c128.stack.taps, c128.tree_verify) = (vec![2, 4], true);
    let g128 = stepper(&c128);
    let dev = Device::default()
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .pinned(Pins::all(F32_FORM));
    let tp = lower(&g128, 1, &[(Seqs, 2), (Context, 64), (Rows, 16)], &dev).unwrap();
    let cp = lower(&g128, 2, &[(Seqs, 2), (Context, 64), (Rows, 8)], &dev).unwrap();
    let n = |p: &Plan, k: &str| p.steps.iter().filter(|s| s.kernel.name() == k).count();
    assert_eq!(
        (n(&tp, "cuda_tree_gqa_attend"), n(&cp, "cuda_kv_compact")),
        (4, 8)
    );
}
