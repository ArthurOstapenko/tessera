//! End-to-end ranked and lowering checks for sharded guided heads.

use super::ranks;
use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::testing::{float_weights, host_settings, row, two_place};
use tessera_engine::{Allowed, Engine, Recipe, Steps, split_batch};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::*;
use tessera_graph::{
    DType, Dim, EntryKind, Graph, Op, Parts, PathSeg, Placement, Port, Role, Stage, TensorType,
    trim, verify,
};
use tessera_graph_passes::{MoeShard, own_rows, shard, shard_with};
use tessera_interp::{Tensor as IT, run as eval_graph};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Cluster, Device, Pins, Settings, Wants, ZoneKind, lower_upto};
use tessera_models::ds41;
use tessera_run_device::testing::runs;
use tessera_run_rank::Loopback;
use tessera_testkit::Noise;
use tessera_trace::{Linear, Model, Weights, mask_port, pick};

fn masked_ds41(vocab: u64) -> Graph {
    let mut c = ds41::Config::ds41_small();
    c.stack.vocab = vocab;
    c.stack.steps = Steps::Masked;
    ds41::stepper::<ds41::Moe>(&c)
}

/// Checks TP=2 guided masks, edits, and logits against single-rank.
pub fn guided_head_ranks() {
    fn open_one(vocab: u64, links: Option<[Sockets; 2]>, s: &Settings) -> Engine {
        let g = masked_ds41(vocab);
        let ws = float_weights(&g, 3);
        let r = Recipe::default();
        let mut e = match links {
            Some([sums, ctrl]) => {
                let c: Box<dyn Transport> = Box::new(ctrl);
                Engine::open_ranked(g, 16, (&r, s), two_place(false), sums, c).unwrap()
            }
            None => Engine::open(g, 16, &r, s).unwrap(),
        };
        e.load(&ws).unwrap();
        e
    }
    for vocab in [64usize, 70] {
        let settings = host_settings();
        let v = vocab as u64;
        let lead = |lead: &mut Engine| {
            let mut alone = open_one(v, None, &settings);
            let words = vocab.div_ceil(32);
            let one = |tok: usize| {
                let mut b = vec![0u32; words];
                b[tok / 32] = 1 << (tok % 32);
                Allowed::Bits(b)
            };
            let last = vocab - 1;
            let mut both = vec![0u32; words];
            both[0] |= 1 << 1;
            both[(last - 2) / 32] |= 1 << ((last - 2) % 32);
            let m0 = [Allowed::Any, one(3)];
            let m1 = [one(last), Allowed::Bits(both)];
            let r0 = [row(0, 1, 0), row(1, 2, 0)];
            let r1 = [row(0, 3, 1), row(1, 4, 1)];
            let r2 = [row(0, 5, 2), row(1, 6, 2)];
            assert_eq!(
                lead.last_guided(&r0, &m0).unwrap(),
                alone.last_guided(&r0, &m0).unwrap()
            );
            assert_eq!(
                lead.last_guided(&r1, &m1).unwrap(),
                alone.last_guided(&r1, &m1).unwrap()
            );
            let (ll, lv) = lead.last_logits(&r2).unwrap();
            let (al, av) = alone.last_logits(&r2).unwrap();
            assert_eq!(lv, av);
            assert!(tessera_testkit::max_abs_diff(&ll, &al) < 1e-3, "v={vocab}");
            lead.dismiss().unwrap();
        };
        ranks(
            |_, s, c| open_one(v, Some([s, c]), &settings),
            lead,
            |e| e.follow().unwrap(),
        );
    }
}

/// Checks lowered `allow` kernel slicing across TP=4 ranks.
fn check_allow_kernel() {
    let mut noise = Noise(211);
    for (vocab, with_edits, want_entry) in [
        (128usize, false, "plan_allow_w_"),
        (100, false, "plan_allow_s_"),
        (300, false, "plan_allow_s_"),
        (128, true, "plan_allow_s_"),
        (100, true, "plan_allow_s_"),
    ] {
        let words = vocab.div_ceil(32);
        let k = if with_edits { 2usize } else { 0 };
        let stride = words + 3 * k;
        let m = Model::new(vec![
            Dim::bounded(Rows, 4),
            Dim::fixed(Hidden, 4),
            Dim::fixed(Vocab, vocab as u64),
            Dim::fixed(VocabWords, words as u64),
            Dim::fixed(EditWords, (3 * k) as u64),
        ]);
        let pt = Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        };
        let [x, bits] = m.entry(EntryKind::Step, [pt, mask_port()]);
        let mut p = vec![PathSeg::Field("head".into())];
        let head = Linear::declare(&m, &mut p, &[Hidden.into(), Vocab.into()]);
        let g = pick(&m, &x.matmul(&head), Some(&bits), None);
        let sh = shard(&g, &Parts::even(4)).unwrap().graph.wired(DType::F32);
        let tok_wants = Wants::role(&sh, 0, Role::Tokens);
        let rows = 4usize;
        let mut x_data = noise.tensor(vec![rows, 4]).floats().unwrap().to_vec();
        for r in 2..4 {
            x_data[r * 4] = 1.0;
            x_data[r * 4 + 1] = 0.0;
            x_data[r * 4 + 2] = 0.0;
            x_data[r * 4 + 3] = 0.0;
        }
        let xv = IT::f32(vec![rows, 4], x_data);
        let mut w_data = vec![0.0f32; vocab * 4];
        for v in 0..vocab {
            w_data[v * 4] = -2.0 - (v as f32) * 0.02;
            w_data[v * 4 + 1] = ((v % 5) as f32 - 2.0) * 0.5;
        }
        let wv = IT::f32(vec![vocab, 4], w_data);
        let mut mv = vec![0u32; rows * stride];
        for w in 0..words {
            mv[w] = u32::MAX;
            mv[stride + w] = 0xA5A5_5A5A;
        }
        mv[2 * stride] = 1 << 2;
        mv[3 * stride + (vocab - 1) / 32] = 1 << ((vocab - 1) % 32);
        if with_edits {
            for r in 0..rows {
                let b = r * stride + words;
                mv[b] = 1;
                mv[b + 1] = (vocab - 2) as u32;
                mv[b + 2] = 0.75f32.to_bits();
                mv[b + 3] = (if r == 1 { 12.0f32 } else { -0.5 }).to_bits();
                mv[b + 4] = 1.2f32.to_bits();
                mv[b + 5] = 0.8f32.to_bits();
            }
        }
        let bt = IT::u32(vec![rows, stride], mv);
        let want = eval_graph(&g, std::slice::from_ref(&wv), 0, &[xv.clone(), bt.clone()]).unwrap();
        let want_l = want[1].floats().unwrap();
        for settings in runs() {
            for (form, tol) in [(F32_FORM, 1e-4), (BF16_FORM, 8e-2)] {
                let base = Device::guess(&settings);
                let kind = match base.platform.backend.as_str() {
                    "cpu" => ZoneKind::Cpu,
                    _ => ZoneKind::Gpu,
                };
                let plans: Vec<_> = (0..4u32)
                    .map(|rank| {
                        let dev = base
                            .clone()
                            .pinned(Pins::default().activations(form))
                            .zoned(Cluster::mesh(4, kind))
                            .ranked(vec![0, 1, 2, 3])
                            .as_rank(rank);
                        lower_upto(&sh, 0, Wants::ALL, &[(Rows, rows as u64)], &[], &dev).unwrap()
                    })
                    .collect();
                assert!(
                    plans[1].steps.iter().any(|s| s
                        .kernel
                        .source()
                        .entry()
                        .starts_with(want_entry)),
                    "v={vocab} ed={with_edits} expected {want_entry}"
                );
                let tok_plan = lower_upto(
                    &sh,
                    0,
                    tok_wants,
                    &[(Rows, rows as u64)],
                    &[],
                    &base
                        .clone()
                        .pinned(Pins::default().activations(form))
                        .zoned(Cluster::mesh(4, kind))
                        .ranked(vec![0, 1, 2, 3])
                        .as_rank(0),
                )
                .unwrap();
                assert!(
                    tok_plan
                        .steps
                        .iter()
                        .filter(|s| s.rule == "all_gather")
                        .all(|s| s
                            .covers
                            .iter()
                            .all(|&id| { sh.node(id).ty.shape.0.last() != Some(&Vocab.into()) })),
                    "v={vocab} full-vocab all_gather on tokens"
                );
                let mut lb = Loopback::open(&plans, &settings).unwrap();
                lb.load(0, wv.view()).unwrap();
                let got = lb.run(&[xv.view(), bt.view()]).unwrap();
                let got_l = got[1].floats().unwrap();
                let got_t = got[0].indices().unwrap();
                let want_t = want[0].indices().unwrap();
                if form.name() == "f32" {
                    assert_eq!(got_t, want_t, "tok v={vocab} ed={with_edits}");
                } else {
                    assert_eq!(&got_t[2..4], &want_t[2..4], "bf16 mask v={vocab}");
                }
                for (i, (&a, &b)) in got_l.iter().zip(want_l).enumerate() {
                    if b.is_infinite() {
                        assert_eq!(a, b, "v={vocab} ed={with_edits} [{i}]");
                    } else {
                        assert!(
                            (a - b).abs() < tol,
                            "v={vocab} ed={with_edits} f={} [{i}] {a}!={b}",
                            form.name()
                        );
                    }
                }
            }
        }
    }
}

/// Checks DS4.1 masked sharding and CUDA argmax-pair fusion.
pub fn guided_head_cuda() {
    check_allow_kernel();
    let mut cfg = ds41::Config::ds41_small();
    cfg.stack.steps = Steps::Masked;
    let stp = trim(&ds41::stepper::<ds41::Moe>(&cfg), 0).unwrap();
    let any = |_: u32, _: &[usize], _: usize, _: usize| true;
    let sh = shard_with(&stp, &Parts::even(4), &any, MoeShard::Tp, 200_000_000)
        .unwrap()
        .graph;
    let head = sh
        .weights
        .iter()
        .find(|w| w.path == [PathSeg::Field("head".into())])
        .unwrap();
    assert!(matches!(
        head.ty.placement,
        Placement::Split { axis: 0, .. }
    ));
    verify(&own_rows(&sh.clone().wired(DType::Fp8)).unwrap()).unwrap();

    for (vocab, want_entry, want_pair) in [
        (128u64, "plan_allow_w_", "cuda_dspark_argmax_pair"),
        (100, "plan_allow_s_", "cuda_dspark_argmax_pair"),
        (129_280, "plan_allow_w_", "cuda_dspark_reduce_pair"),
    ] {
        let m = Model::new(vec![
            Dim::bounded(Rows, 160),
            Dim::fixed(Hidden, 16),
            Dim::fixed(Vocab, vocab),
            Dim::fixed(VocabWords, vocab.div_ceil(32)),
            Dim::fixed(EditWords, 0),
        ]);
        let pt = Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        };
        let [x, bits] = m.entry(EntryKind::Step, [pt, mask_port()]);
        let mut p = vec![PathSeg::Field("head".into())];
        let w = Linear::declare(&m, &mut p, &[Hidden.into(), Vocab.into()]);
        let g = pick(&m, &x.matmul(&w), Some(&bits), None);
        let sh = shard(&g, &Parts::even(4)).unwrap().graph.wired(DType::F32);
        verify(&split_batch(&sh, 0).unwrap()).unwrap();
        let wants = Wants::role(&sh, 0, Role::Tokens);
        for form in [F32_FORM, BF16_FORM] {
            for rows in [1u64, 2, 160] {
                if vocab != 129_280 && rows != 2 {
                    continue;
                }
                let dev = Device::default()
                    .on(Platform::preset("cuda", "sm_121").unwrap())
                    .pinned(Pins::default().activations(form))
                    .with(&Recipe::default())
                    .zoned(Cluster::mesh(4, ZoneKind::Gpu))
                    .ranked(vec![0, 1, 2, 3])
                    .as_rank(1);
                let plan = lower_upto(&sh, 0, wants, &[(Rows, rows)], &[], &dev).unwrap();
                let rules: Vec<_> = plan.steps.iter().map(|s| s.rule).collect();
                let names: Vec<_> = plan
                    .steps
                    .iter()
                    .map(|s| s.kernel.source().entry().to_owned())
                    .collect();
                assert!(rules.contains(&"cuda_dspark_markov"), "{rules:?}");
                assert!(!rules.contains(&"argmax"), "v={vocab} r={rows} {rules:?}");
                assert!(
                    names.iter().any(|n| n.starts_with(want_pair)),
                    "v={vocab} r={rows} f={} expected {want_pair}, got {names:?}",
                    form.name()
                );
                assert!(
                    names.iter().any(|n| n.starts_with(want_entry)),
                    "v={vocab} expected {want_entry}, got {names:?}"
                );
            }
        }
        let mut bad = sh;
        for n in &mut bad.nodes {
            if let Op::Row(r) = &mut n.op {
                for s in &mut r.0 {
                    if matches!(s, Stage::Shift(_)) {
                        *s = Stage::Shift(-1.0);
                    }
                }
            }
        }
        let dev = Device::default()
            .on(Platform::preset("cuda", "sm_121").unwrap())
            .zoned(Cluster::mesh(4, ZoneKind::Gpu))
            .ranked(vec![0, 1, 2, 3])
            .as_rank(0);
        let plan = lower_upto(&bad, 0, wants, &[(Rows, 2)], &[], &dev).unwrap();
        assert!(
            !plan
                .steps
                .iter()
                .any(|s| s.kernel.source().entry().starts_with(want_pair)),
            "mismatched pad fused for v={vocab}"
        );
    }
    for masked in [false, true] {
        let mut dims = vec![
            Dim::bounded(Rows, 160),
            Dim::fixed(Hidden, 512),
            Dim::fixed(Vocab, 129_280),
        ];
        if masked {
            dims.push(Dim::fixed(VocabWords, 129_280u64.div_ceil(32)));
            dims.push(Dim::fixed(EditWords, 0));
        }
        let m = Model::new(dims);
        let pt = Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        };
        let (x, bits) = if masked {
            let [x, b] = m.entry(EntryKind::Step, [pt, mask_port()]);
            (x, Some(b))
        } else {
            let [x] = m.entry(EntryKind::Step, [pt]);
            (x, None)
        };
        let mut p = vec![PathSeg::Field("head".into())];
        let w = Linear::declare(&m, &mut p, &[Hidden.into(), Vocab.into()]);
        let g = pick(&m, &x.matmul(&w), bits.as_ref(), None);
        let sh = own_rows(&shard(&g, &Parts::even(4)).unwrap().graph.wired(DType::Fp8)).unwrap();
        let wants = Wants::role(&sh, 0, Role::Tokens);
        let pins = Pins::default()
            .activations(BF16_FORM)
            .pin("head", tessera_lower::form::named("ec_mxfp8").unwrap());
        let dev = Device::default()
            .on(Platform::preset("cuda", "sm_121").unwrap())
            .pinned(pins)
            .with(&Recipe::default())
            .zoned(Cluster::mesh(4, ZoneKind::Gpu))
            .ranked(vec![0, 1, 2, 3])
            .as_rank(0);
        for rows in [1u64, 160] {
            let plan = lower_upto(&sh, 0, wants, &[(Rows, rows)], &[], &dev).unwrap();
            let names: Vec<_> = plan
                .steps
                .iter()
                .map(|s| s.kernel.source().entry().to_owned())
                .collect();
            assert!(
                names
                    .iter()
                    .any(|n| n.starts_with("cuda_dspark_reduce_pair")),
                "ec_mxfp8 masked={masked} r={rows} fell back: {names:?}"
            );
        }
    }
}

/// Checks direct 0-ULP tap parity at the DSpark YOCO boundary.
pub fn yoco_dspark_parity() {
    use tessera_engine::testing::open_engine;
    use tessera_engine_hooks::Hooks;
    use tessera_testkit::weights;

    let mut tcfg = ds41::Config::ds41_small();
    tcfg.stack.max_context = 48;
    let dcfg = ds41::dspark::Config::small(&tcfg);
    tcfg.stack.taps = dcfg.target_layers.clone();
    let tg = ds41::stepper::<ds41::Moe>(&tcfg);
    let tw = weights(&tg, &mut Noise(4107));
    let rows_all: Vec<_> = (0..20u32).map(|i| row(0, (i * 7 + 3) % 64, i)).collect();
    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let settings = host_settings();
    let open_t = || open_engine(&tg, &tw, 48, &Recipe::default(), &settings);
    let read_taps = |e: &mut Engine, rs: &[tessera_engine::Row]| -> Vec<f32> {
        let w = Hooks::tap_width(e).unwrap();
        let buf = Hooks::step_taps_only(e, rs).unwrap();
        buf.into_host(Hooks::runner(e), w).unwrap()[..rs.len() * w].to_vec()
    };
    let (mut t_ref, mut t_ok, mut t_bad) = (open_t(), open_t(), open_t());
    let tap_w = Hooks::tap_width(&t_ref).unwrap();
    assert_eq!((t_ref.yoco_tail(), t_ref.yoco_tap_back()), (7, 3));
    t_ref.fill(&rows_all[..10]).unwrap();
    let ref_t = read_taps(&mut t_ref, &rows_all[10..]);
    t_ok.fill_early(&rows_all[..10]).unwrap();
    let ok_t = read_taps(&mut t_ok, &rows_all[10..]);
    assert_eq!(max_diff(&ok_t[3 * tap_w..], &ref_t[3 * tap_w..]), 0.0);
    t_bad.fill_early(&rows_all[..13]).unwrap();
    let bad_t = read_taps(&mut t_bad, &rows_all[13..]);
    assert!(max_diff(&bad_t[..3 * tap_w], &ref_t[3 * tap_w..6 * tap_w]) > 0.0);
}

/// Verifies `yoco_tail` across non-YOCO and YOCO model families.
pub fn yoco_model_guard() {
    use tessera_engine_hooks::yoco_tail_split;
    use tessera_lower::{yoco_tail, yoco_tap_back};
    use tessera_models::qwen35::Mixing::{Full, Linear as LinMix};
    use tessera_models::shared::{PlainExperts, Swiglu};
    use tessera_models::{decoder, ernie55, gemma4, glm53f, hy4, mistral5, qwen4_exp, qwen35};
    use tessera_trace::Norm;

    let mut q4 = qwen4_exp::Config::dense_tiny();
    (q4.stack.max_seqs, q4.stack.max_context, q4.stack.layers) = (1, 64, 4);
    q4.layers = vec![LinMix, LinMix, LinMix, Full];
    let q4_plain = qwen4_exp::stepper::<qwen4_exp::DenseMlp>(&q4);
    q4.qsa = Some(qwen4_exp::Index {
        heads: 2,
        head_dim: 8,
        budget: 16,
        compress: 4,
    });
    let q4_qsa = qwen4_exp::stepper::<qwen4_exp::DenseMlp>(&q4);
    assert!(
        q4_qsa
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::Qsa(q) if q.block_cache.is_some()))
    );
    let mut g4_no_share = gemma4::small();
    g4_no_share.first_shared = g4_no_share.stack.layers;
    let non_yoco: [(&str, Graph); 11] = [
        (
            "llama",
            decoder::stepper::<Norm, Swiglu>(&decoder::Config::toy(1, 32)),
        ),
        (
            "qwen2",
            decoder::stepper::<(), Swiglu>(&decoder::Config::qwen2_small()),
        ),
        (
            "qwen3",
            decoder::stepper::<Norm, Swiglu>(&decoder::Config::qwen3_small()),
        ),
        ("qwen35", qwen35::stepper(&qwen35::small())),
        ("qwen4_plain", q4_plain),
        ("qwen4_qsa", q4_qsa),
        (
            "mistral5",
            mistral5::stepper::<mistral5::Moe>(&mistral5::Config::mistral5_small()),
        ),
        (
            "glm53",
            glm53f::stepper::<PlainExperts>(&glm53f::Config::glm53f_small()),
        ),
        (
            "hy4_full",
            hy4::stepper::<hy4::PlainLatent>(&hy4::Config::hy4_full_small()),
        ),
        (
            "hy4_flash",
            hy4::stepper::<hy4::PlainLatent>(&hy4::Config::hy4_flash(1, 32)),
        ),
        (
            "ernie55",
            ernie55::stepper::<ernie55::Moe>(&ernie55::Config::ernie55_small()),
        ),
    ];
    for (name, g) in non_yoco {
        assert_eq!((yoco_tail(&g, 0), yoco_tap_back(&g, 0)), (0, 0), "{name}");
    }
    let g4_ns = gemma4::stepper::<Linear>(&g4_no_share);
    assert_eq!((yoco_tail(&g4_ns, 0), yoco_tap_back(&g4_ns, 0)), (0, 0));

    let ds_g = ds41::stepper::<ds41::Moe>(&ds41::Config::ds41_small());
    assert_eq!((yoco_tail(&ds_g, 0), yoco_tap_back(&ds_g, 0)), (7, 0));

    for (k_eq_v, per_layer) in [(false, 128), (true, 0)] {
        let mut c = gemma4::small();
        (c.k_eq_v, c.per_layer) = (k_eq_v, per_layer);
        let g = gemma4::stepper::<Linear>(&c);
        assert_eq!((yoco_tail(&g, 0), yoco_tap_back(&g, 0)), (1, 0));
    }

    // Verify Wants::EARLY prunes Range-B layers on Gemma 4 and DS41.
    let dev = Device::guess(&host_settings());
    let g4 = gemma4::stepper::<Linear>(&gemma4::small());
    let sz4 = [(Seqs, 2), (Context, 128), (Rows, 8)];
    let tok4 = Wants::role(&g4, 0, Role::Tokens);
    let full4 = lower_upto(&g4, 0, tok4, &sz4, &[], &dev).unwrap();
    let none4 = lower_upto(&g4, 0, Wants::NONE, &sz4, &[], &dev).unwrap();
    let early4 = lower_upto(&g4, 0, Wants::EARLY, &sz4, &[], &dev).unwrap();
    assert!(early4.steps.len() < full4.steps.len());
    assert_eq!(early4.steps.len(), none4.steps.len());
    for w in &early4.weights {
        let nm = PathSeg::dotted(&g4.weights[w.weight as usize].path);
        assert!(
            !nm.starts_with("layers.2.")
                && !nm.starts_with("layers.3.")
                && !nm.starts_with("attention.2.")
                && !nm.starts_with("attention.3."),
            "Range-B weight leaked into Wants::EARLY: {nm}"
        );
    }
    let sz_ds = [(Seqs, 2), (Context, 16), (Rows, 8)];
    let full_ds = lower_upto(&ds_g, 0, Wants::NONE, &sz_ds, &[], &dev).unwrap();
    let early_ds = lower_upto(&ds_g, 0, Wants::EARLY, &sz_ds, &[], &dev).unwrap();
    assert!(early_ds.steps.len() < full_ds.steps.len());

    // 8K with 2K chunks: 3*2048 + 2047 early Range-A + 1-row Range-B.
    assert_eq!(yoco_tail_split(8192, 0, 0, (2048, 1, 0)), 0);
    assert_eq!(yoco_tail_split(8192, 0, 2048, (2048, 1, 0)), 0);
    assert_eq!(yoco_tail_split(8192, 0, 4096, (2048, 1, 0)), 0);
    assert_eq!(yoco_tail_split(8192, 0, 6144, (2048, 1, 0)), 1);
}

/// Checks 0-ULP parity for Gemma 4 pure and bounded-KV YOCO.
pub fn gemma4_yoco_parity() {
    use tessera_engine::testing::{batch_events, collect_ids, gen_ids, kept_k, open_engine, req};
    use tessera_engine::{Batch, BoundedKvConfig, BoundedKvMode, Fair};
    use tessera_models::gemma4;
    use tessera_testkit::weights;

    let settings = host_settings();
    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let tiny_g4 = || {
        let mut c = gemma4::small();
        (c.stack.hidden, c.stack.head_dim, c.stack.ffn) = (16, 8, 32);
        (c.full_head_dim, c.full_turned, c.per_layer) = (16, 4, 8);
        c
    };
    let mut cfg = tiny_g4();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (2, 384);
    let g = gemma4::stepper::<Linear>(&cfg);
    let ws = weights(&g, &mut Noise(4401));
    let bws = float_weights(&g, 4401);
    let rows_all: Vec<_> = (0..20u32)
        .map(|i| row(0, (i * 11 + 5) % cfg.stack.vocab as u32, i))
        .collect();
    let mut e_ref = open_engine(&g, &ws, 384, &Recipe::default(), &settings);
    let mut e_early = open_engine(&g, &ws, 384, &Recipe::default(), &settings);
    assert_eq!((e_early.yoco_tail(), e_early.yoco_tap_back()), (1, 0));
    e_ref.fill(&rows_all[..15]).unwrap();
    e_early.fill_early(&rows_all[..15]).unwrap();
    let (lr, _) = e_ref.last_logits(&rows_all[15..16]).unwrap();
    let (le, _) = e_early.last_logits(&rows_all[15..16]).unwrap();
    assert_eq!(max_diff(&lr, &le), 0.0);
    for i in 16..20 {
        let (dr, _) = e_ref.last_logits(&rows_all[i..i + 1]).unwrap();
        let (de, _) = e_early.last_logits(&rows_all[i..i + 1]).unwrap();
        assert_eq!(max_diff(&dr, &de), 0.0);
    }

    // Batch prefill skip + prefix reuse keeps slot_floor at zero.
    let p1: Vec<u32> = (0..14).map(|i| (i * 7 + 3) % 64).collect();
    let p2 = [&p1[..10], &[21, 22, 23, 24]].concat();
    let mut base = open_engine(&g, &ws, 384, &Recipe::default(), &settings);
    let want1 = gen_ids(&mut base, req(&p1, 5));
    let want2 = gen_ids(&mut base, req(&p2, 5));
    let mut eng = open_engine(&g, &ws, 384, &Recipe::default(), &settings);
    let mut b = Batch::new(&mut eng, Box::new(Fair));
    b.budget(4);
    b.reuse();
    assert_eq!(collect_ids(&batch_events(&mut b, &p1, 5)), want1);
    let ev2 = batch_events(&mut b, &p2, 5);
    assert_eq!(collect_ids(&ev2), want2);
    assert!(kept_k(&ev2).is_some_and(|k| k >= 10), "ev2={ev2:?}");

    // Bounded-KV YOCO 0-ULP parity across Merge and Streaming compactions.
    let rows_long: Vec<_> = (0..330u32)
        .map(|i| row(0, (i * 13 + 7) % cfg.stack.vocab as u32, i))
        .collect();
    for mode in [BoundedKvMode::Merge, BoundedKvMode::Streaming] {
        let bcfg = BoundedKvConfig {
            mode,
            sinks: 64,
            pinned: 0,
            merged: 64,
            window: 64,
            slack: 64,
            ..BoundedKvConfig::default()
        };
        let open_b = || {
            let mut e =
                Engine::open_bounded(g.clone(), 384, &Recipe::default(), &settings, bcfg).unwrap();
            e.load(&bws).unwrap();
            e
        };
        let (mut b_ref, mut b_early) = (open_b(), open_b());
        assert!(b_early.bounded_plan().is_some());
        assert_eq!(b_early.yoco_tail(), 1);
        b_ref.fill(&rows_long[..325]).unwrap();
        b_early.fill_early(&rows_long[..325]).unwrap();
        let (lr, _) = b_ref.last_logits(&rows_long[325..326]).unwrap();
        let (le, _) = b_early.last_logits(&rows_long[325..326]).unwrap();
        assert_eq!(max_diff(&lr, &le), 0.0, "mode={mode:?}");
        assert_eq!(b_ref.bounded_stats(0).unwrap().compactions, 2);
        assert_eq!(b_early.bounded_stats(0).unwrap().compactions, 2);
        for i in 326..330 {
            let (dr, _) = b_ref.last_logits(&rows_long[i..i + 1]).unwrap();
            let (de, _) = b_early.last_logits(&rows_long[i..i + 1]).unwrap();
            assert_eq!(max_diff(&dr, &de), 0.0, "decode {i} mode={mode:?}");
        }
        let p_long: Vec<u32> = rows_long[..326].iter().map(|r| r.token).collect();
        let want_b = gen_ids(&mut open_b(), req(&p_long, 4));
        let mut b_eng = open_b();
        let mut batch = Batch::new(&mut b_eng, Box::new(Fair));
        batch.budget(64);
        assert_eq!(collect_ids(&batch_events(&mut batch, &p_long, 4)), want_b);
    }

    // Hybrid SWA+Global bounded YOCO (`yoco_tail == 7`) passes 0-ULP.
    let mut hyb = tiny_g4();
    (hyb.stack.layers, hyb.first_shared, hyb.per_layer) = (6, 3, 0);
    (hyb.stack.max_seqs, hyb.stack.max_context) = (1, 384);
    let hg = gemma4::stepper::<Linear>(&hyb);
    let hws = float_weights(&hg, 4409);
    let bcfg = BoundedKvConfig {
        mode: BoundedKvMode::Merge,
        sinks: 64,
        pinned: 0,
        merged: 64,
        window: 64,
        slack: 64,
        ..BoundedKvConfig::default()
    };
    let open_h = || {
        let mut e =
            Engine::open_bounded(hg.clone(), 384, &Recipe::default(), &settings, bcfg).unwrap();
        e.load(&hws).unwrap();
        e
    };
    let (mut h_ref, mut h_early) = (open_h(), open_h());
    assert!(h_early.bounded_plan().is_some());
    assert_eq!(h_early.yoco_tail(), 7);
    h_ref.fill(&rows_long[..319]).unwrap();
    h_early.fill_early(&rows_long[..319]).unwrap();
    let (hr, _) = h_ref.last_logits(&rows_long[319..326]).unwrap();
    let (he, _) = h_early.last_logits(&rows_long[319..326]).unwrap();
    assert_eq!(max_diff(&hr, &he), 0.0);

    // DS41 has no global Mask::Causal layers: bounded plan stays inactive.
    let mut dsc = ds41::Config::ds41_small();
    dsc.stack.max_context = 256;
    let dsg = ds41::stepper::<ds41::Moe>(&dsc);
    let dse = Engine::open_bounded(dsg, 256, &Recipe::default(), &settings, bcfg).unwrap();
    assert!(dse.bounded_plan().is_none() && dse.yoco_tail() == 7);
}
