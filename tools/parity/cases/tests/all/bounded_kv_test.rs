//! End-to-end bounded KV engine, compaction, and batch tests.

use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::testing::{host_settings, loopback_links, row, two_place};
use tessera_engine::{BoundedKvConfig, BoundedKvMode, Engine, Recipe, Row, Weight};
use tessera_graph::{EntryKind, Graph, Pairs};
use tessera_models::decoder::{self, Scales};
use tessera_models::rope_scale::Scaled;
use tessera_models::shared::{Stack, Swiglu};
use tessera_models::{gemma4, glm53f, inkling2, mla, qwen4_exp};
use tessera_parity_cases::{
    assert_logits_exact, bounded_bias_gate, bounded_bias_reupload, bounded_check_mla_plan,
    bounded_check_presets, bounded_check_qsa_prune, bounded_check_rewrite_guards,
    bounded_compact_batch, bounded_compact_nope, bounded_reuse_prefix, frame,
};
use tessera_testkit::{Noise, max_abs_diff, weights};

type Setup = (Graph, Vec<Weight>);

/// A small decoder with `seqs` slots and its noise weights.
fn model(seqs: u64, head_dim: u64) -> Setup {
    let mut stack = Stack::small(4 * head_dim, head_dim, 4 * head_dim);
    (stack.vocab, stack.max_seqs, stack.max_context) = (128, seqs, 2048);
    (stack.layers, stack.heads) = (2, 4);
    let cfg = decoder::Config {
        stack,
        kv_heads: 2,
        rope_theta: 10_000.0,
        rope_scale: None,
        eps: 1e-6,
        experts: 0,
        top_k: 0,
        scales: Scales::default(),
        tied: false,
    };
    let g = decoder::stepper::<(), Swiglu<tessera_trace::Linear>>(&cfg);
    let ws = weights(&g, &mut Noise(11))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    (g, ws)
}

#[test]
fn compact_batch() {
    bounded_compact_batch(model(1, 64));
}

fn small_mla_cfg() -> mla::Config {
    let mut cfg = mla::Config::deepseek_small();
    cfg.stack = Stack::sized([128, 32, 2, 2, 16, 32], 1, 2048);
    (cfg.dense_layers, cfg.q_latent, cfg.dense_ffn) = (1, 16, 32);
    (cfg.nope, cfg.rope, cfg.latent, cfg.experts) = (8, 8, 16, 4);
    cfg
}

#[test]
fn compact_mla() {
    let mut cfg = small_mla_cfg();
    let g = mla::stepper::<mla::Moe>(&cfg);
    bounded_check_mla_plan(&g, (16, 8, 4, Pairs::Adjacent));
    let ws = weights(&g, &mut Noise(19))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    bounded_compact_batch((g.clone(), ws));

    cfg.rope_scale = Some(mla::RopeScale {
        scaled: Scaled {
            inv_freq: vec![1.0, 0.5, 0.25, 0.125],
            attention: 1.0,
        },
        score: 1.0,
    });
    let mut ds = Stack::small(64, 16, 64);
    (ds.vocab, ds.max_seqs, ds.max_context, ds.layers, ds.heads) = (128, 1, 2048, 2, 4);
    let dcfg = decoder::Config {
        stack: ds,
        kv_heads: 2,
        rope_scale: Some(Scaled {
            inv_freq: vec![1.0; 8],
            attention: 1.0,
        }),
        ..decoder::Config::qwen2_small()
    };
    let mut icfg = inkling2::Config::small();
    icfg.stack.max_context = 2048;
    bounded_check_rewrite_guards(
        &g,
        &[
            mla::stepper::<mla::Moe>(&cfg),
            decoder::stepper::<(), Swiglu<tessera_trace::Linear>>(&dcfg),
        ],
        &inkling2::stepper::<inkling2::Plain>(&icfg),
    );

    let mut gcfg = glm53f::Config::glm53f_small();
    gcfg.stack = Stack::sized([128, 16, 2, 2, 8, 8], 1, 2048);
    let gg = glm53f::stepper::<glm53f::Plain>(&gcfg);
    let gws = weights(&gg, &mut Noise(23))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    bounded_compact_nope((gg, gws));

    let presets: Vec<(&str, Graph)> = tessera_models::preset::PRESETS
        .iter()
        .filter_map(|e| {
            let g = (e.value.small?)();
            g.entries
                .iter()
                .any(|en| en.kind == EntryKind::Step)
                .then(|| (e.keys[0], g))
        })
        .collect();
    bounded_check_presets(&presets);
}

#[test]
fn reuse_prefix() {
    bounded_reuse_prefix(model(2, 16));
}

/// A rank over `links`, or the engine alone.
fn opened(links: Option<[Sockets; 2]>, cfg: BoundedKvConfig) -> Engine {
    let (g, stored) = model(1, 16);
    let (recipe, settings) = (Recipe::default(), host_settings());
    let mut engine = match links {
        Some([sums, control]) => {
            let control: Box<dyn Transport> = Box::new(control);
            let place = two_place(false);
            let at = (&recipe, &settings);
            Engine::open_ranked_bounded(g, 2048, at, place, sums, control, cfg).unwrap()
        }
        None => Engine::open_bounded(g, 2048, &recipe, &settings, cfg).unwrap(),
    };
    engine.load(&stored).unwrap();
    engine
}

/// Ranks compact their own heads in step with the lead.
#[test]
fn bounded_ranks() {
    let rows: Vec<Row> = (0..600)
        .map(|i| row(0, ((i * 7 + 3) % 60 + 1) as u32, i as u32))
        .collect();
    let zero = BoundedKvConfig {
        bias_scale: 0.0,
        ..frame(BoundedKvMode::Merge)
    };
    for cfg in [
        frame(BoundedKvMode::Streaming),
        zero,
        frame(BoundedKvMode::Merge),
    ] {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let follower = std::thread::spawn(move || {
            opened(Some([s1, c1]), cfg).follow().unwrap();
        });
        let mut lead = opened(Some([s0, c0]), cfg);
        let mut alone = opened(None, cfg);
        // The second pass starts from a reset slot.
        for _ in 0..2 {
            let (got, _) = lead.last_logits(&rows).unwrap();
            let (want, _) = alone.last_logits(&rows).unwrap();
            let top = want.iter().fold(1.0f32, |m, x| m.max(x.abs()));
            assert!(max_abs_diff(&got, &want) / top < 1e-2);
            let cursors = |e: &Engine| {
                let s = e.bounded_stats(0).unwrap();
                (s.t_true, s.t_frame, s.compactions)
            };
            assert_eq!(cursors(&lead), cursors(&alone));
            assert!(cursors(&lead).2 >= 5);
            lead.reset_slot(0);
            alone.reset_slot(0);
        }
        assert!(lead.global_kv_bytes() < alone.global_kv_bytes());
        lead.dismiss().unwrap();
        follower.join().unwrap();
    }
}

#[test]
fn bias_fast_attend() {
    let mut ds = Stack::small(256, 128, 256);
    (ds.max_seqs, ds.max_context, ds.layers, ds.heads) = (1, 2560, 1, 8);
    let dcfg = decoder::Config {
        stack: ds,
        kv_heads: 2,
        ..decoder::Config::qwen2_small()
    };
    let mut gcfg = gemma4::small();
    (gcfg.stack.max_seqs, gcfg.stack.max_context, gcfg.per_layer) = (1, 2560, 0);
    (gcfg.stack.layers, gcfg.first_shared) = (2, 2);
    (gcfg.full_head_dim, gcfg.full_turned) = (512, 64);
    let mut mcfg = mla::Config::deepseek_small();
    mcfg.stack = Stack::sized([64, 128, 1, 16, 128, 128], 1, 2560);
    (mcfg.dense_layers, mcfg.q_latent) = (1, 128);
    (mcfg.nope, mcfg.rope, mcfg.latent) = (128, 64, 512);
    bounded_bias_gate([
        (
            "gqa128",
            decoder::stepper::<(), Swiglu<tessera_trace::Linear>>(&dcfg),
        ),
        ("gemma4", gemma4::stepper::<tessera_trace::Linear>(&gcfg)),
        ("mla", mla::stepper::<mla::Moe>(&mcfg)),
    ]);
}

#[test]
fn prune_qsa_regions() {
    let mut cfg = qwen4_exp::Config::dense_tiny();
    cfg.multimodal = true;
    cfg.stack.max_context = 2048;
    let base = qwen4_exp::stepper::<qwen4_exp::DenseMlp>(&cfg);
    bounded_check_qsa_prune(&base, model(1, 16).0);
}

#[test]
fn bounded_bias_bit_exact() {
    bounded_bias_reupload(model(2, 16));
}

#[derive(Default)]
struct BiasSpy {
    uploads: std::sync::Mutex<Vec<(usize, usize)>>,
    skipped: std::sync::atomic::AtomicUsize,
    write_at: std::sync::atomic::AtomicUsize,
    fail_upload: std::sync::Mutex<Option<(usize, usize)>>,
    fail_copy: std::sync::atomic::AtomicBool,
}

struct BiasSpyBuf(Vec<u8>, std::sync::Arc<BiasSpy>, bool);

impl tessera_engine::testing::Backing for BiasSpyBuf {
    fn bytes(&self) -> usize {
        self.0.len()
    }
    fn mapped(&self) -> Option<&[u8]> {
        Some(&self.0)
    }
    fn mapped_mut(&mut self) -> Option<&mut [u8]> {
        Some(&mut self.0)
    }
    fn as_any(&self) -> &(dyn std::any::Any + 'static) {
        self
    }
    fn upload(&mut self, at: usize, src: &[u8]) -> Result<(), tessera_engine::testing::MemError> {
        if self.2 {
            let mut target = self.1.fail_upload.lock().unwrap();
            if *target == Some((at, src.len())) {
                *target = None;
                return Err(tessera_engine::testing::MemError::Device("injected".into()));
            }
            drop(target);
            self.1.uploads.lock().unwrap().push((at, src.len()));
        }
        self.0[at..at + src.len()].copy_from_slice(src);
        Ok(())
    }
    fn download(&self, at: usize, out: &mut [u8]) -> Result<(), tessera_engine::testing::MemError> {
        out.copy_from_slice(&self.0[at..at + out.len()]);
        Ok(())
    }
}

fn bind_bias_spy(
    h: &mut tessera_run::held::Held,
    p: &tessera_engine::Plan,
    s: &std::sync::Arc<BiasSpy>,
) -> Result<(), tessera_run::Error> {
    use tessera_engine::testing::Buffer;
    use tessera_run::held::Holds;
    h.bind(p, |z, n, k| {
        Ok(Buffer::new(
            z,
            BiasSpyBuf(vec![0; n], std::sync::Arc::clone(s), k == Holds::Control),
        ))
    })
    .map(drop)
}

struct BiasSpyRun(
    Box<dyn tessera_run::Run>,
    std::sync::Arc<BiasSpy>,
    usize,
    std::sync::Arc<std::sync::Mutex<tessera_engine::Slot>>,
);

impl tessera_run::Run for BiasSpyRun {
    fn base(&self) -> &tessera_run::Base {
        self.0.base()
    }
    fn base_mut(&mut self) -> &mut tessera_run::Base {
        self.0.base_mut()
    }
    fn device(&self) -> String {
        self.0.device()
    }
    fn platform(&self) -> tessera_run::Platform {
        self.0.platform()
    }
    fn precision(&self) -> tessera_run::Precision {
        self.0.precision()
    }
    fn validate_plan(&self, p: &tessera_engine::Plan) -> Result<(), tessera_run::Error> {
        self.0.validate_plan(p)
    }
    fn submit(&mut self, s: std::ops::Range<usize>) -> Result<(), tessera_run::Error> {
        self.0.submit(s)
    }
    fn repeat(&mut self, s: usize, t: usize) -> Result<f64, tessera_run::Error> {
        self.0.repeat(s, t)
    }
    fn replan(&mut self, p: &tessera_engine::Plan) -> Result<(), tessera_run::Error> {
        *self.3.lock().unwrap() = p.inputs[self.2];
        if p.id != 0 && p.id == self.0.plan().id {
            return Ok(());
        }
        bind_bias_spy(self.0.held_mut(), p, &self.1)?;
        self.0.replan(p)
    }
    fn feed_skip(
        &mut self,
        ins: &[tessera_engine::testing::View],
        skip: &[bool],
    ) -> Result<(), tessera_run::Error> {
        if skip.get(self.2).copied().unwrap_or(false) {
            self.1
                .skipped
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.0.feed_skip(ins, skip)
    }
    fn write_at(
        &mut self,
        slot: tessera_engine::Slot,
        offset: usize,
        bytes: &[u8],
    ) -> Result<(), tessera_run::Error> {
        self.1
            .write_at
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.0.write_at(slot, offset, bytes)
    }
    fn copy_from(
        &mut self,
        dst: tessera_engine::Slot,
        off: usize,
        _src: u64,
        bytes: usize,
    ) -> Result<(), tessera_run::Error> {
        if self
            .1
            .fail_copy
            .swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            return Err(tessera_run::Error::Unaddressed(0));
        }
        let corrupt: Vec<u8> = std::iter::repeat_n(100.0f32.to_ne_bytes(), bytes / 4)
            .flatten()
            .collect();
        self.0.held_mut().upload_at(dst, off, &corrupt)?;
        Ok(())
    }
}

type SpyFixture = (
    Engine,
    std::sync::Arc<BiasSpy>,
    std::sync::Arc<std::sync::Mutex<tessera_engine::Slot>>,
    usize,
);

fn open_spy_bounded(g: Graph, stored: &[Weight], cfg: BoundedKvConfig) -> SpyFixture {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    use std::sync::{Arc, Mutex};
    let settings = host_settings();
    let spy = Arc::new(BiasSpy::default());
    let cur_slot = Arc::new(Mutex::new(tessera_engine::Slot::floats(0, 0)));
    let bi_cell = Arc::new(AtomicUsize::new(0));
    let (sr, sc, sb) = (
        Arc::clone(&spy),
        Arc::clone(&cur_slot),
        Arc::clone(&bi_cell),
    );
    let mut eng = tessera_engine::testing::open_bounded_with(
        g,
        2048,
        &Recipe::default(),
        &settings,
        cfg,
        |p| {
            let mut inner = tessera_run::open(p.clone(), &settings)?;
            *inner.held_mut() = tessera_run::held::Held::default();
            bind_bias_spy(inner.held_mut(), &p, &sr)?;
            let bi = p
                .inputs
                .iter()
                .position(|s| s.form.dtype() == tessera_graph::DType::F32)
                .unwrap();
            sb.store(bi, Relaxed);
            *sc.lock().unwrap() = p.inputs[bi];
            Ok(Box::new(BiasSpyRun(inner, sr, bi, sc)))
        },
    )
    .unwrap();
    eng.load(stored).unwrap();
    let bi = eng.probe().graph().entries[0]
        .inputs
        .iter()
        .position(|p| p.role == tessera_engine::Role::SlotBias)
        .unwrap();
    assert_eq!(bi, bi_cell.load(Relaxed));
    let bplan = eng.bounded_plan().unwrap();
    let stride = bplan.config.c_max() * bplan.total_bias_heads * 4;
    (eng, spy, cur_slot, stride)
}

fn bias_uploads(
    spy: &BiasSpy,
    cur_slot: &std::sync::Mutex<tessera_engine::Slot>,
) -> Vec<(usize, usize)> {
    let s = *cur_slot.lock().unwrap();
    let (lo, hi) = (s.start(), s.start() + s.bytes());
    spy.uploads
        .lock()
        .unwrap()
        .drain(..)
        .filter(|&(a, n)| a >= lo && a + n <= hi)
        .map(|(a, n)| (a - lo, n))
        .collect()
}

fn bias_seq(s: u32, r: std::ops::Range<u32>) -> Vec<Row> {
    r.map(|p| row(s, (p % 60) + 1, p)).collect()
}

fn check_partial_failure(
    eng: &mut Engine,
    spy: &BiasSpy,
    cur_slot: &std::sync::Mutex<tessera_engine::Slot>,
    stride: usize,
) {
    let full = stride * 2;
    eng.reset_slot(0);
    eng.reset_slot(1);
    eng.fill(&bias_seq(0, 0..255)).unwrap();
    eng.fill(&bias_seq(1, 0..255)).unwrap();
    spy.uploads.lock().unwrap().clear();
    eng.step(&[row(0, 1, 255), row(1, 2, 255)]).unwrap();
    assert_eq!(bias_uploads(spy, cur_slot), &[(0, full)]);
    let bias_start = cur_slot.lock().unwrap().start();
    *spy.fail_upload.lock().unwrap() = Some((bias_start + stride, stride));
    spy.uploads.lock().unwrap().clear();
    assert!(eng.step(&[row(0, 3, 256), row(1, 4, 256)]).is_err());
    assert_eq!(bias_uploads(spy, cur_slot), &[(0, stride)]);
    assert!(spy.fail_upload.lock().unwrap().is_none());
    spy.uploads.lock().unwrap().clear();
    eng.step(&[row(0, 3, 256), row(1, 4, 256)]).unwrap();
    assert_eq!(bias_uploads(spy, cur_slot), &[(0, full)]);
    spy.uploads.lock().unwrap().clear();
    eng.step(&[row(0, 5, 257), row(1, 6, 257)]).unwrap();
    assert_eq!(bias_uploads(spy, cur_slot), &[]);
}

fn check_copy_invalidation(g: Graph, stored: &[Weight], cfg: BoundedKvConfig) {
    use std::sync::atomic::Ordering::Relaxed;
    use tessera_engine::testing::copy_from_hook;

    let (mut copy_eng, cspy, cslot, cstride) = open_spy_bounded(g.clone(), stored, cfg);
    let mut ref_eng =
        Engine::open_bounded(g, 2048, &Recipe::default(), &host_settings(), cfg).unwrap();
    ref_eng.load(stored).unwrap();
    let cfull = cstride * 2;
    cspy.uploads.lock().unwrap().clear();
    assert_logits_exact(&mut copy_eng, &mut ref_eng, &[row(0, 1, 0)], "copy_init");
    assert_eq!(bias_uploads(&cspy, &cslot), &[(0, cfull)]);
    assert_logits_exact(&mut copy_eng, &mut ref_eng, &[row(0, 2, 1)], "copy_steady");
    assert_eq!(bias_uploads(&cspy, &cslot), &[]);
    let dst = *cslot.lock().unwrap();
    copy_from_hook(&mut copy_eng, dst, 0, 0, 4).unwrap();
    cspy.uploads.lock().unwrap().clear();
    assert_logits_exact(&mut copy_eng, &mut ref_eng, &[row(0, 3, 2)], "copy_ok");
    assert_eq!(bias_uploads(&cspy, &cslot), &[(0, cfull)]);
    assert_logits_exact(&mut copy_eng, &mut ref_eng, &[row(0, 4, 3)], "copy_ok_next");
    assert_eq!(bias_uploads(&cspy, &cslot), &[]);
    cspy.fail_copy.store(true, Relaxed);
    assert!(copy_from_hook(&mut copy_eng, dst, 0, 0, 4).is_err());
    cspy.uploads.lock().unwrap().clear();
    assert_logits_exact(&mut copy_eng, &mut ref_eng, &[row(0, 5, 4)], "copy_err");
    assert_eq!(bias_uploads(&cspy, &cslot), &[(0, cfull)]);
    assert_logits_exact(
        &mut copy_eng,
        &mut ref_eng,
        &[row(0, 6, 5)],
        "copy_err_next",
    );
    assert_eq!(bias_uploads(&cspy, &cslot), &[]);
}

#[test]
fn bounded_bias_dirty_upload() {
    use std::sync::atomic::Ordering::Relaxed;

    let (g, stored) = model(2, 16);
    let mut cfg = frame(BoundedKvMode::Merge);
    cfg.bias_scale = 1.0;
    let (mut eng, spy, cur_slot, stride) = open_spy_bounded(g.clone(), &stored, cfg);
    let full = stride * 2;
    let chk = |e: &mut Engine, rs: &[Row], want: &[(usize, usize)]| {
        spy.uploads.lock().unwrap().clear();
        e.step(rs).unwrap();
        assert_eq!(bias_uploads(&spy, &cur_slot), want);
    };

    // First decode uploads full buffer. Steady-state decodes upload zero bytes.
    chk(&mut eng, &[row(0, 1, 0)], &[(0, full)]);
    for p in 1..4u32 {
        chk(&mut eng, &[row(0, p + 1, p)], &[]);
    }
    assert!(spy.skipped.load(Relaxed) >= 4 && spy.write_at.load(Relaxed) >= 1);

    // Compacting slot 0 uploads only slot 0, then zero bytes.
    eng.fill(&bias_seq(0, 4..256)).unwrap();
    eng.step(&[row(1, 2, 0)]).unwrap();
    chk(&mut eng, &[row(0, 3, 256)], &[(0, stride)]);
    chk(&mut eng, &[row(0, 4, 257)], &[]);
    chk(&mut eng, &[row(1, 5, 1)], &[]);

    // Zero-slot reset skips upload. Dirty reset uploads slot 0.
    eng.reset_slot(1);
    chk(&mut eng, &[row(1, 6, 0)], &[]);
    eng.reset_slot(0);
    chk(&mut eng, &[row(0, 7, 0)], &[(0, stride)]);
    eng.reset_slot(0);
    chk(&mut eng, &[row(0, 8, 0)], &[]);

    // Compacting and rewinding slot 1 uploads slot 1 only.
    eng.fill(&bias_seq(1, 1..256)).unwrap();
    eng.step(&[row(0, 9, 1)]).unwrap();
    chk(&mut eng, &[row(1, 10, 256)], &[(stride, stride)]);
    assert!(eng.rewind_bounded(1, 16));
    chk(&mut eng, &[row(1, 11, 16)], &[(stride, stride)]);

    // Plan switch between Rows buckets forces full re-upload.
    chk(&mut eng, &[row(0, 1, 2), row(1, 2, 17)], &[(0, full)]);
    chk(&mut eng, &[row(0, 3, 3)], &[(0, full)]);

    // Mid-partial-upload failure and Hooks::copy_from invalidation paths.
    check_partial_failure(&mut eng, &spy, &cur_slot, stride);
    check_copy_invalidation(g, &stored, cfg);
}
