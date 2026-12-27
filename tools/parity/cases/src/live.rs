//! Live sequences rewind to what a fresh prefill gives.
use std::sync::{Arc, Mutex};
use tessera_engine::testing::{
    answer as run_answer, batch_events, collect_ids, float_weights, host_settings, image,
    open_engine, req,
};
use tessera_engine::{
    Batch, BatchDFlash, BatchDfly, BatchMtp, CostModel, DflyDrafter, Drafter, DualSelector, Engine,
    Error, Event, Fair, LiveBatch, LiveId, MtpDrafter, Reason, Recipe, Request, Sink, SpecLen,
    VisualPrompt, VisualSpan, Weight, qwen35,
};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_testkit::{Noise, weights};

trait LiveInspect: LiveBatch {
    fn tokens(&self, id: LiveId) -> Option<&[u32]>;
    fn set(&mut self, id: LiveId, tokens: &[u32]) -> Result<usize, Error>;
    fn enable_reuse(&mut self);
    fn step_one(&mut self) -> bool;
}

macro_rules! live_inspect {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl LiveInspect for $ty {
                fn tokens(&self, id: LiveId) -> Option<&[u32]> {
                    self.live_tokens(id)
                }
                fn set(&mut self, id: LiveId, tokens: &[u32]) -> Result<usize, Error> {
                    self.live_set(id, tokens)
                }
                fn enable_reuse(&mut self) {
                    self.reuse();
                }
                fn step_one(&mut self) -> bool {
                    self.step().unwrap()
                }
            }
        )+
    };
}

live_inspect!(Batch<'_>, BatchDFlash<'_>, BatchDfly<'_>, BatchMtp<'_>);

const A: [u32; 6] = [1, 3, 5, 2, 7, 4];
const B: [u32; 9] = [1, 3, 5, 2, 7, 4, 9, 6, 2];
const C: [u32; 10] = [1, 3, 5, 2, 7, 4, 8, 5, 11, 3];
const D: [u32; 5] = [9, 8, 7, 6, 5];

type Heard = Arc<Mutex<Vec<Event>>>;
type Open<'a> = &'a dyn Fn(&Recipe) -> Engine;

fn answer(max_tokens: usize, stop: Option<usize>) -> (Request, Sink, Heard) {
    let heard: Heard = Arc::default();
    let log = heard.clone();
    let sink = move |e: Event| {
        let mut all = log.lock().unwrap();
        all.push(e);
        let n = all.iter().filter(|e| matches!(e, Event::Token(_))).count();
        stop.is_none_or(|limit| n < limit)
    };
    (req(&[], max_tokens), Box::new(sink), heard)
}

fn generated<B: LiveBatch>(
    batch: &mut B,
    step: &mut impl FnMut(&mut B) -> bool,
    id: LiveId,
    max_tokens: usize,
    stop: Option<usize>,
) -> (Vec<u32>, usize) {
    let (request, sink, heard) = answer(max_tokens, stop);
    batch.live_generate(id, request, sink).unwrap();
    while step(batch) {}
    let evs = heard.lock().unwrap();
    let drafted: usize = evs
        .iter()
        .filter_map(|e| match e {
            Event::Spec { drafted, .. } => Some(*drafted),
            _ => None,
        })
        .sum();
    (collect_ids(&evs), drafted)
}

fn chances<B: LiveBatch>(batch: &B, id: LiveId, vocab: u32) -> Vec<f32> {
    let ids: Vec<u32> = (0..vocab).collect();
    let p = batch.live_peek(id, &ids).unwrap();
    assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-4);
    p
}

fn near(got: &[f32], want: &[f32]) {
    assert!(tessera_testkit::max_abs_diff(got, want) < 1e-5);
}

fn fresh(open: Open, vocab: u32, tokens: &[u32], max_tokens: usize) -> (Vec<f32>, Vec<u32>) {
    let mut engine = open(&Recipe::default());
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    let id = batch.live_open().unwrap();
    assert_eq!(batch.live_set(id, tokens).unwrap(), 0);
    let mut step = |b: &mut Batch| b.step().unwrap();
    let p = chances(&batch, id, vocab);
    let (ids, _) = generated(&mut batch, &mut step, id, max_tokens, None);
    let mut other = open(&Recipe::default());
    let plain = batch_events(
        &mut Batch::new(&mut other, Box::new(Fair)),
        tokens,
        max_tokens,
    );
    assert_eq!(ids, collect_ids(&plain), "a live answer is a plain answer");
    (p, ids)
}

/// Checks `batch` live operations against fresh target peeks and answers.
fn check_live_batch<B: LiveInspect>(
    batch: &mut B,
    mut step: impl FnMut(&mut B) -> bool,
    open: Open,
    vocab: u32,
    expect_spec: bool,
    single_slot: bool,
) {
    let [
        (want_a, _),
        (want_b, ans_b),
        (want_c, ans_c),
        (want_d, ans_d),
    ] = [&A[..], &B, &C, &D].map(|s| fresh(open, vocab, s, 6));
    let stopped =
        |log: &Heard| matches!(log.lock().unwrap().last(), Some(Event::Done(Reason::Stop)));
    let id = batch.live_open().unwrap();
    batch.set(id, &A).unwrap();
    let mark = batch.live_mark(id).unwrap();
    assert_eq!(batch.set(id, &B).unwrap(), A.len());
    near(&chances(batch, id, vocab), &want_b);
    for kept in [A.len(), C.len()] {
        assert_eq!(batch.set(id, &C).unwrap(), kept);
        near(&chances(batch, id, vocab), &want_c);
    }
    batch.live_rewind(id, mark).unwrap();
    assert_eq!(batch.tokens(id).unwrap(), A);
    near(&chances(batch, id, vocab), &want_a);
    batch.set(id, &C).unwrap();
    let (got_c, drafted_c) = generated(batch, &mut step, id, 6, None);
    assert_eq!(got_c, ans_c);
    if expect_spec {
        assert!(
            drafted_c > 0,
            "expected speculative drafting during live_generate"
        );
    }
    // Multi-turn continuation right after a completed live answer.
    let mut turn2 = batch.tokens(id).unwrap().to_vec();
    turn2.extend_from_slice(&[4, 2, 1]);
    let (want_t2, ans_t2) = fresh(open, vocab, &turn2, 4);
    batch.set(id, &turn2).unwrap();
    near(&chances(batch, id, vocab), &want_t2);
    let (got_t2, drafted_t2) = generated(batch, &mut step, id, 4, None);
    assert_eq!(got_t2, ans_t2);
    if expect_spec {
        assert!(
            drafted_t2 > 0,
            "expected drafting on multi-turn continuation"
        );
    }
    // Truncate without a mark and cancel mid-answer.
    batch.set(id, &B).unwrap();
    near(&chances(batch, id, vocab), &want_b);
    let (request, sink, heard) = answer(6, None);
    batch.live_generate(id, request, sink).unwrap();
    step(batch);
    batch.live_cancel(id).unwrap();
    assert!(stopped(&heard));
    assert!(batch.live_peek(id, &[0]).is_err());
    assert!(batch.tokens(id).unwrap().len() > B.len());
    batch.set(id, &B).unwrap();
    near(&chances(batch, id, vocab), &want_b);
    assert_eq!(generated(batch, &mut step, id, 6, Some(2)).0.len(), 2);
    // A rewind takes over a running answer.
    let (request, sink, heard) = answer(6, None);
    batch.set(id, &C).unwrap();
    batch.live_generate(id, request, sink).unwrap();
    batch.live_rewind(id, mark).unwrap();
    assert!(stopped(&heard));
    batch.set(id, &B).unwrap();
    assert_eq!(generated(batch, &mut step, id, 6, None).0, ans_b);
    batch.live_release(id, mark).unwrap();
    assert!(batch.live_rewind(id, mark).is_err());
    assert_eq!(batch.set(id, &D).unwrap(), 0);
    near(&chances(batch, id, vocab), &want_d);
    assert_eq!(generated(batch, &mut step, id, 6, None).0, ans_d);
    if !single_slot {
        batch.live_open().unwrap();
    }
    assert!(batch.live_open().is_err());
    batch.live_close(id);
    let again = batch.live_open().unwrap();
    assert!(batch.set(id, &A).is_err() && batch.tokens(id).is_none());
    batch.set(again, &A).unwrap();
    near(&chances(batch, again, vocab), &want_a);
}

fn live_layouts() -> [(Recipe, bool); 3] {
    let mut dense = Recipe::default();
    dense.shape.parse("kv:snap_floor_mib=0").unwrap();
    let mut paged = dense.clone();
    paged.share_kept(128);
    [(dense.clone(), false), (dense, true), (paged, true)]
}

fn open_dflash(g: &Graph, w: &[Weight], ctx: usize, block: usize, mask: u32) -> Drafter {
    let mut dr = Drafter::open(
        g.clone(),
        ctx,
        block,
        mask,
        &Recipe::default(),
        &host_settings(),
    )
    .unwrap();
    dr.load(w).unwrap();
    dr
}

fn open_mtp(g: &Graph, w: &[Weight], ctx: usize, r: &Recipe) -> MtpDrafter {
    let mut dr = MtpDrafter::open(g.clone(), ctx, r, &host_settings()).unwrap();
    dr.load(w).unwrap();
    dr
}

fn open_dfly(g: &Graph, w: &[Weight], ctx: usize, mask: u32, r: &Recipe) -> DflyDrafter {
    let mut dr = DflyDrafter::open(g.clone(), ctx, mask, r, &host_settings()).unwrap();
    for (at, wt) in w.iter().enumerate() {
        dr.load_weight(at as u32, wt).unwrap();
    }
    dr
}

/// Checks live answers across dense, reused and paged slots.
pub fn live_sequences(open: Open, vocab: u32) {
    for (recipe, reuse) in live_layouts() {
        let mut engine = open(&recipe);
        let mut batch = Batch::new(&mut engine, Box::new(Fair));
        if reuse {
            batch.reuse();
        }
        check_live_batch(&mut batch, |b| b.step().unwrap(), open, vocab, false, false);
    }
}

fn run_layouts(
    tg: &Graph,
    tw: &[Tensor],
    vocab: u32,
    (single, one): (bool, bool),
    mut run: impl FnMut(&mut Engine, &Recipe, bool, Open, u32, bool),
) {
    let open = |r: &Recipe| open_engine(tg, tw, 48, r, &host_settings());
    for (recipe, reuse) in live_layouts() {
        let mut te = open(&recipe);
        run(&mut te, &recipe, reuse, &open, vocab, single);
        if one {
            break;
        }
    }
}

fn check_spec<B: LiveInspect>(b: &mut B, reuse: bool, open: Open, vocab: u32, single: bool) {
    if reuse {
        b.enable_reuse();
    }
    check_live_batch(b, |b| b.step_one(), open, vocab, true, single);
}

/// Checks `BatchMtp` live operations against fresh target answers.
pub fn check_mtp_live(
    tg: &Graph,
    mg: &Graph,
    tw: &[Tensor],
    mw: &[Weight],
    slots: u64,
    vocab: u32,
) {
    run_layouts(
        tg,
        tw,
        vocab,
        (slots == 1, slots == 1),
        |te, r, reuse, open, v, s| {
            let mut dr = open_mtp(mg, mw, 48, r);
            let mut b = BatchMtp::new(te, &mut dr, 2).unwrap();
            check_spec(&mut b, reuse, open, v, s);
        },
    );
}

/// Checks recurrent Qwen3.5 `BatchMtp` live operations.
pub fn check_mtp_recurrent() {
    for slots in [2u64, 1] {
        let mut c = qwen35::small();
        (c.stack.max_seqs, c.stack.max_context) = (slots, 48);
        c.stack.taps = vec![qwen35::mtp_tap_layer(&c)];
        let (tg, mg) = (
            qwen35::stepper(&c),
            qwen35::mtp_stepper(&qwen35::mtp_config(&c)),
        );
        let (tw, mw) = (weights(&tg, &mut Noise(71)), float_weights(&mg, 73));
        check_mtp_live(&tg, &mg, &tw, &mw, slots, c.stack.vocab as u32);
    }
}

/// Checks multimodal live prefill, generation and rewind on `b`.
pub fn check_visual_live<B: LiveBatch>(
    b: &mut B,
    mut step: impl FnMut(&mut B) -> bool,
    open: &dyn Fn() -> Engine,
    h: usize,
    vocab: u32,
    max_gen: usize,
) {
    let ids: Vec<u32> = (0..vocab).collect();
    let vis1 = Arc::new(image(2, [1, 2], vec![2.5; 2 * h]));
    let vis1_alt = Arc::new(image(2, [1, 2], vec![-2.5; 2 * h]));
    let vis2 = Arc::new(VisualPrompt {
        embeddings: [vec![2.5; 2 * h], vec![-1.5; 2 * h]].concat(),
        hidden: h,
        spans: [2u32, 7]
            .into_iter()
            .enumerate()
            .map(|(i, pos)| VisualSpan {
                pos,
                len: 2,
                embed_off: (i * 2) as u32,
                grid_h: 1,
                grid_w: 2,
                row_stride: 2,
            })
            .collect(),
    });
    let (p_a, p_b, p_c) = (
        [1, 3, 9, 9, 4, 5],
        [1, 3, 9, 9, 4, 5, 6, 7],
        [1, 3, 9, 9, 4, 5, 8, 9, 9, 10],
    );
    let fresh = |toks: &[u32], vis: Option<Arc<VisualPrompt>>| {
        let mut e = open();
        let mut fb = Batch::new(&mut e, Box::new(Fair));
        let fid = fb.live_open().unwrap();
        fb.live_set_visual(fid, toks, vis).unwrap();
        fb.live_peek(fid, &ids).unwrap()
    };
    let (want_a, want_alt, want_b, want_c) = (
        fresh(&p_a, Some(vis1.clone())),
        fresh(&p_a, Some(vis1_alt.clone())),
        fresh(&p_b, Some(vis1.clone())),
        fresh(&p_c, Some(vis2.clone())),
    );
    assert!(tessera_testkit::max_abs_diff(&want_a, &want_alt) > 1e-3);
    let id = b.live_open().unwrap();
    assert_eq!(b.live_set_visual(id, &p_a, Some(vis1.clone())).unwrap(), 0);
    let mark = b.live_mark(id).unwrap();
    assert_eq!(
        b.live_set_visual(id, &p_b, Some(vis1.clone())).unwrap(),
        p_a.len()
    );
    near(&b.live_peek(id, &ids).unwrap(), &want_b);
    let (tx, rx) = std::sync::mpsc::channel();
    b.live_generate(id, req(&[], max_gen), Box::new(move |e| tx.send(e).is_ok()))
        .unwrap();
    while step(b) {}
    let mut ge = open();
    let want_gen = collect_ids(&run_answer(
        &mut Batch::new(&mut ge, Box::new(Fair)),
        Request {
            visual: Some((*vis1).clone()),
            ..req(&p_b, max_gen)
        },
    ));
    assert_eq!(collect_ids(&rx.try_iter().collect::<Vec<_>>()), want_gen);
    b.live_rewind(id, mark).unwrap();
    near(&b.live_peek(id, &ids).unwrap(), &want_a);
    assert_eq!(b.live_set_visual(id, &p_c, Some(vis2)).unwrap(), p_a.len());
    near(&b.live_peek(id, &ids).unwrap(), &want_c);
    assert!(b.live_set_visual(id, &p_a, Some(vis1_alt)).unwrap() < 2);
    near(&b.live_peek(id, &ids).unwrap(), &want_alt);
    b.live_close(id);
}

/// Checks multimodal `BatchMtp` live prefill, generation and rewind.
pub fn check_mtp_visual() {
    let mut c = qwen35::small();
    (c.stack.max_seqs, c.stack.max_context, c.multimodal) = (2, 48, true);
    c.stack.taps = vec![qwen35::mtp_tap_layer(&c)];
    let (h, vocab) = (c.stack.hidden as usize, c.stack.vocab as u32);
    let (tg, mg) = (
        qwen35::stepper(&c),
        qwen35::mtp_stepper(&qwen35::mtp_config(&c)),
    );
    let (tw, mw) = (weights(&tg, &mut Noise(79)), float_weights(&mg, 83));
    let mut recipe = Recipe::default();
    recipe.shape.parse("kv:snap_floor_mib=0").unwrap();
    let open = || open_engine(&tg, &tw, 48, &recipe, &host_settings());
    let (mut te, mut dr) = (open(), open_mtp(&mg, &mw, 48, &recipe));
    let mut b = BatchMtp::new(&mut te, &mut dr, 2).unwrap();
    b.reuse();
    check_visual_live(&mut b, |b| b.step().unwrap(), &open, h, vocab, 4);
}

/// Checks dual DFlash+MTP live operations against fresh target answers.
pub fn check_dual_live(
    graphs: (&Graph, &Graph, &Graph),
    w: (&[Tensor], &[Weight], &[Weight]),
    slots: u64,
    vocab: u32,
) {
    let f = (slots == 1, slots == 1);
    run_layouts(graphs.0, w.0, vocab, f, |te, r, reuse, open, v, s| {
        let (mut ddr, mut mdr) = (
            open_dflash(graphs.1, w.1, 48, 4, 0),
            open_mtp(graphs.2, w.2, 48, r),
        );
        let sel = DualSelector::new(
            SpecLen::fixed(3).with_cost(CostModel::dual_dflash()),
            SpecLen::fixed(2)
                .with_cost(CostModel::dual_mtp())
                .with_mtp_seeds(),
        );
        let mut b = BatchMtp::new_dual(te, &mut ddr, &mut mdr, 2, sel).unwrap();
        check_spec(&mut b, reuse, open, v, s);
    });
}

/// Checks `BatchDFlash` live operations against fresh target answers.
pub fn check_dflash_live(
    tg: &Graph,
    dg: &Graph,
    tw: &[Tensor],
    dw: &[Weight],
    slots: u64,
    vocab: u32,
    one_layout: bool,
) {
    run_layouts(
        tg,
        tw,
        vocab,
        (slots == 1, one_layout),
        |te, _, reuse, open, v, s| {
            let mut dr = open_dflash(dg, dw, 48, 4, 0);
            check_spec(
                &mut BatchDFlash::new(te, &mut dr).unwrap(),
                reuse,
                open,
                v,
                s,
            );
        },
    );
}

/// Checks `BatchDfly` live operations against fresh target answers.
pub fn check_dfly_live(
    tg: &Graph,
    dg: &Graph,
    tw: &[Tensor],
    dw: &[Weight],
    mask: u32,
    slots: u64,
    vocab: u32,
) {
    run_layouts(
        tg,
        tw,
        vocab,
        (slots == 1, slots == 1),
        |te, r, reuse, open, v, s| {
            let mut dr = open_dfly(dg, dw, 48, mask, r);
            check_spec(&mut BatchDfly::new(te, &mut dr).unwrap(), reuse, open, v, s);
        },
    );
}
