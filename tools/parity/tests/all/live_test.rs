use std::sync::Arc;
use tessera_engine::testing::{
    answer, collect_ids, host_settings, image, open_engine, req, toy_decoder,
};
use tessera_engine::{Batch, Fair, Recipe, Request, VisualPrompt, VisualSpan, qwen35};
use tessera_parity::live_sequences;
use tessera_testkit::{Noise, max_abs_diff, weights};

#[test]
fn dense_matches_fresh() {
    let (g, w) = toy_decoder(2, 48, 31);
    live_sequences(&|r| open_engine(&g, &w, 48, r, &host_settings()), 32);
}

#[test]
fn recurrent_matches_fresh() {
    let mut c = qwen35::small();
    (c.stack.max_seqs, c.stack.max_context) = (2, 48);
    let g = qwen35::stepper(&c);
    let w = weights(&g, &mut Noise(43));
    live_sequences(&|r| open_engine(&g, &w, 48, r, &host_settings()), 64);
}

#[test]
fn sliding_window_resets() {
    let mut c = tessera_models::gemma4::small();
    (c.stack.max_seqs, c.stack.max_context, c.window) = (2, 32, 4);
    let mut g = tessera_models::gemma4::stepper::<tessera_trace::Linear>(&c);
    for d in &mut g.dims {
        if d.name == tessera_graph::DimName::Rows {
            d.size = tessera_graph::Size::Bounded(4);
        }
    }
    assert_eq!(tessera_lower::sliding_ring_slack(&g), 4);
    let w = weights(&g, &mut Noise(47));
    let open = || open_engine(&g, &w, 32, &Recipe::default(), &host_settings());
    let (mut e, mut f) = (open(), open());
    let (mut b, mut bf) = (
        Batch::new(&mut e, Box::new(Fair)),
        Batch::new(&mut f, Box::new(Fair)),
    );
    let (id, fid) = (b.live_open().unwrap(), bf.live_open().unwrap());
    let first: [u32; 8] = [1, 3, 5, 2, 7, 4, 9, 6];
    let next: [u32; 5] = [11, 8, 4, 2, 1];
    b.live_set(id, &first[..2]).unwrap();
    let mark = b.live_mark(id).unwrap();
    b.live_set(id, &first).unwrap();
    // Non-zero rewind past the sliding window still fails.
    let err = b.live_rewind(id, mark).unwrap_err().to_string();
    assert!(err.contains("sliding window"), "{err}");
    // Disjoint prefix forces full reset and matches fresh engine.
    assert_eq!(b.live_set(id, &next).unwrap(), 0);
    bf.live_set(fid, &next).unwrap();
    let ids: Vec<u32> = (0..c.stack.vocab as u32).collect();
    let (got, want) = (
        b.live_peek(id, &ids).unwrap(),
        bf.live_peek(fid, &ids).unwrap(),
    );
    assert!(max_abs_diff(&got, &want) < 1e-5);
    // Resetting peak lets a subsequent small rewind succeed.
    b.live_set(id, &next[..3]).unwrap();
    let m2 = b.live_mark(id).unwrap();
    b.live_set(id, &next).unwrap();
    b.live_rewind(id, m2).unwrap();
    assert_eq!(b.live_tokens(id).unwrap(), &next[..3]);
}

#[test]
fn visual_live_matches_fresh() {
    let mut c = qwen35::small();
    (c.stack.max_seqs, c.stack.max_context, c.multimodal) = (2, 48, true);
    let (h, vocab) = (c.stack.hidden as usize, c.stack.vocab as u32);
    let g = qwen35::stepper(&c);
    let w = weights(&g, &mut Noise(53));
    let mut recipe = Recipe::default();
    recipe.shape.parse("kv:snap_floor_mib=0").unwrap();
    let open = || open_engine(&g, &w, 48, &recipe, &host_settings());
    let ids: Vec<u32> = (0..vocab).collect();
    let vis1 = Arc::new(image(2, [1, 2], vec![2.5; 2 * h]));
    let vis1_alt = Arc::new(image(2, [1, 2], vec![-2.5; 2 * h]));
    let vis2 = Arc::new(VisualPrompt {
        embeddings: [vec![2.5; 2 * h], vec![-1.5; 2 * h]].concat(),
        hidden: h,
        spans: vec![
            VisualSpan {
                pos: 2,
                len: 2,
                embed_off: 0,
                grid_h: 1,
                grid_w: 2,
                row_stride: 2,
            },
            VisualSpan {
                pos: 7,
                len: 2,
                embed_off: 2,
                grid_h: 1,
                grid_w: 2,
                row_stride: 2,
            },
        ],
    });
    let p_a = [1, 3, 9, 9, 4, 5];
    let p_b = [1, 3, 9, 9, 4, 5, 6, 7];
    let p_c = [1, 3, 9, 9, 4, 5, 8, 9, 9, 10];
    let fresh = |toks: &[u32], vis: Option<Arc<VisualPrompt>>| {
        let mut e = open();
        let mut b = Batch::new(&mut e, Box::new(Fair));
        let id = b.live_open().unwrap();
        b.live_set_visual(id, toks, vis).unwrap();
        b.live_peek(id, &ids).unwrap()
    };
    let (want_a, want_alt, want_b, want_c) = (
        fresh(&p_a, Some(vis1.clone())),
        fresh(&p_a, Some(vis1_alt.clone())),
        fresh(&p_b, Some(vis1.clone())),
        fresh(&p_c, Some(vis2.clone())),
    );
    assert!(max_abs_diff(&want_a, &want_alt) > 1e-3);
    let mut e = open();
    let mut b = Batch::new(&mut e, Box::new(Fair));
    b.reuse();
    let id = b.live_open().unwrap();
    assert_eq!(b.live_set_visual(id, &p_a, Some(vis1.clone())).unwrap(), 0);
    let mark = b.live_mark(id).unwrap();
    assert_eq!(
        b.live_set_visual(id, &p_b, Some(vis1.clone())).unwrap(),
        p_a.len()
    );
    assert!(max_abs_diff(&b.live_peek(id, &ids).unwrap(), &want_b) < 1e-5);
    let (tx, rx) = std::sync::mpsc::channel();
    b.live_generate(id, req(&[], 2), Box::new(move |e| tx.send(e).is_ok()))
        .unwrap();
    while b.step().unwrap() {}
    let mut ge = open();
    let want_gen = collect_ids(&answer(
        &mut Batch::new(&mut ge, Box::new(Fair)),
        Request {
            visual: Some((*vis1).clone()),
            ..req(&p_b, 2)
        },
    ));
    assert_eq!(collect_ids(&rx.try_iter().collect::<Vec<_>>()), want_gen);
    b.live_rewind(id, mark).unwrap();
    assert!(max_abs_diff(&b.live_peek(id, &ids).unwrap(), &want_a) < 1e-5);
    assert_eq!(b.live_set_visual(id, &p_c, Some(vis2)).unwrap(), p_a.len());
    assert!(max_abs_diff(&b.live_peek(id, &ids).unwrap(), &want_c) < 1e-5);
    assert!(b.live_set_visual(id, &p_a, Some(vis1_alt)).unwrap() < 2);
    assert!(max_abs_diff(&b.live_peek(id, &ids).unwrap(), &want_alt) < 1e-5);
    b.live_close(id);
    let mut plain_e = open();
    let plain_want = collect_ids(&answer(
        &mut Batch::new(&mut plain_e, Box::new(Fair)),
        req(&p_a, 2),
    ));
    assert_eq!(
        collect_ids(&answer(
            &mut b,
            Request {
                visual: None,
                ..req(&p_a, 2)
            }
        )),
        plain_want
    );
}
