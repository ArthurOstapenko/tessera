//! Prefix reuse after tree-verify rounds on a stateful target.

use super::tree::{bailing_parts, knob};
use crate::testing::{kept_count, open_drafter, spec_events};
use std::iter::zip;
use tessera_engine::testing::{collect_ids, gen_events, host_settings, open_engine, req};
use tessera_engine::{Event, Recipe, Request, SpecStats};
use tessera_lower::{Pins, form::F32_FORM};
use tessera_speculate::Speculate;

type Answer = (Vec<u32>, Vec<f32>);

/// Ids and logprobs of one answer.
fn answer(evs: &[Event]) -> Answer {
    let lps = evs.iter().filter_map(|e| match e {
        Event::Logprob(l) => Some(l.logprob),
        _ => None,
    });
    (collect_ids(evs), lps.collect())
}

/// Same ids, and logprobs within `1e-3`.
fn same(a: &Answer, b: &Answer) -> bool {
    let near = zip(&a.1, &b.1).all(|(x, y)| (x - y).abs() <= 1e-3);
    a.0 == b.0 && a.1.len() == b.1.len() && near
}

/// Reuse after a turn that ends in tree rounds.
pub fn bailing_tree_reuse() {
    let ctx = 48;
    let ((tg, tw), _, mk_d) = bailing_parts(ctx);
    let (dg, dw) = mk_d(4, true);
    let (s, pins) = (host_settings(), Pins::all(F32_FORM));
    let rec = Recipe {
        pins,
        ..Recipe::default()
    };
    let open = || open_engine(&tg, &tw, ctx, &rec, &s);
    let ask = |q: &[u32]| Request {
        logprobs: Some(1),
        ..req(q, 10)
    };
    let fresh = |q: &[u32]| answer(&gen_events(&mut open(), ask(q)));
    let p1 = [3u32, 9, 4, 11, 2, 7];
    let stop = fresh(&p1).0[4];
    // Turn one stops on a token, or the client leaves.
    for leave in [false, true] {
        let (mut t, mut d) = (open(), open_drafter(&dg, &dw, ctx, 4, 0, &s));
        d.set_causal(true);
        let sp = Speculate::new(&mut t, &mut d).unwrap();
        let mut sp = sp.with_knobs(knob(16, false, 0));
        assert!(sp.reuse());
        let mut r1 = ask(&p1);
        if !leave {
            r1.stop = vec![stop];
        }
        let (win, mut p2) = (SpecStats::metrics_window(), p1.to_vec());
        let mut emit = |e: Event| {
            if let Event::Token(id) = e {
                p2.push(id);
            }
            !leave || p2.len() < p1.len() + 4
        };
        sp.generate(r1, &mut emit).unwrap();
        assert!(win.finish()["tessera:spec_tree_nodes_total"] > 0);
        p2.extend([5, 12]);
        let (e2, _) = spec_events(|e| sp.generate(ask(&p2), e));
        let (got, want, kept) = (answer(&e2), fresh(&p2), kept_count(&e2));
        assert!(
            kept > 0 && same(&got, &want),
            "leave {leave}, kept {kept}: {got:?} vs {want:?}"
        );
    }
}
