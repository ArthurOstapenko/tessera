use crate::Request;
use crate::sample::{Sampler, Sampling};
use tessera_engine_comm::{Reader, Writer};

#[test]
fn top_k_saturates() {
    // Past u32, top_k still keeps every id.
    let sampling = Sampling {
        temperature: 1.0,
        top_k: u32::MAX as usize + 2,
        seed: Some(7),
        ..Sampling::default()
    };
    let request = Request {
        sampling,
        ..Request::default()
    };
    let mut w = Writer(Vec::new());
    request.encode(&mut w);
    let got = Request::decode(&mut Reader(&w.0)).unwrap().sampling;
    assert_eq!(got.top_k, u32::MAX as usize);
    // Rank 0 and a follower draw the same ids.
    let draw = |s: Sampling| {
        let mut sampler = Sampler::new(s);
        (0..64)
            .map(|_| {
                sampler
                    .draw_lp(&mut [0.0, 1.0, 2.0, 3.0], None, &[], None)
                    .0
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(draw(sampling), draw(got));
}
