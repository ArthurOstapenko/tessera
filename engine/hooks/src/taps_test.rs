use crate::sample::{Sampler, Sampling, Target, accept};
use tessera_run::NO_DRAFT;

/// Device verify answers accept and redraw like the host verify.
#[test]
fn held_matches_drawn() {
    let mut noise = Sampler::new(Sampling {
        seed: Some(3),
        ..Default::default()
    });
    for (temperature, top_p, top_k) in [(0.7, 0.95, 20), (1.0, 1.0, 0), (0.3, 0.5, 3)] {
        let cfg = Sampling {
            temperature,
            top_p,
            top_k,
            ..Default::default()
        };
        for _ in 0..200 {
            let mut row = |_| (0..40).map(|_| 4.0 * noise.unit()).collect::<Vec<f32>>();
            let logits: Vec<Vec<f32>> = (0..3).map(&mut row).collect();
            let weigh = |l: &Vec<f32>| Sampler::new(cfg).weights(&mut l.clone(), None, &[]);
            let rows: Vec<_> = logits.iter().map(weigh).collect();
            let drafts = [rows[0].draw(noise.unit()), (noise.unit() * 40.0) as u32];
            let units: Vec<f32> = (0..3).map(|_| noise.unit()).collect();
            let draft = |r: usize| drafts.get(r).copied().unwrap_or(NO_DRAFT);
            let held: Vec<_> = (0..3).map(|r| rows[r].drawn(draft(r), units[2])).collect();
            let host = accept(&drafts, Target::Drawn(&rows, &units));
            assert_eq!(accept(&drafts, Target::Held(&held, &units)), host);
        }
    }
    // The device reads the last uniform ahead, without drawing.
    let ahead = noise.unit_at(2);
    noise.unit();
    noise.unit();
    assert_eq!(noise.unit(), ahead);
}
