use crate::kimi_k31::{Config, Moe as M, RotatedMoe as R, stepper as st, stepper_host_embed as ho};
use tessera_interp::{Store, Tensor as T, run_kept as run};
#[test]
fn host_embed_parity() {
    let mut c = Config::kimi_k31_small();
    c.stack.taps = vec![1, 4, 5];
    let u = |v: &[u32]| T::u32(vec![v.len()], v.to_vec());
    for [d, g] in [[st::<M>(&c), ho::<M>(&c)], [st::<R>(&c), ho::<R>(&c)]] {
        assert!(tessera_graph::verify(&g).is_ok() && g.weights.len() + 1 == d.weights.len());
        let ws = tessera_testkit::weights(&d, &mut tessera_testkit::Noise(1));
        let (mut st, e): ([Store; 2], _) = (Default::default(), ws[0].floats().unwrap());
        for (tok, pos) in [(&[3u32, 17, 5][..], &[0u32, 1, 2][..]), (&[42], &[3])] {
            let (t, p, s) = (u(tok), u(pos), u(&vec![0; tok.len()]));
            let r = tok.iter().flat_map(|&i| &e[i as usize * 128..][..128]);
            let ple = T::f32(vec![tok.len(), 128], r.copied().collect());
            let od = run(&d, &ws, &mut st[0], 0, &[t.clone(), p.clone(), s.clone()]).unwrap();
            let oh = run(&g, &ws[1..], &mut st[1], 0, &[t, p, s, ple]).unwrap();
            assert!(oh.len() == 3 && oh.iter().zip(&od).all(|(a, b)| a.bytes() == b.bytes()));
        }
    }
}
