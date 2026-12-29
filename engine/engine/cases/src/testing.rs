//! Engine, hooks and core check bodies and their helpers.

pub mod decouple;
pub mod drift;
pub mod guided_head;
pub mod ranks_state;
pub mod sampling;
pub mod tp_host_kv;

use tessera_engine::comm::Sockets;
use tessera_engine::testing::loopback_links;
use tessera_engine_hooks::sample::Weights;

/// Exact probability mass assigned to `id` under `p`.
pub fn prob(p: &Weights, id: u32) -> f64 {
    let d = p.drawn(id, 0.0);
    d.held as f64 / d.total as f64
}

/// Checks sample counts match `p` under chi-squared.
pub fn assert_chi2(label: &str, counts: &[usize], n: usize, p: &Weights) {
    let mut chi2 = 0.0f64;
    for (id, &c) in counts.iter().enumerate() {
        let pr = prob(p, id as u32);
        if pr == 0.0 {
            assert_eq!(c, 0, "{label}: nonzero count on zero-prob token {id}");
        } else {
            let exp = pr * n as f64;
            chi2 += (c as f64 - exp).powi(2) / exp;
        }
    }
    assert!(chi2 < 24.32, "{label}: chi2={chi2:.2}");
}

/// Runs rank 1 on a thread while rank 0 leads.
pub fn ranks<R, A, B: Send>(
    open: impl Fn(u32, Sockets, Sockets) -> R + Sync,
    lead: impl FnOnce(&mut R) -> A,
    follow: impl FnOnce(&mut R) -> B + Send,
) -> (A, B) {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let open = &open;
    std::thread::scope(|sc| {
        let f = sc.spawn(move || follow(&mut open(1, s1, c1)));
        let mut r = open(0, s0, c0);
        let a = lead(&mut r);
        (a, f.join().unwrap())
    })
}
