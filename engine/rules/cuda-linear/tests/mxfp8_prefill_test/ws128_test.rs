//! WS128 lowering and persistent ring checks.

use super::super::*;
use tessera_cuda_linear as _;

pub(crate) fn ws128_epi_graph(epi_k: usize, n: u64, k: u64, dt: DType) -> Graph {
    match epi_k {
        2 => lin_graph(8192, n, k, dt, Epi::Sigmoid),
        3 => {
            let md = Model::new(vec![Dim::bounded(Rows, 8192)]);
            let wt = |sh| TensorType::new(sh, dt);
            let w =
                Linear::of(md.weight(&[PathSeg::Field("w".into())], wt(vec![n.into(), k.into()])));
            let b = Vector::of(md.weight(&[PathSeg::Field("b".into())], wt(vec![n.into()])));
            let [x] = md.entry(
                EntryKind::Forward,
                [logits(wt(vec![Rows.into(), k.into()]))],
            );
            md.finish([(Role::Logits, &x.matmul(&w).add_vector(&b))])
        }
        _ => lin_graph(
            32_768,
            n,
            k,
            dt,
            if epi_k == 1 { Epi::Add } else { Epi::Plain },
        ),
    }
}

#[test]
fn ws128_knobs() {
    let single = mm_graph(5120, 5120, false, DType::Bf16);
    let multi = multi_graph(1536, &[("w0", 1024), ("w1", 656)], DType::Bf16, true);
    let epi = ws128_epi_graph(1, 1536, 1536, DType::F32);
    let pins = Pins::all(F32_FORM).pin("w", named("mxfp8p").unwrap());
    let split = mm_graph(1536, 2048, false, DType::Bf16);
    for (g, dev, rows) in [
        (&epi, dev_on(cuda_gb10("sm_121"), pins, Compute::Bf16), 512),
        (&split, multi_dev(&["w"], "mxfp8p").favoring(K128), 256),
        (&single, multi_dev(&["w"], "mxfp8p"), 512),
        (&multi, multi_dev(&["w0", "w1"], "mxfp8p"), 512),
    ] {
        let mut keys = std::collections::HashSet::new();
        for (depth, rings) in [(0, 0), (1, 0), (2, 0), (3, 89_216), (4, 90_240)] {
            for (sw, band) in [(0, 0), (4, 0), (0, 128), (4, 128)] {
                let d = with_knobs(
                    dev.clone(),
                    "cuda_mm_mxfp8_prefill",
                    &[
                        &format!("ws_w_stages={depth}"),
                        &format!("ws_swiz={sw}"),
                        &format!("ws_band={band}"),
                    ],
                );
                let plan = low(g, rows, &d);
                let step = plan
                    .steps
                    .iter()
                    .find(|s| s.kernel.source().entry().contains("_ws128_"))
                    .unwrap();
                let prefix = step_text(step).split_once("using ").unwrap().0;
                if depth > 2 {
                    assert!(prefix.contains(&format!("#define WS128_W_STAGES {depth}")));
                } else {
                    assert!(!prefix.contains("WS128_W_STAGES"));
                }
                assert_eq!(prefix.contains("WS128_SWIZ"), sw == 4);
                if sw == 4 {
                    assert!(prefix.contains("#define WS128_SWIZ 4"));
                }
                assert_eq!(prefix.contains("WS128_BAND"), band == 128);
                if band == 128 {
                    assert!(prefix.contains("#define WS128_BAND 128"));
                }
                let epi = if prefix.contains("#define Y_BF16")
                    && !step.kernel.source().entry().ends_with("_epi")
                    && !step.kernel.source().entry().ends_with("_sk")
                {
                    4096
                } else {
                    9216
                };
                assert_eq!(
                    step.kernel.needs().dynamic_shared,
                    if rings == 0 { 80_000 } else { rings + epi }
                );
                if depth == 0 || depth > 2 {
                    assert!(keys.insert(step.kernel.load_key().unwrap()));
                }
            }
        }
    }
    let sm120 = dev_on(
        cuda_gb10("sm_120"),
        Pins::all(BF16_FORM).pin("w", named("mxfp8p").unwrap()),
        Compute::Bf16,
    );
    let sm121 = multi_dev(&["w"], "mxfp8p");
    for (dev, want_band) in [(&sm120, true), (&sm121, false)] {
        let p = low(&single, 512, dev);
        let st = p
            .steps
            .iter()
            .find(|s| s.kernel.source().entry().contains("_ws128_"))
            .unwrap();
        let prefix = step_text(st).split_once("using ").unwrap().0;
        assert_eq!(prefix.contains("#define WS128_BAND 128"), want_band);
    }
}

#[test]
fn ws128_swizzle() {
    for band in [0usize, 128] {
        for sw in [1, 2, 4, 6, 8, 16] {
            for (mb, nb) in [
                (1, 17),
                (4, 48),
                (3, 19),
                (7, 5),
                (128, 17),
                (129, 10),
                (130, 19),
                (257, 17),
            ] {
                let mut seen = vec![false; mb * nb];
                for mut lin in 0..mb * nb {
                    let do_swiz = mb > 1 && nb > sw;
                    let (x, y) = if !do_swiz {
                        (lin % nb, lin / nb)
                    } else {
                        let (by0, bmb) = if band > 0 && mb > band {
                            let bt = band * nb;
                            let bid = lin / bt;
                            lin -= bid * bt;
                            (bid * band, band.min(mb - bid * band))
                        } else {
                            (0, mb)
                        };
                        let grp = bmb * sw;
                        let (gid, rem) = (lin / grp, lin % grp);
                        let first = gid * sw;
                        let width = sw.min(nb - first);
                        (first + rem % width, by0 + rem / width)
                    };
                    assert!(x < nb && y < mb && !seen[y * nb + x]);
                    seen[y * nb + x] = true;
                }
            }
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Slot {
    phase: usize,
    readers: u8,
    tag: usize,
}

impl Slot {
    fn fill(&mut self, cycle: usize, tag: usize) {
        assert_eq!((self.phase, self.readers), (cycle & 1, 0));
        self.tag = tag;
        self.readers = u8::MAX;
    }
    fn release(&mut self, warp: u8, cycle: usize, tag: usize) {
        assert_eq!((self.phase, self.tag), (cycle & 1, tag));
        assert_ne!(self.readers & (1 << warp), 0);
        self.readers &= !(1 << warp);
        if self.readers == 0 {
            self.phase ^= 1;
        }
    }
}

#[test]
fn ws128_rings() {
    for depth in [3, 4] {
        for ks in [1, 3, 5, 7, 12, 16] {
            let mut work = Vec::new();
            for sp in 0..ks {
                let (start, end) = (sp * 16 / ks, (sp + 1) * 16 / ks);
                for _ in 0..7 {
                    for p in start..end {
                        work.push((p == start || p % 4 == 0, p + 1 == end || p % 4 == 3));
                    }
                }
            }
            simulate(depth, &work);
        }
    }
}

fn simulate(depth: usize, work: &[(bool, bool)]) {
    let halves = if depth == 4 { 2 } else { 1 };
    let mut w = [Slot::default(); 4];
    let mut x = [Slot::default(); 2];
    let mut s = [Slot::default(); 3];
    let (mut wp, mut xp, mut sp) = (0, 0, 0);
    let mut warps = [(0, 0); 8];
    let total = work.len() * halves;
    while warps.iter().any(|&(i, _)| i < total) {
        let before = (wp, xp, warps);
        if wp < work.len() && w[wp % depth].readers == 0 && (!work[wp].0 || s[sp % 3].readers == 0)
        {
            if work[wp].0 {
                s[sp % 3].fill(sp / 3, sp);
                sp += 1;
            }
            w[wp % depth].fill(wp / depth, wp);
            wp += 1;
        }
        if xp < total && x[xp % 2].readers == 0 {
            x[xp % 2].fill(xp / 2, xp);
            xp += 1;
        }
        // Advance the first ready warp to skew arrivals.
        for (warp, (i, g)) in warps.iter_mut().enumerate() {
            let p = *i / halves;
            if p >= wp || *i >= xp {
                continue;
            }
            assert_eq!(s[*g % 3].tag, *g);
            x[*i % 2].release(warp as u8, *i / 2, *i);
            *i += 1;
            if (*i).is_multiple_of(halves) {
                w[p % depth].release(warp as u8, p / depth, p);
                if work[p].1 {
                    s[*g % 3].release(warp as u8, *g / 3, *g);
                    *g += 1;
                }
            }
            break;
        }
        assert_ne!(before, (wp, xp, warps), "deadlock");
    }
    assert!(w.iter().chain(&x).chain(&s).all(|slot| slot.readers == 0));
}
