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

fn flatr_multi_graph(k: u64, ns: &[(&str, u64)]) -> Graph {
    use tessera_graph::{Node, NodeId, Numerics, Op, Row, Stage};
    let mut g = multi_graph(k, ns, DType::Bf16, false);
    let x_idx = g
        .nodes
        .iter()
        .position(|n| matches!(n.op, Op::Input { .. }))
        .unwrap();
    let x_ty = g.nodes[x_idx].ty.clone();
    let num = Some(Numerics {
        wire: Some(DType::Bf16),
        ..Numerics::default()
    });
    let mk = |s, a, ty, numerics| Node {
        op: Op::Row(Row(vec![s])),
        args: vec![NodeId(a)],
        ty,
        numerics,
    };
    let (xi, own, all) = (x_idx as u32, (x_idx + 1) as u32, (x_idx + 2) as u32);
    let mut nodes: Vec<Node> = g.nodes[..=x_idx].to_vec();
    nodes.push(mk(Stage::OwnRows, xi, x_ty.clone(), None));
    nodes.push(mk(Stage::GatherRows, own, x_ty, num));
    for mut n in g.nodes.into_iter().skip(x_idx + 1) {
        for a in &mut n.args {
            a.0 = if a.0 == xi {
                all
            } else if a.0 > xi {
                a.0 + 2
            } else {
                a.0
            };
        }
        nodes.push(n);
    }
    for o in &mut g.entries[0].outputs {
        if o.node.0 > xi {
            o.node = NodeId(o.node.0 + 2);
        }
        let ty = nodes[o.node.0 as usize].ty.clone();
        let next = NodeId(nodes.len() as u32);
        nodes.push(mk(Stage::Scale(0.75), o.node.0, ty, None));
        o.node = next;
    }
    g.nodes = nodes;
    g
}

#[test]
fn ws128_flatr_parity() {
    use tessera_lower::{Cluster, ZoneKind};
    let mxp = named("mxfp8p").expect("mxfp8p form");
    let mk_dev = |base: Device, specs: &[(&str, u64)], kvs: &[&str]| {
        let mut c = Cluster::mesh(2, ZoneKind::Gpu);
        c.links
            .iter_mut()
            .for_each(|l| (l.latency, l.rate) = (5e-6, 2.4e10));
        let pins = specs.iter().fold(
            Pins::all(BF16_FORM)
                .activations(BF16_FORM)
                .outputs(BF16_FORM),
            |p, &(nm, _)| p.pin(nm, mxp),
        );
        let mut d = base
            .zoned(c)
            .pinned(pins)
            .with_compute(Compute::Bf16)
            .ranked(vec![0, 1]);
        d = with_knobs(d, "cuda_mm_mxfp8_prefill", kvs);
        d
    };
    let s2 = [("w0", 256u64), ("w1", 144)];
    let s3 = [("w0", 256u64), ("w1", 128), ("w2", 144)];
    let s4 = [("w0", 256u64), ("w1", 128), ("w2", 144), ("w3", 16)];
    for (specs, want) in [
        (&s2[..], "cuda_mxfp8p_ws128_m2_flatr"),
        (&s3[..], "cuda_mxfp8p_ws128_m3_flatr"),
        (&s4[..], "cuda_mxfp8p_ws128_m4_flatr"),
    ] {
        let g = flatr_multi_graph(512, specs);
        let d = mk_dev(
            Device::default().on(cuda_gb10("sm_121")),
            specs,
            &["flat_prep=2", "ws_w_stages=3", "ws_band=2"],
        );
        let p = low(&g, 514, &d.as_rank(0));
        let st = p
            .steps
            .iter()
            .find(|s| s.kernel.source().entry() == want)
            .unwrap_or_else(|| panic!("missing {want}: {:?}", names(&p)));
        let prefix = step_text(st).split_once("using ").unwrap().0;
        assert!(!prefix.contains("WS128_W_STAGES"));
        assert!(prefix.contains("#define WS128_BAND 2"));
        assert_eq!(st.kernel.needs().dynamic_shared, 83_584);
    }
    let Some(s) = cuda_settings().filter(|s| Device::guess(s).platform.mxfp8_tile().is_some())
    else {
        return;
    };
    for (specs, m, k, band, want) in [
        (
            &s2[..],
            514usize,
            512usize,
            2usize,
            "cuda_mxfp8p_ws128_m2_flatr",
        ),
        (&s3[..], 514, 1024, 2, "cuda_mxfp8p_ws128_m3_flatr"),
        (&s4[..], 514, 1024, 2, "cuda_mxfp8p_ws128_m4_flatr"),
    ] {
        let g = flatr_multi_graph(k as u64, specs);
        let bk = format!("ws_band={band}");
        let ws_d = mk_dev(Device::guess(&s), specs, &["flat_prep=2", &bk]);
        let off_d = mk_dev(Device::guess(&s), specs, &["flat_prep=2", "tma_ws=0"]);
        let plans = |d: &Device| -> Vec<Plan> {
            (0..2u32)
                .map(|rk| low(&g, m as u64, &d.clone().as_rank(rk)))
                .collect()
        };
        let (pw, pb) = (plans(&ws_d), plans(&off_d));
        assert!(has_entry(&pw[0], want));
        let mut rng = Noise(0x2CF1_0001 ^ (m as u64) ^ (k as u64 * 17));
        let x_raw: Vec<f32> = (0..m * k).map(|_| rng.draw() * 0.4).collect();
        let x_in = act_in(vec![m, k], &BF16_FORM.roundtrip(&x_raw), true);
        let ws: Vec<_> = specs
            .iter()
            .map(|&(_, n)| rand_tensor(&mut rng, vec![n as usize, k], 0.25, mxp))
            .collect();
        let run_lb = |ps: Vec<Plan>| {
            let mut lb = tessera_run_rank::Loopback::open(&ps, &s).unwrap();
            for (i, w) in ws.iter().enumerate() {
                lb.load(i as u32, w.view()).unwrap();
            }
            lb.run(&[x_in.view()]).unwrap()
        };
        for (i, (a, b)) in run_lb(pw).iter().zip(&run_lb(pb)).enumerate() {
            assert_eq!(a.bytes(), b.bytes(), "{want} out={i}");
        }
    }
}

#[test]
fn mxfp8_multi4_lowering() {
    let w4 = [("w0", 16u64), ("w1", 128), ("w2", 1024), ("w3", 576)];
    let g4 = multi_graph(3072, &w4, DType::Bf16, true);
    let dp = multi_dev(&["w0", "w1", "w2", "w3"], "mxfp8p");
    let dm = multi_dev(&["w0", "w1", "w2", "w3"], "mxfp8");
    let p_ws = low(&g4, 512, &dp);
    assert!(has_entry(&p_ws, "cuda_mxfp8p_ws128_m4"));
    assert_eq!(p_ws.steps[1].launches()[0].args.len(), 15);
    assert_eq!(count(&names(&p_ws), "cuda_mm_mxfp8_128_multi"), 1);
    let p_sk = low(
        &g4,
        256,
        &with_knobs(dp.clone(), "cuda_mm_mxfp8_prefill", &["min_groups_128=64"]),
    );
    assert!(has_entry(&p_sk, "cuda_mxfp8p_ws128_m4_sk"));
    assert!(has_entry(&p_sk, "cuda_mxfp8_multi_reduce_m4"));
    assert_eq!(p_sk.steps[1].launches()[0].args.len(), 13);
    assert!(has_entry(&low(&g4, 128, &dp), "cuda_mxfp8p_128_m4_sk"));
    assert!(has_entry(&low(&g4, 512, &dm), "cuda_mxfp8_128_m4"));
    let w5 = [
        ("w0", 512u64),
        ("w1", 512),
        ("w2", 512),
        ("w3", 512),
        ("w4", 512),
    ];
    let g5 = multi_graph(1024, &w5, DType::Bf16, true);
    let d5 = multi_dev(&["w0", "w1", "w2", "w3", "w4"], "mxfp8p");
    let p5 = low(&g5, 1024, &d5);
    assert!(has_entry(&p5, "cuda_mxfp8p_ws128_m3") && has_entry(&p5, "cuda_mxfp8p_ws128_m2"));
}
