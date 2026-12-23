//! Plans for recipes whose step runs as one resident grid.

use tessera_engine::Row;
use tessera_graph::DimName::{Context, EditWords, Picks, Rows, Segments, Seqs};
use tessera_graph::{Graph, Parts, trim};
use tessera_graph_passes::shard_aligned;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Cluster, Compute, Device, Limits, Pins, Plan, Platform, Recipe, lower};

/// Rank `rank` of `ranks`' plan of `g` for two rows.
pub fn rank_plan(g: &Graph, recipe: &Recipe, ranks: u32, rank: u32) -> Plan {
    let mut g = trim(g, 0).unwrap();
    // A device with a compiler, so the kernel text fits.
    let mut device = Device::default().with(recipe);
    device.platform = Platform::assumed(Limits::assumed()).into();
    if ranks > 1 {
        let parts = Parts::even(ranks as usize);
        let sharded = shard_aligned(&g, &parts, &recipe.pins.shares(&g));
        g = sharded.unwrap().graph.wired(tessera_graph::DType::F32);
        device = device.zoned(Cluster::two("a", "b"));
        device = device.ranked((0..ranks).collect()).as_rank(rank);
    }
    let sizes = [
        (Seqs, 4),
        (Rows, 2),
        (Context, 16),
        (Segments, 1),
        (Picks, 2),
        (EditWords, 0),
    ];
    lower(&g, 0, &sizes, &device).unwrap()
}

/// The plan's resident rules, its sums outside them, and zoning.
pub fn taken(plan: &Plan) -> (Vec<&'static str>, usize, bool) {
    let sums = plan
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "all_reduce");
    let resident = plan.steps.iter().filter(|s| s.kernel.resident().is_some());
    let rules = resident.map(|s| s.rule).collect();
    (rules, sums.count(), plan.zoned())
}

/// A `prompt` of rows, then `steps` launches over two slots.
pub fn launches(prompt: u32, steps: u32) -> Vec<Vec<Row>> {
    let row = |slot, token, position| Row {
        slot,
        token,
        position,
    };
    let mut all = vec![(0..prompt).map(|p| row(0, (p * 7 + 3) % 64, p)).collect()];
    all.push(vec![row(1, 5, 0), row(1, 9, 1)]);
    for p in 0..steps {
        all.push(vec![row(0, p + 11, prompt + p), row(1, p + 2, 2 + p)]);
    }
    all
}

/// MXFP8 hyper-connection and output projections, else BF16.
fn l2_pins() -> Pins {
    let m = named("mxfp8").unwrap();
    Pins::all(BF16_FORM)
        .activations(F32_FORM)
        .pin("*a_log*", F32_FORM)
        .pin("*hc.down", m)
        .pin("*hc.up", m)
        .pin("*.out", m)
}

/// A GB10 preset computing in BF16.
fn gb10(pins: Pins) -> Device {
    let mut p0 = Platform::preset("cuda", "sm_121").unwrap();
    p0.name = "NVIDIA GB10".into();
    Device::guess(&Default::default())
        .on(p0)
        .pinned(pins)
        .with_compute(Compute::Bf16)
}

/// Checks CUDA L2 row-strip lowering and sm_12x parity.
pub fn check_l2_strip(g: &Graph) {
    use tessera_lower::Step;
    use tessera_testkit::{Noise, cosine_f32, max_abs_diff, weights};
    let cnt = |p: &Plan, k: &str| p.steps.iter().filter(|s| s.kernel.name() == k).count();
    let k = |s: &Step| (s.kernel.name() == "cuda_mm_mxfp8_reduce").then(|| s.kernel.sizes()[2]);
    let ks = |p: &Plan| p.steps.iter().filter_map(k).max();
    let pins = l2_pins();
    let mut dev = gb10(pins.clone());
    let s2 = [(Seqs, 1), (Rows, 2048), (Context, 2048)];
    let p2 = lower(g, 0, &s2, &dev).unwrap();
    let p1 = lower(g, 0, &[(Seqs, 1), (Rows, 1024), (Context, 1024)], &dev).unwrap();
    dev.knobs.parse("l2_strip:budget_mib=0").unwrap();
    let pb = lower(g, 0, &s2, &dev).unwrap();
    let (hc, ng) = ("cuda_hc_post_norm_inject", "norm_gate_cuda_wbf16");
    assert_eq!([cnt(&pb, hc), cnt(&p2, hc), cnt(&p1, hc)], [1, 8, 4]);
    assert!(ks(&p2) > ks(&pb) && [cnt(&pb, ng), cnt(&p2, ng), cnt(&p1, ng)] == [1, 2, 1]);
    for set in tessera_run_device::testing::runs() {
        let mut d = Device::guess(&set).pinned(pins.clone());
        if d.platform.backend == "cuda" && d.platform.arch.starts_with("sm_12") {
            let (ws, t) = (weights(g, &mut Noise(2048)), tessera_interp::Tensor::u32);
            let u = |f: fn(u32) -> u32| t(vec![2048], (0..2048).map(f).collect());
            let ins = [u(|i| i % 16), u(|i| i), u(|_| 0)];
            let vs: Vec<_> = ins.iter().map(tessera_interp::Tensor::view).collect();
            d = d.with_compute(Compute::Bf16);
            d.knobs.parse("l2_strip:budget_mib=22").unwrap();
            let ps = lower(g, 0, &s2, &d).unwrap();
            d.knobs.parse("l2_strip:budget_mib=0").unwrap();
            let pb = lower(g, 0, &s2, &d).unwrap();
            assert!(cnt(&ps, hc) > 1 && ks(&ps) > ks(&pb));
            let run = |p: Plan| {
                let mut rt = tessera_run::open(p, &set).unwrap();
                for (i, w) in ws.iter().enumerate() {
                    rt.load(i as u32, w.view()).unwrap();
                }
                rt.run(&vs).unwrap()[1].view().to_f32().unwrap()
            };
            let (os, ob) = (run(ps), run(pb));
            assert!(cosine_f32(&os, &ob) > 0.999999 && max_abs_diff(&os, &ob) < 1e-4);
        }
    }
}

/// Checks Q8_0 CUDA L2 row-strip lowering and sm_12x parity.
pub fn check_l2_strip_q8(g: &Graph) {
    use tessera_testkit::{Noise, max_abs_diff, weights};
    let cnt = |p: &Plan, k: &str| p.steps.iter().filter(|s| s.kernel.name() == k).count();
    let sum_rows_n = |p: &Plan, k: &str, n: usize| -> usize {
        p.steps
            .iter()
            .filter(|s| s.kernel.name() == k && s.kernel.sizes().get(1) == Some(&n))
            .map(|s| s.kernel.sizes()[0])
            .sum()
    };
    let (hc, ng, i8, prep) = (
        "cuda_hc_post_norm_inject",
        "norm_gate_cuda_bf16",
        "cuda_int8_g",
        "cuda_int8_g_prep_a8",
    );
    let q8 = named("q8_0").unwrap();
    let pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .pin("*a_log*", F32_FORM)
        .pin("*hc.down", q8)
        .pin("*hc.up", q8)
        .pin("*.out", q8);
    let dev = gb10(pins.clone());
    let s2 = [(Seqs, 1), (Rows, 2048), (Context, 2048)];
    let s1 = [(Seqs, 1), (Rows, 1024), (Context, 1024)];
    let st = [(Seqs, 1), (Rows, 1500), (Context, 1500)];
    let p2 = lower(g, 0, &s2, &dev).unwrap();
    let p1 = lower(g, 0, &s1, &dev).unwrap();
    let pt = lower(g, 0, &st, &dev).unwrap();
    let mut dev_off = dev.clone();
    dev_off.knobs.parse("l2_strip:budget_mib=0").unwrap();
    let pb = lower(g, 0, &s2, &dev_off).unwrap();
    let cnt_n = |p: &Plan, k: &str, n: usize| {
        p.steps
            .iter()
            .filter(|s| s.kernel.name() == k && s.kernel.sizes().get(1) == Some(&n))
            .count()
    };
    // Skinny-N stays unsliced while wide-N output and norm_gate strip cleanly.
    assert_eq!([cnt(&pb, hc), cnt(&p2, hc), cnt(&p1, hc)], [1, 1, 1]);
    let n256 = cnt_n(&pb, i8, 256);
    assert!(n256 > 0 && [cnt_n(&p2, i8, 256), cnt_n(&p1, i8, 256)] == [n256, n256]);
    assert!(cnt(&p2, ng) > cnt(&pb, ng) && cnt(&p2, i8) > cnt(&pb, i8));
    assert!(cnt(&pt, ng) > 1 && sum_rows_n(&pt, i8, 2048) == 1500);
    // W8A8 strips packed prep for aligned and unaligned rows.
    let mut dev_a8 = dev.clone();
    dev_a8.knobs.parse("cuda_int8_g:a8=1").unwrap();
    let pa8 = lower(g, 0, &s2, &dev_a8).unwrap();
    let mut dev_a8_t = dev_a8.clone();
    dev_a8_t.knobs.parse("l2_strip:budget_mib=16").unwrap();
    let pa8_t = lower(g, 0, &st, &dev_a8_t).unwrap();
    dev_a8.knobs.parse("l2_strip:budget_mib=0").unwrap();
    let pa8_off = lower(g, 0, &s2, &dev_a8).unwrap();
    assert!(
        cnt(&pa8, prep) > cnt(&pa8_off, prep)
            && cnt(&pa8, i8) > cnt(&pa8_off, i8)
            && cnt(&pa8_t, prep) > 1
            && sum_rows_n(&pa8_t, i8, 2048) == 1500,
        "a8 strip failed: prep={}->{} i8={}->{} tail_prep={}",
        cnt(&pa8_off, prep),
        cnt(&pa8, prep),
        cnt(&pa8_off, i8),
        cnt(&pa8, i8),
        cnt(&pa8_t, prep),
    );
    for set in tessera_run_device::testing::runs() {
        let mut d = Device::guess(&set).pinned(pins.clone());
        if d.platform.backend == "cuda" && d.platform.arch.starts_with("sm_12") {
            let (ws, t) = (weights(g, &mut Noise(2048)), tessera_interp::Tensor::u32);
            d = d.with_compute(Compute::Bf16);
            // Cover both a8=0/a8=1 and aligned/unaligned rows on GB10 SMs.
            let cases: [(u64, usize, usize, Option<&str>); 2] = [
                (2048, 48, 22, None),
                (1500, 48, 16, Some("cuda_int8_g:a8=1")),
            ];
            for (rows, units, budget, extra) in cases {
                let sz = [(Seqs, 1), (Rows, rows), (Context, rows)];
                let mut dl = d.clone();
                dl.platform.units = units;
                if let Some(k) = extra {
                    dl.knobs.parse(k).unwrap();
                }
                dl.knobs
                    .parse(&format!("l2_strip:budget_mib={budget}"))
                    .unwrap();
                let ps = lower(g, 0, &sz, &dl).unwrap();
                dl.knobs.parse("l2_strip:budget_mib=0").unwrap();
                let pb = lower(g, 0, &sz, &dl).unwrap();
                let (i8_b, i8_s) = (cnt(&pb, i8), cnt(&ps, i8));
                let (prep_b, prep_s) = (cnt(&pb, prep), cnt(&ps, prep));
                assert!(
                    i8_s > i8_b,
                    "q8_0 rows={rows} extra={extra:?} did not strip i8: {i8_b} -> {i8_s}",
                );
                if extra.is_some() {
                    assert!(
                        prep_s > prep_b,
                        "q8_0 rows={rows} extra={extra:?} did not strip prep: {prep_b} -> {prep_s}",
                    );
                } else {
                    assert!(cnt(&ps, ng) > 1);
                }
                let n = rows as usize;
                let u = |f: fn(u32) -> u32| t(vec![n], (0..rows as u32).map(f).collect());
                let ins = [u(|i| i % 16), u(|i| i), u(|_| 0)];
                let vs: Vec<_> = ins.iter().map(tessera_interp::Tensor::view).collect();
                let run = |p: Plan| {
                    let mut rt = tessera_run::open(p, &set).unwrap();
                    for (i, w) in ws.iter().enumerate() {
                        rt.load(i as u32, w.view()).unwrap();
                    }
                    rt.run(&vs).unwrap()[1].view().to_f32().unwrap()
                };
                let (os, ob) = (run(ps), run(pb));
                let diff = max_abs_diff(&os, &ob);
                eprintln!(
                    "q8_0 l2_strip rows={rows} units={units} budget={budget} extra={extra:?} i8={i8_b}->{i8_s} prep={prep_b}->{prep_s} max_abs_diff={diff:e}"
                );
                assert_eq!(
                    diff, 0.0,
                    "q8_0 l2_strip rows={rows} extra={extra:?} drifted"
                );
            }
        }
    }
}

/// Verifies `layer_live` covers stripped residual reads across layers.
pub fn check_l2_strip_live(g: &Graph) {
    let dev = gb10(l2_pins());
    let plan = lower(g, 0, &[(Seqs, 1), (Rows, 512), (Context, 512)], &dev).unwrap();
    let hc = plan
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "cuda_hc_post_norm_inject")
        .count();
    assert!(hc > 2, "expected strip_l2 on cuda_hc_post_norm_inject");
    assert_eq!(plan.layer_live.len(), 1);
    let mut non_tr = vec![false; plan.buffers.len()];
    for l in &plan.weights {
        non_tr[l.slot.buffer as usize] = true;
    }
    for &(_, s) in &plan.kept {
        non_tr[s.buffer as usize] = true;
    }
    for s in [plan.table, plan.index_table, plan.counters]
        .into_iter()
        .flatten()
    {
        non_tr[s.buffer as usize] = true;
    }
    let (cut, spans) = &plan.layer_live[0];
    let mut covered = 0usize;
    for &r in &plan.steps[*cut].reads {
        if non_tr[r.buffer as usize] || r.bytes() == 0 {
            continue;
        }
        let (lo, hi) = (r.offset, r.offset + r.bytes());
        assert!(
            spans
                .iter()
                .any(|&(b, s, n)| b == r.buffer && s <= lo && s + n >= hi),
            "layer_live misses transient read {r:?}"
        );
        covered += 1;
    }
    assert!(covered >= 3);
}
