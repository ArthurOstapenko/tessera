//! Selection and live ROCm parity checks for Mamba-2 SSM kernels.

use tessera_attention as _;
use tessera_rocm_kernels as _;

use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, EntryKind, Graph, PathSeg, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{COMMIT, Device, PEEK, Pins, lower};
use tessera_rule_cases::cases;
use tessera_rule_cases::testing::live::{bf16_io, exec};
use tessera_rule_cases::testing::rocm::{dev_on, fixed_rocm, rocm_gpu_setup};
use tessera_rule_cases::testing::trellis::low;
use tessera_rule_cases::testing::{bits, run_step, tuned};
use tessera_run::{Run, open};
use tessera_testkit::graphs::ssm_step;
use tessera_testkit::max_abs_diff;
use tessera_trace::{Model, Vector};

fn entry_of(plan: &tessera_lower::Plan) -> &'static str {
    fixed_rocm(plan.steps[0].kernel.source()).0
}

fn rocm_dev(arch: &str, specs: &[&str]) -> Device {
    let dev = Device::default().on(Platform::preset("rocm", arch).unwrap());
    tuned(&dev, specs)
}

fn lcg_vec(n: usize, seed: &mut u64, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((*seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * scale + bias
        })
        .collect()
}

fn rand(shape: Vec<usize>, seed: &mut u64, scale: f32) -> Tensor {
    let n = shape.iter().product();
    Tensor::f32(shape, lcg_vec(n, seed, scale, 0.0))
}

fn make_inputs(
    [h, g, dk, dv]: [usize; 4],
    sl: Vec<u32>,
    pos: Vec<u32>,
    mut seed: u64,
) -> [Tensor; 7] {
    let r = sl.len();
    [
        rand(vec![r, h, dv], &mut seed, 0.4),
        rand(vec![r, g, dk], &mut seed, 0.2),
        rand(vec![r, g, dk], &mut seed, 0.2),
        Tensor::f32(vec![r, h], lcg_vec(r * h, &mut seed, 0.3, -0.25)),
        Tensor::f32(vec![r, h], lcg_vec(r * h, &mut seed, 0.2, 0.15)),
        Tensor::u32(vec![r], sl),
        Tensor::u32(vec![r], pos),
    ]
}

#[test]
fn rocm_ssm_selection() {
    assert!(tessera_lower::knob_faults().is_empty());
    let ent = |g: &Graph, rows: u64, d: &Device| entry_of(&low(g, rows, d));
    let kern = |g: &Graph, rows: u64, d: &Device| low(g, rows, d).steps[0].kernel.name();
    let dev = rocm_dev("gfx1151", &[]);
    let g128 = ssm_step(4, 256, [64, 8, 128, 64]);
    let g1 = ssm_step(1, 256, [64, 8, 128, 64]);
    let g8 = ssm_step(8, 256, [64, 8, 128, 64]);
    for arch in ["gfx1151", "gfx1100", "gfx1200", "gfx1201"] {
        let d = rocm_dev(arch, &[]);
        for (rows, name, want) in [
            (1u64, "rocm_ssm_rows", "rocm_ssm_one128"),
            (4, "rocm_ssm_rows", "rocm_ssm_dec128"),
            (20, "rocm_ssm_rows", "rocm_ssm_128"),
            (32, "rocm_ssm_ssd", "rocm_ssm_ssd_128"),
            (64, "rocm_ssm_ssd", "rocm_ssm_ssd_128"),
            (256, "rocm_ssm_ssd", "rocm_ssm_ssd_128"),
        ] {
            let plan = low(&g128, rows, &d);
            assert_eq!(plan.steps[0].kernel.name(), name, "{arch} rows={rows}");
            assert_eq!(entry_of(&plan), want, "{arch} rows={rows}");
            let peek = lower(&g128, 0, &[(Rows, rows), (PEEK, 1)], &d).unwrap();
            assert!(peek.steps[0].kernel.commit().is_some());
        }
        assert_eq!(ent(&g1, 1, &d), "rocm_ssm_one128");
        assert_eq!(ent(&g8, 8, &d), "rocm_ssm_dec128");
    }
    let cdna = rocm_dev("gfx942", &[]);
    for rows in [1u64, 64] {
        assert_eq!(kern(&g128, rows, &cdna), "ssm_rows");
    }
    let g64 = ssm_step(2, 64, [8, 2, 64, 64]);
    for rows in [1u64, 8, 64] {
        assert_eq!(ent(&g64, rows, &dev), "rocm_ssm_64");
    }
    for hd in [48u64, 80] {
        let g = ssm_step(2, 64, [8, 2, 128, hd]);
        assert_eq!(ent(&g, 32, &dev), "rocm_ssm_ssd_128");
    }
    let narrow = ssm_step(2, 64, [4, 2, 128, 8]);
    assert_eq!(ent(&narrow, 1, &dev), "rocm_ssm_128");
    for (spec, rows, want) in [
        ("rocm_ssm_rows:one_row=0", 1u64, "rocm_ssm_dec128"),
        ("rocm_ssm_rows:dec_max_rows=2", 4, "rocm_ssm_128"),
        ("rocm_ssm_ssd:min_rows=65536", 64, "rocm_ssm_128"),
        ("rocm_ssm_ssd:min_rows=17", 20, "rocm_ssm_ssd_128"),
    ] {
        assert_eq!(ent(&g128, rows, &rocm_dev("gfx1151", &[spec])), want);
    }
    let sh3 = rocm_dev("gfx1151", &["ssm:one_shift=3"]);
    assert_eq!(ent(&g1, 1, &sh3), "rocm_ssm_one128");
    let bf16 = dev.clone().pinned(bf16_io(Pins::default()));
    for rows in [1u64, 64] {
        let plan = low(&g128, rows, &bf16);
        let mut names = plan.steps.iter().map(|s| s.kernel.name());
        assert!(names.all(|n| !n.starts_with("rocm_ssm_")));
    }
    for bad in [[8, 2, 16, 64], [8, 2, 128, 12]] {
        assert_eq!(kern(&ssm_step(2, 64, bad), 1, &dev), "ssm_rows");
    }
}

fn live_rocm() -> Option<(tessera_lower::Settings, Device)> {
    let (settings, plat) = rocm_gpu_setup()?;
    Some((settings, dev_on(&plat, Pins::default().kept(F32_FORM))))
}

#[test]
fn rocm_ssm_parity() {
    let dims = [64usize, 8, 128, 64];
    let g = ssm_step(4, 256, [64, 8, 128, 64]);
    let Some((settings, dev)) = live_rocm() else {
        return;
    };

    // Multi-slot prefill -> decode -> single-row replan parity.
    let mut store = Store::default();
    let [p_pf, p_dec, p_one] = [20, 4, 1].map(|rows| low(&g, rows, &dev));
    assert_eq!(entry_of(&p_pf), "rocm_ssm_128");
    assert_eq!(entry_of(&p_dec), "rocm_ssm_dec128");
    assert_eq!(entry_of(&p_one), "rocm_ssm_one128");
    let mut runner: Box<dyn Run> = open(p_pf, &settings).unwrap();
    let steps = [
        (
            vec![0, 0, 1, 1, 2, 0, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1],
            vec![0, 1, 0, 1, 0, 2, 2, 2, 1, 0, 0, 3, 2, 1, 1, 4, 3, 2, 2, 5],
            None,
        ),
        (vec![0, 1, 2, 3], vec![3, 6, 4, 3], Some(&p_dec)),
        (vec![2], vec![5], Some(&p_one)),
        (vec![0], vec![0], None),
    ];
    for (idx, (sl, pos, next)) in steps.into_iter().enumerate() {
        if let Some(p) = next {
            runner.replan(p).unwrap();
        }
        let ins = make_inputs(dims, sl, pos, 100 + idx as u64);
        let want = run_kept(&g, &[], &mut store, 0, &ins).unwrap().remove(0);
        let got = run_step(runner.as_mut(), &ins);
        let diff = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
        assert!(diff < 1e-4, "step {idx}: max_abs={diff:.3e}");
    }

    // Check one128 shift=3 bit-exact and default shift=2 parity.
    let no_one = tuned(&dev, &["rocm_ssm_rows:one_row=0"]);
    let sh3 = tuned(&dev, &["ssm:one_shift=3"]);
    let mut rs = [&sh3, &no_one, &dev].map(|d| open(low(&g, 1, d), &settings).unwrap());
    let steps = [(0, 0), (0, 1), (2, 0), (0, 2), (2, 1), (0, 0)];
    for (i, (sl, pos)) in steps.into_iter().enumerate() {
        let ins = make_inputs(dims, vec![sl], vec![pos], 300 + i as u64);
        let [ga, gb, gc] = rs.each_mut().map(|r| run_step(r.as_mut(), &ins));
        let eq = bits(ga.floats().unwrap()) == bits(gb.floats().unwrap());
        assert!(eq, "one128 shift=3 vs dec128 bit diff at step {i}");
        let diff = max_abs_diff(gc.floats().unwrap(), gb.floats().unwrap());
        assert!(diff < 1e-6, "one128 shift=2 vs dec128 diff={diff:.3e}");
    }

    // Check non-multiple-of-32 head_dim, PEEK non-mutation, and commit.
    let live = (&dev, &settings);
    assert_peek_commit([8, 2, 128, 48], 1, "rocm_ssm_one128", live, 1e-4, 450);

    // State dim 64 parity.
    let g64 = ssm_step(2, 64, [8, 2, 64, 64]);
    let p64 = low(&g64, 8, &dev);
    assert_eq!(entry_of(&p64), "rocm_ssm_64");
    let (sl, pos) = (vec![0, 0, 1, 1, 0, 1, 0, 1], vec![0, 1, 0, 1, 2, 2, 2, 3]);
    let ins64 = make_inputs([8, 2, 64, 64], sl, pos, 500);
    let mut store = Store::default();
    let want64 = run_kept(&g64, &[], &mut store, 0, &ins64)
        .unwrap()
        .remove(0);
    let got64 = run_step(open(p64, &settings).unwrap().as_mut(), &ins64);
    let diff64 = max_abs_diff(got64.floats().unwrap(), want64.floats().unwrap());
    assert!(diff64 < 1e-4, "ssm64 max_abs={diff64:.3e}");
}

fn check_rel(got: &Tensor, want: &Tensor, tol: f32, tag: &str) {
    let want = want.floats().unwrap();
    let diff = max_abs_diff(got.floats().unwrap(), want);
    let peak = want.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    assert!(
        diff <= tol * (1.0 + peak),
        "{tag}: diff={diff:.3e} peak={peak:.3e}"
    );
}

/// PEEK and COMMIT=0 keep the state of `ssm_step(2, 64, dims)`.
fn assert_peek_commit(
    dims: [usize; 4],
    rows: u32,
    want_entry: &str,
    (dev, settings): (&Device, &tessera_lower::Settings),
    tol: f32,
    seed: u64,
) {
    let g = &ssm_step(2, 64, dims.map(|d| d as u64));
    let plan = low(g, rows as u64, dev);
    let peek = lower(g, 0, &[(Rows, rows as u64), (PEEK, 1)], dev).unwrap();
    assert_eq!(entry_of(&plan), want_entry);
    let ins: [_; 3] = std::array::from_fn(|i| {
        let pos = (i as u32 * rows..(i as u32 + 1) * rows).collect();
        make_inputs(dims, vec![1; rows as usize], pos, seed + i as u64)
    });
    let mut st = Store::default();
    let [wa, wb, wc] = ins
        .each_ref()
        .map(|x| run_kept(g, &[], &mut st, 0, x).unwrap().remove(0));
    let [vb, vc] = [&ins[1], &ins[2]].map(|x| x.iter().map(Tensor::view).collect::<Vec<_>>());
    let mut runner = open(plan, settings).unwrap();
    check_rel(&run_step(runner.as_mut(), &ins[0]), &wa, tol, want_entry);
    runner.replan(&peek).unwrap();
    let (fwd, commit) = (peek.forward(), peek.commit());
    assert!(!commit.is_empty(), "expected commit step for no_spare PEEK");
    let slot = peek.outputs[0].slot;
    runner.feed(&vb).unwrap();
    runner.submit(fwd.clone()).unwrap();
    let gp1 = runner.read(slot).unwrap();
    runner.bind(COMMIT, 0);
    runner.submit(commit.clone()).unwrap();
    runner.feed(&vb).unwrap();
    runner.submit(fwd.clone()).unwrap();
    let gp2 = runner.read(slot).unwrap();
    check_rel(&gp1, &wb, tol, "peek");
    assert_eq!(
        bits(gp1.floats().unwrap()),
        bits(gp2.floats().unwrap()),
        "PEEK or COMMIT=0 mutated kept state"
    );
    runner.bind(COMMIT, 1);
    runner.submit(commit).unwrap();
    runner.feed(&vc).unwrap();
    runner.submit(fwd).unwrap();
    check_rel(&runner.read(slot).unwrap(), &wc, tol, "commit");
}

#[test]
fn rocm_ssm_ssd_parity() {
    let dims = [64usize, 8, 128, 64];
    let g = ssm_step(4, 256, [64, 8, 128, 64]);
    let Some((settings, dev)) = live_rocm() else {
        return;
    };

    // Multi-chunk prefill (137 rows) -> decode replan carry-over parity.
    let [p_pf, p_dec, p_one] = [137, 4, 1].map(|rows| low(&g, rows, &dev));
    assert_eq!(entry_of(&p_pf), "rocm_ssm_ssd_128");
    let mut store = Store::default();
    let mut runner = open(p_pf, &settings).unwrap();
    let seq_steps = [
        (vec![0u32; 137], (0u32..137).collect::<Vec<_>>(), None),
        (vec![0, 1, 2, 3], vec![137, 0, 0, 0], Some(&p_dec)),
        (vec![0], vec![138], Some(&p_one)),
    ];
    for (i, (sl, pos, next)) in seq_steps.into_iter().enumerate() {
        if let Some(p) = next {
            runner.replan(p).unwrap();
        }
        let ins = make_inputs(dims, sl, pos, 700 + i as u64);
        let want = run_kept(&g, &[], &mut store, 0, &ins).unwrap().remove(0);
        check_rel(&run_step(runner.as_mut(), &ins), &want, 2e-2, "ssd_seq");
    }

    // Ragged multi-slot, pos==0 reset, duplicate pos, and short slot tail.
    let mut sl = Vec::with_capacity(96);
    let mut pos = Vec::with_capacity(96);
    let mut cur = [0u32; 4];
    for i in 0..96usize {
        let s = if i < 2 { 3 } else { i % 3 };
        let p = if s == 0 && i == 42 {
            cur[0] = 0;
            0
        } else if s == 1 && i == 25 {
            cur[1].saturating_sub(1)
        } else {
            let v = cur[s];
            cur[s] += 1;
            v
        };
        sl.push(s as u32);
        pos.push(p);
    }
    let p_rag = low(&g, 96, &dev);
    assert_eq!(entry_of(&p_rag), "rocm_ssm_ssd_128");
    let ins_rag = make_inputs(dims, sl, pos, 810);
    let mut store = Store::default();
    let want_rag = run_kept(&g, &[], &mut store, 0, &ins_rag)
        .unwrap()
        .remove(0);
    let got_rag = run_step(open(p_rag, &settings).unwrap().as_mut(), &ins_rag);
    check_rel(&got_rag, &want_rag, 2e-2, "ssd_ragged");

    // Extreme negative decay clamp and positive decay exact F32 fallback.
    let p_ext = low(&g, 40, &dev);
    for (dec_val, tol, tag) in [(-120.0f32, 2e-2, "deep_neg"), (0.05f32, 1e-4, "pos_seq")] {
        let mut ins = make_inputs(dims, vec![0; 40], (0..40).collect(), 860);
        ins[3] = Tensor::f32(vec![40, dims[0]], vec![dec_val; 40 * dims[0]]);
        let mut store = Store::default();
        let want = run_kept(&g, &[], &mut store, 0, &ins).unwrap().remove(0);
        let got = run_step(open(p_ext.clone(), &settings).unwrap().as_mut(), &ins);
        check_rel(&got, &want, tol, tag);
    }

    // Multi-V-tile head_dim=80 and PEEK / COMMIT=0 non-mutation.
    let live = (&dev, &settings);
    assert_peek_commit([8, 2, 128, 80], 40, "rocm_ssm_ssd_128", live, 2e-2, 900);
}

fn gate_norm_graph(
    max_rows: u64,
    [heads, head_dim, groups]: [u64; 3],
    has_d: bool,
    silu: bool,
) -> Graph {
    let dim = heads * head_dim;
    let width = dim / groups;
    let m = Model::new(vec![Dim::bounded(Rows, max_rows)]);
    let wt = |name: &str, n: u64| {
        Vector::of(m.weight(
            &[PathSeg::Field(name.into())],
            TensorType::new(vec![DimExpr::from(n)], DType::F32),
        ))
    };
    let port = |rest: &[u64]| Port {
        role: Role::Tokens,
        ty: TensorType::new(
            std::iter::once(DimExpr::from(Rows))
                .chain(rest.iter().copied().map(DimExpr::from))
                .collect::<Vec<_>>(),
            DType::F32,
        ),
    };
    let norm = wt("norm", dim);
    let act = if silu { Act::Silu } else { Act::Sigmoid };
    let out = if has_d {
        let d = wt("d", heads);
        let [scan, x, gate] = m.entry(
            EntryKind::Step,
            [
                port(&[heads, head_dim]),
                port(&[heads, head_dim]),
                port(&[dim]),
            ],
        );
        let d_exp = d
            .stored()
            .reshape(vec![heads.into(), 1u64.into()])
            .expand(1, head_dim);
        scan.add(&x.mul(&d_exp))
            .reshape(vec![Rows.into(), dim.into()])
            .mul(&gate.act(act))
            .reshape(vec![Rows.into(), groups.into(), width.into()])
            .rms(1e-5)
            .reshape(vec![Rows.into(), dim.into()])
            .mul_vector(&norm)
    } else {
        let [scan, gate] = m.entry(EntryKind::Step, [port(&[dim]), port(&[dim])]);
        scan.mul(&gate.act(act))
            .reshape(vec![Rows.into(), groups.into(), width.into()])
            .rms(1e-5)
            .reshape(vec![Rows.into(), dim.into()])
            .mul_vector(&norm)
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn rocm_gate_norm_selection() {
    assert!(tessera_lower::knob_faults().is_empty());
    let g_skip = gate_norm_graph(256, [64, 64, 8], true, true);
    let g_plain = gate_norm_graph(256, [16, 64, 4], false, false);
    for arch in ["gfx1151", "gfx1100", "gfx1201"] {
        let pins = Pins::default().pin("norm", BF16_FORM).pin("d", BF16_FORM);
        let dev = rocm_dev(arch, &[]).pinned(pins);
        for (rows, want) in [
            (1u64, "rocm_ssm_gn_w1"),
            (4, "rocm_ssm_gn_w1"),
            (64, "rocm_ssm_gn_w4"),
        ] {
            let plan = low(&g_skip, rows, &dev);
            assert_eq!(plan.steps.len(), 1, "{arch} rows={rows}");
            assert_eq!(plan.steps[0].kernel.name(), "rocm_ssm_gate_norm");
            assert_eq!(entry_of(&plan), want, "{arch} rows={rows}");
        }
        let dev_f32 = rocm_dev(arch, &[]).pinned(Pins::default().pin("norm", F32_FORM));
        let p = low(&g_plain, 8, &dev_f32);
        assert_eq!(p.steps.len(), 1);
        assert_eq!(p.steps[0].kernel.name(), "rocm_ssm_gate_norm");
        assert_eq!(entry_of(&p), "rocm_ssm_gn_w1");
    }
}

#[test]
fn rocm_gate_norm_parity() {
    let Some((settings, plat)) = rocm_gpu_setup() else {
        return;
    };

    let mut seed = 0x55AA_3311u64;
    for (rows, cfg, has_d, silu, bf16, scale, want_entry) in cases![
        (1usize, [64u64, 64, 8], true, true, true, 1.0f32, "rocm_ssm_gn_w1");
        (4, [64, 64, 8], true, true, true, 1.0, "rocm_ssm_gn_w1");
        (40, [64, 64, 8], true, true, false, 1.0, "rocm_ssm_gn_w4");
        (3, [16, 64, 4], false, false, true, 1.0, "rocm_ssm_gn_w1");
        (2, [32, 64, 2], true, true, false, 1.0, "rocm_ssm_gn_w1");
        (2, [16, 32, 4], true, true, false, 1e15, "rocm_ssm_gn_w1");
        (2, [16, 32, 4], true, true, false, 1e-15, "rocm_ssm_gn_w1");
    ] {
        let [heads, hd] = [cfg[0] as usize, cfg[1] as usize];
        let dim = heads * hd;
        let g = gate_norm_graph(rows as u64, cfg, has_d, silu);
        let form = if bf16 { BF16_FORM } else { F32_FORM };
        let dev = dev_on(&plat, Pins::default().pin("norm", form).pin("d", form));
        let plan = low(&g, rows as u64, &dev);
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(entry_of(&plan), want_entry);

        let w_raw = lcg_vec(dim, &mut seed, 1.0, 0.5);
        let mut weights = vec![Tensor::f32(vec![dim], form.roundtrip(&w_raw))];
        let mut ins = Vec::new();
        if has_d {
            let d_raw = lcg_vec(heads, &mut seed, 1.0, 0.2);
            weights.push(Tensor::f32(vec![heads], form.roundtrip(&d_raw)));
            ins.push(rand(vec![rows, heads, hd], &mut seed, 1.2 * scale));
            ins.push(rand(vec![rows, heads, hd], &mut seed, 0.8 * scale));
        } else {
            ins.push(rand(vec![rows, dim], &mut seed, 1.2 * scale));
        }
        ins.push(rand(vec![rows, dim], &mut seed, 2.0));
        let want = run(&g, &weights, 0, &ins).unwrap().remove(0);
        let got = exec(plan, &weights, &ins, &settings).remove(0);
        let tag = format!("gn rows={rows} cfg={cfg:?} has_d={has_d} scale={scale:.0e}");
        check_rel(&got, &want, 5e-4, &tag);
    }
}
