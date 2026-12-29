use super::prep_fuse::{prep_fuse_cuda, prep_fuse_rocm};
use tessera_graph::{Dim, DimName::Rows, Graph};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Device, Pins, lower};
use tessera_rule_cases::testing::trellis::sm120;
use tessera_rule_cases::testing::trellis_graphs::{check_prep_fuse, fuse_test_graph};
use tessera_testkit::graphs::linear;

#[test]
fn prep_fuse_entries() {
    assert!(prep_fuse_cuda().contains("dtr_prep_fused("));
    assert!(prep_fuse_rocm().contains("dtr_prep_fused("));
}

fn bf16_pins(form: &str) -> Pins {
    ["nw", "nb", "b1", "b2", "rt"]
        .into_iter()
        .fold(Pins::all(named(form).unwrap()), |p, k| p.pin(k, BF16_FORM))
}

/// The kernels of the `g` plan at `m` rows.
fn plan_kernels(g: &Graph, m: u64, knobs: &[&str]) -> String {
    let mut dev = Device::default()
        .on(sm120("NVIDIA sm_120", 48, 273e9))
        .pinned(bf16_pins("trellis_k4_rot"));
    knobs.iter().for_each(|k| dev.knobs.parse(k).unwrap());
    let p = lower(g, 0, &[(Rows, m)], &dev).unwrap();
    let st: Vec<_> = p
        .steps
        .iter()
        .map(|s| (s.kernel.name(), &s.kernel))
        .collect();
    format!("{st:?}")
}

#[test]
fn prep_knobs_reach_plan() {
    let norm = fuse_test_graph(1, 2048, 1024);
    assert!(plan_kernels(&norm, 768, &[]).contains("trellis_prep_ln"));
    let low_n = ["trellis_turned:prep_norm_min_rows=1024"];
    assert!(!plan_kernels(&norm, 768, &low_n).contains("trellis_prep_ln"));
    let narrow = linear(&[Dim::bounded(Rows, 256)], 512, 1024);
    let keep = [
        "trellis_turned:prefill_t128_down_groups=8",
        "trellis_mma:prefill_t128_down_groups=8",
    ];
    assert!(plan_kernels(&narrow, 256, &[]).contains("tile: 64"));
    assert!(plan_kernels(&narrow, 256, &keep).contains("tile: 128"));
}

#[test]
fn prep_a8_fuse() {
    let pins = bf16_pins("trellis_k4_pmul1x_f16_rot");
    let run = |g: &Graph, m: u64, arch: &str, ks: &[&str]| {
        let mut plat = sm120("NVIDIA", 48, 273e9);
        plat.arch = arch.into();
        let mut dev = Device::default().on(plat).pinned(pins.clone());
        dev.pins.act_dtypes.dense = tessera_lower::form::ActDtype::Int8;
        dev.compute = tessera_lower::Compute::Bf16;
        ks.iter().for_each(|kv| dev.knobs.parse(kv).unwrap());
        let p = lower(g, 0, &[(Rows, m)], &dev).unwrap();
        p.steps.iter().map(|s| s.kernel.name()).collect::<Vec<_>>()
    };
    let (pair, ln) = (fuse_test_graph(0, 512, 512), fuse_test_graph(1, 512, 512));
    let wide = fuse_test_graph(0, 4096, 512);
    let on = ["trellis_turned:a8_scale=1"];
    let off = ["trellis_turned:a8_scale=1", "trellis_turned:a8_fuse=0"];
    for (g, m, arch, ks, name, want) in [
        (&pair, 128, "sm_121", &on[..], "trellis_prep_a8_pair", true),
        (&ln, 128, "sm_121", &on[..], "trellis_prep_a8_ln", true),
        (&wide, 128, "sm_121", &[][..], "trellis_prep_a8_pair", false),
        (&wide, 128, "sm_121", &on[..], "trellis_prep_a8_pair", true),
        (
            &pair,
            128,
            "sm_121",
            &off[..],
            "trellis_prep_a8_pair",
            false,
        ),
        (
            &pair,
            1024,
            "sm_121",
            &on[..],
            "trellis_prep_a8_pair",
            false,
        ),
        (&pair, 1024, "sm_120", &on[..], "trellis_prep_a8_pair", true),
    ] {
        assert_eq!(run(g, m, arch, ks).contains(&name), want);
    }
}

#[test]
fn cuda_fuse_parity() {
    check_prep_fuse(
        &[
            (0, 512, 1024, 47, "trellis_prep_pair", false, false, false),
            (0, 512, 1024, 65, "trellis_prep_pair", false, false, false),
            (0, 2048, 1024, 768, "trellis_prep_rms2", true, false, false),
            (1, 512, 1024, 65, "trellis_prep_f16", false, false, false),
            (1, 2048, 1024, 768, "trellis_prep_ln", true, false, false),
            (2, 512, 512, 65, "trellis_prep_multi", false, false, false),
            (2, 512, 512, 192, "trellis_prep_multi", false, false, false),
            (3, 2048, 1024, 768, "trellis_prep_ln", true, false, false),
            (4, 2048, 1024, 512, "trellis_prep_pair", false, false, false),
            (5, 512, 512, 65, "trellis_prep_multi", false, false, false),
            (5, 512, 512, 192, "trellis_prep_multi", false, false, false),
            (6, 1024, 512, 65, "trellis_prep_silu", false, false, false),
            (6, 1024, 512, 192, "trellis_prep_silu", false, false, false),
        ],
        0.99999,
    );
    check_prep_fuse(
        &[
            (0, 2048, 1024, 768, "trellis_prep_rms2", true, true, true),
            (1, 2048, 1024, 768, "trellis_prep_ln", true, true, false),
            (3, 2048, 1024, 768, "trellis_prep_ln", true, true, true),
            (4, 2048, 1024, 512, "trellis_prep_pair", false, true, true),
            (5, 512, 512, 192, "trellis_prep_multi", false, true, true),
            (6, 1024, 512, 192, "trellis_prep_silu", false, true, true),
        ],
        0.9999,
    );
}

fn turn_mat(m: &tessera_trace::Model, x: &tessera_trace::Tensor) -> tessera_trace::Tensor {
    let w = tessera_trace::Rotated::declare_turned(
        m,
        tessera_graph::DimName::Hidden,
        tessera_graph::DimName::Ffn,
    );
    let y = x.mul_vector(&w.suh).hadamard(128).matmul(&w.w);
    y.hadamard(128).mul_vector(&w.svh)
}

fn rms_turned() -> Graph {
    use tessera_graph::{DType::F32, DimName::*, EntryKind, Port, Role, TensorType};
    let dims = vec![
        Dim::bounded(Rows, 2048),
        Dim::fixed(Hidden, 3072),
        Dim::fixed(Ffn, 4096),
    ];
    let m = tessera_trace::Model::new(dims);
    let ty = TensorType::new([Rows, Hidden], F32);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty,
        }],
    );
    m.finish([(Role::Logits, &turn_mat(&m, &x.rms(1e-6)))])
}

#[test]
fn rms_launch_knobs() {
    use tessera_lower::{Compute, Knobs};
    use tessera_rule_cases::testing::trellis::{assert_entries, gb10, has_def, low, pinned};

    let bad = "prep_rms=2 prep_rms_min_blocks=0 prep_rms_min_blocks=7 \
        prep_rms_unroll=0 prep_rms_unroll=9 m1f_db=2";
    for s in bad.split(' ') {
        let r = Knobs::default().parse(&format!("trellis_turned:{s}"));
        assert!(r.is_err());
    }
    let (gpu, g) = (sm120("cuda sm_120", 170, 1502e9), rms_turned());
    let mut dev = pinned(&gpu, Compute::Bf16, "trellis_k6_mul1_f16");
    let mut g1 = dev.clone().on(gb10());
    assert_entries("sm_121", &low(&g, 2048, &g1), &["dtr_prep_rms_f16"]);
    g1.knobs.parse("trellis_turned:prep_rms=0").unwrap();
    assert_entries("sm_121_off", &low(&g, 2048, &g1), &["dtr_prep_fused_f16"]);
    for s in [
        "prep_min_blocks=2",
        "prep_rms_min_blocks=6,chip=sm_120",
        "prep_rms_unroll=8,rows=2048..2048",
    ] {
        dev.knobs.parse(&format!("trellis_turned:{s}")).unwrap();
    }
    let mut off = dev.clone();
    off.knobs.parse("trellis_turned:prep_rms=0").unwrap();
    let def = |p: &tessera_lower::Plan, e, k| assert!(has_def(p, e, &format!("#define {k}\n")));
    def(&low(&g, 2048, &off), "dtr_prep_fused_f16", "DTR_PREP_BLK 2");
    let (e, plan) = ("dtr_prep_rms_f16", low(&g, 2048, &dev));
    for k in ["DTR_PREP_BLK 6", "DTR_RMS_COUNT 1", "DTR_RMS_UNROLL 8"] {
        def(&plan, e, k);
    }
    def(&low(&g, 2047, &dev), e, "DTR_RMS_UNROLL 2");
    let d4 = dev
        .with_compute(Compute::Exact)
        .pinned(bf16_pins("trellis_k4_rot"));
    let p = |kind| low(&fuse_test_graph(kind, 3072, 4096), 2048, &d4);
    def(&p(0), "dtr_prep_rms2_f16", "DTR_RMS_COUNT 2");
    assert_entries("centered", &p(1), &["dtr_prep_fused_f16"]);
}

#[test]
fn rms_prep_exact() {
    use tessera_lower::Compute;
    use tessera_rule_cases::testing::trellis::{entry_of, live_fp16_cuda, low, pinned, set_knobs};
    use tessera_run::open;
    use tessera_testkit::Noise;

    let Some((settings, gpu)) = live_fp16_cuda() else {
        return;
    };
    let single = pinned(&gpu, Compute::Bf16, "trellis_k6_mul1_f16");
    let pair = single
        .clone()
        .with_compute(Compute::Exact)
        .pinned(bf16_pins("trellis_k4_rot"));
    let cases = [
        (rms_turned(), single, "trellis_prep_rms", "dtr_prep_rms_f16"),
        (
            fuse_test_graph(0, 512, 512),
            pair,
            "trellis_prep_rms2",
            "dtr_prep_rms2_f16",
        ),
    ];
    for (g, dev, name, entry) in cases {
        let run = |knob, want| {
            let mut d = dev.clone();
            let ks = ["prep_norm_min_rows=1", "prep_norm_min_elems=1", knob];
            set_knobs(&mut d, "trellis_turned", ks);
            // Use 64 rows to avoid unwritten tile padding.
            let plan = low(&g, 64, &d);
            let i = plan
                .steps
                .iter()
                .position(|s| s.kernel.name() == name)
                .unwrap();
            assert_eq!(entry_of(&plan.steps[i]), want);
            let (reads, out) = (plan.steps[i].reads.clone(), plan.steps[i].write);
            let (mut r, mut rng) = (open(plan, &settings).unwrap(), Noise(0xF05E_2B8B));
            for slot in reads {
                r.write(slot, rng.tensor(vec![slot.len]).view()).unwrap();
            }
            r.submit(i..i + 1).unwrap();
            r.read(out).unwrap()
        };
        let (b, r) = (
            run("prep_rms=0", "dtr_prep_fused_f16"),
            run("prep_rms=1", entry),
        );
        assert!(
            b.bytes().iter().any(|&v| v != 0) && b.bytes() == r.bytes(),
            "{entry}"
        );
    }
}

#[test]
fn mix_norm_skip() {
    use tessera_graph::{DType::F32, DimName::*, EntryKind, PathSeg, Port, Role::*, TensorType};
    use tessera_lower::{Compute, form::ActDtype};
    use tessera_rule_cases::testing::trellis::{gb10, gpu_platform, low, pinned};
    use tessera_trace::{Model, Norm, Vector};

    // Bits: 1 dual, 2 root mix, 4 centered.
    let build = |k, n, mode: u8| {
        let sd = tessera_graph::DimName::named("Streams");
        let dims = vec![
            Dim::bounded(Rows, 2048),
            Dim::fixed(sd, 3),
            Dim::fixed(Hidden, k),
            Dim::fixed(Ffn, n),
        ];
        let m = Model::new(dims);
        let p = |ty| Port { role: Logits, ty };
        let t0 = p(TensorType::new([Rows, sd, Hidden], F32));
        let t1 = p(TensorType::new([Rows, sd], F32));
        let [st, mw] = m.entry(EntryKind::Forward, [t0, t1]);
        let w1 = |s: &str| m.weight(&[PathSeg::Field(s.into())], TensorType::new([Hidden], F32));
        let (nw, mx) = (Norm::of(w1("nw")), st.mix(1, &mw));
        let nr = if mode & 4 != 0 {
            mx.center()
                .rms_norm(&nw, 1e-6)
                .add_vector(&Vector::of(w1("nb")))
        } else {
            mx.rms_norm(&nw, 1e-6)
        };
        let y0 = turn_mat(&m, &nr);
        let y = if mode & 1 != 0 {
            y0.add(&turn_mat(&m, &nr))
        } else {
            y0
        };
        if mode & 2 != 0 {
            m.finish([(Logits, &y), (Taps, &mx)])
        } else {
            m.finish([(Logits, &y)])
        }
    };
    let dev = |plat, c, f| {
        let mut d = pinned(&plat, c, f);
        d.pins = d.pins.pin("nw", BF16_FORM).pin("nb", BF16_FORM);
        d
    };
    let k6 = dev(gb10(), Compute::Bf16, "trellis_k6_mul1_f16");
    let k4 = dev(gb10(), Compute::Exact, "trellis_k4");
    let sm = k6.clone().on(sm120("sm_120", 170, 1502e9));
    let rp = gpu_platform(
        ["rocm", "gfx1151", "gfx1151"],
        40,
        256e9,
        [64 << 10; 2],
        false,
    );
    let rocm = k4.clone().on(rp);
    let mut a8 = dev(gb10(), Compute::Bf16, "trellis_k4_pmul1x_f16");
    a8.pins.act_dtypes.dense = ActDtype::Int8;
    a8.knobs.parse("trellis_turned:a8_scale=1").unwrap();
    let chk = |mode, m, d, yes, no| {
        let (k, h) = if m == 128 { (512, 512) } else { (3072, 4096) };
        let p = low(&build(k, h, mode), m, d);
        let ns: Vec<_> = p.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(ns.contains(&yes) && !ns.contains(&no), "{ns:?}");
    };
    chk(0, 2048, &k6, "trellis_prep_f16", "trellis_prep_rms");
    chk(0, 2048, &sm, "trellis_prep_f16", "trellis_prep_rms");
    chk(0, 2048, &rocm, "rocm_trellis_prep", "rocm_trellis_prep_rms");
    chk(0, 128, &a8, "trellis_prep_a8", "trellis_prep_a8_rms");
    chk(1, 2048, &k4, "trellis_prep_pair", "trellis_prep_rms2");
    chk(2, 2048, &k6, "trellis_prep_rms", "trellis_prep_f16");
    chk(4, 2048, &k4, "trellis_prep_ln", "trellis_prep_f16");
}
