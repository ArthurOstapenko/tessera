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

/// The kernels of the `g` plan at `m` rows.
fn plan_kernels(g: &Graph, m: u64, knobs: &[&str]) -> String {
    let mut pins = Pins::all(named("trellis_k4_rot").unwrap());
    for vec in ["nw", "nb", "b1", "b2", "rt"] {
        pins = pins.pin(vec, BF16_FORM);
    }
    let mut dev = Device::default()
        .on(sm120("NVIDIA sm_120", 48, 273e9))
        .pinned(pins);
    for knob in knobs {
        dev.knobs.parse(knob).unwrap();
    }
    let plan = lower(g, 0, &[(Rows, m)], &dev).unwrap();
    let steps: Vec<_> = plan
        .steps
        .iter()
        .map(|s| (s.kernel.name(), &s.kernel))
        .collect();
    format!("{steps:?}")
}

#[test]
fn prep_knobs_reach_plan() {
    let norm = fuse_test_graph(1, 2048, 1024);
    let low_norm = ["trellis_turned:prep_norm_min_rows=1024"];
    assert!(plan_kernels(&norm, 768, &[]).contains("trellis_prep_ln"));
    assert!(!plan_kernels(&norm, 768, &low_norm).contains("trellis_prep_ln"));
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
    let mut pins = Pins::all(named("trellis_k4_pmul1x_f16_rot").unwrap());
    for vec in ["nw", "nb", "b1", "b2", "rt"] {
        pins = pins.pin(vec, BF16_FORM);
    }
    let run = |g: &Graph, m: u64, arch: &str, knobs: &[&str]| {
        let mut plat = sm120("NVIDIA", 48, 273e9);
        plat.arch = arch.into();
        let mut dev = Device::default().on(plat).pinned(pins.clone());
        dev.pins.act_dtypes.dense = tessera_lower::form::ActDtype::Int8;
        dev.compute = tessera_lower::Compute::Bf16;
        for kv in knobs {
            dev.knobs.parse(kv).unwrap();
        }
        let plan = lower(g, 0, &[(Rows, m)], &dev).unwrap();
        plan.steps
            .iter()
            .map(|s| s.kernel.name())
            .collect::<Vec<_>>()
    };
    let pair = fuse_test_graph(0, 512, 512);
    let ln = fuse_test_graph(1, 512, 512);
    let on = ["trellis_turned:a8_scale=1"];
    let off = ["trellis_turned:a8_scale=1", "trellis_turned:a8_fuse=0"];
    assert!(run(&pair, 128, "sm_121", &on).contains(&"trellis_prep_a8_pair"));
    assert!(run(&ln, 128, "sm_121", &on).contains(&"trellis_prep_a8_ln"));
    assert!(!run(&pair, 128, "sm_121", &off).contains(&"trellis_prep_a8_pair"));
    assert!(!run(&pair, 1024, "sm_121", &on).contains(&"trellis_prep_a8_pair"));
    assert!(run(&pair, 1024, "sm_120", &on).contains(&"trellis_prep_a8_pair"));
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

fn rms_turned() -> Graph {
    use tessera_graph::{
        DType,
        DimName::{Ffn, Hidden},
        EntryKind, Port, Role, TensorType,
    };
    use tessera_trace::{Model, Rotated};

    let model = Model::new(vec![
        Dim::bounded(Rows, 2048),
        Dim::fixed(Hidden, 3072),
        Dim::fixed(Ffn, 4096),
    ]);
    let w = Rotated::declare_turned(&model, Hidden, Ffn);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let [x] = model.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty,
        }],
    );
    let y = x.rms(1e-6).mul_vector(&w.suh).hadamard(128).matmul(&w.w);
    model.finish([(Role::Logits, &y.hadamard(128).mul_vector(&w.svh))])
}

#[test]
fn rms_launch_knobs() {
    use tessera_lower::{Compute, Knobs};
    use tessera_rule_cases::testing::trellis::{assert_entries, gb10, has_def, low, pinned};

    for spec in [
        "prep_rms=2",
        "prep_rms_min_blocks=0",
        "prep_rms_min_blocks=7",
        "prep_rms_unroll=0",
        "prep_rms_unroll=9",
        "m1f_db=2",
    ] {
        assert!(
            Knobs::default()
                .parse(&format!("trellis_turned:{spec}"))
                .is_err()
        );
    }
    let gpu = sm120("cuda sm_120", 170, 1502e9);
    let g = rms_turned();
    let mut dev = pinned(&gpu, Compute::Bf16, "trellis_k6_mul1_f16");
    assert_entries(
        "sm_121",
        &low(&g, 2048, &dev.clone().on(gb10())),
        &["dtr_prep_fused_f16"],
    );
    for spec in [
        "prep_min_blocks=2",
        "prep_rms_min_blocks=6,chip=sm_120",
        "prep_rms_unroll=8,rows=2048..2048",
    ] {
        dev.knobs.parse(&format!("trellis_turned:{spec}")).unwrap();
    }
    let mut off = dev.clone();
    off.knobs.parse("trellis_turned:prep_rms=0").unwrap();
    assert!(has_def(
        &low(&g, 2048, &off),
        "dtr_prep_fused_f16",
        "#define DTR_PREP_BLK 2\n"
    ));
    let entry = "dtr_prep_rms_f16";
    let plan = low(&g, 2048, &dev);
    for key in ["DTR_PREP_BLK 6", "DTR_RMS_COUNT 1", "DTR_RMS_UNROLL 8"] {
        assert!(has_def(&plan, entry, &format!("#define {key}\n")));
    }
    assert!(has_def(
        &low(&g, 2047, &dev),
        entry,
        "#define DTR_RMS_UNROLL 2\n"
    ));
    let pins = Pins::all(named("trellis_k4_rot").unwrap())
        .pin("nw", BF16_FORM)
        .pin("nb", BF16_FORM)
        .pin("b1", BF16_FORM)
        .pin("b2", BF16_FORM);
    let dev = dev.with_compute(Compute::Exact).pinned(pins);
    let plan = |kind| low(&fuse_test_graph(kind, 3072, 4096), 2048, &dev);
    assert!(has_def(
        &plan(0),
        "dtr_prep_rms2_f16",
        "#define DTR_RMS_COUNT 2\n"
    ));
    assert_entries("centered", &plan(1), &["dtr_prep_fused_f16"]);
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
    let pins = Pins::all(named("trellis_k4_rot").unwrap()).pin("nw", BF16_FORM);
    let pair = single.clone().with_compute(Compute::Exact).pinned(pins);
    for (g, dev, name, entry) in [
        (rms_turned(), single, "trellis_prep_rms", "dtr_prep_rms_f16"),
        (
            fuse_test_graph(0, 512, 512),
            pair,
            "trellis_prep_rms2",
            "dtr_prep_rms2_f16",
        ),
    ] {
        let run = |knob, want| {
            let mut dev = dev.clone();
            set_knobs(
                &mut dev,
                "trellis_turned",
                ["prep_norm_min_rows=1", "prep_norm_min_elems=1", knob],
            );
            // Use 64 rows to avoid unwritten tile padding.
            let plan = low(&g, 64, &dev);
            let i = plan
                .steps
                .iter()
                .position(|s| s.kernel.name() == name)
                .unwrap();
            let step = &plan.steps[i];
            assert_eq!(entry_of(step), want);
            let (reads, out) = (step.reads.clone(), step.write);
            let mut runner = open(plan, &settings).unwrap();
            let mut rng = Noise(0xF05E_2B8B);
            for slot in reads {
                let input = rng.tensor(vec![slot.len]);
                runner.write(slot, input.view()).unwrap();
            }
            runner.submit(i..i + 1).unwrap();
            runner.read(out).unwrap()
        };
        let base = run("prep_rms=0", "dtr_prep_fused_f16");
        let rms = run("prep_rms=1", entry);
        // Compare packed f16 pairs before the matmul.
        assert!(base.bytes().iter().any(|&b| b != 0));
        assert!(
            base.bytes() == rms.bytes(),
            "{entry} differs from generic prep"
        );
    }
}
