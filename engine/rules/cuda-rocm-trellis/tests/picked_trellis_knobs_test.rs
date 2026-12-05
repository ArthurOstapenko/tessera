//! Lowering and CUDA parity tests for picked trellis knobs.

mod common;

use common::{PickedCase, live_cuda, sm120};
use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Compute, Device, Knobs, Pins, Platform, Settings, Source, lower};
use tessera_testkit::graphs::picked_trellis;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const DIMS: [usize; 4] = [8, 4, 640, 256];

fn cuda_platform() -> Platform {
    sm120("NVIDIA sm_120", 48, 273e9)
}

fn dev_with(platform: Platform, form_name: &str, bf16_out: bool, specs: &str) -> Device {
    let mut pins = Pins::default().pin("w", named(form_name).unwrap());
    if bf16_out {
        pins = pins.outputs(BF16_FORM);
    }
    let mut knobs = Knobs::default();
    for spec in specs.split(',').filter(|s| !s.is_empty()) {
        let full = format!("picked_trellis:{spec}");
        knobs.parse(&full).unwrap_or_else(|e| panic!("{full}: {e}"));
    }
    let mut dev = Device::default()
        .on(platform)
        .with_compute(Compute::Exact)
        .pinned(pins);
    dev.knobs = knobs;
    dev
}

fn preamble(step: &tessera_lower::Step) -> String {
    let Source::Fixed { text, .. } = step.kernel.source() else {
        panic!("expected fixed source");
    };
    let cuda = text.0.iter().find(|s| s.contains("TESSERA_CUDA")).unwrap();
    cuda.split("#line 1 ").next().unwrap_or("").to_string()
}

fn entry_of(step: &tessera_lower::Step) -> String {
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("expected fixed source");
    };
    entry.to_string()
}

fn ptr_steps(
    plat: &Platform,
    g: &tessera_graph::Graph,
    form: &str,
    rows: u64,
    compute: Compute,
    specs: &str,
) -> Vec<tessera_lower::Step> {
    let dev = dev_with(plat.clone(), form, false, specs).with_compute(compute);
    let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
    plan.steps
        .into_iter()
        .filter(|s| s.rule == "picked_trellis")
        .collect()
}

#[test]
fn picked_knobs_lower() {
    let plat = cuda_platform();
    let g = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    let g_gen = picked_trellis([128, 8, 2304, 1152], false, true, 0);

    // Default, split+clamp, generic split+clamp, and max_blocks cap.
    let ptr0 = ptr_steps(&plat, &g, "trellis_k3_pmcgx", 1, Compute::Exact, "");
    assert_eq!(
        (ptr0.len(), entry_of(&ptr0[0]).as_str()),
        (1, "ptr_k3_pmcgx_t")
    );
    assert!(!preamble(&ptr0[0]).contains("PTR_EVICT"));

    let sk_specs = "split_k=2,split_k_max_blocks=72,evict=0,min_blocks=8,reduce_min_blocks=4";
    let ptr_sk = ptr_steps(&plat, &g, "trellis_k3_pmcgx", 1, Compute::Exact, sk_specs);
    assert_eq!(
        (ptr_sk.len(), entry_of(&ptr_sk[0]).as_str()),
        (2, "ptr_k3_pmcgx_sk_t")
    );
    let pre0 = preamble(&ptr_sk[0]);
    assert!(pre0.contains("#define PTR_EVICT 0") && pre0.contains("#define PTR_K3_MIN_BLOCKS 4"));
    assert_eq!(entry_of(&ptr_sk[1]), "ptr_split_reduce");
    assert!(preamble(&ptr_sk[1]).contains("#define PTR_RED_MIN_BLOCKS 4"));

    let gen_specs = "split_k=2,gen_min_blocks=13";
    let gen_sk = ptr_steps(
        &plat,
        &g_gen,
        "trellis_k3_pmcgx",
        1,
        Compute::Exact,
        gen_specs,
    );
    assert_eq!(
        (gen_sk.len(), entry_of(&gen_sk[0]).as_str()),
        (2, "ptr_gen_sk")
    );
    assert!(preamble(&gen_sk[0]).contains("#define PTR_GEN_MIN_BLOCKS 4"));

    let cap_specs = "split_k=2,split_k_max_blocks=64,evict=0";
    let ptr_cap = ptr_steps(&plat, &g, "trellis_k3_pmcgx", 1, Compute::Exact, cap_specs);
    assert_eq!(
        (ptr_cap.len(), entry_of(&ptr_cap[0]).as_str()),
        (1, "ptr_k3_pmcgx_t")
    );
    assert!(preamble(&ptr_cap[0]).contains("#define PTR_EVICT 0"));

    // Grouped path applies 7-arch 0-spill pf_min_blocks caps.
    assert!(
        Knobs::default()
            .parse("picked_trellis:pf_min_blocks=5")
            .is_err()
    );
    for (graph, form, rows, entry, def) in [
        (
            &g,
            "trellis_k3_pmcgx",
            8,
            "ptr_pf1_t",
            "#define DTR_T1_BLK 4",
        ),
        (
            &g,
            "trellis_mix_pmcgx",
            64,
            "ptr_pf2_pmcgx_t",
            "#define DTR_T2_BLK 3",
        ),
        (
            &g,
            "trellis_k3_pmcgx",
            192,
            "ptr_pf4_t",
            "#define DTR_T4_BLK 2",
        ),
        (
            &g_gen,
            "trellis_k3_pmcgx",
            8,
            "ptr_pf1_gen",
            "#define DTR_GEN_BLK 2",
        ),
    ] {
        let steps = ptr_steps(
            &plat,
            graph,
            form,
            rows,
            Compute::Exact,
            "pf_min_blocks=4,split_k=2",
        );
        let pf = steps
            .iter()
            .find(|s| s.kernel.name() != "picked_trellis_group")
            .unwrap();
        assert_eq!(entry_of(pf), entry);
        assert!(preamble(pf).contains(def), "{entry}: missing {def}");
    }

    let dev_pre = dev_with(plat.clone(), "trellis_k3_pmcgx", false, "split_k=2");
    let plan_pre = lower(&g, 0, &[(Rows, 256)], &dev_pre).unwrap();
    assert!(
        plan_pre
            .steps
            .iter()
            .all(|s| s.rule != "reference" && !s.kernel.name().contains("fallback"))
    );

    // Half-width K2 and pmul1x-f16 forms skip split-K and keep ptr_k2_gen.
    for form in ["trellis_k2p5_pmcgx", "trellis_k3_pmul1x_f16"] {
        let ptr = ptr_steps(&plat, &g, form, 1, Compute::Bf16, "split_k=2");
        assert_eq!(
            (ptr.len(), entry_of(&ptr[0]).as_str()),
            (1, "ptr_k2_gen"),
            "{form}"
        );
    }
}

type Spec = (
    &'static str,
    Option<&'static [u32]>,
    [bool; 3],
    [u32; 3],
    &'static str,
    &'static str,
);

fn check_one(plat: &Platform, settings: &Settings, spec: Spec, rng: &mut Noise) {
    let (form, widths, [turned, repeat, bf16_out], [post, side, m_u32], want_entry, specs) = spec;
    let m = m_u32 as u64;
    let case = PickedCase {
        dims: DIMS,
        fname: form,
        widths,
        side,
        turned,
        repeat,
        post,
    };
    let (graph, fix) = (case.graph(), case.fixture(rng));
    let args = case.inputs(m as usize, None, rng);
    let expected = fix.want(&graph, &args);
    let dev = dev_with(plat.clone(), form, bf16_out, specs);
    let plan = lower(&graph, 0, &[(Rows, m)], &dev).unwrap();
    let stages: Vec<_> = plan
        .steps
        .iter()
        .filter(|s| s.rule == "picked_trellis")
        .collect();
    assert_eq!(stages.len(), 2, "{form}: expected split+reduce");
    assert_eq!(entry_of(stages[0]), want_entry);
    assert_eq!(entry_of(stages[1]), "ptr_split_reduce");
    let got_f = fix.run(plan, settings, &args);
    let want_vec = if bf16_out {
        BF16_FORM.roundtrip(&expected)
    } else {
        expected
    };
    let (cos, diff) = (
        cosine_f32(&got_f, &want_vec),
        max_abs_diff(&got_f, &want_vec),
    );
    let max_tol = if bf16_out { 0.25 } else { 0.05 };
    assert!(
        cos >= 0.9999 && diff <= max_tol,
        "{form} turned={turned} post={post} m={m} bf16={bf16_out} specs={specs}: cos={cos} max_abs={diff}"
    );
}

#[test]
fn picked_splitk_parity() {
    let Some((settings, plat)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0x5B17_91C3);
    const MIX_W: [u32; 8] = [2, 3, 4, 3, 2, 4, 3, 4];
    const CASES: &[Spec] = &[
        (
            "trellis_k3_pmcgx",
            None,
            [true, true, false],
            [0, 1, 1],
            "ptr_k3_pmcgx_sk_t",
            "split_k=2",
        ),
        (
            "trellis_k3_pmcgx",
            None,
            [true, false, false],
            [1, 2, 2],
            "ptr_k3_pmcgx_sk_t",
            "split_k=3",
        ),
        (
            "trellis_k3_pmcgx",
            None,
            [true, true, true],
            [0, 1, 1],
            "ptr_k3_pmcgx_sk_t",
            "split_k=5,evict=0,min_blocks=8,reduce_min_blocks=4",
        ),
        (
            "trellis_k4_pmcgx",
            None,
            [true, true, false],
            [2, 1, 1],
            "ptr_k4_pmcgx_sk_t",
            "split_k=4",
        ),
        (
            "trellis_k2_pmul1x",
            None,
            [true, true, false],
            [0, 1, 1],
            "ptr_k2_pmul1x_sk",
            "split_k=2",
        ),
        (
            "trellis_mix_pmcgx",
            Some(&MIX_W),
            [true, true, true],
            [0, 1, 1],
            "ptr_pmcgx_sk_t",
            "split_k=3,evict=0",
        ),
        (
            "trellis_mix_pmcgx",
            Some(&MIX_W),
            [false, true, false],
            [0, 1, 2],
            "ptr_gen_sk",
            "split_k=2,gen_min_blocks=8",
        ),
        (
            "trellis_mix",
            Some(&MIX_W),
            [true, true, false],
            [0, 2, 1],
            "ptr_gen_sk",
            "split_k=3",
        ),
    ];
    for &spec in CASES {
        check_one(&plat, &settings, spec, &mut rng);
    }
}

#[test]
fn picked_auto_split_lower() {
    let sm120 = sm120("NVIDIA RTX PRO 6000 Blackwell", 188, 1792e9);

    // Narrow-N large-K MoE up projection auto-splits at C=1 and C=2.
    let g_up = picked_trellis([256, 8, 8192, 1024], true, true, 0);
    let up_auto = ptr_steps(&sm120, &g_up, "trellis_k2_mul1", 1, Compute::Bf16, "");
    assert_eq!(up_auto.len(), 2);
    assert_eq!(entry_of(&up_auto[0]), "ptr_k2_mul1_sk");
    assert_eq!(up_auto[0].kernel.sizes(), vec![8, 1024, 8192, 8]);
    assert_eq!(entry_of(&up_auto[1]), "ptr_split_reduce");

    let up_c2 = ptr_steps(&sm120, &g_up, "trellis_k2_mul1", 2, Compute::Bf16, "");
    assert_eq!(up_c2.len(), 2);
    assert_eq!(entry_of(&up_c2[0]), "ptr_k2_mul1_sk");
    assert!(up_c2[0].kernel.sizes()[3] >= 2);
    assert_eq!(entry_of(&up_c2[1]), "ptr_split_reduce");

    // Small-SM GPUs stay unsplit at C=2.
    let gb10_c2 = ptr_steps(
        &cuda_platform(),
        &g_up,
        "trellis_k2_mul1",
        2,
        Compute::Bf16,
        "",
    );
    assert_eq!(
        (gb10_c2.len(), entry_of(&gb10_c2[0]).as_str()),
        (1, "ptr_k2_mul1_t")
    );

    // Explicit split_k=1 forces the unsplit kernel.
    let up_no_sk = ptr_steps(
        &sm120,
        &g_up,
        "trellis_k2_mul1",
        1,
        Compute::Bf16,
        "split_k=1",
    );
    assert_eq!(
        (up_no_sk.len(), entry_of(&up_no_sk[0]).as_str()),
        (1, "ptr_k2_mul1_t")
    );

    // Wide-N MoE down projection (512 base blocks) stays unsplit.
    let g_down = picked_trellis([256, 8, 1024, 8192], true, true, 0);
    let down_auto = ptr_steps(&sm120, &g_down, "trellis_k2_mul1", 1, Compute::Bf16, "");
    assert_eq!(
        (down_auto.len(), entry_of(&down_auto[0]).as_str()),
        (1, "ptr_k2_mul1_t")
    );
}

#[test]
fn picked_k2_smem_lower() {
    let plat = cuda_platform();
    let dims = DIMS.map(|d| d as u64);
    let g_t = picked_trellis(dims, true, true, 0);
    let g_u = picked_trellis(dims, false, true, 0);
    let pre_step = |g, form, rows, specs| {
        let dev = dev_with(plat.clone(), form, false, specs)
            .with_compute(Compute::Bf16)
            .favoring("picked_trellis_prefill");
        let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
        plan.steps
            .into_iter()
            .find(|s| s.rule == "picked_trellis_prefill" && s.kernel.name().contains("picked_pre"))
            .unwrap()
    };
    for (g, form, rows, specs, want_entry, want_smem) in [
        (
            &g_t,
            "trellis_k2_mul1",
            48,
            "",
            "ptr_pre8_k2_mul1_t",
            21_248,
        ),
        (
            &g_t,
            "trellis_k2_mul1",
            256,
            "",
            "ptr_pre16_k2_mul1_t",
            34_816,
        ),
        (
            &g_t,
            "trellis_k3_mul1",
            48,
            "",
            "ptr_pre8_k3_mul1_t",
            25_600,
        ),
        (
            &g_t,
            "trellis_k3_mul1",
            256,
            "",
            "ptr_pre16_k3_mul1_t",
            40_960,
        ),
        (
            &g_t,
            "trellis_k2_mul1",
            48,
            "pre_min_blocks=4",
            "ptr_pre8_k2_mul1_t",
            25_600,
        ),
        (
            &g_t,
            "trellis_k2_mul1",
            256,
            "pre_min_blocks=3",
            "ptr_pre16_k2_mul1_t",
            40_960,
        ),
        (&g_u, "trellis_k2_mul1", 48, "", "ptr_pre8_gen", 25_600),
    ] {
        let step = pre_step(g, form, rows, specs);
        assert_eq!(entry_of(&step), want_entry);
        assert_eq!(step.kernel.needs().group_bytes, want_smem, "{want_entry}");
    }
}

#[test]
fn picked_book_prefill_parity() {
    let Some((settings, plat)) = live_cuda() else {
        return;
    };
    if plat.row.as_ref().and_then(|r| r.mxfp8_tile).is_none() {
        return;
    }
    let mut rng = Noise(0x2E11_4B07);
    for (form, tag) in [
        ("trellis_k2_mul1", "k2_mul1"),
        ("trellis_k2_pmul1x", "k2_pmul1x"),
        ("trellis_k4_pmul1x", "k4_pmul1x"),
    ] {
        for (side, post, m, bf16_out) in [
            (1u32, 0u32, 53usize, false),
            (2, 0, 192, false),
            (1, 2, 53, false),
            (2, 1, 64, true),
        ] {
            let spec = (form, tag, side, post, m, bf16_out);
            check_prefill(&plat, &settings, spec, &mut rng);
        }
    }
}

fn check_prefill(
    plat: &Platform,
    settings: &Settings,
    (form, tag, side, post, m, bf16_out): (&str, &str, u32, u32, usize, bool),
    rng: &mut Noise,
) {
    let case = PickedCase {
        side,
        post,
        ..PickedCase::plain(DIMS, form)
    };
    let (graph, fix) = (case.graph(), case.fixture(rng));
    // Skew ids to exercise partial and multi-tile paths.
    let ids: Vec<u32> = (0..m * DIMS[1])
        .map(|i| ((i * 3 + (i / 17)) % DIMS[0]) as u32)
        .collect();
    let args = case.inputs(m, Some(ids), rng);
    let expected = fix.want(&graph, &args);
    let want = if bf16_out {
        BF16_FORM.roundtrip(&expected)
    } else {
        expected
    };
    let mut runs_out = Vec::new();
    for (bm, nt) in [(64, 8), (128, 16)] {
        let yb = if bf16_out { "_yb" } else { "" };
        let want_entry = format!("ptr_pre{nt}_{tag}_t{yb}");
        let dev = dev_with(plat.clone(), form, bf16_out, &format!("pre_bm={bm}"))
            .with_compute(Compute::Bf16)
            .favoring("picked_trellis_prefill");
        let plan = lower(&graph, 0, &[(Rows, m as u64)], &dev).unwrap();
        let pre = plan
            .steps
            .iter()
            .find(|s| s.rule == "picked_trellis_prefill" && s.kernel.name().contains("picked_pre"))
            .unwrap();
        assert_eq!(entry_of(pre), want_entry);
        let got_f = fix.run(plan, settings, &args);
        let cos = cosine_f32(&got_f, &want);
        assert!(
            cos >= 0.995,
            "{tag} prefill side={side} post={post} m={m} bm={bm} bf16={bf16_out}: cos={cos}"
        );
        runs_out.push(got_f);
    }
    assert_eq!(
        max_abs_diff(&runs_out[0], &runs_out[1]),
        0.0,
        "{tag} bm=64 vs bm=128 side={side} post={post} m={m} bf16={bf16_out}"
    );
}
