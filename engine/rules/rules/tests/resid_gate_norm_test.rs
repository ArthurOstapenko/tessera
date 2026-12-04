//! Prefill lowering, bounds guards, and CUDA parity for `resid_gate_norm`.

mod resid_gate_common;

use resid_gate_common::*;
use tessera_rules as _;

use tessera_graph::Graph;
use tessera_lower::form::{F32_FORM, FP8_FORM};
use tessera_lower::{Compute, Device, Pins};
use tessera_run_device::testing::host;
use tessera_trace::{EntryKind, Role};

fn check_lowered(g: &Graph, rows: u64, dev: &Device, want: (&str, &str), save_x: bool) {
    check_lowered_grid(g, rows, dev, want, 512, save_x);
}

fn check_declines(g: &Graph, rows: u64, dev: &Device) {
    check_declines_prefix(g, rows, dev, "cuda_rgn_pf_");
}

#[test]
fn pf_lowers_entries() {
    let sm120 = cuda_plat("sm_120a", 128);
    let dev_f32 = Device::default()
        .on(sm120.clone())
        .pinned(Pins::all(F32_FORM));
    let dev_mix = Device::default().on(sm120.clone()).pinned(bf16_all_pins());
    let dev_bf16 = Device::default().on(sm120).pinned(bf16_act_pins());

    for (save_x, post_n, moe_n, post_e, moe_e) in [
        (
            true,
            "cuda_post_resid_gate_norm_save",
            "cuda_norm_add_post_resid_gate_norm_save",
            ("cuda_rgn_pf_t2_post_f32", "cuda_rgn_pf_t2_post_mix"),
            ("cuda_rgn_pf_t2_moe_f32", "cuda_rgn_pf_t2_moe_mix"),
        ),
        (
            false,
            "cuda_post_resid_gate_norm",
            "cuda_norm_add_post_resid_gate_norm",
            ("cuda_rgn_pf_t2_post_ns_f32", "cuda_rgn_pf_t2_post_ns_mix"),
            ("cuda_rgn_pf_t2_moe_ns_f32", "cuda_rgn_pf_t2_moe_ns_mix"),
        ),
    ] {
        let gp = post_graph(64, 8192, 1e-12, save_x, false);
        let gm = moe_graph(64, 8192, false, save_x, false);
        check_lowered(&gp, 16, &dev_f32, (post_n, post_e.0), save_x);
        check_lowered(&gp, 16, &dev_mix, (post_n, post_e.1), save_x);
        check_lowered(&gm, 16, &dev_f32, (moe_n, moe_e.0), save_x);
        check_lowered(&gm, 16, &dev_mix, (moe_n, moe_e.1), save_x);
    }

    let ga = add_graph(64, 8192, true);
    check_lowered(
        &ga,
        16,
        &dev_f32,
        (
            "cuda_add_post_resid_gate_norm_save",
            "cuda_rgn_pf_t2_add_f32",
        ),
        true,
    );
    check_lowered(
        &ga,
        16,
        &dev_mix,
        (
            "cuda_add_post_resid_gate_norm_save",
            "cuda_rgn_pf_t2_add_mix",
        ),
        true,
    );

    // BF16-act + F32-weight fast path across t1 and t2.
    for (width, is_moe, save_x, name, entry) in [
        (
            4096usize,
            true,
            true,
            "cuda_norm_add_post_resid_gate_norm_save",
            "cuda_rgn_pf_t1_moe_bf16",
        ),
        (
            4096,
            false,
            true,
            "cuda_post_resid_gate_norm_save",
            "cuda_rgn_pf_t1_post_bf16",
        ),
        (
            8192,
            true,
            true,
            "cuda_norm_add_post_resid_gate_norm_save",
            "cuda_rgn_pf_t2_moe_bf16",
        ),
        (
            8192,
            false,
            true,
            "cuda_post_resid_gate_norm_save",
            "cuda_rgn_pf_t2_post_bf16",
        ),
        (
            8192,
            true,
            false,
            "cuda_norm_add_post_resid_gate_norm",
            "cuda_rgn_pf_t2_moe_ns_bf16",
        ),
        (
            8192,
            false,
            false,
            "cuda_post_resid_gate_norm",
            "cuda_rgn_pf_t2_post_ns_bf16",
        ),
    ] {
        let g = if is_moe {
            moe_weighted(64, width, save_x)
        } else {
            post_weighted(64, width, save_x)
        };
        check_lowered(&g, 16, &dev_bf16, (name, entry), save_x);
    }
}

#[test]
fn pf_low_capacity_safety() {
    // 1-SM sm_75 lowers with zero scratch or counters.
    let one_sm = cuda_plat("sm_75", 1);
    let dev_1sm = Device::default().on(one_sm).pinned(Pins::all(F32_FORM));
    let gp = post_graph(64, 8192, 1e-6, true, false);
    check_lowered(
        &gp,
        16,
        &dev_1sm,
        ("cuda_post_resid_gate_norm_save", "cuda_rgn_pf_t2_post_f32"),
        true,
    );

    // Low thread or shared-memory limits decline cleanly.
    check_low_limits(&gp, 16, 256, 64, "cuda_rgn_pf_");
}

#[test]
fn pf_declines_guards() {
    let sm120 = cuda_plat("sm_120a", 128);
    let g_ok = post_graph(64, 8192, 1e-6, true, false);
    check_declines(&g_ok, 8, &Device::default().on(sm120.clone()));
    let g_many = post_graph(2048, 8192, 1e-6, true, false);
    check_declines(&g_many, 1025, &Device::default().on(sm120.clone()));
    check_declines(&g_ok, 16, &Device::guess(&host()));
    check_declines(
        &g_ok,
        16,
        &Device::default()
            .on(sm120.clone())
            .pinned(Pins::all(FP8_FORM).activations(FP8_FORM).outputs(FP8_FORM)),
    );
    let g_wide = post_graph(64, 8200, 1e-6, true, false);
    check_declines(&g_wide, 16, &Device::default().on(sm120.clone()));
    let g_unaligned = post_graph(64, 1020, 1e-6, true, false);
    check_declines(&g_unaligned, 16, &Device::default().on(sm120.clone()));
    let mut rocm = cuda_plat("gfx942", 64);
    rocm.backend = "rocm".into();
    check_declines(&g_ok, 16, &Device::default().on(rocm));
}

#[test]
fn pf_declines_zero_shape() {
    check_zero_shape("cuda_resid_gate_norm", 64, 16);
}

#[test]
fn pf_roots_keys() {
    check_roots_keys(cuda_plat("sm_120a", 128), 64, 16);
}

#[test]
fn pf_cuda_parity() {
    for (rows, width, f32_e, mix_e) in [
        (
            9usize,
            4096usize,
            "cuda_rgn_pf_t1_gen_f32",
            "cuda_rgn_pf_t1_gen_mix",
        ),
        (16, 2560, "cuda_rgn_pf_t1_gen_f32", "cuda_rgn_pf_t1_gen_mix"),
        (9, 8192, "cuda_rgn_pf_t2_moe_f32", "cuda_rgn_pf_t2_moe_mix"),
        (32, 6144, "cuda_rgn_pf_t2_moe_f32", "cuda_rgn_pf_t2_moe_mix"),
    ] {
        let gm = moe_graph(64, width, false, true, false);
        let inputs = make_inputs(3, 4, rows, width, 400 + width as u64 + rows as u64);
        run_cuda_case(
            &gm,
            rows,
            &[],
            &inputs,
            Pins::all(F32_FORM),
            Compute::Exact,
            (f32_e, 1e-4),
        );
        run_cuda_case(
            &gm,
            rows,
            &[],
            &inputs,
            bf16_all_pins(),
            Compute::Bf16,
            (mix_e, 3e-2),
        );
    }

    // Swapped add + no-save + add-only + unweighted generic paths.
    let gm_ns = moe_graph(64, 8192, true, false, false);
    let in_m = make_inputs(3, 4, 16, 8192, 501);
    run_cuda_case(
        &gm_ns,
        16,
        &[],
        &in_m,
        Pins::all(F32_FORM),
        Compute::Exact,
        ("cuda_rgn_pf_t2_moe_ns_f32", 1e-4),
    );

    let ga = add_graph(64, 8192, true);
    let in_a = make_inputs(3, 3, 16, 8192, 502);
    run_cuda_case(
        &ga,
        16,
        &[],
        &in_a,
        bf16_all_pins(),
        Compute::Bf16,
        ("cuda_rgn_pf_t2_add_mix", 3e-2),
    );

    let m = model_of(64, 8192);
    let [br, r, g] = m.entry(EntryKind::Forward, [row_port(), row_port(), vec_port()]);
    let h = trace_gate(&br, &r, &g).rms(1e-6);
    let gg = m.finish([(Role::Logits, &h)]);
    let in_g = make_inputs(2, 1, 16, 8192, 503);
    run_cuda_case(
        &gg,
        16,
        &[],
        &in_g,
        bf16_all_pins(),
        Compute::Bf16,
        ("cuda_rgn_pf_t2_gen_mix", 3e-2),
    );
}

#[test]
fn pf_cuda_bf16_fastpath() {
    for (rows, width, is_moe, save_x, want_entry) in [
        (9usize, 4096usize, true, true, "cuda_rgn_pf_t1_moe_bf16"),
        (16, 4096, false, true, "cuda_rgn_pf_t1_post_bf16"),
        (9, 8192, true, true, "cuda_rgn_pf_t2_moe_bf16"),
        (64, 8192, false, true, "cuda_rgn_pf_t2_post_bf16"),
        (16, 8192, true, false, "cuda_rgn_pf_t2_moe_ns_bf16"),
        (16, 8192, false, false, "cuda_rgn_pf_t2_post_ns_bf16"),
    ] {
        let g = if is_moe {
            moe_weighted(64, width, save_x)
        } else {
            post_weighted(64, width, save_x)
        };
        let n_acts = if is_moe { 3 } else { 2 };
        let n_wts = if is_moe { 4 } else { 3 };
        let wts = make_inputs(0, n_wts, 1, width, 600 + width as u64);
        let acts = make_inputs(n_acts, 0, rows, width, 700 + rows as u64);
        run_cuda_case(
            &g,
            rows,
            &wts,
            &acts,
            bf16_act_pins(),
            Compute::Bf16,
            (want_entry, 3e-2),
        );
    }
}

#[test]
fn pf_knobs_override() {
    use tessera_graph::DimName::Rows;
    use tessera_lower::{Source, lower};

    let sm120 = cuda_plat("sm_120a", 128);
    let base = Device::default().on(sm120.clone()).pinned(bf16_act_pins());
    let g = post_weighted(2048, 8192, true);
    let find_pf = |plan: &tessera_lower::Plan| -> Option<(&'static str, String, u64)> {
        plan.steps.iter().find_map(|s| match s.kernel.source() {
            Source::Fixed { text, entry, .. } if entry.starts_with("cuda_rgn_pf_") => Some((
                entry,
                text[tessera_device::Backend::Cuda]
                    .lines()
                    .take_while(|l| l.starts_with("#define "))
                    .collect::<Vec<_>>()
                    .join("\n"),
                s.kernel.load_key().unwrap(),
            )),
            _ => None,
        })
    };

    // Default keeps the base source and row bounds.
    let (e_def, def_src, def_key) =
        find_pf(&lower(&g, 0, &[(Rows, 16)], &base).unwrap()).expect("pf at rows=16");
    assert_eq!(e_def, "cuda_rgn_pf_t2_post_bf16");
    assert!(!def_src.starts_with("#define RGN_PF_"));
    assert!(find_pf(&lower(&g, 0, &[(Rows, 4)], &base).unwrap()).is_none());
    assert!(find_pf(&lower(&g, 0, &[(Rows, 1536)], &base).unwrap()).is_none());

    // Override `min_rows` and `max_rows` bounds.
    let mut dev_lo = base.clone();
    dev_lo
        .knobs
        .parse("cuda_resid_gate_small:max_rows=2")
        .unwrap();
    dev_lo
        .knobs
        .parse("cuda_resid_gate_norm:min_rows=4")
        .unwrap();
    assert!(find_pf(&lower(&g, 0, &[(Rows, 4)], &dev_lo).unwrap()).is_some());

    let mut dev_hi = base.clone();
    dev_hi
        .knobs
        .parse("cuda_resid_gate_norm:max_rows=2048")
        .unwrap();
    assert!(find_pf(&lower(&g, 0, &[(Rows, 1536)], &dev_hi).unwrap()).is_some());

    // min_blocks=2 emits #define RGN_PF_MIN_BLOCKS 2 and changes load_key.
    let mut dev_mb = base.clone();
    dev_mb
        .knobs
        .parse("cuda_resid_gate_norm:min_blocks=2")
        .unwrap();
    let (_, mb_src, mb_key) = find_pf(&lower(&g, 0, &[(Rows, 16)], &dev_mb).unwrap()).unwrap();
    assert!(mb_src.contains("#define RGN_PF_MIN_BLOCKS 2"));
    assert_ne!(mb_key, def_key);

    // Generic t2_gen_mix keeps default RGN_PF_GEN_MIN_BLOCKS=1 (zero spills) without extra defines.
    let m = model_of(64, 8192);
    let [br, r, gate] = m.entry(EntryKind::Forward, [row_port(), row_port(), vec_port()]);
    let h = trace_gate(&br, &r, &gate).rms(1e-6);
    let gg = m.finish([(Role::Logits, &h)]);
    let base_mix = Device::default().on(sm120).pinned(bf16_all_pins());
    let mut dev_gen_mb = base_mix.clone();
    dev_gen_mb
        .knobs
        .parse("cuda_resid_gate_norm:min_blocks=2")
        .unwrap();
    let (e0, s0, _k0) = find_pf(&lower(&gg, 0, &[(Rows, 16)], &base_mix).unwrap()).unwrap();
    let (e1, s1, _k1) = find_pf(&lower(&gg, 0, &[(Rows, 16)], &dev_gen_mb).unwrap()).unwrap();
    assert_eq!(e0, "cuda_rgn_pf_t2_gen_mix");
    assert_eq!(e1, "cuda_rgn_pf_t2_gen_mix");
    assert!(!s0.starts_with("#define RGN_PF_"));
    assert!(!s1.starts_with("#define RGN_PF_"));
    assert!(!s1.contains("RGN_PF_MIN_BLOCKS"));
}
