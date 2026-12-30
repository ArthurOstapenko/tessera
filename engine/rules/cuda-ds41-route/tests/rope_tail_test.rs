//! Lowering and CUDA parity tests for `fast_ds41_rope_tail`.

use tessera_cuda_ds41_route as _;
use tessera_cuda_linear as _;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins};
use tessera_lower::{Device, LowerPlatform, Plan, lower};
use tessera_rule_cases::testing::cuda::{cuda_gb10, cuda_runner};
use tessera_rule_cases::testing::rope_tail::{build_inputs, rope_graph};
use tessera_rule_cases::testing::{names, rule_step};
use tessera_run::open;
use tessera_testkit::{Noise, max_abs_diff};

#[test]
fn rope_tail_lowers() {
    let p: LowerPlatform = cuda_gb10("sm_121").into();
    let bf_pins = Pins::default().activations(BF16_FORM).outputs(BF16_FORM);
    let dev = Device::default().on(p.clone()).pinned(bf_pins);
    let (ip, cp) = ("fast_ds41_rope_tail_inplace", "fast_ds41_rope_tail_copy");
    let find_rope = |p: &Plan| rule_step(p, "fast_ds41_rope_tail", None).kernel.name();
    for (heads, inv, shared, sl, want) in [
        (Some(16), false, false, None, ip),
        (Some(16), true, false, None, ip),
        (None, false, false, None, ip),
        (None, false, true, None, cp),
        (Some(16), true, true, None, cp),
        (Some(32), false, false, Some(0), ip),
        (Some(32), false, false, Some(3), ip),
        (None, false, false, Some(3), ip),
        (Some(32), false, true, Some(3), cp),
    ] {
        let g = rope_graph(heads, 448, 64, inv, shared, sl);
        for rows in [1, 8] {
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            assert_eq!(find_rope(&plan), want, "rows={rows} heads={heads:?}");
            let strided = names(&plan).iter().any(|n| n.starts_with("strided"));
            assert!(!strided, "rows={rows} heads={heads:?} sl={sl:?}");
        }
    }
    let mix = Device::default()
        .on(p)
        .pinned(Pins::default().activations(BF16_FORM));
    let g = rope_graph(Some(16), 448, 64, false, false, None);
    assert_eq!(find_rope(&lower(&g, 0, &[(Rows, 8)], &mix).unwrap()), cp);
}

#[test]
fn rope_tail_parity() {
    let Some((settings, plat)) = cuda_runner() else {
        return;
    };
    let mut rng = Noise(0x524F_5045);
    for (heads, inv, shared, bf16, rows, sl) in [
        (Some(16u64), false, false, true, 5usize, None),
        (Some(16), true, false, true, 5, None),
        (Some(16), false, false, false, 7, None),
        (None, false, false, true, 9, None),
        (None, false, true, true, 9, None),
        (Some(32), false, false, true, 3, None),
        (Some(32), false, false, true, 4, Some(3u64)),
        (Some(32), false, true, true, 4, Some(3u64)),
        (None, false, false, true, 4, Some(5u64)),
    ] {
        let (nope, rope) = (if heads == Some(32) { 64 } else { 448 }, 64);
        let io = if bf16 { BF16_FORM } else { F32_FORM };
        let g = rope_graph(heads, nope, rope, inv, shared, sl);
        let dev = Device::default()
            .on(plat.clone())
            .pinned(Pins::default().activations(io).outputs(io));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert!(plan.steps.iter().any(|s| s.rule == "fast_ds41_rope_tail"));
        let ins = build_inputs(&mut rng, heads, (nope, rope, sl), rows, bf16);
        let want = run(&g, &[], 0, &ins).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = open(plan, &settings).unwrap().run(&views).unwrap();
        let tol = if bf16 { 2e-2 } else { 1e-5 };
        for (gv, wv) in got.iter().zip(want.iter()) {
            let err = max_abs_diff(gv.floats().unwrap(), wv.floats().unwrap());
            assert!(err < tol, "heads={heads:?} inv={inv} bf16={bf16} err={err}");
        }
    }
}
