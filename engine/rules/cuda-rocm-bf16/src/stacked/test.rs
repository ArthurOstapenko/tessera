use crate::stacked::{
    FastStacked, lanes_source, stacked_needs, stacked_source, stacked_source_for,
};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Op, Pairs, Row, Stage, TensorType, View};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Limits, Pins, Platform, lower};
use tessera_rule_cases::testing::logits;
use tessera_testkit::graphs::push_node;
fn cuda_chip(arch: &str, name: &str, units: usize, bw: f64, limits: Limits) -> Platform {
    Platform {
        backend: "cuda".into(),
        arch: arch.into(),
        name: name.into(),
        units,
        bandwidth: bw,
        ..Platform::host(limits)
    }
}
fn stacked_kernel(rows: usize, n: usize, k: usize, wide: bool) -> FastStacked {
    FastStacked {
        len: 16 * rows * n,
        batches: 16,
        rows,
        n,
        k,
        block: n * k,
        first: 0,
        step: if wide { n } else { k },
        x_stride: [rows * k, k],
        o_stride: [rows * n, n],
        wide,
        tiled64_min_rows: 32,
        lanes16_min_rows: 5,
        wide512: false,
        min_blocks: None,
        rope: None,
        x_bf16: false,
        y_bf16: false,
        o_bf16: false,
        i8g: 0,
        i8g64_bn: 0,
        exact_i8: false,
        form: BF16_FORM,
    }
}
#[test]
fn stacked_64_picks_prefill() {
    assert!(lanes_source().contains("tessera_stacked_lanes_tc("));
    assert!(stacked_source().contains("st_rope_tail"));
    for (rows, n, k, wide, want) in [
        (2048, 256, 512, false, "tessera_stacked_lanes_64"),
        (2048, 512, 192, true, "tessera_stacked_wide_64"),
        (1, 256, 512, false, "tessera_stacked_lanes_tc"),
        (1, 512, 192, true, "tessera_stacked_wide"),
    ] {
        let s = stacked_kernel(rows, n, k, wide);
        assert_eq!(stacked_source_for(&s).entry(), want);
    }
    let lanes = stacked_kernel(2048, 256, 512, false);
    assert_eq!(stacked_needs(&lanes).group_bytes, 64 * 18 * 8 + 64 * 80);
}
#[test]
fn stacked_fuses_join_rope() {
    let mut g = tessera_testkit::graphs::blocks(&[Dim::bounded(Rows, 256)], [16, 128, 512]);
    let dim = |name: &str| {
        g.dims
            .iter()
            .find(|d| d.name.as_str() == name)
            .unwrap()
            .name
    };
    let (heads, latent) = (dim("Heads"), dim("Latent"));
    let rot_ty = TensorType::new(vec![Rows.into(), heads.into(), 64u64.into()], DType::F32);
    let pos_ty = TensorType::new(vec![Rows.into()], DType::U32);
    let mut ins = Vec::new();
    for (port, ty) in [(2, rot_ty.clone()), (3, pos_ty)] {
        let input = Op::Input { entry: 0, port };
        ins.push(push_node(&mut g, input, vec![], ty.clone()));
        g.entries[0].inputs.push(logits(ty));
    }
    let keys = g.entries[0].outputs[0].node;
    let perm_ty = TensorType::new(vec![Rows.into(), heads.into(), latent.into()], DType::F32);
    let pv = Op::View(View::Permute(vec![1, 0, 2]));
    let perm = push_node(&mut g, pv, vec![keys], perm_ty);
    let rope = Op::Row(Row(vec![Stage::Rope {
        theta: 1e4,
        pairs: Pairs::Adjacent,
        turned: None,
    }]));
    let rope = push_node(&mut g, rope, ins, rot_ty);
    let out_dims = vec![Rows.into(), heads.into(), (512u64 + 64u64).into()];
    let out_ty = TensorType::new(out_dims, DType::F32);
    let joined = push_node(&mut g, Op::View(View::Concat), vec![perm, rope], out_ty);
    g.entries[0].outputs[0].node = joined;
    let i8 = tessera_lower::form::named("int8_g64").unwrap();
    let h100 = cuda_chip("sm_90", "NVIDIA H100", 132, 3350e9, Limits::assumed());
    let rtx = cuda_chip("sm_120", "NVIDIA RTX", 188, 1792e9, Limits::assumed());
    let i8_pins = Pins::all(i8).activations(BF16_FORM);
    for dev in [
        Device::default().on(h100).pinned(Pins::all(BF16_FORM)),
        Device::default()
            .on(rtx)
            .pinned(i8_pins)
            .with_compute(Compute::Bf16),
    ] {
        for (rows, want) in [
            (1u64, "tessera_stacked_wide"),
            (64, "tessera_stacked_wide_64"),
        ] {
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(!names.contains(&"join_rope"), "rows={rows} names={names:?}");
            let fused = plan
                .steps
                .iter()
                .find(|s| s.kernel.name() == "fast_stacked_wide")
                .unwrap();
            assert_eq!(fused.reads.len(), 4);
            assert_eq!(fused.kernel.source().entry(), want);
        }
    }
}
#[test]
fn sm121_tiled64_thresholds() {
    let i8 = tessera_lower::form::named("int8_g64").unwrap();
    let dev = |arch: &str, f| {
        let mut p = Platform::host(Limits::assumed());
        (p.backend, p.arch, p.units, p.bandwidth) = ("cuda".into(), arch.into(), 48, 273e9);
        Device::default()
            .on(p)
            .pinned(Pins::all(f).activations(BF16_FORM))
            .with_compute(Compute::Bf16)
    };
    let mut g_w = tessera_testkit::graphs::blocks(&[Dim::bounded(Rows, 64)], [16, 192, 512]);
    let mut g_w64 = tessera_testkit::graphs::blocks(&[Dim::bounded(Rows, 64)], [64, 192, 512]);
    let mut g_l = tessera_testkit::graphs::blocks(&[Dim::bounded(Rows, 64)], [16, 256, 256]);
    let m = g_l.entries[0].outputs[0].node.0 as usize;
    g_l.nodes[m].args[1] = g_l.nodes[g_l.nodes[m].args[1].0 as usize].args[0];
    for g in [&mut g_w, &mut g_w64, &mut g_l] {
        g.entries[0].inputs[0].ty.dtype = DType::Bf16;
        let x = g.nodes[g.entries[0].outputs[0].node.0 as usize].args[0].0 as usize;
        g.nodes[x].ty.dtype = DType::Bf16;
    }
    let (g1, rtx) = (dev("sm_121", i8), dev("sm_120", i8));
    let gbf = dev("sm_121", BF16_FORM);
    let cases = [
        (&g_l, &g1, 4, "tessera_stacked_lanes_r4"),
        (&g_l, &g1, 5, "tessera_stacked_lanes_64"),
        (&g_l, &rtx, 8, "tessera_stacked_lanes_16"),
        (&g_l, &gbf, 8, "tessera_stacked_lanes_tc"),
        (&g_w, &g1, 8, "tessera_stacked_wide"),
        (&g_w, &g1, 12, "tessera_stacked_wide_64"),
        (&g_w, &rtx, 12, "tessera_stacked_wide"),
        (&g_w, &gbf, 12, "tessera_stacked_wide"),
        (&g_w64, &g1, 1, "tessera_stacked_wide_i8_r1"),
        (&g_w64, &g1, 4, "tessera_stacked_wide_i8_r4"),
        (&g_w64, &g1, 8, "tessera_stacked_wide_i8_r8"),
        (&g_w64, &rtx, 1, "tessera_stacked_wide"),
        (&g_w64, &gbf, 1, "tessera_stacked_wide"),
    ];
    for (g, d, r, want) in cases {
        let p = lower(g, 0, &[(Rows, r)], d).unwrap();
        let s = p
            .steps
            .iter()
            .find(|s| s.kernel.name().starts_with("fast_stacked"))
            .unwrap();
        assert_eq!(s.kernel.source().entry(), want, "rows={r}");
    }
}
