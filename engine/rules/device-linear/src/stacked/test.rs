use crate::stacked::{
    FastStacked, lanes_source, stacked_needs, stacked_source, stacked_source_for,
};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Op, Pairs, Port, Role, Row, Stage, TensorType, View};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Limits, Pins, Platform, lower};
use tessera_testkit::graphs::push_node;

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
        min_blocks: None,
        rope: None,
        x_bf16: false,
        y_bf16: false,
        o_bf16: false,
        i8g: 0,
        i8g64_bn: 0,
        form: BF16_FORM,
    }
}

#[test]
fn stacked_64_picks_prefill() {
    let lanes = stacked_kernel(2048, 256, 512, false);
    assert!(lanes.lanes_64());
    assert!(lanes.tiled_64());
    assert_eq!(
        stacked_source_for(&lanes).entry(),
        "tessera_stacked_lanes_64"
    );
    assert_eq!(
        stacked_needs(&lanes).group_bytes,
        64 * 18 * 4 * 2 + 64 * 40 * 2
    );

    let wide = stacked_kernel(2048, 512, 192, true);
    assert!(wide.wide_64());
    assert!(wide.tiled_64());
    assert_eq!(stacked_source_for(&wide).entry(), "tessera_stacked_wide_64");

    let decode_lanes = stacked_kernel(1, 256, 512, false);
    assert!(!decode_lanes.tiled_64());
    assert_eq!(
        stacked_source_for(&decode_lanes).entry(),
        "tessera_stacked_lanes_tc"
    );

    let decode_wide = stacked_kernel(1, 512, 192, true);
    assert!(!decode_wide.tiled_64());
    assert_eq!(
        stacked_source_for(&decode_wide).entry(),
        "tessera_stacked_wide"
    );
}

#[test]
fn stacked_source_has_64() {
    assert!(lanes_source().contains("tessera_stacked_lanes_tc("));
    let src = stacked_source();
    assert!(src.contains("tessera_stacked_wide"));
    assert!(src.contains("tessera_stacked_lanes_64"));
    assert!(src.contains("tessera_stacked_wide_64"));
    assert!(src.contains("st_rope_tail"));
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
    let rot_in = push_node(
        &mut g,
        Op::Input { entry: 0, port: 2 },
        vec![],
        rot_ty.clone(),
    );
    let pos_in = push_node(
        &mut g,
        Op::Input { entry: 0, port: 3 },
        vec![],
        pos_ty.clone(),
    );
    for ty in [rot_ty.clone(), pos_ty] {
        g.entries[0].inputs.push(Port {
            role: Role::Logits,
            ty,
        });
    }
    let keys = g.entries[0].outputs[0].node;
    let perm_ty = TensorType::new(vec![Rows.into(), heads.into(), latent.into()], DType::F32);
    let perm = push_node(
        &mut g,
        Op::View(View::Permute(vec![1, 0, 2])),
        vec![keys],
        perm_ty,
    );
    let rope = Op::Row(Row(vec![Stage::Rope {
        theta: 1e4,
        pairs: Pairs::Adjacent,
        turned: None,
    }]));
    let rope = push_node(&mut g, rope, vec![rot_in, pos_in], rot_ty);
    let out_ty = TensorType::new(
        vec![Rows.into(), heads.into(), (512u64 + 64u64).into()],
        DType::F32,
    );
    let joined = push_node(&mut g, Op::View(View::Concat), vec![perm, rope], out_ty);
    g.entries[0].outputs[0].node = joined;

    let plat = |arch: &str, name: &str, units, bandwidth| Platform {
        backend: "cuda".into(),
        arch: arch.into(),
        name: name.into(),
        units,
        bandwidth,
        ..Platform::host(Limits::assumed())
    };
    let i8 = tessera_lower::form::named("int8_g64").unwrap();
    let h100 = plat("sm_90", "NVIDIA H100", 132, 3350e9);
    let rtx = plat("sm_120", "NVIDIA RTX", 188, 1792e9);
    for dev in [
        Device::default().on(h100).pinned(Pins::all(BF16_FORM)),
        Device::default()
            .on(rtx)
            .pinned(Pins::all(i8).activations(BF16_FORM)),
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
