//! Launch-bound knob and bare-bounds tests for `fast_delta`.

use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_cuda_rocm_attention as _;

mod common;

use tessera_device::Backend;
use tessera_graph::DimName::{HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, EntryKind, Graph, Port, Role, TensorType};
use tessera_lower::{Compute, Device, Plan, Source, Step, lower};
use tessera_trace::Model;

fn fast_delta_graph(scale: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 256),
        Dim::fixed(Seqs, 2),
        Dim::fixed(Heads, 4),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, 128),
        Dim::fixed(Hidden, 128),
    ]);
    let r = if scale == 1 {
        DimExpr::from(Rows)
    } else {
        DimExpr::Mul(Box::new(Rows.into()), Box::new(scale.into()))
    };
    let tok = |shape| Port {
        role: Role::Tokens,
        ty: TensorType::new(shape, DType::F32),
    };
    let idx = |role| Port {
        role,
        ty: TensorType::new(vec![r.clone()], DType::U32),
    };
    let inputs = m.entry(
        EntryKind::Step,
        [
            tok(vec![r.clone(), KvHeads.into(), HeadDim.into()]),
            tok(vec![r.clone(), KvHeads.into(), HeadDim.into()]),
            tok(vec![r.clone(), Heads.into(), Hidden.into()]),
            tok(vec![r.clone(), Heads.into(), HeadDim.into()]),
            tok(vec![r.clone(), Heads.into()]),
            idx(Role::Slots),
            idx(Role::Positions),
        ],
    );
    let kept = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let out = m.delta_rows(
        1.0 / 128.0_f32.sqrt(),
        &kept,
        [&inputs[0], &inputs[1], &inputs[2]],
        [&inputs[3], &inputs[4]],
        [&inputs[5], &inputs[6]],
    );
    m.finish([(Role::Logits, &out)])
}

fn source_text(src: Source) -> &'static str {
    match src {
        Source::Fixed { text, .. } => text[Backend::Cuda],
        Source::Made(_) => "",
    }
}

fn step_named<'a>(p: &'a Plan, name: &str) -> &'a Step {
    p.steps
        .iter()
        .find(|s| s.kernel.name() == name)
        .unwrap_or_else(|| panic!("missing {name}"))
}

#[test]
fn fast_delta_wy_knob() {
    assert_eq!(
        tessera_lower::module::bare_bounds(include_str!("../src/fast_delta.cu"), Backend::Cuda),
        0
    );
    assert!(tessera_lower::knob_faults().is_empty());

    let g = fast_delta_graph(1);
    let dev = Device::default()
        .on(common::test_platform("cuda", "sm_121", 96 * 1024))
        .with_compute(Compute::Bf16);

    // WY path emits `FAST_DELTA_WY_BLK` only on override.
    let p_def = lower(&g, 0, &[(Rows, 64)], &dev).unwrap();
    let prep_def = step_named(&p_def, "fast_delta_prep");
    let rec_def = step_named(&p_def, "fast_delta_rec");
    assert!(!source_text(prep_def.kernel.source()).starts_with("#define FAST_DELTA_WY_BLK"));
    assert!(!source_text(rec_def.kernel.source()).starts_with("#define FAST_DELTA_WY_BLK"));
    let prep_key_def = prep_def.kernel.load_key().unwrap();
    let rec_key_def = rec_def.kernel.load_key().unwrap();

    let mut dev_ovr = dev.clone();
    dev_ovr
        .knobs
        .parse("fast_delta_rows:wy_min_blocks=4")
        .unwrap();
    let p_ovr = lower(&g, 0, &[(Rows, 64)], &dev_ovr).unwrap();
    let prep_ovr = step_named(&p_ovr, "fast_delta_prep");
    let rec_ovr = step_named(&p_ovr, "fast_delta_rec");
    assert!(source_text(prep_ovr.kernel.source()).starts_with("#define FAST_DELTA_WY_BLK 4\n"));
    assert!(source_text(rec_ovr.kernel.source()).starts_with("#define FAST_DELTA_WY_BLK 4\n"));
    assert_ne!(prep_key_def, prep_ovr.kernel.load_key().unwrap());
    assert_ne!(rec_key_def, rec_ovr.kernel.load_key().unwrap());

    // Decode path ignores `wy_min_blocks`.
    let dec_def = lower(&g, 0, &[(Rows, 4)], &dev).unwrap();
    let dec_ovr = lower(&g, 0, &[(Rows, 4)], &dev_ovr).unwrap();
    let d_def = step_named(&dec_def, "fast_delta_rows");
    let d_ovr = step_named(&dec_ovr, "fast_delta_rows");
    assert!(!source_text(d_ovr.kernel.source()).starts_with("#define FAST_DELTA_WY_BLK"));
    assert_eq!(d_def.kernel.load_key(), d_ovr.kernel.load_key());

    // Plan Rows=32 drives `rows=` scoping (not 64).
    let g2 = fast_delta_graph(2);
    for (scope, hit) in [(32, true), (64, false)] {
        let mut d = dev.clone();
        d.knobs
            .parse(&format!(
                "fast_delta_rows:wy_min_blocks=4,rows={scope}..{scope}"
            ))
            .unwrap();
        let p = lower(&g2, 0, &[(Rows, 32)], &d).unwrap();
        let prep = step_named(&p, "fast_delta_prep");
        assert_eq!(
            source_text(prep.kernel.source()).starts_with("#define FAST_DELTA_WY_BLK 4\n"),
            hit
        );
    }
}
