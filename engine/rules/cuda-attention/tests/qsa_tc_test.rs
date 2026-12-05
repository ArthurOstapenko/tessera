//! CUDA QSA BF16 Tensor-Core selection and parity tests.

use tessera_attention as _;
use tessera_cuda_attention as _;

mod common;

use tessera_device::Backend;
use tessera_graph::DimName::{self, Context, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, EntryKind, Graph, PathSeg, Port, Qsa, Role, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, FP8_FORM};
use tessera_lower::{Compute, Device, Pins, kept, lower};
use tessera_run::{open, overrides::entry};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill};
use tessera_trace::Model;

const H: DimName = DimName::named("IndexHeads");
const D: DimName = DimName::named("IndexDim");

fn ragged_qsa(seqs: u64, ctx: u64, rows: u64, budget: u32) -> Graph {
    ragged_qsa_scaled(seqs, ctx, rows, budget, 1)
}

fn ragged_qsa_scaled(seqs: u64, ctx: u64, rows: u64, budget: u32, scale: u64) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(H, 4),
        Dim::fixed(D, 128),
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, rows),
    ]);
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([D], DType::F32),
    );
    let r = if scale == 1 {
        DimExpr::from(Rows)
    } else {
        DimExpr::Mul(Box::new(Rows.into()), Box::new(scale.into()))
    };
    let pt = |role, ty| Port { role, ty };
    let ins = m.entry_many(
        EntryKind::Step,
        &[
            pt(
                Role::Tokens,
                TensorType::new(vec![r.clone(), H.into(), D.into()], DType::F32),
            ),
            pt(
                Role::Tokens,
                TensorType::new(vec![r.clone(), D.into()], DType::F32),
            ),
            pt(Role::Slots, TensorType::new(vec![r.clone()], DType::U32)),
            pt(Role::Positions, TensorType::new(vec![r], DType::U32)),
        ],
    );
    let kept_k = m.kept(TensorType::new([Seqs, Context, D], DType::F32));
    let by = [&ins[2], &ins[3]];
    let all_k = ins[1].append(&kept_k, by);
    let cfg = Qsa {
        compress: 4,
        budget,
        rotary: 64,
        theta: 10_000.0,
        eps: 1e-6,
        ragged: true,
        mrope: None,
        block_cache: None,
    };
    let out = m.qsa_rows_mrope(cfg, [&ins[0], &all_k, &kn], by, None);
    m.finish([(Role::Keys, &out)])
}

#[test]
fn qsa_tc_selection() {
    let (g, pins) = (
        ragged_qsa(2, 2048, 2048, 64),
        Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM),
    );
    for rows in [1u64, 64, 2048] {
        let sz = [(Seqs, 2), (Context, 2048), (Rows, rows)];
        for arch in ["sm_75", "sm_80", "sm_90", "sm_120", "sm_121"] {
            let ex = common::cuda_dev(arch, Compute::Exact).pinned(pins.clone());
            let pick = |d: &Device| {
                let p = lower(&g, 0, &sz, d).unwrap();
                entry(
                    &p.steps
                        .iter()
                        .find(|s| s.kernel.name() == "fast_qsa_batch")
                        .unwrap()
                        .kernel
                        .source(),
                )
                .to_string()
            };
            assert_eq!(pick(&ex), "tessera_qsa_batch_v2");
            assert_eq!(
                pick(&ex.with_compute(Compute::Bf16)),
                if arch == "sm_75" {
                    "tessera_qsa_batch_v2"
                } else {
                    "tessera_qsa_batch_tc_v2"
                }
            );
        }
    }
}

#[test]
fn qsa_tc_parity() {
    let (sz, g, mut n) = (
        [(Seqs, 2), (Context, 64), (Rows, 32)],
        ragged_qsa(2, 64, 32, 12),
        Noise(919),
    );
    let w = fill(&g, &TensorType::new([D], DType::F32), &sz, &mut n).unwrap();
    let mk = |p0: usize, n: &mut Noise| {
        let ps: Vec<_> = (p0..p0 + 16)
            .flat_map(|p| [(0u32, p as u32), (1, p as u32)])
            .collect();
        let rd = [(Rows, 32)];
        vec![
            fill(&g, &TensorType::new([Rows, H, D], DType::F32), &rd, n).unwrap(),
            fill(&g, &TensorType::new([Rows, D], DType::F32), &rd, n).unwrap(),
            Tensor::u32(vec![32], ps.iter().map(|p| p.0).collect()),
            Tensor::u32(vec![32], ps.iter().map(|p| p.1).collect()),
        ]
    };
    let chunks = [mk(0, &mut n), mk(16, &mut n), mk(32, &mut n)];
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM);
    for cfg in runs() {
        if cfg.gpu() != Some(Backend::Cuda) || Device::guess(&cfg).platform.bf16_tile().is_none() {
            continue;
        }
        let mut de = Device::guess(&cfg).pinned(pins.clone());
        de.kept = &kept::PAGED16;
        let (pe, pt) = (
            lower(&g, 0, &sz, &de).unwrap(),
            lower(&g, 0, &sz, &de.clone().with_compute(Compute::Bf16)).unwrap(),
        );
        let init_pages = |r: &mut dyn tessera_run::Run, pl: &tessera_lower::Plan| {
            for slot in [pl.table, pl.index_table].into_iter().flatten() {
                let pages: Vec<u8> = (0..slot.len as u32).flat_map(u32::to_le_bytes).collect();
                r.held_mut().upload(slot, &pages).unwrap();
            }
        };
        let (mut re, mut rt) = (
            open(pe.clone(), &cfg).unwrap(),
            open(pt.clone(), &cfg).unwrap(),
        );
        init_pages(re.as_mut(), &pe);
        init_pages(rt.as_mut(), &pt);
        re.load(0, w.view()).unwrap();
        rt.load(0, w.view()).unwrap();
        for (ci, ch) in chunks.iter().enumerate() {
            let vs: Vec<_> = ch.iter().map(Tensor::view).collect();
            let (ge, gt) = (
                re.run(&vs).unwrap()[0].indices().unwrap(),
                rt.run(&vs).unwrap()[0].indices().unwrap(),
            );
            let bad = gt
                .as_chunks::<15>()
                .0
                .iter()
                .zip(ge.as_chunks::<15>().0.iter())
                .filter(|(a, b)| a != b)
                .count();
            assert!(bad <= 2, "chunk {ci}: {bad} rows differed");
        }
    }
}

#[test]
fn qsa_tc_knob() {
    assert!(tessera_lower::knob_faults().is_empty());
    let bare = tessera_lower::module::bare_bounds(include_str!("../src/qsa.cu"), Backend::Cuda);
    assert_eq!(bare, 0);
    let g = ragged_qsa(2, 2048, 2048, 64);
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM);
    let sz = [(Seqs, 2), (Context, 2048), (Rows, 64)];
    let tc_def = common::cuda_dev("sm_121", Compute::Bf16).pinned(pins.clone());
    let ex_def = common::cuda_dev("sm_121", Compute::Exact).pinned(pins);
    common::assert_min_blocks_knob(
        &g,
        &sz,
        &tc_def,
        ("fast_qsa_batch", &["fast_qsa_keys"]),
        "fast_qsa:tc_min_blocks=5",
        &[],
        ("QSA_TC_MIN_BLOCKS", 5),
    );
    check_qsa_extra_knobs(&g, &sz, &tc_def, &ex_def);
}

fn check_qsa_extra_knobs(g: &Graph, sz: &[(DimName, u64)], tc_def: &Device, ex_def: &Device) {
    let mut ex = ex_def.clone();
    ex.knobs.parse("fast_qsa:tc_min_blocks=5").unwrap();
    let p_ex = lower(g, 0, sz, &ex).unwrap();
    assert!(
        !common::cuda_text(common::step_named(&p_ex, "fast_qsa_batch"))
            .starts_with("#define QSA_TC_MIN_BLOCKS")
    );
    // Plan Rows=32 drives `rows=` scoping (not 64).
    let (g2, sz2) = (
        ragged_qsa_scaled(2, 2048, 1024, 64, 2),
        [(Seqs, 2), (Context, 2048), (Rows, 32)],
    );
    common::assert_rows_scope(
        &g2,
        &sz2,
        tc_def,
        "fast_qsa_batch",
        &["fast_qsa:tc_min_blocks=5"],
        "#define QSA_TC_MIN_BLOCKS 5\n",
        32,
    );
    common::assert_min_blocks_knob(
        g,
        sz,
        tc_def,
        ("fast_qsa_keys", &["fast_qsa_batch"]),
        "fast_qsa:keys_min_blocks=12",
        &["fast_qsa:keys_min_blocks=0", "fast_qsa:keys_min_blocks=13"],
        ("QSA_KEY_MIN_BLOCKS", 12),
    );
    let mut tc_b = tc_def.clone();
    tc_b.knobs.parse("fast_qsa:min_blocks=4").unwrap();
    let p_tc_b = lower(g, 0, sz, &tc_b).unwrap();
    assert!(
        !common::cuda_text(common::step_named(&p_tc_b, "fast_qsa_batch"))
            .starts_with("#define QSA_BATCH_MIN_BLOCKS")
    );

    let mut g_inc = g.clone();
    g_inc.kept.push(TensorType::new(
        vec![Seqs.into(), Context.into(), DimExpr::Const(128 / 4)],
        DType::F32,
    ));
    for n in &mut g_inc.nodes {
        if let tessera_graph::Op::Qsa(ref mut q) = n.op {
            q.block_cache = Some(1);
        }
    }
    common::assert_min_blocks_knob(
        &g_inc,
        sz,
        tc_def,
        ("fast_qsa_keys_inc", &["fast_qsa_batch"]),
        "fast_qsa:keys_min_blocks=12",
        &[],
        ("QSA_KEY_MIN_BLOCKS", 12),
    );
    common::assert_min_blocks_knob(
        g,
        sz,
        ex_def,
        ("fast_qsa_batch", &["fast_qsa_keys"]),
        "fast_qsa:min_blocks=4",
        &["fast_qsa:min_blocks=0", "fast_qsa:min_blocks=5"],
        ("QSA_BATCH_MIN_BLOCKS", 4),
    );
    common::assert_rows_scope(
        &g2,
        &sz2,
        ex_def,
        "fast_qsa_keys",
        &["fast_qsa:keys_min_blocks=12"],
        "#define QSA_KEY_MIN_BLOCKS 12\n",
        32,
    );
    common::assert_rows_scope(
        &g2,
        &sz2,
        ex_def,
        "fast_qsa_batch",
        &["fast_qsa:min_blocks=4"],
        "#define QSA_BATCH_MIN_BLOCKS 4\n",
        32,
    );
}
