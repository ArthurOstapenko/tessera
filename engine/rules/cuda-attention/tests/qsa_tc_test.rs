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

use tessera_lower::form::U32_FORM;
use tessera_lower::{
    Arg, ByBackend, Kernel, KernelRef, Launch, Output, Plan, Shape, Slot, Source, Step,
};

#[derive(Clone, Copy, Debug)]
struct QsaTopkProbe(&'static str, &'static str, [usize; 4]);

impl Kernel for QsaTopkProbe {
    fn name(&self) -> &'static str {
        "qsa_topk_probe"
    }
    fn source(&self) -> Source {
        let t = self.0;
        Source::Fixed {
            text: ByBackend::from_fn(move |_| t),
            entry: self.1,
        }
    }
    fn launches(&self, step: &Step) -> Vec<Launch> {
        let ([r, mb, pk, tk], sc, pos) = (self.2, step.read(0), step.read(1));
        let mut args: Vec<Arg> = [0, 0, 0, 1, 1]
            .map(|i| step.read(i))
            .into_iter()
            .chain([step.out(), sc.clone(), sc])
            .collect();
        args.extend(
            [
                1,
                0,
                r,
                r,
                1,
                r,
                mb,
                4,
                128,
                pk,
                tk,
                4,
                1,
                0,
                0,
                0,
                mb * 4,
                0,
            ]
            .map(Arg::count),
        );
        args.push(Arg::value(&0u64));
        let shape = Shape::Grid {
            across: r,
            down: 1,
            threads: 256,
        };
        let _ = pos;
        vec![Launch { args, shape }]
    }
}

fn ref_qsa_topk(scores: &[f32], pos: &[u32], mb: usize, picks: usize, topk: usize) -> Vec<usize> {
    let ord = |v: f32| {
        let (b, mag) = (v.to_bits(), v.to_bits() & 0x7FFF_FFFF);
        match (mag > 0x7F80_0000 || b == 0xFF80_0000, mag == 0, b >> 31) {
            (true, _, _) => 0,
            (_, true, _) => 0x8000_0000,
            (_, _, 1) => !b,
            _ => b ^ 0x8000_0000,
        }
    };
    let mut out = vec![u32::MAX as usize; pos.len() * picks];
    for (row, &p) in pos.iter().enumerate() {
        let dst = &mut out[row * picks..(row + 1) * picks];
        let done = if p == u32::MAX {
            mb
        } else {
            ((p as usize + 1) / 4).min(mb)
        };
        if done <= topk {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = if i <= p as usize {
                    i
                } else {
                    u32::MAX as usize
                };
            }
            continue;
        }
        let sc = &scores[row * mb..(row + 1) * mb];
        let mut ps: Vec<_> = (0..done).map(|g| (ord(sc[g]), g)).collect();
        ps.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let (bt, tl) = (topk * 4, (p.wrapping_add(1) as usize) % 4);
        for (i, d) in dst.iter_mut().enumerate() {
            if i < bt {
                *d = ps[i / 4].1 * 4 + (i % 4);
            } else if i < bt + tl {
                *d = done * 4 + (i - bt);
            }
        }
    }
    out
}

fn make_topk_plan(text: &'static str, entry: &'static str, dims: [usize; 4]) -> Plan {
    let [rows, mb, picks, _] = dims;
    let u32_s = |buffer, len, d, shape| Slot {
        buffer,
        offset: 0,
        len,
        form: U32_FORM,
        dims: d,
        shape,
    };
    let s_sc = Slot::floats(0, rows * mb);
    let s_pos = u32_s(1, rows, 1, [rows as u32, 0, 0, 0]);
    let s_out = u32_s(2, rows * picks, 2, [rows as u32, picks as u32, 0, 0]);
    Plan {
        id: Plan::fresh(),
        buffers: vec![s_sc.bytes(), s_pos.bytes(), s_out.bytes()],
        steps: vec![Step {
            kernel: KernelRef::new(QsaTopkProbe(text, entry, dims)),
            rule: "qsa_topk_probe",
            site: None,
            reads: vec![s_sc, s_pos],
            write: s_out,
            also: Vec::new(),
            covers: Vec::new(),
            zone: 0,
            lane: 0,
            table: None,
            index_table: None,
        }],
        inputs: vec![s_sc, s_pos],
        outputs: vec![Output {
            slot: s_out,
            shape: vec![rows, picks],
        }],
        batch_rows: Some(rows as u64),
        ..Plan::default()
    }
}

type TopkCase = (Vec<f32>, Vec<u32>, usize, usize, &'static str);

fn gen_topk_cases() -> Vec<TopkCase> {
    let mut cases = Vec::new();
    // Spiky and Gaussian rows at 8K, 32K, and 128K contexts.
    for &(mb, label) in &[(2048usize, "8k"), (8192, "32k"), (32768, "128k")] {
        let mut st = 0x9E37_79B9u64 ^ (mb as u64);
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((st >> 40) as f32) / (1u32 << 24) as f32
        };
        let mut sc = vec![0.0f32; 2 * mb];
        for b in 0..mb {
            let boost = if b < 4 || b + 64 >= mb || b % 137 == 0 {
                4.0
            } else {
                0.0
            };
            sc[b] = boost + next() * 2.5;
            sc[mb + b] = (next() + next() + next() - 1.5).max(0.0) * 3.0;
        }
        cases.push((
            sc,
            vec![(mb * 4 - 1) as u32, (mb * 4 - 2) as u32],
            mb,
            512,
            label,
        ));
    }
    // Unaligned stride, edge floats, ties, and low finite count.
    let mb = 2051usize;
    let mut sc = vec![0.0f32; 4 * mb];
    for b in 0..mb {
        sc[b] = [-0.0f32, 0.0f32][b & 1];
        sc[mb + b] = match b % 7 {
            0 => f32::NAN,
            1 => f32::NEG_INFINITY,
            2 if b < 20 => f32::INFINITY,
            3 => -1e-40,
            4 => -(b as f32) * 0.125,
            _ => ((b * 97) % 503) as f32 * 0.01,
        };
        sc[2 * mb + b] = if b < 200 {
            (b as f32) * 0.5
        } else {
            [f32::NAN, f32::NEG_INFINITY][b & 1]
        };
        sc[3 * mb + b] = 1.5;
    }
    let pos = [mb * 4 - 1, mb * 4 - 3, mb * 4 - 2, mb * 4]
        .into_iter()
        .map(|v| v as u32)
        .collect();
    cases.push((sc, pos, mb, 512, "edges_unaligned"));
    // Overflow fallback: 3300 candidates inside one 12-bit bucket.
    let ov: Vec<f32> = (0..4096usize)
        .map(|b| match b {
            0..300 => 4.0 + (b as f32) * 0.001,
            300..3300 => f32::from_bits(0x4000_0000 | (((b * 2654435761) & 0xF_FFFF) as u32)),
            _ => 0.25,
        })
        .collect();
    cases.push((ov, vec![16383], 4096, 512, "overflow_12b"));
    // Boundary block_topk=2048, 3, 1, complete<=topk, and u32::MAX pos.
    let b_sc: Vec<f32> = (0..2500).map(|b| ((b * 131) % 2500) as f32 + 1.0).collect();
    let mut t1 = b_sc[..64].to_vec();
    t1[7] = 1e6;
    cases.push((b_sc[..64].to_vec(), vec![253], 64, 3, "non_pow2_3"));
    cases.push((t1, vec![u32::MAX], 64, 1, "topk1_maxpos"));
    cases.push((b_sc[..16].to_vec(), vec![10], 16, 4, "short_all"));
    cases.push((b_sc, vec![9999], 2500, 2048, "max_topk_2048"));
    cases
}

#[test]
fn qsa_topk_compact_parity() {
    let (g, sz) = (
        ragged_qsa(1, 2048, 8, 64),
        [(Seqs, 1), (Context, 2048), (Rows, 8)],
    );
    let cases = gen_topk_cases();
    for cfg in runs() {
        if cfg.gpu() != Some(Backend::Cuda) {
            continue;
        }
        let dev = Device::guess(&cfg);
        let plan = lower(&g, 0, &sz, &dev).unwrap();
        let Source::Fixed { text, entry } =
            common::step_named(&plan, "fast_qsa_batch").kernel.source()
        else {
            panic!("expected fixed QSA source");
        };
        let entries: &[&str] = if dev.platform.bf16_tile().is_some() {
            &[entry, "tessera_qsa_batch_tc_v2"]
        } else {
            &[entry]
        };
        for (sc, pos, mb, topk, label) in &cases {
            let (rows, picks) = (pos.len(), topk * 4 + 3);
            let want = ref_qsa_topk(sc, pos, *mb, picks, *topk);
            let (t_sc, t_pos) = (
                Tensor::f32(vec![sc.len()], sc.clone()),
                Tensor::u32(vec![rows], pos.clone()),
            );
            for &kn in entries {
                let p = make_topk_plan(text[Backend::Cuda], kn, [rows, *mb, picks, *topk]);
                let got = open(p, &cfg)
                    .unwrap()
                    .run(&[t_sc.view(), t_pos.view()])
                    .unwrap()[0]
                    .indices()
                    .unwrap();
                assert_eq!(got, want, "qsa topk mismatch ({kn}): {label}");
            }
        }
    }
}
