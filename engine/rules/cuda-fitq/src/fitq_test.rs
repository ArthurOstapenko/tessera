//! Plan and live CUDA parity tests for FITQ kernels.

use crate::{pick_ob, prep_f32_len};
use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK};
use tessera_graph::{DType, Dim, EntryKind, Graph, Port, Role, TensorType};
use tessera_linear as _;
use tessera_lower::Compute;
use tessera_lower::form::{Weight, named};
use tessera_mem::Tensor;
use tessera_mem::fitq::{
    FitqCode, HEAD, MatrixMeta, MixMeta, matrix_bytes, pack_mix, read_header, sign_bytes,
    write_header,
};
use tessera_rule_cases::testing::trellis::{fill_f32, first_out, gb10, live_cuda, low, pinned};
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{Linear, Linears, Model, Weights, declare};

#[derive(Weights)]
struct DenseW {
    #[shape(Hidden, Ffn)]
    w: Linear,
}

#[derive(Weights)]
struct MoeW {
    #[shape(Experts, Hidden, Ffn)]
    w: Linears,
}

fn make_matrix(rng: &mut u64, code: FitqCode, [n, k, rot_in, rot_out]: [usize; 4]) -> Vec<u8> {
    let mut next = || {
        *rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (*rng >> 32) as u32
    };
    let unit = if matches!(code, FitqCode::Plain8) {
        1.0
    } else {
        0.05
    };
    let mut buf = vec![0u8; matrix_bytes(code, n, k, rot_in, rot_out)];
    write_header(
        &mut buf,
        MatrixMeta {
            n,
            k,
            rot_in,
            rot_out,
            unit,
            code,
        },
    );
    let s_len = code.stream_bytes(n, k);
    buf[HEAD..HEAD + s_len].fill_with(|| next() as u8);
    let srow_off = HEAD + s_len;
    for r in 0..n {
        let sc = tessera_graph::F16::from(0.15 + 0.05 * ((r % 5) as f32));
        buf[srow_off + r * 2..srow_off + r * 2 + 2].copy_from_slice(&sc.0.to_le_bytes());
    }
    let sign_end = srow_off + n * 2 + sign_bytes(k, rot_in) + sign_bytes(n, rot_out);
    for chunk in buf[srow_off + n * 2..sign_end].as_chunks_mut::<4>().0 {
        *chunk = next().to_le_bytes();
    }
    buf
}

fn make_mix(seed: &mut u64, codes: [FitqCode; 4], dims: [usize; 4]) -> Vec<u8> {
    let mats = codes.map(|c| make_matrix(seed, c, dims));
    let items: Vec<_> = (codes.iter().zip(&mats))
        .map(|(&c, b)| (c, read_header(b).unwrap().unit, &b[HEAD..]))
        .collect();
    let [n, k, rot_in, rot_out] = dims;
    let meta = MixMeta {
        experts: 4,
        n,
        k,
        rot_in,
        rot_out,
    };
    pack_mix(meta, &items)
}

fn moe_graph(m: usize, topk: usize, n: usize, k: usize) -> Graph {
    let model = Model::new(vec![
        Dim::bounded(Rows, m as u64),
        Dim::fixed(TopK, topk as u64),
        Dim::fixed(Experts, 4),
        Dim::fixed(Hidden, k as u64),
        Dim::fixed(Ffn, n as u64),
    ]);
    let w: MoeW = declare(&model);
    let [x, ids] = model.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Logits,
                ty: TensorType::new(vec![Rows.into(), Hidden.into()], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new(vec![Rows.into(), TopK.into()], DType::U32),
            },
        ],
    );
    model.finish([(
        Role::Logits,
        &x.reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
            .expand(1, TopK)
            .matmul_rows(&model.pick(&w.w, &ids)),
    )])
}

fn check_parity(
    g: &Graph,
    m: u64,
    fname: &str,
    w_shape: Vec<usize>,
    w_bytes: Vec<u8>,
    inputs: Vec<Tensor>,
) {
    let Some((target, live)) = live_cuda() else {
        return;
    };
    let form = named(fname).unwrap();
    let w_f32 = Tensor::f32(w_shape, form.unpack_all(&w_bytes));
    let want = tessera_interp::run(g, &[w_f32], 0, &inputs).unwrap();
    let dev = pinned(&live, Compute::Bf16, fname);
    let mut runner = tessera_run::open(low(g, m, &dev), &target).unwrap();
    runner
        .load_weight(0, &Weight::Packed(form, w_bytes))
        .unwrap();
    let got = first_out(&mut *runner, &inputs);
    assert!(
        cosine_f32(want[0].floats().unwrap(), &got) > 0.999,
        "{fname}"
    );
}

#[test]
fn fitq_cuda_parity() {
    assert_eq!((pick_ob(128), prep_f32_len(2, 64) >= 36), (128, true));
    let (mut seed, mut rng) = (0xF170u64, Noise(0xF170));
    for (code, m, dims) in [
        (FitqCode::T2, 1, [64, 64, 64, 64]),
        (FitqCode::T3p5, 5, [128, 128, 128, 128]),
        (FitqCode::T3p5, 19, [128, 128, 128, 128]),
        (FitqCode::T5, 2, [64, 64, 64, 1]),
        (FitqCode::T6, 35, [256, 128, 128, 1]),
        (FitqCode::Plain8, 5, [128, 128, 128, 128]),
        (FitqCode::Plain8, 19, [128, 128, 128, 128]),
        (FitqCode::T3p5, 4, [128, 1088, 64, 1]),
        (FitqCode::T3p5, 2, [128, 14336, 1, 1]),
    ] {
        let [n, k, _, _] = dims;
        let model = Model::new(vec![
            Dim::bounded(Rows, m as u64),
            Dim::fixed(Hidden, k as u64),
            Dim::fixed(Ffn, n as u64),
        ]);
        let w: DenseW = declare(&model);
        let ty = TensorType::new(vec![Rows.into(), Hidden.into()], DType::F32);
        let [x] = model.entry(
            EntryKind::Forward,
            [Port {
                role: Role::Logits,
                ty,
            }],
        );
        let g = model.finish([(Role::Logits, &x.matmul(&w.w))]);
        check_parity(
            &g,
            m as u64,
            code.form_name(),
            vec![n, k],
            make_matrix(&mut seed, code, dims),
            vec![fill_f32(vec![m, k], 1.0, &mut rng)],
        );
    }

    let picks: Vec<u32> = (0..36u32).map(|i| (i * 3 + 1) % 4).collect();
    let mixed = [FitqCode::T2, FitqCode::T3p5, FitqCode::T4, FitqCode::Plain8];
    for codes in [mixed, [FitqCode::Plain8; 4]] {
        for (m, topk, dims, ids_vec) in [
            (2, 2, [64, 64, 64, 64], vec![0u32, 3, 1, 2]),
            (1, 2, [128, 512, 128, 128], vec![1u32, 3]),
            (18, 2, [128, 128, 128, 128], picks.clone()),
        ] {
            let [n, k, _, _] = dims;
            check_parity(
                &moe_graph(m, topk, n, k),
                m as u64,
                "fitq_mix",
                vec![4, n, k],
                make_mix(&mut seed, codes, dims),
                vec![
                    fill_f32(vec![m, k], 1.0, &mut rng),
                    Tensor::u32(vec![m, topk], ids_vec),
                ],
            );
        }
    }
}

#[test]
fn plain8_mix_fits() {
    let mix = make_mix(&mut 1, [FitqCode::Plain8; 4], [64, 64, 64, 64]);
    let dev = pinned(&gb10(), Compute::Bf16, "fitq_mix");
    let plan = low(&moe_graph(2, 2, 64, 64), 2, &dev);
    let w = plan.weights.iter().find(|l| l.weight == 0).unwrap();
    assert_eq!(w.slot.form.name(), "fitq_mix");
    assert!(mix.len() <= w.bytes(), "{} > {}", mix.len(), w.bytes());
}
