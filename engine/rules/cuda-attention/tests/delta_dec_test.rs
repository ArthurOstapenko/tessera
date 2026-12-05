//! Selection and live CUDA parity tests for `cuda_delta_dec_fast`.

mod common;

use tessera_attention as _;
use tessera_cuda_attention as _;

use common::cuda_dev;
use tessera_graph::DimName::{self, HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{
    Backend, COMMIT, Compute, Device, PEEK, Pick, Pins, Plan, Shape, Source, lower,
};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::ragged_delta;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::Model;

fn low(g: &Graph, b: &[(DimName, u64)], d: &Device) -> Plan {
    lower(g, 0, b, d).unwrap()
}

fn entry_of(plan: &Plan, idx: usize) -> &str {
    match plan.steps[idx].kernel.source() {
        Source::Fixed { entry, .. } => entry,
        Source::Made(_) => "",
    }
}

fn unpack_f32(t: &Tensor) -> Vec<f32> {
    if t.dtype() != DType::Bf16 {
        return t.floats().unwrap().to_vec();
    }
    let f = |&b: &[u8; 2]| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16);
    t.bytes().as_chunks::<2>().0.iter().map(f).collect()
}

fn bf16_delta_graph(seqs: u64, [h, kh, dk, dv]: [u64; 4], max_rows: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, h),
        Dim::fixed(KvHeads, kh),
        Dim::fixed(HeadDim, dk),
        Dim::fixed(Hidden, dv),
    ]);
    let (bf, u) = (DType::Bf16, DType::U32);
    let qk = TensorType::new([Rows, KvHeads, HeadDim], bf);
    let v_t = TensorType::new([Rows, Heads, Hidden], bf);
    let g_t = TensorType::new([Rows, Heads], bf);
    let i_t = TensorType::new([Rows], u);
    let specs = [
        (Role::Tokens, qk.clone()),
        (Role::Tokens, qk),
        (Role::Tokens, v_t),
        (Role::Tokens, g_t.clone()),
        (Role::Tokens, g_t),
        (Role::Slots, i_t.clone()),
        (Role::Positions, i_t),
    ];
    let [q, k, v, d, r, sl, po] =
        m.entry(EntryKind::Step, specs.map(|(role, ty)| Port { role, ty }));
    let st = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let sc = 1.0 / (dk as f32).sqrt();
    let out = m.delta_rows(sc, &st, [&q, &k, &v], [&d, &r], [&sl, &po]);
    m.finish([(Role::Logits, &out)])
}

fn gen_batch(
    [h, kh, dk, dv]: [usize; 4],
    slots: &[u32],
    pos: &[u32],
    dt: DType,
    seed: u64,
) -> ([Tensor; 7], [Tensor; 7]) {
    let (rows, mut rng) = (slots.len(), Noise(seed));
    let mut mk = |sh: Vec<usize>, f: &mut dyn FnMut(&mut Noise) -> f32| -> (Tensor, Tensor) {
        let raw: Vec<f32> = (0..sh.iter().product()).map(|_| f(&mut rng)).collect();
        if dt != DType::Bf16 {
            let t = Tensor::f32(sh, raw);
            return (t.clone(), t);
        }
        let b: Vec<u8> = raw
            .iter()
            .flat_map(|&x| {
                let u = x.to_bits();
                let h = (u.wrapping_add(0x7fff + ((u >> 16) & 1)) >> 16) as u16;
                h.to_le_bytes()
            })
            .collect();
        let t = Tensor::from_bytes(sh.clone(), DType::Bf16, &b);
        (t.clone(), Tensor::f32(sh, unpack_f32(&t)))
    };
    let (qt, qr) = mk(vec![rows, kh, dk], &mut |r| r.draw() * 0.1);
    let (kt, kr) = mk(vec![rows, kh, dk], &mut |r| r.draw() * 0.1);
    let (vt, vr) = mk(vec![rows, h, dv], &mut |r| r.draw() * 0.2);
    let (dt_t, dr) = mk(vec![rows, h], &mut |r| -0.05 - 0.15 * r.draw().abs());
    let (rt, rr) = mk(vec![rows, h], &mut |r| 0.05 + 0.10 * r.draw().abs());
    let (sl, po) = (
        Tensor::u32(vec![rows], slots.to_vec()),
        Tensor::u32(vec![rows], pos.to_vec()),
    );
    (
        [qt, kt, vt, dt_t, rt, sl.clone(), po.clone()],
        [qr, kr, vr, dr, rr, sl, po],
    )
}

fn slice_batch(inp: &[Tensor; 7], keep: &[usize], sl: &[u32], po: &[u32]) -> [Tensor; 7] {
    std::array::from_fn(|i| match i {
        5 => Tensor::u32(vec![keep.len()], sl.to_vec()),
        6 => Tensor::u32(vec![keep.len()], po.to_vec()),
        _ => {
            let (t, src) = (&inp[i], inp[i].floats().unwrap());
            let rw = t.len() / t.shape[0];
            let dst = keep
                .iter()
                .flat_map(|&r| &src[r * rw..(r + 1) * rw])
                .copied()
                .collect();
            let mut sh = t.shape.clone();
            sh[0] = keep.len();
            Tensor::f32(sh, dst)
        }
    })
}

fn run_one(r: &mut dyn Run, inp: &[Tensor; 7]) -> Tensor {
    let v: Vec<_> = inp.iter().map(Tensor::view).collect();
    r.run(&v).unwrap().remove(0)
}

fn check_slice(got: &[f32], want: &[f32], lim: (f32, f32), label: &str) {
    let (diff, cos) = (max_abs_diff(got, want), cosine_f32(got, want));
    assert!(
        got.len() == want.len() && got.iter().all(|v| v.is_finite()) && diff < lim.0 && cos > lim.1,
        "{label}: diff={diff:.3e} cos={cos:.7}"
    );
}

fn check_t(got: &Tensor, want: &Tensor, lim: (f32, f32), label: &str) {
    check_slice(&unpack_f32(got), want.floats().unwrap(), lim, label);
}

/// Lowering gates, grid compaction, BF16 dispatch, and knobs.
#[test]
fn delta_dec_lowering() {
    let dev = cuda_dev("sm_121", Compute::Bf16);
    let (fast, fast_bf) = ("cuda_delta_dec128_fast", "cuda_delta_dec128_fast_bf16");
    let kname =
        |g: &Graph, r: u64, d: &Device| low(g, &[(Rows, r)], d).steps[0].kernel.name().to_string();

    // Small seqs, rows>16, dk!=128, dv%16!=0 decline fast decode.
    let g_prod = ragged_delta(30, [24, 8, 128, 128], 64);
    for (g, r) in [
        (ragged_delta(2, [4, 2, 128, 128], 64), 4u64),
        (g_prod.clone(), 17),
        (ragged_delta(16, [24, 8, 64, 128], 32), 4),
        (ragged_delta(16, [24, 8, 128, 24], 32), 4),
    ] {
        assert_ne!(kname(&g, r, &dev), "cuda_delta_dec_fast");
    }

    let grid_of = |p: &Plan| match p.steps[0].kernel.launches(&p.steps[0])[0].shape {
        Shape::Grid {
            across, threads, ..
        } => (across, threads),
        _ => (0, 0),
    };
    for (rows, across) in [(1u64, 192), (4, 768), (6, 1152), (8, 1536), (16, 3072)] {
        let p = low(&g_prod, &[(Rows, rows)], &dev);
        assert_eq!((entry_of(&p, 0), grid_of(&p)), (fast, (across, 64)));
    }

    // Small seqs with heads>=8 caps grid by seqs.
    let g4 = ragged_delta(4, [24, 8, 128, 128], 32);
    assert_eq!(grid_of(&low(&g4, &[(Rows, 8)], &dev)), (768, 64));
    let g8 = ragged_delta(8, [4, 2, 128, 128], 32);
    assert_eq!(entry_of(&low(&g8, &[(Rows, 2)], &dev), 0), fast);

    let mut off = dev.clone();
    off.knobs
        .parse("cuda_delta_dec_fast:dec_max_rows=0")
        .unwrap();
    assert_ne!(kname(&g_prod, 6, &off), "cuda_delta_dec_fast");

    // BF16 and mixed I/O lower to cuda_delta_dec128_fast_bf16.
    let g_bf16 = bf16_delta_graph(30, [24, 8, 128, 128], 32);
    let p_bf = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let plan_bf = low(&g_bf16, &[(Rows, 6)], &dev.clone().pinned(p_bf));
    assert_eq!(
        (entry_of(&plan_bf, 0), plan_bf.steps[0].write.form.name()),
        (fast_bf, "bf16")
    );
    let d_mx = dev.clone().pinned(Pins::all(F32_FORM).outputs(BF16_FORM));
    assert_eq!(entry_of(&low(&g_prod, &[(Rows, 4)], &d_mx), 0), fast_bf);

    // Peek plan exposes commit twin with matching fast entry.
    let p_pk = low(&g_prod, &[(Rows, 6), (PEEK, 1)], &dev);
    assert!(!p_pk.commit().is_empty());
    assert_eq!(
        (entry_of(&p_pk, 0), entry_of(&p_pk, p_pk.commit().start)),
        (fast, fast)
    );
}

/// Live CUDA parity across F32, BF16, mixed, resets, and peeks.
#[test]
fn delta_dec_parity() {
    let (dims, dims64) = ([24usize, 8, 128, 128], [24u64, 8, 128, 128]);
    let g_f32 = ragged_delta(30, dims64, 64);
    let f32_lim = (1e-4, 0.999999);

    for settings in runs()
        .into_iter()
        .filter(|s| s.backend == Pick::Gpu(Backend::Cuda))
    {
        let dev = Device::guess(&settings).with_compute(Compute::Bf16);
        let mut store = Store::default();
        let s16 = [0, 3, 7, 19, 0, 3, 7, 19, 0, 3, 7, 19, 0, 3, 7, 19];
        let p16 = [3, 4, 3, 3, 4, 5, 4, 4, 5, 0, 5, 5, 6, 1, 6, 6];
        let steps: &[(&str, &[u32], &[u32], u64)] = &[
            ("seed_r8", &s16[..8], &[0, 0, 0, 0, 1, 1, 1, 1], 101),
            ("c1_r1", &[3], &[2], 102),
            ("c1_rst_r6", &[3; 6], &[3, 3, 0, 0, 1, 2], 103),
            (
                "c8_r8",
                &[0, 2, 3, 5, 7, 11, 17, 19],
                &[2, 0, 3, 0, 2, 0, 0, 2],
                104,
            ),
            ("r16", &s16, &p16, 105),
        ];

        let mut runner = open(low(&g_f32, &[(Rows, 8)], &dev), &settings).unwrap();
        let ref_run =
            |st: &mut Store, x: &[Tensor; 7]| run_kept(&g_f32, &[], st, 0, x).unwrap().remove(0);
        for (i, &(label, slots, pos, seed)) in steps.iter().enumerate() {
            let (inp, _) = gen_batch(dims, slots, pos, DType::F32, seed);
            let want = ref_run(&mut store, &inp);
            if i > 0 {
                let p = low(&g_f32, &[(Rows, slots.len() as u64)], &dev);
                assert_eq!(entry_of(&p, 0), "cuda_delta_dec128_fast");
                runner.replan(&p).unwrap();
            }
            check_t(&run_one(runner.as_mut(), &inp), &want, f32_lim, label);
        }

        // Speculative Peeks + partial Commit(4) preserves uncommitted state.
        let (pk_in, _) = gen_batch(dims, &[3; 6], &[2, 3, 4, 5, 6, 7], DType::F32, 201);
        let p_pk = low(&g_f32, &[(Rows, 6), (PEEK, 1)], &dev);
        let cm_range = p_pk.commit();
        runner.replan(&p_pk).unwrap();
        let pkv: Vec<_> = pk_in.iter().map(Tensor::view).collect();
        runner.feed(&pkv).unwrap();
        let fwd = runner.plan().forward();
        runner.submit(fwd).unwrap();
        let got_pk = runner.read(runner.plan().outputs[0].slot).unwrap();
        check_t(
            &got_pk,
            &ref_run(&mut store.clone(), &pk_in),
            f32_lim,
            "peek",
        );

        runner.bind(COMMIT, 4);
        runner.submit(cm_range).unwrap();
        let _ = ref_run(
            &mut store,
            &slice_batch(&pk_in, &[0, 1, 2, 3], &[3; 4], &[2, 3, 4, 5]),
        );
        let (nxt_in, _) = gen_batch(dims, &[3], &[6], DType::F32, 202);
        let want_nxt = ref_run(&mut store, &nxt_in);
        runner.replan(&low(&g_f32, &[(Rows, 1)], &dev)).unwrap();
        check_t(
            &run_one(runner.as_mut(), &nxt_in),
            &want_nxt,
            f32_lim,
            "cm4",
        );

        // All-BF16 and mixed BF16/F32 I/O parity.
        let p_in = Pins::all(BF16_FORM).activations(BF16_FORM);
        let bsteps: &[(&[u32], &[u32], u64)] = &[
            (&[2, 9, 2, 9], &[0, 0, 1, 1], 301),
            (&[2, 2, 2, 9, 9, 9], &[2, 2, 0, 2, 3, 4], 302),
        ];
        let g_bf = bf16_delta_graph(30, dims64, 32);
        for (tag, dt, pins) in [
            ("all_bf16", DType::Bf16, p_in.clone().outputs(BF16_FORM)),
            ("bf16_in", DType::Bf16, p_in.outputs(F32_FORM)),
            (
                "bf16_out",
                DType::F32,
                Pins::all(F32_FORM).outputs(BF16_FORM),
            ),
        ] {
            let tdev = dev.clone().pinned(pins);
            let g_b = if dt == DType::Bf16 { &g_bf } else { &g_f32 };
            let pb0 = low(g_b, &[(Rows, 4)], &tdev);
            assert_eq!(entry_of(&pb0, 0), "cuda_delta_dec128_fast_bf16");
            let mut br = open(pb0, &settings).unwrap();
            let mut bs = Store::default();
            for (i, &(sl, po, sd)) in bsteps.iter().enumerate() {
                let (bi, rf) = gen_batch(dims, sl, po, dt, sd);
                let w = ref_run(&mut bs, &rf);
                if i > 0 {
                    br.replan(&low(g_b, &[(Rows, sl.len() as u64)], &tdev))
                        .unwrap();
                }
                check_t(&run_one(br.as_mut(), &bi), &w, (5e-3, 0.9995), tag);
            }
        }

        // Out-of-range slots skip safely without state OOB.
        let (oor_in, _) = gen_batch(dims, &[3, 30, 7, 99], &[0; 4], DType::F32, 401);
        let val_in = slice_batch(&oor_in, &[0, 2], &[3, 7], &[0, 0]);
        let want_v = ref_run(&mut Store::default(), &val_in);
        let mut r_oor = open(low(&g_f32, &[(Rows, 4)], &dev), &settings).unwrap();
        let got_o = run_one(r_oor.as_mut(), &oor_in);
        let st = dims[0] * dims[3];
        for (dr, sr) in [(0, 0), (1, 2)] {
            let (g, w) = (got_o.floats().unwrap(), want_v.floats().unwrap());
            check_slice(
                &g[sr * st..(sr + 1) * st],
                &w[dr * st..(dr + 1) * st],
                f32_lim,
                "oor",
            );
        }

        // Pre-dot Q scaling avoids overflow and handles u32::MAX pos.
        let mk_wit = |sl: &[u32], po: &[u32], q0: f32, v0: &[f32]| {
            let (n, qn) = (sl.len(), sl.len() * dims[1] * dims[2]);
            let (mut qv, mut kv) = (vec![0.0; qn], vec![0.0; qn]);
            for i in (0..qn).step_by(dims[2]) {
                qv[i] = q0;
                kv[i] = 1.0;
            }
            let vv: Vec<f32> = v0.iter().flat_map(|&x| vec![x; st]).collect();
            [
                Tensor::f32(vec![n, dims[1], dims[2]], qv),
                Tensor::f32(vec![n, dims[1], dims[2]], kv),
                Tensor::f32(vec![n, dims[0], dims[3]], vv),
                Tensor::f32(vec![n, dims[0]], vec![0.0; n * dims[0]]),
                Tensor::f32(vec![n, dims[0]], vec![1.0; n * dims[0]]),
                Tensor::u32(vec![n], sl.to_vec()),
                Tensor::u32(vec![n], po.to_vec()),
            ]
        };
        let ov_in = mk_wit(&[0], &[0], 2.0f32.powi(100), &[2.0f32.powi(29)]);
        let wo = ref_run(&mut Store::default(), &ov_in);
        let mut r_ov = open(low(&g_f32, &[(Rows, 1)], &dev), &settings).unwrap();
        let go_t = run_one(r_ov.as_mut(), &ov_in);
        let (go, wv) = (go_t.floats().unwrap(), wo.floats().unwrap());
        assert!(go.iter().all(|v| v.is_finite()) && (go[0] - wv[0]).abs() / wv[0] < 1e-5);

        let pm_in = mk_wit(&[1, 1], &[u32::MAX, 0], 1.0, &[1.0, 2.0]);
        let want_pm = ref_run(&mut Store::default(), &pm_in);
        let mut r_pm = open(low(&g_f32, &[(Rows, 2)], &dev), &settings).unwrap();
        let got_pm = run_one(r_pm.as_mut(), &pm_in);
        check_t(&got_pm, &want_pm, f32_lim, "pos_max");
    }
}
