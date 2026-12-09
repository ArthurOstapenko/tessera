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
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, x_pair_of};
use tessera_trace::Model;

const FAST: &str = "cuda_delta_dec128_fast";
const V4: &str = "cuda_delta_dec128_v4";
const V4_BF: &str = "cuda_delta_dec128_v4_bf16";

fn low(g: &Graph, b: &[(DimName, u64)], d: &Device) -> Plan {
    lower(g, 0, b, d).unwrap()
}

fn entry_of(p: &Plan, idx: usize) -> &str {
    match p.steps[idx].kernel.source() {
        Source::Fixed { entry, .. } => entry,
        Source::Made(_) => "",
    }
}

fn bf16_graph(seqs: u64, [h, kh, dk, dv]: [u64; 4], max_rows: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, h),
        Dim::fixed(KvHeads, kh),
        Dim::fixed(HeadDim, dk),
        Dim::fixed(Hidden, dv),
    ]);
    let qk = TensorType::new([Rows, KvHeads, HeadDim], DType::Bf16);
    let gt = TensorType::new([Rows, Heads], DType::Bf16);
    let it = TensorType::new([Rows], DType::U32);
    let specs = [
        (Role::Tokens, qk.clone()),
        (Role::Tokens, qk),
        (
            Role::Tokens,
            TensorType::new([Rows, Heads, Hidden], DType::Bf16),
        ),
        (Role::Tokens, gt.clone()),
        (Role::Tokens, gt),
        (Role::Slots, it.clone()),
        (Role::Positions, it),
    ];
    let [q, k, v, d, r, sl, po] =
        m.entry(EntryKind::Step, specs.map(|(role, ty)| Port { role, ty }));
    let st = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let sc = 1.0 / (dk as f32).sqrt();
    let out = m.delta_rows(sc, &st, [&q, &k, &v], [&d, &r], [&sl, &po]);
    m.finish([(Role::Logits, &out)])
}

fn gen_b(d: [usize; 4], sl: &[u32], po: &[u32], bf: bool, sd: u64) -> ([Tensor; 7], [Tensor; 7]) {
    let ([h, kh, dk, dv], n, mut rng) = (d, sl.len(), Noise(sd));
    let mut mk = |sh: Vec<usize>, f: &mut dyn FnMut(&mut Noise) -> f32| {
        let raw: Vec<f32> = (0..sh.iter().product()).map(|_| f(&mut rng)).collect();
        let (w, dev) = x_pair_of(sh, raw, bf);
        (dev, w)
    };
    let (qt, qr) = mk(vec![n, kh, dk], &mut |r| r.draw() * 0.1);
    let (kt, kr) = mk(vec![n, kh, dk], &mut |r| r.draw() * 0.1);
    let (vt, vr) = mk(vec![n, h, dv], &mut |r| r.draw() * 0.2);
    let (dt, dr) = mk(vec![n, h], &mut |r| -0.05 - 0.15 * r.draw().abs());
    let (rt, rr) = mk(vec![n, h], &mut |r| 0.05 + 0.10 * r.draw().abs());
    let s = Tensor::u32(vec![n], sl.to_vec());
    let p = Tensor::u32(vec![n], po.to_vec());
    let dev = [qt, kt, vt, dt, rt, s.clone(), p.clone()];
    (dev, [qr, kr, vr, dr, rr, s, p])
}

fn slice_b(inp: &[Tensor; 7], keep: &[usize], sl: &[u32], po: &[u32]) -> [Tensor; 7] {
    std::array::from_fn(|i| match i {
        5 => Tensor::u32(vec![keep.len()], sl.to_vec()),
        6 => Tensor::u32(vec![keep.len()], po.to_vec()),
        _ => {
            let (t, src) = (&inp[i], inp[i].floats().unwrap());
            let rw = t.len() / t.shape[0];
            let it = keep.iter().flat_map(|&r| &src[r * rw..(r + 1) * rw]);
            let mut sh = t.shape.clone();
            sh[0] = keep.len();
            Tensor::f32(sh, it.copied().collect())
        }
    })
}

fn run_one(r: &mut dyn Run, inp: &[Tensor; 7]) -> Tensor {
    let v: Vec<_> = inp.iter().map(Tensor::view).collect();
    r.run(&v).unwrap().remove(0)
}

fn ref_one(g: &Graph, st: &mut Store, x: &[Tensor; 7]) -> Tensor {
    run_kept(g, &[], st, 0, x).unwrap().remove(0)
}

fn check_slice(got: &[f32], want: &[f32], lim: (f32, f32), label: &str) {
    let (diff, cos) = (max_abs_diff(got, want), cosine_f32(got, want));
    let ok = got.len() == want.len() && got.iter().all(|v| v.is_finite());
    assert!(
        ok && diff < lim.0 && cos > lim.1,
        "{label}: {diff:.3e} {cos:.7}"
    );
}

fn check_t(got: &Tensor, want: &Tensor, lim: (f32, f32), label: &str) {
    let g = got.view().to_f32().unwrap();
    check_slice(&g, want.floats().unwrap(), lim, label);
}

fn grid_of(p: &Plan) -> (usize, usize) {
    match p.steps[0].kernel.launches(&p.steps[0])[0].shape {
        Shape::Grid {
            across, threads, ..
        } => (across, threads),
        _ => (0, 0),
    }
}

/// Lowering gates, grid compaction, BF16 dispatch, and knobs.
#[test]
fn delta_dec_lowering() {
    let dev = cuda_dev("sm_121", Compute::Bf16);
    let kname =
        |g: &Graph, r, d: &Device| low(g, &[(Rows, r)], d).steps[0].kernel.name().to_owned();
    let g_prod = ragged_delta(30, [24, 8, 128, 128], 64);

    // Small seqs, rows>16, dk!=128, dv%16!=0 decline fast decode.
    for (g, r) in [
        (ragged_delta(2, [4, 2, 128, 128], 64), 4u64),
        (g_prod.clone(), 17),
        (ragged_delta(16, [24, 8, 64, 128], 32), 4),
        (ragged_delta(16, [24, 8, 128, 24], 32), 4),
    ] {
        assert_ne!(kname(&g, r, &dev), "cuda_delta_dec_fast");
    }

    let cases = [
        (1u64, FAST, (192, 64)),
        (2, V4, (192, 256)),
        (4, V4, (384, 256)),
        (6, V4, (576, 256)),
        (8, V4, (768, 256)),
        (16, V4, (1536, 256)),
    ];
    for (rows, ent, grid) in cases {
        let p = low(&g_prod, &[(Rows, rows)], &dev);
        assert_eq!((entry_of(&p, 0), grid_of(&p)), (ent, grid));
    }
    let p48 = low(&ragged_delta(16, [24, 8, 128, 48], 32), &[(Rows, 4)], &dev);
    assert_eq!((entry_of(&p48, 0), grid_of(&p48)), (FAST, (288, 64)));

    // Small seqs with heads>=8 caps grid by seqs.
    let g4 = ragged_delta(4, [24, 8, 128, 128], 32);
    assert_eq!(grid_of(&low(&g4, &[(Rows, 8)], &dev)), (384, 256));
    let g8 = ragged_delta(8, [4, 2, 128, 128], 32);
    assert_eq!(entry_of(&low(&g8, &[(Rows, 2)], &dev), 0), V4);

    let mut off = dev.clone();
    off.knobs
        .parse("cuda_delta_dec_fast:dec_max_rows=0")
        .unwrap();
    assert_ne!(kname(&g_prod, 6, &off), "cuda_delta_dec_fast");

    // BF16 and mixed I/O lower to cuda_delta_dec128_v4_bf16.
    let g_bf = bf16_graph(30, [24, 8, 128, 128], 32);
    let p_bf = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let pb = low(&g_bf, &[(Rows, 6)], &dev.clone().pinned(p_bf));
    assert_eq!(entry_of(&pb, 0), V4_BF);
    assert_eq!(pb.steps[0].write.form.name(), "bf16");
    let d_mx = dev.clone().pinned(Pins::all(F32_FORM).outputs(BF16_FORM));
    assert_eq!(entry_of(&low(&g_prod, &[(Rows, 4)], &d_mx), 0), V4_BF);

    // Peek plan exposes commit twin with matching v4 entry.
    let pk = low(&g_prod, &[(Rows, 6), (PEEK, 1)], &dev);
    assert!(!pk.commit().is_empty());
    assert_eq!(entry_of(&pk, 0), V4);
    assert_eq!(entry_of(&pk, pk.commit().start), V4);
}

/// Live CUDA parity across F32, BF16, mixed, resets, and peeks.
#[test]
fn delta_dec_parity() {
    let (dims, lim) = ([24usize, 8, 128, 128], (1e-4, 0.999999));
    let g_f32 = ragged_delta(30, [24, 8, 128, 128], 64);

    for settings in runs()
        .into_iter()
        .filter(|s| s.backend == Pick::Gpu(Backend::Cuda))
    {
        let dev = Device::guess(&settings).with_compute(Compute::Bf16);
        let run_new = |g: &Graph, r: u64, x: &[Tensor; 7]| {
            let mut rn = open(low(g, &[(Rows, r)], &dev), &settings).unwrap();
            run_one(rn.as_mut(), x)
        };
        let mut store = Store::default();
        let s16 = [0, 3, 7, 19, 0, 3, 7, 19, 0, 3, 7, 19, 0, 3, 7, 19];
        let p16 = [3, 4, 3, 3, 4, 5, 4, 4, 5, 0, 5, 5, 6, 1, 6, 6];
        let c8 = ([0, 2, 3, 5, 7, 11, 17, 19], [2, 0, 3, 0, 2, 0, 0, 2]);
        let steps: &[(&str, &[u32], &[u32], u64)] = &[
            ("seed_r8", &s16[..8], &[0, 0, 0, 0, 1, 1, 1, 1], 101),
            ("c1_r1", &[3], &[2], 102),
            ("c1_rst_r6", &[3; 6], &[3, 3, 0, 0, 1, 2], 103),
            ("c8_r8", &c8.0, &c8.1, 104),
            ("r16", &s16, &p16, 105),
        ];

        let mut runner = open(low(&g_f32, &[(Rows, 8)], &dev), &settings).unwrap();
        for (i, &(label, sl, po, sd)) in steps.iter().enumerate() {
            let (inp, _) = gen_b(dims, sl, po, false, sd);
            let want = ref_one(&g_f32, &mut store, &inp);
            if i > 0 {
                let p = low(&g_f32, &[(Rows, sl.len() as u64)], &dev);
                assert_eq!(entry_of(&p, 0), if sl.len() >= 2 { V4 } else { FAST });
                runner.replan(&p).unwrap();
            }
            check_t(&run_one(runner.as_mut(), &inp), &want, lim, label);
        }

        // Speculative Peeks + partial Commit(4) preserves uncommitted state.
        let (pk_in, _) = gen_b(dims, &[3; 6], &[2, 3, 4, 5, 6, 7], false, 201);
        let p_pk = low(&g_f32, &[(Rows, 6), (PEEK, 1)], &dev);
        let cm = p_pk.commit();
        runner.replan(&p_pk).unwrap();
        let pkv: Vec<_> = pk_in.iter().map(Tensor::view).collect();
        runner.feed(&pkv).unwrap();
        let fwd = runner.plan().forward();
        runner.submit(fwd).unwrap();
        let got_pk = runner.read(runner.plan().outputs[0].slot).unwrap();
        check_t(
            &got_pk,
            &ref_one(&g_f32, &mut store.clone(), &pk_in),
            lim,
            "peek",
        );

        runner.bind(COMMIT, 4);
        runner.submit(cm).unwrap();
        let sub = slice_b(&pk_in, &[0, 1, 2, 3], &[3; 4], &[2, 3, 4, 5]);
        let _ = ref_one(&g_f32, &mut store, &sub);
        let (nxt, _) = gen_b(dims, &[3], &[6], false, 202);
        let want_n = ref_one(&g_f32, &mut store, &nxt);
        runner.replan(&low(&g_f32, &[(Rows, 1)], &dev)).unwrap();
        check_t(&run_one(runner.as_mut(), &nxt), &want_n, lim, "cm4");

        // All-BF16 and mixed BF16/F32 I/O parity.
        let p_in = Pins::all(BF16_FORM).activations(BF16_FORM);
        let bsteps: &[(&[u32], &[u32], u64)] = &[
            (&[2, 9, 2, 9], &[0, 0, 1, 1], 301),
            (&[2, 2, 2, 9, 9, 9], &[2, 2, 0, 2, 3, 4], 302),
        ];
        let g_bf = bf16_graph(30, [24, 8, 128, 128], 32);
        let cases = [
            ("all_bf16", true, p_in.clone().outputs(BF16_FORM)),
            ("bf16_in", true, p_in.outputs(F32_FORM)),
            ("bf16_out", false, Pins::all(F32_FORM).outputs(BF16_FORM)),
        ];
        for (tag, bf, pins) in cases {
            let td = dev.clone().pinned(pins);
            let gb = if bf { &g_bf } else { &g_f32 };
            let pb0 = low(gb, &[(Rows, 4)], &td);
            assert_eq!(entry_of(&pb0, 0), V4_BF);
            let mut br = open(pb0, &settings).unwrap();
            let mut bs = Store::default();
            for (i, &(sl, po, sd)) in bsteps.iter().enumerate() {
                let (bi, rf) = gen_b(dims, sl, po, bf, sd);
                let w = ref_one(&g_f32, &mut bs, &rf);
                if i > 0 {
                    br.replan(&low(gb, &[(Rows, sl.len() as u64)], &td))
                        .unwrap();
                }
                check_t(&run_one(br.as_mut(), &bi), &w, (5e-3, 0.9995), tag);
            }
        }

        // Out-of-range slots skip safely without state OOB.
        let (oor, _) = gen_b(dims, &[3, 30, 7, 99], &[0; 4], false, 401);
        let val = slice_b(&oor, &[0, 2], &[3, 7], &[0, 0]);
        let want_v = ref_one(&g_f32, &mut Store::default(), &val);
        let got_o = run_new(&g_f32, 4, &oor);
        let st = dims[0] * dims[3];
        for (dr, sr) in [(0, 0), (1, 2)] {
            let (g, w) = (got_o.floats().unwrap(), want_v.floats().unwrap());
            check_slice(
                &g[sr * st..(sr + 1) * st],
                &w[dr * st..(dr + 1) * st],
                lim,
                "oor",
            );
        }

        // Pre-dot Q scaling avoids overflow and handles u32::MAX pos.
        let mk_wit = |sl: &[u32], po: &[u32], q0: f32, v0: &[f32]| {
            let (n, qn) = (sl.len(), sl.len() * dims[1] * dims[2]);
            let (mut qv, mut kv) = (vec![0.0; qn], vec![0.0; qn]);
            for i in (0..qn).step_by(dims[2]) {
                (qv[i], kv[i]) = (q0, 1.0);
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
        let ov = mk_wit(&[0], &[0], 2.0f32.powi(100), &[2.0f32.powi(29)]);
        let wo = ref_one(&g_f32, &mut Store::default(), &ov);
        let go_t = run_new(&g_f32, 1, &ov);
        let (go, wv) = (go_t.floats().unwrap(), wo.floats().unwrap());
        assert!(go.iter().all(|v| v.is_finite()) && (go[0] - wv[0]).abs() / wv[0] < 1e-5);

        let pm = mk_wit(&[1, 1], &[u32::MAX, 0], 1.0, &[1.0, 2.0]);
        let w_pm = ref_one(&g_f32, &mut Store::default(), &pm);
        check_t(&run_new(&g_f32, 2, &pm), &w_pm, lim, "pos_max");

        // Fallback TILE_W=16 entry (dv=48, dv%32!=0) live CUDA parity.
        let g48 = ragged_delta(16, [24, 8, 128, 48], 32);
        assert_eq!(entry_of(&low(&g48, &[(Rows, 4)], &dev), 0), FAST);
        let (in48, _) = gen_b([24, 8, 128, 48], &[0, 3, 0, 7], &[0, 0, 1, 0], false, 501);
        let w48 = ref_one(&g48, &mut Store::default(), &in48);
        check_t(&run_new(&g48, 4, &in48), &w48, lim, "dv48");
    }
}
