//! Knob, bounds, and live CUDA parity tests for `fast_delta`.

use tessera_attention as _;
use tessera_cuda_delta as _;
use tessera_cuda_delta_hh as _;
use tessera_cuda_rocm_qsa as _;

use tessera_rule_cases::testing as common;

use tessera_device::Backend;
use tessera_graph::DimName::{HeadDim, Rows};
use tessera_graph::{DType, Graph};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Arg, COMMIT, Compute, Device, PEEK, Pins, Plan, Source, Step, lower};
use tessera_run::open;
use tessera_testkit::graphs::ragged_delta;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn delta_graph(seqs: u64, d: [u64; 4], sc: u64, dt: DType, scalar_decay: bool) -> Graph {
    let mut g = ragged_delta(seqs, d, 256);
    if !scalar_decay {
        g.entries[0].inputs[3].ty.shape.0.push(HeadDim.into());
        g.nodes[3].ty.shape.0.push(HeadDim.into());
    }
    let g = common::retyped(g, dt, dt);
    if sc == 1 {
        g
    } else {
        common::rows_times(g, sc)
    }
}

fn src_of(s: &Step) -> &'static str {
    common::fixed_src(s.kernel.source(), Backend::Cuda)
}

fn step_of<'a>(p: &'a Plan, name: &str) -> &'a Step {
    common::rule_step(p, "fast_delta_rows", Some(name))
}

type T7 = [Tensor; 7];
fn batch(d: [usize; 4], sl: &[u32], po: &[u32], vd: bool, dt: DType, sd: u64) -> (T7, T7) {
    let ([h, kh, dk, dv], n, mut rng, f) = (d, sl.len(), Noise(sd), BF16_FORM);
    let mut mk = |sh: Vec<usize>, amp: f32, bias: f32| {
        let draw = |x: f32| bias + amp * if bias != 0.0 { x.abs() } else { x };
        let xs: Vec<f32> = (0..sh.iter().product()).map(|_| draw(rng.draw())).collect();
        let pk = (dt == DType::Bf16).then(|| f.pack(&xs));
        let rt = Tensor::f32(sh.clone(), pk.as_ref().map_or(xs, |p| f.unpack_all(p)));
        let typed = pk.map_or_else(|| rt.clone(), |p| Tensor::from_bytes(sh, dt, &p));
        (typed, rt)
    };
    let d_sh = if vd { vec![n, h, dk] } else { vec![n, h] };
    let ((qt, qr), (kt, kr)) = (mk(vec![n, kh, dk], 0.1, 0.0), mk(vec![n, kh, dk], 0.1, 0.0));
    let ((vt, vr), (gt, gr)) = (mk(vec![n, h, dv], 0.2, 0.0), mk(d_sh, -0.15, -0.05));
    let (rt, rr) = mk(vec![n, h], 0.10, 0.05);
    let [s, p] = [sl, po].map(|x| Tensor::u32(vec![n], x.to_vec()));
    let typed = [qt, kt, vt, gt, rt, s.clone(), p.clone()];
    (typed, [qr, kr, vr, gr, rr, s, p])
}

/// Interpreter output of one step of `g`.
fn want_of(g: &Graph, st: &mut Store, x: &[Tensor]) -> Tensor {
    run_kept(g, &[], st, 0, x).unwrap().remove(0)
}

fn chk(got: &Tensor, want: &Tensor, n: usize, lim: (f32, f32), lbl: &str) {
    let g = &common::as_f32(got)[..n];
    let w = &want.floats().unwrap()[..n];
    let (df, cs) = (max_abs_diff(g, w), cosine_f32(g, w));
    assert!(
        g.iter().all(|v| v.is_finite()) && df < lim.0 && cs > lim.1,
        "{lbl}: {df:.3e} {cs:.7}"
    );
}

fn with_knob(base: &Device, spec: &str) -> Device {
    let mut d = base.clone();
    for p in spec.split(';').filter(|p| !p.is_empty()) {
        d.knobs.parse(&format!("fast_delta_rows:{p}")).unwrap();
    }
    d
}

fn bf_dev(arch: &str, smem: usize) -> Device {
    let plat = common::test_platform("cuda", arch, smem * 1024);
    Device::default().on(plat).with_compute(Compute::Bf16)
}

#[test]
fn fast_delta_wy_knob() {
    let src = include_str!("../src/fast_delta.cu");
    assert!(src.contains("L2::evict_last") && src.contains("FAST_DELTA_REC_STATE"));
    let g = delta_graph(2, [4, 2, 128, 128], 1, DType::F32, false);
    let dev = bf_dev("sm_121", 96);
    let low = |g: &Graph, r: u64, d: &Device| lower(g, 0, &[(Rows, r)], d).unwrap();
    let ovr = with_knob(&dev, "wy_min_blocks=4");
    let (p0, p1) = (low(&g, 64, &dev), low(&g, 64, &ovr));
    let wy = "#define FAST_DELTA_WY_BLK";
    for nm in ["fast_delta_prep", "fast_delta_rec"] {
        let (a, b) = (step_of(&p0, nm), step_of(&p1, nm));
        assert!(
            !src_of(a).starts_with(wy) && src_of(b).starts_with("#define FAST_DELTA_WY_BLK 4\n")
        );
        assert_ne!(a.kernel.load_key(), b.kernel.load_key());
    }
    assert_eq!(common::grid(step_of(&p0, "fast_delta_rec")), (4, 8, 128));
    // Both WY stages fit 32 KiB SMEM.
    let dev32 = bf_dev("sm_121", 32);
    let p32 = low(&g, 64, &dev32);
    assert!(step_of(&p32, "fast_delta_prep").kernel.needs().group_bytes <= 32 * 1024);
    assert!(step_of(&p32, "fast_delta_rec").kernel.needs().group_bytes <= 32 * 1024);
    let d0 = step_of(&low(&g, 4, &dev), "fast_delta_rows").clone();
    let d1 = step_of(&low(&g, 4, &ovr), "fast_delta_rows").clone();
    assert!(!src_of(&d1).starts_with(wy) && d0.kernel.load_key() == d1.kernel.load_key());
    assert_eq!(common::grid(&d0), (8, 4, 64));
    for (spec, grid, def) in [
        ("v_split=1", (8, 1, 256), "DEC_WARPS 8\n"),
        ("v_split=2", (8, 2, 128), "DEC_WARPS 4\n"),
        ("v_split=8", (8, 8, 64), "FAST_DELTA"),
        ("v_split=5", (8, 5, 64), "DEC_VEC 2\n"),
        ("v_split=16", (8, 16, 32), "DEC_WARPS 1\n"),
        ("dec_min_blocks=3", (8, 4, 64), "DEC_BLK 3\n"),
        ("v_split=1;dec_min_blocks=8", (8, 1, 256), "DEC_BLK 1\n"),
    ] {
        let st = step_of(&low(&g, 4, &with_knob(&dev, spec)), "fast_delta_rows").clone();
        assert!(common::grid(&st) == grid && src_of(&st).contains(def));
        assert_ne!(st.kernel.load_key(), d0.kernel.load_key());
    }
    let gs = ragged_delta(2, [8, 4, 128, 128], 128);
    let bad2 = "scalar_wy=2,prep_stream=2,rec_state_stream=2,rec_u_stream=2";
    common::live::bad("fast_delta_rows", bad2);
    let pon = low(&gs, 64, &dev);
    let prep_on = step_of(&pon, "fast_delta_prep");
    let pa = &prep_on.kernel.launches(prep_on)[0].args;
    assert_eq!(pa[pa.len() - 3..][..2], [Arg::count(1), Arg::count(0)]);
    let has_prep = |r, d: &Device| common::has_step(&low(&gs, r, d), "fast_delta_prep");
    assert!(common::has_step(&pon, "fast_delta_rec") && !has_prep(64, &bf_dev("sm_90", 96)));
    assert!(!common::has_step(&low(&gs, 4, &dev), "fast_delta_rows"));
    assert!(!has_prep(64, &with_knob(&dev, "scalar_wy=0")));
    let d120 = bf_dev("sm_120", 96);
    assert!(has_prep(64, &d120) && !has_prep(64, &with_knob(&d120, "scalar_wy=0")));
    let gs1k = ragged_delta(2, [8, 4, 128, 128], 1024);
    let p_st = step_of(&low(&gs1k, 1024, &dev), "fast_delta_prep").clone();
    let p_120 = low(&gs, 64, &d120);
    let off2 = "rec_state_stream=0;rec_u_stream=0";
    let p_off = low(&g, 64, &with_knob(&dev, off2));
    let p_off120 = low(&gs, 64, &with_knob(&d120, &format!("prep_stream=0;{off2}")));
    let (ps, def) = ("#define FAST_DELTA_PREP_STREAM", "#define FAST_DELTA_");
    let prep = |p: &Plan| src_of(step_of(p, "fast_delta_prep"));
    let rec =
        |p: &Plan, d: &str| src_of(step_of(p, "fast_delta_rec")).contains(&format!("{def}{d}"));
    let on = [prep(&p0), prep(&p_120), src_of(&p_st)];
    assert!(
        on.iter().all(|s| s.starts_with(&format!("{ps} 1\n"))) && !prep(&p_off120).starts_with(ps)
    );
    assert!(rec(&p0, "REC_STATE 1\n") && rec(&p0, "U_STREAM 1\n"));
    assert!(rec(&p_120, "REC_STATE 1\n") && rec(&p_120, "U_STREAM 1\n"));
    assert!(!rec(&p_off120, "REC_STATE") && !rec(&p_off, "U_STREAM"));
    let sm75 = Device::default().on(common::test_platform("cuda", "sm_75", 48 * 1024));
    assert!(!common::has_step(&low(&g, 4, &sm75), "fast_delta_rows"));
    let exact = dev.clone().with_compute(Compute::Exact);
    step_of(&low(&g, 64, &exact), "fast_delta_rows");
    // Peeking skips spare buffers and commits without Q loads.
    let p_pk = lower(&g, 0, &[(Rows, 4), (PEEK, 1)], &dev).unwrap();
    let last = |s: &Step| s.kernel.launches(s)[0].args.last().cloned();
    let pk = step_of(&p_pk, "fast_delta_rows");
    let cm = &p_pk.steps[p_pk.commit()][0];
    assert!(pk.kernel.no_spare() && p_pk.promote().is_empty());
    assert_eq!(last(pk), Some(Arg::count(0)));
    let c64 = Some(Arg::count(64));
    assert_eq!((last(&d0), last(cm)), (c64.clone(), c64));
    let c_ent = "tessera_fast_delta_commit";
    assert!(matches!(cm.kernel.source(), Source::Fixed { entry, .. } if entry == c_ent));
    // Live CUDA parity across decode, verify, peek, and odd V.
    let lim = (1e-4, 0.999999);
    let Some(s) = common::gpu_runs(Backend::Cuda).filter(common::visible) else {
        return;
    };
    let mut cdev = Device::guess(&s).with_compute(Compute::Bf16);
    cdev.knobs
        .parse("cuda_delta_dec_fast:dec_max_rows=0")
        .unwrap();
    let d = [16usize, 16, 128, 128];
    let gk = delta_graph(2, [16, 16, 128, 128], 1, DType::F32, false);
    if !common::has_step(&low(&gk, 1, &cdev), "fast_delta_rows") {
        return;
    }
    let s8 = &[0, 0, 0, 0, 1, 1, 1, u32::MAX][..];
    let p8 = &[1, 2, 3, 4, u32::MAX, 2, 3, 0][..];
    let steps: &[(&[u32], &[u32], usize, u64)] = &[
        (&[0], &[0], 1, 11),
        (&[0], &[1], 1, 12),
        (&[0, 1], &[2, 0], 2, 13),
        (&[0, 0, 0, 1], &[3, 3, 0, 1], 4, 14),
        (s8, p8, 7, 15),
    ];
    let mut bits0: Vec<Vec<u32>> = Vec::new();
    for vs in [1usize, 2, 4, 5, 8, 16] {
        let dv = with_knob(&cdev, &format!("v_split={vs}"));
        let (mut st, p0) = (Store::default(), low(&gk, 1, &dv));
        let _ = step_of(&p0, "fast_delta_rows");
        let mut r = open(p0, &s).unwrap();
        for (i, &(sl, po, val, sd)) in steps.iter().enumerate() {
            let (x, _) = batch(d, sl, po, true, DType::F32, sd);
            let w = want_of(&gk, &mut st, &common::head_rows(&x, val));
            if i > 0 {
                r.replan(&low(&gk, sl.len() as u64, &dv)).unwrap();
            }
            let got = common::run_step(r.as_mut(), &x);
            let n = val * d[0] * d[3];
            chk(&got, &w, n, lim, &format!("vs{vs}_{i}"));
            let b = common::bits(&got.floats().unwrap()[..n]);
            if vs == 1 {
                bits0.push(b);
            } else {
                assert_eq!(b, bits0[i]);
            }
        }
    }
    let (mut st, mut r) = (Store::default(), open(low(&gk, 4, &cdev), &s).unwrap());
    let (seed, _) = batch(d, &[0, 0, 1, 1], &[0, 1, 0, 1], true, DType::F32, 21);
    let _ = want_of(&gk, &mut st, &seed);
    let _ = common::run_step(r.as_mut(), &seed);
    let (pk, _) = batch(d, &[0; 4], &[2, 3, 4, 5], true, DType::F32, 22);
    let p_pk = lower(&gk, 0, &[(Rows, 4), (PEEK, 1)], &cdev).unwrap();
    let cm = p_pk.commit();
    r.replan(&p_pk).unwrap();
    let pkv: Vec<_> = pk.iter().map(Tensor::view).collect();
    r.feed(&pkv).unwrap();
    let fwd = r.plan().forward();
    r.submit(fwd).unwrap();
    let got_pk = r.read(r.plan().outputs[0].slot).unwrap();
    let want_pk = want_of(&gk, &mut st.clone(), &pk);
    chk(&got_pk, &want_pk, got_pk.len(), lim, "peek");
    let mut mk = pk.clone();
    mk[5] = Tensor::u32(vec![4], vec![0, 0, u32::MAX, u32::MAX]);
    let mkv: Vec<_> = mk.iter().map(Tensor::view).collect();
    r.feed(&mkv).unwrap();
    r.bind(COMMIT, 4);
    r.submit(cm).unwrap();
    let _ = want_of(&gk, &mut st, &common::head_rows(&pk, 2));
    let (nxt, _) = batch(d, &[0, 1], &[4, 2], true, DType::F32, 23);
    r.replan(&low(&gk, 2, &cdev)).unwrap();
    let gn = common::run_step(r.as_mut(), &nxt);
    chk(&gn, &want_of(&gk, &mut st, &nxt), gn.len(), lim, "masked");
    let p_bf = common::live::bf16_io(Pins::all(BF16_FORM));
    let (bi, br) = batch(d, &[0; 8], &[0, 1, 2, 3, 4, 5, 6, 7], true, DType::Bf16, 31);
    let g_bf = delta_graph(1, [16, 16, 128, 128], 1, DType::Bf16, false);
    let g_r = delta_graph(1, [16, 16, 128, 128], 1, DType::F32, false);
    let wb = want_of(&g_r, &mut Store::default(), &br);
    for sp in ["v_split=8", "v_split=4"] {
        let db = with_knob(&cdev, sp).pinned(p_bf.clone());
        let gb = common::run_step(open(low(&g_bf, 8, &db), &s).unwrap().as_mut(), &bi);
        chk(&gb, &wb, wb.len(), (5e-3, 0.9995), sp);
    }
    for (du, vd) in [
        ([4, 2, 64, 30], true),
        ([4, 2, 127, 65], true),
        ([4, 2, 64, 30], false),
    ] {
        let d64 = du.map(|v| v as u64);
        let gn = if vd {
            delta_graph(2, d64, 1, DType::F32, false)
        } else {
            ragged_delta(2, d64, 64)
        };
        let dv = with_knob(&cdev, if du[3] == 65 { "v_split=2" } else { "" });
        let pn = low(&gn, 4, &dv);
        assert_eq!(common::has_step(&pn, "fast_delta_rows"), vd);
        let (ni, _) = batch(du, &[0, 0, 1, 1], &[0, 1, 0, 1], vd, DType::F32, 41);
        let wn = want_of(&gn, &mut Store::default(), &ni);
        let got = common::run_step(open(pn, &s).unwrap().as_mut(), &ni);
        chk(&got, &wn, wn.len(), lim, "shape");
    }
}

#[test]
fn fast_delta_rec_knob() {
    let g = delta_graph(2, [4, 2, 128, 128], 1, DType::F32, false);
    let dev = bf_dev("sm_121", 96);
    let (r, pfx) = ("fast_delta_rows", "#define FAST_DELTA_REC_BLK 3\n");
    let bad = "rec_min_blocks=0,rec_min_blocks=5,rec_v_tile=15,rec_v_tile=33";
    common::live::bad("fast_delta_rows", bad);
    let (sz_wy, sz_dec) = ([(Rows, 64)], [(Rows, 4)]);
    let kt = |g, sizes, d, nm| common::KnobTarget::new(g, sizes, d, Backend::Cuda, r, Some(nm));
    let sp = ["fast_delta_rows:rec_min_blocks=3"];
    kt(&g, &sz_wy, &dev, "fast_delta_prep").check_prefix(&sp, pfx, false);
    kt(&g, &sz_wy, &dev, "fast_delta_rec").check_prefix(&sp, pfx, true);
    kt(&g, &sz_dec, &dev, "fast_delta_rows").check_prefix(&sp, pfx, false);
    // sm_90 accepts rec_min_blocks=3.
    let (sm90, wy4) = (bf_dev("sm_90", 96), ["fast_delta_rows:wy_min_blocks=4"]);
    let sm90_kt = kt(&g, &sz_wy, &sm90, "fast_delta_rec");
    sm90_kt.check_prefix(&sp, pfx, true);
    sm90_kt.check_prefix(&wy4, "#define FAST_DELTA_WY_BLK 4\n", true);
    // rec_min_blocks overrides wy_min_blocks on rec while prep keeps wy.
    let p_wy = lower(&g, 0, &sz_wy, &with_knob(&dev, "wy_min_blocks=4")).unwrap();
    let d_both = with_knob(&dev, "wy_min_blocks=4;rec_min_blocks=1");
    let p_both = lower(&g, 0, &sz_wy, &d_both).unwrap();
    assert!(
        src_of(step_of(&p_both, "fast_delta_prep")).starts_with("#define FAST_DELTA_WY_BLK 4\n")
    );
    let rec_wy = step_of(&p_wy, "fast_delta_rec");
    let rec_both = step_of(&p_both, "fast_delta_rec");
    assert!(src_of(rec_both).starts_with("#define FAST_DELTA_REC_BLK 1\n"));
    assert_ne!(rec_wy.kernel.load_key(), rec_both.kernel.load_key());
    // rec_v_tile=16 emits FAST_DELTA_REC_V on sm_120 rows>=1024.
    let v16 = "#define FAST_DELTA_REC_V 16\n";
    let rec = |n, d| lower(&g, 0, &[(Rows, n)], d).unwrap();
    let d16 = with_knob(&dev, "rec_v_tile=16");
    let (p32, p16) = (rec(64, &dev), rec(64, &d16));
    let r32 = step_of(&p32, "fast_delta_rec");
    let r16 = step_of(&p16, "fast_delta_rec");
    assert!(!src_of(r32).contains(v16) && src_of(r16).contains(v16));
    assert_ne!(r32.kernel.load_key(), r16.kernel.load_key());
    let sm120 = bf_dev("sm_120", 96);
    assert!(!src_of(step_of(&rec(512, &sm120), "fast_delta_rec")).contains(v16));
    assert!(src_of(step_of(&rec(1024, &sm120), "fast_delta_rec")).contains(v16));
    // Plan Rows=32 drives rows= and chip= scoping on 2*Rows graph.
    let g2 = delta_graph(2, [4, 2, 128, 128], 2, DType::F32, false);
    let sz2 = [(Rows, 32)];
    kt(&g2, &sz2, &dev, "fast_delta_rec").check_scoped(
        "fast_delta_rows:rec_min_blocks=2",
        "#define FAST_DELTA_REC_BLK 2\n",
        &[
            ("rows=32..32,chip=sm_121", true),
            ("rows=64..64,chip=sm_121", false),
            ("rows=32..32,chip=sm_89", false),
        ],
    );
}

/// Sets decay to -40 in BF16 input and F32 reference.
fn hard_decay(x: &mut [Tensor; 7], r: &mut [Tensor; 7]) {
    let b40 = ((-40.0f32).to_bits() >> 16) as u16;
    let neg: Vec<u8> = (0..x[3].len()).flat_map(|_| b40.to_le_bytes()).collect();
    x[3] = Tensor::from_bytes(x[3].shape.clone(), DType::Bf16, &neg);
    r[3] = Tensor::f32(r[3].shape.clone(), vec![-40.0f32; r[3].len()]);
}

#[test]
fn fast_delta_wy_parity() {
    let p_bf = common::live::bf16_io(Pins::all(BF16_FORM));
    let lim = (5e-3, 0.9995);
    let low = |g: &Graph, n: usize, d: &Device| lower(g, 0, &[(Rows, n as u64)], d).unwrap();
    let Some(s) = common::gpu_runs(Backend::Cuda).filter(common::visible) else {
        return;
    };
    // Runs `p` once and checks it against the interpreter.
    let par = |p: Plan, g: &Graph, x: &[Tensor], r: &[Tensor], lbl: &str| {
        let w = want_of(g, &mut Store::default(), r);
        let got = common::run_step(open(p, &s).unwrap().as_mut(), x);
        chk(&got, &w, w.len(), lim, lbl);
    };
    let cdev = Device::guess(&s).with_compute(Compute::Bf16);
    let d_bf = [16usize, 16, 128, 128];
    let g_bf = delta_graph(1, d_bf.map(|v| v as u64), 1, DType::Bf16, false);
    let g_rf = delta_graph(1, d_bf.map(|v| v as u64), 1, DType::F32, false);
    let cdev_bf = cdev.clone().pinned(p_bf.clone());
    if !common::has_step(&low(&g_bf, 65, &cdev_bf), "fast_delta_prep") {
        return;
    }
    // Tails 1, 9, 17, decode follow-up, BF16 rec_v_tile=16.
    for (sd, n, knob) in [
        (71u64, 65usize, ""),
        (72, 73, ""),
        (73, 81, ""),
        (107, 73, "rec_v_tile=16"),
    ] {
        let (sl, po): (Vec<u32>, Vec<u32>) = (vec![0; n], (0..n as u32).collect());
        let dv = with_knob(&cdev_bf, knob);
        let p_plan = low(&g_bf, n, &dv);
        let _ = step_of(&p_plan, "fast_delta_prep");
        let (bi, br) = batch(d_bf, &sl, &po, true, DType::Bf16, sd);
        let mut st = Store::default();
        let wb = want_of(&g_rf, &mut st, &br);
        let mut r_bf = open(p_plan.clone(), &s).unwrap();
        let gb = common::run_step(r_bf.as_mut(), &bi);
        chk(&gb, &wb, wb.len(), lim, &format!("wy_bf16_{n}_{knob}"));
        if n == 73 {
            r_bf.replan(&low(&g_bf, 1, &dv)).unwrap();
            let (di, dr) = batch(d_bf, &[0], &[73], true, DType::Bf16, sd + 2);
            let wd = want_of(&g_rf, &mut st, &dr);
            let gd = common::run_step(r_bf.as_mut(), &di);
            chk(&gd, &wd, wd.len(), lim, &format!("wy_bf16_dec_{knob}"));
        }
        if n == 81 {
            let (mut ui, mut ur) = (bi, br);
            hard_decay(&mut ui, &mut ur);
            par(p_plan, &g_rf, &ui, &ur, "wy_bf16_underflow");
        }
    }
    // F32 GQA odd widths, underflow, and odd rec_v_tile=16.
    let (d_odd, n) = ([4usize, 2, 127, 65], 73usize);
    let (sl, po): (Vec<u32>, Vec<u32>) = (vec![0; n], (0..n as u32).collect());
    let g_odd = delta_graph(1, d_odd.map(|v| v as u64), 1, DType::F32, false);
    let p_odd = low(&g_odd, n, &cdev);
    let _ = step_of(&p_odd, "fast_delta_prep");
    let (mut oi, _) = batch(d_odd, &sl, &po, true, DType::F32, 75);
    par(p_odd.clone(), &g_odd, &oi, &oi, "wy_odd_73");
    let (vi, _) = batch(d_odd, &sl, &po, true, DType::F32, 123);
    let p_vo = low(&g_odd, n, &with_knob(&cdev, "rec_v_tile=16"));
    par(p_vo, &g_odd, &vi, &vi, "wy_vt16_odd");
    oi[3] = Tensor::f32(oi[3].shape.clone(), vec![-40.0f32; oi[3].len()]);
    par(p_odd, &g_odd, &oi, &oi, "wy_underflow");
    // Scalar decay through the WY path in F32 and BF16.
    let gs = ragged_delta(2, [8, 4, 128, 128], 128);
    let ps = low(&gs, n, &with_knob(&cdev, "scalar_wy=1"));
    let _ = step_of(&ps, "fast_delta_prep");
    let (si, _) = batch([8, 4, 128, 128], &sl, &po, false, DType::F32, 81);
    par(ps, &gs, &si, &si, "wy_sc");
    let gs_bf = delta_graph(2, [8, 4, 128, 128], 1, DType::Bf16, true);
    let ps_bf = low(&gs_bf, n, &with_knob(&cdev_bf, "scalar_wy=1"));
    let _ = step_of(&ps_bf, "fast_delta_prep");
    let (mut sbi, mut sbr) = batch([8, 4, 128, 128], &sl, &po, false, DType::Bf16, 82);
    par(ps_bf.clone(), &gs, &sbi, &sbr, "wy_sc_bf16");
    hard_decay(&mut sbi, &mut sbr);
    par(ps_bf, &gs, &sbi, &sbr, "wy_sc_bf16_underflow");
}

#[test]
fn fast_delta_multislot_selection() {
    let mut plat = common::test_platform("cuda", "sm_121", 96 * 1024);
    plat.bandwidth = 273e9;
    let dev = Device::default().on(plat).with_compute(Compute::Bf16);
    use DType::{Bf16, F32};
    for (s, h, dt) in [(8, 64, Bf16), (1, 96, F32), (4, 96, F32)] {
        let g = delta_graph(s, [h, h, 128, 128], 1, dt, false);
        for rows in [1u64, 4, 8, 12, 16, 32, 64] {
            let p = lower(&g, 0, &[(Rows, rows)], &dev).expect("lower");
            let ks: Vec<_> = p.steps.iter().map(|x| x.kernel.name()).collect();
            let ok = ks.iter().any(|n| {
                n.starts_with("fast_delta_")
                    || *n == "cuda_delta_dec_fast"
                    || n.starts_with("cuda_delta_tree_wy")
            }) && !ks.contains(&"delta_rows");
            assert!(ok, "s={s} h={h} {dt:?} rows={rows}: got {ks:?}");
        }
    }
}
