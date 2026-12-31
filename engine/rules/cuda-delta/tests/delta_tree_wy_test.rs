//! Lowering, knob, and CUDA parity tests for `cuda_delta_tree_wy`.

use tessera_cuda_delta::tree_wy_vd::{
    TREE_ROOT, VD_BF16_COND_TOL, VD_BF16_COS_MIN, vd_bf16_close, verify_vd_bf16, verify_vd_special,
    verify_vd_tree,
};
use tessera_cuda_delta_hh as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::DType::{self, Bf16 as Bf, F16 as Fh, F32};
use tessera_graph::{Bf16, DimName, DimName::HeadDim, DimName::Rows, F16, Graph, Op};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_kernels as _;
use tessera_lower::Compute::{self, Bf16 as Cbf, Exact};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Arg, Backend, COMMIT, Device, GUESS, PEEK, Pins, Settings, lower};
use tessera_rule_cases::testing::cuda::{cuda_plat, step_entry, step_text};
use tessera_rule_cases::testing::live::bf16_io;
use tessera_rule_cases::testing::{close, gpu_runs, grid, retyped, to_f32, tuned, visible};
use tessera_run::{Run, open};
use tessera_testkit::{Noise, graphs::ragged_delta};
use tessera_tree_kda as _;

type T7 = [Tensor; 7];
const TWY: &str = "cuda_delta_tree_wy_128";
const TWY_CM: &str = "cuda_delta_tree_wy_128_commit";
const TWY_F: &str = "cuda_delta_tree_wy_128_fast";
const TWY_FCM: &str = "cuda_delta_tree_wy_128_fast_commit";
const TWY_VD: &str = "cuda_delta_tree_wy_128_vd";
const TWY_VD_CM: &str = "cuda_delta_tree_wy_128_vd_commit";
const TWY_ST: &str = "cuda_delta_tree_wy_128_stream";
fn dev(arch: &str, kb: usize, c: Compute, pins: Pins) -> Device {
    let mut p = Platform::preset("cuda", arch).unwrap();
    p.limits.group_bytes = kb * 1024;
    let d = Device::guess(&Settings::default()).on(p);
    d.with_compute(c).pinned(pins)
}
fn dg(s: u64, d: [u64; 4], dt: DType, odt: DType) -> Graph {
    retyped(ragged_delta(s, d, 128), dt, odt)
}
fn pack(sh: &[usize], dt: DType, xs: &[f32]) -> (Tensor, Tensor) {
    let f = |x: f32| match dt {
        Bf => (Bf16::from(x).0.to_le_bytes(), f32::from(Bf16::from(x))),
        _ => (F16::from(x).0.to_le_bytes(), f32::from(F16::from(x))),
    };
    let (b, r): (Vec<_>, Vec<_>) = xs.iter().map(|&x| f(x)).unzip();
    let t = Tensor::from_bytes(sh.into(), dt, b.as_flattened());
    (t, Tensor::f32(sh.into(), r))
}
fn vd_tree_g() -> Graph {
    use tessera_graph::DimName::{Heads, Hidden, KvHeads, Seqs};
    use tessera_graph::{Dim, EntryKind, Port, Role, TensorType};
    let (names, sizes) = ([Seqs, Heads, KvHeads, HeadDim, Hidden], [2, 4, 2, 128, 128]);
    let mut dims = vec![Dim::bounded(Rows, 64)];
    for (n, v) in names.into_iter().zip(sizes) {
        dims.push(Dim::fixed(n, v));
    }
    let m = tessera_trace::Model::new(dims);
    let port = |role, ty| Port { role, ty };
    let qk = || port(Role::Tokens, TensorType::new([Rows, KvHeads, HeadDim], Bf));
    let v = port(Role::Tokens, TensorType::new([Rows, Heads, Hidden], Bf));
    let dc = port(Role::Tokens, TensorType::new([Rows, Heads, HeadDim], Bf));
    let r = port(Role::Tokens, TensorType::new([Rows, Heads], Bf));
    let id = || port(Role::Slots, TensorType::new([Rows], DType::U32));
    let [q, k, v, dc, r, sl, po, pa] =
        m.entry(EntryKind::Step, [qk(), qk(), v, dc, r, id(), id(), id()]);
    let st = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], F32));
    let (sc, ids) = (1.0 / 128f32.sqrt(), [&sl, &po, &pa]);
    let o = m.delta_tree_rows(sc, &st, [&q, &k, &v], [&dc, &r], ids);
    m.finish([(Role::Logits, &o)])
}
/// First-step entry of `g` lowered at `sz`.
fn ent(g: &Graph, sz: &[(DimName, u64)], d: &Device) -> &'static str {
    step_entry(&lower(g, 0, sz, d).unwrap().steps[0])
}
fn batch(dm: [usize; 4], sl: &[u32], po: &[u32], dt: DType, sd: i64) -> (T7, T7) {
    let ([h, kh, dk, dv], n, sp) = (dm, sl.len(), usize::from(sd < 0));
    let mut r = Noise(sd.unsigned_abs());
    let mut mk = |sh: &[usize], a: f32, b: f32, e: usize| {
        let f = |x: f32| a + b * [x, x.abs(), x * x][e];
        let v: Vec<_> = (0..sh.iter().product()).map(|_| f(r.draw())).collect();
        pack(sh, dt, &v)
    };
    let (qt, qr) = mk(&[n, kh, dk], 0.0, [0.1, 0.15][sp], 0);
    let (kt, kr) = mk(&[n, kh, dk], 0.0, [0.08, 0.15][sp], 0);
    let (vt, vr) = mk(&[n, h, dv], 0.0, [0.25, 1.5][sp], 0);
    let (gt, gr) = mk(&[n, h], [-0.05, -0.01][sp], [-0.15, -14.0][sp], 1 + sp);
    let (bt, br) = mk(&[n, h], [0.1, 0.05][sp], [0.2, 0.9][sp], 1);
    let u = |xs: &[u32]| Tensor::u32(vec![n], xs.into());
    let (s, p) = (u(sl), u(po));
    let a = [qt, kt, vt, gt, bt, s.clone(), p.clone()];
    (a, [qr, kr, vr, gr, br, s, p])
}
fn take(rf: &T7, rs: &[usize]) -> T7 {
    std::array::from_fn(|j| {
        let (b, mut sh) = (rf[j].bytes(), rf[j].shape.clone());
        let (rw, mut v) = (b.len() / sh[0], vec![]);
        sh[0] = rs.len();
        rs.iter().for_each(|&i| v.extend(&b[i * rw..][..rw]));
        Tensor::from_bytes(sh, rf[j].dtype(), &v)
    })
}
fn rok(r: &mut dyn Run, gr: &Graph, st: &mut Store, xy: &(T7, T7), t: &str) {
    let g = to_f32(&r.run(&xy.0.each_ref().map(Tensor::view)).unwrap()[0]);
    let y = run_kept(gr, &[], st, 0, &xy.1).unwrap();
    close(&g, y[0].floats().unwrap(), 8e-3, 0.999, t);
}

#[test]
fn twy_cuda_parity() {
    let pin = |f, o| Pins::all(f).activations(f).outputs(o);
    let (p_bf, q4) = (pin(BF16_FORM, BF16_FORM), dg(1, [32, 16, 128, 128], Bf, Bf));
    let d1 = |p| dev("sm_121", 48, Cbf, p);
    let (mut s1, mut s0) = (d1(p_bf.clone()), dev("sm_120", 48, Cbf, p_bf.clone()));
    s1.knobs.parse("fast_delta_rows:scalar_wy=0").unwrap();
    s0.knobs.parse("fast_delta_rows:scalar_wy=0").unwrap();
    let lo = |g: &Graph, sz: &[(_, u64)], d: &Device| lower(g, 0, sz, d);
    let hit = |g: &Graph, r, d: &Device, w| {
        lo(g, &[(Rows, r)], d).is_ok_and(|p| p.steps[0].kernel.source().entry() == w)
    };
    assert!(hit(&q4, 4, &s1, TWY_F) && hit(&q4, 4, &s0, TWY_F));
    let _ = [16, 32, 64].map(|r| assert!(hit(&q4, r, &s1, TWY) && hit(&q4, r, &s0, TWY)));
    assert!(!hit(&q4, 1, &s1, TWY_F) && !hit(&q4, 2, &s1, TWY_F));
    // Low-SMEM fast entry fits 12 KB and compacts grids.
    let q4_16 = dg(16, [32, 16, 128, 128], Bf, Bf);
    let pk24 = lo(&q4_16, &[(Rows, 24), (PEEK, 1)], &s1).unwrap();
    let cm24 = pk24.commit().start;
    assert_eq!(
        (step_entry(&pk24.steps[0]), step_entry(&pk24.steps[cm24])),
        (TWY_F, TWY_FCM)
    );
    assert_eq!(
        (grid(&pk24.steps[0]), grid(&pk24.steps[cm24])),
        ((1024, 1, 128), (1024, 1, 128))
    );
    assert!(step_text(&pk24.steps[0]).contains("TWY_FAST_GROUPS 8\n"));
    let d_f0 = tuned(&s1, &["cuda_delta_tree_wy:fast_max_rows=0"]);
    let pk24_0 = lo(&q4_16, &[(Rows, 24), (PEEK, 1)], &d_f0).unwrap();
    assert_eq!(
        (step_entry(&pk24_0.steps[0]), grid(&pk24_0.steps[0])),
        (TWY, (2048, 1, 128))
    );
    assert_ne!(
        pk24.steps[0].kernel.load_key(),
        pk24_0.steps[0].kernel.load_key()
    );
    let d10 = dev("sm_121", 10, Cbf, p_bf.clone()).without("fast_delta_rows");
    let d9 = dev("sm_121", 9, Cbf, p_bf.clone()).without("fast_delta_rows");
    assert!(hit(&q4, 4, &d10, TWY_F) && !hit(&q4, 4, &d9, TWY_F));
    for r in [128u64, 4096] {
        for d in [&s1, &s0] {
            let p = lo(&q4, &[(Rows, r)], d).unwrap();
            assert!(p.steps.len() == 1 && step_entry(&p.steps[0]) == TWY_ST);
        }
    }
    let d_p0 = tuned(&s1, &["cuda_delta_tree_wy:prep_min_rows=0"]);
    assert!(hit(&q4, 128, &d_p0, TWY));
    let pk128 = lo(&q4, &[(Rows, 128), (PEEK, 1)], &s1).unwrap();
    let e128 = |i: usize| step_entry(&pk128.steps[i]);
    assert!(e128(0) == TWY && e128(pk128.commit().start) == TWY_CM);
    let pf16 = Pins::all(named("f16").unwrap()).outputs(BF16_FORM);
    let (d16, d_mx) = (d1(pf16.clone()), d1(pin(BF16_FORM, F32_FORM)));
    let (d4, dm) = ([4, 2, 128, 128], [4, 2, 128, 128usize]);
    assert!(hit(&dg(2, [4, 2, 128, 24], Fh, Bf), 16, &d16, TWY));
    assert!(hit(&dg(1, [32, 16, 128, 128], Bf, F32), 16, &d_mx, TWY));
    let no_d = |a, kb, c| !hit(&q4, 16, &dev(a, kb, c, p_bf.clone()), TWY);
    assert!(no_d("sm_121", 48, Exact) && no_d("sm_75", 48, Cbf));
    assert!(!no_d("sm_121", 32, Cbf) && no_d("sm_121", 31, Cbf));
    let vd_g = |mut g: Graph, sc: Option<f32>| {
        g.entries[0].inputs[3].ty.shape.0.push(HeadDim.into());
        g.nodes[3].ty.shape.0.push(HeadDim.into());
        for n in &mut g.nodes {
            if let (Some(s), Op::Delta(d)) = (sc, &mut n.op) {
                d.scale = s;
            }
        }
        g
    };
    let gvd = vd_g(dg(2, [4, 2, 128, 128], Bf, Bf), None);
    let gvt = vd_tree_g();
    let no_g = |dm| !hit(&dg(2, dm, Bf, Bf), 16, &s1, TWY);
    // Bar `fast_delta_rows` to test vector-decay tree WY.
    let s1_vd = s1.clone().without("fast_delta_rows");
    assert!(hit(&gvd, 16, &s1_vd, TWY_VD));
    let tv = lo(&gvt, &[(Rows, 16)], &s1_vd).unwrap();
    assert_ne!(step_entry(&tv.steps[0]), TWY_VD);
    assert!(no_g([4, 2, 64, 128]) && no_g([4, 2, 128, 20]));
    let pk_vd = lo(&gvd, &[(Rows, 16), (PEEK, 1)], &s1_vd).unwrap();
    assert_eq!(step_entry(&pk_vd.steps[0]), TWY_VD);
    assert_eq!(step_entry(&pk_vd.steps[pk_vd.commit().start]), TWY_VD_CM);
    let no_v = |a, kb, c| {
        let d = dev(a, kb, c, p_bf.clone()).without("fast_delta_rows");
        !hit(&gvd, 16, &d, TWY_VD)
    };
    assert!(no_v("sm_75", 48, Cbf) && no_v("sm_121", 48, Exact) && no_v("sm_121", 47, Cbf));
    let (q30, g20) = (dg(30, [32, 16, 128, 128], Bf, Bf), GUESS * 0.20);
    let g_of = |g, sz, d| lo(g, sz, d).unwrap().steps[0].kernel.guess();
    assert!(g_of(&q30, &[(Rows, 8)], &s1) > g20 && g_of(&q30, &[(Rows, 17)], &s1) < g20);
    assert!(g_of(&q30, &[(Rows, 16), (PEEK, 1)], &s1) < g20 && g_of(&q4, &[(Rows, 4)], &s1) < g20);
    let a0 = "cuda_delta_tree_wy:min_rows=2";
    let all = [a0, "cuda_delta_tree_wy:min_slot_rows=0"];
    let (td, d_all) = (|d, s| tuned(d, &[s]), tuned(&s1, &all));
    assert!(hit(&q4, 2, &d_all, TWY_F) && g_of(&q30, &[(Rows, 8)], &d_all) < g20);
    let pk = lo(&q4, &[(Rows, 16), (PEEK, 1)], &s1).unwrap();
    let cm = pk.commit().start;
    let av = |i: usize| pk.steps[i].kernel.launches(&pk.steps[i])[0].args[16].clone();
    let iv = |i, v: u32| matches!(av(i), Arg::Value(b) if b.as_slice() == v.to_ne_bytes());
    assert!(step_entry(&pk.steps[0]) == TWY && step_entry(&pk.steps[cm]) == TWY_CM);
    assert!(iv(0, 0) && iv(cm, 1));
    // Vector-decay defers to fast_delta_rows unless vd_prefer=1.
    let szs = |r: u64, peek: usize| [(Rows, r), (PEEK, 1)][..1 + peek].to_vec();
    for dev in [&s1, &tuned(&s1, &all)] {
        for (r, peek) in [(16, 0), (16, 1), (48, 1), (512, 0)] {
            assert_ne!(ent(&gvd, &szs(r, peek), dev), TWY_VD, "{r} {peek}");
        }
    }
    let vd_on = td(&s1, "cuda_delta_tree_wy:vd_prefer=1");
    assert_eq!(ent(&gvd, &szs(16, 1), &vd_on), TWY_VD);
    // Chip-modeled devices must also defer vector-decay sites by default.
    let gvd_big = vd_g(dg(8, [64, 32, 128, 128], Bf, Bf), None);
    for plat in [
        cuda_plat("sm_121", 48, 273e9, 99 * 1024),
        cuda_plat("sm_120", 170, 1792e9, 99 * 1024),
    ] {
        let chip_dev = Device::default()
            .on(plat)
            .with_compute(Cbf)
            .pinned(p_bf.clone());
        for g in [&gvd, &gvd_big] {
            for r in [4, 8, 16, 40, 63, 64, 512] {
                assert_ne!(ent(g, &[(Rows, r)], &chip_dev), TWY_VD, "chip {r}");
            }
            for r in [16, 48] {
                assert_ne!(ent(g, &szs(r, 1), &chip_dev), TWY_VD, "chip peek {r}");
            }
        }
        let chip_vd = tuned(&chip_dev, &["cuda_delta_tree_wy:vd_prefer=1"]);
        assert_eq!(ent(&gvd, &szs(16, 1), &chip_vd), TWY_VD);
        let chip_sw0 = tuned(&chip_dev, &["fast_delta_rows:scalar_wy=0"]);
        let p4k = lo(&q4, &[(Rows, 4096)], &chip_sw0).unwrap();
        assert!(p4k.steps.len() == 1 && step_entry(&p4k.steps[0]) == TWY_ST);
        let chip_only = chip_dev.without("fast_delta_rows");
        assert_eq!(ent(&gvd, &[(Rows, 16)], &chip_only), TWY_VD);
    }
    let d_m = td(&s1, "cuda_delta_tree_wy:min_rows=8");
    let cap = "cuda_delta_tree_wy:max_rows=16,chip=sm_121";
    assert!(!hit(&q4, 4, &d_m, TWY_F) && hit(&q4, 8, &d_m, TWY_F));
    assert!(!hit(&q4, 32, &td(&s1, cap), TWY) && hit(&q4, 32, &td(&s0, cap), TWY));
    let txt = |d| step_text(&lo(&q4, &[(Rows, 16)], d).unwrap().steps[0]);
    assert!(txt(&s1).contains("TWY_GROUPS 3\n"));
    assert!(txt(&td(&s1, "delta_tree_wy:twy_groups=1")).contains("TWY_GROUPS 1\n"));
    let ptxt = |d| step_text(&lo(&q4, &[(Rows, 128)], d).unwrap().steps[0]);
    assert!(ptxt(&s1).contains("TWY_WIDE 1\n") && ptxt(&s0).contains("TWY_WIDE 0\n"));
    assert!(ptxt(&td(&s1, "delta_tree_wy:twy_wide=0")).contains("TWY_WIDE 0\n"));
    let gvwr = vd_g(ragged_delta(1, [1, 1, 128, 128], 128), Some(1.0));
    let gvw = retyped(gvwr.clone(), F32, Bf);
    let d_fb0 = d1(pin(F32_FORM, BF16_FORM)).without("fast_delta_rows");
    let wkn = [
        (1, "delta_tree_wy:twy_wide=1"),
        (0, "delta_tree_wy:twy_wide=0"),
    ];
    for (w, kn) in wkn {
        let p = lo(&gvw, &[(Rows, 17), (PEEK, 1)], &td(&d_fb0, kn)).unwrap();
        let cm = p.commit().start;
        assert!(step_entry(&p.steps[0]) == TWY_VD && step_entry(&p.steps[cm]) == TWY_VD_CM);
        assert!(step_text(&p.steps[cm]).contains(&format!("TWY_WIDE {w}\n")));
    }
    let Some(set) = gpu_runs(Backend::Cuda).filter(visible) else {
        return;
    };
    let base = tuned(&Device::guess(&set).with_compute(Cbf), &all)
        .without("fast_delta_rows")
        .without("fast_delta_prep");
    let (d_bf, d_f16) = (base.clone().pinned(p_bf), base.clone().pinned(pf16));
    let d_mx = base.clone().pinned(pin(BF16_FORM, F32_FORM));
    let d_fb = base.pinned(pin(F32_FORM, BF16_FORM));
    let (g_bf, g_ref) = (dg(4, d4, Bf, Bf), ragged_delta(4, d4, 128));
    let lp = |n: usize| lo(&g_bf, &[(Rows, n as u64)], &d_bf).unwrap();
    let (mut st, mut run) = (Store::default(), open(lp(16), &set).unwrap());
    let seq = |n, off| (off..off + n as u32).collect::<Vec<_>>();
    for (i, n) in [16usize, 2, 3, 33, 48, 64, 33, 80].into_iter().enumerate() {
        let (div, off) = (if n <= 3 || i >= 6 { 1 } else { 2 }, 100 * u32::from(i > 0));
        let sl: Vec<u32> = (0..n).map(|r| (r % div) as u32).collect();
        let mut po: Vec<u32> = (0..n).map(|r| (r / div) as u32 + off).collect();
        (n >= 33 && i < 6).then(|| (po[10], po[12], po[24]) = (po[8], 0, 0));
        let (xy, p) = (batch(dm, &sl, &po, Bf, 100 + i as i64), lp(n));
        assert_eq!(step_entry(&p.steps[0]), if n <= 8 { TWY_F } else { TWY });
        run.replan(&p).unwrap();
        rok(run.as_mut(), &g_ref, &mut st, &xy, &format!("ml_{i}_{n}"));
    }
    let (s16, p16): (Vec<_>, Vec<_>) = (0..256u32).map(|r| (r / 16, r % 16)).unzip();
    let gbi = retyped(ragged_delta(16, d4, 256), Bf, Bf);
    let dbi = td(&d_bf, "cuda_delta_tree_wy:prep_min_rows=0");
    let b16 = batch(dm, &s16, &p16, Bf, 901).0;
    let bir = |n| {
        let x = take(&b16, &(0..n).collect::<Vec<_>>());
        let mut r = open(lo(&gbi, &[(Rows, n as u64)], &dbi).unwrap(), &set).unwrap();
        to_f32(&r.run(&x.each_ref().map(Tensor::view)).unwrap()[0])
    };
    let y1 = bir(16);
    assert!([64, 128, 256].iter().all(|&n| bir(n)[..y1.len()] == y1[..]));
    let (p4, b4) = (lp(4), |off, sd| batch(dm, &[0; 4], &seq(4, off), Bf, sd));
    let ok = |g: &[f32], w: &[f32], t: &str| close(g, w, 8e-3, 0.999, t);
    let (p0, mut p1, p2) = (seq(16, 200), seq(24, 210), seq(16, 235));
    p1[19] = p1[18];
    for (pos, k, sd, tag) in [
        (p0, 6, 201, "cm"),
        (p1, 22, 205, "cm22"),
        (p2, 2, 207, "cm2"),
    ] {
        let (n, rs) = (pos.len(), (0..k).collect::<Vec<_>>());
        let bx = batch(dm, &vec![0; n], &pos, Bf, sd);
        let px = lo(&g_bf, &[(Rows, n as u64), (PEEK, 1)], &d_bf).unwrap();
        assert_eq!(step_entry(&px.steps[px.commit().start]), TWY_FCM);
        run.replan(&px).unwrap();
        run.feed(&bx.0.each_ref().map(Tensor::view)).unwrap();
        run.submit(run.plan().forward()).unwrap();
        if k == 6 {
            let gp = to_f32(&run.read(run.plan().outputs[0].slot).unwrap());
            let wp = run_kept(&g_ref, &[], &mut st.clone(), 0, &bx.1).unwrap();
            ok(&gp, wp[0].floats().unwrap(), "peek");
        }
        run.bind(COMMIT, k as u32);
        run.submit(px.commit()).unwrap();
        run_kept(&g_ref, &[], &mut st, 0, &take(&bx.1, &rs)).unwrap();
        let nx = b4(pos[k - 1] + 1, sd + 1);
        run.replan(&p4).unwrap();
        rok(run.as_mut(), &g_ref, &mut st, &nx, tag);
    }
    // Multi-slot persistent stride, tile rollover, and static-grid graph safety.
    let g16_r = ragged_delta(16, d4, 128);
    let g16 = retyped(g16_r.clone(), Bf, Bf);
    let d_fs4 = td(&d_bf, "cuda_delta_tree_wy:fast_slots=4");
    for (n, sls, per, keep, tag) in [
        (24usize, &[0u32, 3, 7, 12][..], 6u32, 20usize, "ms16_c4"),
        (64, &(0..16u32).collect::<Vec<_>>()[..], 4, 48, "ms16_c16"),
    ] {
        let mut sl = Vec::with_capacity(n);
        let mut po = Vec::with_capacity(n);
        for &s in sls {
            for k in 0..per {
                sl.push(s);
                po.push(k);
            }
        }
        po[1] = po[0];
        let bx = batch(dm, &sl, &po, Bf, 950 + n as i64);
        let px = lo(&g16, &[(Rows, n as u64), (PEEK, 1)], &d_fs4).unwrap();
        let cm = px.commit().start;
        assert_eq!(
            (step_entry(&px.steps[0]), step_entry(&px.steps[cm])),
            (TWY_F, TWY_FCM)
        );
        let mut r16 = open(px.clone(), &set).unwrap();
        let mut s16 = Store::default();
        r16.feed(&bx.0.each_ref().map(Tensor::view)).unwrap();
        r16.submit(px.forward()).unwrap();
        let gp = to_f32(&r16.read(px.outputs[0].slot).unwrap());
        let wp = run_kept(&g16_r, &[], &mut s16.clone(), 0, &bx.1).unwrap();
        ok(&gp, wp[0].floats().unwrap(), &format!("{tag}_pk"));
        r16.bind(COMMIT, 0);
        r16.submit(px.commit()).unwrap();
        r16.bind(COMMIT, keep as u32);
        r16.submit(px.commit()).unwrap();
        run_kept(
            &g16_r,
            &[],
            &mut s16,
            0,
            &take(&bx.1, &(0..keep).collect::<Vec<_>>()),
        )
        .unwrap();
        // Replay same static plan with single-slot 24/64 rows (multi-tile rollover).
        let mut po_s = seq(n, 20);
        po_s[8] = po_s[7];
        po_s[12] = 0;
        let bs = batch(dm, &vec![3; n], &po_s, Bf, 990 + n as i64);
        r16.feed(&bs.0.each_ref().map(Tensor::view)).unwrap();
        r16.submit(px.forward()).unwrap();
        let gs = to_f32(&r16.read(px.outputs[0].slot).unwrap());
        let ws = run_kept(&g16_r, &[], &mut s16.clone(), 0, &bs.1).unwrap();
        ok(&gs, ws[0].floats().unwrap(), &format!("{tag}_replay"));
    }
    let (so, po) = ([1, u32::MAX, 2, u32::MAX], [u32::MAX, 0, 0, 0]);
    let oor = batch(dm, &so, &po, Bf, 301);
    let wo = run_kept(&g_ref, &[], &mut st, 0, &take(&oor.1, &[0, 2])).unwrap();
    let oy = to_f32(&run.run(&oor.0.each_ref().map(Tensor::view)).unwrap()[0]);
    let wf = wo[0].floats().unwrap();
    ok(&oy[..512], &wf[..512], "oor0");
    ok(&oy[1024..1536], &wf[512..1024], "oor2");
    let (mut fg, mut fk) = (b4(210, 501), b4(214, 502));
    (fg.0[3], fg.1[3]) = pack(&[4, 4], Bf, &[0.05; 16]);
    rok(run.as_mut(), &g_ref, &mut st, &fg, "fb_g");
    let mut qk = vec![0.0; 8 * 128];
    (0..4).for_each(|r| (qk[r * 256 + r], qk[r * 256 + 128 + r]) = (2.0, 2.0));
    let ((q1, q2), (b1, b2)) = (pack(&[4, 2, 128], Bf, &qk), pack(&[4, 4], Bf, &[1.0; 16]));
    (fk.0[0], fk.0[1], fk.1[0], fk.1[1], fk.0[4], fk.1[4]) =
        (q1.clone(), q1, q2.clone(), q2, b1, b2);
    rok(run.as_mut(), &g_ref, &mut st, &fk, "fb_kk");
    rok(run.as_mut(), &g_ref, &mut st, &b4(218, 503), "fb_after");
    let mut hf = batch(dm, &[0; 32], &seq(32, 222), Bf, 504);
    let hg = |i| [-120.0, -0.05, -0.05, -0.05][i % 4] - 200.0 * f32::from(i == 21 || i == 69);
    (hf.0[3], hf.1[3]) = pack(&[32, 4], Bf, &(0..128usize).map(hg).collect::<Vec<_>>());
    run.replan(&lp(32)).unwrap();
    rok(run.as_mut(), &g_ref, &mut st, &hf, "hard_forget");
    let (q4d, f16d) = ([32u64, 16, 128, 128], [4, 2, 128, 24]);
    for (tag, d_u, dt, odt, d4, n, sd) in [
        ("f16_w24", &d_f16, Fh, Bf, f16d, 16usize, 401i64),
        ("mx_q4", &d_mx, Bf, F32, q4d, 16, 401),
        ("q4_s12", &d_bf, Bf, Bf, q4d, 12, -401),
        ("q4_s41", &d_bf, Bf, Bf, q4d, 41, -402),
    ] {
        let (gi, gr) = (dg(2, d4, dt, odt), ragged_delta(2, d4, 64));
        let xy = batch(d4.map(|x| x as usize), &vec![0; n], &seq(n, 0), dt, sd);
        let p = lo(&gi, &[(Rows, n as u64)], d_u).unwrap();
        assert_eq!(step_entry(&p.steps[0]), if n <= 8 { TWY_F } else { TWY });
        let mut r = open(p, &set).unwrap();
        rok(&mut *r, &gr, &mut Store::default(), &xy, tag);
    }
    // One-pass parity across skip, tail, fallback, continuation.
    let g_spr = ragged_delta(4, d4, 256);
    let g_sp = retyped(g_spr.clone(), Bf, Bf);
    for (w, w_kn) in wkn {
        let (dw, t) = (td(&d_bf, w_kn), |s: &str| format!("sp_w{w}_{s}"));
        let p128 = lo(&g_sp, &[(Rows, 128)], &dw).unwrap();
        assert_eq!(step_entry(&p128.steps[0]), TWY_ST);
        let (mut sp_st, mut sp_run) = (Store::default(), open(p128.clone(), &set).unwrap());
        let sl_2s: Vec<u32> = (0..128).map(|r| u32::from(r >= 64)).collect();
        let po_2s: Vec<u32> = (0..128).map(|r| (r % 64) as u32).collect();
        let b2s = batch(dm, &sl_2s, &po_2s, Bf, 701);
        rok(sp_run.as_mut(), &g_spr, &mut sp_st, &b2s, &t("2s"));
        let p131 = lo(&g_sp, &[(Rows, 131)], &dw).unwrap();
        assert_eq!(step_entry(&p131.steps[0]), TWY_ST);
        sp_run.replan(&p131).unwrap();
        let b131 = batch(dm, &vec![0; 131], &seq(131, 64), Bf, 702);
        rok(sp_run.as_mut(), &g_spr, &mut sp_st, &b131, &t("131"));
        let mut sl_rag: Vec<u32> = (0..128)
            .map(|r| match r {
                0..32 => 0,
                32..64 => (r % 2) as u32,
                64..96 => 1,
                _ => 0,
            })
            .collect();
        let mut po_rag: Vec<u32> = (0..128).map(|r| r as u32 + 300).collect();
        (sl_rag[40], po_rag[41], po_rag[64], po_rag[98]) = (2, po_rag[39], 0, 0);
        let mut rag = batch(dm, &sl_rag, &po_rag, Bf, 703);
        let g_bad: Vec<f32> = (0..128 * 4)
            .map(|i| if i / 4 < 32 { 0.05 } else { -0.1 })
            .collect();
        (rag.0[3], rag.1[3]) = pack(&[128, 4], Bf, &g_bad);
        sp_run.replan(&p128).unwrap();
        rok(sp_run.as_mut(), &g_spr, &mut sp_st, &rag, &t("rag"));
        let p4s = lo(&g_sp, &[(Rows, 4)], &dw).unwrap();
        let b4s = batch(dm, &[0; 4], &seq(4, 500), Bf, 704);
        sp_run.replan(&p4s).unwrap();
        rok(sp_run.as_mut(), &g_spr, &mut sp_st, &b4s, &t("cont"));
    }
    // One-pass formats, partial panels, and two scan windows.
    for (tag, d_u, dt, odt, d4, n) in [
        ("sp_f16_w24", &d_f16, Fh, Bf, [4u64, 2, 128, 24], 160usize),
        ("sp_mx_w136", &d_mx, Bf, F32, [4, 2, 128, 136], 141),
        ("sp_win_w40", &d_bf, Bf, Bf, [2, 1, 128, 40], 4177),
    ] {
        let gr = ragged_delta(2, d4, 4224);
        let gi = retyped(gr.clone(), dt, odt);
        let sl: Vec<u32> = (0..n).map(|r| u32::from(r >= n - 70)).collect();
        let po: Vec<u32> = (0..n).map(|r| (r % (n - 70)) as u32).collect();
        let xy = batch(d4.map(|x| x as usize), &sl, &po, dt, 801);
        for (_, kn) in wkn {
            let p = lo(&gi, &[(Rows, n as u64)], &td(d_u, kn)).unwrap();
            assert_eq!(step_entry(&p.steps[0]), TWY_ST);
            let mut r = open(p, &set).unwrap();
            rok(&mut *r, &gr, &mut Store::default(), &xy, tag);
        }
    }
    // Vector-decay WY device parity across cutoff, commit, special decays.
    let gvr = vd_g(ragged_delta(2, d4, 128), None);
    let lv = |n| lo(&gvd, &[(Rows, n as u64)], &d_bf).unwrap();
    let vdb = |n: usize, off: u32, sd: i64, f: Option<f32>| {
        let mut xy = batch(dm, &vec![0; n], &seq(n, off), Bf, sd);
        let mut r = Noise(sd as u64 + 77);
        let g = (0..n * 512).map(|_| f.unwrap_or(-0.02 - 2.0 * r.draw().abs()));
        (xy.0[3], xy.1[3]) = pack(&[n, 4, 128], Bf, &g.collect::<Vec<_>>());
        xy
    };
    let (mut svd, mut rvd) = (Store::default(), open(lv(16), &set).unwrap());
    let ni = Some(f32::NEG_INFINITY);
    for (n, off, sd, f, tag) in [
        (3, 0, 601, None, "v3"),
        (4, 3, 602, None, "v4"),
        (4, 7, 603, Some(0.0), "v4_store_z"),
        (16, 11, 604, None, "v16"),
        (3, 27, 605, ni, "vi3"),
        (4, 30, 606, ni, "vi4"),
        (4, 34, 607, Some(-120.0), "vh4"),
        (4, 38, 608, Some(0.05), "vp4"),
    ] {
        let p = lv(n);
        assert_eq!(step_entry(&p.steps[0]), TWY_VD);
        rvd.replan(&p).unwrap();
        let mut bx = vdb(n, off, sd, f);
        if tag == "v4_store_z" {
            // Stateful forward (store=1, beta=0) exercises row_save writeback.
            (bx.0[4], bx.1[4]) = pack(&[4, 4], Bf, &[0.0; 16]);
        }
        rok(rvd.as_mut(), &gvr, &mut svd, &bx, tag);
    }
    // Sparse vector-decay cancellation and residual regressions.
    let pkv = lo(&gvd, &[(Rows, 8), (PEEK, 1)], &d_bf).unwrap();
    assert_eq!(step_entry(&pkv.steps[pkv.commit().start]), TWY_VD_CM);
    let do_cm = |r: &mut dyn Run, x: &T7, k: u32| {
        r.feed(&x.each_ref().map(Tensor::view)).unwrap();
        r.submit(r.plan().forward()).unwrap();
        r.bind(COMMIT, k);
        r.submit(r.plan().commit()).unwrap();
    };
    let cm_vd = |rvd: &mut dyn Run, svd: &mut Store, bx: &(T7, T7), k: usize| {
        rvd.replan(&pkv).unwrap();
        do_cm(rvd, &bx.0, k as u32);
        run_kept(&gvr, &[], svd, 0, &take(&bx.1, &(0..k).collect::<Vec<_>>())).unwrap();
    };
    cm_vd(rvd.as_mut(), &mut svd, &vdb(8, 40, 608, None), 5);
    rvd.replan(&lv(4)).unwrap();
    rok(rvd.as_mut(), &gvr, &mut svd, &vdb(4, 45, 609, None), "vcm");
    let mk_vd = |n: usize, off: u32, pts: &[(usize, usize, f32)]| {
        let mut bx = vdb(n, off, 610, Some(0.0));
        for i in 0..5 {
            let h = if i < 2 { 2 } else { 4 };
            let sh = if i < 4 { vec![n, h, 128] } else { vec![n, 4] };
            let mut v = vec![0.0f32; sh.iter().product()];
            pts.iter().filter(|p| p.0 == i).for_each(|p| v[p.1] = p.2);
            (bx.0[i], bx.1[i]) = pack(&sh, Bf, &v);
        }
        bx
    };
    let s2_pts = |d: usize, s: f32| {
        let mut a = vec![(1, d, 1.0), (1, 256 + d, 0.5), (4, 0, 1.0), (4, 4, 2.0)];
        a.extend([(2, 0, 1024.0 * s), (2, 512, 262_144.0 * s)]);
        a
    };
    let qs_p: Vec<_> = (0..4)
        .flat_map(|r| [(0, r * 256, 1.0), (0, r * 256 + 1, 1.0), (4, r * 4, 1.0)])
        .collect();
    let mut ks_p: Vec<_> = (0..4).map(|r| (0, r * 256 + 2, 1.0)).collect();
    ks_p.extend([(1, 0, 1.0), (1, 1, 1.0), (1, 2, 1.0), (4, 0, 0.5)]);
    let mut u17_p = vec![(2, 0, 1.0), (2, 512, 2.0), (2, 8192, 2.03125)];
    for r in [0, 1, 16] {
        u17_p.extend([(0, r * 256, 1.0), (1, r * 256, 1.0), (4, r * 4, 1.0)]);
    }
    let e25 = 2.0f32.powi(-25);
    let mut cd_p = vec![(0, 0, 1.0), (0, 1, e25), (0, 8, 1.0), (4, 0, 0.5)];
    cd_p.extend([(1, 0, 1.0), (1, 1, 1.0), (1, 8, -1.0), (2, 0, 67_108_864.0)]);
    let mut s3_p = vec![(1, 0, 1.0), (1, 256, 0.5), (1, 512, 0.5), (4, 0, 1.0)];
    s3_p.extend([(2, 0, 4.0), (2, 512, 1024.0), (2, 1024, 262_144.0)]);
    s3_p.extend([(4, 4, 2.0), (4, 8, 2.0)]);
    let s2_p = s2_pts(1, -1.0);
    let mut sd_p = vec![(0, 0, 1.0), (1, 0, 1.0), (1, 257, 1.0), (4, 0, 1.0)];
    sd_p.extend([(2, 0, 16.0), (2, 512, -5.875), (4, 4, 1.0)]);
    let mut u4_p = vec![(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (4, 0, 1.0)];
    u4_p.push((1, 1, 2.0f32.powi(-9)));
    let su_p = [(0, 0, 1.0), (1, 0, 1.0), (2, 0, -16.0), (4, 0, 1.0)];
    let c4_p = [(0, 0, 1.0), (0, 1, 1.0), (3, 0, -1.0)];
    for &(n, off, pts, tag) in &[
        (2usize, 0u32, &sd_p[..], "v2_seed"),
        (4, 2, &c4_p[..], "v4_cancel"),
        (1, 0, &su_p[..], "v1_cq_seed"),
        (4, 1, &u4_p[..], "v4_cq_update"),
        (4, 0, &cd_p[..], "v4_cq_cancel"),
        (3, 0, &s3_p[..], "v3_s0_seed"),
        (2, 3, &s2_p[..], "v2_s1_seed"),
        (4, 5, &qs_p[..], "v4_qs_cancel"),
        (4, 9, &ks_p[..], "v4_ks_cancel"),
        (17, 0, &u17_p[..], "v17_u_cancel"),
    ] {
        rvd.replan(&lv(n)).unwrap();
        rok(rvd.as_mut(), &gvr, &mut svd, &mk_vd(n, off, pts), tag);
    }
    // Outgoing-state cancellation: both signs, ordinary and commit, non-reset read.
    let (p1, p2, p4, p33, rd) = (lv(1), lv(2), lv(4), lv(33), mk_vd(1, 6, &[(0, 0, 1.0)]));
    for (si, sgn) in [1.0f32, -1.0].into_iter().enumerate() {
        let sd = mk_vd(2, 0, &s2_pts(0, sgn));
        let p_up = [(1, 0, 1.0), (2, 0, sgn), (4, 0, 1.0)];
        for cm in [false, true] {
            rvd.replan(&p2).unwrap();
            rok(rvd.as_mut(), &gvr, &mut svd, &sd, "vos_sd");
            let up = mk_vd(if cm { 8 } else { 4 }, 2, &p_up);
            if cm {
                cm_vd(rvd.as_mut(), &mut svd, &up, 4);
            } else {
                rvd.replan(&p4).unwrap();
                rok(rvd.as_mut(), &gvr, &mut svd, &up, "vos_up");
            }
            rvd.replan(&p1).unwrap();
            rok(rvd.as_mut(), &gvr, &mut svd, &rd, &format!("vos_{si}_{cm}"));
        }
        rvd.replan(&p2).unwrap();
        rok(rvd.as_mut(), &gvr, &mut svd, &sd, "vos_sd33");
        let u33 = mk_vd(33, 2, &[p_up[0], p_up[1], p_up[2], (0, 8192, 1.0)]);
        rvd.replan(&p33).unwrap();
        rok(rvd.as_mut(), &gvr, &mut svd, &u33, &format!("vos33_{si}"));
    }
    // Long wide commit (zero first half, second-half read) + narrow control.
    let mk_w = |n: usize, off: u32, pts: &[(usize, usize, f32)]| -> T7 {
        let mut t = std::array::from_fn(|i| {
            let sh = if i < 4 { vec![n, 1, 128] } else { vec![n, 1] };
            let mut v = vec![0.0f32; sh.iter().product()];
            pts.iter().filter(|p| p.0 == i).for_each(|p| v[p.1] = p.2);
            Tensor::f32(sh, v)
        });
        t[5] = Tensor::u32(vec![n], vec![0; n]);
        t[6] = Tensor::u32(vec![n], seq(n, off));
        t
    };
    let mut wp = vec![(1, 0, 1.0), (1, 128, 1.0), (1, 129, 1.0), (4, 0, 1.0)];
    wp.extend([(2, 16, 262_656.0), (2, 144, 262_657.0), (4, 1, 1.0)]);
    let (w17, wrd) = (mk_w(17, 1, &wp), mk_w(1, 18, &[(0, 1, 1.0)]));
    let chk_w = |dw: &Device, n: usize, xb: &T7, rd: &T7, col: usize, want: f32, cm: bool| {
        let sz = [(Rows, n as u64), (PEEK, 1)];
        let p = lo(&gvw, &sz[..1 + usize::from(cm)], dw).unwrap();
        let (st, w_e) = [(0, TWY_VD), (p.commit().start, TWY_VD_CM)][usize::from(cm)];
        assert_eq!(step_entry(&p.steps[st]), w_e);
        let (mut sw, mut rw) = (Store::default(), open(p, &set).unwrap());
        if cm {
            do_cm(rw.as_mut(), xb, n as u32);
        } else {
            rw.run(&xb.each_ref().map(Tensor::view)).unwrap();
        }
        run_kept(&gvwr, &[], &mut sw, 0, xb).unwrap();
        rw.replan(&lo(&gvw, &[(Rows, 1)], dw).unwrap()).unwrap();
        let out = to_f32(&rw.run(&rd.each_ref().map(Tensor::view)).unwrap()[0]);
        let rf = run_kept(&gvwr, &[], &mut sw, 0, rd).unwrap();
        ok(&out, rf[0].floats().unwrap(), "vw");
        assert_eq!(out[col], want);
    };
    let (p26, m26) = (2.0f32.powi(26), 2.0f32.powi(-26));
    for (_, kn) in wkn {
        let dw = td(&d_fb, kn);
        chk_w(&dw, 17, &w17, &wrd, 16, 1.0, true);
        // Inverse-formation cancellation: 4-row, 17-row padded, 18-row cross-block + e2 read.
        for (n, [r0, r1, r2, r3]) in [(4, [0, 1, 2, 3]), (17, [0, 1, 2, 3]), (18, [0, 8, 16, 17])] {
            let [a, b, c, d] = [r0, r1, r2, r3].map(|r| r * 128);
            let mut p = vec![(1, a, 1.0), (1, a + 1, m26), (2, a, p26), (2, d, p26)];
            p.extend([(1, b, 1.0), (1, c, 1.0), (1, c + 1, 1.0)]);
            p.extend([(1, c + 2, 1.0), (1, d, 1.0)]);
            p.extend([(4, r0, 1.0), (4, r1, 1.0), (4, r2, 0.5), (4, r3, 1.0)]);
            let (xb, rd) = (mk_w(n, 0, &p), mk_w(1, n as u32, &[(0, 2, 1.0)]));
            let _ = [false, true].map(|cm| chk_w(&dw, n, &xb, &rd, 0, -0.5, cm));
        }
    }
}

#[test]
fn twy_stream_default_prefill() {
    let g = dg(16, [32, 16, 128, 128], Bf, Bf);
    let pins = bf16_io(Pins::all(BF16_FORM));
    for (arch, units, bw, wide, cols) in [
        ("sm_121", 48, 273e9, 1, 128),
        ("sm_120", 188, 1792e9, 0, 32),
    ] {
        let plat = cuda_plat(arch, units, bw, 99 * 1024);
        let d = Device::default()
            .on(plat)
            .with_compute(Cbf)
            .pinned(pins.clone());
        let low = |r: u64, d: &Device| lower(&g, 0, &[(Rows, r)], d).unwrap().steps;
        assert_ne!(step_entry(&low(127, &d)[0]), TWY_ST);
        for r in [128, 256, 512, 1024, 2048, 4096] {
            let (st, flip) = (low(r, &d), format!("delta_tree_wy:twy_wide={}", 1 - wide));
            assert!(st.len() == 1 && step_entry(&st[0]) == TWY_ST, "{arch} {r}");
            assert!(step_text(&st[0]).contains(&format!("TWY_WIDE {wide}\n")));
            assert!(step_text(&st[0]).contains("TWY_IO 1365\n"));
            let (blocks, per) = (16 * 32 * 128 / cols, [256, 384][wide]);
            assert_eq!(grid(&st[0]), (blocks, 1, per));
            let other = low(r, &tuned(&d, &[&flip]));
            assert_ne!(st[0].kernel.load_key(), other[0].kernel.load_key());
        }
    }
}

#[test]
fn twy_vd_tree_verify() {
    let mk = |n, f: fn(u32) -> u32| (0..n).map(f).collect::<Vec<_>>();
    let c8 = mk(8, |i| if i == 0 { TREE_ROOT } else { i - 1 });
    let s12 = mk(12, |i| if i == 0 { TREE_ROOT } else { 0 });
    let t16 = vec![TREE_ROOT, 0, 1, 2, 0, 4, 4, 6, 0, 8, 9, 8, 11, 12, 11, 14];
    let f24 = mk(24, |i| if i % 6 == 0 { TREE_ROOT } else { i - 1 });
    let t32 = mk(32, |i| if i == 0 { TREE_ROOT } else { (i - 1) / 2 });
    for &(pa, leaf) in &[(&c8[..], 7), (&s12, 11), (&t16, 13), (&f24, 23), (&t32, 31)] {
        for (lo, sd) in [(-5.0f32, 100u64), (-40.0, 200)] {
            let (ma, mn) = verify_vd_tree(pa, leaf, lo, sd + pa.len() as u64);
            assert!(ma < 1e-5 && mn < 1e-5, "d={lo}: abs={ma} norm={mn}");
        }
    }
    verify_vd_special();
    for sc in [1.0f32, 16.0, 1024.0] {
        let (bf, fv, l1) = verify_vd_bf16(&[(1.0, -1.0, sc)]);
        assert!((fv - sc * (-1.0f32).exp()).abs() < 1e-4 && vd_bf16_close(bf, fv, l1));
        assert!((bf - fv).abs() / fv.abs() < VD_BF16_COND_TOL);
    }
    let (cg, cw, cl) = verify_vd_bf16(&[(1.0, -1.0, 16.0), (1.0, 0.0, -5.875)]);
    assert!(cg > 0.01 && cw > 0.01 && (cg - cw).abs() < 1e-4 && vd_bf16_close(cg, cw, cl));
    assert!((cg - cw).abs() / cw.abs() < 8e-3 && VD_BF16_COS_MIN > 0.99);
    let (ug, uw, ul) = verify_vd_bf16(&[(2.0f32.powi(-22), -80.0, 2.0f32.powi(126))]);
    assert!(ug == uw && uw > 3e-4 && vd_bf16_close(ug, uw, ul));
}
