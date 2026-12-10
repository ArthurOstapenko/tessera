//! Plans, CPU emulation of kernel numerics, CUDA parity.

use std::f32::consts::LOG2_E;
use tessera_cuda_sage as _;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph, TensorType as TT};
use tessera_interp::{Tensor, run as interp_run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Pins, Platform, Settings, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::cosine_f32;
use tessera_trace::{EntryKind::Forward, Model, Norm, Port, Role};

const H: usize = 2;
const D: usize = 256;
const ROWS: usize = 389;
const SCALE: f32 = 1.0 / 16.0;

fn graph(dt: DType, causal: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 1024)]);
    let p = TT::new(vec![Rows.into(), 2u64.into(), 256u64.into()], dt);
    let b = TT::new(vec![Rows.into(), 2u64.into()], DType::U32);
    let port = |role, ty| Port { role, ty };
    let (key, b) = (port(Role::Keys, p), port(Role::Positions, b));
    let [q, k, v, b] = m.entry(Forward, [key.clone(), key.clone(), key, b]);
    let o = m.attend_packed(causal, SCALE, [&q, &k, &v], &b);
    m.finish([(Role::Logits, &o)])
}

/// Attention over RMSNorm and MRoPE of QKV rows.
fn fused() -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 1024)]);
    let tt = |n: u64, dt| TT::new(vec![Rows.into(), n.into()], dt);
    let port = |role, ty| Port { role, ty };
    let w = port(Role::Keys, TT::new(vec![256u64.into()], DType::Bf16));
    let x = port(Role::Keys, tt(1536, DType::Bf16));
    let at = port(Role::Positions, tt(3, DType::U32));
    let b = port(Role::Positions, tt(2, DType::U32));
    let [x, wq, wk, at, b] = m.entry(Forward, [x, w.clone(), w, at, b]);
    let sh = vec![Rows.into(), 2u64.into(), 256u64.into()];
    let part = |i: u64| x.slice(1, 512 * i, 512).reshape(sh.clone());
    let rope = |i, w| {
        part(i)
            .rms_norm(&Norm::of(w), 1e-5)
            .mrope(&at, 5e6, [88, 20, 20], true)
    };
    let o = m.attend_packed(false, SCALE, [&rope(0, wq), &rope(1, wk), &part(2)], &b);
    m.finish([(Role::Logits, &o)])
}

fn device(gpu: Option<&Settings>, knobs: &[&str]) -> Device {
    let pins = Pins::default().activations(BF16_FORM).outputs(BF16_FORM);
    let preset = || Device::default().on(Platform::preset("cuda", "sm_121").unwrap());
    let dev = gpu.map_or_else(preset, Device::guess).pinned(pins);
    // Favored: small tests sit below the cost model's crossover.
    let mut dev = dev.with_compute(Compute::Bf16).favoring("flash_sage_d256");
    for k in knobs {
        dev.knobs.parse(&format!("flash_sage_d256:{k}")).unwrap();
    }
    dev
}

fn steps(knobs: &[&str], g: Graph) -> Vec<&'static str> {
    let at = [(Rows, ROWS as u64)];
    let plan = lower(&g, 0, &at, &device(None, knobs)).unwrap();
    let names = plan.steps.iter().map(|s| s.kernel.name());
    names
        .filter_map(|n| n.strip_prefix("flash_sage_d256"))
        .collect()
}

#[test]
fn sage_plans() {
    let g = |causal| graph(DType::Bf16, causal);
    assert_eq!(steps(&[], g(false)), [""; 0], "opt-in");
    assert_eq!(steps(&["enable=1"], g(true)), [""; 0], "causal");
    assert_eq!(
        steps(&["enable=1", "smooth_k=1"], g(false)),
        ["_mean", "_prep", ""]
    );
    assert_eq!(
        steps(&["enable=1", "fp8_pv=0"], g(false)),
        ["_prep_bf16pv", "_bf16pv"]
    );
    assert_eq!(steps(&["enable=1"], fused()), ["_qkv", ""]);
}

fn bf16(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits(((b + 0x7fff + ((b >> 16) & 1)) >> 16) << 16)
}

/// E4M3, nearest even, saturating at 448.
fn e4m3(x: f32) -> f32 {
    let step = (x.abs().log2().floor().max(-6.0) - 3.0).exp2();
    ((x / step).round_ties_even() * step).clamp(-448.0, 448.0)
}

/// QK-normed DiT inputs: biased K channels, peaky rows.
fn data() -> ([Vec<f32>; 3], Vec<u32>) {
    let (mut s, mut x) = (0x5A6E_2026u64, [vec![], vec![], vec![]]);
    for i in 0..3 * ROWS * H * D {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let (t, r, c) = (i / (ROWS * H * D), i / (H * D) % ROWS, i % D);
        let (peaky, wide) = (t == 0 && (64..96).contains(&r), t == 2 && c < 8);
        let a = [3.0, 3.0, 1.0][t] * [1.0, 3.0][usize::from(peaky)] * [1.0, 6.0][usize::from(wide)];
        let bias = if t == 1 && c % 7 == 0 { 4.0 } else { 0.0 };
        let u = (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
        x[t].push(bf16(u * a + bias));
    }
    let bnd = (0..ROWS as u32).flat_map(|r| match r {
        200 => [200, 200],
        0..150 => [0, 150],
        _ => [150, ROWS as u32],
    });
    (x, bnd.collect())
}

/// The kernel's numerics for head `h`, INT8 scales per row.
fn emulate(x: &[Vec<f32>; 3], bnd: &[u32], h: usize, smooth: bool, fp8: bool) -> Vec<f32> {
    let pad = ROWS.div_ceil(64) * 64;
    let mut mean = [0.0f32; D];
    for (c, m) in mean.iter_mut().enumerate().filter(|_| smooth) {
        *m = (0..ROWS).map(|r| x[1][(r * H + h) * D + c]).sum::<f32>() / ROWS as f32;
    }
    let mut v = vec![[[0.0f32; D]; 3]; pad];
    for (r, t, c) in (0..ROWS * 3 * D).map(|i| (i / 3 / D, i / D % 3, i % D)) {
        v[r][t][c] = x[t][(r * H + h) * D + c] - if t == 1 { mean[c] } else { 0.0 };
    }
    let amax = |r: usize, t: usize| v[r][t].iter().fold(0.0f32, |a, x| a.max(x.abs()));
    let g: Vec<[f32; 2]> = (0..ROWS).map(|r| [amax(r, 0), amax(r, 1)]).collect();
    let (mut qc, mut kc) = (vec![[0.0f32; D]; ROWS], vec![[0.0f32; D]; ROWS]);
    for (r, t, c) in (0..ROWS * 2 * D).map(|i| (i / 2 / D, i / D % 2, i % D)) {
        let code =
            (v[r][t][c] * if g[r][t] > 0.0 { 127.0 / g[r][t] } else { 0.0 }).round_ties_even();
        [&mut qc, &mut kc][t][r][c] = code.clamp(-127.0, 127.0);
    }
    for (c, b) in (0..D * pad / 32).map(|i| (i % D, i / D)).filter(|_| fp8) {
        let a = (b * 32..b * 32 + 32).fold(0.0f32, |a, r| a.max(v[r][2][c].abs()));
        // The E8M0 exponent rule of `mma::mx_scale`.
        let u = (a * 0.002_232_143).to_bits();
        let e = ((u >> 23) as i32 - 127 + i32::from(u & 0x7fffff != 0)).max(-126);
        let s = if a == 0.0 { 1.0 } else { (e as f32).exp2() };
        (b * 32..b * 32 + 32).for_each(|r| v[r][2][c] = e4m3(v[r][2][c] / s) * s);
    }
    let shift = if fp8 { 448f32.log2() } else { 0.0 };
    let mut out = vec![0.0f32; ROWS * D];
    for (i, y) in out.chunks_mut(D).enumerate() {
        let (f, e) = (bnd[2 * i] as usize, bnd[2 * i + 1] as usize);
        let (mut m, mut l, mut o, mut s) = (-1e30f32, 0.0f32, [0.0f32; D], [0.0f32; 64]);
        for k0 in (f / 64 * 64..e).step_by(64) {
            let (keys, mut x) = (k0.max(f)..(k0 + 64).min(e), m);
            for j in keys.clone() {
                let dot: f32 = (0..D).map(|c| qc[i][c] * kc[j][c]).sum();
                s[j - k0] = dot * (g[i][0] * (SCALE * LOG2_E / 127.0) * (g[j][1] / 127.0));
                x = x.max(s[j - k0]);
            }
            let a = if m > -1e20 { (m - x).exp2() } else { 0.0 };
            o.iter_mut().for_each(|v| *v *= a);
            (l, m) = (l * a, x);
            for j in keys {
                let p = (s[j - k0] - x + shift).exp2();
                l += p;
                let pq = if fp8 { e4m3(p) } else { bf16(p) };
                o.iter_mut().zip(&v[j][2]).for_each(|(oc, v)| *oc += pq * v);
            }
        }
        for (y, v) in y.iter_mut().zip(&o) {
            *y = if l > 0.0 { v / l } else { 0.0 };
        }
    }
    out
}

/// The worst cosine over rows that have keys.
fn worst(got: &[f32], want: &[f32]) -> f32 {
    let rows = got.chunks(D).zip(want.chunks(D));
    let live = rows.filter(|(_, w)| w.iter().any(|v| *v != 0.0));
    live.map(|(a, b)| cosine_f32(a, b)).fold(1.0, f32::min)
}

fn head(t: &[f32], h: usize) -> Vec<f32> {
    t.chunks(D).skip(h).step_by(H).flatten().copied().collect()
}

#[test]
fn sage_parity() {
    let ((x, bnd), sh) = (data(), vec![ROWS, H, D]);
    let mut ins: Vec<_> = x
        .iter()
        .map(|v| Tensor::f32(sh.clone(), v.clone()))
        .collect();
    ins.push(Tensor::u32(vec![ROWS, 2], bnd.clone()));
    let want = interp_run(&graph(DType::F32, false), &[], 0, &ins).unwrap();
    let want = want[0].floats().unwrap();
    let cos = |smooth, fp8| worst(&emulate(&x, &bnd, 0, smooth, fp8), &head(want, 0));
    let (fp8, plain, bf16_pv) = (cos(true, true), cos(false, true), cos(true, false));
    eprintln!("worst row cos: fp8 {fp8:.6}, unsmoothed {plain:.6}, bf16 {bf16_pv:.6}");
    assert!(fp8 >= 0.99 && fp8 >= plain, "K smoothing loses");
    let run = runs().into_iter().find(|s| s.gpu() == Some(Cuda));
    let Some(s) = run.filter(|_| picked() == Some(Cuda)) else {
        return eprintln!("skip: no CUDA device");
    };
    for (t, v) in ins.iter_mut().zip(&x) {
        let raw = v
            .iter()
            .flat_map(|f| f.to_bits().to_le_bytes()[2..].to_vec());
        *t = Tensor::from_bytes(sh.clone(), DType::Bf16, &raw.collect::<Vec<u8>>());
    }
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    for fp8 in [true, false] {
        let knobs = [["smooth_k=1", "fp8_pv=1"], ["smooth_k=1", "fp8_pv=0"]][usize::from(!fp8)];
        let knobs = [&["enable=1"][..], &knobs].concat();
        let (at, dev) = ([(Rows, ROWS as u64)], device(Some(&s), &knobs));
        let plan = lower(&graph(DType::Bf16, false), 0, &at, &dev).unwrap();
        let out = open(plan, &s).unwrap().run(&views).unwrap();
        let got = floats(&out[0]);
        for h in 0..H {
            let (g, w) = (head(&got, h), head(want, h));
            let e = emulate(&x, &bnd, h, true, fp8);
            let (emu, kernel, model) = (worst(&g, &e), worst(&g, &w), worst(&e, &w));
            eprintln!("fp8 {fp8} head {h}: worst row cos {kernel:.6}, model {model:.6}, {emu:.6}");
            assert!(emu >= 0.9999 && kernel >= model - 1e-3, "head {h} drifts");
        }
    }
}

fn floats(t: &Tensor) -> Vec<f32> {
    let half = |b: &[u8]| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
    match t.dtype() {
        DType::F32 => t.floats().unwrap().to_vec(),
        _ => t.bytes().chunks(2).map(half).collect(),
    }
}
