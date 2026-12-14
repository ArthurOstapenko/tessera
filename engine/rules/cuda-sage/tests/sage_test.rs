//! Plans, CPU emulation of kernel numerics, CUDA parity.

use std::f32::consts::LOG2_E;
use tessera_cuda_sage as _;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Bf16, DType, Dim, Graph, TensorType as TT};
use tessera_interp::{Tensor, run as interp_run};
use tessera_lower::form::{BF16_FORM, Weight, named};
use tessera_lower::{Compute, Device, Pins, Platform, Settings, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::cosine_f32;
use tessera_trace::{EntryKind::Forward, Linear, Model, Norm, PathSeg, Port, Role};
const H: usize = 2;
const D: usize = 256;
const ROWS: usize = 389;
const SCALE: f32 = 1.0 / 16.0;
const SAGE: &str = "flash_sage_d256";
const MHA: [u64; 2] = [H as u64; 2];
fn graph(dt: DType, causal: bool, [hq, hk]: [u64; 2], out: Option<u64>) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 1 << 15)]);
    let p = |h: u64| TT::new(vec![Rows.into(), h.into(), 256u64.into()], dt);
    let b = TT::new(vec![Rows.into(), 2u64.into()], DType::U32);
    let port = |role, ty| Port { role, ty };
    let [kq, kv] = [hq, hk].map(|h| port(Role::Keys, p(h)));
    let [q, k, v, b] = m.entry(Forward, [kq, kv.clone(), kv, port(Role::Positions, b)]);
    let mut o = m.attend_packed(causal, SCALE, [&q, &k, &v], &b);
    if let Some(n) = out {
        let w = TT::new(vec![n.into(), (256 * hq).into()], dt);
        let w = Linear::of(m.weight(&[PathSeg::Field("o".into())], w));
        o = o.reshape(vec![Rows.into(), (256 * hq).into()]).matmul(&w);
    }
    m.finish([(Role::Logits, &o)])
}
/// Attention over RMSNorm and MRoPE rows, plus Q and K.
fn fused(dt: DType, parts: bool, heads: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 1 << 15)]);
    let tt = |n: u64, dt| TT::new(vec![Rows.into(), n.into()], dt);
    let port = |role, ty| Port { role, ty };
    let w = port(Role::Keys, TT::new(vec![256u64.into()], dt));
    let x = port(Role::Keys, tt(3 * 256 * heads, dt));
    let at = port(Role::Positions, tt(3, DType::U32));
    let b = port(Role::Positions, tt(2, DType::U32));
    let [x, wq, wk, at, b] = m.entry(Forward, [x, w.clone(), w, at, b]);
    let sh = vec![Rows.into(), heads.into(), 256u64.into()];
    let part = |i: u64| x.slice(1, 256 * heads * i, 256 * heads).reshape(sh.clone());
    let normed = |i, w| part(i).rms_norm(&Norm::of(w), 1e-5);
    let rope = |i, w| normed(i, w).mrope(&at, 5e6, [88, 20, 20], true);
    let (q, k) = (rope(0, wq), rope(1, wk));
    let o = m.attend_packed(false, SCALE, [&q, &k, &part(2)], &b);
    let outs = [(Role::Logits, &o), (Role::Logits, &q), (Role::Logits, &k)];
    m.finish_many(&outs[..1 + 2 * usize::from(parts)])
}
fn device(gpu: Option<&Settings>, knobs: &[&str]) -> Device {
    let pins = Pins::all(named("mxfp8_tile").unwrap());
    let pins = pins.activations(BF16_FORM).outputs(BF16_FORM);
    let preset = || Device::default().on(Platform::preset("cuda", "sm_121").unwrap());
    let dev = gpu.map_or_else(preset, Device::guess).pinned(pins);
    let mut dev = dev.with_compute(Compute::Bf16);
    for k in knobs {
        dev.knobs.parse(&format!("{SAGE}:{k}")).unwrap();
    }
    dev
}
fn cuda() -> Option<Settings> {
    let run = runs().into_iter().find(|s| s.gpu() == Some(Cuda));
    run.filter(|_| picked() == Some(Cuda))
}
fn steps(dev: &Device, g: Graph, rows: u64) -> Vec<&'static str> {
    let plan = lower(&g, 0, &[(Rows, rows)], dev).unwrap();
    let names = plan.steps.iter().map(|s| s.kernel.name());
    names.filter_map(|n| n.strip_prefix(SAGE)).collect()
}
#[test]
fn sage_plans() {
    let (g, on, bf) = (|c| graph(DType::Bf16, c, MHA, None), "enable=1", "fp8_pv=0");
    // Small tests sit below the cost model's crossover: favor sage.
    let at = |k: &[&str], g| steps(&device(None, k).favoring(SAGE), g, ROWS as u64);
    assert_eq!([at(&[], g(false)), at(&[on], g(true))], [[""; 0]; 2]);
    assert_eq!(at(&[on, "smooth_k=1"], g(false)), ["_mean", "_prep", ""]);
    assert_eq!(at(&[on, bf], g(false)), ["_prep_bf16pv", "_bf16pv"]);
    assert_eq!(at(&[on], fused(DType::Bf16, false, 2)), ["_qkv", ""]);
    // At Ideogram sizes BF16-PV sage wins by cost, unfavored.
    let dev = device(None, &[on, bf]);
    let names = |rows| steps(&dev, fused(DType::Bf16, false, 18), rows);
    assert_eq!([4127, 16999].map(names), [["_qkv_bf16pv", "_bf16pv"]; 2]);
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
        x[t].push(f32::from(Bf16::from(u * a + bias)));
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
        let inv = if g[r][t] > 0.0 { 127.0 / g[r][t] } else { 0.0 };
        [&mut qc, &mut kc][t][r][c] = (v[r][t][c] * inv).round_ties_even().clamp(-127.0, 127.0);
    }
    for (c, b) in (0..D * pad / 32).map(|i| (i % D, i / D)).filter(|_| fp8) {
        let a = (b * 32..b * 32 + 32).fold(0.0f32, |a, r| a.max(v[r][2][c].abs()));
        // The E8M0 exponent rule of `mma::mx_scale`.
        let u = (a * 0.002_232_143).to_bits();
        let s = ((u >> 23) as i32 - 127 + i32::from(u & 0x7fffff != 0)).max(-126) as f32;
        let s = if a == 0.0 { 1.0 } else { s.exp2() };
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
                let pq = if fp8 { e4m3(p) } else { Bf16::from(p).into() };
                o.iter_mut().zip(&v[j][2]).for_each(|(oc, v)| *oc += pq * v);
            }
        }
        for (y, v) in y.iter_mut().zip(&o) {
            *y = if l > 0.0 { v / l } else { 0.0 };
        }
    }
    out
}
/// The worst row cosine. A NaN one counts as -1.
fn worst(got: &[f32], want: &[f32]) -> f32 {
    let rows = got.chunks(D).zip(want.chunks(D));
    rows.fold(1.0, |m, (a, b)| m.min(cosine_f32(a, b).max(-1.0)))
}
fn head(t: &[f32], h: usize) -> Vec<f32> {
    t.chunks(D).skip(h).step_by(H).flatten().copied().collect()
}
/// Plain sage, then the fused prep at far image positions.
#[test]
fn sage_parity() {
    let ((x, bnd), sh) = (data(), vec![ROWS, H, D]);
    let mut ins = x.clone().map(|v| Tensor::f32(sh.clone(), v)).to_vec();
    ins.push(Tensor::u32(vec![ROWS, 2], bnd.clone()));
    let out = interp_run(&graph(DType::F32, false, MHA, None), &[], 0, &ins).unwrap();
    let g = graph(DType::Bf16, false, MHA, None);
    on_cuda(&g, ins, (&x, &bnd, out[0].floats().unwrap()), true, 0.9999);
    let w = |s: f32| (0..D).map(move |c| 1.0 + s * (c % 8) as f32 / 8.0);
    let row = (0..ROWS).flat_map(|r| x.iter().flat_map(move |t| t[r * H * D..][..H * D].to_vec()));
    let grid = |i| [65536, 65536 + i / 16, 65536 + i % 16];
    let at = (0..ROWS as u32).flat_map(|r| r.checked_sub(150).map_or([r; 3], grid));
    let mut ins = vec![Tensor::f32(vec![ROWS, 3 * H * D], row.collect())];
    ins.extend([w(1.0), w(-0.25)].map(|w| Tensor::f32(vec![D], w.collect())));
    ins.push(Tensor::u32(vec![ROWS, 3], at.collect()));
    ins.push(Tensor::u32(vec![ROWS, 2], bnd.clone()));
    let out = interp_run(&fused(DType::F32, true, 2), &[], 0, &ins).unwrap();
    let qk = |i: usize| out[i].floats().unwrap().to_vec();
    let (xs, want) = ([qk(1), qk(2), x[2].clone()], out[0].floats().unwrap());
    let g = fused(DType::Bf16, false, 2);
    on_cuda(&g, ins, (&xs, &bnd, want), false, 0.999);
}
/// GQA sage, 3200 rows, a NaN key, then `o` tiles.
#[test]
fn sage_long_rows() {
    let Some(s) = cuda() else { return };
    let (n, w, tile) = (3200, 3200 * D, named("mxfp8_tile").unwrap());
    let val = |i: usize| ((i * 7919 % 1543) as f32 / 771.5 - 1.0) * 3.0;
    let mut x: Vec<f32> = (0..8 * w).map(val).collect();
    x[4 * w + 200 * D] = f32::NAN;
    let part = |at: usize, h| Tensor::f32(vec![n, h, D], x[at * w..][..h * w].to_vec());
    let mut ins = vec![part(0, 4), part(4, 2), part(6, 2)];
    ins.iter_mut().for_each(to_bf16);
    let bounds = (0..n as u32).flat_map(|i| if i < 37 { [0, 37] } else { [37, n as u32] });
    ins.push(Tensor::u32(vec![n, 2], bounds.collect()));
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let wo = Weight::Packed(tile, tile.pack_shape(&[256, 4 * D], &x[..256 * 4 * D]));
    let run = |out, xpre: &str, rule: &str| {
        let mut dev = device(Some(&s), &["enable=1", "fp8_pv=0", xpre]);
        dev.knobs.parse("cuda_mm_mxfp8_ws:attn_out=1").unwrap();
        let (g, dev) = (graph(DType::Bf16, false, [4, 2], out), dev.favoring(rule));
        let plan = lower(&g, 0, &[(Rows, n as u64)], &dev.requiring_favored(true));
        let mut r = open(plan.unwrap(), &s).unwrap();
        out.iter().for_each(|_| r.load_weight(0, &wo).unwrap());
        r.run(&views).unwrap().remove(0)
    };
    let y = run(None, "xpre=0", SAGE).view().to_f32().unwrap();
    let nan = |i: usize| i / (4 * D) >= 37 && i / D % 4 < 2;
    assert!(y.iter().enumerate().all(|(i, v)| v.is_finite() != nan(i)));
    let tiles = run(Some(256), "xpre=1", "flash_sage_d256_o");
    assert!(tiles.bytes() == run(Some(256), "xpre=0", SAGE).bytes());
}
/// Inputs, bounds, output: kernel and emulation agree on CUDA.
type Emu<'a> = (&'a [Vec<f32>; 3], &'a [u32], &'a [f32]);
fn on_cuda(g: &Graph, mut ins: Vec<Tensor>, (x, bnd, want): Emu, smooth: bool, tol: f32) {
    let Some(s) = cuda() else { return };
    ins.iter_mut().take(3).for_each(to_bf16);
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    for fp8 in [true, false] {
        let pv = ["fp8_pv=0", "fp8_pv=1"][usize::from(fp8)];
        let sm = ["smooth_k=0", "smooth_k=1"][usize::from(smooth)];
        let tiles = ["full_tiles=1", "full_tiles=0"][usize::from(smooth)];
        let knobs = ["enable=1", pv, sm, tiles];
        let dev = device(Some(&s), &knobs).favoring(SAGE);
        let plan = lower(g, 0, &[(Rows, ROWS as u64)], &dev).unwrap();
        let out = open(plan, &s).unwrap().run(&views).unwrap();
        let got = out[0].view().to_f32().unwrap();
        for h in 0..H {
            let (g, w) = (head(&got, h), head(want, h));
            let e = emulate(x, bnd, h, smooth, fp8);
            let (emu, kernel, model) = (worst(&g, &e), worst(&g, &w), worst(&e, &w));
            eprintln!("smooth {smooth} fp8 {fp8} head {h}: {kernel:.6} {model:.6} {emu:.6}");
            assert!(emu >= tol && kernel >= model - 1e-3, "head {h} drifts");
        }
    }
}
fn to_bf16(t: &mut Tensor) {
    let raw = BF16_FORM.pack(t.floats().unwrap());
    *t = Tensor::from_bytes(t.shape.clone(), DType::Bf16, &raw);
}
