//! Checks on crafted inputs, outside the JSON case format.
mod common;
use common::{
    assert_close, bf16_io, bits, cuda, exec, fixed_src, gb10_host, live_platform, live_runs,
};
use common::{shift_input, to_f32, tuned, typed};
use tessera_cuda_int8 as _;
use tessera_cuda_kernels as _;
use tessera_cuda_mx4 as _;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Context, Rows};
use tessera_graph::{
    Composite, DType, DimExpr, Graph, NodeId, Op, Output, PathSeg, Region, Role, Row, Shape, Stage,
    TensorType, View, Weight,
};
use tessera_interp::{Tensor, run};
use tessera_linear as _;
use tessera_lower::form::{ActDtype, BF16_FORM, F16_FORM, F32_FORM, named};
use tessera_lower::module::bare_bounds;
use tessera_lower::{
    Compute, Device, Pins, Plan, Recipe, Scoped, Settings, Site, Source, knob_faults, lower,
};
use tessera_rocm_kernels as _;
use tessera_rule_cases::testing::{cuda::cuda_gb10, names};
use tessera_testkit::graphs::{Bias, Gates, HcInject, HcPost, Route, hc_post, route};
use tessera_testkit::graphs::{GateDown, HcMix, HcPart};
use tessera_testkit::graphs::{WideTopK, gate_down, hc_mix, push_node, wide_top_k};
use tessera_testkit::{Noise, max_abs_diff, x_pair_of};
fn spec(width: u64, top_k: u64, bf16: bool, bias: Bias, gates: Gates) -> Route {
    let max_rows = if gates == Gates::None { 64 } else { 2048 };
    Route {
        width,
        top_k,
        max_rows,
        bf16,
        bias,
        gates,
        scale: 1.0,
    }
}
fn device(settings: &Settings, bf16: bool, compute: Compute) -> Device {
    let pins = match bf16 {
        true => bf16_io(Pins::all(BF16_FORM)),
        false => Pins::default(),
    };
    Device::guess(settings).pinned(pins).with_compute(compute)
}
fn tensor(bf16: bool, shape: Vec<usize>, vals: &[f32]) -> Tensor {
    let dt = if bf16 { DType::Bf16 } else { DType::F32 };
    typed(shape, dt, vals.to_vec())
}
/// Runs `spec` on `scores` under `compute`. NaN matches NaN.
fn check(settings: &Settings, spec: &Route, compute: Compute, scores: &[f32], shift: usize) {
    let (g, dev) = (route(spec), device(settings, spec.bf16, compute));
    let rows = scores.len() / spec.width as usize;
    let (wide, input) = x_pair_of(vec![rows, spec.width as usize], scores.to_vec(), spec.bf16);
    let mut f32_spec = spec.clone();
    f32_spec.bf16 = false;
    let want = run(&route(&f32_spec), &[], 0, &[wide]).unwrap();
    let mut plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
    assert_eq!(plan.steps.len(), 1, "{spec:?}");
    if shift > 0 {
        shift_input(&mut plan, shift);
    }
    let got = exec(plan, &[], &[input], settings);
    let ids = got.len() - 1;
    let (gi, wi) = (got[ids].indices().unwrap(), want[ids].indices().unwrap());
    if ids == 0 {
        assert_eq!(gi, wi, "{spec:?}");
        return;
    }
    let tol = if spec.bf16 { 1e-2 } else { 1e-5 };
    let (gg, wg) = (to_f32(&got[0]), want[0].floats().unwrap());
    for i in 0..wg.len() {
        let (g, w) = (gg[i], wg[i]);
        assert!(g.is_nan() == w.is_nan(), "{spec:?} slot {i}: {g} vs {w}");
        let near = w.is_nan() || (g - w).abs() < tol;
        assert!(near, "{spec:?} slot {i}: {g} vs {w}");
        // A slot of zero weight may name any id.
        assert!(w == 0.0 || gi[i] == wi[i], "{spec:?} slot {i}");
    }
}
fn live() -> Vec<Settings> {
    let all = [Backend::Cuda, Backend::Rocm];
    all.into_iter().filter_map(live_runs).collect()
}
/// Preserves -0.0 sign and wide unit-sum order.
#[test]
fn negative_zero_gate() {
    let gdev = Device::guess(&Settings::default()).on(gb10_host());
    for (w, trips) in [(896u64, 20.0), (1280, 80.0)] {
        let g = route(&spec(w, 16, false, Bias::None, Gates::Sum));
        let st = &lower(&g, 0, &[(Rows, 1)], &gdev).unwrap().steps[0];
        let got = st.kernel.load(0).unwrap().trips;
        assert!(st.rule == "cuda_route" && st.kernel.needs().group_bytes == 3104 && got == trips);
    }
    for settings in live() {
        for bf16 in [false, true] {
            let s = spec(256, 2, bf16, Bias::None, Gates::Sum);
            let mut sc = vec![-1.0f32; 256];
            (sc[0], sc[1]) = (1.0, -0.0);
            let dev = device(&settings, bf16, Compute::Exact);
            let plan = lower(&route(&s), 0, &[(Rows, 1)], &dev).unwrap();
            let got = to_f32(&exec(plan, &[], &[tensor(bf16, vec![1, 256], &sc)], &settings)[0]);
            assert_eq!(bits(&got[..2]), [0x3f80_0000, 0x8000_0000]);
        }
        let mut sc = vec![-33_554_432.0f32; 896];
        (sc[0], sc[1], sc[2]) = (16_777_216.0, 1.0, -16_777_214.0);
        let s = spec(896, 3, false, Bias::None, Gates::Sum);
        check(&settings, &s, Compute::Exact, &sc, 0);
    }
}
/// A bias add that only feeds top-k stays f32.
#[test]
fn bf16_bias_tie() {
    for settings in live() {
        for w in [128usize, 512, 576, 896, 1280] {
            let mut sc = vec![0.25f32; w];
            (sc[0], sc[1]) = (1.0, 1.0);
            let mut bv = vec![0.0f32; w];
            bv[1] = 1.0 / 512.0;
            let s = spec(w as u64, 1, true, Bias::Input, Gates::Sum);
            let dev = device(&settings, true, Compute::Exact);
            let plan = lower(&route(&s), 0, &[(Rows, 1)], &dev).unwrap();
            let ins = [tensor(true, vec![1, w], &sc), tensor(true, vec![w], &bv)];
            assert_eq!(exec(plan, &[], &ins, &settings)[1].indices().unwrap(), &[1]);
        }
    }
}
/// Rows with -inf, NaN, inf and signed zeros.
#[test]
fn special_rows() {
    for settings in live() {
        let f32w = [128, 512, 576, 896, 1280].map(|w| (w, false));
        for (w, bf16) in f32w.into_iter().chain([(896, true), (512, true)]) {
            let mut sc = vec![-8.0f32; 6 * w];
            (sc[3], sc[5]) = (0.0, 1.0);
            sc[w..2 * w].fill(f32::NEG_INFINITY);
            sc[w + 3] = 0.0;
            sc[2 * w..3 * w].fill(f32::NEG_INFINITY);
            sc[2 * w + 3] = -5.0;
            (sc[3 * w], sc[3 * w + 1], sc[3 * w + 7]) = (0.0, 0.0, f32::NAN);
            (sc[4 * w], sc[4 * w + 6]) = (0.0, f32::INFINITY);
            sc[5 * w..6 * w].fill(f32::NEG_INFINITY);
            let picked = spec(w as u64, 2, bf16, Bias::None, Gates::Picked);
            check(&settings, &picked, Compute::Exact, &sc, 0);
            let mut sc: Vec<f32> = (0..4 * w)
                .map(|i| ((i * 37 % 101) as f32) / 25.0 - 2.0)
                .collect();
            (sc[0], sc[3], sc[2 * w + 7]) = (1.5, 1.5, f32::NAN);
            sc[w..2 * w].fill(f32::NEG_INFINITY);
            (sc[w + 2], sc[w + 9], sc[w + 17]) = (-0.0, 0.0, -2.0);
            sc[3 * w..4 * w].fill(f32::NEG_INFINITY);
            let soft = spec(w as u64, 8, bf16, Bias::None, Gates::Softmax);
            check(&settings, &soft, Compute::Bf16, &sc, 0);
        }
    }
}
/// A bf16 view two bytes past its buffer start.
#[test]
fn misaligned_bf16() {
    for settings in live() {
        let sc: Vec<f32> = (0..4 * 512)
            .map(|i| ((i * 37 % 101) as f32) / 50.0 - 1.0)
            .collect();
        for gates in [Gates::None, Gates::Sum] {
            let s = spec(512, 10, true, Bias::None, gates);
            check(&settings, &s, Compute::Exact, &sc, 2);
        }
    }
}
/// Launch grid, flags and CUDA parity for biased width-512 routing.
#[test]
#[rustfmt::skip]
fn wave512_bias_route() {
    use tessera_graph::{Act, Dim, DimName::{Experts, TopK}, EntryKind, Role::Logits};
    use tessera_trace::{Model, Port, Vector, Weights};
    let cu = include_str!("../src/route.cu"); assert_eq!((bare_bounds(cu, Backend::Cuda), bare_bounds(cu, Backend::Rocm)), (0, 0));
    let (st, sm120, rocm) = (Settings::default(), Platform::preset("cuda", "sm_120").unwrap(), Platform::preset("rocm", "gfx1151").unwrap());
    let arg = |s: &tessera_lower::Step, i| match &s.launches()[0].args[i] { tessera_lower::Arg::Value(b) => u32::from_ne_bytes(b[..4].try_into().unwrap()), _ => panic!("arg {i}") };
    let ent = |s: &tessera_lower::Step| match s.kernel.source() { Source::Fixed { entry, .. } => entry, Source::Made(_) => "" };
    let (grid, p_of) = (|n| tessera_lower::Shape::grid((n, 1), 128), |bf, b_bf| (if bf { bf16_io(Pins::all(BF16_FORM)) } else { Pins::default() }).pin("router_bias", if b_bf { BF16_FORM } else { F32_FORM }));
    let sig_g = |drop: bool| { let m = Model::new(vec![Dim::bounded(Rows, 2048), Dim::fixed(Experts, 512), Dim::fixed(TopK, 10)]); let [x] = m.entry(EntryKind::Step, [Port { role: Role::Tokens, ty: TensorType::new([Rows, Experts], DType::F32) }]); let sc = x.act(Act::Sigmoid); let b = Vector::declare(&m, &mut vec![PathSeg::Field("router_bias".into())], &[Experts.into()]); let ids = sc.add_vector(&b).top_k(TopK); let g = sc.take(&ids).unit_sum().scale(2.5); if drop { m.finish([(Logits, &g)]) } else { m.finish([(Logits, &g), (Role::Positions, &ids)]) } };
    let cfg = [(false, false, Compute::Exact, Gates::Sum, false), (true, true, Compute::Bf16, Gates::Sum, false), (true, false, Compute::Bf16, Gates::Sum, true), (false, true, Compute::Bf16, Gates::Picked, false)];
    for plat in [gb10_host(), sm120] {
        for &(bf, b_bf, _, gates, drop) in &cfg {
            let dev = Device::guess(&st).on(plat.clone()).pinned(p_of(bf, b_bf)).with_compute(Compute::Bf16);
            let mut g = if bf && !b_bf { sig_g(drop) } else { route(&Route { width: 512, top_k: 10, max_rows: 2048, bf16: bf, bias: if bf { Bias::Input } else { Bias::Weight }, gates, scale: 2.5 }) };
            if drop && !(bf && !b_bf) { g.entries[0].outputs.truncate(1); }
            for rows in [1u64, 8, 48] { let s0 = lower(&g, 0, &[(Rows, rows)], &dev).unwrap().steps.pop().unwrap(); assert_eq!((s0.kernel.name(), ent(&s0), s0.launches()[0].shape, s0.kernel.needs().group_bytes), ("cuda_moe_route", "rocm_route_wave512", grid(rows.div_ceil(4) as usize), 1552)); assert_eq!((arg(&s0, 10), arg(&s0, 11), arg(&s0, 12) & 0xff, (arg(&s0, 12) >> 8) & 1, arg(&s0, 13)), (1, u32::from(b_bf), if gates == Gates::Picked { 2 } else { 1 }, u32::from(bf), u32::from(!drop))); if bf && !b_bf { let pb = lower(&g, 0, &[(Rows, rows)], &dev.clone().without("cuda_moe_route").without("cuda_topk_small")).unwrap(); assert!(pb.steps.len() > 2 && pb.steps.iter().all(|s| s.rule != "cuda_route")); } }
        }
        assert_eq!(lower(&route(&spec(384, 10, false, Bias::Weight, Gates::Sum)), 0, &[(Rows, 8)], &Device::guess(&st).on(plat)).unwrap().steps[0].launches()[0].shape, grid(8));
    }
    let pr = lower(&route(&spec(512, 10, false, Bias::Weight, Gates::Sum)), 0, &[(Rows, 8)], &Device::guess(&st).on(rocm)).unwrap();
    assert_eq!((pr.steps[0].kernel.name(), pr.steps[0].launches()[0].shape), ("rocm_moe_route", grid(8)));
    let Some(s) = cuda() else { return };
    let mut rng = Noise(20261230);
    let mk_rows = |w: usize, r: usize, bv: &[f32], rng: &mut Noise| { let mut x: Vec<f32> = (0..r * w).map(|_| 1.0 / (1.0 + (-((rng.draw() - 0.5) * 10.0)).exp())).collect(); if r >= 8 && w >= 512 { x[w..2 * w].fill(0.125); for i in [0usize, 2, 5, 258, 8, 56, 248] { x[w + i] = 0.75 - bv[i]; } for i in 0..w { x[2 * w + i] = 0.5 - bv[i]; } x[3 * w..4 * w].fill(f32::NEG_INFINITY); for i in [3usize, 19, 300] { x[3 * w + i] = 0.25 + (i as f32) * 1e-3; } x[4 * w..5 * w].fill(f32::NEG_INFINITY); (x[5 * w + 7], x[6 * w + 11]) = (f32::NAN, f32::INFINITY); x[7 * w..8 * w].fill(-1.0); (x[7 * w], x[7 * w + 1], x[7 * w + 2]) = (1.0, -0.0, 0.0); } x };
    for (w, rows) in [(512usize, 1usize), (512, 8), (512, 48), (384, 4), (256, 4)] {
        let bv: Vec<f32> = (0..w).map(|_| ((rng.draw() - 0.5) * 8.0).round() * 0.0625).collect();
        let sc = mk_rows(w, rows, &bv, &mut rng);
        for &(s_bf, b_bf, comp, gates, drop) in &cfg {
            if w != 512 && (drop || gates == Gates::Picked) { continue; }
            let dev = Device::guess(&s).pinned(p_of(s_bf, b_bf)).with_compute(comp);
            let (want, got) = if s_bf && !b_bf { let (g, xt, bt) = (sig_g(drop), Tensor::f32(vec![rows, w], sc.clone()), Tensor::f32(vec![w], bv.clone())); let (pf, pb) = (lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap(), lower(&g, 0, &[(Rows, rows as u64)], &dev.clone().without("cuda_moe_route").without("cuda_topk_small")).unwrap()); (exec(pb, std::slice::from_ref(&bt), std::slice::from_ref(&xt), &s), exec(pf, &[bt], &[xt], &s)) } else { let rs = Route { width: w as u64, top_k: 10, max_rows: 2048, bf16: s_bf, bias: if s_bf { Bias::Input } else { Bias::Weight }, gates, scale: 2.5 }; let (mut g, mut gf) = (route(&rs), route(&Route { bf16: false, ..rs })); if drop { g.entries[0].outputs.truncate(1); gf.entries[0].outputs.truncate(1); } let ((ws, xin), (wb, bin)) = (x_pair_of(vec![rows, w], sc.clone(), s_bf), x_pair_of(vec![w], bv.clone(), b_bf)); let p = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap(); if s_bf { (run(&gf, &[], 0, &[ws, wb]).unwrap(), exec(p, &[], &[xin, bin], &s)) } else { (run(&gf, &[wb], 0, &[ws]).unwrap(), exec(p, &[bin], &[xin], &s)) } };
            let (tol, gg, wg) = (if s_bf || b_bf { 2e-2 } else { 1e-6 }, to_f32(&got[0]), to_f32(&want[0]));
            for i in 0..wg.len() { assert!(gg[i].is_nan() == wg[i].is_nan() && (wg[i].is_nan() || (gg[i] - wg[i]).abs() <= tol), "w={w} r={rows} {s_bf}/{b_bf} {i}"); }
            if !drop { let (gi, wi) = (got[1].indices().unwrap(), want[1].indices().unwrap()); for i in 0..wi.len() { assert!(wg[i] == 0.0 || wg[i].is_nan() || gi[i] == wi[i], "w={w} r={rows} id {i}"); } }
        }
    }
    let sc8 = mk_rows(512, 8, &vec![0.0; 512], &mut rng); check(&s, &spec(512, 10, false, Bias::None, Gates::None), Compute::Exact, &sc8[..512], 0); check(&s, &spec(512, 10, false, Bias::None, Gates::Softmax), Compute::Bf16, &sc8, 0);
    for shift_b in [false, true] {
        let bv: Vec<f32> = (0..512).map(|_| ((rng.draw() - 0.5) * 4.0).round() * 0.0625).collect();
        let (rs, dev) = (spec(512, 10, true, Bias::Input, Gates::Sum), device(&s, true, Compute::Exact));
        let ((ws, xin), (wb, bin)) = (x_pair_of(vec![4, 512], mk_rows(512, 4, &bv, &mut rng), true), x_pair_of(vec![512], bv, true));
        let (want, mut plan) = (run(&route(&Route { bf16: false, ..rs }), &[], 0, &[ws, wb]).unwrap(), lower(&route(&rs), 0, &[(Rows, 4)], &dev).unwrap());
        if shift_b { let buf = plan.buffers.len() as u32; plan.buffers.push(plan.inputs[1].bytes() + 2); if !plan.zones.is_empty() { plan.zones.push(0); } for loc in [&mut plan.inputs[1], &mut plan.steps[0].reads[1]] { (loc.buffer, loc.offset) = (buf, 2); } } else { shift_input(&mut plan, 2); }
        let got = exec(plan, &[], &[xin, bin], &s); assert_close(&to_f32(&got[0]), want[0].floats().unwrap(), 2e-2, "misaligned bias"); assert_eq!(got[1].indices().unwrap(), want[1].indices().unwrap());
    }
}
/// Gate-down checks on overflow, cancellation and leakage.
mod gate_down {
    use super::*;
    const RULE: &str = "cuda_gate_down_mxfp8";
    fn graph(widths: [u64; 2], rank: u64) -> Graph {
        gate_down(&GateDown {
            widths,
            rank,
            slots: 0,
            slot: 0,
            max_rows: 4096,
        })
    }
    fn pins() -> Pins {
        Pins::all(named("mxfp8").expect("mxfp8 form"))
    }
    fn live() -> Option<(Settings, Device)> {
        let mx = |d: Device| d.pinned(pins()).with_compute(Compute::Bf16);
        let g = graph([256, 256], 64);
        let probe = |s: &Settings| lower(&g, 0, &[(Rows, 8)], &mx(Device::guess(s))).unwrap();
        let (settings, platform) = live_platform(probe)?;
        platform.mxfp8_tile()?;
        let dev = mx(Device::guess(&settings).on(platform));
        Some((settings, dev))
    }
    /// An mxfp8 weight of `shape`, zero outside `set`.
    fn sparse(shape: [usize; 2], set: &[(usize, f32)]) -> Tensor {
        let mut raw = vec![0.0f32; shape[0] * shape[1]];
        set.iter().for_each(|&(at, val)| raw[at] = val);
        let mx = named("mxfp8").expect("mxfp8 form");
        Tensor::f32(shape.to_vec(), mx.roundtrip(&raw))
    }
    fn fused(plan: &Plan) -> bool {
        plan.steps.iter().any(|s| s.kernel.name() == RULE)
    }
    fn out(plan: Plan, w: &Tensor, ins: &[Tensor], settings: &Settings) -> Vec<f32> {
        to_f32(&exec(plan, std::slice::from_ref(w), ins, settings)[0])
    }
    fn row(rows: usize, width: usize, val: f32) -> Tensor {
        Tensor::f32(vec![rows, width], vec![val; rows * width])
    }
    fn rel(g: f32, w: f32) -> f32 {
        (g - w).abs() / w.abs().max(1.0)
    }
    /// Huge weights and inputs stay finite. Overflowing squares give zero.
    #[test]
    fn extreme_values() {
        let Some((s, dev)) = live() else { return };
        let g = graph([128, 128], 16);
        let half = |val: f32| {
            let set: Vec<_> = (0..16 * 256)
                .filter(|i| i % 256 < 128)
                .map(|i| (i, val))
                .collect();
            sparse([16, 256], &set)
        };
        let (a, b) = (row(1, 128, 4096.0), row(1, 128, 0.0));
        let w = half(2.0f32.powi(110));
        let want = run(&g, std::slice::from_ref(&w), 0, &[a.clone(), b.clone()]).unwrap();
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert!(fused(&plan));
        let got = out(plan.clone(), &w, &[a, b.clone()], &s);
        assert_close(&got, want[0].floats().unwrap(), 1e-4, "extreme");
        let a = row(1, 128, 2.0f32.powi(70));
        let got = out(plan, &half(1.0), &[a, b], &s);
        assert!(got.iter().all(|&g| g == 0.0));
    }
    /// An extreme row or column leaves others bit-exact.
    #[test]
    fn no_leakage() {
        let Some((s, dev)) = live() else { return };
        let g = graph([256, 256], 64);
        let big = 2.0f32.powi(20);
        let w_row = sparse([64, 512], &[(0, big), (1, -big)]);
        let mut cols = Vec::new();
        (1..64).for_each(|col| cols.extend([(col * 512, big), (col * 512 + 1, -big)]));
        let w_ord = sparse([64, 512], &cols);
        cols.push((0, 2.0f32.powi(110)));
        let w_mix = sparse([64, 512], &cols);
        for rows in [2usize, 16, 128] {
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            assert!(fused(&plan));
            let mut a = vec![1.0f32; rows * 256];
            a[1] = 1.0 + 1.0 / 32.0;
            let zero = row(rows, 256, 0.0);
            let oz = [Tensor::f32(vec![rows, 256], a.clone()), zero.clone()];
            a[256..512].fill(2.0f32.powi(44));
            let mixed = Tensor::f32(vec![rows, 256], a);
            let base = out(plan.clone(), &w_row, &oz, &s);
            let got = out(plan.clone(), &w_row, &[mixed, zero.clone()], &s);
            for c in 0..64 {
                assert_eq!(base[c].to_bits(), got[c].to_bits(), "rows={rows} col={c}");
                assert_eq!(got[64 + c], 0.0, "rows={rows} col={c}");
            }
            if rows <= 8 {
                let want = run(&g, std::slice::from_ref(&w_row), 0, &oz).unwrap();
                assert!(rel(base[0], want[0].floats().unwrap()[0]) < 1e-4);
            }
            let mut tree = vec![2.0f32.powi(50); rows * 256];
            (0..rows).for_each(|r| tree[r * 256] = 2.0f32.powi(64).next_down());
            let tree = Tensor::f32(vec![rows, 256], tree);
            let w_one = sparse([64, 512], &[(0, 1.0)]);
            let got = out(plan.clone(), &w_one, &[tree, zero], &s);
            assert!((0..rows).all(|r| got[r * 64] == 0.0), "rows={rows}");
            let base = out(plan.clone(), &w_ord, &oz, &s);
            let got = out(plan, &w_mix, &oz, &s);
            let want = run(&g, std::slice::from_ref(&w_mix), 0, &oz).unwrap();
            let want = want[0].floats().unwrap();
            for r in 0..rows {
                let at = r * 64;
                assert!(got[at].is_finite() && rel(got[at], want[at]) < 1e-4);
                for c in at + 1..at + 64 {
                    assert_eq!(base[c].to_bits(), got[c].to_bits(), "rows={rows} at={c}");
                }
            }
        }
    }
    /// Outputs of `dev`'s plan and of the unfused plan.
    fn with_parent(g: &Graph, dev: &Device, w: &Tensor, ins: &[Tensor; 2]) -> [Vec<f32>; 2] {
        let (settings, _) = live().expect("a live device");
        let rows = [(Rows, ins[0].shape[0] as u64)];
        let plan = lower(g, 0, &rows, dev).unwrap();
        let parent = lower(g, 0, &rows, &dev.clone().without(RULE)).unwrap();
        assert!(!fused(&parent));
        [out(plan, w, ins, &settings), out(parent, w, ins, &settings)]
    }
    /// A declined plan matches its parent and `first` exactly.
    fn declines(g: &Graph, dev: &Device, w: &Tensor, ins: &[Tensor; 2], first: f32) {
        let rows = [(Rows, ins[0].shape[0] as u64)];
        assert!(!fused(&lower(g, 0, &rows, dev).unwrap()));
        let [got, want] = with_parent(g, dev, w, ins);
        assert_eq!(got[0].to_bits(), want[0].to_bits());
        assert!((got[0] - first).abs() < 1e-4, "{} vs {first}", got[0]);
    }
    /// Rows of one huge lane and many large lanes.
    fn overflow_rows(rows: usize, width: usize, lanes: &[usize]) -> Tensor {
        let mut a = vec![0.0f32; rows * width];
        a[0] = 2.0f32.powi(64).next_down();
        lanes.iter().for_each(|&l| a[l] = 1.25 * 2.0f32.powi(51));
        Tensor::f32(vec![rows, width], a)
    }
    /// Fused and declined plans match the unfused plan.
    #[test]
    fn parent_parity() {
        let Some((_, dev)) = live() else { return };
        let mut a = vec![0.0f32; 16 * 256];
        (0..16).for_each(|r| (a[r * 256], a[r * 256 + 1]) = (1.0, 1.0 + 1.0 / 32.0));
        let ins = [Tensor::f32(vec![16, 256], a), row(16, 384, 0.0)];
        let w = sparse([64, 640], &[(0, 1.0), (1, -1.0)]);
        let unequal = graph([256, 384], 64);
        assert!(fused(&lower(&unequal, 0, &[(Rows, 16)], &dev).unwrap()));
        let [got, want] = with_parent(&unequal, &dev, &w, &ins);
        for r in 0..16 {
            let (g, w) = (got[r * 64], want[r * 64]);
            assert!((g - w).abs() < 1e-4 && g.abs() > 0.1, "r={r}: {g:e} {w:e}");
        }
        let wide = graph([2304, 2304], 64);
        let lanes: Vec<usize> = (1..18).map(|j| 128 * j).collect();
        let ins = [overflow_rows(1, 2304, &lanes), row(1, 2304, 0.0)];
        let w = sparse([64, 4608], &[(0, 1.0)]);
        let warps1 = tuned(&dev, &["pair_rms_concat:warps=1"]);
        let barred = dev.clone().without("pair_lane_rms");
        let barred = barred.without("pair_block_rms");
        let site = barred.clone().pinned(pins().site(Site::Norm, BF16_FORM));
        let narrow = graph([512, 512], 64);
        let lanes: Vec<usize> = [1usize, 2, 4, 8, 16].iter().map(|l| 128 + 4 * l).collect();
        let ins9 = [overflow_rows(9, 512, &lanes), row(9, 512, 0.0)];
        let w9 = sparse([64, 1024], &[(0, 1.0)]);
        let mut a = vec![1.0f32; 512];
        a[1] = 1.0 + 2.0f32.powi(-10);
        let ins1 = [Tensor::f32(vec![1, 512], a), row(1, 512, 0.0)];
        let w1 = sparse([64, 1024], &[(0, 1024.0), (1, -1024.0)]);
        assert!(fused(&lower(&wide, 0, &[(Rows, 1)], &dev).unwrap()));
        let [got, want] = with_parent(&wide, &dev, &w, &ins);
        assert_eq!((got[0].to_bits(), got[0]), (want[0].to_bits(), 0.0));
        declines(&wide, &warps1, &w, &ins, 48.0);
        declines(&narrow, &barred, &w9, &ins9, 0.0);
        declines(&narrow, &site, &w1, &ins1, 0.0);
    }
}
/// `g` with its matmul `which` in a layer region.
fn scoped(mut g: Graph, which: usize) -> Graph {
    let mut mats = Vec::new();
    for (i, n) in g.nodes.iter().enumerate() {
        if n.op == Op::Matmul {
            mats.push(i);
        }
    }
    let at = mats[which];
    let id = NodeId(at as u32);
    g.regions.push(Region {
        kind: Composite::Layer,
        start: id,
        end: NodeId(id.0 + 1),
        inputs: g.nodes[at].args.clone(),
        outputs: vec![id],
        named: None,
    });
    g
}
/// Exact compute on one matmul rejects its rule.
#[test]
fn hc_mix_exact_rejects() {
    let recipe = Recipe {
        pins: Pins::all(BF16_FORM),
        compute: Compute::Bf16,
        scoped: vec![Scoped {
            at: "layer.0".into(),
            compute: Some(Compute::Exact),
            ..Scoped::default()
        }],
        ..Recipe::default()
    };
    let dev = Device::guess(&Settings::default())
        .on(gb10_host())
        .with(&recipe);
    let pre = hc_mix(&HcMix {
        part: HcPart::Pre,
        hidden: 2560,
        rank: 320,
        inject: 4,
        batch: 0,
        bf16_down: false,
        bf16_hn: false,
        bf16_weights: true,
        max_rows: 2048,
        inject_first: false,
    });
    let inject = "cuda_hc_down_inject";
    for (which, rule) in [inject, inject, "cuda_hc_up_mix"].into_iter().enumerate() {
        let plan = lower(&scoped(pre.clone(), which), 0, &[(Rows, 2048)], &dev).unwrap();
        assert!(plan.steps.iter().all(|s| s.rule != rule), "matmul {which}");
    }
}
/// Few rows fuse, except one FP32 row.
#[test]
fn up_mix_wins_gb10() {
    for [bf16_down, bf16_hn] in [[false; 2], [true, false], [true; 2]] {
        let q8 = Pins::all(named("q8_0").unwrap());
        let dev = Device::default()
            .on(cuda_gb10("sm_121"))
            .pinned(if bf16_down { bf16_io(q8) } else { q8 })
            .with_compute(Compute::Bf16);
        let mut g = hc_mix(&HcMix {
            part: HcPart::UpMix,
            hidden: 2048,
            rank: 256,
            inject: 0,
            batch: 0,
            bf16_down,
            bf16_hn,
            bf16_weights: false,
            max_rows: 128,
            inject_first: false,
        });
        // Past the cache, so each launch reads its weights cold.
        let ty = TensorType::new(vec![8192u64.into(); 2], DType::F32);
        g.weights.push(Weight {
            path: Vec::new(),
            ty: ty.clone(),
        });
        let node = push_node(&mut g, Op::Weight(1), Vec::new(), ty);
        let role = Role::Logits;
        g.entries[0].outputs.push(Output { role, node });
        for rows in [1, 2, 4, 8, 16] {
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            let fused = names(&plan) == ["cuda_hc_up_mix"];
            assert_eq!(fused, bf16_down || rows > 1, "{rows} rows, {bf16_down}");
        }
    }
}
type TopCase<'a> = (usize, usize, u64, &'a [&'a str], &'a str);
/// Values on a 1/8 grid tie at the threshold.
#[test]
fn top_k_ties() {
    let Some(s) = cuda() else { return };
    let mut rng = Noise(4099);
    let rk = |w| ["fast_top_k:splits=1", "fast_top_k:min_row_rows=1", w];
    let kw = rk("fast_top_k:row_wide_min_width=16384");
    let kf = rk("fast_top_k:row_full_min_width=49152");
    let cases: &[TopCase<'_>] = &[
        (1, 65_536, 2048, &[], "fast_top_k"),
        (256, 16_384, 256, &[], ""),
        (256, 16_384, 256, &["fast_top_k:splits=4"], "fast_top_k"),
        (16, 16_385, 2048, &[], "fast_top_k"),
        (16, 32_768, 2048, &[], "fast_top_k"),
        (16, 32_768, 2048, &kw, "fast_top_k_row_wide"),
        (16, 65_536, 2048, &kf, "fast_top_k_row_full"),
    ];
    let pins = [Pins::default(), bf16_io(Pins::all(BF16_FORM))];
    for bf16 in [false, true] {
        let dev = Device::guess(&s).pinned(pins[usize::from(bf16)].clone());
        for &c in cases {
            run_topk(&s, &dev, &mut rng, c, Backend::Cuda, bf16);
        }
    }
}
const PNI: &str = "cuda_hc_post_norm_inject";
fn g_inj(hc: u64, hidden: u64, bf16: bool, n: u64, wb: bool, s1: f32, s2: f32) -> Graph {
    hc_post(&HcPost {
        hc,
        hidden,
        bf16,
        swap_add: false,
        swap_mul: false,
        gated: false,
        norm: true,
        export_mul: false,
        export_rms: false,
        max_rows: u64::MAX,
        inject: Some(HcInject {
            n_inj: n,
            bf16_weight: wb,
            s1: Some(s1),
            s2: Some(s2),
            export_mid: false,
            export_hn: false,
        }),
    })
}
/// Non-finite pre/post scales decline the fused inject kernel.
#[test]
fn nonfinite_scale_declines() {
    let pins = bf16_io(Pins::default()).pin("w_inj", BF16_FORM);
    let dev = Device::guess(&Settings::default())
        .pinned(pins)
        .on(gb10_host());
    for (s1, s2) in [(f32::NAN, 2.0), (0.25, f32::INFINITY)] {
        let g = g_inj(4, 2560, true, 4, true, s1, s2);
        let p = lower(&g, 0, &[(Rows, 64)], &dev).unwrap();
        assert!(p.steps.iter().all(|x| x.rule != PNI));
    }
}
/// Non-root inject folds per-128 a8 prep safely.
#[test]
fn hc_fold_nonroot() {
    let mut plat = gb10_host();
    plat.limits.dynamic_group_bytes = 99 << 10;
    let mut pins = bf16_io(Pins::default()).pin("w_inj", BF16_FORM);
    pins = pins.pin("w_dn", named("q8_0").unwrap());
    pins.act_dtypes.dense = ActDtype::Int8;
    let dev = Device::default().on(plat).pinned(pins);
    let dev = dev.with_compute(Compute::Bf16);
    for (n, two, skip, i8g) in [(4, 0, true, 1), (8, 0, false, 1), (4, 1, false, 2)] {
        let mut g = g_inj(4, 256, true, n, true, 0.25, 2.0);
        let (inj, hn) = (g.entries[0].outputs[0].node, g.entries[0].outputs[1].node);
        let [r, c1, c256]: [DimExpr; 3] = [Rows.into(), 1.into(), 256.into()];
        let wd = vec![c256.clone(), 1024u64.into()];
        let mut w = g.weights[0].clone();
        (w.path, w.ty.shape) = (vec![PathSeg::Field("w_dn".into())], Shape(wd.clone()));
        g.weights.extend(std::iter::repeat_n(w, 1 + two));
        let mut add = |op, a, d| push_node(&mut g, op, a, TensorType::new(d, DType::Bf16));
        let wn = add(Op::Weight(1), vec![], wd.clone());
        let mm = add(Op::Matmul, vec![hn, wn], vec![r.clone(), c256.clone()]);
        let ir = vec![r.clone(), n.into(), c1];
        let out0 = add(Op::View(View::Reshape(Shape(ir.clone()))), vec![inj], ir);
        let mut out1 = mm;
        if two != 0 {
            let wn2 = add(Op::Weight(2), vec![], wd);
            let mm2 = add(Op::Matmul, vec![hn, wn2], vec![r.clone(), c256.clone()]);
            out1 = add(Op::Row(Row(vec![Stage::Add])), vec![mm, mm2], vec![r, c256]);
        }
        (g.entries[0].outputs[0].node, g.entries[0].outputs[1].node) = (out0, out1);
        let p = lower(&g, 0, &[(Rows, 1024)], &dev).unwrap();
        let cnt = |x| p.steps.iter().filter(|s| s.kernel.name() == x).count();
        assert_eq!((cnt("cuda_int8_g"), cnt("cuda_int8_g_prep_a8")), (i8g, 0));
        let pni = p.steps.iter().find(|s| s.kernel.name() == PNI).unwrap();
        let src = fixed_src(pni.kernel.source(), Backend::Cuda);
        assert!(src.contains("HCP_FOLD_I8G 1") && src.contains("HCP_SKIP_HN 1") == skip);
    }
}
/// Extreme 1e20f pre-scale stability for fast and wide paths.
#[test]
fn prescale_stability() {
    let Some(s) = cuda() else { return };
    let mut rng = Noise(4242);
    let dev = Device::guess(&s).pinned(Pins::default().pin("w_inj", BF16_FORM));
    for h in [2560usize, 3072usize] {
        let (kd, hu) = (4 * h, h as u64);
        let g = g_inj(4, hu, false, 4, true, 0.25, 2.0);
        let p = lower(&g, 0, &[(Rows, 33)], &dev).unwrap();
        assert_eq!(p.steps[0].rule, PNI);
        let w = rng.scaled(&[4, kd], true, (kd as f32).sqrt().recip());
        let shapes = [vec![33, 4, h], vec![33, h], vec![33, 4], vec![kd]];
        let b = shapes.map(|sh| rng.scaled(&sh, false, 0.5));
        let up = |t: &Tensor| {
            let v = to_f32(t).iter().map(|x| x * 1e20).collect();
            Tensor::f32(t.shape.to_vec(), v)
        };
        let big = [up(&b[0]), up(&b[1]), b[2].clone(), b[3].clone()];
        let wf = Tensor::f32(w.shape.to_vec(), to_f32(&w));
        let want = run(&g_inj(4, hu, false, 4, false, 0.25, 2.0), &[wf], 0, &b).unwrap();
        let outs = exec(p, std::slice::from_ref(&w), &big, &s);
        for (i, (go, wo)) in outs.iter().zip(&want).take(2).enumerate() {
            let (gv, wv) = (to_f32(go), wo.floats().unwrap());
            assert!(gv.iter().all(|v| v.is_finite()) && max_abs_diff(&gv, wv) <= [5e-4, 5e-3][i]);
        }
    }
}
/// BF16 RNE tie-to-even, saturation, and pinned intermediate rounding.
#[test]
fn bf16_rne_and_sat() {
    let Some(s) = cuda() else { return };
    let mut rng = Noise(4242);
    let pins = bf16_io(Pins::default()).pin("w_inj", BF16_FORM);
    let dev = Device::guess(&s).pinned(pins);
    let g = g_inj(2, 16, false, 2, true, 0.5, 2.0);
    let w = rng.scaled(&[2, 32], true, 0.25);
    let mut hv = vec![1.0f32; 33 * 32];
    (hv[0], hv[1], hv[2]) = (1.0 + 1.0 / 256.0, 1.0 + 3.0 / 256.0, 3.4e38);
    let z = |sh: &[usize]| Tensor::f32(sh.to_vec(), vec![0.0; sh.iter().product()]);
    let h = Tensor::f32(vec![33, 2, 16], hv);
    let x = [h, z(&[33, 16]), z(&[33, 2]), z(&[32])];
    let p = lower(&g, 0, &[(Rows, 33)], &dev).unwrap();
    let pp = lower(&g, 0, &[(Rows, 33)], &dev.without(PNI)).unwrap();
    let got = exec(p, std::slice::from_ref(&w), &x, &s);
    let gp = exec(pp, std::slice::from_ref(&w), &x, &s);
    let (hyp, g0, p0) = (to_f32(&got[2]), to_f32(&got[0]), to_f32(&gp[0]));
    assert_eq!((hyp[0], hyp[1]), (1.0, 1.015_625));
    assert!(hyp[2].is_infinite() && hyp[2].is_sign_positive());
    assert!(max_abs_diff(&g0[g0.len() / 33..], &p0[p0.len() / 33..]) <= 2e-2);
}
fn scaled_top_k(r: u64, w: u64, k: u64) -> Graph {
    use tessera_graph::{Dim, DimName::TopK, EntryKind, Role::Logits, TensorType};
    use tessera_trace::{Model, Port};
    let (b, f) = (Dim::bounded, Dim::fixed);
    let m = Model::new(vec![b(Rows, r), b(Context, w), f(TopK, k)]);
    let ty = TensorType::new([Rows, Context], DType::F32);
    let [x] = m.entry(EntryKind::Forward, [Port { role: Logits, ty }]);
    m.finish([(Logits, &x.scale(1.0).top_k(TopK))])
}
fn low_top(g: &Graph, r: u64, w: u64, d: &Device) -> Plan {
    lower(g, 0, &[(Rows, r), (Context, w)], d).unwrap()
}
fn topk_step<'a>(p: &'a Plan, name: &str) -> &'a tessera_lower::Step {
    p.steps.iter().find(|s| s.kernel.name() == name).unwrap()
}
fn topk_src(s: &tessera_lower::Step, b: Backend) -> (&'static str, bool) {
    match s.kernel.source() {
        Source::Fixed { entry, text } => (entry, text[b].contains("#define TOPK_BF16 1\n")),
        Source::Made(_) => ("", false),
    }
}
fn run_topk(s: &Settings, dev: &Device, rng: &mut Noise, c: TopCase<'_>, b: Backend, bf16: bool) {
    let ((r, w, k, knob, want_k), rocm) = (c, b == Backend::Rocm);
    let (g, mut x) = (scaled_top_k(r as u64, w as u64, k), vec![0.0; r * w]);
    x.fill_with(|| (rng.draw() * 8.0).round() / 8.0);
    let h = [
        [4.0, 4.0, 0.0, -0.0, f32::NAN, f32::NEG_INFINITY],
        [4.0, f32::INFINITY, 4.0, 0.0, -0.0, f32::NAN],
    ][usize::from(rocm)];
    x[..6].copy_from_slice(&h);
    x[w - 1] = f32::NEG_INFINITY;
    if r >= 2 && bf16 {
        for v in &mut x[w..2 * w] {
            *v = -1.0 - (*v).abs() * 0.125;
        }
    }
    if r >= 3 && bf16 {
        for (i, v) in x[2 * w..3 * w].iter_mut().enumerate() {
            *v = [0.0, -0.0, -1.0, 0.5][(i % 7).min(3)];
        }
    }
    if rocm && r >= 4 {
        x[3 * w..4 * w].fill(f32::NEG_INFINITY);
        x[3 * w + 7] = 1.5;
    }
    let ins = [Tensor::f32(vec![r, w], x)];
    let want = run(&g, &[], 0, &ins).unwrap();
    let plan = low_top(&g, r as u64, w as u64, &tuned(dev, knob));
    if !rocm {
        let st = match want_k {
            "" => plan.steps.iter().find(|s| s.rule == "fast_top_k").unwrap(),
            k => topk_step(&plan, k),
        };
        let (e, is_bf) = topk_src(st, b);
        assert!(is_bf == bf16 && e.starts_with("tessera_topk_"));
        assert_eq!(e.starts_with("tessera_topk_bf16_"), bf16);
    } else if !want_k.is_empty() {
        assert_eq!(topk_src(topk_step(&plan, want_k), b).1, bf16);
    }
    assert_eq!(
        exec(plan, &[], &ins, s)[0].indices().unwrap(),
        want[0].indices().unwrap()
    );
}
#[test]
fn cuda_topk_bf16() {
    let base = Device::guess(&Settings::default()).on(gb10_host());
    let d_bf = base.clone().pinned(bf16_io(Pins::all(BF16_FORM)));
    let lp = |r, w, d: &Device| low_top(&scaled_top_k(r, w, 2048), r, w, d);
    let (p0, b) = (lp(128, 4096, &base), Backend::Cuda);
    let s0 = topk_step(&p0, "fast_top_k_row");
    let t0 = fixed_src(s0.kernel.source(), b);
    assert_eq!(topk_src(s0, b), ("tessera_topk_row", false));
    assert_eq!(t0.matches("#define TOPK_BF16").count(), 1);
    let no_cast = |n: &&str| !n.contains("widen") && !n.contains("narrow");
    let sp = ["hist", "filter", "finish"];
    for (r, w, tags) in [
        (128, 4096, &["row"][..]),
        (128, 32_768, &["row_wide"]),
        (128, 49_152, &["row_full"]),
        (1, 65_536, &sp),
    ] {
        let p = lp(r, w, &d_bf);
        assert!(names(&p).iter().all(no_cast));
        for &t in tags {
            let st = topk_step(
                &p,
                ["fast_top_k", &format!("fast_top_k_{t}")][usize::from(t != "finish")],
            );
            let (e, bf) = topk_src(st, b);
            assert!(bf && e == format!("tessera_topk_bf16_{t}"));
            assert!(t != "row" || st.kernel.load_key() != s0.kernel.load_key());
        }
    }
    let f16 = Pins::all(F16_FORM).activations(F16_FORM).outputs(F16_FORM);
    let ns = names(&lp(128, 4096, &base.pinned(f16)));
    assert!(ns.iter().all(|n| !n.starts_with("fast_top_k")));
}
#[test]
fn indexer_bf16_parity() {
    use tessera_cuda_attention as _;
    tessera_rule_cases::testing::indexer::indexer_bf16_parity();
}
#[test]
fn rocm_top_k_plans() {
    let cu = include_str!("../src/topk.cu");
    assert!(knob_faults().is_empty() && bare_bounds(cu, Backend::Rocm) == 0);
    let rocm = |a| Device::guess(&Settings::default()).on(Platform::preset("rocm", a).expect(a));
    let (dev, cdna) = (rocm("gfx1151"), rocm("gfx942"));
    let wt = |r, w| WideTopK {
        max_rows: r,
        max_width: w,
        top_k: 2048,
    };
    let lp = |r, w, d: &Device| low_top(&wide_top_k(&wt(r, w)), r, w, d);
    let no_rk = |p: &Plan| names(p).iter().all(|n| !n.starts_with("rocm_top_k"));
    let (p_split, rk) = (lp(1, 16_384, &dev), "rocm_top_k");
    let ns = names(&p_split);
    assert!(ns.contains(&"rocm_top_k_hist") && ns.contains(&rk));
    assert!(names(&lp(1, 4096, &dev)).contains(&"rocm_top_k_row"));
    assert!(names(&lp(128, 16_384, &dev)).contains(&"rocm_top_k_row_wide"));
    assert!(names(&lp(128, 32_768, &dev)).contains(&"rocm_top_k_row_full"));
    assert!(no_rk(&lp(1, 128, &dev)) && no_rk(&lp(1, 2048, &dev)) && no_rk(&lp(1, 16_384, &cdna)));
    let d_bf = dev.clone().pinned(bf16_io(Pins::all(BF16_FORM)));
    let p_bf = low_top(&scaled_top_k(1, 4096, 2048), 1, 4096, &d_bf);
    assert!(topk_src(topk_step(&p_bf, "rocm_top_k_row"), Backend::Rocm).1);
    let p_w = lp(1, 16_384, &tuned(&dev, &["rocm_top_k:waves_per_eu=4"]));
    let (s0, s1) = (topk_step(&p_split, rk), topk_step(&p_w, rk));
    assert!(fixed_src(s1.kernel.source(), Backend::Rocm).contains("#define ROCM_TOPK_WAVES 4\n"));
    assert_ne!(s0.kernel.load_key(), s1.kernel.load_key());
}
#[test]
fn rocm_top_k_parity() {
    let b = Backend::Rocm;
    let Some(s) = live_runs(b) else { return };
    let base = Device::guess(&s);
    if base.platform.limits.lanes != 32 {
        return;
    }
    let mut rng = Noise(4099);
    let (k_sp1, k_sp4) = (["rocm_top_k:splits=1"], ["rocm_top_k:splits=4"]);
    let f32s: &[TopCase<'_>] = &[
        (1, 128, 128, &[], ""),
        (1, 2048, 2048, &[], ""),
        (1, 4096, 2048, &[], "rocm_top_k_row"),
        (4, 4097, 2048, &[], "rocm_top_k_row"),
        (1, 16_384, 2048, &[], "rocm_top_k"),
        (1, 32_768, 2048, &[], "rocm_top_k"),
        (1, 65_536, 2048, &[], "rocm_top_k"),
        (4, 16_385, 2048, &k_sp1, "rocm_top_k_row_wide"),
        (4, 16_385, 2048, &k_sp4, "rocm_top_k"),
        (4, 32_768, 2048, &k_sp1, "rocm_top_k_row_full"),
    ];
    let bf16s: &[TopCase<'_>] = &[
        (1, 2048, 2048, &[], ""),
        (4, 4097, 2048, &[], "rocm_top_k_row"),
        (2, 16_385, 2048, &k_sp1, "rocm_top_k_row_wide"),
        (2, 32_768, 2048, &k_sp1, "rocm_top_k_row_full"),
        (4, 16_385, 2048, &k_sp4, "rocm_top_k"),
        (1, 65_536, 2048, &[], "rocm_top_k"),
    ];
    for (bf16, cases) in [(false, f32s), (true, bf16s)] {
        let f = if bf16 { BF16_FORM } else { F32_FORM };
        let dev = base.clone().pinned(Pins::all(f).activations(f).outputs(f));
        for &c in cases {
            run_topk(&s, &dev, &mut rng, c, b, bf16);
        }
    }
}
