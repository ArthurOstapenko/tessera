//! Verifies native Metal grouped-query attention over listed keys.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;
use tessera_rule_cases::testing::metal::{advance, metal, rows};
use tessera_rule_cases::testing::{has_step as has, m4_pro};

use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, PathSeg, Port, Qsa, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F16_FORM, FP8_FORM, Load};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Device, Pins, lower};
use tessera_run::Run;
use tessera_testkit::{Noise, graphs, max_abs_diff};
use tessera_trace::Model;

const SKIP: u32 = u32::MAX;
// 2^122: a hundred such values pass f32::MAX.
const BIG: f32 = f32::from_bits(249 << 23);

fn row_port(role: Role) -> Port {
    Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    }
}

fn finish_attend(m: Model, tensors: [&tessera_trace::Tensor; 6], act: bool, scale: f32) -> Graph {
    let [q, k, v, ids, slots, pos] = tensors;
    let q_in = if act { q.scale(1.0) } else { q.clone() };
    let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let by = [slots, pos];
    let qkv = [
        &q_in,
        &k.append(&m.kept(kv_ty.clone()), by),
        &v.append(&m.kept(kv_ty), by),
    ];
    let out = m.attend_rows(Mask::Causal, scale, qkv, by, Some(ids));
    m.finish([(Role::Tokens, &if act { out.scale(1.0) } else { out })])
}

fn base_dims(heads: u64, kv_heads: u64, width: u64, max_rows: u64) -> Vec<Dim> {
    vec![
        Dim::bounded(Seqs, 3),
        Dim::bounded(Context, 4096),
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ]
}

fn graph(heads: u64, kv_heads: u64, width: u64, picks: u64, act: bool) -> Graph {
    let mut dims = base_dims(heads, kv_heads, width, 2048);
    dims.push(Dim::fixed(Picks, picks));
    let m = Model::new(dims);
    let [q, k, v, ids, slots, pos] = m.entry(
        EntryKind::Step,
        [
            graphs::floats([Rows, Heads, HeadDim]),
            graphs::floats([Rows, KvHeads, HeadDim]),
            graphs::floats([Rows, KvHeads, HeadDim]),
            graphs::ids([Rows, Picks]),
            row_port(Role::Slots),
            row_port(Role::Positions),
        ],
    );
    finish_attend(m, [&q, &k, &v, &ids, &slots, &pos], act, 0.125)
}

fn m5_ultra() -> tessera_lower::Platform {
    let mut m5 =
        tessera_rule_cases::testing::metal::apple("applegpu_g17d", "Apple M5 Ultra", 80, 800e9);
    m5.limits.msl_bfloat = true;
    m5.limits.tensor_ops = true;
    m5
}

/// Each row's picks: none, or past, repeated and future keys.
fn pick_lists(positions: &[u32], picks: usize, keys: u32, d: &mut Noise) -> Vec<u32> {
    let mut ids = vec![SKIP; positions.len() * picks];
    for (r, &pos) in positions.iter().enumerate() {
        let live = (r * 7 + 3) % (picks + 1);
        for i in 0..live {
            let w = d.word();
            ids[r * picks + i] = match w % 9 {
                0 => (pos + 1 + w % 5).min(keys - 1),
                1 => pos,
                _ => w % (pos + 1),
            };
        }
    }
    ids
}

/// Noise in [-1, 1), or `s` times [1, 2) noise.
fn fill(shape: Vec<usize>, d: &mut Noise, big: Option<f32>) -> Tensor {
    let n = shape.iter().product();
    let one = |v: f32| big.map_or(v, |s| (v.abs() + 1.0) * s);
    Tensor::f32(shape, (0..n).map(|_| one(d.draw())).collect())
}

fn raw_step(
    s: &[(u32, u32, u32)],
    [h, kh, w, p]: [usize; 4],
    big: Option<f32>,
    d: &mut Noise,
) -> (usize, u32, [Tensor; 6]) {
    let (slots, pos) = rows(s);
    let (n, ctx) = (slots.len(), pos.iter().max().unwrap() + 1);
    let ids = pick_lists(&pos, p, ctx, d);
    let ins = [
        fill(vec![n, h, w], d, big.map(|_| 0.0)),
        fill(vec![n, kh, w], d, None),
        fill(vec![n, kh, w], d, big),
        Tensor::u32(vec![n, p], ids),
        Tensor::u32(vec![n], slots),
        Tensor::u32(vec![n], pos),
    ];
    (n, ctx, ins)
}

fn check_out(got: &[f32], want: &[f32], scale: f32, tol: f32) {
    let unit = |xs: &[f32]| xs.iter().map(|x| x / scale).collect::<Vec<_>>();
    let off = max_abs_diff(&unit(got), &unit(want));
    assert!(
        got.iter().all(|x| x.is_finite()) && off < tol,
        "off {off:e}"
    );
}

#[test]
fn listed_metal_matches() {
    let Some(settings) = metal() else { return };
    let mut draws = Noise(131);
    let layouts: [&'static dyn Layout; 2] = [&kept::Dense, &kept::PAGED16];
    let forms: [(Option<&'static dyn Load>, f32, bool); 4] = [
        (None, 2e-4, true),
        (Some(BF16_FORM), 3e-2, true),
        (Some(F16_FORM), 3e-2, false),
        (Some(FP8_FORM), 0.25, false),
    ];
    let chunks: [&[(u32, u32, u32)]; 3] = [
        &[(0, 0, 21), (2, 0, 13)],
        &[(0, 21, 1), (2, 13, 1)],
        &[(0, 22, 5), (2, 14, 2)],
    ];
    let shapes = [
        (16, 1, 256),
        (32, 1, 256),
        (16, 2, 256),
        (24, 4, 256),
        (8, 1, 128),
        (4, 2, 64),
        (8, 2, 192),
        (20, 2, 64),
    ];
    for &(heads, kv_heads, width) in &shapes {
        let g = graph(heads, kv_heads, width, 100, false);
        for ((kv_form, tol, wide), big) in forms.into_iter().flat_map(|f| [(f, false), (f, true)]) {
            if big && !wide {
                continue;
            }
            let pins = kv_form.map_or_else(Pins::default, |f| Pins::default().kept(f));
            let base = Device::guess(&settings).pinned(pins);
            let (v_big, scale) = (big.then_some(BIG), if big { BIG } else { 1.0 });
            for layout in layouts {
                for splits in [1u64, 3] {
                    let mut store = Store::default();
                    let device = cfg_dev(base.clone(), layout, None, splits);
                    let mut runner: Option<Box<dyn Run>> = None;
                    for segs in chunks {
                        let dims = [heads as usize, kv_heads as usize, width as usize, 100];
                        let (n, ctx, ins) = raw_step(segs, dims, v_big, &mut draws);
                        let want = run_kept(&g, &[], &mut store, 0, &ins).unwrap();
                        let plan = lower(&g, 0, &sz(3, n as u64, u64::from(ctx)), &device).unwrap();
                        let used = has(&plan, "listed_metal");
                        assert_eq!(used, device.platform.limits.msl_bfloat);
                        assert_eq!(has(&plan, "mla_metal_reduce"), used && splits > 1);
                        let got = advance(&mut runner, plan, &settings, None, &ins).remove(0);
                        check_out(got.floats().unwrap(), want[0].floats().unwrap(), scale, tol);
                    }
                }
            }
        }
    }
}

#[test]
fn listed_plan_rows_scope() {
    let g = tessera_testkit::freeze_local_rows(graph(16, 2, 64, 100, false), 4);
    let base = Device::default().on(m4_pro(true)).favoring("listed_metal");
    for (spec, reduced) in [
        ("listed_metal:splits=3,rows=16,chip=apple9", true),
        ("listed_metal:splits=3,rows=4,chip=apple9", false),
    ] {
        let mut dev = base.clone();
        dev.knobs.parse(spec).unwrap();
        let plan = lower(&g, 0, &sz(3, 16, 64), &dev).unwrap();
        assert!(has(&plan, "listed_metal"), "{spec}");
        assert_eq!(has(&plan, "mla_metal_reduce"), reduced, "{spec}");
    }
}

fn listed_entry(plan: &tessera_lower::Plan) -> String {
    plan.steps
        .iter()
        .find(|s| s.kernel.name() == "listed_metal")
        .expect("listed_metal selected")
        .kernel
        .source()
        .entry()
        .to_owned()
}

fn plan_dev(plat: tessera_lower::Platform, pins: Pins) -> Device {
    Device::default()
        .on(plat)
        .pinned(pins)
        .favoring("listed_metal")
}

fn cfg_dev(mut d: Device, layout: &'static dyn Layout, share: Option<u64>, splits: u64) -> Device {
    d.kept = layout;
    if let Some(sh) = share {
        d.knobs.set("listed_metal:share", sh).unwrap();
    }
    d.knobs.set("listed_metal:splits", splits).unwrap();
    d
}

fn sz(s: u64, r: u64, c: u64) -> [(DimName, u64); 3] {
    [(Seqs, s), (Rows, r), (Context, c)]
}

#[test]
fn listed_plan_tx() {
    let (g, ga) = (
        graph(16, 1, 256, 2048, false),
        graph(16, 1, 256, 2048, true),
    );
    let gf = graph(32, 1, 256, 2048, true);
    let mut p_tx = m4_pro(true);
    p_tx.limits.tensor_ops = true;
    let bf = Pins::default().kept(BF16_FORM);
    let mut op = bf.clone();
    op.activations = BF16_FORM;

    for (gr, r, pins, want, red, cast) in [
        (&ga, 512, op.clone(), "lm_tx_256_bf16", false, false),
        (&ga, 1, op.clone(), "lm_tx_256_bf16", true, false),
        (&g, 8, bf, "lm_tx_256_bf16", true, true),
        (&g, 512, Pins::default(), "lm_256_f32", false, false),
        (&gf, 64, op.clone(), "lm_tx_256_bf16", true, false),
    ] {
        let p = lower(gr, 0, &sz(1, r, 2048), &plan_dev(p_tx.clone(), pins)).unwrap();
        assert_eq!(listed_entry(&p), want, "rows={r}");
        assert_eq!(has(&p, "mla_metal_reduce"), red, "rows={r}");
        assert_eq!(has(&p, "mla_metal_cast_q"), cast, "rows={r}");
    }

    let dm = plan_dev(m5_ultra(), op.clone());
    for gm in [&ga, &gf] {
        for r in [1u64, 4, 8, 64, 512, 2048] {
            let p = lower(gm, 0, &sz(1, r, 4096), &dm).unwrap();
            assert_eq!(listed_entry(&p), "lm_tx_256_bf16", "M5 rows={r}");
        }
    }
    let old = plan_dev(m4_pro(true), op);
    let p_old = lower(&ga, 0, &sz(1, 512, 2048), &old).unwrap();
    assert_eq!(listed_entry(&p_old), "lm_256_bf16");
}

#[test]
fn listed_tx_bf16() {
    let Some(settings) = metal() else { return };
    let mut draws = Noise(271);
    let mut pins = Pins::default().kept(BF16_FORM);
    pins.activations = BF16_FORM;
    let base = Device::guess(&settings).pinned(pins);
    let segs_list: [&[(u32, u32, u32)]; 3] = [
        &[(0, 0, 64), (1, 0, 32)],
        &[(0, 64, 1), (1, 32, 1)],
        &[(0, 65, 8)],
    ];
    for heads in [16u64, 32] {
        let g = graph(heads, 1, 256, 128, true);
        for (layout, splits) in [(&kept::Dense as &dyn Layout, 1u64), (&kept::PAGED16, 4)] {
            let mut store = Store::default();
            let dev = cfg_dev(base.clone(), layout, None, splits);
            let mut runner: Option<Box<dyn Run>> = None;
            for segs in segs_list {
                let (n, ctx, ins) = raw_step(segs, [heads as usize, 1, 256, 128], None, &mut draws);
                let want = run_kept(&g, &[], &mut store, 0, &ins).unwrap();
                let plan = lower(&g, 0, &sz(3, n as u64, u64::from(ctx)), &dev).unwrap();
                if dev.platform.limits.tensor_ops && (n >= 8 || splits == 1) {
                    assert_eq!(listed_entry(&plan), "lm_tx_256_bf16");
                }
                assert_eq!(has(&plan, "mla_metal_reduce"), splits > 1);
                assert!(!has(&plan, "mla_metal_cast_q"));
                let got = advance(&mut runner, plan, &settings, None, &ins).remove(0);
                check_out(got.floats().unwrap(), want[0].floats().unwrap(), 1.0, 4e-2);
            }
        }
    }
}

fn qsa_graph(heads: u64, kv_heads: u64, width: u64, budget: u32, act: bool) -> Graph {
    let (ih, id) = (DimName::named("IndexHeads"), DimName::named("IndexDim"));
    let mut dims = base_dims(heads, kv_heads, width, 8192);
    dims.extend([Dim::fixed(ih, 4), Dim::fixed(id, 32)]);
    let m = Model::new(dims);
    let [qi, kr, q, k, v, slots, pos] = m.entry(
        EntryKind::Step,
        [
            graphs::floats([Rows, ih, id]),
            graphs::floats([Rows, id]),
            graphs::floats([Rows, Heads, HeadDim]),
            graphs::floats([Rows, KvHeads, HeadDim]),
            graphs::floats([Rows, KvHeads, HeadDim]),
            row_port(Role::Slots),
            row_port(Role::Positions),
        ],
    );
    let by = [&slots, &pos];
    let kn_ty = TensorType::new([id], DType::F32);
    let kr_ty = TensorType::new([Seqs, Context, id], DType::F32);
    let kn = m.weight(&[PathSeg::Field("k_norm".into())], kn_ty);
    let kr_all = kr.append(&m.kept(kr_ty), by);
    let qsa = Qsa {
        compress: 4,
        budget,
        rotary: 8,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope: None,
        block_cache: None,
    };
    let ids = m.qsa_rows_mrope(qsa, [&qi, &kr_all, &kn], by, None);
    finish_attend(m, [&q, &k, &v, &ids, &slots, &pos], act, 0.0625)
}

fn qsa_step(
    s: &[(u32, u32, u32)],
    h: usize,
    kh: usize,
    d: &mut Noise,
) -> (usize, u32, [Tensor; 7]) {
    let (slots, pos) = rows(s);
    let (n, ctx) = (slots.len(), pos.iter().max().unwrap() + 1);
    let ins = [
        fill(vec![n, 4, 32], d, None),
        fill(vec![n, 32], d, None),
        fill(vec![n, h, 256], d, None),
        fill(vec![n, kh, 256], d, None),
        fill(vec![n, kh, 256], d, None),
        Tensor::u32(vec![n], slots),
        Tensor::u32(vec![n], pos),
    ];
    (n, ctx, ins)
}

#[test]
fn listed_plan_g8() {
    let pins = Pins::default().kept(BF16_FORM);
    let dm = plan_dev(m5_ultra(), pins.clone());
    let g_raw = graph(16, 2, 256, 2048, false);
    for r in [1u64, 4, 8, 64, 512, 2048] {
        let p = lower(&g_raw, 0, &sz(1, r, 4096), &dm).unwrap();
        assert_eq!(listed_entry(&p), "lm_tx8_256_bf16");
        assert!(!has(&p, "mla_metal_cast_q") && !has(&p, "listed_metal_prep"));
    }
    let g_qsa = qsa_graph(16, 2, 256, 2048, false);
    for (r, share, want, prep) in [
        (1u64, None, "lm_tx8_256_bf16", false),
        (8, None, "lm_tx8_256_bf16", false),
        (64, None, "lm_s2_256_bf16", true),
        (8192, None, "lm_s2_256_bf16", true),
        (64, Some(0), "lm_tx8_256_bf16", false),
    ] {
        let mut dev = dm.clone();
        if let Some(s) = share {
            dev.knobs.set("listed_metal:share", s).unwrap();
        }
        let p = lower(&g_qsa, 0, &sz(1, r, 4096), &dev).unwrap();
        assert_eq!(listed_entry(&p), want);
        assert_eq!(has(&p, "listed_metal_prep"), prep);
    }
    let p_old = lower(&g_qsa, 0, &sz(1, 64, 4096), &plan_dev(m4_pro(true), pins)).unwrap();
    assert_eq!(listed_entry(&p_old), "lm_256_bf16");
}

#[test]
fn listed_share_parity() {
    let Some(settings) = metal() else { return };
    let mut draws = Noise(409);
    let p_bf = Pins::default().kept(BF16_FORM);
    let p_f16 = Pins::default().kept(F16_FORM);
    let mut p_act = p_bf.clone();
    p_act.activations = BF16_FORM;

    for (heads, kv_heads, act, pins, share, want) in [
        (16, 2, false, p_bf.clone(), 0, "lm_tx8_256_bf16"),
        (16, 2, false, p_bf.clone(), 1, "lm_s2_256_bf16"),
        (16, 2, false, p_f16, 1, "lm_s2_256_f16"),
        (16, 2, true, p_act, 1, "lm_s2_256_bf16"),
        (24, 4, false, p_bf, 1, "lm_s2_256_bf16"),
    ] {
        let g = qsa_graph(heads, kv_heads, 256, 96, act);
        let weight = fill(vec![32], &mut draws, None);
        let d0 = Device::guess(&settings).pinned(pins);
        for (layout, splits) in [(&kept::Dense as &dyn Layout, 1u64), (&kept::PAGED16, 3)] {
            let dev = cfg_dev(d0.clone(), layout, Some(share), splits);
            let base_dev = dev.clone().without("listed_metal");
            let mut runners: [Option<Box<dyn Run>>; 2] = [None, None];
            for segs in [
                &[(0u32, 0u32, 105u32), (1, 0, 31)][..],
                &[(0, 105, 1), (1, 31, 1)][..],
                &[(0, 106, 53), (2, 0, 36)][..],
            ] {
                let (n, ctx, ins) = qsa_step(segs, heads as usize, kv_heads as usize, &mut draws);
                let s = sz(3, n as u64, u64::from(ctx));
                let plan = lower(&g, 0, &s, &dev).unwrap();
                let base_plan = lower(&g, 0, &s, &base_dev).unwrap();
                if dev.platform.limits.tensor_ops {
                    let tx = want.replace("s2", "tx8");
                    let exp = if share > 0 && n >= 16 { want } else { &tx };
                    assert_eq!(listed_entry(&plan), exp);
                }
                let got = advance(&mut runners[0], plan, &settings, Some(&weight), &ins).remove(0);
                let ref_out =
                    advance(&mut runners[1], base_plan, &settings, Some(&weight), &ins).remove(0);
                check_out(got.floats().unwrap(), ref_out.floats().unwrap(), 1.0, 3e-2);
            }
        }
    }
}

/// Masked non-finite V never leaks. Constant V comes back.
#[test]
fn listed_share_nan_isolation() {
    let Some(settings) = metal() else { return };
    let mut draws = Noise(5);
    let g = qsa_graph(16, 2, 256, 96, false);
    let weight = fill(vec![32], &mut draws, None);
    let (n, ctx, mut ins) = qsa_step(&[(0, 0, 401), (1, 0, 300)], 16, 2, &mut draws);
    let mut v = vec![0.5f32; n * 2 * 256];
    let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    for kh in 0..2 {
        v[(401 * 2 + kh) * 256..][..3].copy_from_slice(&odd);
    }
    ins[4] = Tensor::f32(vec![n, 2, 256], v);
    let s = sz(3, n as u64, u64::from(ctx));
    let pins = Pins::default().kept(BF16_FORM);
    let base = Device::guess(&settings)
        .pinned(pins)
        .favoring("listed_metal");
    for (layout, splits) in [(&kept::Dense as &dyn Layout, 1u64), (&kept::PAGED16, 3)] {
        let outs = [0u64, 1].map(|sh| {
            let dev = cfg_dev(base.clone(), layout, Some(sh), splits);
            let plan = lower(&g, 0, &s, &dev).unwrap();
            let want = if sh == 0 {
                "lm_tx8_256_bf16"
            } else {
                "lm_s2_256_bf16"
            };
            if dev.platform.limits.tensor_ops {
                assert_eq!(listed_entry(&plan), want);
            }
            advance(&mut None, plan, &settings, Some(&weight), &ins).remove(0)
        });
        let (s0, s2) = (outs[0].floats().unwrap(), outs[1].floats().unwrap());
        let mut bad_s1 = 0usize;
        for (r, (r0, r2)) in s0.chunks(4096).zip(s2.chunks(4096)).enumerate() {
            let bad = r0.iter().any(|x| !x.is_finite());
            assert!(r >= 401 || (!bad && r2.iter().all(|x| (x - 0.5).abs() < 2e-5)));
            bad_s1 += usize::from(r >= 401 && bad);
            for (&a, &b) in r0.iter().zip(r2) {
                assert!(a.is_finite() == b.is_finite() && (!a.is_finite() || (a - b).abs() < 3e-2));
            }
        }
        assert!(bad_s1 > 0 && bad_s1 < 300);
    }
}
