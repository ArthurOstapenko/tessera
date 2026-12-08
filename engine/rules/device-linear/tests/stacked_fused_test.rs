//! Lowering and launch-arg tests for CUDA stacked_fused BF16 matmul.

mod common;

use common::{cuda_platform, packed_weight, parity, same, tuned};
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_graph::DimName::{Context, Rows};
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Placement, Port, Role,
    Shape, TensorType, View, Weight,
};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{
    Backend, Compute, Device, Limits, Pins, Plan, Platform, Shape as GridShape, Site, Source, kept,
    lower,
};
use tessera_testkit::Noise;

type Spec = (u64, u64, u64, u64, u64, bool, bool, bool, DType);
const F32: DType = DType::F32;

fn ty(dtype: DType, dims: Vec<DimExpr>) -> TensorType {
    TensorType {
        dtype,
        shape: Shape(dims),
        placement: Placement::Replicated,
    }
}

fn d3(a: impl Into<DimExpr>, b: impl Into<DimExpr>, c: impl Into<DimExpr>) -> Vec<DimExpr> {
    vec![a.into(), b.into(), c.into()]
}

fn push(g: &mut Graph, op: Op, args: Vec<NodeId>, t: TensorType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty: t,
        numerics: None,
    });
    id
}

fn perm(g: &mut Graph, x: NodeId, order: Vec<u32>, dt: DType, dims: Vec<DimExpr>) -> NodeId {
    push(g, Op::View(View::Permute(order)), vec![x], ty(dt, dims))
}

fn rsh(g: &mut Graph, x: NodeId, t: TensorType) -> NodeId {
    push(g, Op::View(View::Reshape(t.shape.clone())), vec![x], t)
}

fn add_w(g: &mut Graph, t: TensorType) -> NodeId {
    g.weights.push(Weight {
        path: vec![],
        ty: t.clone(),
    });
    push(g, Op::Weight(0), vec![], t)
}

fn finish(g: &mut Graph, ins: Vec<TensorType>, node: NodeId) {
    let inputs = ins
        .into_iter()
        .map(|t| Port {
            role: Role::Tokens,
            ty: t,
        })
        .collect();
    let outputs = vec![Output {
        role: Role::Tokens,
        node,
    }];
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs,
        outputs,
    });
}

fn stacked_graph(s: Spec) -> Graph {
    let (b, n, k, xw, xo, sw, pin, pout, dt) = s;
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096)]);
    let (wr, wc) = if sw { (k, n) } else { (n, k) };
    let wl = add_w(&mut g, ty(F32, vec![(b * wr).into(), wc.into()]));
    let xd = |w: u64| if pin { d3(Rows, b, w) } else { d3(b, Rows, w) };
    let in_ty = ty(dt, xd(xw));
    let mut x = push(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        in_ty.clone(),
    );
    if xw != k || xo != 0 {
        let sl = Op::View(View::Slice {
            axis: 2,
            start: xo.into(),
            len: k.into(),
        });
        x = push(&mut g, sl, vec![x], ty(dt, xd(k)));
    }
    if pin {
        x = perm(&mut g, x, vec![1, 0, 2], dt, d3(b, Rows, k));
    }
    let mut w = rsh(&mut g, wl, ty(F32, d3(b, wr, wc)));
    if sw {
        w = perm(&mut g, w, vec![0, 2, 1], F32, d3(b, n, k));
    }
    let mut out = push(&mut g, Op::Matmul, vec![x, w], ty(F32, d3(b, Rows, n)));
    if pout {
        out = perm(&mut g, out, vec![1, 0, 2], F32, d3(Rows, b, n));
    }
    finish(&mut g, vec![in_ty], out);
    g
}

fn sf(s: &str) -> String {
    format!("stacked_fused_{s}")
}

/// `dev` with each `stacked_fused_` knob of `sp`.
fn tuned_sf(dev: &Device, sp: &[&str]) -> Device {
    let full: Vec<String> = sp.iter().map(|s| sf(s)).collect();
    tuned(dev.clone(), &full)
}

fn cuda_plat(arch: &str) -> Platform {
    Platform {
        backend: "cuda".into(),
        arch: arch.into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::host(Limits::assumed())
    }
}

fn dev_on(plat: Platform, bf16: bool) -> Device {
    let d = Device::default().on(plat).pinned(Pins::all(BF16_FORM));
    let d = d.favoring("stacked_fused");
    if bf16 {
        d.with_compute(Compute::Bf16)
    } else {
        d
    }
}

fn plan_at(g: &Graph, rows: u64, dev: &Device) -> Plan {
    lower(g, 0, &[(Rows, rows)], dev).unwrap()
}

fn has_fused(p: &Plan) -> bool {
    p.steps
        .iter()
        .any(|s| s.kernel.name().starts_with("stacked_fused"))
}

fn cuda_src(p: &Plan) -> (&'static str, &'static str) {
    let Source::Fixed { entry, text, .. } = p.steps[0].kernel.source() else {
        panic!("fixed")
    };
    (entry, text[Backend::Cuda])
}
#[test]
fn stacked_fused_variants() {
    let dev = dev_on(cuda_plat("sm_121"), true);
    for (sw, rows, sfx, thr, args) in [
        (false, 64u64, "mma", 256, 16),
        (true, 64, "mma_t", 256, 16),
        (false, 8, "mma16", 128, 16),
        (true, 8, "mma16_t", 128, 16),
        (false, 1, "lanes", 256, 17),
        (true, 1, "wide", 256, 16),
    ] {
        let g = stacked_graph((16, 128, 512, 576, 64, sw, !sw, sw, F32));
        let p = plan_at(&g, rows, &dev);
        let st = &p.steps[0];
        assert_eq!((p.steps.len(), st.kernel.name()), (1, sf(sfx).as_str()));
        assert_eq!(cuda_src(&p).0, format!("tessera_sf_{sfx}"));
        let ls = st.kernel.launches(st);
        let GridShape::Grid { threads, .. } = ls[0].shape else {
            panic!("grid")
        };
        assert_eq!((ls.len(), threads, ls[0].args.len()), (1, thr, args));
    }
}
#[test]
fn stacked_fused_guards() {
    let g_p = stacked_graph((16, 128, 512, 512, 0, false, true, false, F32));
    // Non-bf16-tile CUDA, Metal, and ROCm reject stacked_fused.
    let mut plat = Platform::assumed(Limits::assumed());
    for (b, rows) in [
        ("cuda", 1u64),
        ("cuda", 8),
        ("cuda", 64),
        ("metal", 64),
        ("rocm", 64),
    ] {
        plat.backend = b.into();
        assert!(!has_fused(&plan_at(
            &g_p,
            rows,
            &dev_on(plat.clone(), false)
        )));
    }
    // Plain stacked matmul and unaligned slice stay off stacked_fused.
    let dev = dev_on(cuda_plat("sm_121"), false);
    for s in [
        (16, 128, 512, 512, 0, false, false, false, F32),
        (16, 128, 512, 520, 2, false, true, false, F32),
    ] {
        assert!(!has_fused(&plan_at(&stacked_graph(s), 64, &dev)));
    }
}
#[test]
fn stacked_fused_precision() {
    let base = dev_on(cuda_plat("sm_121"), false);
    for (sw, rows, dt, want) in [
        (false, 8u64, F32, "lanes"),
        (false, 64, F32, "lanes"),
        (true, 8, F32, "wide"),
        (true, 64, F32, "wide"),
        (false, 8, DType::Bf16, "mma16"),
        (false, 64, DType::Bf16, "mma"),
    ] {
        let g = stacked_graph((2, 128, 64, 64, 0, sw, !sw, sw, dt));
        let p = plan_at(&g, rows, &base);
        assert_eq!(
            (p.steps.len(), p.steps[0].kernel.name()),
            (1, sf(want).as_str())
        );
    }
    // Peeling preserves BF16 activation and matmul rounding.
    let d_act = base
        .clone()
        .pinned(Pins::all(BF16_FORM).activations(BF16_FORM));
    let pins = Pins::all(BF16_FORM).site(Site::Matmul, BF16_FORM);
    let d_mat = base.pinned(pins).without("fast_stacked_lanes");
    for (xw, pin, pout, dev) in [
        (64u64, true, false, &d_act),
        (128, false, false, &d_act),
        (64, false, true, &d_mat),
    ] {
        let p = plan_at(
            &stacked_graph((2, 128, 64, xw, 0, false, pin, pout, F32)),
            1,
            dev,
        );
        assert!(!has_fused(&p) && p.steps.iter().any(|s| s.write.form.name() == "bf16"));
    }
}

#[test]
fn stacked_fused_kept_reject() {
    for alias in [false, true] {
        let mut g = Graph::new(vec![Dim::bounded(Rows, 16), Dim::bounded(Context, 32)]);
        let ids = ty(DType::U32, vec![Rows.into()]);
        let ins = vec![ty(F32, vec![Rows.into(), 64u64.into()]), ids.clone(), ids];
        for (i, t) in ins.iter().enumerate() {
            push(
                &mut g,
                Op::Input {
                    entry: 0,
                    port: i as u32,
                },
                vec![],
                t.clone(),
            );
        }
        let xt = ty(F32, d3(2u64, Context, 64u64));
        g.kept.push(xt.clone());
        let mut x = push(
            &mut g,
            Op::Append(0),
            vec![NodeId(0), NodeId(1), NodeId(2)],
            xt.clone(),
        );
        if alias {
            x = rsh(&mut g, x, xt);
        }
        let wl = add_w(&mut g, ty(F32, vec![32u64.into(), 64u64.into()]));
        let w = rsh(&mut g, wl, ty(F32, d3(2u64, 16u64, 64u64)));
        let m = push(
            &mut g,
            Op::Matmul,
            vec![x, w],
            ty(F32, d3(2u64, Context, 16u64)),
        );
        let o = perm(&mut g, m, vec![1, 0, 2], F32, d3(Context, 2u64, 16u64));
        finish(&mut g, ins, o);
        let mut dev = dev_on(cuda_plat("sm_121"), true);
        dev.kept = kept::INTERLEAVED;
        assert!(!has_fused(
            &lower(&g, 0, &[(Rows, 1), (Context, 8)], &dev).unwrap()
        ));
    }
}

#[test]
fn stacked_fused_overflow() {
    let dev = dev_on(cuda_plat("sm_121"), true);
    let (m7, m3) = (u64::from(u32::MAX - 7), u64::from(u32::MAX - 3));
    // Stride, block, bn, and k+256 u32 overflow guards.
    for (rows, s) in [
        (65_536u64, (2, 8, 8, 65_536, 4, false, false, false, F32)),
        (1, (2, 65_536, 65_536, 65_536, 0, false, true, false, F32)),
        (1, (65_536, 65_536, 8, 8, 0, false, true, false, F32)),
        (1, (1, 1, m7, m3, 4, false, false, false, F32)),
    ] {
        let mut g = stacked_graph(s);
        g.dims[0] = Dim::bounded(Rows, rows.max(4096));
        assert!(!has_fused(&plan_at(&g, rows, &dev)));
    }
}
#[test]
fn stacked_fused_knobs() {
    for (sfx, name, lo, hi, def) in [
        ("lanes", "min_blocks", 1u64, 5u64, None),
        ("wide", "min_blocks", 1, 6, None),
        ("wide", "max_k", 64, 4096, Some(512)),
        ("mma", "min_blocks", 1, 4, None),
        ("mma", "min_rows", 1, 4096, Some(32)),
        ("mma_t", "min_blocks", 1, 4, None),
        ("mma_t", "min_rows", 1, 4096, Some(32)),
        ("mma16", "min_blocks", 1, 12, None),
        ("mma16", "min_rows", 1, 4096, Some(2)),
        ("mma16", "max_rows", 1, 4096, Some(31)),
        ("mma16_t", "min_blocks", 1, 8, None),
        ("mma16_t", "min_rows", 1, 4096, Some(2)),
        ("mma16_t", "max_rows", 1, 4096, Some(31)),
    ] {
        let kn = format!("stacked_fused_{sfx}");
        let k = tessera_lower::find_knob(&kn, name).expect("knob");
        assert_eq!((k.least, k.most, k.default), (lo, hi, def));
        let bad = format!("{kn}:{name}={}", hi + 1);
        assert!(Device::default().knobs.parse(&bad).is_err());
    }
    let base = dev_on(cuda_plat("sm_121"), true);
    let tuned = |sp: &[&str]| tuned_sf(&base, sp);
    let mk = |sw: bool, k: u64| stacked_graph((16, 128, k, k + 64, 64, sw, !sw, sw, F32));
    let (gl, gw, gw1k) = (mk(false, 512), mk(true, 512), mk(true, 1024));
    let s0 = ["mma:min_rows=128", "mma16:max_rows=16"];
    let s1 = ["mma_t:min_rows=128", "mma16_t:max_rows=16"];
    let s2 = ["mma16:min_rows=16"];
    let s3 = ["wide:max_k=1024"];
    for (g, rows, sp, want) in [
        (&gl, 64u64, &s0[..], "lanes"),
        (&gw, 64, &s1[..], "wide"),
        (&gl, 8, &s2[..], "lanes"),
        (&gw1k, 1, &s3[..], "wide"),
    ] {
        let p = plan_at(g, rows, &tuned(sp));
        assert_eq!(p.steps[0].kernel.name(), sf(want));
    }
    assert!(!has_fused(&plan_at(&gw, 1, &tuned(&["wide:max_k=256"]))));
    for (g, rows, sfx, mac, val) in [
        (&gl, 64u64, "mma", "SF_MMA_BLK", 3usize),
        (&gw, 64, "mma_t", "SF_MMA_T_BLK", 3),
        (&gl, 8, "mma16", "SF_MMA16_BLK", 6),
        (&gw, 8, "mma16_t", "SF_MMA16_T_BLK", 6),
        (&gl, 1, "lanes", "SF_LANES_BLK", 4),
        (&gw, 1, "wide", "SF_WIDE_BLK", 4),
    ] {
        let bp = plan_at(g, rows, &base);
        let tp = plan_at(g, rows, &tuned(&[&format!("{sfx}:min_blocks={val}")]));
        assert_eq!(tp.steps[0].kernel.name(), sf(sfx));
        assert_ne!(bp.steps[0].kernel.load_key(), tp.steps[0].kernel.load_key());
        assert!(cuda_src(&tp).1.contains(&format!("#define {mac} {val}")));
    }
    // Qualified rows= and chip= entries resolve via knob_table! at().
    let qd = tuned(&[
        "mma:min_blocks=3,rows=64..127",
        "mma:min_blocks=4,rows=128..255,chip=sm_121",
    ]);
    let has = |r, d: &Device, s| cuda_src(&plan_at(&gl, r, d)).1.contains(s);
    assert!(has(64, &qd, "#define SF_MMA_BLK 3") && has(128, &qd, "#define SF_MMA_BLK 4"));
    assert!(!has(256, &qd, "#define SF_MMA_BLK 3") && !has(256, &qd, "#define SF_MMA_BLK 4"));
    let sm90 = qd.on(cuda_plat("sm_90"));
    assert!(!has(128, &sm90, "#define SF_MMA_BLK 4"));
}

#[test]
fn stacked_fused_parity() {
    let Some((set, plat)) = cuda_platform().filter(|(_, p)| p.fp16_tile().is_some()) else {
        return;
    };
    let base = dev_on(plat, true);
    let mut rng = Noise(0x57AC_F05E);
    let check = |s: Spec, rows: u64, sp: &[&str], bar: &[&str], want: &str, r: &mut Noise| {
        let g = stacked_graph(s);
        let mut dev = tuned_sf(&base, sp);
        for b in bar {
            dev = dev.without(sf(b));
        }
        let p = plan_at(&g, rows, &dev);
        assert_eq!(
            (p.steps.len(), p.steps[0].kernel.name()),
            (1, sf(want).as_str())
        );
        let (b, n, k, xw, _, sw, pin, _, _) = s;
        let (wr, wc) = if sw { (k, n) } else { (n, k) };
        let w = packed_weight(BF16_FORM, vec![(b * wr) as usize, wc as usize], r);
        let xs = if pin { [rows, b, xw] } else { [b, rows, xw] }
            .map(|v| v as usize)
            .to_vec();
        let x = same(xs, 0.5, r);
        let (cos, _) = parity(&set, p, &g, &[w], &[x], false);
        assert!(cos > 0.9999, "{want} rows={rows} {sp:?}: cos={cos}");
    };
    let mk = |sw: bool, k: u64| (4, 128, k, k + 64, 64, sw, !sw, sw, F32);
    for (sw, rows, sfx, mb) in [
        (false, 1u64, "lanes", 5u32),
        (true, 1, "wide", 6),
        (false, 8, "mma16", 12),
        (true, 8, "mma16_t", 8),
        (false, 64, "mma", 4),
        (true, 64, "mma_t", 4),
    ] {
        let f = format!("{sfx}:min_blocks={mb}");
        check(mk(sw, 256), rows, &[], &[], sfx, &mut rng);
        check(mk(sw, 256), rows, &[&f], &[], sfx, &mut rng);
    }
    let w1 = ["wide:max_k=1024"];
    let w3 = [w1[0], "mma16_t:min_rows=16", "mma_t:min_rows=64"];
    check(mk(true, 1024), 1, &w1, &[], "wide", &mut rng);
    check(mk(true, 1024), 3, &w3, &[], "wide", &mut rng);
    for (sw, bar, m, m6) in [
        (false, "lanes", "mma", "mma16"),
        (true, "wide", "mma_t", "mma16_t"),
    ] {
        let (mlo, mhi) = (format!("{m}:min_rows=1"), format!("{m}:min_rows=64"));
        let (s1, s2) = (format!("{m6}:min_rows=1"), format!("{m6}:min_rows=64"));
        let s3 = format!("{m6}:max_rows=64");
        for rows in [1u64, 17] {
            check(mk(sw, 256), rows, &[&mlo, &s2], &[bar], m, &mut rng);
        }
        check(mk(sw, 256), 1, &[&s1], &[bar], m6, &mut rng);
        check(mk(sw, 256), 33, &[&mhi, &s3], &[bar], m6, &mut rng);
    }
}

#[test]
fn fast_stacked_int8_parity() {
    let Some((set, _)) = cuda_platform() else {
        return;
    };
    let mut rng = Noise(0x1864_57AC);
    for fname in ["int8_g16", "q8_0", "int8_g64", "int8_g128"] {
        let form = tessera_lower::form::named(fname).unwrap();
        for (sw, rows, bf16) in [
            (true, 1u64, true),
            (true, 64, false),
            (false, 1, false),
            (false, 8, true),
            (false, 64, true),
        ] {
            let (b, n, k) = if sw { (4, 512, 192) } else { (4, 256, 512) };
            let g = stacked_graph((b, n, k, k, 0, sw, false, !sw, F32));
            let io = if bf16 {
                BF16_FORM
            } else {
                tessera_lower::form::F32_FORM
            };
            let dev = Device::guess(&set).pinned(Pins::all(form).activations(io));
            let p = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            let rules: Vec<&str> = p.steps.iter().map(|s| s.rule).collect();
            assert!(
                rules.contains(&"fast_stacked"),
                "{fname} sw={sw} r={rows} rules={rules:?}"
            );
            let (wr, wc) = if sw { (k, n) } else { (n, k) };
            let w = packed_weight(form, vec![(b * wr) as usize, wc as usize], &mut rng);
            let x = same(vec![b as usize, rows as usize, k as usize], 0.5, &mut rng);
            let (cos, _) = parity(&set, p, &g, &[w], &[x], bf16);
            assert!(
                cos > 0.9999,
                "{fname} sw={sw} r={rows} bf16={bf16}: cos={cos}"
            );
        }
    }
}
