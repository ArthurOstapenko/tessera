use crate::mm::{
    bf16_source, hip_source, int4_source, linear_source, mx8_source, propose_mm,
    propose_mm_multi_mx8, propose_mm_mx8, propose_r64_mx8,
};
use tessera_cuda_rocm_trellis as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, F16, Graph, Op, PathSeg, Port, Role, Row, Stage, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::module::bare_bounds;
use tessera_lower::{
    Compute, Device, Knobs, Limits, Pins, Plan, Platform, Site, Source, Tree, Wants, Weight,
    explain, knob_faults, lower,
};
use tessera_mem::trellis;
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, push_node, turned, with_bf16_x, with_stage};
use tessera_testkit::{Noise, cosine_f32, x_pair};

fn with_knobs(specs: &[&str]) -> Knobs {
    specs.iter().fold(Knobs::default(), |mut k, s| {
        k.parse(s).unwrap();
        k
    })
}

fn step_names(g: &Graph, m: u64, d: &Device) -> Vec<&'static str> {
    lower(g, 0, &[(Rows, m)], d)
        .unwrap()
        .steps
        .into_iter()
        .map(|s| s.kernel.name())
        .collect()
}

fn mm_entry(g: &Graph, rows: u64, form: &str) -> Option<(&'static str, &'static str, usize)> {
    mm_shaped(g, rows, form, Knobs::default())
}

fn mm_pins<'a>(g: &'a Graph, rows: u64, pins: Pins, knobs: Knobs) -> Tree<'a> {
    let dev = Device::default().pinned(pins);
    let parts = dev.division();
    let mut tree = Tree::upto(
        g,
        0,
        Wants::ALL,
        &[(Rows, rows)],
        &[],
        &dev.pins,
        dev.kept,
        &parts,
        0,
    )
    .expect("tree builds");
    tree.knobs = knobs;
    tree
}

fn mm_tree<'a>(g: &'a Graph, rows: u64, form: &str, knobs: Knobs) -> Tree<'a> {
    mm_pins(g, rows, Pins::all(named(form).expect("known form")), knobs)
}

fn mm_draft(
    g: &Graph,
    rows: u64,
    form: &str,
    knobs: Knobs,
    mx8: bool,
) -> Option<(&'static str, &'static str, usize, tessera_lower::Load)> {
    let tree = mm_tree(g, rows, form, knobs);
    let root = tree.outputs[0].0;
    let drafts = if mx8 {
        propose_mm_mx8(&tree, root)?
    } else {
        propose_mm(&tree, root)?
    };
    let d = &drafts[usize::from(mx8)];
    let Source::Fixed { entry, .. } = d.kernel.source() else {
        panic!("fast_mm uses fixed source");
    };
    Some((d.kernel.name(), entry, d.reads.len(), d.kernel.load(0)?))
}

fn mm_shaped(
    g: &Graph,
    rows: u64,
    form: &str,
    knobs: Knobs,
) -> Option<(&'static str, &'static str, usize)> {
    let (name, entry, reads, _) = mm_draft(g, rows, form, knobs, false)?;
    Some((name, entry, reads))
}

fn pair_graph(rows: &[Dim], k: u64, n: u64) -> Graph {
    let mut g = linear(rows, k, n);
    let y1 = g.entries[0].outputs[0].node;
    let x = g.nodes[y1.0 as usize].args[0];
    let mut w2 = g.weights[0].clone();
    w2.path.push(PathSeg::Field("b".into()));
    let wid = g.weights.len() as u32;
    let w2n = push_node(&mut g, Op::Weight(wid), Vec::new(), w2.ty.clone());
    g.weights.push(w2);
    let ty = g.nodes[y1.0 as usize].ty.clone();
    let y2 = push_node(&mut g, Op::Matmul, vec![x, w2n], ty);
    let mut out2 = g.entries[0].outputs[0].clone();
    out2.node = y2;
    g.entries[0].outputs.push(out2);
    g
}

fn with_bias_weight(mut g: Graph, bias_ty: TensorType) -> Graph {
    let mat = g.entries[0].outputs[0].node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let idx = g.weights.len() as u32;
    g.weights.push(tessera_graph::Weight {
        path: vec![PathSeg::Field("bias".into())],
        ty: bias_ty.clone(),
    });
    let bias = push_node(&mut g, Op::Weight(idx), Vec::new(), bias_ty);
    let out = push_node(&mut g, Op::Row(Row(vec![Stage::Add])), vec![mat, bias], ty);
    g.entries[0].outputs[0].node = out;
    g
}

fn with_mode(base: Graph, mode: u8) -> Graph {
    let out_ty = base.nodes[base.entries[0].outputs[0].node.0 as usize]
        .ty
        .clone();
    let bias_ty = TensorType::new(vec![out_ty.shape.0[1].clone()], DType::F32);
    let add_bias = |g: Graph| {
        if (mode & 16) != 0 {
            with_bias_weight(g, bias_ty.clone())
        } else {
            with_stage(g, Stage::Add, Some(bias_ty.clone()))
        }
    };
    match mode & 15 {
        1 => with_stage(base, Stage::Add, Some(out_ty)),
        2 => add_bias(base),
        3 => with_stage(
            with_stage(base, Stage::Act(Act::Silu), None),
            Stage::Mul,
            Some(out_ty),
        ),
        6 => with_stage(add_bias(base), Stage::Act(Act::GeluTanh), None),
        7 => with_stage(add_bias(base), Stage::Act(Act::Gelu), None),
        8 => with_stage(add_bias(base), Stage::Add, Some(out_ty)),
        _ => base,
    }
}

fn extra_inputs(mode: u8, m: usize, n: usize, rng: &mut Noise) -> (Vec<Tensor>, Option<Vec<f32>>) {
    let mut bias_w = None;
    let mut ins = Vec::new();
    if matches!(mode & 15, 2 | 6 | 7 | 8) {
        let vals: Vec<f32> = (0..n).map(|_| rng.draw() * 0.25).collect();
        if (mode & 16) != 0 {
            bias_w = Some(BF16_FORM.roundtrip(&vals));
        } else {
            ins.push(Tensor::f32(vec![n], vals));
        }
    }
    if matches!(mode & 15, 1 | 3 | 8) {
        ins.push(Tensor::f32(
            vec![m, n],
            (0..m * n).map(|_| rng.draw() * 0.5).collect(),
        ));
    }
    (ins, bias_w)
}

macro_rules! cuda_setup {
    () => {{
        if picked() != Some(Backend::Cuda) {
            return;
        }
        let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
            return;
        };
        let probe = lower(
            &linear(&[Dim::bounded(Rows, 64)], 64, 64),
            0,
            &[(Rows, 1)],
            &Device::guess(&settings),
        )
        .unwrap();
        let platform = open(probe, &settings).unwrap().platform();
        (settings, platform)
    }};
}

#[test]
fn linear_mm_entries() {
    assert!(!hip_source().is_empty());
    let has = |src: &str, xs: &str| {
        for e in xs.split_whitespace() {
            assert!(src.contains(e), "missing {e}");
        }
    };
    has(
        linear_source(),
        "tessera_mm_bf16( tessera_mm_bf16_ks2( tessera_mm_bf16_sk( \
         FG_MX_R_DEF(tessera_mm_mxfp8_r8, FG_MX_FSK_DEF(tessera_mm_mxfp8_r8_sk, \
         FG_MX_FSK_DEF(tessera_mm_mxfp8_r16_sk, tessera_mm_reduce( \
         FG_MX_R_DEF(tessera_mm_mxfp8_r16, FG_MX_DEF(tessera_mm_mxfp8_r64, \
         FG_MX_SK_DEF(tessera_mm_mxfp8_r64_sk, FG_MX_DBUF_DEF(tessera_mm_mxfp8_r64_dbuf, \
         FG_MX_DBUF_SK_DEF(tessera_mm_mxfp8_r64_dbuf_sk,",
    );
    has(
        bf16_source(),
        "tessera_mm_bf64( tessera_mm_bf64_sk( tessera_mm_bf128( tessera_mm_bf128x128(",
    );
    has(
        mx8_source(),
        "tessera_mm_mxfp8_prep( tessera_mm_mxfp8_mx8( tessera_mm_mxfp8_mx8_sk(",
    );
    has(int4_source(), "I4_PAIR(r16, I4_PAIR(r64,");
}

#[test]
fn fast_mm_selection() {
    let rows = [Dim::bounded(Rows, 1024)];
    let (bf, bs) = ("fast_mm_bf16", "fast_mm_bf16_sk");
    let (mx, ms) = ("fast_mm_mxfp8", "fast_mm_mxfp8_sk");
    for (k, n, m, form, wk, we) in [
        (4096, 12288, 16, "bf16", bf, "tessera_mm_bf16"),
        (12288, 4096, 16, "bf16", bf, "tessera_mm_bf16_ks2"),
        (36864, 1536, 8, "bf16", bs, "tessera_mm_bf16_sk"),
        (2304, 24, 8, "bf16", bs, "tessera_mm_bf16_sk"),
        (256, 24, 8, "bf16", bf, "tessera_mm_bf16_ks2"),
        (4304, 1152, 16, "bf16", bs, "tessera_mm_bf64_sk"),
        (4096, 12288, 64, "bf16", bf, "tessera_mm_bf64"),
        (6144, 576, 8, "mxfp8", ms, "tessera_mm_mxfp8_r8_sk"),
        (6144, 4096, 8, "mxfp8", mx, "tessera_mm_mxfp8_r8"),
        (12288, 6144, 16, "mxfp8", mx, "tessera_mm_mxfp8_r16"),
        (12288, 6144, 24, "mxfp8", mx, "tessera_mm_mxfp8_r32"),
        (12288, 6144, 40, "mxfp8", ms, "tessera_mm_mxfp8_r64_dbuf_sk"),
        (6144, 576, 72, "mxfp8", ms, "tessera_mm_mxfp8_r64_dbuf_sk"),
        (2048, 4096, 256, "mxfp8", mx, "tessera_mm_mxfp8_r64_dbuf"),
        (256, 64, 8, "mxfp8", mx, "tessera_mm_mxfp8_r8"),
        (2304, 512, 8, "mxfp8", ms, "tessera_mm_mxfp8_r8_sk"),
        (2304, 3072, 256, "mxfp8", mx, "tessera_mm_mxfp8_r64_dbuf"),
    ] {
        assert_eq!(mm_entry(&linear(&rows, k, n), m, form), Some((wk, we, 2)));
    }
    assert_eq!(
        mm_shaped(
            &linear(&rows, 36864, 1536),
            8,
            "bf16",
            with_knobs(&["fast_mm_bf16_sk:splits=1"]),
        ),
        Some(("fast_mm_bf16", "tessera_mm_bf16_ks2", 2))
    );
    for (splits, rows_n, kind, entry) in [
        (2, 256, "fast_mm_mxfp8_sk", "tessera_mm_mxfp8_r64_dbuf_sk"),
        (1, 40, "fast_mm_mxfp8", "tessera_mm_mxfp8_r64_dbuf"),
    ] {
        let s = format!("fast_mm_mxfp8_sk:splits={splits}");
        assert_eq!(
            mm_shaped(
                &linear(&rows, 12288, 6144),
                rows_n,
                "mxfp8",
                with_knobs(&[&s])
            ),
            Some((kind, entry, 2))
        );
    }
    assert_eq!(mm_entry(&linear(&rows, 6144, 576), 1, "mxfp8"), None);
    assert!(mm_entry(&linear(&rows, 6144, 576), 4096, "mxfp8").is_some());
    assert_eq!(mm_entry(&linear(&rows, 128, 64), 8, "mxfp8"), None);
    // Fused epilogues: residual, bias, SwiGLU, mul, silu, GELU, bias+residual.
    let base = linear(&rows, 4096, 12288);
    let out_ty = base.nodes[base.entries[0].outputs[0].node.0 as usize]
        .ty
        .clone();
    let bias_ty = TensorType::new(vec![out_ty.shape.0[1].clone()], DType::F32);
    let silu = with_stage(base.clone(), Stage::Act(Act::Silu), None);
    for (g, reads) in [
        (
            with_stage(base.clone(), Stage::Add, Some(out_ty.clone())),
            3,
        ),
        (with_stage(base.clone(), Stage::Add, Some(bias_ty)), 3),
        (
            with_stage(silu.clone(), Stage::Mul, Some(out_ty.clone())),
            3,
        ),
        (with_stage(base.clone(), Stage::Mul, Some(out_ty)), 3),
        (silu, 2),
    ] {
        assert_eq!(
            mm_entry(&g, 16, "bf16"),
            Some(("fast_mm_bf16", "tessera_mm_bf16", reads))
        );
        assert_eq!(
            mm_entry(&g, 8, "mxfp8"),
            Some(("fast_mm_mxfp8", "tessera_mm_mxfp8_r8", reads))
        );
    }
    for mode in [6u8, 7] {
        assert_eq!(
            mm_entry(&with_mode(base.clone(), mode), 16, "bf16"),
            Some(("fast_mm_bf16", "tessera_mm_bf16", 3))
        );
    }
    assert_eq!(
        mm_entry(&with_mode(base, 8), 16, "bf16"),
        Some(("fast_mm_bf16", "tessera_mm_bf64", 4))
    );
}

/// Fast-path diagnostics report rule and hardware rejections accurately.
#[test]
fn lowering_report_diagnostics() {
    let rows = [Dim::bounded(Rows, 1 << 24)];
    let plat = |b: &str, p| Platform {
        backend: b.into(),
        ..p
    };
    let cuda = plat("cuda", Platform::host(Limits::assumed()));
    let cuda_no_bf16 = plat("cuda", Platform::assumed(Limits::assumed()));
    let metal = plat("metal", Platform::assumed(Limits::assumed()));
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let exp = |g, m, d| explain(g, 0, &[(Rows, m)], d).unwrap();

    let g_ok = linear(&rows, 512, 256);
    let dev = Device::default()
        .on(cuda.clone())
        .pinned(Pins::all(BF16_FORM));
    let r = exp(&g_ok, 1, &dev);
    assert!(!r.has_fallbacks(), "{}", r.format(10));
    assert!(r.warning("--explain-lowering").is_none());

    let g_unaligned = linear(&rows, 640, 256);
    let dev_mxfp8 = Device::default().on(cuda.clone()).pinned(Pins::all(mxfp8));
    let r = exp(&g_unaligned, 1, &dev_mxfp8);
    assert!(r.has_fallbacks());
    let msg = r.format(10);
    assert!(msg.contains("fast_gemv"), "{msg}");
    assert!(msg.contains("k=640 is not a multiple of 256"), "{msg}");
    let warn = r.warning("--explain-lowering").expect("warning");
    assert!(
        warn.contains("warning: lowering fell off fast path"),
        "{warn}"
    );
    assert!(warn.contains("--explain-lowering"), "{warn}");

    let r = exp(&g_ok, 4096, &dev);
    assert!(!r.has_fallbacks(), "{}", r.format(10));
    let msg = exp(&g_ok, 1 << 23, &dev).format(9);
    assert!(msg.contains("exceeds 65535"), "{msg}");

    let dev_no_tile = Device::default()
        .on(cuda_no_bf16)
        .pinned(Pins::all(BF16_FORM));
    let r = exp(&g_ok, 8, &dev_no_tile);
    assert!(r.has_fallbacks());
    let msg = r.format(10);
    assert!(msg.contains("fast_mm"), "{msg}");
    assert!(msg.contains("requires bf16 tensor tiles"), "{msg}");

    let dev_metal = Device::default().on(metal).pinned(Pins::all(mxfp8));
    let r = exp(&g_unaligned, 1, &dev_metal);
    assert!(!r.has_fallbacks(), "{}", r.format(10));

    let g_mx = linear(&rows, 6144, 6144);
    let sm121 = sm121_platform();
    let sm90 = Platform {
        backend: "cuda".into(),
        arch: "sm_90".into(),
        name: "NVIDIA H100".into(),
        units: 132,
        bandwidth: 3350e9,
        ..Platform::host(sm121.limits)
    };
    let d121 = Device::default().on(sm121).pinned(Pins::all(mxfp8));
    assert_eq!(
        step_names(&g_mx, 256, &d121),
        ["fast_mm_mxfp8_prep", "fast_mm_mxfp8_mx8"]
    );
    let g_kva = linear(&rows, 6144, 576);
    assert_eq!(
        step_names(&g_kva, 2048, &d121),
        ["fast_mm_mxfp8_prep", "fast_mm_mxfp8_mx8"]
    );
    let pnames = step_names(&pair_graph(&rows, 6144, 2048), 2048, &d121);
    let preps = pnames
        .iter()
        .filter(|&&n| n == "fast_mm_mxfp8_prep")
        .count();
    let mx8s = pnames.iter().filter(|&&n| n == "fast_mm_mxfp8_mx8").count();
    assert_eq!((preps, mx8s), (1, 2));
    let d90 = Device::default().on(sm90).pinned(Pins::all(mxfp8));
    assert_eq!(step_names(&g_mx, 256, &d90), ["fast_mm_mxfp8"]);
}

#[test]
fn fast_mm_loads() {
    let rows = [Dim::bounded(Rows, 512)];
    let dbuf_sk = "tessera_mm_mxfp8_r64_dbuf_sk";
    let cases = [
        (4096, 12288, 16, "bf16", "tessera_mm_bf16", false),
        (12288, 4096, 16, "bf16", "tessera_mm_bf16_ks2", false),
        (36864, 1536, 8, "bf16", "tessera_mm_bf16_sk", false),
        (6144, 4096, 8, "mxfp8", "tessera_mm_mxfp8_r8", true),
        (6144, 576, 8, "mxfp8", "tessera_mm_mxfp8_r8_sk", true),
        (12288, 6144, 16, "mxfp8", "tessera_mm_mxfp8_r16", true),
        (6144, 576, 16, "mxfp8", "tessera_mm_mxfp8_r16_sk", true),
        (12288, 6144, 24, "mxfp8", "tessera_mm_mxfp8_r32", true),
        (6144, 576, 24, "mxfp8", "tessera_mm_mxfp8_r32_sk", true),
        (2048, 4096, 256, "mxfp8", "tessera_mm_mxfp8_r64_dbuf", true),
        (12288, 6144, 40, "mxfp8", dbuf_sk, true),
        (4096, 6144, 4, "int4_g32", "tessera_mm_int4_r8", false),
        (4096, 512, 8, "int4_g32", "tessera_mm_int4_r8_sk", false),
        (4096, 6144, 12, "int4_g32", "tessera_mm_int4_r16", false),
        (4096, 512, 16, "int4_g32", "tessera_mm_int4_r16_sk", false),
        (4096, 6144, 256, "int4_g32", "tessera_mm_int4_r64", false),
        (4096, 2048, 32, "int4_g32", "tessera_mm_int4_r64_sk", false),
    ];
    for (k, n, m, form, want_entry, want_e4m3) in cases {
        let (_, entry, _, load) = mm_draft(&linear(&rows, k, n), m, form, Knobs::default(), false)
            .expect("matched fast_mm");
        assert_eq!(entry, want_entry);
        assert!(load.trip.bf16_flops > 0.0, "{entry}");
        assert!(load.trip.loads > 0.0 && load.trip.width > 0.0, "{entry}");
        assert_eq!(load.trip.e4m3 > 0.0, want_e4m3, "{entry}");
    }
    assert_eq!(
        mm_shaped(
            &linear(&rows, 12288, 4096),
            16,
            "bf16",
            with_knobs(&["fast_mm_bf16:split_groups=0"])
        ),
        Some(("fast_mm_bf16", "tessera_mm_bf16", 2))
    );
    assert_eq!(
        mm_shaped(
            &linear(&rows, 4096, 12288),
            16,
            "bf16",
            with_knobs(&["fast_mm_bf16:split_groups=2048"])
        ),
        Some(("fast_mm_bf16", "tessera_mm_bf16_ks2", 2))
    );
    let g_mx = linear(&rows, 6144, 6144);
    let mx = |r, k| mm_draft(&g_mx, r, "mxfp8", k, true).map(|(n, e, _, _)| (n, e));
    assert!(mx(32, Knobs::default()).is_none());
    assert_eq!(
        mx(32, with_knobs(&["fast_mm_mxfp8_mx8:min_rows=32"])),
        Some(("fast_mm_mxfp8_mx8", "tessera_mm_mxfp8_mx8"))
    );
    assert!(mx(128, with_knobs(&["fast_mm_mxfp8_mx8:min_rows=256"])).is_none());
    assert_eq!(
        mx(
            256,
            with_knobs(&["fast_mm_mxfp8_sk:splits=4", "fast_mm_mxfp8_mx8_sk:splits=1"])
        ),
        Some(("fast_mm_mxfp8_mx8", "tessera_mm_mxfp8_mx8"))
    );
    assert_eq!(
        mx(256, with_knobs(&["fast_mm_mxfp8_mx8_sk:splits=2"])),
        Some(("fast_mm_mxfp8_mx8_sk", "tessera_mm_mxfp8_mx8_sk"))
    );

    let k_blk = with_knobs(&["fast_mm_bf16:min_blocks=3"]);
    let g_blk = linear(&rows, 4096, 12288);
    let (_, e_base, _, _) = mm_draft(&g_blk, 16, "bf16", Knobs::default(), false).unwrap();
    let (_, e_blk, _, _) = mm_draft(&g_blk, 16, "bf16", k_blk.clone(), false).unwrap();
    assert_eq!(e_base, e_blk);
    let tree = mm_tree(&g_blk, 16, "bf16", k_blk);
    let d_blk = &propose_mm(&tree, tree.outputs[0].0).unwrap()[0];
    let Source::Fixed { text, .. } = d_blk.kernel.source() else {
        panic!("expected fixed source");
    };
    assert!(text[tessera_lower::Backend::Cuda].contains("#define MM_BF16_BLK 3"));
}

#[test]
fn mx8_evict_knob() {
    assert!(knob_faults().is_empty(), "{:?}", knob_faults());
    assert_eq!(bare_bounds(mx8_source(), tessera_lower::Backend::Cuda), 0);
    assert!(Knobs::default().parse("fast_mm_mxfp8_mx8:evict=2").is_err());
    let ev0 = with_knobs(&["fast_mm_mxfp8_mx8:evict=0"]);
    let check_pair = |base: &[tessera_lower::Draft], alt: &[tessera_lower::Draft], raw: bool| {
        assert_eq!(base.len(), alt.len());
        for (b, a) in base.iter().zip(alt.iter()) {
            let (Source::Fixed { text: tb, .. }, Source::Fixed { text: ta, .. }) =
                (b.kernel.source(), a.kernel.source())
            else {
                panic!("expected fixed source");
            };
            let (sb, sa) = (
                tb[tessera_lower::Backend::Cuda],
                ta[tessera_lower::Backend::Cuda],
            );
            if raw {
                assert_eq!(sb, mx8_source());
            } else {
                assert!(!sb.starts_with("#define MM_MX8_EVICT"));
            }
            assert!(sa.starts_with("#define MM_MX8_EVICT 0\n"));
            assert_ne!(b.kernel.load_key(), a.kernel.load_key());
        }
    };
    let rows = [Dim::bounded(Rows, 256)];
    let tree_bf16 = |g, r, k| {
        let mut t = mm_tree(g, r, "mxfp8", k);
        t.compute = Compute::Bf16;
        t
    };
    // 128x128 mx8: non-split and split-K (prep + matmul + reduce).
    let g128 = linear(&rows, 6144, 6144);
    let mxfp8 = named("mxfp8").unwrap();
    let mx_out = Pins::all(mxfp8).site(Site::Matmul, mxfp8).outputs(mxfp8);
    for (pins, s0, s1, want, raw) in [
        (
            Pins::all(mxfp8),
            &[][..],
            &["fast_mm_mxfp8_mx8:evict=0"][..],
            2,
            true,
        ),
        (
            mx_out,
            &["fast_mm_mxfp8_mx8_sk:splits=2"][..],
            &["fast_mm_mxfp8_mx8:evict=0", "fast_mm_mxfp8_mx8_sk:splits=2"][..],
            3,
            false,
        ),
    ] {
        let (t0, t1) = (
            mm_pins(&g128, 128, pins.clone(), with_knobs(s0)),
            mm_pins(&g128, 128, pins, with_knobs(s1)),
        );
        let (d0, d1) = (
            propose_mm_mx8(&t0, t0.outputs[0].0).unwrap(),
            propose_mm_mx8(&t1, t1.outputs[0].0).unwrap(),
        );
        assert_eq!(d0.len(), want);
        check_pair(&d0, &d1, raw);
    }
    // 64x64 r64 mx8 prep + matmul.
    let g64 = linear(&rows, 2048, 2048);
    let (r0, r1) = (
        tree_bf16(&g64, 32, Knobs::default()),
        tree_bf16(&g64, 32, ev0.clone()),
    );
    check_pair(
        &propose_r64_mx8(&r0, r0.outputs[0].0).unwrap(),
        &propose_r64_mx8(&r1, r1.outputs[0].0).unwrap(),
        true,
    );
    // Multi-output r64 mx8 prep + matmul.
    let mut gm = pair_graph(&rows, 2048, 1024);
    let (y1, y2) = (gm.entries[0].outputs[0].node, gm.entries[0].outputs[1].node);
    let ty = gm.nodes[y1.0 as usize].ty.clone();
    gm.entries[0].outputs[0].node = push_node(
        &mut gm,
        Op::Row(Row(vec![Stage::Add])),
        vec![y1, y2],
        ty.clone(),
    );
    gm.entries[0].outputs[1].node =
        push_node(&mut gm, Op::Row(Row(vec![Stage::Mul])), vec![y1, y2], ty);
    let (m0, m1) = (
        tree_bf16(&gm, 32, Knobs::default()),
        tree_bf16(&gm, 32, ev0),
    );
    check_pair(
        &propose_mm_multi_mx8(&m0, m0.node(m0.outputs[0].0).args[1]).unwrap(),
        &propose_mm_multi_mx8(&m1, m1.node(m1.outputs[0].0).args[1]).unwrap(),
        true,
    );
}

fn sm121_platform() -> Platform {
    let limits = Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    };
    let mut sm121 = Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::host(limits)
    };
    sm121.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    sm121
}

#[test]
fn bf16_inputs_skip_widen() {
    let g = with_bf16_x(linear(&[Dim::bounded(Rows, 256)], 4096, 4096));
    let cuda = Device::default().on(sm121_platform());
    for &(w_form, list) in &[
        ("bf16", &[1u64, 16, 64, 256][..]),
        ("mxfp8", &[1, 16, 64]),
        ("int4_g32", &[1, 16]),
        ("trellis_k4", &[1, 64]),
    ] {
        let pins = Pins::all(named(w_form).expect("form"))
            .site(Site::Matmul, BF16_FORM)
            .outputs(BF16_FORM);
        let dev = cuda.clone().pinned(pins);
        for &rows in list {
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).expect("lowers");
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(
                !names
                    .iter()
                    .any(|n| n.contains("widen") || n.contains("narrow")),
                "{w_form} rows={rows}: unexpected cast in {names:?}"
            );
            let has_def = |d| {
                plan.steps.iter().any(|s| {
                    matches!(
                        s.kernel.source(),
                        Source::Fixed { text, .. } if text[tessera_lower::Backend::Cuda].contains(d)
                    )
                })
            };
            assert!(
                has_def("#define X_BF16 1") && has_def("#define Y_BF16 1"),
                "{w_form} rows={rows}: missing X/Y_BF16 in {names:?}"
            );
        }
    }
}

#[test]
fn cuda_trellis_selection() {
    let rows = [Dim::bounded(Rows, 2048)];
    let cuda = sm121_platform();
    let form = named("trellis_k4").unwrap();
    let dev = Device::default()
        .on(cuda.clone())
        .pinned(Pins::default().pin("w", form));
    let g = turned(&rows);
    let split = lower(&g, 0, &[(Rows, 16)], &dev).unwrap();
    assert!(split.counters.is_some());
    assert_eq!(step_names(&g, 16, &dev), ["trellis_turned_trellis_k4"]);
    for m in [24, 64] {
        assert_eq!(
            step_names(&g, m, &dev),
            ["trellis_prep_f16", "trellis_turned_f16_trellis_k4"]
        );
    }
    let tr_rot = named("trellis_k4_rot").unwrap();
    let dev_rot = Device::default().on(cuda.clone()).pinned(Pins::all(tr_rot));
    let g2k = linear(&rows, 2048, 2048);
    let red = [
        "trellis_prep_f16",
        "trellis_turned_f16_trellis_k4",
        "trellis_reduce_epi",
    ];
    assert_eq!(step_names(&g2k, 52, &dev_rot), red);
    assert_eq!(step_names(&with_mode(g2k.clone(), 6), 64, &dev_rot), red);
    let g4k = linear(&rows, 4096, 4096);
    assert_eq!(
        step_names(&with_mode(g4k, 8), 65, &dev_rot),
        ["trellis_prep_f16", "trellis_turned_f16_trellis_k4"]
    );
    let mut dev_k = Device::default().on(cuda).pinned(Pins::all(tr_rot));
    dev_k.knobs = with_knobs(&[
        "trellis_turned:t8_min_blocks=3",
        "trellis_turned:prep_min_blocks=2",
        "trellis_turned:reduce_min_blocks=5",
    ]);
    let plan = lower(&g2k, 0, &[(Rows, 52)], &dev_k).unwrap();
    let src = |i: usize| match plan.steps[i].kernel.source() {
        Source::Fixed { text, .. } => text[tessera_lower::Backend::Cuda],
        _ => panic!("expected fixed source"),
    };
    assert!(src(0).contains("#define DTR_FORCE_FP16 1"));
    assert!(src(0).contains("#define DTR_PREP_BLK 2"));
    assert!(src(1).contains("#define DTR_T8_BLK 3"));
    assert!(src(2).contains("#define DTR_RED_BLK 5"));
}

fn check_parity(
    platform: &Platform,
    open_plan: impl FnOnce(Plan) -> Box<dyn Run>,
    form: &'static dyn tessera_lower::form::Load,
    weight: (Tensor, Option<Vec<u8>>),
    shape: (u64, u64, u64, u8, bool, bool),
    want_entry: Option<&str>,
    rng: &mut Noise,
) {
    let (w, packed) = weight;
    let (k, n, m, mode, x_bf16, y_bf16) = shape;
    let base_g = with_mode(linear(&[Dim::bounded(Rows, 2048)], k, n), mode);
    let g = if x_bf16 {
        with_bf16_x(base_g.clone())
    } else {
        base_g.clone()
    };
    let mut pins = Pins::all(form);
    if (mode & 16) != 0 {
        pins = pins.pin("bias", BF16_FORM);
    }
    if y_bf16 {
        pins = pins.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM);
    }
    let dev = Device::default().on(platform.clone()).pinned(pins);
    let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
    let tag = format!(
        "{} {m}x{n}x{k} mode={mode} x_bf16={x_bf16} y_bf16={y_bf16}",
        form.name()
    );
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        names
            .iter()
            .all(|&nm| nm != "map" && !nm.contains("widen") && !nm.contains("narrow")),
        "{tag}: {names:?}"
    );
    if let Some(want) = want_entry {
        assert_eq!(plan.steps.len(), 1);
        let Source::Fixed { entry, .. } = plan.steps[0].kernel.source() else {
            panic!("fixed source");
        };
        assert_eq!(entry, want);
    }
    let (x_ref, x_gpu) = x_pair(m as usize, k as usize, x_bf16, rng);
    let (extra, bias_w) = extra_inputs(mode, m as usize, n as usize, rng);
    let (mut ref_ins, mut ins) = (vec![x_ref], vec![x_gpu]);
    ref_ins.extend(extra.clone());
    ins.extend(extra);
    let mut ws = vec![w.clone()];
    if let Some(bv) = &bias_w {
        ws.push(Tensor::f32(vec![n as usize], bv.clone()));
    }
    let want = run(&base_g, &ws, 0, &ref_ins).unwrap();
    let mut runner = open_plan(plan);
    if let Some(bytes) = packed {
        runner.load_weight(0, &Weight::Packed(form, bytes)).unwrap();
    } else {
        runner.load(0, w.view()).unwrap();
    }
    if let Some(bv) = &bias_w {
        runner
            .load_weight(1, &Weight::Packed(BF16_FORM, BF16_FORM.pack(bv)))
            .unwrap();
    }
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let want_v = if y_bf16 {
        BF16_FORM.roundtrip(want[0].floats().unwrap())
    } else {
        want[0].floats().unwrap().to_vec()
    };
    let cos = cosine_f32(got.floats().unwrap(), &want_v);
    assert!(cos >= 0.99999, "{tag}: cos={cos}");
}

#[test]
fn cuda_dense_parity() {
    let (settings, platform) = cuda_setup!();
    let mut rng = Noise(0xC0DA_4304);
    for &(fname, k, n, m, mode, x_bf16, y_bf16) in &[
        ("bf16", 4304u64, 1152u64, 16u64, 2u8 | 16, false, false),
        ("bf16", 1536, 1024, 16, 8 | 16, true, true),
        ("bf16", 4304, 1152, 64, 0, false, false),
        ("bf16", 1152, 4304, 40, 6 | 16, true, false),
        ("bf16", 1152, 4304, 64, 7, false, true),
        ("bf16", 512, 4304, 192, 6 | 16, false, false),
        ("bf16", 1024, 2048, 256, 8 | 16, true, true),
        ("int4_g32", 1024, 512, 16, 0, false, false),
        ("int4_g32", 2048, 1024, 64, 1, true, true),
        ("int4_g32", 1024, 1024, 40, 3, false, false),
        ("int4_g32", 1024, 2048, 128, 8 | 16, true, false),
    ] {
        let form = named(fname).unwrap();
        let raw: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.5).collect();
        let w = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&raw));
        let want = (fname == "bf16" && m >= 192).then_some("tessera_mm_bf128");
        check_parity(
            &platform,
            |p| open(p, &settings).unwrap(),
            form,
            (w, None),
            (k, n, m, mode, x_bf16, y_bf16),
            want,
            &mut rng,
        );
    }
}

#[test]
fn cuda_trellis_parity() {
    let (settings, platform) = cuda_setup!();
    let mut rng = Noise(0xC0DA_7731);
    let tr_form = named("trellis_k4_rot").unwrap();
    for &(k, n, m, side, mode, x_bf16, y_bf16) in &[
        (512usize, 512usize, 24u64, 0u32, 0u8, false, false),
        (512, 512, 24, 0, 0, true, true),
        (1024, 512, 52, 0, 0, false, false),
        (1024, 512, 64, 0, 6 | 16, true, true),
        (512, 512, 64, 2, 7, false, false),
        (1024, 2048, 65, 0, 8 | 16, true, false),
        (512, 2048, 128, 2, 8 | 16, false, true),
        (512, 512, 128, 0, 3, true, true),
        (256, 2048, 192, 0, 1, false, false),
    ] {
        let entries: Vec<u8> = (0..n * k / 2).map(|_| (rng.word() & 0xFF) as u8).collect();
        let mut bytes = trellis::packed(k, n, side, &entries);
        let scales = (0..k + n).flat_map(|i| F16::from(1.0 + (i % 7) as f32 / 8.0).0.to_le_bytes());
        bytes.extend(scales);
        let w = Tensor::f32(vec![n, k], tr_form.unpack_all(&bytes));
        check_parity(
            &platform,
            |p| open(p, &settings).unwrap(),
            tr_form,
            (w, Some(bytes)),
            (k as u64, n as u64, m, mode, x_bf16, y_bf16),
            None,
            &mut rng,
        );
    }
}

#[test]
fn mxfp8_edges_skip_prep() {
    let mut g = linear(&[Dim::bounded(Rows, 128)], 4096, 4096);
    let out0 = g.entries[0].outputs[0].node;
    let (inp, w1) = (
        g.nodes[out0.0 as usize].args[0],
        g.nodes[out0.0 as usize].args[1],
    );
    let ty = g.nodes[inp.0 as usize].ty.clone();
    let r_port = g.entries[0].inputs.len() as u32;
    g.entries[0].inputs.push(Port {
        role: Role::Logits,
        ty: ty.clone(),
    });
    let res = push_node(
        &mut g,
        Op::Input {
            entry: 0,
            port: r_port,
        },
        vec![],
        ty.clone(),
    );
    let sum = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Add])),
        vec![inp, res],
        ty.clone(),
    );
    let nw_ty = TensorType::new(vec![tessera_graph::DimExpr::Const(4096)], DType::F32);
    let push_w = |g: &mut Graph, name: &str, wty: TensorType| {
        let idx = g.weights.len() as u32;
        g.weights.push(tessera_graph::Weight {
            path: vec![tessera_graph::PathSeg::Field(name.into())],
            ty: wty.clone(),
        });
        push_node(g, Op::Weight(idx), vec![], wty)
    };
    let nw = push_w(&mut g, "norm", nw_ty);
    let norm = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::RmsNorm { eps: 1e-5 }])),
        vec![sum, nw],
        ty.clone(),
    );
    let w2_ty = g.nodes[w1.0 as usize].ty.clone();
    let w2 = push_w(&mut g, "w2", w2_ty);
    let h = push_node(&mut g, Op::Matmul, vec![norm, w1], ty.clone());
    let y = push_node(&mut g, Op::Matmul, vec![h, w2], ty);
    g.entries[0].outputs = [y, sum]
        .into_iter()
        .map(|node| tessera_graph::Output {
            node,
            role: Role::Logits,
        })
        .collect();
    let mxfp8 = named("mxfp8").expect("mxfp8");
    let pins = Pins::all(mxfp8)
        .pin("*norm*", tessera_lower::form::F32_FORM)
        .site(Site::Norm, mxfp8)
        .site(Site::Matmul, mxfp8)
        .site(Site::Residual, tessera_lower::form::F32_FORM);
    let dev = Device::default().on(sm121_platform()).pinned(pins);
    let names = step_names(&g, 128, &dev);
    assert!(
        names.contains(&"fast_norm_mxfp8"),
        "missing fast_norm_mxfp8 in {names:?}"
    );
    assert!(
        !names.contains(&"fast_mm_mxfp8_prep"),
        "unexpected prep in {names:?}"
    );
    assert!(
        !names
            .iter()
            .any(|n| n.contains("widen") || n.contains("narrow")),
        "unexpected cast in {names:?}"
    );
}
