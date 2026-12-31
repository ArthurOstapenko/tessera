//! Parity tests for tree MLA, GQA, indexer, and compaction.

mod common;

use common::{
    after, attn_inputs, chain, compact_entry, det, fl, gqa_graph, kv4, lp, lp2, max_diff,
    model_dims, pt, r1, r2, r3, run_seq,
};
use tessera_device::Backend;
use tessera_graph::DType::{F32, U32};
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{Act, EntryKind::Step, Graph, Mask, Role, Shape, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{
    BF16_FORM, F32_FORM, FP8_FORM, INT4_FORM, Load as Stored, NVFP4_G16_FORM,
};
use tessera_lower::{Device, Pins, Plan, Platform, Settings, Source, kept, lower};
use tessera_rule_cases::testing::cuda::with_knobs;
use tessera_rule_cases::testing::{gpu_runs, has_step, names};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_tree_attn::tree_meta;

/// The rows of the tree `parents` after `pre` rows.
fn tree(pre: usize, parents: &[i32]) -> [Vec<u32>; 3] {
    after(pre, tree_meta(pre as u32, parents))
}

/// `base` with `io` pins and `kv` kept rows.
fn kv_dev(base: Device, [io, kv]: [&'static dyn Stored; 2], paged: bool) -> Device {
    let mut pins = Pins::all(io);
    pins.kept = kv;
    let mut dev = base.pinned(pins);
    if paged {
        dev.kept = &kept::PAGED16;
    }
    dev
}

/// `xs` with `[count, stride, limit]` picked ids.
fn picked(mut xs: Vec<Tensor>, picks: Option<[usize; 3]>) -> Vec<Tensor> {
    if let Some([pk, mul, hi]) = picks {
        let r = xs[0].shape[0];
        let ids = (0..r).flat_map(|_| (0..pk).map(move |j| ((j * mul) % hi) as u32));
        xs.push(Tensor::u32(vec![r, pk], ids.collect()));
    }
    xs
}

/// The texts and entry of fixed kernel `name`.
fn fixed(p: &Plan, name: &str) -> (Vec<&'static str>, &'static str) {
    let step = p.steps.iter().find(|s| s.kernel.name() == name).unwrap();
    match step.kernel.source() {
        Source::Fixed { text, entry } => (text.0.to_vec(), entry),
        Source::Made(_) => panic!("expected fixed source"),
    }
}

/// The CUDA run and platform, given BF16 tiles.
fn cuda_tc(g: &Graph) -> Option<(Settings, Platform)> {
    let s = gpu_runs(Backend::Cuda)?;
    let plan = lp(g, 1, 1, &Device::guess(&s));
    let plat = open(plan, &s).unwrap().platform();
    plat.bf16_tile().is_some().then_some((s, plat))
}

fn build_mla_graph(ctx_max: u64, heads: u64, k_dim: u64, picks: Option<u64>) -> Graph {
    let m = model_dims(1, ctx_max);
    let kv = m.kept(TensorType::new(Shape(kv4(1, k_dim)), F32));
    let mut ports = vec![
        pt(Role::Tokens, r3(heads, k_dim), F32),
        pt(Role::Tokens, r3(1, k_dim), F32),
        pt(Role::Slots, r1(), U32),
        pt(Role::Positions, r1(), U32),
        pt(Role::Allowed, r2(3), U32),
    ];
    ports.extend(picks.map(|pk| pt(Role::Keys, r2(pk), U32)));
    let ins = m.entry_many(Step, &ports);
    let by = [&ins[2], &ins[3]];
    let ka = ins[1].append(&kv, by);
    let (qkv, opt) = ([&ins[0], &ka, &ka], [picks.map(|_| &ins[5]), None]);
    let att = m.attend_tree_rows(Mask::Causal, 0.125, qkv, by, opt, &ins[4]);
    let out = if k_dim > 512 {
        att.slice(2, 0u64, 512u64)
    } else {
        att
    };
    let _ = m.finish([(Role::Logits, &out)]);
    compact_entry(&m, &kv)
}

fn check_mla_compact(
    settings: &Settings,
    kv_form: &'static dyn Stored,
    k_dim: usize,
    paged: bool,
    pick: bool,
) {
    let (prefix, heads) = (16usize, 8usize);
    let parents: &[i32] = &[-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7];
    let m = parents.len();
    let g = build_mla_graph(64, heads as u64, k_dim as u64, pick.then_some(16));
    let dev = kv_dev(Device::guess(settings), [F32_FORM, kv_form], paged);
    let [p_pre, p_tree] = lp2(&g, prefix, m, &dev);
    let p_comp = lower(&g, 1, &[(Rows, 4)], &dev).unwrap();
    let p_dec = lp(&g, 1, prefix + 5, &dev);
    if settings.gpu() == Some(Backend::Cuda) {
        assert!(has_step(&p_tree, "cuda_tree_mla_attend"));
        assert!(has_step(&p_comp, "cuda_kv_compact"));
    }
    let mk_step = |rows, hi, seed| {
        let xs = attn_inputs([heads, 1, k_dim], 1, rows, 0, seed);
        picked(xs, pick.then_some([16, 2, hi]))
    };
    let pre = mk_step(chain(prefix), prefix, 1);
    let tr = mk_step(tree(prefix, parents), prefix + m, 3);
    let at = (prefix + 4) as u32;
    let dec = mk_step([vec![0], vec![at], vec![at, 1, 0]], prefix + 5, 5);
    let ids = |ds: [u32; 4]| Tensor::u32(vec![4], ds.map(|d| prefix as u32 + d).to_vec());
    let slots = Tensor::u32(vec![4], vec![0; 4]);
    let comp = vec![slots, ids([0, 2, 5, 9]), ids([0, 1, 2, 3])];
    let mut store = Store::default();
    let _ = run_kept(&g, &[], &mut store, 0, &pre).unwrap();
    let exp_tree = run_kept(&g, &[], &mut store, 0, &tr).unwrap();
    let _ = run_kept(&g, &[], &mut store, 1, &comp).unwrap();
    let exp_dec = run_kept(&g, &[], &mut store, 0, &dec).unwrap();
    let plans = [&p_pre, &p_tree, &p_comp, &p_dec];
    let got = run_seq(settings, &plans, &[&pre, &tr, &comp, &dec], paged);
    let tol = match kv_form.name() {
        "f32" => 1e-5,
        "bf16" => 5e-3,
        "fp8" => 5e-2,
        _ => 1.5e-1,
    };
    let d1 = max_diff(fl(&got[1]), fl(&exp_tree));
    let d2 = max_diff(fl(&got[3]), fl(&exp_dec));
    assert!(d1 <= tol && d2 <= tol, "diff {d1}, {d2} > {tol}");
}

fn check_mla_tc(
    settings: &Settings,
    (heads, k_dim): (usize, usize),
    kv_form: &'static dyn Stored,
    io_form: &'static dyn Stored,
    prefix: usize,
    paged: bool,
    picks: Option<usize>,
) {
    let want_kernel = match heads {
        16 => "cuda_tree_mla16_attend",
        32 => "cuda_tree_mla32_attend",
        _ => "cuda_tree_mla64_attend",
    };
    let parents: &[i32] = &[-1, 0, 0, 1, 1, 2, 3, 4];
    let m = parents.len();
    let ctx_max = (prefix + m + 16) as u64;
    let g = build_mla_graph(ctx_max, heads as u64, k_dim as u64, picks.map(|p| p as u64));
    let dev = kv_dev(Device::guess(settings), [io_form, kv_form], paged);
    let plans = lp2(&g, prefix, m, &dev);
    if settings.gpu() == Some(Backend::Cuda) {
        let names = names(&plans[1]);
        assert!(
            names.contains(&want_kernel),
            "expected {want_kernel} for {} (io={}), got {names:?}",
            kv_form.name(),
            io_form.name()
        );
        if picks.unwrap_or(prefix + m) > 256 {
            let reduce = names.contains(&"cuda_tree_attn_reduce");
            assert!(reduce, "expected split-K reduce, got {names:?}");
        }
    }
    let mk_step = |rows, hi, seed| {
        let xs = attn_inputs([heads, 1, k_dim], 1, rows, 0, seed);
        picked(xs, picks.map(|pk| [pk, 3, hi]))
    };
    let pre = mk_step(chain(prefix), prefix, 31);
    let tr = mk_step(tree(prefix, parents), prefix + m, 37);
    let mut store = Store::default();
    let _ = run_kept(&g, &[], &mut store, 0, &pre).unwrap();
    let exp = run_kept(&g, &[], &mut store, 0, &tr).unwrap();
    let got = run_seq(settings, &plans.each_ref(), &[&pre, &tr], paged);
    let tol = match kv_form.name() {
        "bf16" => 1e-2,
        "fp8" => 5e-2,
        _ => 1.5e-1,
    };
    let diff = max_diff(fl(&got[1]), fl(&exp));
    assert!(
        diff <= tol,
        "mla64 {} k_dim={k_dim} prefix={prefix} diff {diff} > {tol}",
        kv_form.name()
    );
}

fn check_gqa_indexer(settings: &Settings) {
    let parents: &[i32] = &[-1, 0, 0, 1, 2, 3, 4, 5];
    let (prefix, m) = (8usize, parents.len());
    let dev = Device::guess(settings).pinned(Pins::all(F32_FORM));
    let cuda = settings.gpu() == Some(Backend::Cuda);

    // GQA with per-head sinks.
    let g_gqa = gqa_graph(1, 32, [8, 2, 64], Mask::Causal, None, 1);
    let ps = lp2(&g_gqa, prefix, m, &dev);
    assert!(!cuda || has_step(&ps[1], "cuda_tree_gqa_attend"));
    let gp = attn_inputs([8, 2, 64], 2, chain(prefix), 1, 10);
    let gt = attn_inputs([8, 2, 64], 2, tree(prefix, parents), 1, 14);
    let mut st = Store::default();
    let _ = run_kept(&g_gqa, &[], &mut st, 0, &gp).unwrap();
    let exp = run_kept(&g_gqa, &[], &mut st, 0, &gt).unwrap();
    let got = run_seq(settings, &ps.each_ref(), &[&gp, &gt], false);
    assert!(max_diff(fl(&got[1]), fl(&exp)) <= 1e-5);

    // Fused DSA Lightning Indexer with exact tree causal mask.
    let g_idx = indexer_graph(32, 32, 128);
    let ips = lp2(&g_idx, prefix, m, &dev);
    assert!(!cuda || has_step(&ips[1], "cuda_tree_indexer"));
    let x0 = indexer_inputs([32, 128], chain(prefix), 20);
    let x1 = indexer_inputs([32, 128], tree(prefix, parents), 23);
    let mut ist = Store::default();
    let _ = run_kept(&g_idx, &[], &mut ist, 0, &x0).unwrap();
    let iexp = run_kept(&g_idx, &[], &mut ist, 0, &x1).unwrap();
    let igot = run_seq(settings, &ips.each_ref(), &[&x0, &x1], false);
    assert_scores(fl(&igot[1]), fl(&iexp), |_| 1e-4);
}

fn indexer_graph(max_ctx: u64, heads: u64, dim: u64) -> Graph {
    let im = model_dims(1, max_ctx);
    let kt = TensorType::new(Shape(vec![Seqs.into(), Context.into(), dim.into()]), F32);
    let ik = im.kept(kt);
    let [iq, ikin, iw, is, ip, imt] = im.entry(
        Step,
        [
            pt(Role::Tokens, r3(heads, dim), F32),
            pt(Role::Tokens, r2(dim), F32),
            pt(Role::Tokens, r3(1, heads), F32),
            pt(Role::Slots, r1(), U32),
            pt(Role::Positions, r1(), U32),
            pt(Role::Allowed, r2(3), U32),
        ],
    );
    let ik_all = ikin.append(&ik, [&is, &ip]).gather(&is);
    let sc = iq
        .matmul_rows(&ik_all)
        .act(Act::Relu)
        .permute(&[0, 2, 1])
        .matmul_rows(&iw)
        .reshape([Rows, Context])
        .tree_causal(&imt);
    im.finish([(Role::Logits, &sc)])
}

fn indexer_inputs(
    [heads, dim]: [usize; 2],
    [slots, pos, meta]: [Vec<u32>; 3],
    seed: u64,
) -> [Tensor; 6] {
    let r = pos.len();
    [
        Tensor::f32(vec![r, heads, dim], det(r * heads * dim, seed)),
        Tensor::f32(vec![r, dim], det(r * dim, seed + 1)),
        Tensor::f32(vec![r, 1, heads], det(r * heads, seed + 2)),
        Tensor::u32(vec![r], slots),
        Tensor::u32(vec![r], pos),
        Tensor::u32(vec![r, 3], meta),
    ]
}

fn assert_scores(got: &[f32], exp: &[f32], tol: impl Fn(f32) -> f32) {
    for (&a, &b) in got.iter().zip(exp) {
        if b.is_infinite() {
            assert!(a.is_infinite() && a.is_sign_negative());
        } else {
            assert!((a - b).abs() <= tol(b), "{a} vs {b}");
        }
    }
}

const IDX: &str = "cuda_tree_indexer";

/// Parity of indexer entry `want` against the `tc=0` kernel.
fn check_idx_tc(
    settings: &Settings,
    g: &Graph,
    base: &Device,
    knob: Option<&str>,
    xs: [&[Tensor]; 2],
    (want, rtol, paged): (&str, f32, bool),
) {
    let (pre, m) = (xs[0][0].shape[0], xs[1][0].shape[0]);
    let tc = lp2(g, pre, m, &with_knobs(base.clone(), IDX, knob.as_slice()));
    let sc = lp2(g, pre, m, &with_knobs(base.clone(), IDX, &["tc=0"]));
    assert_eq!(fixed(&tc[1], IDX).1, want);
    let got = run_seq(settings, &tc.each_ref(), &xs, paged);
    let exp = run_seq(settings, &sc.each_ref(), &xs, paged);
    assert_scores(fl(&got[1]), fl(&exp[1]), |b| b.abs().max(1.0) * rtol);
}

#[test]
fn tree_indexer_tc_parity() {
    let g = indexer_graph(2048, 64, 128);
    let Some((s, plat)) = cuda_tc(&g) else {
        return;
    };
    let on = |forms, paged| {
        let base = Device::default().on(plat.clone());
        kv_dev(base, forms, paged).favoring(IDX)
    };
    let x0 = indexer_inputs([64, 128], chain(16), 31);
    let x1 = indexer_inputs([64, 128], tree(16, &[-1, 0, 0, 1, 1, 2, 3, 5]), 37);
    let has_mx8 = plat.mxfp8_tile().is_some();
    let mut cases: Vec<(&'static dyn Stored, Option<&str>, &str, f32)> = vec![
        (FP8_FORM, Some("mx8=0"), "tree_indexer_tc_fp8", 0.02),
        (BF16_FORM, None, "tree_indexer_tc_bf16", 0.02),
    ];
    if has_mx8 {
        cases.push((FP8_FORM, None, "tree_indexer_mx8_fp8", 0.15));
        let qt8 = Some("qt64_min_rows=8");
        cases.push((FP8_FORM, qt8, "tree_indexer_qt64_mx8_fp8", 0.15));
    }
    for (form, knob, want, rtol) in cases {
        let dv = on([F32_FORM, form], false);
        check_idx_tc(&s, &g, &dv, knob, [&x0, &x1], (want, rtol, false));
    }
    if has_mx8 {
        let qparents: &[i32] = &[-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6];
        for (qh, want, paged, io) in [
            (32, "tree_indexer_qt32_mx8_fp8", true, BF16_FORM),
            (16, "tree_indexer_qt16_mx8_fp8", false, F32_FORM),
        ] {
            let qg = indexer_graph(256, qh as u64, 128);
            let qx0 = indexer_inputs([qh, 128], chain(132), 41);
            let qx1 = indexer_inputs([qh, 128], tree(132, qparents), 47);
            let dv = on([io, FP8_FORM], paged);
            check_idx_tc(&s, &qg, &dv, None, [&qx0, &qx1], (want, 0.15, paged));
        }
    }
    let mb = ["min_blocks=3", "qt_mx8=0", "tile_keys=256"];
    let d_mb = with_knobs(on([F32_FORM, FP8_FORM], false), IDX, &mb);
    let (text, entry) = fixed(&lp(&g, 64, 2048, &d_mb), IDX);
    if has_mx8 {
        assert_eq!(entry, "tree_indexer_mx8_fp8");
    }
    let has = |t: &[&str], s| t.iter().any(|x| x.contains(s));
    assert!(has(&text, "#define TREE_IDX_MIN_BLOCKS 3"));
    if has_mx8 {
        let d_qt = with_knobs(d_mb, IDX, &["qt_mx8=1", "qt_min_blocks=3"]);
        let (text, entry) = fixed(&lp(&g, 64, 2048, &d_qt), IDX);
        assert_eq!(entry, "tree_indexer_qt64_mx8_fp8");
        assert!(has(&text, "#define TREE_IDX_QT_MIN_BLOCKS 3"));
    }
    let gl = indexer_graph(32_768, 64, 128);
    let fp8_pins = Pins::all(F32_FORM).kept(FP8_FORM);
    for (chip, ctx, want) in [
        ("sm_121", 16_384, "tree_indexer_mx8_fp8"),
        ("sm_121", 24_576, "tree_indexer_qt64_mx8_fp8"),
        ("sm_120", 24_576, "tree_indexer_mx8_fp8"),
    ] {
        let plat = Platform::preset("cuda", chip).unwrap();
        let dv = Device::default().on(plat).pinned(fp8_pins.clone());
        assert_eq!(fixed(&lp(&gl, 8, ctx, &dv), IDX).1, want, "{chip}/{ctx}");
    }
}

#[test]
fn tree_gqa_tc_parity() {
    let gp = gqa_graph(1, 32, [8, 2, 64], Mask::Causal, None, 0);
    let Some((settings, plat)) = cuda_tc(&gp) else {
        return;
    };
    let on = |forms, paged| kv_dev(Device::default().on(plat.clone()), forms, paged);
    let knobs = |dev: &Device, ks: &[&str]| with_knobs(dev.clone(), "cuda_tree_attn", ks);
    let tol = |kv: &dyn Stored| match kv.name() {
        "bf16" | "nvfp4_g16" => 1e-2,
        _ => 5e-2,
    };
    let parents: &[i32] = &[-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7];
    let (bf, fp, n4, mx0) = (BF16_FORM, FP8_FORM, NVFP4_G16_FORM, Some("gqa_mx8=0"));
    let mut cases = vec![
        ([16, 2, 64, 64, 11, 1, 0], bf, None),
        ([16, 2, 64, 64, 11, 1, 0], n4, None),
        ([32, 4, 128, 288, 10, 2, 1], bf, None),
        ([32, 4, 128, 288, 8, 1, 1], fp, mx0),
        ([32, 4, 128, 288, 10, 2, 1], n4, None),
        ([16, 2, 128, 96, 8, 0, 65], n4, None),
        ([16, 2, 256, 288, 8, 1, 1], bf, None),
        ([16, 2, 256, 288, 8, 0, 0], fp, mx0),
        ([16, 2, 256, 288, 8, 1, 1], n4, None),
    ];
    if plat.mxfp8_tile().is_some() {
        cases.push(([8, 8, 64, 288, 12, 0, 1], fp, None));
        cases.push(([32, 4, 128, 288, 8, 1, 1], fp, None));
        cases.push(([16, 2, 128, 96, 8, 0, 65], fp, None));
        cases.push(([16, 2, 256, 288, 8, 0, 0], fp, None));
    }
    for ([h, kvh, d, pre_n, m, sm, flags], kv_f, knob) in cases {
        let (paged, picks) = (flags & 1 != 0, (flags > 1).then_some(flags & !1));
        let (ctx, dims) = ((pre_n + m + 16) as u64, [h, kvh, d].map(|x| x as u64));
        let g = gqa_graph(1, ctx, dims, Mask::Causal, picks.map(|p| p as u64), sm);
        let base = on([if sm == 0 { F32_FORM } else { BF16_FORM }, kv_f], paged);
        let [p0, p1] = lp2(&g, pre_n, m, &knobs(&base, knob.as_slice()));
        let ps = lp(&g, m, pre_n + m, &knobs(&base, &["gqa_tc=0"]));
        let tag = if kv_f.name() == "nvfp4_g16" {
            "nvfp4"
        } else {
            kv_f.name()
        };
        let want = format!("tree_gqa_tc_{tag}_d{d}");
        assert_eq!(fixed(&p1, "cuda_tree_gqa_attend").1, want);
        let mk = |rows, hi, sd| {
            let xs = attn_inputs([h, kvh, d], 2, rows, sm, sd);
            picked(xs, picks.map(|pk| [pk, 3, hi]))
        };
        let x0 = mk(chain(pre_n), pre_n, 41);
        let x1 = mk(tree(pre_n, &parents[..m]), pre_n + m, 47);
        let got = run_seq(&settings, &[&p0, &p1], &[&x0, &x1], paged);
        let exp = run_seq(&settings, &[&p0, &ps], &[&x0, &x1], paged);
        assert!(max_diff(fl(&got[1]), fl(&exp[1])) <= tol(kv_f), "{want}");
    }
    let gms = gqa_graph(2, 64, [16, 4, 128], Mask::Causal, None, 1);
    let pos0: Vec<u32> = (0..8).chain(0..8).collect();
    let s0 = [0; 8].into_iter().chain([1; 8]).collect();
    let m0 = pos0.iter().flat_map(|&p| [p + 1, 0, 0]).collect();
    let pre = attn_inputs([16, 4, 128], 2, [s0, pos0, m0], 1, 71);
    let m1 = vec![8, 1, 0, 8, 1, 0, 8, 3, 0, 8, 3, 0, 8, 7, 0, 8, 5, 0];
    let rows1 = [vec![0, 1, 0, 1, 1, 0], vec![8, 8, 9, 9, 10, 10], m1];
    let dec = attn_inputs([16, 4, 128], 2, rows1, 1, 75);
    for kv_f in [BF16_FORM, FP8_FORM, NVFP4_G16_FORM] {
        let dtc = on([BF16_FORM, kv_f], false);
        let (p0, p1) = (lp(&gms, 16, 8, &dtc), lp(&gms, 6, 12, &dtc));
        let ps = lp(&gms, 6, 12, &knobs(&dtc, &["gqa_tc=0"]));
        let got = run_seq(&settings, &[&p0, &p1], &[&pre, &dec], false);
        let exp = run_seq(&settings, &[&p0, &ps], &[&pre, &dec], false);
        assert!(max_diff(fl(&got[1]), fl(&exp[1])) <= tol(kv_f));
    }
    let dmb = knobs(&on([BF16_FORM, BF16_FORM], false), &["gqa_tc_min_blocks=3"]);
    let (text, entry) = fixed(&lp(&gp, 8, 32, &dmb), "cuda_tree_gqa_attend");
    assert_eq!(entry, "tree_gqa_tc_bf16_d64");
    let define = "#define TREE_GQA_TC_MIN_BLOCKS 3";
    assert!(text.iter().any(|s| s.contains(define)));
}

#[test]
fn tree_gqa_nvfp4_parity() {
    let parents: &[i32] = &[-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7];
    for chip in ["sm_120", "sm_121"] {
        let plat = Platform::preset("cuda", chip).unwrap();
        for d in [64usize, 128, 256] {
            let g = gqa_graph(1, 320, [16, 2, d as u64], Mask::Causal, None, 1);
            let dev = kv_dev(
                Device::default().on(plat.clone()),
                [BF16_FORM, NVFP4_G16_FORM],
                true,
            );
            let p_tc = lp(&g, 8, 288, &dev);
            assert!(!has_step(&p_tc, "tree_attend_portable"));
            assert_eq!(
                fixed(&p_tc, "cuda_tree_gqa_attend").1,
                format!("tree_gqa_tc_nvfp4_d{d}")
            );
            let d_sc = with_knobs(dev, "cuda_tree_attn", &["gqa_tc=0"]);
            let p_sc = lp(&g, 8, 288, &d_sc);
            assert!(!has_step(&p_sc, "tree_attend_portable"));
            assert_eq!(
                fixed(&p_sc, "cuda_tree_gqa_attend").1,
                "tree_gqa_attend_nvfp4"
            );
        }
    }
    let cpu = Settings::default();
    let g_cpu = gqa_graph(1, 320, [16, 2, 128], Mask::Causal, None, 1);
    let cdev_chk = kv_dev(Device::guess(&cpu), [F32_FORM, NVFP4_G16_FORM], true);
    assert!(has_step(
        &lp(&g_cpu, 8, 288, &cdev_chk),
        "tree_attend_portable"
    ));
    let gp = gqa_graph(1, 320, [16, 2, 128], Mask::Causal, None, 1);
    let Some((settings, plat)) = cuda_tc(&gp) else {
        return;
    };
    for (d, pre_n, sm, paged) in [
        (64usize, 64, 1, false),
        (128, 288, 2, true),
        (256, 288, 1, true),
    ] {
        let m = parents.len();
        let g = gqa_graph(
            1,
            (pre_n + m + 16) as u64,
            [16, 2, d as u64],
            Mask::Causal,
            None,
            sm,
        );
        let cdev = kv_dev(Device::guess(&cpu), [F32_FORM, NVFP4_G16_FORM], paged);
        let [cp0, cp1] = lp2(&g, pre_n, m, &cdev);
        assert!(has_step(&cp1, "tree_attend_portable"));
        let gdev = kv_dev(
            Device::default().on(plat.clone()),
            [F32_FORM, NVFP4_G16_FORM],
            paged,
        );
        let [gp0, gp1] = lp2(&g, pre_n, m, &gdev);
        let gps = lp(
            &g,
            m,
            pre_n + m,
            &with_knobs(gdev, "cuda_tree_attn", &["gqa_tc=0"]),
        );
        assert_eq!(
            fixed(&gp1, "cuda_tree_gqa_attend").1,
            format!("tree_gqa_tc_nvfp4_d{d}")
        );
        assert_eq!(
            fixed(&gps, "cuda_tree_gqa_attend").1,
            "tree_gqa_attend_nvfp4"
        );
        let x0 = attn_inputs([16, 2, d], 2, chain(pre_n), sm, 51);
        let x1 = attn_inputs([16, 2, d], 2, tree(pre_n, parents), sm, 57);
        let pref = run_seq(&cpu, &[&cp0, &cp1], &[&x0, &x1], paged);
        let got_tc = run_seq(&settings, &[&gp0, &gp1], &[&x0, &x1], paged);
        let got_sc = run_seq(&settings, &[&gp0, &gps], &[&x0, &x1], paged);
        let d_tc = max_diff(fl(&got_tc[1]), fl(&pref[1]));
        let d_sc = max_diff(fl(&got_sc[1]), fl(&pref[1]));
        assert!(d_tc <= 1e-2, "d={d} tc vs portable diff {d_tc}");
        assert!(d_sc <= 1e-2, "d={d} scalar vs portable diff {d_sc}");
    }
}

#[test]
fn tree_attn_parity() {
    let (f3, bf, fp, i4) = (F32_FORM, BF16_FORM, FP8_FORM, INT4_FORM);
    for settings in runs() {
        check_mla_compact(&settings, f3, 576, false, false);
        check_mla_compact(&settings, f3, 576, false, true);
        check_mla_compact(&settings, bf, 576, false, false);
        check_mla_compact(&settings, fp, 576, false, true);
        check_mla_compact(&settings, i4, 576, false, false);
        check_mla_compact(&settings, i4, 512, false, true);
        if settings.gpu() == Some(Backend::Cuda) {
            check_mla_compact(&settings, f3, 576, true, false);
            check_mla_compact(&settings, fp, 576, true, true);
            check_mla_compact(&settings, i4, 576, true, true);
            for (dims, kv, io, prefix, paged, picks) in [
                ((16, 576), fp, bf, 288, true, None),
                ((16, 576), bf, f3, 64, false, None),
                ((16, 576), i4, bf, 288, true, Some(64)),
                ((32, 576), fp, bf, 288, true, None),
                ((32, 576), i4, f3, 64, false, None),
                ((64, 576), bf, f3, 64, false, None),
                ((64, 576), bf, bf, 288, true, None),
                ((64, 576), fp, f3, 96, true, Some(64)),
                ((64, 576), i4, f3, 64, false, None),
                ((64, 576), i4, f3, 288, false, None),
                ((64, 576), i4, bf, 288, true, Some(64)),
                ((64, 512), i4, f3, 64, false, None),
            ] {
                check_mla_tc(&settings, dims, kv, io, prefix, paged, picks);
            }
        }
        check_gqa_indexer(&settings);
    }
}
