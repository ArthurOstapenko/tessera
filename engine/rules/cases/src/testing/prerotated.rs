//! Offline lowering and live parity helpers for `PreRotated` trellis.

use super::trellis::push_weight;
use tessera_gpukit::testing::gpu_required;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, Entry, EntryKind, Graph, Node, NodeId, Numerics, Op, Output, PathSeg, Port,
    Role, Row, Stage, TensorType, Weight as GraphWeight,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{ActDtype, BF16_FORM, F32_FORM, Load, Weight, named};
use tessera_lower::{
    Backend, Compute, Device, Pick, Pins, Plan, Platform, Recipe, Settings, Source, Step, Tree,
    lower, rules,
};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const ROT: u32 = 128;
const GPU_CASES: &[(&str, u64, u64, u64, bool)] = &[
    ("dec_nonsplit", 4, 512, 256, false),
    ("dec_splitk", 1, 4096, 256, true),
    ("prefill", 64, 512, 256, false),
];
const BAD_FUSES: &str = "trellis_prep_rms trellis_prep_rms2 trellis_prep_pair trellis_prep_silu \
rocm_trellis_prep_geglu trellis_prep_geglu trellis_shared_relu2 cuda_trellis_multi";

fn dev_on(ka: (&str, &str), g: &Graph, f: &str, act: &'static dyn Load, c: Compute) -> Device {
    let plat = Platform::preset(ka.0, ka.1).expect("preset");
    Device::guess(&Settings::default())
        .on(plat)
        .pinned(rot_pins(g, named(f).expect(f), act))
        .with_compute(c)
}

fn cpu_cfg() -> Settings {
    let mut cfg = tessera_run_device::testing::host();
    cfg.backend = Pick::Cpu;
    cfg
}

fn low(g: &Graph, m: u64, d: &Device) -> Plan {
    lower(g, 0, &[(Rows, m)], d).unwrap()
}

fn step_src(step: &Step) -> (String, Option<&'static str>) {
    match step.kernel.source() {
        Source::Fixed { text, entry } => {
            let s = [Backend::Cuda, Backend::Rocm]
                .into_iter()
                .map(|b| text.0[b as usize])
                .find(|s| !s.is_empty());
            (entry.to_owned(), s)
        }
        Source::Made(body) => (body.entry, None),
    }
}

fn has_def(s: &Step, def: &str) -> bool {
    step_src(s).1.is_some_and(|t| t.contains(def))
}

fn has_pr(s: &Step) -> bool {
    has_def(s, "#define DTR_PRE_ROT 1")
}

fn only<'a>(p: &'a Plan, pred: impl Fn(&Step) -> bool, ctx: &str) -> &'a Step {
    let hit: Vec<_> = p.steps.iter().filter(|s| pred(s)).collect();
    assert_eq!(hit.len(), 1, "{ctx}: got {}", hit.len());
    hit[0]
}

fn rel_l2(got: &[f32], want: &[f32]) -> f32 {
    let _ = max_abs_diff(got, want);
    let (mut err, mut norm) = (0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = f64::from(g) - f64::from(w);
        err += d * d;
        norm += f64::from(w) * f64::from(w);
    }
    assert!(norm > 0.0, "zero reference norm");
    (err / norm).sqrt() as f32
}

fn check_pr_out(lbl: &str, got: &[f32], pre: &[f32], rot: &[f32]) {
    let (cos, l2) = (cosine_f32(got, pre), rel_l2(got, pre));
    assert!(cos > 0.999 && l2 < 0.02, "{lbl}: cos={cos} rel_l2={l2}");
    let (rc, rd) = (cosine_f32(got, rot), max_abs_diff(got, rot));
    assert!(rc < 0.8 || rd > 0.1, "{lbl}: matches Rotated");
}

fn row_ty(d: u64) -> TensorType {
    TensorType::new(vec![Rows.into(), d.into()], DType::F32)
}

fn vec_ty(d: u64) -> TensorType {
    TensorType::new(vec![d.into()], DType::F32)
}

fn mat_ty(n: u64, k: u64) -> TensorType {
    TensorType::new(vec![n.into(), k.into()], DType::F32)
}

fn push_op(g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    let numerics = op.reduces().then(Numerics::default);
    g.nodes.push(Node {
        op,
        args,
        ty,
        numerics,
    });
    id
}

fn push_stage(g: &mut Graph, st: Stage, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    push_op(g, Op::Row(Row(vec![st])), args, ty)
}

fn push_field(g: &mut Graph, path: Vec<PathSeg>, ty: TensorType) -> NodeId {
    let idx = g.weights.len() as u32;
    g.weights.push(GraphWeight {
        path,
        ty: ty.clone(),
    });
    push_op(g, Op::Weight(idx), Vec::new(), ty)
}

fn init_step(dims: &[u64]) -> (Graph, Vec<NodeId>) {
    let mut g = Graph::new(vec![Dim::bounded(Rows, 128)]);
    let mut inputs = Vec::with_capacity(dims.len());
    let mut nodes = Vec::with_capacity(dims.len());
    for (port, &d) in dims.iter().enumerate() {
        let ty = row_ty(d);
        inputs.push(Port {
            role: Role::Taps,
            ty: ty.clone(),
        });
        nodes.push(push_op(
            &mut g,
            Op::Input {
                entry: 0,
                port: port as u32,
            },
            Vec::new(),
            ty,
        ));
    }
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs,
        outputs: Vec::new(),
    });
    (g, nodes)
}

fn finish_step(mut g: Graph, out: NodeId) -> Graph {
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: out,
    });
    g
}

fn rot_graph(k: u64, n: u64, pre: bool, epi: &str, silu: bool) -> Graph {
    let (mut g, ins) = if epi == "add" {
        init_step(&[k, n])
    } else {
        init_step(&[k])
    };
    let (x, res) = (ins[0], ins.get(1).copied());
    let (tk, tn) = (row_ty(k), row_ty(n));
    let w = push_weight(&mut g, "w", mat_ty(n, k));
    let suh = push_weight(&mut g, "suh", vec_ty(k));
    let svh = push_weight(&mut g, "svh", vec_ty(n));
    let src = if silu {
        push_stage(&mut g, Stage::Act(Act::Silu), vec![x], tk.clone())
    } else {
        x
    };
    let scaled = push_stage(&mut g, Stage::Mul, vec![src, suh], tk.clone());
    let inp = if pre {
        scaled
    } else {
        push_stage(&mut g, Stage::Hadamard { block: ROT }, vec![scaled], tk)
    };
    let mm = push_op(&mut g, Op::Matmul, vec![inp, w], tn.clone());
    let wh = push_stage(&mut g, Stage::Hadamard { block: ROT }, vec![mm], tn.clone());
    let y = push_stage(&mut g, Stage::Mul, vec![wh, svh], tn.clone());
    let out = match epi {
        "add" => push_stage(&mut g, Stage::Add, vec![y, res.unwrap()], tn),
        "silu" => push_stage(&mut g, Stage::Act(Act::Silu), vec![y], tn),
        _ => y,
    };
    finish_step(g, out)
}

fn pack_trellis(n: usize, k: usize, k4: usize, side: u32, seed: u64) -> Vec<u8> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ seed;
    let mut rng = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s as u8
    };
    let head = [k as u32, n as u32, side, (1.0f32 / k as f32).to_bits()];
    let mut out: Vec<u8> = head.into_iter().flat_map(u32::to_le_bytes).collect();
    out.extend((0..(n * k / 32) * k4).map(|_| rng()));
    out
}

fn rot_pins(g: &Graph, form: &'static dyn Load, act: &'static dyn Load) -> Pins {
    let mut pins = Pins::all(act);
    for w in &g.weights {
        let dot = PathSeg::dotted(&w.path);
        if dot.ends_with("suh") || dot.ends_with("svh") {
            pins = pins.pin(&dot, F32_FORM);
        } else if dot == "w" || dot.ends_with(".w") {
            let ds: Vec<_> =
                w.ty.shape
                    .0
                    .iter()
                    .map(|e| e.value(&g.dims, &|_| None))
                    .collect();
            let ok = matches!(ds.as_slice(), [Some(n), Some(k)] if n % 128 == 0 && k % 128 == 0);
            pins = pins.pin(&dot, if ok { form } else { F32_FORM });
        }
    }
    pins.activations(act).kept(act)
}

fn check_unfused(p: &Plan, max_maps: usize, ctx: &str) {
    let had = p
        .steps
        .iter()
        .any(|s| matches!(s.rule, "hadamard" | "hadamard_scale"));
    let maps = p.steps.iter().filter(|s| s.rule == "map").count();
    assert!(!had && maps <= max_maps, "{ctx}: had={had} maps={maps}");
}

fn check_no_pr(p: &Plan) {
    let ok = p
        .steps
        .iter()
        .all(|s| !step_src(s).0.ends_with("_pr") && !has_pr(s));
    assert!(ok, "unexpected _pr step");
}

fn check_pre(p: &Plan, cuda: bool, x_bf16: bool, ctx: &str) {
    let is_prep = |s: &Step| {
        let n = s.kernel.name();
        (cuda && matches!(n, "trellis_prep_pr" | "trellis_prep_f16_pr"))
            || (!cuda && n == "rocm_trellis_prep_pr")
    };
    let prep = only(p, is_prep, ctx);
    let pe = step_src(prep).0;
    let ok = (cuda && matches!(pe.as_str(), "dtr_prep_pr" | "dtr_prep_f16_pr"))
        || (!cuda && pe == "rocm_dtr_prep_pr");
    assert!(ok && has_pr(prep), "{ctx}: bad prep {pe}");
    assert!(
        !x_bf16 || has_def(prep, "#define X_BF16 1"),
        "{ctx}: no X_BF16"
    );
    if cuda {
        let is_pre = |s: &&Step| s.rule == "trellis_mma" && !s.kernel.name().contains("prep");
        let pre: Vec<_> = p.steps.iter().filter(is_pre).collect();
        let plain = pre
            .iter()
            .all(|s| !step_src(s).0.ends_with("_pr") && !has_pr(s));
        assert!(!pre.is_empty() && plain, "{ctx}: bad pre-MMA");
    } else {
        let has_pf = p
            .steps
            .iter()
            .any(|s| s.kernel.name().starts_with("rocm_trellis_pf_"));
        assert!(has_pf, "{ctx}: no rocm_trellis_pf_");
    }
}

/// Checks CUDA and ROCm `PreRotated` lowering across trellis forms.
pub fn check_pr_lowering() {
    let forms = [
        ("trellis_k4_pmcgx", true),
        ("trellis_k4_pmul1x", true),
        ("trellis_k3_pmul1x_f16", false),
        ("trellis_k4_mul1_f16", false),
        ("trellis_k4p5_pmul1x_f16", false),
        ("trellis_k1_q7x", false),
        ("trellis_k4", true),
    ];
    for arch in ["sm_120", "sm_121"] {
        for &(fname, exact_ok) in &forms {
            let cs = &[Compute::Bf16, Compute::Exact][..1 + usize::from(exact_ok)];
            for &c in cs {
                for epi in ["none", "add", "silu"] {
                    let g = rot_graph(512, 256, true, epi, false);
                    let d = dev_on(("cuda", arch), &g, fname, F32_FORM, c);
                    for m in [1u64, 4, 8, 16] {
                        let (p, ctx) = (low(&g, m, &d), format!("{arch} {fname} M={m} {epi}"));
                        let mma = only(&p, |s| s.rule == "trellis_mma", &ctx);
                        assert!(step_src(mma).0.ends_with("_pr") && has_pr(mma), "{ctx}");
                        check_unfused(&p, 0, &ctx);
                    }
                    for m in [32u64, 64] {
                        let (p, ctx) = (low(&g, m, &d), format!("{arch} {fname} M={m} {epi}"));
                        check_pre(&p, true, false, &ctx);
                        check_unfused(&p, 0, &ctx);
                    }
                }
            }
        }
        // ActDtype::Int8 must bypass a8_prep on PreRotated.
        let g = rot_graph(512, 256, true, "none", false);
        let mut d = dev_on(
            ("cuda", arch),
            &g,
            "trellis_k3_pmul1x_f16",
            F32_FORM,
            Compute::Bf16,
        );
        d.pins.act_dtypes.dense = ActDtype::Int8;
        let p = low(&g, 64, &d);
        assert!(!p.steps.iter().any(|s| s.kernel.name().contains("prep_a8")));
        check_pre(&p, true, false, &format!("{arch} int8"));
    }

    // ROCm gfx1151 decode, intermediate M=17, and prefill lowering.
    for fname in ["trellis_k4_pmcgx", "trellis_k3_pmul1x_f16", "trellis_k4"] {
        let g = rot_graph(512, 256, true, "none", false);
        let d = dev_on(("rocm", "gfx1151"), &g, fname, F32_FORM, Compute::Bf16);
        for m in [1u64, 4, 8, 16, 17] {
            let (p, ctx) = (low(&g, m, &d), format!("gfx1151 {fname} M={m}"));
            let mma = only(&p, |s| s.rule == "rocm_trellis_mma", &ctx);
            let e = step_src(mma).0;
            assert!(e.starts_with("rocm_dtr_") && e.ends_with("_pr") && has_pr(mma));
            if m == 17 {
                let want = match fname {
                    "trellis_k3_pmul1x_f16" => "rocm_dtr_gen2_pr",
                    "trellis_k4_pmcgx" => "rocm_dtr_k4_pmcgx_t2_pr",
                    _ => "rocm_dtr_k4_t2_pr",
                };
                assert_eq!(e, want, "{ctx}");
            }
            check_unfused(&p, 0, &ctx);
        }
        let (p, ctx) = (low(&g, 64, &d), format!("gfx1151 {fname} M=64"));
        check_pre(&p, false, false, &ctx);
        check_unfused(&p, 0, &ctx);
    }

    // Preceding BF16 intermediate exercises X_BF16 on decode and prefill.
    let g_bf = rot_graph(512, 256, true, "none", true);
    for (kind, arch) in [("cuda", "sm_120"), ("cuda", "sm_121"), ("rocm", "gfx1151")] {
        let cuda = kind == "cuda";
        let d = dev_on(
            (kind, arch),
            &g_bf,
            "trellis_k4_pmcgx",
            BF16_FORM,
            Compute::Bf16,
        );
        let rule = ["rocm_trellis_mma", "trellis_mma"][usize::from(cuda)];
        let (p4, c4) = (low(&g_bf, 4, &d), format!("{arch} bf16 M=4"));
        let mma = only(&p4, |s| s.rule == rule, &c4);
        assert!(step_src(mma).0.ends_with("_pr") && has_pr(mma));
        assert!(has_def(mma, "#define X_BF16 1"), "{c4}: no X_BF16");
        check_unfused(&p4, 1, &c4);
        let (p64, c64) = (low(&g_bf, 64, &d), format!("{arch} bf16 M=64"));
        check_pre(&p64, cuda, true, &c64);
        check_unfused(&p64, 1, &c64);
    }

    // Verify all three live-GPU plan shapes offline on presets.
    let f = named("trellis_k4_pmcgx").unwrap();
    for (bk, kind, arch) in [
        (Backend::Cuda, "cuda", "sm_121"),
        (Backend::Rocm, "rocm", "gfx1151"),
    ] {
        let (plat, cfg) = (Platform::preset(kind, arch).unwrap(), Settings::default());
        for &(lbl, m, k, n, split) in GPU_CASES {
            let g = rot_graph(k, n, true, "none", false);
            let _ = plan_pr_gpu(&g, f, &cfg, (bk, &plat), (lbl, m, split));
        }
    }
}

fn check_zero_width() {
    let (linked, cfg) = (rules(), cpu_cfg());
    let specs = [
        ("trellis_mma", "cuda", "sm_121", "trellis_k4_pmcgx"),
        ("rocm_trellis_mma", "rocm", "gfx1151", "trellis_k4_pmcgx"),
        ("cpu_trellis_a8", "", "", "trellis_k4_pmul1x_f16"),
        ("turned", "", "", "trellis_k4"),
    ];
    for &(k, n, want) in &[(0u64, 128u64, false), (512, 0, false), (512, 128, true)] {
        let g = rot_graph(k, n, true, "none", false);
        tessera_graph::verify(&g).unwrap();
        let sz = [(Rows, 1u64)];
        for &(rname, kind, arch, fname) in &specs {
            let rule = linked.iter().find(|r| r.name == rname).expect("rule");
            let d = if kind.is_empty() {
                Device::guess(&cfg).pinned(rot_pins(&g, named(fname).expect(fname), F32_FORM))
            } else {
                dev_on((kind, arch), &g, fname, F32_FORM, Compute::Bf16)
            };
            let mut tree = Tree::new(&g, 0, &sz, &d.stored_pins(&g, &sz), d.kept).unwrap();
            (tree.compute, tree.chip) = (d.compute, d.platform.arch.clone());
            (tree.group_bytes, tree.lanes) =
                (d.platform.limits.group_bytes, d.platform.limits.lanes);
            tree.knobs = d.knobs.for_plan(Some(1), &tree.chip);
            let got = rule.propose.at(&tree, tree.outputs[0].0);
            assert_eq!(
                got.is_some_and(|v| !v.is_empty()),
                want,
                "{rname} ({k}, {n})"
            );
        }
    }
}

/// Checks negative guards against false `PreRotated` matches or fusions.
pub fn check_pr_guards() {
    check_zero_width();
    let f = "trellis_k4_pmcgx";

    // Standard Rotated never emits _pr or DTR_PRE_ROT.
    let g_rot = rot_graph(512, 256, false, "none", false);
    for ka in [("cuda", "sm_121"), ("rocm", "gfx1151")] {
        let d = dev_on(ka, &g_rot, f, BF16_FORM, Compute::Bf16);
        for m in [4u64, 64] {
            check_no_pr(&low(&g_rot, m, &d));
        }
    }

    // Non-1D Mul(silu(gate), up) must not match PreRotated.
    let (mut g, ins) = init_step(&[512, 512]);
    let (tk, tn) = (row_ty(512), row_ty(256));
    let w = push_weight(&mut g, "w", mat_ty(256, 512));
    let svh = push_weight(&mut g, "svh", vec_ty(256));
    let act = push_stage(&mut g, Stage::Act(Act::Silu), vec![ins[0]], tk.clone());
    let mul = push_stage(&mut g, Stage::Mul, vec![act, ins[1]], tk);
    let mm = push_op(&mut g, Op::Matmul, vec![mul, w], tn.clone());
    let wh = push_stage(&mut g, Stage::Hadamard { block: ROT }, vec![mm], tn.clone());
    let out = push_stage(&mut g, Stage::Mul, vec![wh, svh], tn);
    let g_2d = finish_step(g, out);
    let d = dev_on(("cuda", "sm_121"), &g_2d, f, BF16_FORM, Compute::Bf16);
    for rows in [4u64, 64] {
        check_no_pr(&low(&g_2d, rows, &d));
    }

    // PreRotated must not falsely fuse input-WHT prep kernels.
    let (mut g, ins) = init_step(&[512]);
    let (tk, tn) = (row_ty(512), row_ty(256));
    let nw = push_weight(&mut g, "nw", vec_ty(512));
    let h = push_stage(
        &mut g,
        Stage::RmsNorm { eps: 1e-5 },
        vec![ins[0], nw],
        tk.clone(),
    );
    let mk = |g: &mut Graph, pfx: &str| {
        let p = |l: &str| vec![PathSeg::Field(pfx.into()), PathSeg::Field(l.into())];
        let w = push_field(g, p("w"), mat_ty(256, 512));
        let suh = push_field(g, p("suh"), vec_ty(512));
        let svh = push_field(g, p("svh"), vec_ty(256));
        let sc = push_stage(g, Stage::Mul, vec![h, suh], tk.clone());
        let mm = push_op(g, Op::Matmul, vec![sc, w], tn.clone());
        let wh = push_stage(g, Stage::Hadamard { block: ROT }, vec![mm], tn.clone());
        push_stage(g, Stage::Mul, vec![wh, svh], tn.clone())
    };
    let a = mk(&mut g, "a");
    let b = mk(&mut g, "b");
    let sum = push_stage(&mut g, Stage::Add, vec![a, b], tn);
    let g_pair = finish_step(g, sum);
    let bad: Vec<_> = BAD_FUSES.split_whitespace().collect();
    for ka in [("cuda", "sm_121"), ("rocm", "gfx1151")] {
        let d = dev_on(ka, &g_pair, f, BF16_FORM, Compute::Bf16);
        for rows in [4u64, 64] {
            for s in &low(&g_pair, rows, &d).steps {
                let k = s.kernel.name();
                let ok = bad.iter().all(|b| !k.contains(b) && s.rule != *b);
                assert!(ok, "{} R={rows}: {k}", ka.1);
            }
        }
    }
}

struct PrCase(Tensor, Weight, Vec<Tensor>, Vec<f32>, Vec<f32>);

fn pr_fixture(
    gs: (&Graph, &Graph),
    m: u64,
    form: &'static dyn Load,
    pk: Option<Vec<u8>>,
    seeds: [u64; 2],
) -> PrCase {
    let ty = &gs.0.entries[0].inputs[0].ty;
    let x = tessera_testkit::fill(gs.0, ty, &[(Rows, m)], &mut Noise(seeds[0])).unwrap();
    let mut ws = tessera_testkit::weights(gs.0, &mut Noise(seeds[1]));
    let w0 = match pk {
        Some(b) => {
            ws[0] = Tensor::f32(ws[0].shape.clone(), form.unpack_all(&b));
            Weight::Packed(form, b)
        }
        None => Weight::Floats(ws[0].clone()),
    };
    let ev = |g| {
        run(g, &ws, 0, std::slice::from_ref(&x)).unwrap()[0]
            .floats()
            .unwrap()
            .to_vec()
    };
    let (pre, rot) = (ev(gs.0), ev(gs.1));
    PrCase(x, w0, ws, pre, rot)
}

fn run_linear(mut r: Box<dyn tessera_run::Run>, c: &PrCase) -> Vec<f32> {
    r.load_weight(0, &c.1).unwrap();
    r.load_weight(1, &Weight::Floats(c.2[1].clone())).unwrap();
    r.load_weight(2, &Weight::Floats(c.2[2].clone())).unwrap();
    r.run(&[c.0.view()]).unwrap()[0].floats().unwrap().to_vec()
}

fn cpu_runners(plan: Plan, cfg: &Settings) -> [Box<dyn tessera_run::Run>; 2] {
    [
        tessera_run::open(plan.clone(), cfg).unwrap(),
        tessera_run_device::testing::lockstep(plan, cfg).unwrap(),
    ]
}

/// Checks live CPU `cpu_trellis_a8` parity on `PreRotated`.
pub fn check_pr_a8() {
    let cfg = cpu_cfg();
    let (g_pre, g_rot) = (
        rot_graph(256, 256, true, "none", false),
        rot_graph(256, 256, false, "none", false),
    );
    let forms = [
        ("trellis_k4_pmul1x_f16", 16),
        ("trellis_k3_pmul1x_f16", 12),
        ("trellis_k2_pmul1x_f16", 8),
    ];
    for (ci, (fname, k4)) in forms.into_iter().enumerate() {
        let form = named(fname).expect(fname);
        let d = Device::guess(&cfg).pinned(rot_pins(&g_pre, form, F32_FORM));
        for side in [0u32, 2] {
            for m in [1u64, 7, 19] {
                let i = (ci * 6 + usize::from(side == 2) * 3 + m as usize) as u64;
                let pk = pack_trellis(256, 256, k4, side, 100 + i);
                let fx = pr_fixture((&g_pre, &g_rot), m, form, Some(pk), [41, 77 + i]);
                let plan = low(&g_pre, m, &d);
                assert!(plan.steps.iter().any(|s| s.rule == "cpu_trellis_a8"));
                let lbl = format!("{fname} side={side} M={m}");
                for r in cpu_runners(plan, &cfg) {
                    check_pr_out(&lbl, &run_linear(r, &fx), &fx.3, &fx.4);
                }
            }
        }
    }
}

/// Checks live CPU portable `turned` parity on `PreRotated`.
pub fn check_pr_turned() {
    let cfg = cpu_cfg();
    let (g_pre, g_rot) = (
        rot_graph(512, 128, true, "none", false),
        rot_graph(512, 128, false, "none", false),
    );
    for (fname, is_k4) in [("trellis_k4", true), ("f32", false)] {
        let form = named(fname).expect(fname);
        let rec = Recipe {
            pins: rot_pins(&g_pre, form, F32_FORM),
            favor: Some("turned".into()),
            require_favored: true,
            ..Recipe::default()
        };
        let d = Device::guess(&cfg).with(&rec);
        for m in [1u64, 4, 8] {
            let pk = is_k4.then(|| pack_trellis(128, 512, 16, 0, 200 + m));
            let fx = pr_fixture((&g_pre, &g_rot), m, form, pk, [55 + m, 88 + m]);
            let plan = low(&g_pre, m, &d);
            assert!(plan.steps.iter().any(|s| s.rule == "turned"));
            for r in cpu_runners(plan, &cfg) {
                let got = run_linear(r, &fx);
                let diff = max_abs_diff(&got, &fx.3);
                assert!(diff < 1e-4, "{fname} M={m}: diff={diff}");
                let (rc, rd) = (cosine_f32(&got, &fx.4), max_abs_diff(&got, &fx.4));
                assert!(rc < 0.8 || rd > 0.1, "{fname} M={m}: matches Rotated");
            }
        }
    }
}

fn probe_gpu(settings: &Settings, backend: Backend) -> Option<Platform> {
    let g = rot_graph(128, 128, true, "none", false);
    let plan = low(&g, 1, &Device::guess(settings));
    let keys = "CUDA_ERROR_NO_DEVICE|hipErrorNoDevice|0 visible CUDA|0 visible HIP";
    match tessera_run::open(plan, settings) {
        Ok(r) => Some(r.platform()),
        Err(e) if keys.split('|').any(|s| e.to_string().contains(s)) && !gpu_required(backend) => {
            None
        }
        Err(e) => panic!("open {backend} probe failed: {e}"),
    }
}

fn plan_pr_gpu(
    g_pre: &Graph,
    form: &'static dyn Load,
    settings: &Settings,
    (backend, plat): (Backend, &Platform),
    (label, m, want_split): (&str, u64, bool),
) -> Plan {
    let cuda = backend == Backend::Cuda;
    let compute = if cuda && label == "prefill" {
        Compute::Exact
    } else {
        Compute::Bf16
    };
    let mut d = Device::guess(settings)
        .on(plat.clone())
        .pinned(rot_pins(g_pre, form, F32_FORM))
        .with_compute(compute);
    if label == "dec_nonsplit" {
        let k = ["rocm_trellis_mma:split_cap=1", "trellis_turned:splits=1"][usize::from(cuda)];
        d.knobs.parse(k).unwrap();
    }
    let (plan, ctx) = (low(g_pre, m, &d), format!("{backend} {label}"));
    if label == "prefill" {
        check_pre(&plan, cuda, false, &ctx);
    } else {
        let rule = ["rocm_trellis_mma", "trellis_mma"][usize::from(cuda)];
        let mma = only(&plan, |s| s.rule == rule, &ctx);
        let e = step_src(mma).0;
        let is_split = e.ends_with("s_pr") && mma.also.len() >= 2;
        assert!(
            e.ends_with("_pr") && has_pr(mma) && is_split == want_split,
            "{ctx}: {e}"
        );
    }
    check_unfused(&plan, 0, &ctx);
    plan
}

/// Checks live CUDA and ROCm numerical parity for `PreRotated` trellis.
pub fn check_pr_gpu() {
    let form = named("trellis_k4_pmcgx").unwrap();
    for settings in tessera_run_device::testing::runs() {
        let Some(bk) = settings
            .gpu()
            .filter(|b| matches!(b, Backend::Cuda | Backend::Rocm))
        else {
            continue;
        };
        let Some(plat) = probe_gpu(&settings, bk) else {
            continue;
        };
        if (bk == Backend::Rocm && plat.lower().tile().is_none())
            || (bk == Backend::Cuda && plat.fp16_tile().is_none())
        {
            continue;
        }
        for (ci, &(lbl, m, k, n, split)) in GPU_CASES.iter().enumerate() {
            let g_pre = rot_graph(k, n, true, "none", false);
            let g_rot = rot_graph(k, n, false, "none", false);
            let plan = plan_pr_gpu(&g_pre, form, &settings, (bk, &plat), (lbl, m, split));
            let pk = pack_trellis(n as usize, k as usize, 16, 0, 500 + ci as u64);
            let fx = pr_fixture(
                (&g_pre, &g_rot),
                m,
                form,
                Some(pk),
                [400 + ci as u64, 300 + ci as u64],
            );
            let got = run_linear(tessera_run::open(plan, &settings).unwrap(), &fx);
            check_pr_out(&format!("{bk} {lbl}"), &got, &fx.3, &fx.4);
        }
    }
}

/// Checks live CUDA k3 pmul1x_f16 small-M decode and TMA parity.
pub fn check_k3_small_m() {
    use super::trellis::{
        assert_close, assert_entries, bf16_dev, first_out, live_cuda, low, make_dense_weight,
        ref_matmul,
    };
    use tessera_graph::{DType, Dim, DimName::Rows, Op};
    use tessera_interp::Tensor;
    use tessera_lower::{Compute, Device, Pick, Pins, Settings, form::BF16_FORM, form::Weight};
    use tessera_mem::trellis::{Codebook::Pmul1xF16 as Cb, INPUT_SIDE};
    use tessera_testkit::{
        Noise, cosine_f32,
        graphs::{linear, turned},
        max_abs_diff, x_pair,
    };

    let Some((tgt, plat)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0x3B06_F163);
    let eqb = |a: &[f32], b: &[f32]| {
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
    };
    let rent = |m| match m {
        0..=8 => (8, "dtr_k2_gen1"),
        9..=16 => (16, "dtr_k2_gen2"),
        _ => (32, "dtr_k2_gen4"),
    };
    let cases: [(usize, &[usize], &[u64]); 4] = [
        (128, &[1, 8, 16, 17, 24, 25, 32], &[1]),
        (256, &[1, 17, 24, 32], &[1, 2]),
        (384, &[17, 24, 32], &[1]),
        (1024, &[1, 8, 9, 16, 17, 24, 25, 32, 40], &[1, 2]),
    ];
    for (k, ms, splits) in cases {
        let g = linear(&[Dim::bounded(Rows, 64)], k as u64, 256);
        let (ld, wf, w) = make_dense_weight([k, 256], 6, Cb, 1, || rng.word() as u8);
        let go = |gr, m: usize, pins: Pins, ks: &[(&str, u64)], e: Option<&str>, x: &Tensor| {
            let p = low(gr, m as u64, &bf16_dev(&plat, pins, ks));
            if let Some(en) = e {
                assert_entries(en, &p, &[en]);
            }
            let mut r = tessera_run::open(p, &tgt).unwrap();
            r.load_weight(0, &w).unwrap();
            first_out(&mut *r, std::slice::from_ref(x))
        };
        for &m in ms {
            let xv: Vec<f32> = (0..m * k).map(|_| rng.draw() * 0.5).collect();
            let want = ref_matmul(&xv, &wf, [m, k, 256]);
            let (xt, (tr, ent)) = (Tensor::f32(vec![m, k], xv), rent(m));
            for &s in splits {
                let mut ks = [
                    ("trellis_mma:prefill_min_rows", 64),
                    ("trellis_mma:tile_rows", tr),
                    ("trellis_mma:splits", s),
                    ("trellis_mma:dec_tma", 0),
                ];
                let p0 = Pins::default().pin("w", ld);
                let off = go(&g, m, p0.clone(), &ks, Some(ent), &xt);
                ks[3].1 = 1;
                assert_close(&format!("k3 {k}/{m}/{s}"), &off, &want, (1e-1, 0.9999));
                eqb(&off, &go(&g, m, p0, &ks, Some(ent), &xt));
            }
        }
        if k == 1024 {
            let mut gb = linear(&[Dim::bounded(Rows, 64)], 1024, 256);
            gb.entries[0]
                .inputs
                .iter_mut()
                .for_each(|p| p.ty.dtype = DType::Bf16);
            for n in &mut gb.nodes {
                if matches!(n.op, Op::Input { entry: 0, .. }) {
                    n.ty.dtype = DType::Bf16;
                }
            }
            let mut p0 = Pins::default().pin("w", ld);
            (p0.activations, p0.outputs) = (BF16_FORM, BF16_FORM);
            for (m, tr) in [(16, 16), (24, 32), (32, 32)] {
                let (xr, xg) = x_pair(m, 1024, true, &mut rng);
                let want = ref_matmul(xr.floats().unwrap(), &wf, [m, 1024, 256]);
                let mut ks = [
                    ("trellis_mma:prefill_min_rows", 64),
                    ("trellis_mma:tile_rows", tr),
                    ("trellis_mma:dec_tma", 0),
                ];
                let off = go(&gb, m, p0.clone(), &ks, None, &xg);
                ks[2].1 = 1;
                assert_close(&format!("bf16 {m}"), &off, &want, (2e-1, 0.9995));
                eqb(&off, &go(&gb, m, p0.clone(), &ks, None, &xg));
            }
        }
    }
    let nat = Settings {
        backend: Pick::Cpu,
        ..tessera_run_device::testing::host()
    };
    let tg = turned(&[Dim::bounded(Rows, 64)]);
    let sg = |n, r: &mut Noise| {
        let v = (0..n)
            .map(|_| if r.word() & 1 == 0 { 1.0 } else { -1.0 })
            .collect();
        Weight::Floats(Tensor::f32(vec![n], v))
    };
    let (lr, _, wr) = make_dense_weight([512, 128], 6, Cb, INPUT_SIDE, || rng.word() as u8);
    let ws = [sg(512, &mut rng), wr, sg(128, &mut rng)];
    let ev = |dev: &Device, cfg: &Settings, m: usize, x: &Tensor| {
        let mut r = tessera_run::open(low(&tg, m as u64, dev), cfg).unwrap();
        for (i, w) in (0u32..).zip(&ws) {
            r.load_weight(i, w).unwrap();
        }
        first_out(&mut *r, std::slice::from_ref(x))
    };
    for m in [1, 8, 16, 17, 24, 25, 32] {
        let x = Tensor::f32(vec![m, 512], (0..m * 512).map(|_| rng.draw()).collect());
        let p0 = Pins::default().pin("w", lr);
        let dn = Device::guess(&nat)
            .with_compute(Compute::Bf16)
            .pinned(p0.clone());
        let want = ev(&dn, &nat, m, &x);
        let mut ks = [
            ("trellis_turned:prefill_min_rows", 33),
            ("trellis_turned:tile_rows", rent(m).0),
            ("trellis_turned:dec_tma", 0),
        ];
        let off = ev(&bf16_dev(&plat, p0.clone(), &ks), &tgt, m, &x);
        ks[2].1 = 1;
        let top = want.iter().fold(0f32, |a, v| a.max(v.abs()));
        assert!(max_abs_diff(&off, &want) / top < 4e-3 && cosine_f32(&off, &want) > 0.99999);
        eqb(&off, &ev(&bf16_dev(&plat, p0, &ks), &tgt, m, &x));
    }
}
