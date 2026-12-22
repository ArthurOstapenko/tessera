//! Each rule's plans, and its launches against the CPU interpreter.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_tree_attn as _;

use tessera_graph::DimName::{Context, HeadDim, Heads, Hidden, Rows, Seqs};
use tessera_graph::Stage;
use tessera_graph::{DType, Dim, DimName, Graph, NodeId, TensorType, cut, verify};
use tessera_interp::{Tensor, run};
use tessera_lower::{
    Cache, Device, Error, Lanes, Limits, Pins, Plan, Platform, Settings, T, Term, Tree,
    Unsupported, View, Wants, lower, rules,
};
use tessera_rule_cases::testing::{cuda_gpu, names, parity, rule_step};
use tessera_run::open;
use tessera_run_device::testing::{host, lockstep, runs};
use tessera_testkit::graphs::{self, floats, ids, unary};
use tessera_testkit::{Noise, fill, max_abs_diff};
use tessera_trace::{Act, EntryKind, Model, Norm, Pairs, Role, Vector, Weights, declare};

mod common;
use common::guessed;

const SIZES: [(DimName, u64); 3] = [(Seqs, 2), (Rows, 3), (Context, 5)];

/// The bounds every shared graph here is built with.
fn dims() -> Vec<Dim> {
    vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 8),
        Dim::bounded(Context, 16),
    ]
}

/// Entry 0 against the interpreter. Returns the largest difference.
fn gap(g: &Graph, inputs: &[Tensor], device: &Device, settings: &Settings) -> f32 {
    let want = run(g, &[], 0, inputs).unwrap();
    let plan = || lower(g, 0, &SIZES, device).unwrap();
    let mut runners = vec![open(plan(), settings).unwrap()];
    // The host also runs each tree in lockstep.
    if settings.gpu().is_none() {
        runners.push(lockstep(plan(), settings).unwrap());
    }
    let feeds: Vec<View> = inputs.iter().map(Tensor::view).collect();
    let mut worst = 0.0f32;
    for runner in &mut runners {
        let got = runner.run(&feeds).unwrap().remove(0);
        worst = worst.max(match want[0].dtype() {
            // Indices must match exactly.
            DType::U32 if got.indices().unwrap() == want[0].indices().unwrap() => 0.0,
            DType::U32 => f32::INFINITY,
            _ => max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap()),
        });
    }
    worst
}

/// A norm weight and bias.
#[derive(Weights)]
struct LnW {
    #[shape(Hidden)]
    w: Norm,
    #[shape(Hidden)]
    b: Vector,
}

fn port(role: Role, ty: TensorType) -> tessera_trace::Port {
    tessera_trace::Port { role, ty }
}

/// The rules this crate registers.
fn ours() -> Vec<&'static tessera_lower::Rule> {
    let ours = rules().into_iter();
    let crates = ["tessera_kernels::", "tessera_views::"];
    ours.filter(|r| crates.iter().any(|c| r.module.starts_with(c)))
        .collect()
}

/// Residual add, center, RMS norm, bias. `join` adds the sum.
fn add_ln(lead: &[Dim], width: u64, port: tessera_trace::Port, join: bool) -> Graph {
    let m = Model::new([lead, &[Dim::fixed(Hidden, width)]].concat());
    let lw: LnW = declare(&m);
    let [a, b] = m.entry(EntryKind::Forward, [port.clone(), port]);
    let sum = a.add(&b);
    let ln = sum.center().rms_norm(&lw.w, 1e-6).add_vector(&lw.b);
    match join {
        true => m.finish([(Role::Logits, &ln.add(&sum))]),
        false => m.finish([(Role::Logits, &ln), (Role::Logits, &sum)]),
    }
}

/// Every rule's launches under `settings`. Returns the rules used.
fn rules_match(settings: &Settings) -> Vec<&'static str> {
    let d = dims();
    let ln = |w| add_ln(&d, w, floats([Seqs, Rows, Hidden]), true);
    // Rows of 600: more entries than threads for the argmax.
    let graphs = [
        graphs::rows(&d, 32),
        graphs::rows(&d, 600),
        graphs::attention(&d, [2, 2, 16]),
        graphs::rotation(&d),
        graphs::partial_rope(&d, 32),
        graphs::table(&d, 32, 16),
        graphs::neighbours(&d, [6, 9, 16]),
        graphs::picks(&d, 16),
        graphs::indexed(&d, [2, 16, 2]),
        graphs::indexed_rows(&d, [2, 16, 2]),
        graphs::residual_norm(&d, 32),
        graphs::residual_norm(&d, 600),
        graphs::pair_rms(&d, 32),
        graphs::pair_rms(&d, 600),
        clipped(),
        ln(32),
        ln(1024),
    ];
    let ours = ours();
    let mut used: Vec<&str> = Vec::new();
    for (g, rule) in graphs.iter().flat_map(|g| ours.iter().map(move |r| (g, r))) {
        let mut noise = Noise(7);
        let device = Device::guess(settings).favoring(rule.name);
        let plan = lower(g, 0, &SIZES, &device).unwrap();
        let mut seen: Vec<&[NodeId]> = Vec::new();
        for step in &plan.steps {
            used.extend((step.rule == rule.name).then_some(rule.name));
            if seen.contains(&&step.covers[..]) {
                continue;
            }
            seen.push(&step.covers);
            // The nodes one rule covered, as their own graph.
            let sub = cut(g, &step.covers);
            verify(&sub).unwrap();
            let ports = &sub.entries[0].inputs;
            let inputs: Vec<Tensor> = ports
                .iter()
                .map(|p| fill(&sub, &p.ty, &SIZES, &mut noise).unwrap())
                .collect();
            let off = gap(&sub, &inputs, &device, settings);
            assert!(off < 1e-4, "{:?} is off by {off:e}", step.kernel);
        }
    }
    used
}

#[test]
fn rules_match_cpu() {
    for settings in runs() {
        let used = rules_match(&settings);
        // A new rule needs a graph in `testkit::graphs`.
        for rule in ours() {
            let name = rule.name;
            assert!(used.contains(&name), "{name} is never exercised");
        }
    }
}

/// Rows clipped to length 1, then scaled by position.
fn clipped() -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 8),
        Dim::fixed(HeadDim, 16),
    ]);
    let ports = [floats([Seqs, Rows, HeadDim]), ids([Seqs, Rows])];
    let [x, at] = m.entry(EntryKind::Forward, ports);
    let out = x.l2_clip(1.0, 1e-3).log_scale(&at, 4.0, 0.5);
    m.finish([(Role::Logits, &out)])
}

#[test]
fn clip_scale_match() {
    // Row lengths 0 to 2.5. Positions straddle 4.
    let x: Vec<f32> = (0..96)
        .map(|i| (i / 16) as f32 * if i % 2 == 0 { 0.125 } else { -0.125 })
        .collect();
    let inputs = [
        Tensor::f32(vec![2, 3, 16], x),
        Tensor::u32(vec![2, 3], vec![0, 1, 3, 4, 9, 100]),
    ];
    let g = clipped();
    let want = run(&g, &[], 0, &inputs).unwrap();
    let tau = 1.0 + 0.5 * (101f32 / 4.0).ln();
    let last = want[0].floats().unwrap()[95];
    assert!((last + tau / (2.5 + 1e-3) * 0.625).abs() < 1e-6, "{last}");
    for settings in runs() {
        let off = gap(&g, &inputs, &Device::guess(&settings), &settings);
        assert!(off < 1e-6, "off by {off:e}");
    }
}

/// Two rotations by one set of positions, then a map.
fn rotations() -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 8),
        Dim::fixed(Heads, 2),
        Dim::fixed(HeadDim, 16),
    ]);
    let port = || floats([Seqs, Rows, Heads, HeadDim]);
    let [x, y, at] = m.entry(EntryKind::Forward, [port(), port(), ids([Seqs, Rows])]);
    let turn = |t: &tessera_trace::Tensor| t.rope(&at, 1e4, Pairs::Halves);
    m.finish([(Role::Logits, &turn(&x).add(&turn(&y)).act(Act::Silu))])
}

fn count(plan: &Plan, kernel: &str) -> usize {
    let named = |s: &&tessera_lower::Step| s.kernel.name() == kernel;
    plan.steps.iter().filter(named).count()
}

#[test]
fn rotations_share_angles() {
    let g = rotations();
    let plain = lower(&g, 0, &SIZES, &Device::guess(&host())).unwrap();
    assert_eq!((count(&plain, "angles"), count(&plain, "rope")), (1, 2));
    // Rope has no competing rule, so favoring it changes nothing.
    let favored = Device::guess(&host()).favoring("rope");
    let skewed = plain != lower(&g, 0, &SIZES, &favored).unwrap();
    assert!(!skewed, "a favored rule skewed its readers' choice");
}

#[test]
fn trips_are_counted() {
    // Walking a row opens a line every sixteen floats.
    let norm = tessera_kernels::RmsNorm {
        rows: 4,
        width: 64,
        eps: 1e-5,
        weighted: true,
        w_form: tessera_lower::form::F32_FORM,
    };
    let trip = tessera_lower::Kernel::load(&norm, 64).unwrap().trip;
    assert_eq!((trip.loads, trip.stores), (3.0, 1.0));
    assert!((trip.fresh - 1.0 / 16.0).abs() < 1e-9, "{trip:?}");
    assert_eq!(trip.special, 0.0, "the root lies outside the loops");
}

#[test]
fn limits_bar_kernels() {
    let g = graphs::rows(&dims(), 32);
    let guess = Device::guess(&host()).favoring("lane_norm");
    assert!(names(&lower(&g, 0, &SIZES, &guess).unwrap()).contains(&"lane_norm"));
    // A 64-lane device gets the kernel built for 64 lanes.
    let wide = Limits {
        lanes: 64,
        ..Limits::assumed()
    };
    let wide = guess.on(Platform::assumed(wide));
    let plan = lower(&g, 0, &SIZES, &wide).unwrap();
    let norm = plan.steps.iter().find(|s| s.kernel.name() == "lane_norm");
    assert_eq!(norm.unwrap().kernel.needs().lanes, Lanes::Exactly(64));
    // An uncalibrated GPU picks lane_norm on wide rows.
    let wide_rows = graphs::rows(&dims(), 600);
    let plan = lower(&wide_rows, 0, &SIZES, &Device::default().on(cuda_gpu(""))).unwrap();
    assert!(names(&plan).contains(&"lane_norm"));
}

#[test]
fn stage_rules() {
    let rules = rules();
    for s in tessera_graph::STAGES {
        if let tessera_graph::Lower::Kernel(name) = s.facts().lower {
            assert!(rules.iter().any(|r| r.name == name), "no rule {name}");
        }
    }
}

#[test]
fn kernel_launch_knobs() {
    let mut knobs = tessera_lower::Knobs::default();
    for spec in ["warps=4", "block_rows=64", "ahead=2"] {
        knobs.parse(&format!("lane_norm:{spec}")).unwrap();
    }
    knobs.parse("softmax:threads=64").unwrap();
    let wide = graphs::rows(&dims(), 600);
    let lowered = |knobs: &tessera_lower::Knobs, favor: Option<&str>| {
        let mut dev = Device::default().on(cuda_gpu("sm_90"));
        if let Some(rule) = favor {
            dev = dev.favoring(rule);
        }
        dev.knobs = knobs.clone();
        lower(&wide, 0, &SIZES, &dev).unwrap()
    };
    let tuned = lowered(&knobs, None);
    let norm = |p: &Plan| rule_step(p, "lane_norm", None).kernel.identity();
    assert_ne!(norm(&lowered(&Default::default(), None)), norm(&tuned));
    let grid = |s: &tessera_lower::Step| match s.launches()[0].shape {
        tessera_lower::Shape::Grid { threads, .. } => threads,
        shape => panic!("{shape:?} is not a grid"),
    };
    assert_eq!(grid(rule_step(&tuned, "lane_norm", None)), 128);
    let soft = lowered(&knobs, Some("softmax"));
    assert_eq!(grid(rule_step(&soft, "softmax", Some("softmax"))), 64);
}

/// Exact GELU and 2D/3D M-RoPE match the interpreter.
#[test]
fn gelu_and_mrope() {
    use tessera_graph::Shape;
    let mut noise = Noise(19);
    let cases = [
        (72u64, 2u64, 10_000.0f32, [18u32, 18, 0], false),
        (128u64, 3u64, 5_000_000.0f32, [24u32, 20, 20], true),
    ];
    for (width, axes, theta, sections, interleaved) in cases {
        #[derive(Weights)]
        struct QkW {
            #[shape(HeadDim)]
            w: Norm,
        }
        let m = Model::new(vec![
            Dim::bounded(Rows, 8),
            Dim::fixed(Heads, 2),
            Dim::fixed(HeadDim, width),
        ]);
        let qw: QkW = declare(&m);
        let xport = port(
            Role::Tokens,
            TensorType::new([Rows, Heads, HeadDim], DType::F32),
        );
        let cport_ty = TensorType::new(Shape(vec![Rows.into(), axes.into()]), DType::U32);
        let cport = port(Role::Positions, cport_ty);
        let [x, coords] = m.entry(EntryKind::Forward, [xport, cport]);
        let out =
            x.act(Act::Gelu)
                .rms_norm(&qw.w, 1e-6)
                .mrope(&coords, theta, sections, interleaved);
        let g = m.finish([(Role::Logits, &out)]);
        let rows = 5usize;
        let x_val = noise.tensor(vec![rows, 2, width as usize]);
        let c_val = Tensor::u32(
            vec![rows, axes as usize],
            (0..rows * axes as usize)
                .map(|i| (i * 3 % 17) as u32)
                .collect(),
        );
        let w_val = Tensor::f32(
            vec![width as usize],
            (0..width as usize).map(|_| 0.5 + noise.draw()).collect(),
        );
        let want_norm = if width == 128 {
            "norm_rope4"
        } else {
            "norm_rope"
        };
        let label = format!("w={width} interleaved={interleaved}");
        parity(&g, &[w_val], &[x_val, c_val], 1e-4, &label, |settings| {
            let plan = guessed(&g, &[(Rows, rows as u64)], settings);
            let ns = names(&plan);
            assert!(ns.contains(&want_norm), "expected {want_norm} in {ns:?}");
            plan
        });
    }
}

/// A scaled RMS norm fuses into norm-rope. `fused_norm` stays scale-blind.
#[test]
fn scaled_norm_rope() {
    let rows = 5usize;
    let at_t = Tensor::u32(vec![rows], (0..rows).map(|i| (i * 7 + 3) as u32).collect());
    let build = |scale| {
        let m = Model::new(vec![
            Dim::bounded(Rows, 8),
            Dim::fixed(Heads, 2),
            Dim::fixed(HeadDim, 128),
        ]);
        let [x, at] = m.entry(
            EntryKind::Forward,
            [floats([Rows, Heads, HeadDim]), ids([Rows])],
        );
        let out = x.rms(1e-6).scale(scale).rope(&at, 1e4, Pairs::Halves);
        m.finish([(Role::Logits, &out)])
    };
    let g1 = build(3.87);
    let p = Pins::default();
    let tree = Tree::new(&g1, 0, &[(Rows, 5)], &p, &tessera_lower::kept::Dense).unwrap();
    let scaled = (0..tree.len() as u32)
        .map(T)
        .find(|&t| matches!(tree.node(t).term, Term::Stage(Stage::Scale(_))))
        .expect("a scale node");
    assert!(tessera_kernels::rope::fused_norm(&tree, scaled, 128).is_none());
    let mut noise = Noise(23);
    let cases = [
        (g1, noise.tensor(vec![rows, 2, 128]), false),
        (
            build(1e36),
            Tensor::f32(vec![rows, 2, 128], vec![1e-4; rows * 2 * 128]),
            true,
        ),
    ];
    for (g, x, rel) in cases {
        let inputs = [x, at_t.clone()];
        let want = run(&g, &[], 0, &inputs).unwrap();
        let out = want[0].floats().unwrap();
        let peak = out.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let norm = if rel { peak.max(1e-30) } else { 1.0 };
        parity(&g, &[], &inputs, 1e-4 * norm, "scaled", |settings| {
            let plan = guessed(&g, &[(Rows, rows as u64)], settings);
            let ns = names(&plan);
            assert!(
                ns.contains(&"rms_rope4") || ns.contains(&"rms_rope"),
                "{ns:?}"
            );
            assert!(plan.steps.iter().any(|s| s.kernel.entry().contains("_v2")));
            plan
        });
    }
}

/// Fused layer norm and wide-row block norm match the interpreter.
#[test]
fn fused_layer_norm() {
    let lead = [Dim::bounded(Rows, 4096)];
    let g = add_ln(&lead, 1152, floats([Rows, Hidden]), false);
    let mut noise = Noise(29);
    let rows = 3usize;
    let width = 1152usize;
    let a_val = noise.tensor(vec![rows, width]);
    let b_val = noise.tensor(vec![rows, width]);
    let w_val = Tensor::f32(
        vec![width],
        (0..width).map(|_| 0.5 + noise.draw()).collect(),
    );
    let bias_val = noise.tensor(vec![width]);
    let (ws, ins) = ([w_val, bias_val], [a_val, b_val]);
    parity(&g, &ws, &ins, 1e-4, "ln", |settings| {
        let plan = guessed(&g, &[(Rows, rows as u64)], settings);
        assert_eq!(names(&plan), ["block_add_ln_bsave"]);
        plan
    });
    // Wide rows above 2048 still stay in single-pass block mode.
    let big = lower(&g, 0, &[(Rows, 4096)], &Device::default().on(cuda_gpu(""))).unwrap();
    assert_eq!(names(&big), ["block_add_ln_bsave"]);
}

/// Fused slice-rope, sliced norm-rope and biased ln match.
#[test]
fn fused_slice_ln() {
    use tessera_trace::{DimExpr, Shape};
    #[derive(Weights)]
    struct W {
        #[shape(Hidden)]
        ib: Vector,
        #[shape(Hidden)]
        nw: Norm,
        #[shape(Hidden)]
        nb: Vector,
        #[shape(HeadDim)]
        kn: Norm,
    }
    let qkv_dim = DimName::named("Qkv");
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Hidden, 144),
        Dim::fixed(Heads, 2),
        Dim::fixed(HeadDim, 72),
        Dim::fixed(qkv_dim, 432),
    ]);
    let w: W = declare(&m);
    let [qkv, rot, res, raw] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Tokens, TensorType::new([Rows, qkv_dim], DType::F32)),
            port(
                Role::Positions,
                TensorType::new(Shape(vec![Rows.into(), 2u64.into()]), DType::U32),
            ),
            floats([Rows, Hidden]),
            floats([Rows, Hidden]),
        ],
    );
    let q = qkv
        .slice(1, 144u64, DimExpr::Dim(Hidden))
        .reshape(vec![Rows.into(), Heads.into(), HeadDim.into()])
        .mrope(&rot, 10_000.0, [18, 18, 0], false)
        .reshape(vec![Rows.into(), Hidden.into()]);
    // Normed K slice at an odd column offset.
    let k = qkv
        .slice(1, 287u64, DimExpr::Dim(Hidden))
        .reshape(vec![Rows.into(), Heads.into(), HeadDim.into()])
        .rms_norm(&w.kn, 1e-6)
        .mrope(&rot, 10_000.0, [18, 18, 0], false);
    let sum = res.add(&raw.add_vector(&w.ib));
    let ln = sum.center().rms_norm(&w.nw, 1e-6).add_vector(&w.nb);
    let g = m.finish([
        (Role::Logits, &q),
        (Role::Logits, &k),
        (Role::Logits, &ln),
        (Role::Logits, &sum),
    ]);
    let mut noise = Noise(41);
    let rows = 5usize;
    let qkv_v = noise.tensor(vec![rows, 432]);
    let rot_v = Tensor::u32(
        vec![rows, 2],
        (0..rows * 2).map(|i| (i % 7) as u32).collect(),
    );
    let res_v = noise.tensor(vec![rows, 144]);
    let raw_v = noise.tensor(vec![rows, 144]);
    let ws = [
        noise.tensor(vec![144]),
        Tensor::f32(vec![144], (0..144).map(|_| 0.5 + noise.draw()).collect()),
        noise.tensor(vec![144]),
        Tensor::f32(vec![72], (0..72).map(|_| 0.5 + noise.draw()).collect()),
    ];
    let inputs = [qkv_v, rot_v, res_v, raw_v];
    parity(&g, &ws, &inputs, 1e-4, "slice ln", |settings| {
        let plan = guessed(&g, &[(Rows, rows as u64)], settings);
        let ns = names(&plan);
        for want in ["slice_rope_x4", "lane_add_ln_bsave", "norm_rope"] {
            assert!(ns.contains(&want), "expected {want} in {ns:?}");
        }
        assert!(!ns.iter().any(|n| n.starts_with("strided")), "{ns:?}");
        plan
    });
}

/// Rows of `width` floats, clipped to length 1.
fn clip_rows(width: u64) -> Graph {
    let dims = vec![Dim::bounded(Rows, 1024), Dim::fixed(HeadDim, width)];
    unary(dims, [Rows, HeadDim], |x| x.l2_clip(1.0, 1e-3))
}

/// The host, on an apple9 chip called `name`.
fn apple9(name: &str) -> Device {
    let metal = Platform {
        backend: "metal".into(),
        arch: "apple9".into(),
        name: name.into(),
        ..Platform::assumed(Limits::assumed())
    };
    Device::guess(&host()).on(metal)
}

#[test]
fn lane_clip_is_picked() {
    // The chip table prices both kernels.
    let device = apple9("Apple M3 Pro");
    let shapes = [
        (8, 128),
        (24, 128),
        (24, 16),
        (4, 256),
        (256, 128),
        (768, 128),
    ];
    for (rows, width) in shapes {
        let plan = lower(&clip_rows(width), 0, &[(Rows, rows)], &device).unwrap();
        assert_eq!(plan.steps[0].rule, "lane_l2_clip", "{rows}x{width}");
    }
    // A row off the four-float grid stays scalar.
    let plan = lower(&clip_rows(18), 0, &[(Rows, 8)], &device).unwrap();
    assert_eq!(plan.steps[0].rule, "l2_clip");
}

#[test]
fn lane_clip_matches() {
    // Rows cycle: zero, shorter than 1, longer than 1.
    const SCALE: [f32; 3] = [0.0, 0.01, 1.0];
    for width in [16usize, 128, 144, 256] {
        let x: Vec<f32> = (0..5 * width)
            .map(|i| SCALE[i / width % 3] * ((i * 37 % 23) as f32 - 11.0) / 11.0)
            .collect();
        let inputs = [Tensor::f32(vec![5, width], x)];
        let g = clip_rows(width as u64);
        let want = run(&g, &[], 0, &inputs).unwrap();
        assert!(want[0].floats().unwrap()[..width].iter().all(|v| *v == 0.0));
        let label = format!("width {width}");
        parity(&g, &[], &inputs, 1e-6, &label, |settings| {
            let device = Device::guess(settings).favoring("lane_l2_clip");
            let plan = lower(&g, 0, &[(Rows, 5)], &device).unwrap();
            assert_eq!(plan.steps[0].rule, "lane_l2_clip");
            plan
        });
    }
}

/// 32 token outputs, then one with role `last`.
fn wide(last: Role) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 4), Dim::bounded(Context, 8)]);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Context])]);
    let outs: Vec<_> = (0..33).map(|k| x.scale(k as f32 + 1.0)).collect();
    let role = |i| if i < 32 { Role::Tokens } else { last };
    let roles: Vec<_> = outs.iter().enumerate().map(|(i, t)| (role(i), t)).collect();
    m.finish_many(&roles)
}

#[test]
fn wide_entry_wants() {
    let (dev, sizes) = (Device::guess(&host()), [(Rows, 4), (Context, 8)]);
    let lower = |g: &Graph, w| {
        Cache::default()
            .wanting(g, 0, w, &sizes, &[], &dev)
            .map(|(plan, _)| plan.outputs.len())
    };
    let g = wide(Role::Tokens);
    assert_eq!(Wants::role(&g, 0, Role::Tokens), Wants::ALL);
    assert_eq!(Wants::role(&g, 0, Role::Logits), Wants::NONE);
    assert_eq!(lower(&g, Wants::ALL).unwrap(), 33);
    assert_eq!(lower(&g, Wants::NONE).unwrap(), 0);
    // Tokens only, from an entry with one logits output.
    let g = wide(Role::Logits);
    let some = Wants::role(&g, 0, Role::Tokens);
    assert!(some != Wants::ALL && some != Wants::NONE);
    let err = lower(&g, some).unwrap_err();
    assert!(
        matches!(err, Error::Unsupported(Unsupported::Wants(0))),
        "{err}"
    );
}
