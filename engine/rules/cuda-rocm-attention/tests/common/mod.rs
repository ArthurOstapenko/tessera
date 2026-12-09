//! Graph builders and knob helpers for attention tests.
#![allow(dead_code)]

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimExpr, EntryKind, Graph, Mask, PathSeg, Port, Qsa, Role, TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Limits, Plan, Settings, Source, Step, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Linear, Model, Weights};

pub const REL_DIM: DimName = DimName::named("RelDim");
pub const REL_WIN: DimName = DimName::named("RelWin");

#[derive(Clone, Copy, Debug)]
pub struct RaggedCase(
    pub u64,
    pub u64,
    pub u64,
    pub u64,
    pub u64,
    pub Mask,
    pub u8,
    pub u64,
    pub bool,
);

pub fn draw_scaled(shape: Vec<usize>, scale: f32, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * scale).collect())
}

pub fn f32_port(dims: &[DimName]) -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new(
            dims.iter().map(|&d| d.into()).collect::<Vec<_>>(),
            DType::F32,
        ),
    }
}

pub fn u32_port(role: Role, dims: &[DimName]) -> Port {
    Port {
        role,
        ty: TensorType::new(
            dims.iter().map(|&d| d.into()).collect::<Vec<_>>(),
            DType::U32,
        ),
    }
}

/// QSA settings with no M-RoPE or block cache.
pub fn qsa_cfg(compress: u32, budget: u32, rotary: u32) -> Qsa {
    Qsa {
        compress,
        budget,
        rotary,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope: None,
        block_cache: None,
    }
}

/// Values of `t`, widened from BF16 if needed.
pub fn as_f32(t: &Tensor) -> Vec<f32> {
    if t.dtype() == DType::Bf16 {
        BF16_FORM.unpack_all(t.bytes())
    } else {
        t.floats().unwrap().to_vec()
    }
}

/// Some step of `plan` runs the kernel `name`.
pub fn has_step(plan: &Plan, name: &str) -> bool {
    plan.steps.iter().any(|s| s.kernel.name() == name)
}

pub fn run_step(r: &mut dyn tessera_run::Run, ins: &[Tensor]) -> Tensor {
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    r.run(&views).unwrap().remove(0)
}

pub fn upload_reversed_tables(runner: &mut dyn tessera_run::Run, plan: &Plan) {
    for slot in [plan.table, plan.index_table].into_iter().flatten() {
        let pages: Vec<u8> = (0..slot.len as u32)
            .rev()
            .flat_map(u32::to_le_bytes)
            .collect();
        runner.held_mut().upload(slot, &pages).unwrap();
    }
}

/// Ragged attention with optional kept KV, sinks, and relative bias.
pub fn ragged_graph(c: RaggedCase, kept: bool, rows_cap: u64) -> Graph {
    let RaggedCase(seqs, ctx, heads, kv_heads, width, mask, sink_mode, rel_win, fused_rel) = c;
    let mut dims = vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, rows_cap),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ];
    if rel_win > 0 {
        dims.push(Dim::fixed(REL_WIN, rel_win));
        if fused_rel {
            dims.push(Dim::fixed(REL_DIM, 16));
        }
    }
    let m = Model::new(dims);
    let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let kv_kept = kept.then(|| (m.kept(kv_ty.clone()), m.kept(kv_ty)));
    let kv_p = if kept {
        f32_port(&[Rows, KvHeads, HeadDim])
    } else {
        f32_port(&[Seqs, Context, KvHeads, HeadDim])
    };
    let mut path = vec![PathSeg::Field("rel_proj".into())];
    let proj = (rel_win > 0 && fused_rel)
        .then(|| Linear::declare(&m, &mut path, &[REL_DIM.into(), REL_WIN.into()]));
    let mut ports = vec![
        f32_port(&[Rows, Heads, HeadDim]),
        kv_p.clone(),
        kv_p,
        u32_port(Role::Slots, &[Rows]),
        u32_port(Role::Positions, &[Rows]),
    ];
    if sink_mode > 0 || rel_win > 0 {
        ports.push(f32_port(if sink_mode == 1 {
            &[Heads]
        } else {
            &[Rows, Heads]
        }));
    }
    if rel_win > 0 {
        ports.push(f32_port(&[
            Rows,
            Heads,
            if fused_rel { REL_DIM } else { REL_WIN },
        ]));
    }
    let ins = m.entry_many(EntryKind::Step, &ports);
    let by = [&ins[3], &ins[4]];
    let (k, v) = match &kv_kept {
        Some((kk, vk)) => (ins[1].append(kk, by), ins[2].append(vk, by)),
        None => (ins[1].clone(), ins[2].clone()),
    };
    let scale = (width as f32).sqrt().recip();
    let out = if rel_win > 0 {
        let rb = match &proj {
            Some(p) => ins[6].matmul(p),
            None => ins[6].clone(),
        };
        let sink = (sink_mode > 0).then_some(&ins[5]);
        m.attend_rows_biased(mask, scale, [&ins[0], &k, &v], by, None, [sink, Some(&rb)])
    } else if sink_mode > 0 {
        m.attend_rows_biased(
            mask,
            scale,
            [&ins[0], &k, &v],
            by,
            None,
            [Some(&ins[5]), None],
        )
    } else {
        m.attend_rows(mask, scale, [&ins[0], &k, &v], by, None)
    };
    m.finish([(Role::Logits, &out)])
}

/// A test GPU of `backend`: CUDA discrete, others integrated.
pub fn test_platform(backend: &'static str, arch: &str, group_bytes: usize) -> Platform {
    Platform::new(Asked {
        backend,
        arch: arch.into(),
        name: arch.into(),
        driver: String::new(),
        limits: Limits {
            group_bytes,
            ..Limits::assumed()
        },
        units: if backend == "cuda" { 188 } else { 40 },
        bandwidth: if backend == "cuda" { 1792e9 } else { 256e9 },
        integrated: backend != "cuda",
        memory: 64 << 30,
    })
}

/// A GB10-like integrated GPU.
pub fn igpu() -> Platform {
    Platform {
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        memory: 128 << 30,
        ..test_platform("cuda", "sm_121", 96 * 1024)
    }
}

/// The live `backend` GPU settings, if `picked()` names it.
pub fn live(backend: Backend) -> Option<Settings> {
    if picked() != Some(backend) {
        return None;
    }
    runs().into_iter().find(|s| s.gpu() == Some(backend))
}

/// Live GPU platform, read by opening a plan of `g`.
pub fn live_platform(settings: &Settings, g: &Graph, sizes: &[(DimName, u64)]) -> Platform {
    let probe = lower(g, 0, sizes, &Device::guess(settings)).unwrap();
    open(probe, settings).unwrap().platform()
}

/// Kept-KV attention with configurable head dimension and optional sinks.
pub fn kept_graph_sunk_dim(mask: Mask, context: u64, rows: u64, dim: u64, sunk: bool) -> Graph {
    kept_graph_seqs(2, mask, context, rows, dim, sunk)
}

fn kept_graph_scaled(
    seqs: u64,
    mask: Mask,
    ctx: u64,
    rows: u64,
    dim: u64,
    sunk: bool,
    mult: u64,
) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, rows),
        Dim::fixed(Heads, 24),
        Dim::fixed(KvHeads, 8),
        Dim::fixed(HeadDim, dim),
    ]);
    let r: DimExpr = if mult == 1 {
        Rows.into()
    } else {
        DimExpr::Mul(Box::new(Rows.into()), Box::new(mult.into()))
    };
    let tok = |sh| Port {
        role: Role::Tokens,
        ty: TensorType::new(sh, DType::F32),
    };
    let id = |role| Port {
        role,
        ty: TensorType::new(vec![r.clone()], DType::U32),
    };
    let q_p = tok(vec![r.clone(), Heads.into(), HeadDim.into()]);
    let kv_p = tok(vec![r.clone(), KvHeads.into(), HeadDim.into()]);
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (kk, vk) = (m.kept(kept.clone()), m.kept(kept));
    let sc = (dim as f32).sqrt().recip();
    let mut ports = vec![
        q_p,
        kv_p.clone(),
        kv_p,
        id(Role::Slots),
        id(Role::Positions),
    ];
    if sunk {
        ports.push(tok(vec![r, Heads.into()]));
    }
    let ins = m.entry_many(EntryKind::Step, &ports);
    let by = [&ins[3], &ins[4]];
    let (ka, va) = (ins[1].append(&kk, by), ins[2].append(&vk, by));
    let out = if sunk {
        m.attend_rows_biased(
            mask,
            sc,
            [&ins[0], &ka, &va],
            by,
            None,
            [Some(&ins[5]), None],
        )
    } else {
        m.attend_rows(mask, sc, [&ins[0], &ka, &va], by, None)
    };
    m.finish([(Role::Logits, &out)])
}

/// Kept-KV attention over `seqs` slots.
pub fn kept_graph_seqs(s: u64, m: Mask, c: u64, r: u64, d: u64, sunk: bool) -> Graph {
    kept_graph_scaled(s, m, c, r, d, sunk, 1)
}

/// Kept-KV attention with `2 * Rows` query/KV tokens.
pub fn doubled_kept_graph(seqs: u64, ctx: u64, rows: u64, dim: u64) -> Graph {
    kept_graph_scaled(seqs, Mask::Causal, ctx, rows, dim, false, 2)
}

/// Runs `plan` and the interpreter on `g`: (cosine, max diff).
pub fn compare(
    g: &Graph,
    plan: Plan,
    settings: &Settings,
    weights: &[Tensor],
    inputs: &[Tensor],
) -> (f32, f32) {
    let want = run(g, weights, 0, inputs).unwrap();
    let mut runner = open(plan, settings).unwrap();
    for (i, w) in weights.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
    (cosine_f32(got, want), max_abs_diff(got, want))
}

/// Fixed backend source text of `src`.
pub fn fixed_src(src: Source, be: Backend) -> &'static str {
    match src {
        Source::Fixed { text, .. } => text[be],
        Source::Made(_) => "",
    }
}

/// Clones `base` and parses every knob override in `specs`.
pub fn with_knobs(base: &Device, specs: &[&str]) -> Device {
    let mut d = base.clone();
    for s in specs {
        d.knobs.parse(s).unwrap();
    }
    d
}

/// Asserts every invalid knob spec in `specs` fails to parse.
pub fn assert_bad_knobs(base: &Device, specs: &[&str]) {
    let mut d = base.clone();
    for s in specs {
        assert!(d.knobs.parse(s).is_err(), "{s}");
    }
}

/// Finds first step matching `rule` and optional kernel `name`.
pub fn find_step<'a>(plan: &'a Plan, rule: &str, name: Option<&str>) -> &'a Step {
    plan.steps
        .iter()
        .find(|s| s.rule == rule && name.is_none_or(|n| s.kernel.name() == n))
        .unwrap_or_else(|| panic!("missing step rule={rule} name={name:?}"))
}

/// Target graph, sizes, device, and step selector for knob tests.
pub struct KnobTarget<'a> {
    pub g: &'a Graph,
    pub sizes: &'a [(DimName, u64)],
    pub base: &'a Device,
    pub be: Backend,
    pub rule: &'a str,
    pub name: Option<&'a str>,
}

impl<'a> KnobTarget<'a> {
    pub fn new(
        g: &'a Graph,
        sizes: &'a [(DimName, u64)],
        base: &'a Device,
        be: Backend,
        rule: &'a str,
        name: Option<&'a str>,
    ) -> Self {
        Self {
            g,
            sizes,
            base,
            be,
            rule,
            name,
        }
    }

    pub fn plan(&self, specs: &[&str]) -> Plan {
        lower(self.g, 0, self.sizes, &with_knobs(self.base, specs)).unwrap()
    }

    /// Checks `prefix` and `load_key` change iff `hit`.
    pub fn check_prefix(&self, specs: &[&str], prefix: &str, hit: bool) {
        let (p0, p1) = (self.plan(&[]), self.plan(specs));
        let (s0, s1) = (
            find_step(&p0, self.rule, self.name),
            find_step(&p1, self.rule, self.name),
        );
        let head = prefix
            .split_whitespace()
            .take(2)
            .collect::<Vec<_>>()
            .join(" ");
        assert!(!fixed_src(s0.kernel.source(), self.be).starts_with(&head));
        let got = fixed_src(s1.kernel.source(), self.be).starts_with(prefix);
        assert_eq!(got, hit, "{specs:?}");
        assert_eq!(
            s0.kernel.load_key() != s1.kernel.load_key(),
            hit,
            "{specs:?}"
        );
    }

    /// Checks each `"{spec},{tail}"` against `prefix` and `load_key`.
    pub fn check_scoped(&self, spec: &str, prefix: &str, cases: &[(&str, bool)]) {
        for &(tail, hit) in cases {
            let full = format!("{spec},{tail}");
            self.check_prefix(&[&full], prefix, hit);
        }
    }
}
