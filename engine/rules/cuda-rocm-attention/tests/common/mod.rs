//! Graph builders and knob helpers for attention tests.
#![allow(dead_code)]
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{
    Act, DType, Dim, DimExpr, EntryKind, Graph, Mask, PathSeg, Port, Qsa, Role, TensorType,
};
use tessera_interp::Tensor;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{COMMIT, Device, PEEK, Plan, Settings, lower};
pub use tessera_rule_cases::testing::*;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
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

fn port(role: Role, dims: &[DimName], dt: DType) -> Port {
    let sh = tessera_graph::Shape(dims.iter().map(|&d| d.into()).collect());
    let ty = TensorType::new(sh, dt);
    Port { role, ty }
}

pub fn f32_port(dims: &[DimName]) -> Port {
    port(Role::Tokens, dims, DType::F32)
}

pub fn u32_port(role: Role, dims: &[DimName]) -> Port {
    port(role, dims, DType::U32)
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

/// Feeds `ins`, runs forward, then commits `keep` rows.
pub fn peek_commit(r: &mut dyn tessera_run::Run, ins: &[Tensor], keep: u32) {
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    r.feed(&views).unwrap();
    let (fwd, cmt) = (r.plan().forward(), r.plan().commit());
    r.submit(fwd).unwrap();
    r.bind(COMMIT, keep);
    r.submit(cmt).unwrap();
}

/// Clones `base` and parses every knob override in `specs`.
pub fn with_knobs(base: &Device, specs: &[&str]) -> Device {
    tuned(base, specs)
}

/// Uploads page tables of `plan`, in reverse order if `rev`.
pub fn upload_tables(runner: &mut dyn tessera_run::Run, plan: &Plan, rev: bool) {
    for slot in [plan.table, plan.index_table].into_iter().flatten() {
        let mut ids: Vec<u32> = (0..slot.len as u32).collect();
        if rev {
            ids.reverse();
        }
        let pages: Vec<u8> = ids.into_iter().flat_map(u32::to_le_bytes).collect();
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
    let (scale, qkv) = ((width as f32).sqrt().recip(), [&ins[0], &k, &v]);
    let out = if sink_mode > 0 || rel_win > 0 {
        let rb = (rel_win > 0).then(|| match &proj {
            Some(p) => ins[6].matmul(p),
            None => ins[6].clone(),
        });
        let sink = (sink_mode > 0).then_some(&ins[5]);
        m.attend_rows_biased(mask, scale, qkv, by, None, [sink, rb.as_ref()])
    } else {
        m.attend_rows(mask, scale, qkv, by, None)
    };
    m.finish([(Role::Logits, &out)])
}

/// Kept KV attention over `picks` listed keys per row.
pub fn picked_graph(seqs: u64, ctx: u64, heads: u64, kv_heads: u64, dim: u64, picks: u64) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, 64),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, dim),
        Dim::fixed(Picks, picks),
    ]);
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (kk, vk) = (m.kept(kept.clone()), m.kept(kept));
    let kv = f32_port(&[Rows, KvHeads, HeadDim]);
    let ports = [
        f32_port(&[Rows, Heads, HeadDim]),
        kv.clone(),
        kv,
        u32_port(Role::Slots, &[Rows]),
        u32_port(Role::Positions, &[Rows]),
        u32_port(Role::Picks, &[Rows, Picks]),
    ];
    let ins = m.entry_many(EntryKind::Step, &ports);
    let by = [&ins[3], &ins[4]];
    let (ka, va) = (ins[1].append(&kk, by), ins[2].append(&vk, by));
    let scale = (dim as f32).sqrt().recip();
    let out = m.attend_rows(Mask::Causal, scale, [&ins[0], &ka, &va], by, Some(&ins[5]));
    m.finish([(Role::Logits, &out)])
}

/// Three conv SiLU rows, with optional RMS and bias.
pub fn build_tri_io(
    wq: u64,
    wk: u64,
    wv: u64,
    rms: u64,
    scale_in: bool,
    kimi: bool,
    bias: bool,
) -> Graph {
    let m = Model::new(vec![Dim::bounded(Seqs, 6), Dim::bounded(Rows, 64)]);
    let r: DimExpr = Rows.into();
    let tok = |w: u64| Port {
        role: Role::Tokens,
        ty: TensorType::new(vec![r.clone(), w.into()], DType::F32),
    };
    let ins = m.entry_many(
        EntryKind::Step,
        &[
            tok(wq),
            tok(wk),
            tok(wv),
            u32_port(Role::Slots, &[Rows]),
            u32_port(Role::Positions, &[Rows]),
        ],
    );
    let mk_w = |nm: &str, sh: Vec<DimExpr>| {
        m.weight(
            &[PathSeg::Field(nm.into())],
            TensorType::new(sh, DType::F32),
        )
    };
    let mk_k = |w: u64| {
        m.kept(TensorType::new(
            vec![Seqs.into(), 3u64.into(), w.into()],
            DType::F32,
        ))
    };
    let filt = |i: usize, nm: &str, w: u64| {
        let cw = mk_w(nm, vec![w.into(), 4u64.into()]);
        let cb = bias.then(|| mk_w(&format!("{nm}_b"), vec![w.into()]));
        let k = mk_k(w);
        let x = if scale_in {
            ins[i].scale(1.0)
        } else {
            ins[i].clone()
        };
        let c = x.conv_rows_dynamic(&cw, 1, &k, [&ins[3], &ins[4]]);
        let c = cb.as_ref().map_or(c.clone(), |b| c.add(b));
        let sh = vec![r.clone(), (w / rms).into(), rms.into()];
        c.act(Act::Silu).reshape(sh)
    };
    let (eps, sc) = (1e-6 / rms as f32, (rms as f32).sqrt().recip());
    let (q, k, v) = if bias {
        (filt(0, "cq", wq), filt(1, "ck", wk), filt(2, "cv", wv))
    } else if kimi {
        let (q, k, v) = (filt(0, "cq", wq), filt(1, "ck", wk), filt(2, "cv", wv));
        (q.rms(eps), k.rms(eps).scale(sc), v)
    } else {
        let q = filt(0, "cq", wq).rms(eps);
        let k = filt(1, "ck", wk).rms(eps).scale(sc);
        (q, k, filt(2, "cv", wv))
    };
    let [oq, ok, ov] = [&q, &k, &v].map(|t| t.add(t));
    m.finish([&oq, &ok, &ov].map(|t| (Role::Logits, t)))
}

/// Tri conv plan of `g` at `rows`, PEEK if `peek`.
pub fn tri_plan(g: &Graph, seqs: u64, rows: usize, peek: bool, dev: &Device) -> Plan {
    let mut sz = vec![(Seqs, seqs), (Rows, rows as u64)];
    if peek {
        sz.push((PEEK, 1));
    }
    lower(g, 0, &sz, dev).unwrap()
}

/// Random tri conv inputs at `(slot, pos)`, BF16-rounded if `bf`.
pub fn tri_inputs(ws: [usize; 3], at: &[(u32, u32)], bf: bool, rng: &mut Noise) -> Vec<Tensor> {
    let m = at.len();
    let mut mk = |w: usize| {
        let v: Vec<f32> = (0..m * w).map(|_| rng.draw()).collect();
        Tensor::f32(vec![m, w], if bf { BF16_FORM.roundtrip(&v) } else { v })
    };
    let u = |f: fn(&(u32, u32)) -> u32| Tensor::u32(vec![m], at.iter().map(f).collect());
    vec![mk(ws[0]), mk(ws[1]), mk(ws[2]), u(|x| x.0), u(|x| x.1)]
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
    let r = if mult == 1 { Rows.into() } else { Rows * mult };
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
    let (sl, po) = (id(Role::Slots), id(Role::Positions));
    let mut ports = vec![q_p, kv_p.clone(), kv_p, sl, po];
    if sunk {
        ports.push(tok(vec![r, Heads.into()]));
    }
    let ins = m.entry_many(EntryKind::Step, &ports);
    let by = [&ins[3], &ins[4]];
    let (ka, va) = (ins[1].append(&kk, by), ins[2].append(&vk, by));
    let qkv = [&ins[0], &ka, &va];
    let out = if sunk {
        m.attend_rows_biased(mask, sc, qkv, by, None, [Some(&ins[5]), None])
    } else {
        m.attend_rows(mask, sc, qkv, by, None)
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
