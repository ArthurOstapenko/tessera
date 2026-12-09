//! Tests for `fast_qsa_dense_attend` selection, absorption, and CUDA parity.

use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_kernels as _;
mod common;
use common::{draw_scaled, f32_port, has_step, qsa_cfg, u32_port, upload_tables};
use tessera_cuda_rocm_attention::cuda_qsa_dense_source;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimExpr, EntryKind, Graph, Mask, PathSeg, Port, Qsa, Role, TensorType,
};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, INT4_FORM, Load as Stored, NVFP4_FORM};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Compute, Device, Pins, Settings, Step, lower};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::Model;

const INDEX_HEADS: DimName = DimName::named("IndexHeads");
const INDEX_DIM: DimName = DimName::named("IndexDim");
const INDEX_BLOCK_DIM: DimName = DimName::named("IndexBlockDim");

fn cuda_platform_arch(arch: &str) -> Platform {
    Platform {
        units: 170,
        memory: 32 << 30,
        ..common::test_platform("cuda", arch, 99 * 1024)
    }
}

/// `base` with `pins`, `compute` and the kept `layout`.
fn kept_device(base: Device, layout: &'static dyn Layout, pins: Pins, compute: Compute) -> Device {
    let mut dev = base.pinned(pins).with_compute(compute);
    dev.kept = layout;
    dev
}

fn cuda_device(layout: &'static dyn Layout, pins: Pins, compute: Compute) -> Device {
    let base = Device::default().on(cuda_platform_arch("sm_120"));
    kept_device(base, layout, pins, compute)
}

#[derive(Clone, Copy)]
struct RaggedSpec {
    seqs: u64,
    ctx: u64,
    rows: u64,
    /// Token rows per `Rows`.
    row_scale: u64,
    heads: u64,
    kv_heads: u64,
    dim: u64,
    mask: Mask,
    scale: f32,
    cfg: Qsa,
    sink_mode: u8,
    emit_picked: bool,
    block_cache: bool,
    idx_dim: u64,
}

impl Default for RaggedSpec {
    fn default() -> Self {
        Self {
            seqs: 2,
            ctx: 2048,
            rows: 2048,
            row_scale: 1,
            heads: 24,
            kv_heads: 2,
            dim: 256,
            mask: Mask::Causal,
            scale: 1.0 / 16.0,
            cfg: qsa_cfg(4, 2048, 8),
            sink_mode: 0,
            emit_picked: false,
            block_cache: false,
            idx_dim: 16,
        }
    }
}

fn ragged_qsa_graph(s: RaggedSpec) -> Graph {
    let mut dims = vec![
        Dim::bounded(Seqs, s.seqs),
        Dim::bounded(Context, s.ctx),
        Dim::bounded(Rows, s.rows),
        Dim::fixed(Heads, s.heads),
        Dim::fixed(KvHeads, s.kv_heads),
        Dim::fixed(HeadDim, s.dim),
        Dim::fixed(INDEX_HEADS, 2),
        Dim::fixed(INDEX_DIM, s.idx_dim),
    ];
    if s.block_cache {
        dims.push(Dim::fixed(
            INDEX_BLOCK_DIM,
            s.idx_dim / u64::from(s.cfg.compress),
        ));
    }
    let m = Model::new(dims);
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([INDEX_DIM], DType::F32),
    );
    let r = match s.row_scale {
        1 => DimExpr::from(Rows),
        n => DimExpr::Mul(Box::new(Rows.into()), Box::new(n.into())),
    };
    let port = |role, tail: &[DimName], dt| {
        let mut sh = vec![r.clone()];
        sh.extend(tail.iter().map(|&d| DimExpr::from(d)));
        Port {
            role,
            ty: TensorType::new(sh, dt),
        }
    };
    let tok = |tail: &[DimName]| port(Role::Tokens, tail, DType::F32);
    let kv_p = tok(&[KvHeads, HeadDim]);
    let (sl_p, po_p) = (
        port(Role::Slots, &[], DType::U32),
        port(Role::Positions, &[], DType::U32),
    );
    let (qi_p, kr_p) = (tok(&[INDEX_HEADS, INDEX_DIM]), tok(&[INDEX_DIM]));
    let q_p = tok(&[Heads, HeadDim]);
    let kr_kept = m.kept(TensorType::new([Seqs, Context, INDEX_DIM], DType::F32));
    let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (k_kept, v_kept) = (m.kept(kv_ty.clone()), m.kept(kv_ty));
    let bk_kept = s.block_cache.then(|| {
        m.kept(TensorType::new(
            [Seqs, Context, INDEX_BLOCK_DIM],
            DType::F32,
        ))
    });

    let mut ports = vec![qi_p, kr_p, q_p, kv_p.clone(), kv_p, sl_p, po_p];
    if s.sink_mode == 1 {
        ports.push(f32_port(&[Heads]));
    } else if s.sink_mode > 1 {
        ports.push(tok(&[Heads]));
    }
    let ins = m.entry_many(EntryKind::Step, &ports);
    let by = [&ins[5], &ins[6]];
    let kr_all = ins[1].append(&kr_kept, by);
    let k_all = ins[3].append(&k_kept, by);
    let v_all = ins[4].append(&v_kept, by);
    let picked = match &bk_kept {
        Some(bk) => m.qsa_rows_cached(s.cfg, [&ins[0], &kr_all, &kn], by, bk),
        None => m.qsa_rows(s.cfg, [&ins[0], &kr_all, &kn], by),
    };
    let qkv = [&ins[2], &k_all, &v_all];
    let out = match ins.get(7) {
        Some(sink) => m.attend_rows_sinks(s.mask, s.scale, qkv, by, Some(&picked), sink),
        None => m.attend_rows(s.mask, s.scale, qkv, by, Some(&picked)),
    };
    if s.emit_picked {
        m.finish([(Role::Logits, &out), (Role::Keys, &picked)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

fn whole_qsa_graph(
    seqs: u64,
    ctx: u64,
    heads: u64,
    kv_heads: u64,
    mask: Mask,
    cfg: Qsa,
    emit_picked: bool,
) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, 256),
        Dim::fixed(INDEX_HEADS, 2),
        Dim::fixed(INDEX_DIM, 16),
    ]);
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([INDEX_DIM], DType::F32),
    );
    let kv = f32_port(&[Seqs, Context, KvHeads, HeadDim]);
    let [qi, kr, q, k, v] = m.entry(
        EntryKind::Forward,
        [
            f32_port(&[Seqs, Context, INDEX_HEADS, INDEX_DIM]),
            f32_port(&[Seqs, Context, INDEX_DIM]),
            f32_port(&[Seqs, Context, Heads, HeadDim]),
            kv.clone(),
            kv,
        ],
    );
    let picked = m.qsa(cfg, [&qi, &kr, &kn]);
    let out = m.attend(mask, 1.0 / 16.0, [&q, &k, &v], Some(&picked));
    if emit_picked {
        m.finish([(Role::Logits, &out), (Role::Keys, &picked)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

fn non_qsa_listed_graph(ctx: u64, rows: u64, picks: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 1),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, rows),
        Dim::fixed(Heads, 24),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, 256),
        Dim::fixed(Picks, picks),
    ]);
    let kv = f32_port(&[Seqs, Context, KvHeads, HeadDim]);
    let [q, k, v, sl, po, ids] = m.entry(
        EntryKind::Step,
        [
            f32_port(&[Rows, Heads, HeadDim]),
            kv.clone(),
            kv,
            u32_port(Role::Slots, &[Rows]),
            u32_port(Role::Positions, &[Rows]),
            u32_port(Role::Tokens, &[Rows, Picks]),
        ],
    );
    let out = m.attend_rows(
        Mask::Causal,
        1.0 / 16.0,
        [&q, &k, &v],
        [&sl, &po],
        Some(&ids),
    );
    m.finish([(Role::Logits, &out)])
}

fn cuda_settings() -> Option<Settings> {
    let settings = common::live(Backend::Cuda)?;
    let g = whole_qsa_graph(1, 32, 4, 1, Mask::Causal, qsa_cfg(4, 64, 8), false);
    let platform = common::live_platform(&settings, &g, &[(Seqs, 1), (Context, 32)]);
    platform.fp16_tile()?;
    Some(settings)
}

fn pins_with(io: &'static dyn Stored, kv: &'static dyn Stored) -> Pins {
    Pins::all(io).kept(kv)
}

#[test]
fn qsa_dense_selection() {
    for e in ["fp8", "bf16", "f32"] {
        assert!(cuda_qsa_dense_source().contains(&format!("tessera_qsa_dense_256_{e}")));
    }
    for &(heads, kv_heads) in &[(24u64, 2u64), (12, 1), (8, 1), (3, 1)] {
        let sizes = [(Seqs, 1), (Context, 2048), (Rows, 2048)];
        for &(layout, mask) in &[
            (kept::DENSE, Mask::Causal),
            (&kept::PAGED16 as &'static dyn Layout, Mask::Causal),
            (kept::RING, Mask::Back(512)),
        ] {
            let g_case = ragged_qsa_graph(RaggedSpec {
                heads,
                kv_heads,
                mask,
                ..Default::default()
            });
            for &kv in &[FP8_FORM, BF16_FORM, F32_FORM, NVFP4_FORM] {
                for &io in &[F32_FORM, BF16_FORM] {
                    let dev = cuda_device(layout, pins_with(io, kv), Compute::Bf16);
                    let plan = lower(&g_case, 0, &sizes, &dev).unwrap();
                    let tag = (heads, kv_heads, layout.name(), kv.name(), io.name());
                    assert!(has_step(&plan, "fast_qsa_dense_attend"), "{tag:?}");
                }
            }
        }
    }
}

#[test]
fn qsa_dense_absorption() {
    let g_private = ragged_qsa_graph(RaggedSpec::default());
    let sizes = [(Seqs, 1), (Context, 2048), (Rows, 2048)];
    let pins = pins_with(BF16_FORM, FP8_FORM);
    let dev = cuda_device(&kept::PAGED16, pins, Compute::Bf16);
    let plan = lower(&g_private, 0, &sizes, &dev).unwrap();
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(has_step(&plan, "fast_qsa_dense_attend"), "{names:?}");
    // Private QSA is absorbed while kept scatters remain live.
    let qsa_live = |p: &tessera_lower::Plan| {
        let other = |n: &str| n.contains("qsa") && n != "fast_qsa_dense_attend";
        p.steps.iter().any(|s| other(s.kernel.name()))
    };
    assert!(!qsa_live(&plan), "{names:?}");
    let scatters = names.iter().filter(|n| n.contains("scatter")).count();
    assert_eq!(scatters, 3, "{names:?}");

    // Public `picked` keeps QSA live alongside dense attention.
    let g_public = ragged_qsa_graph(RaggedSpec {
        emit_picked: true,
        ..Default::default()
    });
    let plan_pub = lower(&g_public, 0, &sizes, &dev).unwrap();
    assert!(has_step(&plan_pub, "fast_qsa_dense_attend") && qsa_live(&plan_pub));

    // Keep cached block_cache live across short/long and wide dims.
    let kept_sig = |p: &tessera_lower::Plan| {
        let mut s: Vec<_> = p
            .kept
            .iter()
            .zip(&p.kept_info)
            .map(|((id, sl), i)| (*id, sl.form.name(), i.width, i.page_rows, i.sparse))
            .collect();
        s.sort_by_key(|x| x.0);
        s
    };
    for (idx_dim, want_k) in [(16, "fast_qsa_keys_inc"), (516, "qsa_keys")] {
        let gc = ragged_qsa_graph(RaggedSpec {
            ctx: 4096,
            rows: 2048,
            block_cache: true,
            idx_dim,
            ..Default::default()
        });
        let ps = lower(&gc, 0, &[(Seqs, 1), (Context, 2048), (Rows, 2048)], &dev).unwrap();
        let pl = lower(&gc, 0, &[(Seqs, 1), (Context, 4096), (Rows, 1)], &dev).unwrap();
        assert!(has_step(&ps, "fast_qsa_dense_attend") && has_step(&ps, want_k));
        assert!(has_step(&pl, want_k) && kept_sig(&ps).len() == 4);
        assert_eq!(kept_sig(&ps), kept_sig(&pl));
    }
}

#[test]
fn qsa_dense_declines() {
    let dev_bf16 = cuda_device(kept::DENSE, pins_with(BF16_FORM, FP8_FORM), Compute::Bf16);
    let dev_exact = cuda_device(kept::DENSE, pins_with(F32_FORM, F32_FORM), Compute::Exact);
    let dev_i4 = cuda_device(
        &kept::PAGED16,
        pins_with(F32_FORM, INT4_FORM),
        Compute::Bf16,
    );
    let dense = |g: &Graph, sz: &[(DimName, u64)], d: &Device| {
        has_step(&lower(g, 0, sz, d).unwrap(), "fast_qsa_dense_attend")
    };
    let rag = |ctx, rows, dim| {
        let spec = RaggedSpec {
            ctx,
            rows,
            dim,
            ..Default::default()
        };
        ragged_qsa_graph(spec)
    };
    let whole = |ctx, mask| whole_qsa_graph(1, ctx, 24, 2, mask, qsa_cfg(4, 128, 8), false);
    let rows = |ctx, rows| vec![(Seqs, 1), (Context, ctx), (Rows, rows)];
    let keys = |ctx| vec![(Seqs, 1), (Context, ctx)];
    let (g_ok, g_eq) = (rag(2048, 2048, 256), whole(64, Mask::Causal));
    let cases = [
        // Boundary: `ctx=2051` selects dense, `ctx=2052` declines.
        (rag(2051, 2051, 256), rows(2051, 2051), &dev_bf16, true),
        (rag(2052, 2052, 256), rows(2052, 2052), &dev_bf16, false),
        // Compute::Exact, paged int4, and rows < 16 must decline.
        (g_ok.clone(), rows(2048, 2048), &dev_exact, false),
        (g_ok.clone(), rows(2048, 2048), &dev_i4, false),
        (g_ok.clone(), rows(2048, 1), &dev_bf16, false),
        (g_ok, rows(2048, 8), &dev_bf16, false),
        // D != 256, Mask::Bidirectional, and non-QSA listed ids must decline.
        (rag(2048, 2048, 128), rows(256, 64), &dev_bf16, false),
        (whole(64, Mask::Bidirectional), keys(64), &dev_bf16, false),
        (
            non_qsa_listed_graph(256, 64, 256),
            rows(256, 64),
            &dev_bf16,
            false,
        ),
        // Non-ragged whole-sequence selects within `picks`, declines above.
        (g_eq.clone(), keys(64), &dev_bf16, true),
        (whole(132, Mask::Causal), keys(132), &dev_bf16, false),
    ];
    for (i, (g, sz, d, want)) in cases.iter().enumerate() {
        assert_eq!(dense(g, sz, d), *want, "case {i}");
    }
    // sm_61 declines, sm_70 and sm_75 select.
    for (arch, want) in [("sm_61", false), ("sm_70", true), ("sm_75", true)] {
        let base = Device::default().on(cuda_platform_arch(arch));
        let pins = pins_with(BF16_FORM, FP8_FORM);
        let dev = kept_device(base, kept::DENSE, pins, Compute::Bf16);
        assert_eq!(dense(&g_eq, &keys(64), &dev), want, "{arch}");
    }
}

#[test]
fn qsa_dense_rows_scoping() {
    let g = ragged_qsa_graph(RaggedSpec {
        seqs: 1,
        ctx: 64,
        rows: 32,
        row_scale: 2,
        heads: 16,
        kv_heads: 1,
        cfg: Qsa {
            ragged: true,
            ..qsa_cfg(4, 64, 0)
        },
        ..Default::default()
    });
    let base = Device::default()
        .on(common::test_platform("cuda", "sm_121", 96 * 1024))
        .with_compute(Compute::Bf16)
        .pinned(pins_with(F32_FORM, BF16_FORM));
    let sizes = [(Seqs, 1), (Context, 64), (Rows, 16)];
    let pack = |specs: &[&str]| {
        let p = lower(&g, 0, &sizes, &common::with_knobs(&base, specs)).unwrap();
        let qsa = |s: &&Step| s.kernel.name() == "fast_qsa_dense_attend";
        p.steps.iter().find(qsa).map(|s| s.kernel.sizes()[4])
    };
    // Plan Rows=16 (not 32) drives g_pack and min_rows scoping.
    assert_eq!(pack(&[]), Some(16));
    for (spec, want) in [
        ("g_pack=4,rows=16..16,chip=sm_121", Some(4)),
        ("g_pack=4,rows=32..32,chip=sm_121", Some(16)),
        ("g_pack=4,rows=16..16,chip=sm_89", Some(16)),
        ("min_rows=64,rows=16..16,chip=sm_121", None),
        ("min_rows=64,rows=32..32,chip=sm_121", Some(16)),
    ] {
        let full = format!("fast_qsa_dense_attend:{spec}");
        assert_eq!(pack(&[&full]), want, "{spec}");
    }
}

/// QSA step inputs with scaled Q, K and V.
fn qsa_inputs(
    [h, kh, d]: [usize; 3],
    slots: &[u32],
    pos: &[u32],
    scales: [f32; 3],
    rng: &mut Noise,
) -> Vec<Tensor> {
    let len = slots.len();
    vec![
        draw_scaled(vec![len, 2, 16], 0.5, rng),
        draw_scaled(vec![len, 16], 0.5, rng),
        draw_scaled(vec![len, h, d], scales[0], rng),
        draw_scaled(vec![len, kh, d], scales[1], rng),
        draw_scaled(vec![len, kh, d], scales[2], rng),
        Tensor::u32(vec![len], slots.to_vec()),
        Tensor::u32(vec![len], pos.to_vec()),
    ]
}

/// Slot 0 inputs at 12/1/256 from position `start`.
fn qsa_step_inputs(len: usize, start: u32, scales: [f32; 3], rng: &mut Noise) -> Vec<Tensor> {
    let pos: Vec<u32> = (start..start + len as u32).collect();
    qsa_inputs([12, 1, 256], &vec![0; len], &pos, scales, rng)
}

/// Live `fast_qsa_dense_attend` output and interpreter output.
fn dense_pair(
    settings: &Settings,
    (g, sizes): (&Graph, &[(DimName, u64)]),
    dev: &Device,
    kn: &Tensor,
    ins: &[Tensor],
) -> (Tensor, Tensor) {
    let want = run_kept(g, std::slice::from_ref(kn), &mut Store::default(), 0, ins).unwrap();
    let plan = lower(g, 0, sizes, dev).unwrap();
    assert!(has_step(&plan, "fast_qsa_dense_attend"));
    let mut runner = open(plan.clone(), settings).unwrap();
    upload_tables(runner.as_mut(), &plan, true);
    runner.load(0, kn.view()).unwrap();
    (common::run_step(runner.as_mut(), ins), want[0].clone())
}

#[allow(clippy::too_many_arguments)]
fn run_ragged_parity(
    settings: &Settings,
    spec: RaggedSpec,
    layout: &'static dyn Layout,
    pins: Pins,
    slot_ids: &[u32],
    pos_ids: &[u32],
    seed: u64,
    tol: f32,
) {
    let rows = slot_ids.len();
    let g = ragged_qsa_graph(spec);
    let sizes = [(Seqs, spec.seqs), (Context, spec.ctx), (Rows, rows as u64)];
    let mut rng = Noise(seed);
    let kn = draw_scaled(vec![16], 0.5, &mut rng);
    let h = spec.heads as usize;
    let dims = [h, spec.kv_heads as usize, spec.dim as usize];
    let mut ins = qsa_inputs(dims, slot_ids, pos_ids, [0.4; 3], &mut rng);
    if spec.sink_mode > 0 {
        let sh = if spec.sink_mode == 1 {
            vec![h]
        } else {
            vec![rows, h]
        };
        let n: usize = sh.iter().product();
        let mut s_data: Vec<f32> = (0..n).map(|_| rng.draw() * 0.8).collect();
        if !s_data.is_empty() && (spec.sink_mode == 1 || s_data.len() > 2) {
            s_data[0] = f32::NEG_INFINITY;
        }
        ins.push(Tensor::f32(sh, s_data));
    }
    let dev = kept_device(Device::guess(settings), layout, pins, Compute::Bf16);
    let (got, want) = dense_pair(settings, (&g, &sizes), &dev, &kn, &ins);
    let (g_out, w_out) = (got.floats().unwrap(), want.floats().unwrap());
    assert!(g_out.iter().all(|x| x.is_finite()));
    let (diff, cos) = (max_abs_diff(g_out, w_out), cosine_f32(g_out, w_out));
    let tag = (layout.name(), spec.heads, spec.kv_heads, spec.sink_mode);
    assert!(
        diff < tol && cos > 0.995,
        "{tag:?} rows={rows}: {diff} {cos}"
    );
}

#[test]
fn qsa_dense_ragged() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    // Single-slot tail rows across layouts and KV formats.
    let sl37 = vec![0u32; 37];
    let po37: Vec<u32> = (0..37).collect();
    for &(layout, mask) in &[
        (kept::DENSE, Mask::Causal),
        (&kept::PAGED16 as &'static dyn Layout, Mask::Causal),
        (kept::RING, Mask::Back(15)),
    ] {
        let spec = RaggedSpec {
            seqs: 1,
            ctx: 64,
            rows: 64,
            heads: 24,
            kv_heads: 2,
            mask,
            cfg: qsa_cfg(4, 128, 8),
            ..Default::default()
        };
        for &(kv, tol) in &[
            (F32_FORM, 2.5e-2),
            (BF16_FORM, 2.5e-2),
            (FP8_FORM, 6.0e-2),
            (NVFP4_FORM, 1.5e-1),
        ] {
            for &io in &[F32_FORM, BF16_FORM] {
                run_ragged_parity(
                    &settings,
                    spec,
                    layout,
                    pins_with(io, kv),
                    &sl37,
                    &po37,
                    101,
                    tol,
                );
            }
        }
    }

    // Diverse GQA packing ratios at `rows=131`.
    let (sl131, po131): (Vec<u32>, Vec<u32>) = (vec![0; 131], (0..131).collect());
    for &(heads, kv_heads) in &[(12u64, 1u64), (8, 1), (3, 1)] {
        let spec = RaggedSpec {
            seqs: 1,
            ctx: 131,
            rows: 131,
            heads,
            kv_heads,
            cfg: qsa_cfg(4, 128, 8),
            ..Default::default()
        };
        run_ragged_parity(
            &settings,
            spec,
            &kept::PAGED16,
            pins_with(BF16_FORM, BF16_FORM),
            &sl131,
            &po131,
            202 + heads,
            2.5e-2,
        );
    }
}

#[test]
fn qsa_dense_multislot() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    // Interleaved 2-slot ragged batch within one CTA.
    let slots: Vec<u32> = (0..48).map(|i| (i % 2) as u32).collect();
    let pos: Vec<u32> = (0..48).map(|i| (i / 2) as u32).collect();
    let bf16 = pins_with(BF16_FORM, BF16_FORM);
    for sink_mode in [0u8, 1, 2] {
        let spec = RaggedSpec {
            seqs: 2,
            ctx: 64,
            rows: 64,
            heads: 24,
            kv_heads: 2,
            cfg: qsa_cfg(4, 128, 8),
            sink_mode,
            ..Default::default()
        };
        run_ragged_parity(
            &settings,
            spec,
            &kept::PAGED16,
            bf16.clone(),
            &slots,
            &pos,
            303 + sink_mode as u64,
            2.5e-2,
        );
    }

    // Non-ragged whole-sequence parity (seqs=2, ctx=40).
    let g = whole_qsa_graph(2, 40, 24, 2, Mask::Causal, qsa_cfg(4, 128, 8), false);
    let mut rng = Noise(404);
    let kn = draw_scaled(vec![16], 0.5, &mut rng);
    let ins = vec![
        draw_scaled(vec![2, 40, 2, 16], 0.5, &mut rng),
        draw_scaled(vec![2, 40, 16], 0.5, &mut rng),
        draw_scaled(vec![2, 40, 24, 256], 0.4, &mut rng),
        draw_scaled(vec![2, 40, 2, 256], 0.4, &mut rng),
        draw_scaled(vec![2, 40, 2, 256], 0.4, &mut rng),
    ];
    let dev = Device::guess(&settings)
        .pinned(bf16)
        .with_compute(Compute::Bf16);
    let plan = lower(&g, 0, &[(Seqs, 2), (Context, 40)], &dev).unwrap();
    assert!(has_step(&plan, "fast_qsa_dense_attend"));
    let (_, diff) = common::compare(&g, plan, &settings, &[kn], &ins);
    assert!(diff < 2.5e-2, "whole-sequence parity diff={diff}");
}

#[test]
fn qsa_dense_prescale() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    // Large scale with tiny Q verifies FP32 post-QK scaling.
    let spec = RaggedSpec {
        seqs: 1,
        ctx: 32,
        rows: 32,
        heads: 12,
        kv_heads: 1,
        scale: 64.0,
        cfg: qsa_cfg(4, 64, 8),
        ..Default::default()
    };
    let g = ragged_qsa_graph(spec);
    let sizes = [(Seqs, 1), (Context, 32), (Rows, 32)];
    let mut rng = Noise(505);
    let kn = draw_scaled(vec![16], 0.5, &mut rng);
    let ins = qsa_step_inputs(32, 0, [1e-4, 100.0, 0.5], &mut rng);

    // Check mixed F32/BF16 and fully pinned BF16 parity.
    for io in [F32_FORM, BF16_FORM] {
        let pins = pins_with(io, BF16_FORM);
        let dev = kept_device(Device::guess(&settings), kept::DENSE, pins, Compute::Bf16);
        let (got, want) = dense_pair(&settings, (&g, &sizes), &dev, &kn, &ins);
        let g_out = got.floats().unwrap();
        assert!(g_out.iter().all(|x| x.is_finite()));
        let diff = max_abs_diff(g_out, want.floats().unwrap());
        assert!(diff < 2.5e-2, "prescale io={} diff={diff}", io.name());
    }
}

#[test]
fn qsa_dense_incremental() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let g = ragged_qsa_graph(RaggedSpec {
        seqs: 1,
        ctx: 96,
        rows: 32,
        heads: 12,
        kv_heads: 1,
        cfg: qsa_cfg(4, 64, 8),
        ..Default::default()
    });
    let mut rng = Noise(808);
    let kn = draw_scaled(vec![16], 0.5, &mut rng);
    let steps = [
        qsa_step_inputs(32, 0, [0.35; 3], &mut rng),
        qsa_step_inputs(32, 32, [0.35; 3], &mut rng),
        qsa_step_inputs(32, 64, [0.35; 3], &mut rng),
    ];
    let mut st = Store::default();
    let wants: Vec<_> = steps
        .iter()
        .map(|s| run_kept(&g, std::slice::from_ref(&kn), &mut st, 0, s).unwrap())
        .collect();

    for layout in [kept::DENSE, &kept::PAGED16 as &'static dyn Layout] {
        let pins = pins_with(BF16_FORM, BF16_FORM);
        let dev = kept_device(Device::guess(&settings), layout, pins, Compute::Bf16);
        let plan_dense = lower(&g, 0, &[(Seqs, 1), (Context, 64), (Rows, 32)], &dev).unwrap();
        let plan_sparse = lower(&g, 0, &[(Seqs, 1), (Context, 96), (Rows, 32)], &dev).unwrap();
        assert!(has_step(&plan_dense, "fast_qsa_dense_attend"));
        let sparse_qsa = plan_sparse
            .steps
            .iter()
            .any(|s| s.kernel.name().contains("qsa"));
        assert!(sparse_qsa && !has_step(&plan_sparse, "fast_qsa_dense_attend"));
        let mut runner = open(plan_dense.clone(), &settings).unwrap();
        upload_tables(runner.as_mut(), &plan_dense, false);
        runner.load(0, kn.view()).unwrap();
        for (i, (step, want)) in steps[..2].iter().zip(&wants).enumerate() {
            let ga = common::run_step(runner.as_mut(), step);
            let d = max_abs_diff(ga.floats().unwrap(), want[0].floats().unwrap());
            assert!(d < 2.5e-2, "{} step {i} diff={d}", layout.name());
        }
        // Switch to sparse QSA sharing kept idx/K/V caches.
        runner.replan(&plan_sparse).unwrap();
        upload_tables(runner.as_mut(), &plan_sparse, false);
        let ga3 = common::run_step(runner.as_mut(), &steps[2]);
        let (g3, w3) = (ga3.floats().unwrap(), wants[2][0].floats().unwrap());
        let (d3, cos3) = (max_abs_diff(g3, w3), cosine_f32(g3, w3));
        let tag = layout.name();
        assert!(d3 < 3.5e-2 && cos3 > 0.995, "{tag} sparse: {d3} {cos3}");
    }
}
