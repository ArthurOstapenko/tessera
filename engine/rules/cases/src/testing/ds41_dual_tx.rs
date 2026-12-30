//! Graph builders, lowering checks, and Metal 4 parity for `metal_ds41_dual_tx`.

use super::metal::{advance, apple, metal_bf16};
use super::{has_step, m4_pro, rule_step, to_f32, tuned};
use tessera_graph::DimName::{Context, HeadDim, Heads, Rows, Seqs};
use tessera_graph::{
    CacheComp, DType, Dim, DimExpr, DualAttend, Entry, EntryKind, Graph, NodeId, Op, Output,
    PathSeg, Port, Role, TensorType, Weight,
};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load};
use tessera_lower::kept;
use tessera_lower::{Device, Pins, Plan, lower};
use tessera_run_device::testing::host;
use tessera_testkit::graphs::push_node;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const RULE: &str = "metal_ds41_dual_tx";
const MERGE: &str = "metal_ds41_dual_tx_merge";
const CAST: &str = "metal_ds41_dual_tx_cast";

/// Shape and layout parameters for a DualAttend test graph.
#[derive(Clone, Copy, Debug)]
struct DualCfg {
    seqs: u64,
    cap: u64,
    max_rows: u64,
    heads: u64,
    dim: u64,
    window: u32,
    ratio: u32,
    topk: u32,
    id_stride: u64,
    cache_comp: bool,
}

impl DualCfg {
    /// Real DeepSeek-V4.1 Flash layer shape for `ratio`.
    fn flash(ratio: u32, cap: u64, max_rows: u64) -> Self {
        Self {
            seqs: 2,
            cap,
            max_rows,
            heads: 64,
            dim: 512,
            window: 128,
            ratio,
            topk: 512,
            id_stride: 512,
            cache_comp: ratio > 1,
        }
    }
}

fn push_in(g: &mut Graph, ins: &mut Vec<Port>, ty: TensorType, role: Role) -> NodeId {
    let port = ins.len() as u32;
    ins.push(Port {
        role,
        ty: ty.clone(),
    });
    push_node(g, Op::Input { entry: 0, port }, Vec::new(), ty)
}

/// Builds a ragged `Op::DualAttend` graph with Append or CacheComp.
fn dual_graph(cfg: DualCfg) -> Graph {
    let c = DimExpr::Const;
    let f32t = |ds: Vec<DimExpr>| TensorType::new(ds, DType::F32);
    let u32t = |ds: Vec<DimExpr>| TensorType::new(ds, DType::U32);
    let mut g = Graph::new(vec![
        Dim::fixed(Seqs, cfg.seqs),
        Dim::bounded(Rows, cfg.max_rows),
        Dim::bounded(Context, cfg.cap),
        Dim::fixed(Heads, cfg.heads),
        Dim::fixed(HeadDim, cfg.dim),
    ]);
    let mut ins = Vec::new();
    let q = push_in(
        &mut g,
        &mut ins,
        TensorType::new([Rows, Heads, HeadDim], DType::F32),
        Role::Tokens,
    );
    let swa_in = push_in(
        &mut g,
        &mut ins,
        f32t(vec![Rows.into(), c(1), HeadDim.into()]),
        Role::Tokens,
    );
    let comp_in = push_in(
        &mut g,
        &mut ins,
        f32t(vec![Rows.into(), HeadDim.into()]),
        Role::Tokens,
    );
    let ids = push_in(
        &mut g,
        &mut ins,
        u32t(vec![Rows.into(), c(cfg.id_stride)]),
        Role::Tokens,
    );
    let slots = push_in(
        &mut g,
        &mut ins,
        TensorType::new([Rows], DType::U32),
        Role::Slots,
    );
    let pos = push_in(
        &mut g,
        &mut ins,
        TensorType::new([Rows], DType::U32),
        Role::FramePositions,
    );

    let sink_ty = TensorType::new([Heads], DType::F32);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("attn_sink".into())],
        ty: sink_ty.clone(),
    });
    let sinks = push_node(&mut g, Op::Weight(0), Vec::new(), sink_ty);

    let cd = if cfg.cache_comp {
        cfg.dim / u64::from(cfg.ratio)
    } else {
        cfg.dim
    };
    g.kept = vec![
        f32t(vec![Seqs.into(), Context.into(), c(1), HeadDim.into()]),
        f32t(vec![Seqs.into(), Context.into(), c(cd)]),
    ];
    let k0 = g.kept[0].clone();
    let k1 = g.kept[1].clone();
    let swa_all = push_node(&mut g, Op::Append(0), vec![swa_in, slots, pos], k0);
    let comp_op = if cfg.cache_comp {
        Op::CacheComp(CacheComp {
            kept: 1,
            ratio: cfg.ratio,
        })
    } else {
        Op::Append(1)
    };
    let comp_all = push_node(&mut g, comp_op, vec![comp_in, slots, pos], k1);
    let da = Op::DualAttend(DualAttend {
        window: cfg.window,
        ratio: cfg.ratio,
        scale: 1.0 / (cfg.dim as f32).sqrt(),
        topk: cfg.topk,
        ragged: true,
        no_sinks: false,
    });
    let out = push_node(
        &mut g,
        da,
        vec![q, swa_all, comp_all, ids, sinks, slots, pos],
        TensorType::new([Rows, Heads, HeadDim], DType::F32),
    );
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ins,
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

/// Mock Apple M5 Ultra (`applegpu_g17d`) with Metal 4 tensor ops.
fn g17d_dev(pins: Pins) -> Device {
    let mut plat = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    plat.limits.msl_bfloat = true;
    plat.limits.tensor_ops = true;
    Device::guess(&host()).on(plat).pinned(pins)
}

fn check_plan(plan: &Plan, rows: u64, want_merge: bool, want_entry: &str, tag: &str) {
    let step = rule_step(plan, RULE, Some(RULE));
    assert_eq!(step.kernel.source().entry(), want_entry, "{tag} r={rows}");
    let splits = step.kernel.sizes()[5];
    assert_eq!(splits > 1, want_merge, "{tag} r={rows} splits={splits}");
    assert_eq!(has_step(plan, MERGE), want_merge, "{tag} r={rows}");
}

type Form = &'static dyn Load;

struct FormSet {
    tag: &'static str,
    q: Form,
    kv: Form,
    out: Form,
    sinks: Form,
    cast_q: bool,
}

fn form_set(tag: &'static str, [q, kv, out, sinks]: [Form; 4], cast_q: bool) -> FormSet {
    FormSet {
        tag,
        q,
        kv,
        out,
        sinks,
        cast_q,
    }
}

/// CPU-only lowering checks for `metal_ds41_dual_tx`.
pub fn check_lowering() {
    let forms = [
        form_set("f32_bf16", [F32_FORM, BF16_FORM, F32_FORM, F32_FORM], false),
        form_set(
            "bf16_all",
            [BF16_FORM, BF16_FORM, BF16_FORM, BF16_FORM],
            false,
        ),
        form_set("f32_all", [F32_FORM, F32_FORM, F32_FORM, F32_FORM], false),
        form_set(
            "bf16_f32kv",
            [BF16_FORM, F32_FORM, BF16_FORM, BF16_FORM],
            false,
        ),
    ];
    for ratio in [1u32, 2] {
        let g = dual_graph(DualCfg::flash(ratio, 4096, 2048));
        for f in &forms {
            let mut pins = Pins::default().kept(f.kv).activations(f.q).outputs(f.out);
            pins.weights = f.sinks;
            let dev = g17d_dev(pins);
            let bf16_kv = f.kv.name() == "bf16";
            let cases: &[(u64, bool, &str, bool)] = if bf16_kv {
                &[
                    (1, true, "dual_tx_32_bk16", true),
                    (7, true, "dual_tx_64_bk16", true),
                    (33, true, "dual_tx_32_bk64", true),
                    (64, false, "dual_tx_32_bk64", false),
                    (2048, false, "dual_tx_64_bk64_u16", false),
                ]
            } else {
                &[
                    (1, true, "dual_tx_32_bk16", true),
                    (7, true, "dual_tx_64_bk16", true),
                    (64, true, "dual_tx_64_bk32r", true),
                    (2048, false, "dual_tx_64_bk64_u16", false),
                ]
            };
            for &(rows, merge, entry, want_cast) in cases {
                let sz = [(Rows, rows), (Context, 4096)];
                let plan = lower(&g, 0, &sz, &dev).unwrap();
                check_plan(&plan, rows, merge, entry, &format!("r{ratio}_{}", f.tag));
                assert_eq!(
                    has_step(&plan, CAST),
                    want_cast,
                    "r{ratio}_{} r={rows}",
                    f.tag
                );
                assert!(!has_step(&plan, "widen"), "r{ratio}_{} r={rows}", f.tag);
            }
        }
        // Paged layout and optional tuning knobs.
        let mut paged = g17d_dev(Pins::default().kept(BF16_FORM));
        paged.kept = kept::named("paged16").expect("paged16 layout");
        let p_pg = lower(&g, 0, &[(Rows, 7), (Context, 4096)], &paged).unwrap();
        check_plan(&p_pg, 7, true, "dual_tx_64_bk16", &format!("r{ratio}_pg"));

        let nocast_dev = tuned(
            &g17d_dev(Pins::default().kept(BF16_FORM)),
            &[
                "metal_ds41_dual_tx:bk32_min_rows=65536",
                "metal_ds41_dual_tx:cast_q=0",
            ],
        );
        let p_bk16 = lower(&g, 0, &[(Rows, 2048), (Context, 4096)], &nocast_dev).unwrap();
        check_plan(&p_bk16, 2048, false, "dual_tx_64_bk16", "bk16_nocast");
        assert!(!has_step(&p_bk16, CAST));

        let s16_dev = tuned(
            &g17d_dev(Pins::default().kept(BF16_FORM)),
            &[
                "metal_ds41_dual_tx:bk32_min_rows=65536",
                "metal_ds41_dual_tx:bk16_sgs16=1",
            ],
        );
        let p_s16 = lower(&g, 0, &[(Rows, 2048), (Context, 4096)], &s16_dev).unwrap();
        check_plan(&p_s16, 2048, false, "dual_tx_64_bk16w", "bk16_sgs16");

        let bk32r_dev = tuned(
            &g17d_dev(Pins::default().kept(BF16_FORM)),
            &["metal_ds41_dual_tx:bk32_w=2"],
        );
        let p_bk32r = lower(&g, 0, &[(Rows, 2048), (Context, 4096)], &bk32r_dev).unwrap();
        check_plan(&p_bk32r, 2048, false, "dual_tx_64_bk32r", "bk32_w2");
        assert!(has_step(&p_bk32r, CAST));

        let gh64_dev = tuned(
            &g17d_dev(Pins::default().kept(BF16_FORM)),
            &["metal_ds41_dual_tx:gh32_max_rows=0"],
        );
        let p_gh64 = lower(&g, 0, &[(Rows, 1), (Context, 4096)], &gh64_dev).unwrap();
        check_plan(&p_gh64, 1, true, "dual_tx_64_bk16", "gh64_decode");

        // Metal 3 without tensor_ops must not select dual_tx.
        let m4 = Device::guess(&host())
            .on(m4_pro(true))
            .pinned(Pins::default().kept(BF16_FORM));
        let p_m4 = lower(&g, 0, &[(Rows, 7), (Context, 4096)], &m4).unwrap();
        assert!(!has_step(&p_m4, RULE));
    }
    // 32-head models select dual_tx_32_bk16.
    let mut cfg32 = DualCfg::flash(2, 1024, 128);
    cfg32.heads = 32;
    let g32 = dual_graph(cfg32);
    let dev32 = g17d_dev(Pins::default().kept(BF16_FORM));
    let p32 = lower(&g32, 0, &[(Rows, 1), (Context, 1024)], &dev32).unwrap();
    check_plan(&p32, 1, true, "dual_tx_32_bk16", "h32");
}

fn fill_t(shape: Vec<usize>, rng: &mut Noise, scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * scale).collect())
}

fn build_ids(rows: usize, stride: usize, positions: &[u32], ratio: u32, rng: &mut Noise) -> Tensor {
    let mut out = vec![u32::MAX; rows * stride];
    for (r, &pos) in positions.iter().enumerate() {
        let klen = (pos + 1) / ratio;
        let row = &mut out[r * stride..(r + 1) * stride];
        if klen == 0 {
            continue;
        }
        for (i, slot) in row.iter_mut().enumerate() {
            if i % 7 == 0 {
                *slot = u32::MAX;
            } else if i % 11 == 0 {
                *slot = klen + (i as u32 % 5);
            } else {
                let raw = (rng.draw().abs() * 10_000.0) as u32;
                *slot = raw % klen;
            }
        }
    }
    Tensor::u32(vec![rows, stride], out)
}

struct ParityCtx<'a> {
    g: &'a Graph,
    cfg: DualCfg,
    dev: &'a Device,
    settings: &'a tessera_lower::Settings,
    sinks_w: &'a Tensor,
    sinks_ref: &'a Tensor,
    store: Store,
    runner: Option<Box<dyn tessera_run::Run>>,
    tag: String,
}

impl<'a> ParityCtx<'a> {
    fn step(&mut self, slots: Vec<u32>, positions: Vec<u32>, rng: &mut Noise, want_merge: bool) {
        let rows = slots.len();
        let inputs = [
            fill_t(
                vec![rows, self.cfg.heads as usize, self.cfg.dim as usize],
                rng,
                0.25,
            ),
            fill_t(vec![rows, 1, self.cfg.dim as usize], rng, 0.25),
            fill_t(vec![rows, self.cfg.dim as usize], rng, 0.25),
            build_ids(
                rows,
                self.cfg.id_stride as usize,
                &positions,
                self.cfg.ratio,
                rng,
            ),
            Tensor::u32(vec![rows], slots.clone()),
            Tensor::u32(vec![rows], positions.clone()),
        ];
        let want = run_kept(
            self.g,
            std::slice::from_ref(self.sinks_ref),
            &mut self.store,
            0,
            &inputs,
        )
        .unwrap();
        let sz = [(Rows, rows as u64), (Context, self.cfg.cap)];
        let plan = lower(self.g, 0, &sz, self.dev).unwrap();
        let step = rule_step(&plan, RULE, Some(RULE));
        assert_eq!(has_step(&plan, MERGE), want_merge, "{} r={rows}", self.tag);
        assert_eq!(
            step.kernel.sizes()[5] > 1,
            want_merge,
            "{} r={rows}",
            self.tag
        );
        let got = advance(
            &mut self.runner,
            plan,
            self.settings,
            Some(self.sinks_w),
            &inputs,
        )
        .remove(0);
        let (gf, wf) = (to_f32(&got), want[0].floats().unwrap());
        assert!(
            gf.iter().all(|v| v.is_finite()),
            "{} r={rows} non-finite",
            self.tag
        );
        let row_len = (self.cfg.heads * self.cfg.dim) as usize;
        for r in 0..rows {
            let o = r * row_len;
            if u64::from(slots[r]) >= self.cfg.seqs || u64::from(positions[r]) >= self.cfg.cap {
                let max_z = gf[o..o + row_len]
                    .iter()
                    .fold(0.0f32, |m, v| m.max(v.abs()));
                assert_eq!(max_z, 0.0, "{} r={rows} oob row={r}", self.tag);
            }
        }
        let off = max_abs_diff(&gf, wf);
        let cos = cosine_f32(&gf, wf);
        assert!(
            off < 5e-2 && cos > 0.999,
            "{} r={rows}: off={off:e} cos={cos}",
            self.tag
        );
    }
}

/// Metal 4 GPU parity for `metal_ds41_dual_tx` against `tessera_interp`.
pub fn check_parity() {
    let Some(settings) = metal_bf16() else {
        return;
    };
    let base = Device::guess(&settings);
    if !base.platform.limits.tensor_ops {
        return;
    }
    let mut rng = Noise(0xD541_7001);
    for ratio in [1u32, 2] {
        let cfg = DualCfg::flash(ratio, 256, 128);
        let g = dual_graph(cfg);
        let mut sink_vals: Vec<f32> = (0..cfg.heads).map(|_| rng.draw() * 2.0).collect();
        *sink_vals.last_mut().unwrap() = f32::NEG_INFINITY;
        let sinks_f32 = Tensor::f32(vec![cfg.heads as usize], sink_vals.clone());
        let sinks_bf_ref = Tensor::f32(vec![cfg.heads as usize], BF16_FORM.roundtrip(&sink_vals));

        let pin_cases = [
            form_set("f32_bf16", [F32_FORM, BF16_FORM, F32_FORM, F32_FORM], true),
            form_set(
                "bf16_all",
                [BF16_FORM, BF16_FORM, BF16_FORM, BF16_FORM],
                false,
            ),
            form_set(
                "f32_nocast",
                [F32_FORM, F32_FORM, F32_FORM, F32_FORM],
                false,
            ),
        ];
        for f in &pin_cases {
            let mut pins = Pins::default().kept(f.kv).activations(f.q).outputs(f.out);
            pins.weights = f.sinks;
            let mut dev = base.clone().pinned(pins);
            if !f.cast_q && f.q.name() == "f32" {
                dev = tuned(&dev, &["metal_ds41_dual_tx:cast_q=0"]);
            }
            let sinks_ref = if f.sinks.name() == "bf16" {
                &sinks_bf_ref
            } else {
                &sinks_f32
            };
            let mut ctx = ParityCtx {
                g: &g,
                cfg,
                dev: &dev,
                settings: &settings,
                sinks_w: &sinks_f32,
                sinks_ref,
                store: Store::default(),
                runner: None,
                tag: format!("r{ratio}_{}", f.tag),
            };
            // 128-row prefill (splits=1), includes positions < window.
            ctx.step(vec![0; 128], (0..128).collect(), &mut rng, false);
            // 7-row decode (splits>1) across two slots.
            ctx.step(
                vec![0, 0, 0, 1, 1, 1, 0],
                vec![128, 129, 130, 0, 1, 2, 131],
                &mut rng,
                true,
            );
            // 1-row decode (splits>1) after window fills.
            ctx.step(vec![0], vec![132], &mut rng, true);
            // Out-of-range slot and pos zero out.
            let oob_slots = vec![2u32, 0];
            let oob_pos = vec![5u32, 300];
            let oob_in = [
                fill_t(
                    vec![2, cfg.heads as usize, cfg.dim as usize],
                    &mut rng,
                    0.25,
                ),
                fill_t(vec![2, 1, cfg.dim as usize], &mut rng, 0.25),
                fill_t(vec![2, cfg.dim as usize], &mut rng, 0.25),
                build_ids(2, cfg.id_stride as usize, &[0, 0], cfg.ratio, &mut rng),
                Tensor::u32(vec![2], oob_slots),
                Tensor::u32(vec![2], oob_pos),
            ];
            let plan = lower(&g, 0, &[(Rows, 2), (Context, cfg.cap)], &dev).unwrap();
            let got =
                advance(&mut ctx.runner, plan, &settings, Some(&sinks_f32), &oob_in).remove(0);
            let max_z = to_f32(&got).iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert_eq!(max_z, 0.0, "{} oob zero check", ctx.tag);
        }
        // Also verify knob-selected prefill and split-K variants.
        for (vtag, knobs, want_merge) in [
            (
                "bk16",
                &["metal_ds41_dual_tx:bk32_min_rows=65536"][..],
                false,
            ),
            (
                "bk16_s16",
                &[
                    "metal_ds41_dual_tx:bk32_min_rows=65536",
                    "metal_ds41_dual_tx:bk16_sgs16=1",
                ][..],
                false,
            ),
            (
                "bk64_sk",
                &["metal_ds41_dual_tx:bk32_w=3", "metal_ds41_dual_tx:splits=3"][..],
                true,
            ),
            (
                "bk64_sk_nocast",
                &[
                    "metal_ds41_dual_tx:bk32_w=3",
                    "metal_ds41_dual_tx:splits=3",
                    "metal_ds41_dual_tx:cast_q=0",
                ][..],
                true,
            ),
        ] {
            let pins = Pins::default().kept(BF16_FORM);
            let dev = tuned(&base.clone().pinned(pins), knobs);
            let mut ctx = ParityCtx {
                g: &g,
                cfg,
                dev: &dev,
                settings: &settings,
                sinks_w: &sinks_f32,
                sinks_ref: &sinks_f32,
                store: Store::default(),
                runner: None,
                tag: format!("r{ratio}_{vtag}"),
            };
            ctx.step(vec![0; 128], (0..128).collect(), &mut rng, want_merge);
        }
    }
}
