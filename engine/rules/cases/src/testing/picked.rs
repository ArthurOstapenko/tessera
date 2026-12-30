//! Picked MXFP4 matmul graphs and their host reference.

use super::cuda::{push_weight, step_entry};
use super::logits;
use super::mx4::io_pins;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, Graph, NodeId, Op, Placement, Port, Role, Select, TensorType, View,
};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Device, Settings, lower};
use tessera_run::open;
use tessera_testkit::graphs::{push_node, push_picked_entry, push_relu2};

/// A picked MXFP4 matmul shape, slice and flags.
#[derive(Clone, Copy, Debug)]
pub struct PickSpec {
    pub experts: u64,
    pub top_k: u64,
    pub n: u64,
    pub k: u64,
    pub stride: u64,
    pub offset: u64,
    pub repeat: bool,
    pub bf16: bool,
    pub relu2: bool,
    pub ep_split: bool,
}

impl PickSpec {
    pub const fn new(experts: u64, top_k: u64, n: u64, k: u64) -> Self {
        Self {
            experts,
            top_k,
            n,
            k,
            stride: n,
            offset: 0,
            repeat: true,
            bf16: false,
            relu2: false,
            ep_split: false,
        }
    }
    /// Weight rows `stride` with the slice at `offset`.
    pub const fn sl(mut self, stride: u64, offset: u64) -> Self {
        (self.stride, self.offset) = (stride, offset);
        self
    }
    /// Flags: 1 bf16, 2 relu2, 4 EP, 8 no repeat.
    pub const fn fl(mut self, mask: u8) -> Self {
        (self.bf16, self.relu2, self.ep_split, self.repeat) =
            (mask & 1 != 0, mask & 2 != 0, mask & 4 != 0, mask & 8 == 0);
        self
    }
}

fn gather_mm(
    g: &mut Graph,
    x: NodeId,
    w: NodeId,
    ids: NodeId,
    (row, tk, n, k): (DimExpr, DimExpr, DimExpr, DimExpr),
    dt: DType,
) -> NodeId {
    let pick_ty = TensorType::new(vec![row.clone(), tk.clone(), n.clone(), k], dt);
    let w_pick = push_node(g, Op::Select(Select::Gather), vec![w, ids], pick_ty);
    push_node(
        g,
        Op::Matmul,
        vec![x, w_pick],
        TensorType::new(vec![row, tk, n], dt),
    )
}

fn add_weight(g: &mut Graph, name: &str, shape: Vec<DimExpr>, dt: DType, ep: bool) -> NodeId {
    let mut ty = TensorType::new(shape, dt);
    if ep {
        ty.placement = Placement::Split { axis: 0, groups: 0 };
    }
    push_weight(g, &[name], ty)
}

fn push_inputs(g: &mut Graph, x_ty: &TensorType, ids_ty: &TensorType) -> (NodeId, NodeId) {
    let x = push_node(g, Op::Input { entry: 0, port: 0 }, vec![], x_ty.clone());
    let ids = push_node(g, Op::Input { entry: 0, port: 1 }, vec![], ids_ty.clone());
    (x, ids)
}

fn push_entry(g: &mut Graph, x_ty: TensorType, ids_ty: TensorType, out: NodeId) {
    let ids = Port {
        role: Role::Tokens,
        ty: ids_ty,
    };
    push_picked_entry(g, logits(x_ty), ids, out);
}

/// Picked matmul graph for `s`, with bounded or fixed rows.
pub fn picked_graph(s: PickSpec, fixed_rows: Option<u64>) -> Graph {
    let dt = if s.bf16 { DType::Bf16 } else { DType::F32 };
    let dims = fixed_rows
        .is_none()
        .then(|| Dim::bounded(Rows, 4096))
        .into_iter()
        .collect();
    let mut g = Graph::new(dims);
    let row = fixed_rows.map_or_else(|| DimExpr::from(Rows), DimExpr::Const);
    let tk = DimExpr::Const(s.top_k);
    let (k_d, n_d) = (DimExpr::Const(s.k), DimExpr::Const(s.n));
    let x_shape = if s.repeat {
        vec![row.clone(), k_d.clone()]
    } else {
        vec![row.clone(), tk.clone(), k_d.clone()]
    };
    let (x_ty, ids_ty) = (
        TensorType::new(x_shape, dt),
        TensorType::new(vec![row.clone(), tk.clone()], DType::U32),
    );
    let (x_in, ids_in) = push_inputs(&mut g, &x_ty, &ids_ty);
    let ex = DimExpr::Const(s.experts);
    let w = add_weight(
        &mut g,
        "w",
        vec![ex.clone(), DimExpr::Const(s.stride), k_d.clone()],
        dt,
        s.ep_split,
    );
    let w_src = if s.offset != 0 || s.stride != s.n {
        let sl = View::Slice {
            axis: 1,
            start: DimExpr::Const(s.offset),
            len: n_d.clone(),
        };
        let ty = TensorType::new(vec![ex, n_d.clone(), k_d.clone()], dt);
        push_node(&mut g, Op::View(sl), vec![w], ty)
    } else {
        w
    };
    let mm = gather_mm(
        &mut g,
        x_in,
        w_src,
        ids_in,
        (row.clone(), tk.clone(), n_d.clone(), k_d),
        dt,
    );
    let out = if s.relu2 {
        push_relu2(&mut g, mm, TensorType::new(vec![row, tk, n_d], dt))
    } else {
        mm
    };
    push_entry(&mut g, x_ty, ids_ty, out);
    g
}

/// Picked up, ReLU^2 and down matmuls over shared ids.
pub fn picked_relu2_moe(
    experts: u64,
    top_k: u64,
    hidden: u64,
    ffn: u64,
    bf16: bool,
    ep: bool,
) -> Graph {
    let dt = if bf16 { DType::Bf16 } else { DType::F32 };
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096)]);
    let (row, tk) = (DimExpr::from(Rows), DimExpr::Const(top_k));
    let (h_d, f_d, ex) = (
        DimExpr::Const(hidden),
        DimExpr::Const(ffn),
        DimExpr::Const(experts),
    );
    let x_ty = TensorType::new(vec![row.clone(), h_d.clone()], dt);
    let ids_ty = TensorType::new(vec![row.clone(), tk.clone()], DType::U32);
    let (x_in, ids_in) = push_inputs(&mut g, &x_ty, &ids_ty);
    let w_up = add_weight(
        &mut g,
        "up",
        vec![ex.clone(), f_d.clone(), h_d.clone()],
        dt,
        ep,
    );
    let w_down = add_weight(&mut g, "down", vec![ex, h_d.clone(), f_d.clone()], dt, ep);
    let up_mm = gather_mm(
        &mut g,
        x_in,
        w_up,
        ids_in,
        (row.clone(), tk.clone(), f_d.clone(), h_d.clone()),
        dt,
    );
    let up_sq = push_relu2(
        &mut g,
        up_mm,
        TensorType::new(vec![row.clone(), tk.clone(), f_d.clone()], dt),
    );
    let dn_mm = gather_mm(&mut g, up_sq, w_down, ids_in, (row, tk, h_d, f_d), dt);
    push_entry(&mut g, x_ty, ids_ty, dn_mm);
    g
}

/// Host reference for `picked_graph`. Out-of-rank ids give zero.
pub fn picked_reference(
    w_f32: &[f32],
    x_f32: &[f32],
    ids: &[u32],
    s: PickSpec,
    tok_rows: usize,
    (first, local_count): (usize, usize),
) -> Vec<f32> {
    let rows = tok_rows * s.top_k as usize;
    let (n, k, stride, offset) = (
        s.n as usize,
        s.k as usize,
        s.stride as usize,
        s.offset as usize,
    );
    let repeat = if s.repeat { s.top_k as usize } else { 1 };
    let mut out = vec![0.0f32; rows * n];
    for row in 0..rows {
        let raw = ids[row] as usize;
        if raw < first || (raw - first) >= local_count {
            continue;
        }
        let id = raw - first;
        let x_base = (row / repeat) * k;
        for col in 0..n {
            let w_base = (id * stride + offset + col) * k;
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += x_f32[x_base + i] * w_f32[w_base + i];
            }
            if s.relu2 {
                if s.bf16 {
                    acc = BF16_FORM.roundtrip(&[acc])[0];
                }
                let r = acc.max(0.0);
                acc = r * r;
            }
            if s.bf16 {
                acc = BF16_FORM.roundtrip(&[acc])[0];
            }
            out[row * n + col] = acc;
        }
    }
    out
}

/// `vals` as BF16 bytes when `bf16`, else as f32.
pub fn act_in(shape: Vec<usize>, vals: &[f32], bf16: bool) -> Tensor {
    if bf16 {
        Tensor::from_bytes(shape, DType::Bf16, &BF16_FORM.pack(vals))
    } else {
        Tensor::f32(shape, vals.to_vec())
    }
}

/// Lowers, checks `want_entry`, and runs `s` on CUDA.
pub fn run_cuda_picked(
    settings: &Settings,
    s: PickSpec,
    (tok_rows, rank): (usize, Option<(usize, u32)>),
    w_packed: &[u8],
    x_raw: &[f32],
    ids: &[u32],
    want_entry: &str,
) -> Vec<f32> {
    let mut dev = Device::guess(settings).pinned(io_pins(named("mxfp4").unwrap(), s.bf16));
    if let Some((ranks, r)) = rank {
        dev = dev.ranked(vec![0; ranks]).as_rank(r);
    }
    let g = picked_graph(s, None);
    let plan = lower(&g, 0, &[(Rows, tok_rows as u64)], &dev).expect("lower");
    let got: Vec<_> = plan
        .steps
        .iter()
        .map(|st| (st.rule, step_entry(st)))
        .collect();
    let want = ("cuda_picked_mxfp4", want_entry);
    assert!(got.contains(&want), "expected {want_entry}, got {got:?}");
    let x_shape = if s.repeat {
        vec![tok_rows, s.k as usize]
    } else {
        vec![tok_rows, s.top_k as usize, s.k as usize]
    };
    let x_in = act_in(x_shape, x_raw, s.bf16);
    let ids_in = Tensor::u32(vec![tok_rows, s.top_k as usize], ids.to_vec());
    let mut rt = open(plan, settings).expect("open");
    rt.load_packed(0, w_packed).expect("load_packed w");
    rt.run(&[x_in.view(), ids_in.view()])
        .expect("run")
        .remove(0)
        .view()
        .to_f32()
        .expect("to_f32")
}

/// Picked MXFP4 matmul with optional softcap and ReLU^2 post-op.
fn moe_picked_cap(s: PickSpec, cap: Option<f32>) -> Graph {
    use tessera_graph::{Act, Row, Stage};

    let mut g = picked_graph(s, None);
    let Some(c) = cap else {
        return g;
    };
    let mut out = g.entries[0].outputs[0].node;
    let ty = g.nodes[out.0 as usize].ty.clone();
    if c > 0.0 {
        for st in [
            Stage::Scale(c.recip()),
            Stage::Act(Act::Tanh),
            Stage::Scale(c),
        ] {
            out = push_node(&mut g, Op::Row(Row(vec![st])), vec![out], ty.clone());
        }
    }
    let out = push_relu2(&mut g, out, ty);
    g.entries[0].outputs[0].node = out;
    g
}

/// Picked SwiGLU MoE graph with optional clamp and down proj.
fn swiglu_picked(
    experts: u64,
    k: u64,
    n: u64,
    top_k: u64,
    lim: Option<f32>,
    with_down: bool,
) -> Graph {
    use tessera_graph::DimName::{Experts, Ffn, Hidden, TopK};
    use tessera_graph::{Act, EntryKind};
    use tessera_trace::{Gated, Linears, Model};

    let mut dims = vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(Experts, experts),
        Dim::fixed(Hidden, k),
        Dim::fixed(Ffn, n),
    ];
    if top_k > 1 {
        dims.push(Dim::fixed(TopK, top_k));
    }
    let m = Model::new(dims);
    let bank = Gated::<Linears>::declare_parts(
        &m,
        &mut Vec::new(),
        &[Experts.into(), Hidden.into(), Ffn.into()],
        &[Experts.into(), Ffn.into(), Hidden.into()],
    );
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let id_ty = if top_k > 1 {
        TensorType::new([Rows, TopK], DType::U32)
    } else {
        TensorType::new([Rows], DType::U32)
    };
    let [x, ids] = m.entry(EntryKind::Forward, [logits(x_ty), logits(id_ty)]);
    let g = x.matmul_rows(&m.pick(&bank.gate, &ids));
    let u = x.matmul_rows(&m.pick(&bank.up, &ids));
    let inner = match lim {
        Some(c) => g.min(c).act(Act::Silu).mul(&u.min(c).max(-c)),
        None => g.act(Act::Silu).mul(&u),
    };
    let out = if with_down {
        inner.matmul_rows(&m.pick(&bank.down, &ids))
    } else {
        inner
    };
    m.finish([(Role::Logits, &out)])
}

struct MoeParityCtx<'a> {
    cfg: &'a Settings,
    form: &'a dyn tessera_lower::form::Load,
    rng: &'a mut tessera_testkit::Noise,
}

impl MoeParityCtx<'_> {
    fn check(
        &mut self,
        plan: tessera_lower::Plan,
        g: &Graph,
        (rows, top_k): (u64, u64),
        ids: Vec<u32>,
        (max_off, min_cos): (f32, f32),
        tag: &str,
    ) {
        use super::{rounded, run_floats};
        use tessera_interp::run;
        use tessera_testkit::{cosine_f32, fill, max_abs_diff, weights};

        let kept: Vec<Tensor> = weights(g, self.rng)
            .iter()
            .map(|t| rounded(self.form, t))
            .collect();
        let x = fill(g, &g.entries[0].inputs[0].ty, &[(Rows, rows)], self.rng).unwrap();
        let id_shape = if top_k > 1 {
            vec![rows as usize, top_k as usize]
        } else {
            vec![rows as usize]
        };
        let ins = [x, Tensor::u32(id_shape, ids)];
        let want_t = run(g, &kept, 0, &ins).unwrap().remove(0);
        let got_t = run_floats(plan, self.cfg, &kept, &ins);
        let (got, want) = (got_t.floats().unwrap(), want_t.floats().unwrap());
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1.0);
        let (off, cos) = (max_abs_diff(got, want) / scale, cosine_f32(got, want));
        assert!(
            off < max_off && cos > min_cos,
            "{tag}: off {off:e} cos {cos}"
        );
    }
}

/// Checks Metal 4 MXFP4 MoE selection on `applegpu_g17d`.
pub fn moe_g17d_select() {
    use super::{m4_pro, m5_max, names, tuned};
    use tessera_lower::{Compute, Pins};

    let form = named("mxfp4").unwrap();
    let mut g17 = m5_max();
    g17.arch = "applegpu_g17d".into();
    g17.name = "Apple M5 Ultra".into();
    g17.units = 80;
    g17.bandwidth = 1228e9;
    g17.limits.msl_bfloat = true;
    let dev = Device::guess(&Settings::default())
        .on(g17)
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16);
    let fast_nr = |step: &tessera_lower::Step| {
        step.kernel.launches(step)[0]
            .args
            .last()
            .and_then(|a| a.u32())
    };
    // Default g17d disables grp streaming and uses NAX above floors.
    let g_down = picked_graph(PickSpec::new(128, 3, 5120, 2304), None);
    for rows in [1u64, 5, 8, 20] {
        assert_eq!(
            names(&lower(&g_down, 0, &[(Rows, rows)], &dev).unwrap()),
            ["moe_metal_mxfp4"],
            "default down rows={rows}"
        );
    }
    for rows in [25u64, 40] {
        let p = lower(&g_down, 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(names(&p), ["picked_metal_group", "moe_metal_tx_mxfp4"]);
        assert_eq!(p.steps[1].kernel.source().entry(), "pm_mxfp4_tx8");
        assert_eq!(fast_nr(&p.steps[1]), Some(0), "down fast_nr rows={rows}");
    }
    // Opt-in `grp_max_rpe_x10=25` enables grouped streaming for sparse slots.
    let d_grp = tuned(&dev, &["moe_metal:grp_max_rpe_x10=25"]);
    assert_eq!(
        names(&lower(&g_down, 0, &[(Rows, 1)], &d_grp).unwrap()),
        ["moe_metal_mxfp4"]
    );
    for rows in [5u64, 8, 20, 40] {
        let p = lower(&g_down, 0, &[(Rows, rows)], &d_grp).unwrap();
        assert_eq!(
            names(&p),
            ["picked_metal_group", "moe_metal_grp_mxfp4"],
            "grp down rows={rows}"
        );
        assert_eq!(p.steps[1].kernel.source().entry(), "pm_mxfp4_grp");
    }
    let p_dn60 = lower(
        &g_down,
        0,
        &[(Rows, 20)],
        &tuned(&dev, &["moe_metal:down_pf_min_rows=60"]),
    )
    .unwrap();
    assert_eq!(names(&p_dn60), ["picked_metal_group", "moe_metal_tx_mxfp4"]);
    assert_eq!(fast_nr(&p_dn60.steps[1]), Some(0));
    let p_gm20 = lower(
        &g_down,
        0,
        &[(Rows, 5)],
        &tuned(&d_grp, &["moe_metal:grp_min_rows=20"]),
    )
    .unwrap();
    assert_eq!(names(&p_gm20), ["moe_metal_mxfp4"]);
    let g_gate = picked_graph(PickSpec::new(128, 3, 2304, 5120), None);
    assert_eq!(
        names(&lower(&g_gate, 0, &[(Rows, 1)], &dev).unwrap()),
        ["moe_metal_mxfp4"]
    );
    let p15 = lower(
        &g_gate,
        0,
        &[(Rows, 5)],
        &tuned(&dev, &["moe_metal:pf_min_rows=12"]),
    )
    .unwrap();
    assert_eq!(
        names(&p15),
        [
            "picked_metal_group",
            "moe_metal_tx_mxfp4",
            "block_metal_reduce"
        ]
    );
    assert_eq!(p15.steps[1].kernel.source().entry(), "pm_mxfp4_tx8");
    // Fused SwiGLU defaults to NAX, opt-in grp shares one group.
    for lim in [None, Some(10.0f32)] {
        let g_ffn = swiglu_picked(128, 5120, 2304, 3, lim, true);
        for rows in [5u64, 8, 20, 40] {
            let p = lower(&g_ffn, 0, &[(Rows, rows)], &d_grp).unwrap();
            assert_eq!(
                names(&p),
                [
                    "picked_metal_group",
                    "moe_metal_gu_grp_mxfp4",
                    "moe_metal_grp_mxfp4"
                ],
                "rows={rows} lim={lim:?}"
            );
            assert_eq!(p.steps[1].kernel.source().entry(), "pm_mxfp4_gu_grp");
            assert_eq!(p.steps[2].kernel.source().entry(), "pm_mxfp4_grp");
        }
        let p_dense = lower(&g_ffn, 0, &[(Rows, 128)], &d_grp).unwrap();
        assert_eq!(
            names(&p_dense),
            [
                "picked_metal_group",
                "moe_metal_tx_gu_mxfp4",
                "moe_metal_tx_mxfp4"
            ],
            "dense lim={lim:?}"
        );
        let p20_tx = lower(&g_ffn, 0, &[(Rows, 20)], &dev).unwrap();
        assert_eq!(
            names(&p20_tx),
            [
                "picked_metal_group",
                "moe_metal_tx_gu_mxfp4",
                "moe_metal_mxfp4"
            ],
            "default rows=20 lim={lim:?}"
        );
        assert_eq!(p20_tx.steps[1].kernel.source().entry(), "pm_mxfp4_gu_tx8");
        assert_eq!(fast_nr(&p20_tx.steps[1]), Some(0));
        let p40_tx = lower(&g_ffn, 0, &[(Rows, 40)], &dev).unwrap();
        assert_eq!(
            names(&p40_tx),
            [
                "picked_metal_group",
                "moe_metal_tx_gu_mxfp4",
                "moe_metal_tx_mxfp4"
            ],
            "default rows=40 lim={lim:?}"
        );
    }
    // Knobs `gu_fuse=0` and `tx_fast_nr` override fusion and fast GEMV.
    let g_gu = swiglu_picked(128, 5120, 2304, 3, Some(10.0), false);
    let p_off = lower(
        &g_gu,
        0,
        &[(Rows, 20)],
        &tuned(&dev, &["moe_metal:gu_fuse=0"]),
    )
    .unwrap();
    assert!(
        !names(&p_off).contains(&"moe_metal_tx_gu_mxfp4")
            && !names(&p_off).contains(&"moe_metal_gu_grp_mxfp4")
    );
    let p_fn4 = lower(
        &g_gu,
        0,
        &[(Rows, 20)],
        &tuned(&dev, &["moe_metal:tx_fast_nr=4"]),
    )
    .unwrap();
    assert_eq!(p_fn4.steps[1].kernel.source().entry(), "pm_mx4_gu8_f");
    assert_eq!(fast_nr(&p_fn4.steps[1]), Some(4));
    let p_dn_fn4 = lower(
        &g_down,
        0,
        &[(Rows, 40)],
        &tuned(&dev, &["moe_metal:tx_fast_nr=4"]),
    )
    .unwrap();
    assert_eq!(p_dn_fn4.steps[1].kernel.source().entry(), "pm_mx4_tx8_f");
    assert_eq!(fast_nr(&p_dn_fn4.steps[1]), Some(4));
    // Split-K grouped MXFP4 with clamped ReLU^2 lowers via knob override.
    let g_sk_big = moe_picked_cap(PickSpec::new(128, 3, 2304, 5120), Some(7.0));
    let p_sk_big = lower(
        &g_sk_big,
        0,
        &[(Rows, 5)],
        &tuned(&dev, &["moe_metal:pf_min_rows=12"]),
    )
    .unwrap();
    assert_eq!(
        names(&p_sk_big),
        [
            "picked_metal_group",
            "moe_metal_tx_mxfp4",
            "block_metal_reduce"
        ]
    );
    let g_sk = moe_picked_cap(PickSpec::new(8, 3, 73, 128).sl(96, 5), Some(7.0));
    let d_sk = tuned(
        &dev.clone()
            .without("moe_metal_mxfp4")
            .without("moe_metal_pf_mxfp4"),
        &[
            "moe_metal:pf_min_rows=8",
            "moe_metal:pf_min_rpe_x10=1",
            "moe_metal:tx_splits=3",
        ],
    );
    let p_sk = lower(&g_sk, 0, &[(Rows, 6)], &d_sk).unwrap();
    assert_eq!(
        names(&p_sk),
        [
            "picked_metal_group",
            "moe_metal_tx_mxfp4",
            "block_metal_reduce"
        ]
    );
    // Non-tensor Metal 3 GPUs keep the `moe_metal_pf_mxfp4` fallback.
    let g_m4 = moe_picked_cap(PickSpec::new(512, 10, 1024, 3072), Some(7.0));
    let d_m4 = Device::guess(&Settings::default())
        .on(m4_pro(false))
        .pinned(Pins::all(form));
    let p_m4 = lower(&g_m4, 0, &[(Rows, 256)], &d_m4).unwrap();
    assert_eq!(names(&p_m4), ["picked_metal_group", "moe_metal_pf_mxfp4"]);
    assert_eq!(p_m4.steps[1].kernel.source().entry(), "pm_mxfp4_pf8");
}

/// Checks Metal 4 MXFP4 NAX, SwiGLU, grouped, and split-K parity.
pub fn moe_gu_parity() {
    use super::metal::metal;
    use super::{names, tuned};
    use tessera_lower::{Compute, Pins};
    use tessera_testkit::Noise;

    let Some(cfg) = metal() else { return };
    let base = Device::guess(&cfg);
    if !base.platform.limits.tensor_ops || !base.platform.limits.msl_bfloat {
        return;
    }
    let form = named("mxfp4").unwrap();
    let mut rng = Noise(211);
    let mut ctx = MoeParityCtx {
        cfg: &cfg,
        form,
        rng: &mut rng,
    };
    let dev = base.pinned(Pins::all(form)).with_compute(Compute::Bf16);
    for (experts, rows, k, n, top_k, lim, knobs) in [
        (
            8u64,
            6u64,
            128u64,
            53u64,
            3u64,
            Some(10.0f32),
            &[
                "moe_metal:gu_fuse=1",
                "moe_metal:pf_min_rows=8",
                "moe_metal:pf_min_rpe_x10=1",
                "moe_metal:grp_max_rpe_x10=0",
            ][..],
        ),
        (
            8,
            16,
            128,
            96,
            2,
            None,
            &[
                "moe_metal:gu_fuse=1",
                "moe_metal:pf_min_rows=16",
                "moe_metal:force_bm=16",
            ],
        ),
        (
            4,
            32,
            64,
            72,
            2,
            Some(7.0),
            &["moe_metal:gu_fuse=1", "moe_metal:force_bm=32"],
        ),
    ] {
        let g = swiglu_picked(experts, k, n, top_k, lim, false);
        let ids = (0..(rows * top_k) as usize)
            .map(|i| {
                if i % 13 == 12 {
                    (experts + 1) as u32
                } else {
                    ((i * 3 + 1) % experts as usize) as u32
                }
            })
            .collect();
        let plan = lower(&g, 0, &[(Rows, rows)], &tuned(&dev, knobs)).unwrap();
        assert!(
            names(&plan).contains(&"moe_metal_tx_gu_mxfp4"),
            "{:?}",
            names(&plan)
        );
        let tag = format!("rows={rows} n={n}");
        ctx.check(plan, &g, (rows, top_k), ids, (5e-2, 0.999), &tag);
    }
    // Hybrid `tx_fast_nr=4` (`nr=1..4` plus `nr>4`) vs `tx_fast_nr=0` parity.
    let d_mix = dev
        .clone()
        .without("moe_metal_mxfp4")
        .without("moe_metal_pf_mxfp4");
    for &(fast_nr, lim) in &[(4u8, Some(10.0f32)), (0u8, Some(10.0f32))] {
        let g_mix = swiglu_picked(16, 128, 96, 3, lim, true);
        // Expert 0 gets 6 rows (NAX), others get 1..4 (GEMV).
        let mut ids = Vec::with_capacity(24);
        ids.extend([0, 0, 0, 0, 0, 0]);
        ids.extend([1, 1, 1, 1]);
        ids.extend([2, 2, 2]);
        ids.extend([3, 3]);
        ids.extend([4, 5, 6, 7, 8, 9, 10, 17, 11]);
        let k_str = format!("moe_metal:tx_fast_nr={fast_nr}");
        let plan = lower(
            &g_mix,
            0,
            &[(Rows, 8)],
            &tuned(
                &d_mix,
                &[
                    "moe_metal:gu_fuse=1",
                    "moe_metal:pf_min_rows=8",
                    "moe_metal:pf_min_rpe_x10=1",
                    "moe_metal:grp_max_rpe_x10=0",
                    &k_str,
                ],
            ),
        )
        .unwrap();
        assert_eq!(
            names(&plan),
            [
                "picked_metal_group",
                "moe_metal_tx_gu_mxfp4",
                "moe_metal_tx_mxfp4"
            ]
        );
        let tag = format!("mix fast_nr={fast_nr}");
        ctx.check(plan, &g_mix, (8, 3), ids, (5e-2, 0.999), &tag);
    }
    // Grouped streaming parity across sparse slots and `K=2304` (`nblk=72`).
    for (rows, k, n, lim, down) in [
        (5u64, 320u64, 64u64, Some(10.0f32), true),
        (5, 320, 53, Some(10.0), false),
        (8, 64, 96, None, true),
        (20, 2304, 64, Some(10.0), true),
        (40, 64, 2304, Some(10.0), true),
    ] {
        let g_grp = swiglu_picked(128, k, n, 3, lim, down);
        let mut ids = vec![0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 130, 5, 6, 7];
        while ids.len() < (rows * 3) as usize {
            let i = ids.len();
            ids.push(((i * 7 + 3) % 128) as u32);
        }
        ids.truncate((rows * 3) as usize);
        let d_grp = dev
            .clone()
            .without("moe_metal_mxfp4")
            .without("picked_mxfp4");
        let p_grp = lower(
            &g_grp,
            0,
            &[(Rows, rows)],
            &tuned(
                &d_grp,
                &["moe_metal:grp_min_rows=12", "moe_metal:grp_max_rpe_x10=25"],
            ),
        )
        .unwrap();
        let want_names: &[&str] = if down {
            &[
                "picked_metal_group",
                "moe_metal_gu_grp_mxfp4",
                "moe_metal_grp_mxfp4",
            ]
        } else {
            &["picked_metal_group", "moe_metal_gu_grp_mxfp4"]
        };
        assert_eq!(names(&p_grp), want_names);
        let tag = format!("grp {rows} n={n} down={down}");
        ctx.check(p_grp, &g_grp, (rows, 3), ids, (2e-3, 0.9999), &tag);
    }
    // Split-K grouped MXFP4 with clamped ReLU^2 post-op.
    let g_sk = moe_picked_cap(PickSpec::new(8, 3, 73, 128).sl(96, 5), Some(7.0));
    let ids = (0..18usize)
        .map(|i| if i == 5 { 9 } else { (i % 8) as u32 })
        .collect();
    let d_sk = tuned(
        &dev.clone()
            .without("moe_metal_mxfp4")
            .without("moe_metal_pf_mxfp4"),
        &[
            "moe_metal:pf_min_rows=8",
            "moe_metal:pf_min_rpe_x10=1",
            "moe_metal:tx_splits=3",
        ],
    );
    let plan = lower(&g_sk, 0, &[(Rows, 6)], &d_sk).unwrap();
    assert_eq!(
        names(&plan),
        [
            "picked_metal_group",
            "moe_metal_tx_mxfp4",
            "block_metal_reduce"
        ]
    );
    ctx.check(plan, &g_sk, (6, 3), ids, (5e-2, 0.999), "split-K");
}
