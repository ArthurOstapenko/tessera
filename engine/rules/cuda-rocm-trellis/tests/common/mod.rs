//! Shared helpers for the trellis rule tests.

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, Graph, Node, NodeId, Op, PathSeg, Port, Region, Role, Row,
    Select, Stage, TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, Load, named};
use tessera_lower::{
    Compute, Device, Limits, Pins, Plan, Platform, Recipe, Scoped, Settings, Source, Step, Weight,
    lower,
};
use tessera_mem::trellis;
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{linear, picked_trellis, push_node};

/// A mock GPU. `ids` is backend, arch and name.
#[allow(dead_code)]
pub fn gpu_platform(
    ids: [&str; 3],
    units: usize,
    bandwidth: f64,
    group_bytes: [usize; 2],
    mx8: bool,
) -> Platform {
    let mut plat = Platform::host(Limits {
        group_bytes: group_bytes[0],
        dynamic_group_bytes: group_bytes[1],
        ..Limits::assumed()
    });
    (plat.backend, plat.arch, plat.name) = (ids[0].into(), ids[1].into(), ids[2].into());
    (plat.units, plat.bandwidth) = (units, bandwidth);
    if mx8 {
        plat.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    }
    plat
}

/// A mock CUDA `sm_120` GPU with an mxfp8 tile.
#[allow(dead_code)]
pub fn sm120(name: &str, units: usize, bandwidth: f64) -> Platform {
    let ids = ["cuda", "sm_120", name];
    gpu_platform(ids, units, bandwidth, [48 * 1024, 99 * 1024], true)
}

fn is_no_cuda_device(err: &tessera_run::Error) -> bool {
    let tessera_run::Error::Gpu(tessera_gpukit::Error::Cuda(msg)) = err else {
        return false;
    };
    msg.contains("CUDA_ERROR_NO_DEVICE") || msg.contains("0 visible CUDA devices")
}

/// The CUDA run settings, when this build has them.
#[allow(dead_code)]
pub fn cuda_runs() -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda))
}

/// The platform of the CUDA device, when one is visible.
#[allow(dead_code)]
pub fn probe_platform(settings: &Settings) -> Option<Platform> {
    let probe = linear(&[Dim::bounded(Rows, 64)], 64, 64);
    let plan = lower(&probe, 0, &[(Rows, 1)], &Device::guess(settings)).unwrap();
    match open(plan, settings) {
        Ok(runner) => Some(runner.platform()),
        Err(err)
            if is_no_cuda_device(&err) && !tessera_gpukit::testing::gpu_required(Backend::Cuda) =>
        {
            None
        }
        Err(err) => panic!("open CUDA probe failed: {err}"),
    }
}

/// Settings and platform of a ready CUDA device.
#[allow(dead_code)]
pub fn live_cuda() -> Option<(Settings, Platform)> {
    tessera_gpukit::testing::require_gpu();
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = cuda_runs()?;
    let plat = probe_platform(&settings)?;
    Some((settings, plat))
}

/// A tensor of noise scaled by `amp`.
#[allow(dead_code)]
pub fn fill_f32(shape: Vec<usize>, amp: f32, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * amp).collect())
}

/// Packs noise weights. `dims` is experts, in, out.
#[allow(dead_code)]
pub fn pack_form(
    dims: [usize; 3],
    fname: &str,
    widths: Option<&[u32]>,
    side: u32,
    rng: &mut Noise,
) -> Vec<u8> {
    let [experts, inp, out] = dims;
    let Some(ws) = widths else {
        let (k2, _) = trellis::parse_form_half(fname).unwrap();
        let len = experts * out * inp * k2 as usize / 16;
        let bytes: Vec<u8> = (0..len).map(|_| rng.word() as u8).collect();
        return trellis::packed(inp, out, side, &bytes);
    };
    let (mut buf, offs) = trellis::alloc_mixed(inp, out, side, ws);
    for (&off, &k) in offs.iter().zip(ws) {
        buf[off..off + inp * out * k as usize / 8].fill_with(|| rng.word() as u8);
    }
    buf
}

/// `pack_form`, with cycled widths for a mixed form.
#[allow(dead_code)]
pub fn pack_cycled(dims: [usize; 3], fname: &str, side: u32, rng: &mut Noise) -> Vec<u8> {
    let cycle: Vec<u32> = (0..dims[0]).map(|i| [2u32, 3, 4][i % 3]).collect();
    let mixed = trellis::parse_form_half(fname).is_none();
    pack_form(dims, fname, mixed.then_some(&cycle[..]), side, rng)
}

/// Fixed kernel entries of the steps whose rule passes `keep`.
#[allow(dead_code)]
pub fn entries(plan: &Plan, keep: impl Fn(&str) -> bool) -> Vec<&'static str> {
    let mut out = Vec::new();
    for step in &plan.steps {
        if let Source::Fixed { entry, .. } = step.kernel.source()
            && keep(step.rule)
        {
            out.push(entry);
        }
    }
    out
}

/// Lowers `g` at `rows` rows.
#[allow(dead_code)]
pub fn low(g: &Graph, rows: u64, dev: &Device) -> Plan {
    lower(g, 0, &[(Rows, rows)], dev).unwrap()
}

/// Whether the text of fixed entry `want` contains `needle`.
#[allow(dead_code)]
pub fn has_def(plan: &Plan, want: &str, needle: &str) -> bool {
    plan.steps.iter().any(|s| match s.kernel.source() {
        Source::Fixed { entry, text, .. } if entry == want => {
            text.0.iter().any(|t| t.contains(needle))
        }
        _ => false,
    })
}

/// A `plat` device with `w` pinned to `fname`.
#[allow(dead_code)]
pub fn pinned(plat: &Platform, compute: Compute, fname: &str) -> Device {
    Device::default()
        .on(plat.clone())
        .with_compute(compute)
        .pinned(Pins::default().pin("w", named(fname).unwrap()))
}

/// The fixed entry of `step`.
#[allow(dead_code)]
pub fn entry_of(step: &Step) -> &'static str {
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("{}: expected fixed source", step.kernel.name());
    };
    entry
}

/// The `picked_pre` step of the `picked_trellis_prefill` rule.
#[allow(dead_code)]
pub fn pre_step(plan: &Plan) -> &Step {
    let pre =
        |s: &&Step| s.rule == "picked_trellis_prefill" && s.kernel.name().contains("picked_pre");
    plan.steps.iter().find(pre).expect("a picked_pre step")
}

/// Runs `inputs` and returns the first output.
#[allow(dead_code)]
pub fn first_out(runner: &mut dyn Run, inputs: &[Tensor]) -> Vec<f32> {
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    got.floats().unwrap().to_vec()
}

/// Adds an F32 weight named `name` and its node.
#[allow(dead_code)]
pub fn push_weight(g: &mut Graph, name: &str, ty: TensorType) -> NodeId {
    let idx = g.weights.len() as u32;
    g.weights.push(tessera_graph::Weight {
        path: vec![PathSeg::Field(name.into())],
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(idx), Vec::new(), ty)
}

/// Wraps node `at` in a layer region of its own.
#[allow(dead_code)]
pub fn scope_node(g: &mut Graph, at: NodeId) {
    let (span, reads) = ([at, NodeId(at.0 + 1)], g.nodes[at.0 as usize].args.clone());
    g.regions
        .push(Region::new(Composite::Layer, span, reads, vec![at]));
}

/// A `layer.0` scope that sets `compute`.
#[allow(dead_code)]
pub fn layer_scope(compute: Compute) -> Scoped {
    Scoped {
        at: "layer.0".into(),
        compute: Some(compute),
        ..Scoped::default()
    }
}

/// A BF16 recipe with `compute` scoped to `layer.0`.
#[allow(dead_code)]
pub fn scoped_recipe(pins: Pins, compute: Compute) -> Recipe {
    Recipe {
        pins,
        compute: Compute::Bf16,
        scoped: vec![layer_scope(compute)],
        ..Recipe::default()
    }
}

/// Pins the up, gate and down weights to `fname`.
#[allow(dead_code)]
pub fn moe_pins(fname: &str, bf16: bool) -> Pins {
    let form = named(fname).unwrap();
    let mut pins = Pins::default()
        .pin("w", form)
        .pin("w.gate", form)
        .pin("w.down", form);
    if bf16 {
        (pins.activations, pins.outputs) = (BF16_FORM, BF16_FORM);
    }
    pins
}

/// A MoE device. `fname` may name `up+gate` forms.
#[allow(dead_code)]
pub fn moe_dev(plat: &Platform, compute: Compute, fname: &str, bf16: bool) -> Device {
    let (up, gate) = fname.split_once('+').unwrap_or((fname, fname));
    let mut pins = moe_pins(up, bf16);
    if gate != up {
        pins = pins.pin("w.gate", named(gate).unwrap());
    }
    Device::default()
        .on(plat.clone())
        .with_compute(compute)
        .pinned(pins)
}

/// The shape of a gated MoE test graph.
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub struct MoeSpec {
    pub experts: usize,
    pub top_k: usize,
    pub hidden: usize,
    pub ffn: usize,
    pub out_dim: usize,
    pub signs_in: bool,
    pub signs_out: bool,
    pub softcap: Option<f32>,
    pub clamp: Option<f32>,
    pub bf16_io: bool,
    pub bf16_w: bool,
    pub mix_axis: Option<u32>,
    /// Mix weight and output shapes follow `mix_axis`.
    pub axis_shapes: bool,
}

impl Default for MoeSpec {
    fn default() -> Self {
        Self {
            experts: 8,
            top_k: 4,
            hidden: 256,
            ffn: 256,
            out_dim: 256,
            signs_in: true,
            signs_out: true,
            softcap: None,
            clamp: None,
            bf16_io: true,
            bf16_w: true,
            mix_axis: Some(1),
            axis_shapes: false,
        }
    }
}

#[allow(dead_code)]
impl MoeSpec {
    /// A 128-wide F32 MoE with no signs.
    pub fn plain(experts: usize, top_k: usize) -> Self {
        Self {
            experts,
            top_k,
            hidden: 128,
            ffn: 128,
            out_dim: 128,
            signs_in: false,
            signs_out: false,
            bf16_io: false,
            bf16_w: false,
            ..Self::default()
        }
    }
}

/// A MoE spec. `dims` is experts, top-k, hidden, ffn.
#[allow(dead_code)]
pub fn moe_spec(dims: [usize; 4], signs: [bool; 2], softcap: Option<f32>, bf16: bool) -> MoeSpec {
    MoeSpec {
        experts: dims[0],
        top_k: dims[1],
        hidden: dims[2],
        ffn: dims[3],
        out_dim: dims[2],
        signs_in: signs[0],
        signs_out: signs[1],
        softcap,
        bf16_io: bf16,
        bf16_w: bf16,
        ..MoeSpec::default()
    }
}

fn add_row(g: &mut Graph, stages: Vec<Stage>, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    push_node(g, Op::Row(Row(stages)), args, ty)
}

/// A gated MoE. `scope_proj` puts one matmul in a layer.
#[allow(dead_code)]
pub fn moe_graph(spec: MoeSpec, scope_proj: Option<&str>) -> Graph {
    let (e, k, h, f, o) = (
        spec.experts as u64,
        spec.top_k as u64,
        spec.hidden as u64,
        spec.ffn as u64,
        spec.out_dim as u64,
    );
    let mut g = picked_trellis([e, k, h, f], true, true, 0);
    let up_node = g.entries[0].outputs[0].node;
    let r_dim = DimExpr::from(Rows);
    let (k_dim, h_dim, f_dim, o_dim) = (
        DimExpr::Const(k),
        DimExpr::Const(h),
        DimExpr::Const(f),
        DimExpr::Const(o),
    );
    let ffn_ty = TensorType::new(
        vec![r_dim.clone(), k_dim.clone(), f_dim.clone()],
        DType::F32,
    );
    let out3_ty = TensorType::new(
        vec![r_dim.clone(), k_dim.clone(), o_dim.clone()],
        DType::F32,
    );

    if scope_proj == Some("up") {
        let mm_i = g
            .nodes
            .iter()
            .position(|n| matches!(n.op, Op::Matmul))
            .unwrap();
        scope_node(&mut g, NodeId(mm_i as u32));
    }

    let gate_base = g.weights.len() as u32;
    for i in 0..3 {
        let mut wt = g.weights[i].clone();
        wt.path.push(PathSeg::Field("gate".into()));
        g.weights.push(wt);
    }
    let dn_base = g.weights.len() as u32;
    let dn_shapes = [
        vec![DimExpr::Const(e), o_dim.clone(), f_dim.clone()],
        vec![DimExpr::Const(e), f_dim.clone()],
        vec![DimExpr::Const(e), o_dim.clone()],
    ];
    for (idx, sh) in dn_shapes.into_iter().enumerate() {
        let mut wt = g.weights[idx].clone();
        wt.path.push(PathSeg::Field("down".into()));
        wt.ty = TensorType::new(sh, DType::F32);
        g.weights.push(wt);
    }

    let add_proj = |g: &mut Graph,
                    tag: &str,
                    src: NodeId,
                    w_off: u32,
                    in_d: &DimExpr,
                    out_d: &DimExpr|
     -> NodeId {
        let mut gather = |slot: u32, dims: Vec<DimExpr>| {
            let wt_ty = g.weights[(w_off + slot) as usize].ty.clone();
            let wn = push_node(g, Op::Weight(w_off + slot), vec![], wt_ty);
            push_node(
                g,
                Op::Select(Select::Gather),
                vec![wn, NodeId(1)],
                TensorType::new(dims, DType::F32),
            )
        };
        let gw = gather(
            0,
            vec![r_dim.clone(), k_dim.clone(), out_d.clone(), in_d.clone()],
        );
        let gsu = gather(1, vec![r_dim.clone(), k_dim.clone(), in_d.clone()]);
        let gsv = gather(2, vec![r_dim.clone(), k_dim.clone(), out_d.clone()]);
        let in_ty = TensorType::new(vec![r_dim.clone(), k_dim.clone(), in_d.clone()], DType::F32);
        let y_ty = TensorType::new(
            vec![r_dim.clone(), k_dim.clone(), out_d.clone()],
            DType::F32,
        );
        let sc = add_row(g, vec![Stage::Mul], vec![src, gsu], in_ty.clone());
        let rot = add_row(g, vec![Stage::Hadamard { block: 128 }], vec![sc], in_ty);
        let mm = push_node(g, Op::Matmul, vec![rot, gw], y_ty.clone());
        if scope_proj == Some(tag) {
            scope_node(g, mm);
        }
        let yt = add_row(
            g,
            vec![Stage::Hadamard { block: 128 }],
            vec![mm],
            y_ty.clone(),
        );
        add_row(g, vec![Stage::Mul], vec![yt, gsv], y_ty)
    };

    let x_bcast = g
        .nodes
        .iter()
        .find(|n| matches!(&n.op, Op::Row(rw) if rw.0 == [Stage::Mul]))
        .unwrap()
        .args[0];
    let gate_node = add_proj(&mut g, "gate", x_bcast, gate_base, &h_dim, &f_dim);

    let (up_act, gate_act) = if let Some(cap) = spec.softcap {
        let cap_it = |g: &mut Graph, x: NodeId| {
            let a = add_row(g, vec![Stage::Scale(cap.recip())], vec![x], ffn_ty.clone());
            let b = add_row(g, vec![Stage::Act(Act::Tanh)], vec![a], ffn_ty.clone());
            add_row(g, vec![Stage::Scale(cap)], vec![b], ffn_ty.clone())
        };
        let u_c = cap_it(&mut g, up_node);
        let g_c = cap_it(&mut g, gate_node);
        let half = add_row(&mut g, vec![Stage::Scale(0.5)], vec![g_c], ffn_ty.clone());
        let gh = add_row(
            &mut g,
            vec![Stage::Scale(0.5)],
            vec![gate_node],
            ffn_ty.clone(),
        );
        let th = add_row(
            &mut g,
            vec![Stage::Act(Act::Tanh)],
            vec![gh],
            ffn_ty.clone(),
        );
        let mul = add_row(&mut g, vec![Stage::Mul], vec![half, th], ffn_ty.clone());
        (
            u_c,
            add_row(&mut g, vec![Stage::Add], vec![half, mul], ffn_ty.clone()),
        )
    } else if let Some(cap) = spec.clamp {
        let u_min = add_row(&mut g, vec![Stage::Min(cap)], vec![up_node], ffn_ty.clone());
        let u_c = add_row(&mut g, vec![Stage::Max(-cap)], vec![u_min], ffn_ty.clone());
        let g_c = add_row(
            &mut g,
            vec![Stage::Min(cap)],
            vec![gate_node],
            ffn_ty.clone(),
        );
        let si = add_row(
            &mut g,
            vec![Stage::Act(Act::Silu)],
            vec![g_c],
            ffn_ty.clone(),
        );
        (u_c, si)
    } else {
        let si = add_row(
            &mut g,
            vec![Stage::Act(Act::Silu)],
            vec![gate_node],
            ffn_ty.clone(),
        );
        (up_node, si)
    };
    let mid = add_row(&mut g, vec![Stage::Mul], vec![gate_act, up_act], ffn_ty);
    let mut out = add_proj(&mut g, "down", mid, dn_base, &f_dim, &o_dim);

    if spec.signs_out {
        let idx = g.weights.len() as u32;
        let mut wt = g.weights[2].clone();
        wt.path = vec![PathSeg::Field("signs_out".into())];
        wt.ty = TensorType::new(vec![o_dim.clone()], DType::F32);
        g.weights.push(wt);
        let sg = push_node(
            &mut g,
            Op::Weight(idx),
            vec![],
            TensorType::new(vec![o_dim.clone()], DType::F32),
        );
        out = add_row(&mut g, vec![Stage::Mul], vec![out, sg], out3_ty);
    }

    if let Some(axis) = spec.mix_axis {
        let (w_shape, out_shape) = if axis == 0 && spec.axis_shapes {
            (vec![r_dim], vec![k_dim, o_dim])
        } else {
            (vec![r_dim.clone(), k_dim], vec![r_dim, o_dim])
        };
        let wt_ty = TensorType::new(w_shape, DType::F32);
        let port = g.entries[0].inputs.len() as u32;
        g.entries[0].inputs.push(Port {
            role: Role::Logits,
            ty: wt_ty.clone(),
        });
        let w_in = push_node(&mut g, Op::Input { entry: 0, port }, vec![], wt_ty.clone());
        let mix_w = if spec.bf16_w {
            add_row(&mut g, vec![Stage::Scale(1.0)], vec![w_in], wt_ty)
        } else {
            w_in
        };
        let mix_ty = TensorType::new(out_shape, DType::F32);
        out = push_node(&mut g, Op::Mix(axis), vec![out, mix_w], mix_ty);
    }
    g.entries[0].outputs[0].node = out;

    let mut extra = Vec::new();
    if spec.signs_in {
        let idx = g.weights.len() as u32;
        let mut wt = g.weights[1].clone();
        wt.path = vec![PathSeg::Field("signs_in".into())];
        wt.ty = TensorType::new(vec![h_dim.clone()], DType::F32);
        g.weights.push(wt);
        extra.push(Node {
            op: Op::Weight(idx),
            args: vec![],
            ty: TensorType::new(vec![h_dim], DType::F32),
            numerics: None,
        });
        extra.push(Node {
            op: Op::Row(Row(vec![Stage::Mul])),
            args: vec![NodeId(0), NodeId(2)],
            ty: g.nodes[0].ty.clone(),
            numerics: None,
        });
    } else if spec.bf16_io {
        extra.push(Node {
            op: Op::Row(Row(vec![Stage::Scale(1.0)])),
            args: vec![NodeId(0)],
            ty: g.nodes[0].ty.clone(),
            numerics: None,
        });
    }
    if !extra.is_empty() {
        let delta = extra.len() as u32;
        let repl = 1 + delta;
        for (off, nd) in extra.into_iter().enumerate() {
            g.nodes.insert(2 + off, nd);
        }
        for nd in &mut g.nodes[(2 + delta as usize)..] {
            for arg in &mut nd.args {
                arg.0 = match arg.0 {
                    0 => repl,
                    v if v >= 2 => v + delta,
                    v => v,
                };
            }
        }
        for reg in &mut g.regions {
            reg.start.0 += delta;
            reg.end.0 += delta;
            for a in reg.inputs.iter_mut().chain(reg.outputs.iter_mut()) {
                if a.0 >= 2 {
                    a.0 += delta;
                }
            }
        }
        g.entries[0].outputs[0].node = NodeId(out.0 + delta);
    }
    g
}

/// One picked trellis projection: `dims` is experts, top-k, in, out.
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub struct PickedCase<'a> {
    pub dims: [usize; 4],
    pub fname: &'a str,
    pub widths: Option<&'a [u32]>,
    pub side: u32,
    pub turned: bool,
    pub repeat: bool,
    pub post: u32,
}

#[allow(dead_code)]
impl PickedCase<'_> {
    /// A turned, repeated case with uniform widths and no post-op.
    pub fn plain(dims: [usize; 4], fname: &str) -> PickedCase<'_> {
        PickedCase {
            dims,
            fname,
            widths: None,
            side: 1,
            turned: true,
            repeat: true,
            post: 0,
        }
    }

    pub fn graph(&self) -> Graph {
        let dims = self.dims.map(|d| d as u64);
        picked_trellis(dims, self.turned, self.repeat, self.post)
    }

    /// Draws the packed weight, then scales, then post signs.
    pub fn fixture(&self, rng: &mut Noise) -> PickedFix {
        let [experts, _, inp, out] = self.dims;
        let form = named(self.fname).unwrap();
        let wdims = [experts, inp, out];
        let bytes = pack_form(wdims, self.fname, self.widths, self.side, rng);
        let mut extra = Vec::new();
        if self.turned {
            extra.push(fill_f32(vec![experts, inp], 0.5, rng));
            extra.push(fill_f32(vec![experts, out], 0.5, rng));
        }
        if self.post == 1 {
            extra.push(fill_f32(vec![out], 0.5, rng));
        }
        let mut ref_w = vec![Tensor::f32(
            vec![experts, out, inp],
            form.unpack_all(&bytes),
        )];
        ref_w.extend(extra.iter().cloned());
        PickedFix {
            form,
            packed: Weight::Packed(form, bytes),
            extra,
            ref_w,
        }
    }

    /// Draws activations for `m` rows. Absent `ids` cycle the experts.
    pub fn inputs(&self, m: usize, ids: Option<Vec<u32>>, rng: &mut Noise) -> Vec<Tensor> {
        let [experts, top_k, inp, out] = self.dims;
        let ids = match ids {
            Some(ids) => ids,
            None => (0..m * top_k).map(|i| (i % experts) as u32).collect(),
        };
        let x_shape = if self.repeat {
            vec![m, inp]
        } else {
            vec![m, top_k, inp]
        };
        let mut inputs = vec![
            fill_f32(x_shape, 0.5, rng),
            Tensor::u32(vec![m, top_k], ids),
        ];
        if matches!(self.post, 2 | 4) {
            inputs.push(fill_f32(vec![m, top_k, out], 0.5, rng));
        }
        inputs
    }
}

/// The weights of one picked trellis projection.
#[allow(dead_code)]
pub struct PickedFix {
    pub form: &'static dyn Load,
    pub packed: Weight,
    pub extra: Vec<Tensor>,
    pub ref_w: Vec<Tensor>,
}

#[allow(dead_code)]
impl PickedFix {
    /// Opens `plan`, loads the weights and runs `inputs`.
    pub fn run(&self, plan: Plan, settings: &Settings, inputs: &[Tensor]) -> Vec<f32> {
        let mut runner = open(plan, settings).unwrap();
        runner.load_weight(0, &self.packed).unwrap();
        for (idx, w) in self.extra.iter().enumerate() {
            runner.load((idx + 1) as u32, w.view()).unwrap();
        }
        first_out(&mut *runner, inputs)
    }

    /// The interpreter output of `g`.
    pub fn want(&self, g: &Graph, inputs: &[Tensor]) -> Vec<f32> {
        let want = run(g, &self.ref_w, 0, inputs).unwrap().remove(0);
        want.floats().unwrap().to_vec()
    }
}

/// Two equal experts for the BF16 cancel tests.
#[allow(dead_code)]
pub struct CancelFix {
    form: &'static dyn Load,
    packed: Vec<Vec<u8>>,
    pub ones: Tensor,
    x_row: Vec<f32>,
}

#[allow(dead_code)]
impl CancelFix {
    pub fn new(seed: u64) -> Self {
        let mut rng = Noise(seed);
        let mut packed = Vec::new();
        for _ in 0..3 {
            let e0: Vec<u8> = (0..128 * 128 * 3 / 8).map(|_| rng.word() as u8).collect();
            packed.push(trellis::packed(128, 128, 1, &[&e0[..], &e0[..]].concat()));
        }
        Self {
            form: named("trellis_k3_pmcgx").unwrap(),
            packed,
            ones: Tensor::f32(vec![2, 128], vec![1.0; 256]),
            x_row: (0..128).map(|i| 0.5 + 0.005 * i as f32).collect(),
        }
    }

    /// BF16 activation pins, with BF16 outputs if `out_bf16`.
    pub fn pins(out_bf16: bool) -> Pins {
        let mut pins = moe_pins("trellis_k3_pmcgx", false);
        pins.activations = BF16_FORM;
        if out_bf16 {
            pins.outputs = BF16_FORM;
        }
        pins
    }

    /// Runs `m` rows of both experts, mixed by `wts`.
    pub fn run(
        &self,
        plan: Plan,
        settings: &Settings,
        m: usize,
        sv_down: &Tensor,
        wts: Option<&[f32]>,
    ) -> Vec<f32> {
        let mut runner = open(plan, settings).unwrap();
        for (i, w) in self.packed.iter().enumerate() {
            let weight = Weight::Packed(self.form, w.clone());
            runner.load_weight((i * 3) as u32, &weight).unwrap();
            runner.load((i * 3 + 1) as u32, self.ones.view()).unwrap();
            let sv = if i == 2 { sv_down } else { &self.ones };
            runner.load((i * 3 + 2) as u32, sv.view()).unwrap();
        }
        let mut inputs = vec![
            Tensor::f32(vec![m, 128], self.x_row.repeat(m)),
            Tensor::u32(vec![m, 2], [0u32, 1].repeat(m)),
        ];
        if let Some(vals) = wts {
            inputs.push(Tensor::f32(vec![m, 2], vals.to_vec()));
        }
        first_out(&mut *runner, &inputs)
    }

    /// Down scales that cancel `raw`, and their channels.
    pub fn cancel(raw: &[f32]) -> (Tensor, Vec<usize>) {
        let (mut sv_vals, mut active) = (vec![0.0f32; 256], Vec::new());
        for (j, &r) in raw[..128].iter().enumerate() {
            if r.abs() > 1e-3 {
                (sv_vals[j], sv_vals[128 + j]) = ((1.0 + 1.0 / 512.0) / r, -1.0 / r);
                active.push(j);
            }
        }
        assert!(active.len() >= 64);
        (Tensor::f32(vec![2, 128], sv_vals), active)
    }

    /// Asserts the BF16 down outputs round to 1 and -1.
    pub fn assert_rounded(down_bf16: &[f32], active: &[usize]) {
        for &j in active {
            assert_eq!((down_bf16[j], down_bf16[128 + j]), (1.0, -1.0), "ch={j}");
        }
    }
}
