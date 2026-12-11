//! A forward graph with its weights, launched as a whole.

use crate::progress::{Progress, Unit};
use crate::retune::Loaded;
use crate::{Error, Reads};
use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tessera_engine_hooks::{resolve_activations, stored_device};
use tessera_graph::{DimExpr, DimName, Graph, Shape, Size};
use tessera_interp::Tensor;
use tessera_lower::{Cache, Device, Knobs, Plan, Recipe, Settings, Weight};
use tessera_run::slice::{OVERLAP_EV_DONE, OVERLAP_EV_TAPS, OVERLAP_LANE};
use tessera_run::{Run, open};

/// Bounded dimensions and their values for one launch.
type Bound = Vec<(DimName, u32)>;

/// Plans on a runner, lowered once per launch sizes.
pub(crate) struct Planned {
    runner: Box<dyn Run>,
    pub(crate) device: Device,
    plans: Cache,
    /// Weight places of the plan the weights load under.
    loaded: Loaded,
    /// Plans with other knobs, and the variant in use.
    pub(crate) variants: Vec<(Device, Cache)>,
    active: usize,
}

impl Planned {
    /// The plan cache and device of the variant in use.
    fn current(&mut self) -> (&mut Cache, &Device) {
        match self.active {
            0 => (&mut self.plans, &self.device),
            i => {
                let (d, c) = &mut self.variants[i - 1];
                (c, d)
            }
        }
    }

    /// The plan in use for `sizes`, and its bound dimensions.
    fn plan(
        &mut self,
        g: &Graph,
        sizes: &[(DimName, u64)],
        buckets: &[DimName],
    ) -> Result<(Arc<Plan>, Bound), Error> {
        let at = self.active;
        let (plans, device) = self.current();
        let (plan, bound) = plans.upto_shared(g, 0, sizes, buckets, device)?;
        // A variant reads the weights the first plan loaded.
        if at > 0 && !self.loaded.covers(&plan) {
            return Err(Error::VariantWeights(at));
        }
        Ok((plan, bound))
    }
}

/// The graph's runner.
pub(crate) enum Executor {
    Planned(Box<Planned>),
    /// The interpreter, for graphs without a lowering rule yet.
    Interpreted(Vec<Tensor>, tessera_interp::Store),
}

pub(crate) use tessera_run::trim_heap;

/// Planned shape metadata shared between feed and readback.
struct Layout {
    plan: Arc<Plan>,
    sizes: Vec<(DimName, u64)>,
    planned: Vec<(DimName, u64)>,
    bucketed: bool,
}

/// An input whose bytes never change, fed once per plan.
pub struct Resident {
    tensor: Tensor,
    id: u64,
}

static RESIDENT_IDS: AtomicU64 = AtomicU64::new(1);

impl Resident {
    pub fn new(tensor: Tensor) -> Self {
        let id = RESIDENT_IDS.fetch_add(1, Ordering::Relaxed);
        Self { tensor, id }
    }
}

/// One launch input.
#[derive(Clone, Copy)]
pub enum Input<'a> {
    /// Fed on every launch.
    Host(&'a Tensor),
    /// Fed when its slot does not hold it.
    Resident(&'a Resident),
}

impl<'a> Input<'a> {
    fn tensor(self) -> &'a Tensor {
        match self {
            Self::Host(t) => t,
            Self::Resident(r) => &r.tensor,
        }
    }
}

/// A slot's resident input: id, plan id, buffer generation.
type Fed = (u64, u64, u64);

/// In-flight overlapped forward pass queued on `OVERLAP_LANE`.
enum PendingRun {
    Queued(Layout),
    Ready(Vec<Tensor>),
}

pub struct Model {
    graph: Graph,
    pub(crate) executor: Executor,
    /// How filed weights are read on the interpreter path.
    reads: Reads,
    /// Dimensions each launch sizes from its inputs.
    bounded: Vec<DimName>,
    /// Dimensions planned at power-of-two buckets.
    buckets: Vec<DimName>,
    /// Active overlapped forward pass awaiting `finish_overlap`.
    pending: Option<PendingRun>,
    /// What each input slot holds since the last launch.
    fed: Vec<Option<Fed>>,
}

impl Drop for Model {
    fn drop(&mut self) {
        if self.pending.is_some() {
            let _ = self.finish_overlap();
        }
    }
}

/// Whether `name` appears bare on entry 0 inputs.
fn ported(g: &Graph, name: DimName) -> bool {
    g.entries[0].inputs.iter().any(|p| {
        p.ty.shape
            .0
            .iter()
            .any(|e| matches!(e, DimExpr::Dim(d) if *d == name))
    })
}

/// Each bounded dimension's size, read off the inputs' shapes.
fn sizes_of(
    g: &Graph,
    bounded: &[DimName],
    inputs: &[&Tensor],
) -> Result<Vec<(DimName, u64)>, Error> {
    let mut sizes: Vec<(DimName, u64)> = Vec::new();
    for (port, t) in g.entries[0].inputs.iter().zip(inputs) {
        for (axis, n) in port.ty.shape.0.iter().zip(&t.shape) {
            if let DimExpr::Dim(name) = axis
                && bounded.contains(name)
                && !sizes.iter().any(|(d, _)| d == name)
            {
                sizes.push((*name, *n as u64));
            }
        }
    }
    for d in &g.dims {
        if let Size::Bounded(max) = d.size
            && !ported(g, d.name)
            && !sizes.iter().any(|(n, _)| *n == d.name)
        {
            sizes.push((d.name, max));
        }
    }
    if sizes.len() != bounded.len() {
        return Err(Error::InputAxis);
    }
    Ok(sizes)
}

/// `shape` at `sizes`.
fn extents(g: &Graph, shape: &Shape, sizes: &[(DimName, u64)]) -> Vec<usize> {
    let size = |name| sizes.iter().find(|(d, _)| *d == name).map(|(_, n)| *n);
    let axis = |e: &DimExpr| e.value(&g.dims, &size).unwrap_or(1) as usize;
    shape.0.iter().map(axis).collect()
}

/// `t` at `want`, a bucketed axis cut or zero filled.
fn fitted(t: &Tensor, axes: &Shape, want: &[usize], buckets: &[DimName]) -> Result<Tensor, Error> {
    for (i, e) in axes.0.iter().enumerate() {
        let whole = matches!(e, DimExpr::Dim(d) if buckets.contains(d));
        if t.shape[i] != want[i] && !whole {
            return Err(Error::BucketAxis);
        }
    }
    let width = t.bytes().len() / t.len().max(1);
    let mut out = Tensor::zeros(want.to_vec(), t.dtype());
    copy(t.bytes(), &t.shape, out.bytes_mut(), want, width);
    Ok(out)
}

/// The rows both shapes hold, from `from` into `to`.
fn copy(from: &[u8], have: &[usize], to: &mut [u8], want: &[usize], width: usize) {
    if have == want {
        return to.copy_from_slice(from);
    }
    let (Some((&n, have)), Some((&m, want))) = (have.split_first(), want.split_first()) else {
        return to.copy_from_slice(from);
    };
    let (a, b) = (
        have.iter().product::<usize>(),
        want.iter().product::<usize>(),
    );
    for i in 0..n.min(m) {
        let (src, dst) = (
            &from[i * a * width..][..a * width],
            &mut to[i * b * width..],
        );
        copy(src, have, &mut dst[..b * width], want, width);
    }
}

/// `w` as floats in the graph's shape.
fn floats(g: &Graph, at: usize, w: &Weight) -> Tensor {
    let axis = |e: &DimExpr| e.value(&g.dims, &|_| None).unwrap_or(1) as usize;
    let shape: Vec<usize> = g.weights[at].ty.shape.0.iter().map(axis).collect();
    match w {
        Weight::Floats(t) => Tensor::f32(shape, t.floats().unwrap_or_default().to_vec()),
        Weight::Packed(f, bytes) => Tensor::f32(shape, f.unpack_all(bytes)),
        Weight::Filed(..) => unreachable!("read before it gets here"),
    }
}

impl Model {
    /// A runner for `graph`, else the interpreter.
    pub fn open(graph: Graph, recipe: &Recipe, settings: &Settings) -> Result<Self, Error> {
        let device = Device::guess(settings).with(recipe);
        let bounded: Vec<DimName> = (graph.dims.iter())
            .filter(|d| matches!(d.size, Size::Bounded(_)))
            .map(|d| d.name)
            .collect();
        let least: Vec<(DimName, u64)> = graph
            .dims
            .iter()
            .filter_map(|d| match d.size {
                Size::Bounded(max) => Some((d.name, if ported(&graph, d.name) { 1 } else { max })),
                Size::Fixed(_) => None,
            })
            .collect();
        let probe: Vec<(DimName, u64)> = graph
            .dims
            .iter()
            .filter_map(|d| match d.size {
                Size::Bounded(max) => Some((d.name, max)),
                Size::Fixed(_) => None,
            })
            .collect();
        let mut plans = Cache::default();
        let planned = match resolve_activations(&device, &graph, 0, &probe) {
            Ok(dev) => plans.lower(&graph, 0, &least, &dev).map_err(Error::from),
            Err(e) => Err(e),
        };
        let executor = match planned {
            Err(Error::Lower(tessera_lower::Error::Unsupported(_))) => {
                Executor::Interpreted(Vec::new(), tessera_interp::Store::default())
            }
            planned => {
                let plan = planned?;
                let mut loaded = Loaded::from_plan(&plan);
                let mut runner = open(plan, settings)?;
                let device = stored_device(runner.as_mut(), recipe, settings, None, false)?;
                let device = resolve_activations(&device, &graph, 0, &probe)?;
                if recipe.pins.needs_resolve() {
                    plans = Cache::default();
                    let plan = plans.lower(&graph, 0, &least, &device)?;
                    loaded = Loaded::from_plan(&plan);
                    runner.replan(&plan)?;
                    if tessera_run::check::active() && probe != least {
                        let full = plans.lower(&graph, 0, &probe, &device)?;
                        runner.replan(&full)?;
                    }
                }
                Executor::Planned(Box::new(Planned {
                    runner,
                    device,
                    plans,
                    loaded,
                    variants: Vec::new(),
                    active: 0,
                }))
            }
        };
        Ok(Self {
            graph,
            executor,
            reads: settings.reads,
            bounded,
            buckets: Vec::new(),
            pending: None,
            fed: Vec::new(),
        })
    }

    /// Plans per bucket of `dims`. Pads with zeros: causal only.
    pub fn bucketed(mut self, dims: &[DimName]) -> Self {
        self.buckets = dims.to_vec();
        self
    }

    /// Adds plans with `knobs` on top, over the same weights.
    pub fn add_variant(&mut self, knobs: &Knobs) -> usize {
        let Executor::Planned(p) = &mut self.executor else {
            return 0;
        };
        let mut device = p.device.clone();
        device.knobs = device.knobs.then(knobs);
        p.variants.push((device, Cache::default()));
        p.variants.len()
    }

    /// Plans later launches with variant `at`, 0 the first.
    pub fn use_variant(&mut self, at: usize) {
        if let Executor::Planned(p) = &mut self.executor {
            assert!(at <= p.variants.len(), "no plan variant {at}");
            p.active = at;
        }
    }

    /// Opens `graph` and loads `weights`, reporting both as steps.
    pub fn open_loaded(
        graph: Graph,
        recipe: &Recipe,
        settings: &Settings,
        weights: &[Weight],
        progress: &Progress,
    ) -> Result<Self, Error> {
        let compiling = progress.step("compile", Unit::Items, None);
        let mut model = Self::open(graph, recipe, settings)?;
        compiling.finish();
        let step = progress.step("weights", Unit::Items, Some(weights.len() as u64));
        for (at, w) in weights.iter().enumerate() {
            model.load_one(at as u32, w)?;
            step.add(1);
        }
        step.finish();
        trim_heap();
        Ok(model)
    }

    /// Takes the graph's weights, in its order.
    pub fn load(&mut self, weights: &[Weight]) -> Result<(), Error> {
        for (at, w) in weights.iter().enumerate() {
            self.load_one(at as u32, w)?;
        }
        trim_heap();
        Ok(())
    }

    /// Takes the weight at `at`, so weights can stream in.
    pub fn load_one(&mut self, at: u32, w: &Weight) -> Result<(), Error> {
        match &mut self.executor {
            Executor::Planned(p) => p.runner.load_weight(at, w)?,
            Executor::Interpreted(kept, _) => {
                let read = w.held(self.reads);
                let read = read.map_err(|e| tessera_run::Error::WeightRead(at, e))?;
                let w = read.as_ref().unwrap_or(w);
                let at = at as usize;
                if kept.len() <= at {
                    kept.resize(at + 1, Tensor::f32(vec![0], Vec::new()));
                }
                kept[at] = floats(&self.graph, at, w);
            }
        }
        Ok(())
    }

    /// Device bytes the runner holds. The interpreter holds none.
    pub fn held_bytes(&self) -> u64 {
        match &self.executor {
            Executor::Planned(p) => p.runner.held().total(),
            Executor::Interpreted(..) => 0,
        }
    }

    /// Whether the interpreter runs the graph.
    pub fn interpreted(&self) -> bool {
        matches!(self.executor, Executor::Interpreted(..))
    }

    /// The backend and hardware under the runner, or the interpreter.
    pub fn device(&self) -> String {
        match &self.executor {
            Executor::Planned(p) => p.runner.device(),
            Executor::Interpreted(..) => "interpreter".into(),
        }
    }

    /// Whether the underlying runner supports side-lane overlap.
    pub fn supports_overlap(&self) -> bool {
        matches!(&self.executor, Executor::Planned(p) if p.runner.supports_overlap())
    }

    /// Plans a launch on `inputs` without running it.
    pub fn plan_for(&mut self, inputs: &[Tensor]) -> Result<(), Error> {
        if self.pending.is_some() {
            let _ = self.finish_overlap()?;
        }
        let Executor::Planned(p) = &mut self.executor else {
            return Ok(());
        };
        let g = &self.graph;
        let refs: Vec<&Tensor> = inputs.iter().collect();
        let sizes = sizes_of(g, &self.bounded, &refs)?;
        let (plan, _) = p.plan(g, &sizes, &self.buckets)?;
        p.runner.replan_shared(plan)?;
        Ok(())
    }

    /// One launch of the forward entry: every output, in order.
    pub fn run(&mut self, inputs: &[Tensor]) -> Result<Vec<Tensor>, Error> {
        let refs: Vec<&Tensor> = inputs.iter().collect();
        self.run_refs(&refs)
    }

    /// One launch of the forward entry from borrowed input tensors.
    pub fn run_refs(&mut self, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Error> {
        let inputs: Vec<Input<'_>> = inputs.iter().map(|t| Input::Host(t)).collect();
        self.run_inputs(&inputs)
    }

    /// One launch that feeds resident inputs only when needed.
    pub fn run_inputs(&mut self, inputs: &[Input<'_>]) -> Result<Vec<Tensor>, Error> {
        if self.pending.is_some() {
            let _ = self.finish_overlap()?;
        }
        let g = &self.graph;
        let tensors: Vec<&Tensor> = inputs.iter().map(|i| i.tensor()).collect();
        let sizes = sizes_of(g, &self.bounded, &tensors)?;
        match &mut self.executor {
            Executor::Interpreted(weights, store) => {
                let owned: Vec<Tensor> = tensors.iter().map(|t| (*t).clone()).collect();
                tessera_interp::run_kept(g, weights, store, 0, &owned).map_err(Error::from)
            }
            Executor::Planned(p) => {
                self.fed.resize(inputs.len(), None);
                let ran = (|| {
                    let layout =
                        prepare_and_feed(p, g, &self.buckets, sizes, inputs, &mut self.fed)?;
                    p.runner.submit(0..layout.plan.steps.len())?;
                    read_outputs(p, g, &self.buckets, &layout)
                })();
                if ran.is_err() {
                    self.fed.fill(None);
                }
                ran
            }
        }
    }

    /// Queues a forward launch on `OVERLAP_LANE` without blocking the host.
    pub fn launch_overlap(&mut self, inputs: &[&Tensor]) -> Result<(), Error> {
        if self.pending.is_some() {
            let _ = self.finish_overlap()?;
        }
        if !self.supports_overlap() {
            let outs = self.run_refs(inputs)?;
            self.pending = Some(PendingRun::Ready(outs));
            return Ok(());
        }
        let g = &self.graph;
        let sizes = sizes_of(g, &self.bounded, inputs)?;
        let Executor::Planned(p) = &mut self.executor else {
            unreachable!("supports_overlap requires a planned runner");
        };
        let inputs: Vec<Input<'_>> = inputs.iter().map(|t| Input::Host(t)).collect();
        self.fed.resize(inputs.len(), None);
        let fed = prepare_and_feed(p, g, &self.buckets, sizes, &inputs, &mut self.fed);
        // A feed that failed part-way leaves no slot trusted.
        let layout = fed.inspect_err(|_| self.fed.fill(None))?;
        p.runner.record_lane(0, OVERLAP_EV_TAPS)?;
        p.runner.set_lane(OVERLAP_LANE);
        let res = (|| -> Result<(), Error> {
            p.runner.wait_lane(OVERLAP_LANE, OVERLAP_EV_TAPS)?;
            p.runner.queue(0..layout.plan.steps.len())?;
            p.runner.record_lane(OVERLAP_LANE, OVERLAP_EV_DONE)?;
            Ok(())
        })();
        p.runner.set_lane(0);
        res?;
        self.pending = Some(PendingRun::Queued(layout));
        Ok(())
    }

    /// Waits for and reads outputs from the active overlapped launch.
    pub fn finish_overlap(&mut self) -> Result<Option<Vec<Tensor>>, Error> {
        let Some(pending) = self.pending.take() else {
            return Ok(None);
        };
        match pending {
            PendingRun::Ready(outs) => Ok(Some(outs)),
            PendingRun::Queued(layout) => {
                let Executor::Planned(p) = &mut self.executor else {
                    unreachable!("queued overlap requires a planned runner");
                };
                p.runner.wait_lane(0, OVERLAP_EV_DONE)?;
                let outs = read_outputs(p, &self.graph, &self.buckets, &layout)?;
                Ok(Some(outs))
            }
        }
    }
}

/// Lowers, binds, pads if bucketed, and feeds inputs into `p.runner`.
fn prepare_and_feed(
    p: &mut Planned,
    g: &Graph,
    buckets: &[DimName],
    sizes: Vec<(DimName, u64)>,
    inputs: &[Input<'_>],
    fed: &mut [Option<Fed>],
) -> Result<Layout, Error> {
    let (plan, bound) = p.plan(g, &sizes, buckets)?;
    p.runner.replan_shared(plan.clone())?;
    p.runner.bind_all(&bound);
    let mut planned = sizes.clone();
    for (name, n) in &bound {
        let at = planned.iter_mut().find(|(d, _)| d == name);
        at.expect("a bounded dimension").1 = u64::from(*n);
    }
    if inputs.len() != plan.inputs.len() {
        return Err(tessera_run::Error::InputCount.into());
    }
    let generation = p.runner.held().generation();
    let entry = &g.entries[0];
    for (at, (input, port)) in inputs.iter().zip(&entry.inputs).enumerate() {
        let t = input.tensor();
        let axes = &port.ty.shape;
        if !bound.is_empty() && (!t.filled() || t.shape != extents(g, axes, &sizes)) {
            return Err(tessera_run::Error::InputShape(at).into());
        }
        let holds = match input {
            Input::Resident(r) if plan.id != 0 => Some((r.id, plan.id, generation)),
            _ => None,
        };
        if holds.is_some() && fed[at] == holds {
            continue;
        }
        fed[at] = None;
        // Inputs pad with zeros to the bucket.
        let want = extents(g, axes, &planned);
        let t = match bound.is_empty() || t.shape == want {
            true => Cow::Borrowed(t),
            false => Cow::Owned(fitted(t, axes, &want, buckets)?),
        };
        let slot = plan.inputs[at];
        if t.len() != slot.len || t.dtype() != slot.form.dtype() {
            return Err(tessera_run::Error::InputShape(at).into());
        }
        p.runner.write(slot, t.view())?;
        fed[at] = holds;
    }
    Ok(Layout {
        bucketed: !bound.is_empty(),
        plan,
        sizes,
        planned,
    })
}

/// Reads and unpads outputs from `p.runner` after execution completes.
fn read_outputs(
    p: &Planned,
    g: &Graph,
    buckets: &[DimName],
    layout: &Layout,
) -> Result<Vec<Tensor>, Error> {
    if !layout.bucketed {
        let read = |o: &tessera_lower::Output| Ok(p.runner.read(o.slot)?);
        return layout.plan.outputs.iter().map(read).collect();
    }
    let entry = &g.entries[0];
    let mut out = Vec::with_capacity(layout.plan.outputs.len());
    for (o, at) in layout.plan.outputs.iter().zip(&entry.outputs) {
        let axes = &g.nodes[at.node.0 as usize].ty.shape;
        let view = p.runner.held().view(o.slot);
        let view = view.reshape(extents(g, axes, &layout.planned));
        let full = view.and_then(|v| v.to_tensor());
        let full = full.map_err(tessera_run::Error::from)?;
        let want = extents(g, axes, &layout.sizes);
        out.push(match full.shape == want {
            true => full,
            false => fitted(&full, axes, &want, buckets)?,
        });
    }
    Ok(out)
}
