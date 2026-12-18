//! A forward graph with its weights, launched as a whole.

use crate::input::{Bytes, FIXED, Input, RESIDENT_IDS, Resident};
use crate::retune::Loaded;
use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use tessera_engine_hooks::{Error, resolve_activations, stored_device};
use tessera_engine_settings::Reads;
use tessera_engine_settings::progress::{Progress, Unit};
use tessera_graph::{DimExpr, DimName, Graph, Shape, Size};
use tessera_interp::Tensor;
use tessera_lower::{Cache, Device, Knobs, Plan, Recipe, Settings, Slot, Weight};
use tessera_run::slice::{OVERLAP_EV_DONE, OVERLAP_EV_TAPS, OVERLAP_LANE};
use tessera_run::{Run, open, trim_heap};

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
    /// Single-threaded device and plan cache for concurrent host waves.
    wave_plans: Option<(Device, Cache)>,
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

    /// The plan of `entry` at `sizes`, and its bound dimensions.
    fn plan(
        &mut self,
        g: &Graph,
        entry: usize,
        sizes: &[(DimName, u64)],
        buckets: &[DimName],
    ) -> Result<(Arc<Plan>, Bound), Error> {
        let at = self.active;
        let (plans, device) = self.current();
        let (plan, bound) = plans.upto_shared(g, entry, sizes, buckets, device)?;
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

/// Planned shape metadata shared between feed and readback.
struct Layout {
    entry: usize,
    plan: Arc<Plan>,
    sizes: Vec<(DimName, u64)>,
    planned: Vec<(DimName, u64)>,
    bucketed: bool,
}

/// Two packed matrices and leading zero rows.
struct Tail<'a> {
    pad: usize,
    first: usize,
    rest: Box<Handoff<'a>>,
    id: u64,
}

/// Leading rows of one output that [`Model::launch`] left in place.
pub struct Handoff<'a> {
    model: &'a Model,
    tail: Option<Tail<'a>>,
    at: usize,
    pub(crate) shape: Vec<usize>,
}

impl<'a> Handoff<'a> {
    /// Joins two F32 matrices, padding on the left.
    pub fn stack(mut self, rest: Self, pad: usize) -> Result<Self, Error> {
        if self.tail.is_some()
            || rest.tail.is_some()
            || self.shape.len() != 2
            || rest.shape.len() != 2
            || self.shape[1] != rest.shape[1]
            || !std::ptr::eq(self.model, rest.model)
        {
            return Err(Error::Rows);
        }
        let (first, most) = (self.shape[0], isize::MAX as usize / 4);
        let rows = (first.checked_add(rest.shape[0]))
            .and_then(|v| v.checked_add(pad))
            .filter(|r| r.checked_mul(self.shape[1]).is_some_and(|n| n <= most))
            .ok_or(Error::Rows)?;
        self.shape[0] = rows;
        self.tail = Some(Tail {
            pad,
            first,
            rest: Box::new(rest),
            id: RESIDENT_IDS.fetch_add(1, Ordering::Relaxed),
        });
        Ok(self)
    }

    /// The output's slot, address and device, if on a device.
    fn device(&self) -> Option<(Slot, u64, String)> {
        let (Executor::Planned(p), Some(Left::Planned(layout))) =
            (&self.model.executor, &self.model.left)
        else {
            return None;
        };
        if layout.bucketed {
            let at = &self.model.graph.entries[layout.entry].outputs[self.at];
            let axes = &self.model.graph.nodes[at.node.0 as usize].ty.shape;
            let stored = extents(&self.model.graph, axes, &layout.planned);
            let real = extents(&self.model.graph, axes, &layout.sizes);
            let buckets = &self.model.buckets;
            // A padded inner or derived axis moves the rows.
            if stored[1..] != self.shape[1..] || padded(axes, &stored, &real, buckets).is_err() {
                return None;
            }
        }
        let slot = layout.plan.outputs[self.at].slot;
        Some((slot, p.runner.address(slot)?, p.runner.device()))
    }

    /// The rows on the host.
    pub fn to_host(&self) -> Result<Tensor, Error> {
        let m = self.model;
        if let Some(tail) = &self.tail {
            let a = m.handoff(self.at, tail.first)?.to_host()?;
            let b = tail.rest.to_host()?;
            let mut rows = Vec::new();
            rows.try_reserve_exact(self.shape[0] * self.shape[1])
                .map_err(|_| Error::Rows)?;
            rows.resize(tail.pad * self.shape[1], 0.);
            rows.extend_from_slice(a.floats().map_err(|_| Error::Rows)?);
            rows.extend_from_slice(b.floats().map_err(|_| Error::Rows)?);
            return Ok(Tensor::f32(self.shape.clone(), rows));
        }
        let full = match (&m.executor, &m.left) {
            (Executor::Planned(p), Some(Left::Planned(layout))) => {
                cut(p, &m.graph, layout, &m.buckets, self.at, &self.shape)?
            }
            (_, Some(Left::Host(_, outs))) => {
                let t = &outs[self.at];
                let row = t.len() / t.shape[0].max(1) * t.dtype().bytes();
                let bytes = &t.bytes()[..self.shape[0] * row];
                Tensor::from_bytes(self.shape.clone(), t.dtype(), bytes)
            }
            _ => unreachable!("a handoff needs a launch"),
        };
        Ok(full)
    }
}

/// Outputs of the last [`Model::launch`], in place.
enum Left {
    Planned(Layout),
    /// The entry and its outputs.
    Host(usize, Vec<Tensor>),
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
    /// Each input slot's contents since the last launch.
    fed: Vec<Option<Fed>>,
    /// Outputs of the last [`Model::launch`].
    left: Option<Left>,
}

impl Drop for Model {
    fn drop(&mut self) {
        if self.pending.is_some() {
            let _ = self.finish_overlap();
        }
    }
}

/// Whether `name` appears bare on `entry` inputs.
fn ported(g: &Graph, entry: usize, name: DimName) -> bool {
    let bare = |e: &DimExpr| matches!(e, DimExpr::Dim(d) if *d == name);
    let ports = &g.entries[entry].inputs;
    ports.iter().any(|p| p.ty.shape.0.iter().any(bare))
}

/// Each bounded dimension's size, read off `entry` inputs' shapes.
fn sizes_of(
    g: &Graph,
    entry: usize,
    bounded: &[DimName],
    inputs: &[&Tensor],
) -> Result<Vec<(DimName, u64)>, Error> {
    let shapes: Vec<&[usize]> = inputs.iter().map(|t| t.shape.as_slice()).collect();
    sizes_from_shapes(g, entry, bounded, &shapes)
}

fn sizes_from_shapes(
    g: &Graph,
    entry: usize,
    bounded: &[DimName],
    shapes: &[&[usize]],
) -> Result<Vec<(DimName, u64)>, Error> {
    let mut sizes: Vec<(DimName, u64)> = Vec::new();
    for (port, shape) in g.entries[entry].inputs.iter().zip(shapes) {
        for (axis, n) in port.ty.shape.0.iter().zip(*shape) {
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
            && !ported(g, entry, d.name)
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

/// Fails if `a` and `b` differ outside plain bucket axes.
fn padded(axes: &Shape, a: &[usize], b: &[usize], buckets: &[DimName]) -> Result<(), Error> {
    for (i, e) in axes.0.iter().enumerate() {
        let whole = matches!(e, DimExpr::Dim(d) if buckets.contains(d));
        if a[i] != b[i] && !whole {
            return Err(Error::BucketAxis);
        }
    }
    Ok(())
}

/// `t` at `want`, a bucketed axis cut or zero filled.
fn fitted(t: &Tensor, axes: &Shape, want: &[usize], buckets: &[DimName]) -> Result<Tensor, Error> {
    padded(axes, &t.shape, want, buckets)?;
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
    let a = have.iter().product::<usize>();
    let b = want.iter().product::<usize>();
    for i in 0..n.min(m) {
        let src = &from[i * a * width..][..a * width];
        let dst = &mut to[i * b * width..][..b * width];
        copy(src, have, dst, want, width);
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
        let probe: Vec<(DimName, u64)> = (graph.dims.iter())
            .filter_map(|d| match d.size {
                Size::Bounded(max) => Some((d.name, max)),
                Size::Fixed(_) => None,
            })
            .collect();
        let bounded: Vec<DimName> = probe.iter().map(|&(name, _)| name).collect();
        let least: Vec<(DimName, u64)> = (probe.iter())
            .map(|&(d, max)| (d, if ported(&graph, 0, d) { 1 } else { max }))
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
                    wave_plans: None,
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
            left: None,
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

    /// Device bytes of the runner. Zero for the interpreter.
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
        let refs: Vec<&Tensor> = inputs.iter().collect();
        self.plan_for_refs(&refs)
    }

    /// Plans a launch on borrowed `inputs` without running it.
    pub fn plan_for_refs(&mut self, inputs: &[&Tensor]) -> Result<(), Error> {
        self.left = None;
        self.fed.fill(None);
        if self.pending.is_some() {
            let _ = self.finish_overlap()?;
        }
        let Executor::Planned(p) = &mut self.executor else {
            return Ok(());
        };
        let g = &self.graph;
        let sizes = sizes_of(g, 0, &self.bounded, inputs)?;
        let (plan, _) = p.plan(g, 0, &sizes, &self.buckets)?;
        p.runner.replan_shared(plan)?;
        Ok(())
    }

    /// Bytes once all `launches` bind, then most old scratch freed.
    pub fn bind_bytes(&mut self, launches: &[(usize, &[Tensor])]) -> Result<[u64; 2], Error> {
        let Executor::Planned(p) = &mut self.executor else {
            return Ok([0; 2]);
        };
        let (active, mut plans) = (p.active, Vec::with_capacity(launches.len()));
        for &(variant, inputs) in launches {
            p.active = variant;
            let shapes: Vec<&[usize]> = inputs.iter().map(|t| t.shape.as_slice()).collect();
            let sizes = sizes_from_shapes(&self.graph, 0, &self.bounded, &shapes);
            plans.push(sizes.and_then(|s| Ok(p.plan(&self.graph, 0, &s, &self.buckets)?.0)));
        }
        p.active = active;
        let plans = plans.into_iter().collect::<Result<Vec<_>, _>>()?;
        let plans: Vec<&Plan> = plans.iter().map(Arc::as_ref).collect();
        Ok(p.runner.held().bind_bytes(&plans))
    }

    /// Frees the runner's scratch. The next launch binds afresh.
    pub fn drop_scratch(&mut self) -> Result<(), Error> {
        if self.pending.is_some() {
            let _ = self.finish_overlap()?;
        }
        (self.left, self.fed) = (None, Vec::new());
        match &mut self.executor {
            Executor::Planned(p) => Ok(p.runner.drop_scratch()?),
            Executor::Interpreted(..) => Ok(()),
        }
    }

    /// One launch of the forward entry: every output, in order.
    pub fn run(&mut self, inputs: &[Tensor]) -> Result<Vec<Tensor>, Error> {
        let refs: Vec<&Tensor> = inputs.iter().collect();
        self.run_refs(&refs)
    }

    /// One launch of the forward entry from borrowed input tensors.
    pub fn run_refs(&mut self, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Error> {
        self.run_refs_static(inputs, 0)
    }

    /// Runs multiple independent forward inputs concurrently when supported.
    pub fn run_batch(&mut self, batches: &[Vec<Tensor>]) -> Result<Vec<Vec<Tensor>>, Error> {
        if batches.len() <= 1 || !self.buckets.is_empty() {
            let mut out = Vec::with_capacity(batches.len());
            for inputs in batches {
                out.push(self.run(inputs)?);
            }
            return Ok(out);
        }
        if self.pending.is_some() {
            let _ = self.finish_overlap()?;
        }
        if let Executor::Planned(p) = &mut self.executor {
            let g = &self.graph;
            let (wave_dev, wave_cache) = p.wave_plans.get_or_insert_with(|| {
                let mut dev = p.device.clone();
                let _ = dev.knobs.set("cpu_trellis_a8:target_groups", 1);
                (dev, Cache::default())
            });
            let mut plans = Vec::with_capacity(batches.len());
            let mut can_batch = true;
            for inputs in batches {
                let refs: Vec<&Tensor> = inputs.iter().collect();
                let sizes = sizes_of(g, 0, &self.bounded, &refs)?;
                let (plan, bound) = wave_cache.upto_shared(g, 0, &sizes, &[], wave_dev)?;
                if !bound.is_empty() {
                    can_batch = false;
                    break;
                }
                plans.push(plan);
            }
            if can_batch {
                let refs: Vec<Vec<&Tensor>> = batches.iter().map(|b| b.iter().collect()).collect();
                let jobs: Vec<(&Plan, &[&Tensor])> = plans
                    .iter()
                    .zip(&refs)
                    .map(|(plan, r)| (plan.as_ref(), r.as_slice()))
                    .collect();
                if let Some(outs) = p.runner.run_many(&jobs)? {
                    return Ok(outs);
                }
            }
        }
        let mut out = Vec::with_capacity(batches.len());
        for inputs in batches {
            out.push(self.run(inputs)?);
        }
        Ok(out)
    }

    /// Forward launch treating ports `0..static_prefix` as invariant across calls.
    pub fn run_refs_static(
        &mut self,
        inputs: &[&Tensor],
        static_prefix: usize,
    ) -> Result<Vec<Tensor>, Error> {
        self.run_entry_static(0, inputs, static_prefix)
    }

    /// Launches `entry`, keeping ports `0..static_prefix` on the device.
    pub fn run_entry_static(
        &mut self,
        entry: usize,
        inputs: &[&Tensor],
        static_prefix: usize,
    ) -> Result<Vec<Tensor>, Error> {
        let (fixed, host) = inputs.split_at(static_prefix.min(inputs.len()));
        let fixed = fixed.iter().copied().map(Input::Fixed);
        let all: Vec<_> = fixed.chain(host.iter().copied().map(Input::Host)).collect();
        self.launch_entry(entry, &all)?;
        self.take_outputs()
    }

    /// Forgets the fed inputs, so the next launch feeds all.
    pub fn clear_static(&mut self) {
        self.fed.fill(None);
    }

    /// One launch that feeds resident inputs only when needed.
    pub fn run_inputs(&mut self, inputs: &[Input<'_>]) -> Result<Vec<Tensor>, Error> {
        self.launch(inputs)?;
        self.take_outputs()
    }

    /// The outputs of the last launch, read to the host.
    fn take_outputs(&mut self) -> Result<Vec<Tensor>, Error> {
        match self.left.take().expect("a launch") {
            Left::Host(_, outs) => Ok(outs),
            Left::Planned(layout) => {
                let Executor::Planned(p) = &self.executor else {
                    unreachable!("a planned launch");
                };
                read_outputs(p, &self.graph, &self.buckets, &layout)
            }
        }
    }

    /// One launch whose outputs stay for [`Model::handoff`].
    pub fn launch(&mut self, inputs: &[Input<'_>]) -> Result<(), Error> {
        self.launch_entry(0, inputs)
    }

    /// One launch of `entry` whose outputs stay for [`Model::handoff`].
    fn launch_entry(&mut self, entry: usize, inputs: &[Input<'_>]) -> Result<(), Error> {
        if self.pending.is_some() {
            let _ = self.finish_overlap()?;
        }
        self.left = None;
        let g = &self.graph;
        let owned: Vec<Cow<'_, [usize]>> = inputs.iter().map(|i| i.shape()).collect();
        let shapes: Vec<&[usize]> = owned.iter().map(|s| s.as_ref()).collect();
        let sizes = sizes_from_shapes(g, entry, &self.bounded, &shapes)?;
        match &mut self.executor {
            Executor::Interpreted(weights, store) => {
                let mut owned = Vec::with_capacity(inputs.len());
                for i in inputs {
                    owned.push(i.host()?.into_owned());
                }
                let outs = tessera_interp::run_kept(g, weights, store, entry, &owned)?;
                self.left = Some(Left::Host(entry, outs));
            }
            Executor::Planned(p) => {
                self.fed.resize(inputs.len(), None);
                let ran = (|| {
                    let layout =
                        prepare_and_feed(p, g, entry, &self.buckets, sizes, inputs, &mut self.fed)?;
                    p.runner.submit(0..layout.plan.steps.len())?;
                    Ok::<_, Error>(layout)
                })();
                match ran {
                    Ok(layout) => self.left = Some(Left::Planned(layout)),
                    Err(e) => {
                        self.fed.fill(None);
                        return Err(e);
                    }
                }
            }
        }
        Ok(())
    }

    /// The leading `rows` of output `at` from the last [`Model::launch`].
    pub fn handoff(&self, at: usize, rows: usize) -> Result<Handoff<'_>, Error> {
        let left = self.left.as_ref().ok_or(Error::Rows)?;
        let entry = match left {
            Left::Planned(layout) => layout.entry,
            Left::Host(entry, _) => *entry,
        };
        let port = self.graph.entries[entry]
            .outputs
            .get(at)
            .ok_or(Error::Rows)?;
        let axes = &self.graph.nodes[port.node.0 as usize].ty.shape;
        let mut shape = match left {
            Left::Planned(layout) => extents(&self.graph, axes, &layout.sizes),
            Left::Host(_, outs) => outs[at].shape.clone(),
        };
        match shape.first_mut() {
            Some(first) if rows <= *first => *first = rows,
            _ => return Err(Error::Rows),
        }
        Ok(Handoff {
            model: self,
            tail: None,
            at,
            shape,
        })
    }

    /// Queues a forward launch on `OVERLAP_LANE` without blocking the host.
    pub fn launch_overlap(&mut self, inputs: &[&Tensor]) -> Result<(), Error> {
        self.left = None;
        if self.pending.is_some() {
            let _ = self.finish_overlap()?;
        }
        if !self.supports_overlap() {
            let outs = self.run_refs(inputs)?;
            self.pending = Some(PendingRun::Ready(outs));
            return Ok(());
        }
        let g = &self.graph;
        let sizes = sizes_of(g, 0, &self.bounded, inputs)?;
        let Executor::Planned(p) = &mut self.executor else {
            unreachable!("supports_overlap requires a planned runner");
        };
        let inputs: Vec<Input<'_>> = inputs.iter().map(|t| Input::Host(t)).collect();
        self.fed.resize(inputs.len(), None);
        let fed = prepare_and_feed(p, g, 0, &self.buckets, sizes, &inputs, &mut self.fed);
        // A partial feed invalidates every slot.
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

    /// Toggles per-step kernel profiling on the runner.
    pub fn set_profiling(&mut self, on: bool) {
        if let Executor::Planned(p) = &mut self.executor {
            p.runner.profiling(on);
        }
    }

    /// Takes the accumulated kernel profile from the runner.
    pub fn take_profile(&mut self) -> Option<tessera_run::Profile> {
        let Executor::Planned(p) = &mut self.executor else {
            return None;
        };
        p.runner.take_profile()
    }

    /// Returns lowering diagnostics and the lowered plan.
    pub fn explain_launch(
        &mut self,
        sizes: &[(DimName, u64)],
    ) -> Result<Option<(tessera_lower::Report, Arc<Plan>)>, Error> {
        self.explain_entry(0, sizes)
    }

    /// Returns lowering diagnostics and plan for `entry`.
    pub fn explain_entry(
        &mut self,
        entry: usize,
        sizes: &[(DimName, u64)],
    ) -> Result<Option<(tessera_lower::Report, Arc<Plan>)>, Error> {
        let Executor::Planned(p) = &mut self.executor else {
            return Ok(None);
        };
        let (wants, plans, g) = (tessera_lower::Wants::ALL, &mut p.plans, &self.graph);
        let report = plans.explain(g, entry, wants, sizes, &[], &p.device)?;
        let (plan, _) = plans.upto_shared(g, entry, sizes, &self.buckets, &p.device)?;
        Ok(Some((report, plan)))
    }

    /// Returns lowering diagnostics at maximum bounded graph sizes.
    pub fn explain_max(&mut self) -> Result<Option<(tessera_lower::Report, Arc<Plan>)>, Error> {
        let probe: Vec<(DimName, u64)> = (self.graph.dims.iter())
            .filter_map(|d| match d.size {
                Size::Bounded(max) => Some((d.name, max)),
                Size::Fixed(_) => None,
            })
            .collect();
        self.explain_launch(&probe)
    }

    /// Waits for and reads outputs from the active overlapped launch.
    pub fn finish_overlap(&mut self) -> Result<Option<Vec<Tensor>>, Error> {
        match self.pending.take() {
            None => Ok(None),
            Some(PendingRun::Ready(outs)) => Ok(Some(outs)),
            Some(PendingRun::Queued(layout)) => {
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
    entry: usize,
    buckets: &[DimName],
    sizes: Vec<(DimName, u64)>,
    inputs: &[Input<'_>],
    fed: &mut [Option<Fed>],
) -> Result<Layout, Error> {
    let (plan, bound) = p.plan(g, entry, &sizes, buckets)?;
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
    let entry_def = &g.entries[entry];
    for (at, (input, port)) in inputs.iter().zip(&entry_def.inputs).enumerate() {
        let axes = &port.ty.shape;
        let filled = match *input {
            Input::Host(t)
            | Input::Fixed(t)
            | Input::Resident(Resident {
                bytes: Bytes::Kept(t),
                ..
            }) => t.filled(),
            _ => true,
        };
        if (!bound.is_empty() || matches!(input, Input::Handoff(_)))
            && (!filled || *input.shape() != *extents(g, axes, &sizes))
        {
            return Err(tessera_run::Error::InputShape(at).into());
        }
        let holds = match input {
            Input::Fixed(_) if plan.id != 0 => Some((FIXED, plan.id, generation)),
            Input::Resident(r) if plan.id != 0 => Some((r.id, plan.id, generation)),
            Input::Handoff(h) if plan.id != 0 => {
                h.tail.as_ref().map(|t| (t.id, plan.id, generation))
            }
            _ => None,
        };
        if holds.is_some() && fed[at] == holds {
            continue;
        }
        fed[at] = None;
        // Inputs pad with zeros to the bucket.
        let want = extents(g, axes, &planned);
        let slot = plan.inputs[at];
        if let Input::Handoff(h) = input
            && copy_handoff(p.runner.as_mut(), h, slot, &want)?
        {
            fed[at] = holds;
            continue;
        }
        if let Input::DeviceRows {
            addr,
            rows,
            filled: all,
            width,
        } = *input
        {
            if !crate::plain_f32(slot) || rows == 0 || rows > all || slot.len != all * width {
                return Err(tessera_run::Error::InputShape(at).into());
            }
            crate::fill_d2d(p.runner.as_mut(), slot, addr, width, rows, all)?;
            continue;
        }
        let t = input.host()?;
        let t = match bound.is_empty() || t.shape == want {
            true => t,
            false => Cow::Owned(fitted(&t, axes, &want, buckets)?),
        };
        if t.len() != slot.len || t.dtype() != slot.form.dtype() {
            return Err(tessera_run::Error::InputShape(at).into());
        }
        p.runner.write(slot, t.view())?;
        fed[at] = holds;
    }
    Ok(Layout {
        bucketed: !bound.is_empty(),
        entry,
        plan,
        sizes,
        planned,
    })
}

/// Copies `h` into `slot` on the device, zeroing later rows.
fn copy_handoff(
    runner: &mut dyn Run,
    h: &Handoff<'_>,
    slot: Slot,
    want: &[usize],
) -> Result<bool, Error> {
    let Some((from, addr, device)) = h.device() else {
        return Ok(false);
    };
    let plain = |s: Slot| s.form.block() == 1 && s.form.bytes(1) == s.form.dtype().bytes();
    let same = from.form.name() == slot.form.name() && plain(slot) && plain(from);
    let fits = want.len() == h.shape.len()
        && h.shape[1..] == want[1..]
        && h.shape[0] <= want[0]
        && slot.len == want.iter().product::<usize>();
    if !same || !fits || device != runner.device() || runner.address(slot).is_none() {
        return Ok(false);
    }
    let row = slot.form.bytes(want[1..].iter().product());
    let rows = h.shape[0];
    if let Some(tail) = &h.tail {
        let Some((other, next, _)) = tail.rest.device() else {
            return Ok(false);
        };
        let count = tail.rest.shape[0];
        if !plain(other)
            || other.form.name() != slot.form.name()
            || slot.form.name() != "f32"
            || rows != want[0]
            || tail.first * row > from.form.bytes(from.len)
            || count * row > other.form.bytes(other.len)
        {
            return Ok(false);
        }
        let offset = tail.pad * row;
        if offset > 0 {
            runner.held_mut().upload_at(slot, 0, &vec![0; offset])?;
        }
        runner.copy_from(slot, offset, addr, tail.first * row)?;
        runner.copy_from(slot, offset + tail.first * row, next, count * row)?;
        return Ok(true);
    }
    runner.copy_from(slot, 0, addr, rows * row)?;
    if rows < want[0] {
        // One zero row from the host, doubled on the device.
        runner
            .held_mut()
            .upload_at(slot, rows * row, &vec![0u8; row])?;
        let (zero, mut have) = (runner.address(slot).expect("an address"), 1);
        let zero = zero + (rows * row) as u64;
        while rows + have < want[0] {
            let n = have.min(want[0] - rows - have);
            runner.copy_from(slot, (rows + have) * row, zero, n * row)?;
            have += n;
        }
    }
    Ok(true)
}

/// Reads and unpads outputs from `p.runner` after execution completes.
fn read_outputs(
    p: &Planned,
    g: &Graph,
    buckets: &[DimName],
    layout: &Layout,
) -> Result<Vec<Tensor>, Error> {
    if !layout.bucketed {
        let slots: Vec<_> = layout.plan.outputs.iter().map(|o| o.slot).collect();
        return Ok(p.runner.read_many(&slots)?);
    }
    let entry = &g.entries[layout.entry];
    let mut out = Vec::with_capacity(entry.outputs.len());
    for (at, port) in entry.outputs.iter().enumerate() {
        let axes = &g.nodes[port.node.0 as usize].ty.shape;
        let want = extents(g, axes, &layout.sizes);
        out.push(cut(p, g, layout, buckets, at, &want)?);
    }
    Ok(out)
}

/// The leading `want` of output `at`, padded on buckets only.
fn cut(
    p: &Planned,
    g: &Graph,
    layout: &Layout,
    buckets: &[DimName],
    at: usize,
    want: &[usize],
) -> Result<Tensor, Error> {
    let port = &g.entries[layout.entry].outputs[at];
    let axes = &g.nodes[port.node.0 as usize].ty.shape;
    let planned = extents(g, axes, &layout.planned);
    padded(axes, &planned, &extents(g, axes, &layout.sizes), buckets)?;
    let slot = layout.plan.outputs[at].slot;
    let read = || {
        let mut view = p.runner.held().view(slot).reshape(planned)?;
        for (axis, &n) in want.iter().enumerate() {
            if view.shape()[axis] != n {
                view = view.slice(axis, 0, n);
            }
        }
        view.to_tensor()
    };
    Ok(read().map_err(tessera_run::Error::from)?)
}
