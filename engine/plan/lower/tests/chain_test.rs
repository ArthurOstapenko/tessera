use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Placement, Port, Role, Row,
    Shape, Stage, TensorType, Weight,
};
use tessera_lower::kernels::{Map, MapStage};
use tessera_lower::sites::Chain;
use tessera_lower::{
    ByBackend, Device, Kernel, KernelRef, Launch, Plan, Slot, Source, Step, Tree, Wants,
    kernel_identity,
};

struct CountingAlloc;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static LIVE: Cell<isize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && TRACK.with(Cell::get) {
            LIVE.with(|n| n.set(n.get() + layout.size() as isize));
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if TRACK.with(Cell::get) {
            LIVE.with(|n| n.set(n.get() - layout.size() as isize));
        }
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let next = unsafe { System.realloc(ptr, layout, new_size) };
        if !next.is_null() && TRACK.with(Cell::get) {
            LIVE.with(|n| n.set(n.get() + new_size as isize - layout.size() as isize));
        }
        next
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn f32_ty(dims: Vec<tessera_graph::DimExpr>) -> TensorType {
    TensorType {
        dtype: DType::F32,
        shape: Shape(dims),
        placement: Placement::Replicated,
    }
}

#[test]
fn chain_stops_turn() {
    let mut g = Graph::new(vec![Dim::bounded(Rows, 8)]);
    let x_ty = f32_ty(vec![Rows.into(), 128u64.into()]);
    let w_ty = f32_ty(vec![128u64.into(), 128u64.into()]);
    let v_ty = f32_ty(vec![128u64.into()]);
    for ty in [w_ty.clone(), v_ty.clone(), v_ty.clone()] {
        g.weights.push(Weight { path: vec![], ty });
    }
    let mut push = |op: Op, args: Vec<NodeId>, ty: TensorType| -> NodeId {
        let id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op,
            args,
            ty,
            numerics: None,
        });
        id
    };
    let x = push(Op::Input { entry: 0, port: 0 }, vec![], x_ty.clone());
    let up = push(Op::Input { entry: 0, port: 1 }, vec![], x_ty.clone());
    let (w, suh, svh) = (
        push(Op::Weight(0), vec![], w_ty),
        push(Op::Weight(1), vec![], v_ty.clone()),
        push(Op::Weight(2), vec![], v_ty),
    );
    let s1 = push(Op::Row(Row(vec![Stage::Mul])), vec![x, suh], x_ty.clone());
    let h1 = push(
        Op::Row(Row(vec![Stage::Hadamard { block: 128 }])),
        vec![s1],
        x_ty.clone(),
    );
    let mm = push(Op::Matmul, vec![h1, w], x_ty.clone());
    let h2 = push(
        Op::Row(Row(vec![Stage::Hadamard { block: 128 }])),
        vec![mm],
        x_ty.clone(),
    );
    let gate = push(Op::Row(Row(vec![Stage::Mul])), vec![h2, svh], x_ty.clone());
    let act = push(
        Op::Row(Row(vec![Stage::Act(Act::Silu)])),
        vec![gate],
        x_ty.clone(),
    );
    let out = push(Op::Row(Row(vec![Stage::Mul])), vec![act, up], x_ty.clone());
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: vec![
            Port {
                role: Role::Tokens,
                ty: x_ty.clone(),
            },
            Port {
                role: Role::Tokens,
                ty: x_ty,
            },
        ],
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    let dev = Device::default();
    let parts = dev.division();
    let r = [(Rows, 1)];
    let tree = Tree::upto(&g, 0, Wants::ALL, &r, &[], &dev.pins, dev.kept, &parts, 0).unwrap();
    let root = tree.outputs[0].0;
    let chain: Chain = tree.site(root).expect("chain matches");
    // Chain stops at gate rather than svh.
    assert_eq!(chain.stages.len(), 2);
    assert_eq!(chain.reads[0], tree.of(gate).unwrap());
}

struct SameNameKernel(&'static str, &'static str, f64);

impl std::fmt::Debug for SameNameKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("same_debug")
    }
}

impl Kernel for SameNameKernel {
    fn name(&self) -> &'static str {
        "fast_mm_mxfp8"
    }
    fn sizes(&self) -> Vec<usize> {
        vec![8, 640, 2560]
    }
    fn guess(&self) -> f64 {
        self.2
    }
    fn source(&self) -> Source {
        Source::Fixed {
            text: ByBackend::from_fn(|_| self.1),
            entry: self.0,
        }
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
}

#[test]
fn memo_distinguishes_entry_source() {
    let dev = Device::default();
    let a = SameNameKernel("entry_a", "kernel_v1", 1e-6);
    let b = SameNameKernel("entry_b", "kernel_v1", 9e-6);
    let c = SameNameKernel("entry_a", "kernel_v2", 5e-6);
    let (sa, sb, sc) = (
        dev.seconds(&a, 16),
        dev.seconds(&b, 16),
        dev.seconds(&c, 16),
    );
    assert!((sa - sb).abs() > 1e-5, "{sa} vs {sb}");
    assert!((sa - sc).abs() > 1e-5, "{sa} vs {sc}");
    assert!((sb - sc).abs() > 1e-5, "{sb} vs {sc}");
}

#[derive(Clone, Copy)]
struct SameMadeKernel(&'static str, MapStage, f64);

impl std::fmt::Debug for SameMadeKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("same_made")
    }
}

impl Kernel for SameMadeKernel {
    fn name(&self) -> &'static str {
        "made_op"
    }
    fn sizes(&self) -> Vec<usize> {
        vec![8, 640]
    }
    fn guess(&self) -> f64 {
        self.2
    }
    fn source(&self) -> Source {
        let Source::Made(mut body) = Map::plain(vec![self.1]).source() else {
            unreachable!();
        };
        body.entry = self.0.into();
        Source::Made(body)
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
}

fn step_of<K: Kernel + 'static>(k: K, len: usize) -> Step {
    Step {
        kernel: KernelRef::new(k),
        rule: "r",
        site: None,
        reads: Vec::new(),
        write: Slot::floats(0, len),
        also: Vec::new(),
        covers: Vec::new(),
        zone: 0,
        lane: 0,
        table: None,
        index_table: None,
    }
}

#[test]
fn made_source_identity() {
    let dev = Device::default();
    let a = SameMadeKernel("made_a", MapStage::Add, 1e-6);
    let b = SameMadeKernel("made_b", MapStage::Add, 9e-6);
    let c = SameMadeKernel("made_a", MapStage::Mul, 5e-6);
    let (ia, ib, ic) = (
        kernel_identity(&a),
        kernel_identity(&b),
        kernel_identity(&c),
    );
    assert_eq!((ia.0.as_ref(), ib.0.as_ref()), ("made_a", "made_b"));
    assert!(ia != ib && ia != ic);
    let (sa, sb, sc) = (
        dev.seconds(&a, 16),
        dev.seconds(&b, 16),
        dev.seconds(&c, 16),
    );
    assert!((sa - sb).abs() > 1e-5 && (sa - sc).abs() > 1e-5 && (sb - sc).abs() > 1e-5);
}

#[test]
fn timings_prefer_source() {
    let mut dev = Device::default();
    let a = SameMadeKernel("made_a", MapStage::Add, 1e-6);
    let b = SameMadeKernel("made_b", MapStage::Mul, 1e-6);
    let c = SameMadeKernel("made_c", MapStage::Act(Act::Silu), 1e-6);
    let (sa, sb) = (step_of(a, 16), step_of(b, 16));
    dev.fit([(&sa, 1e-3), (&sb, 10e-3)]);
    assert_eq!(dev.samples(), 2);
    assert!((dev.seconds(&a, 16) - 1e-3).abs() < 1e-9);
    assert!((dev.seconds(&b, 16) - 10e-3).abs() < 1e-9);
    let fallback = dev.seconds(&c, 16);
    assert!((fallback - 5.5e-3).abs() < 1e-6, "fallback {fallback}");
    dev.fit_cold([(&sa, 2e-3), (&sb, 40e-3)]);
    assert!((dev.seconds_in(0, &a, 16, true) - 2e-3).abs() < 1e-9);
    assert!((dev.seconds_in(0, &b, 16, true) - 40e-3).abs() < 1e-9);
}

struct CountingMade {
    calls: Arc<AtomicUsize>,
    loads: Option<Arc<AtomicUsize>>,
    key: Option<u64>,
    scale: bool,
}

impl std::fmt::Debug for CountingMade {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "counting_made {} {}", self.scale, self.loads.is_some())
    }
}

impl Kernel for CountingMade {
    fn name(&self) -> &'static str {
        "counting_made"
    }
    fn source(&self) -> Source {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let stage = if self.scale {
            MapStage::Scale(1.5)
        } else {
            MapStage::Add
        };
        Map::plain(vec![stage]).source()
    }
    fn load(&self, len: usize) -> Option<tessera_lower::Load> {
        let loads = self.loads.as_ref()?;
        loads.fetch_add(1, Ordering::Relaxed);
        let stage = if self.scale {
            MapStage::Scale(1.5)
        } else {
            MapStage::Add
        };
        Map::plain(vec![stage]).load(len)
    }
    fn load_key(&self) -> Option<u64> {
        self.key
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
}

#[test]
fn made_identity_no_leak() {
    let dev = Device::default();
    let map = Map::plain(vec![MapStage::Add]);
    let warm = dev.seconds(&map, 16);
    assert!(warm > 0.0);

    // Repeated warmed Map hits retain zero bytes.
    for _ in 0..2 {
        LIVE.with(|n| n.set(0));
        TRACK.with(|t| t.set(true));
        for _ in 0..10_000 {
            assert_eq!(dev.seconds(&map, 16), warm);
        }
        TRACK.with(|t| t.set(false));
        assert_eq!(LIVE.with(Cell::get), 0, "made identity leaked bytes");
    }

    // KernelRef caches entry and identity without re-rendering source.
    let calls = Arc::new(AtomicUsize::new(0));
    let step = step_of(mk_counting(&calls, None, None, false), 16);
    let plan = Plan::default();
    let id = step.kernel.identity();
    for _ in 0..100 {
        assert_eq!(
            (step.kernel.identity(), step.kernel.entry()),
            (id.clone(), id.0.clone())
        );
        assert!(dev.step_seconds(&plan, &step).unwrap().0 > 0.0);
    }
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    // Entry-only calls cache without computing identity hash.
    let entry_calls = Arc::new(AtomicUsize::new(0));
    let k = KernelRef::new(mk_counting(&entry_calls, None, None, false));
    let first = k.entry();
    for _ in 0..100 {
        assert_eq!(k.entry(), first);
    }
    assert_eq!(entry_calls.load(Ordering::Relaxed), 1);
}

fn mk_counting(
    calls: &Arc<AtomicUsize>,
    loads: Option<&Arc<AtomicUsize>>,
    key: Option<u64>,
    scale: bool,
) -> CountingMade {
    CountingMade {
        calls: Arc::clone(calls),
        loads: loads.map(Arc::clone),
        key,
        scale,
    }
}

#[test]
fn unmeasured_skips_source() {
    let (mut dev, calls, plan) = (
        Device::default(),
        Arc::new(AtomicUsize::new(0)),
        Plan::default(),
    );
    let (k, step) = (
        mk_counting(&calls, None, None, false),
        step_of(mk_counting(&calls, None, None, false), 16),
    );
    assert!(dev.seconds(&k, 16) > 0.0 && dev.step_seconds(&plan, &step).unwrap().0 > 0.0);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    dev.fit([(&step, 2e-3)]);
    assert!((dev.seconds(&k, 16) - 2e-3).abs() < 1e-9 && calls.load(Ordering::Relaxed) > 0);
}

fn gb10_device() -> Device {
    Device::default().on(tessera_lower::Platform {
        name: "NVIDIA GB10".into(),
        backend: "cuda".into(),
        units: 48,
        bandwidth: 273e9,
        limits: tessera_lower::Limits::assumed(),
        ..tessera_lower::Platform::default()
    })
}

#[test]
fn unmeasured_caches_chip_model() {
    let (dev, calls, loads) = (
        gb10_device(),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    );
    let k = mk_counting(&calls, Some(&loads), Some(1), false);
    let first = dev.seconds(&k, 256);
    assert!(first > 0.0);
    for _ in 0..100 {
        assert_eq!(dev.seconds(&k, 256), first);
    }
    assert_eq!(
        (calls.load(Ordering::Relaxed), loads.load(Ordering::Relaxed)),
        (0, 1)
    );
    // Distinct load keys never alias on the same device.
    let other_loads = Arc::new(AtomicUsize::new(0));
    let other = mk_counting(&calls, Some(&other_loads), Some(2), true);
    assert_eq!(
        dev.seconds(&other, 16_777_216),
        gb10_device().seconds(&other, 16_777_216)
    );
    assert_eq!(other_loads.load(Ordering::Relaxed), 2);
}

/// Debug builds catch a load_key missing a read field.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "load_key misses a field")]
fn unmeasured_key_misses_field() {
    let (dev, c, l) = (gb10_device(), Arc::default(), Arc::default());
    // Without the check, the scaled kernel gets the plain estimate.
    dev.seconds(&mk_counting(&c, Some(&l), Some(3), false), 16_777_216);
    dev.seconds(&mk_counting(&c, Some(&l), Some(3), true), 16_777_216);
}

#[test]
fn unmeasured_map_order_independent() {
    let (len, add, scale) = (
        16_777_216,
        Map::plain(vec![MapStage::Add]),
        Map::plain(vec![MapStage::Scale(1.5)]),
    );
    assert_eq!(
        (add.sizes(), add.work(len)),
        (scale.sizes(), scale.work(len))
    );
    let (fa, fs) = (
        gb10_device().seconds(&add, len),
        gb10_device().seconds(&scale, len),
    );
    assert_ne!(fa, fs);
    let (ab, ba) = (gb10_device(), gb10_device());
    assert_eq!((ab.seconds(&add, len), ab.seconds(&scale, len)), (fa, fs));
    assert_eq!((ba.seconds(&scale, len), ba.seconds(&add, len)), (fs, fa));
}

thread_local! {
    static DERIVED_LOADS: Cell<usize> = const { Cell::new(0) };
}

#[derive(Debug, Kernel)]
#[launch(
    name = "derived_keyed",
    sizes = [16],
    source = Map::plain(vec![MapStage::Add]).source(),
    launches = Vec::new(),
    load = derived_keyed_load,
    load_key = tessera_lower::load_key(self.scale),
)]
struct DerivedKeyed {
    scale: bool,
}

fn derived_keyed_load(k: &DerivedKeyed, len: usize) -> Option<tessera_lower::Load> {
    DERIVED_LOADS.with(|n| n.set(n.get() + 1));
    let s = if k.scale {
        MapStage::Scale(1.5)
    } else {
        MapStage::Add
    };
    Map::plain(vec![s]).load(len)
}

struct LoadPolicy(bool);

impl std::fmt::Debug for LoadPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LoadPolicy")
    }
}

#[derive(Debug, Kernel)]
#[launch(
    name = "derived_policy",
    sizes = [16],
    source = self.map().source(),
    launches = Vec::new(),
    load = self.map().load(len),
)]
struct PolicyKernel(LoadPolicy);

impl PolicyKernel {
    fn map(&self) -> Map {
        let s = if self.0.0 {
            MapStage::Add
        } else {
            MapStage::Scale(1.5)
        };
        Map::plain(vec![s])
    }
}

#[test]
fn derived_load_key_explicit() {
    let (len, a, b) = (
        16_777_216,
        DerivedKeyed { scale: false },
        DerivedKeyed { scale: true },
    );
    assert!(a.load_key().is_some() && b.load_key().is_some() && a.load_key() != b.load_key());
    let dev = gb10_device();
    DERIVED_LOADS.with(|n| n.set(0));
    let sa = dev.seconds(&a, len);
    for _ in 0..100 {
        assert_eq!(dev.seconds(&a, len), sa);
    }
    assert_eq!(DERIVED_LOADS.with(Cell::get), 1);
    let sb = dev.seconds(&b, len);
    assert_eq!(DERIVED_LOADS.with(Cell::get), 2);
    assert_ne!(sa, sb);
    assert_eq!(
        (
            gb10_device().seconds(&a, len),
            gb10_device().seconds(&b, len)
        ),
        (sa, sb)
    );
    let rev = gb10_device();
    assert_eq!((rev.seconds(&b, len), rev.seconds(&a, len)), (sb, sa));
    // Missing load_key stays uncached even with equal Debug text.
    let (pa, pb) = (
        PolicyKernel(LoadPolicy(true)),
        PolicyKernel(LoadPolicy(false)),
    );
    assert_eq!(
        (format!("{pa:?}"), pa.load_key(), pb.load_key()),
        (format!("{pb:?}"), None, None)
    );
    let (fa, fb) = (
        gb10_device().seconds(&pa, len),
        gb10_device().seconds(&pb, len),
    );
    assert_ne!(fa, fb);
    let (ab, ba) = (gb10_device(), gb10_device());
    assert_eq!((ab.seconds(&pa, len), ab.seconds(&pb, len)), (fa, fb));
    assert_eq!((ba.seconds(&pb, len), ba.seconds(&pa, len)), (fb, fa));
}

#[test]
fn gpu_skips_lacked_rules() {
    use tessera_lower::{Backend, Draft, Propose, Rule, T, select};

    static PROBES: AtomicUsize = AtomicUsize::new(0);
    struct MetalOnly;
    impl Propose for MetalOnly {
        fn at(&self, _: &Tree, _: T) -> Option<Vec<Draft>> {
            PROBES.fetch_add(1, Ordering::Relaxed);
            None
        }
        fn lacks(&self) -> &'static [Backend] {
            &[Backend::Cuda]
        }
    }
    static RULE: Rule = Rule {
        name: "test_metal_only_lacks_cuda",
        propose: &MetalOnly,
        module: module_path!(),
    };
    let mut g = Graph::new(vec![Dim::bounded(Rows, 16)]);
    let ty = TensorType::new([Rows], DType::F32);
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty: ty.clone(),
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: NodeId(1),
        }],
    });
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port: 0 },
        args: vec![],
        ty: ty.clone(),
        numerics: None,
    });
    g.nodes.push(Node {
        op: Op::Row(Row(vec![Stage::Act(Act::Silu)])),
        args: vec![NodeId(0)],
        ty,
        numerics: None,
    });
    PROBES.store(0, Ordering::Relaxed);
    let _ = select(&g, 0, &[(Rows, 8)], &gb10_device().adding(&RULE));
    assert_eq!(PROBES.load(Ordering::Relaxed), 0);
    let metal = Device::default()
        .on(tessera_lower::Platform {
            name: "Apple M4".into(),
            backend: "metal".into(),
            limits: tessera_lower::Limits::assumed(),
            ..tessera_lower::Platform::default()
        })
        .adding(&RULE);
    let _ = select(&g, 0, &[(Rows, 8)], &metal);
    assert!(PROBES.load(Ordering::Relaxed) > 0);
}
