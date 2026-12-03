use tessera_device::epilogue::EPI_RELU2;
use tessera_graph::{Act, DimName::Rows};
use tessera_linear::{MmDims, Turned, check_mm_base, match_cuda_site};
use tessera_lower::form::named;
use tessera_lower::{Device, Kernel, Pins, Source, Tree};
use tessera_testkit::graphs::{linear, push_node};

struct Dims(usize, usize);
impl MmDims for Dims {
    fn dims(&self) -> (usize, usize) {
        (self.0, self.1)
    }
}

fn entry(k: &Turned) -> String {
    match k.source() {
        Source::Made(body) => body.entry,
        Source::Fixed { entry, .. } => entry.into(),
    }
}

#[test]
fn distinct_row_entries() {
    let form = named("trellis_k4").unwrap();
    let one = Turned {
        m: 1,
        n: 128,
        k: 512,
        rows_cap: 4,
        form,
    };
    let three = Turned { m: 3, ..one };
    assert_ne!(entry(&one), entry(&three));
}

#[test]
fn relu2_epilogue_fuses() {
    let rows = [tessera_graph::Dim::bounded(Rows, 16)];
    let mut g = linear(&rows, 128, 256);
    let mm = g.entries[0].outputs[0].node;
    let ty = g.nodes[mm.0 as usize].ty.clone();
    let r = push_node(
        &mut g,
        tessera_graph::Op::Row(tessera_graph::Row(vec![tessera_graph::Stage::Act(
            Act::Relu,
        )])),
        vec![mm],
        ty.clone(),
    );
    let sq = push_node(
        &mut g,
        tessera_graph::Op::Row(tessera_graph::Row(vec![tessera_graph::Stage::Mul])),
        vec![r, r],
        ty,
    );
    g.entries[0].outputs[0].node = sq;
    let tree = Tree::new(
        &g,
        0,
        &[(Rows, 4)],
        &Pins::default(),
        Device::default().kept,
    )
    .unwrap();
    let root = tree.of(sq).unwrap();
    let pick = |t: &Tree, at| {
        let base = check_mm_base(t, at, true)?.ok()?;
        Some(Dims(base.m, base.n))
    };
    let (_, epi) = match_cuda_site(&tree, root, pick).expect("relu2 should fuse");
    assert_eq!(epi.mode, EPI_RELU2);
}
