use tessera_lower::{
    Kernel, KernelRef, Launch, Needs, Plan, Shape, Slot, Source, Step, define_prefix, prefixed,
};

#[derive(Debug)]
struct Stub {
    prefix: &'static str,
    threads: usize,
    shared: usize,
}

impl Kernel for Stub {
    fn name(&self) -> &'static str {
        "stub"
    }

    fn source(&self) -> Source {
        let text = prefixed(self.prefix, "extern \"C\" __global__ void k() {}\n");
        Source::cuda(text, "k")
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        vec![Launch::plain(step, &[1], Shape::grid((4, 1), self.threads))]
    }

    fn needs(&self) -> Needs {
        Needs {
            dynamic_shared: self.shared,
            ..Needs::default()
        }
    }
}

fn plan_with(id: u64, prefix: &'static str, threads: usize, shared: usize) -> Plan {
    let slot = Slot::floats(0, 16);
    let step = Step {
        kernel: KernelRef::new(Stub {
            prefix,
            threads,
            shared,
        }),
        rule: "stub_rule",
        site: None,
        reads: vec![slot],
        write: slot,
        also: Vec::new(),
        covers: Vec::new(),
        zone: 0,
        lane: 0,
        table: None,
        index_table: None,
    };
    Plan {
        id,
        buffers: vec![64],
        steps: vec![step],
        ..Plan::default()
    }
}

#[test]
fn fingerprint_tracks_changes() {
    let base = plan_with(1, "", 128, 0).fingerprint();
    assert_eq!(plan_with(99, "", 128, 0).fingerprint(), base);
    let mb = Box::leak(
        define_prefix([("MIN_BLOCKS", "4")])
            .unwrap()
            .into_boxed_str(),
    );
    assert_ne!(plan_with(2, mb, 128, 0).fingerprint(), base);
    assert_ne!(plan_with(3, "", 256, 0).fingerprint(), base);
    assert_ne!(plan_with(4, "", 128, 4096).fingerprint(), base);
}
