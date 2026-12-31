use crate::session::{Block, Entry, Host, Session, Stay, Task};
use npu_client::protocol::Range;
use npu_sim::exec::{ADDRESS_UNIT, Chip, Dram, Kernel, Memory};
use npu_tinyc::{asm::write_axmodel, compile::Source};
use std::thread::{JoinHandle, sleep, spawn};
use std::{sync::Arc, time::Duration};

const DOUBLE: &str = "kernel double
cores 4
input x bf16[4, 64]
output y bf16[4, 64]
flag used[2]
when used[1] {
    segment {
        a = load x[core, :]
        b = teng.add(a, a)
        y[core, :] = store b
    }
}
";
const BLOCK: &str = "kernel block
cores 4
resident {
    run first = \"double.axk\" ()
    run second = \"double.axk\" ()
}
";
const BYTES: usize = 4 * 64 * 2;

struct Sim {
    memory: Arc<Memory>,
    kernel: Arc<Kernel>,
}

struct Running(JoinHandle<()>);

impl Task for Running {
    fn is_done(&self) -> bool {
        self.0.is_finished()
    }

    fn wait(&mut self, limit: Duration) -> Result<(), String> {
        for _ in 0..limit.as_millis() {
            if self.is_done() {
                return Ok(());
            }
            sleep(Duration::from_millis(1));
        }
        Err("the kernel did not end".into())
    }
}

/// Memory that the kernel and the host share.
struct Shared(Arc<Memory>);

impl Dram for Shared {
    fn check(&mut self, address: u64, bytes: u64) -> Result<(), String> {
        self.0.check(address, bytes)
    }

    fn read(&mut self, ranges: Vec<Range>) -> Result<Vec<u8>, String> {
        self.0.read_all(&ranges)
    }

    fn write(&mut self, ranges: Vec<Range>, data: Vec<u8>) -> Result<(), String> {
        self.0.write_all(&ranges, &data)
    }
}

impl Host for Sim {
    fn alloc(&self, words: usize) -> Result<(u64, u64), String> {
        let block = self.memory.alloc(4 * words as u64, ADDRESS_UNIT, false)?;
        Ok((block.0, block.1 as u64))
    }

    fn free(&self, block: Block) {
        self.memory.free(block.device).unwrap();
    }

    fn launch(&self, inputs: &[Block], outputs: &[Block]) -> Result<Box<dyn Task>, String> {
        // Each tensor has a byte offset, which is 0.
        let offsets = vec![inputs[0]; inputs.len() + outputs.len()];
        let blocks = [inputs, &offsets, outputs].concat();
        let arguments: Vec<_> = blocks.iter().map(|b| b.device).collect();
        let (kernel, mut memory) = (self.kernel.clone(), Shared(self.memory.clone()));
        let run = move || drop(Chip::default().run(&kernel, &arguments, &mut memory));
        Ok(Box::new(Running(spawn(run))))
    }
}

fn entry(name: &str, x: u64, y: u64) -> Entry<'_> {
    Entry {
        name,
        tensors: vec![x, y],
        flags: vec![("used", 1)],
    }
}

#[test]
fn chains_run() {
    let source = Source::with_files(BLOCK, &|_| Ok(DOUBLE.into())).unwrap();
    let defines = ["command_chain=1"];
    let model = write_axmodel(&source.module(&defines).unwrap()).unwrap();
    let sim = Arc::new(Sim {
        memory: Arc::new(Memory::new()),
        kernel: Arc::new(Kernel::from_axmodel(&model).unwrap()),
    });
    let stay = Stay {
        idle: Duration::from_millis(50),
        ..Stay::default()
    };
    let commands = source.commands(&defines).unwrap();
    let session = |stay| Session::new(sim.clone(), commands.clone(), 4, stay).unwrap();
    let late = session(Stay {
        run: Duration::ZERO,
        ..stay
    });
    let session = session(stay);
    let [a, b, c, d] = [(); 4].map(|()| sim.memory.alloc(BYTES as u64, 32, false).unwrap().0);
    let two = vec![entry("first", a, b), entry("second", b, c)];
    let chain = session.chain(&[two, vec![entry("first", c, d)]]).unwrap();
    let bytes = |v: f32| v.to_le_bytes()[2..].repeat(BYTES / 2);
    let run = |value: f32| {
        sim.memory.write(a, &bytes(value)).unwrap();
        session.run(&chain).unwrap();
        let mut out = vec![0; BYTES];
        sim.memory.read(d, &mut out).unwrap();
        assert_eq!(out, bytes(8.0 * value));
    };
    run(1.5);
    session.stop().unwrap();
    run(-3.0);
    while !session.is_idle() {
        sleep(stay.idle);
    }
    run(0.25);

    // This address is not in the memory.
    let fault = session.chain(&[vec![entry("first", 32, d)]]).unwrap();
    assert!(session.run(&fault).is_err());
    run(2.0);
    // The session refuses a kernel that did not stop.
    let chain = late.chain(&[vec![entry("first", a, d)]]).unwrap();
    assert!(late.run(&chain).is_err());
    assert!(late.run(&chain).unwrap_err().contains("did not stop"));
    let same = || entry("first", a, b);
    assert!(session.chain(&[vec![same(), same()]]).is_err());
}
